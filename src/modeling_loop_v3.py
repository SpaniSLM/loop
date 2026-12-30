"""LoopV3ForCausalLM: Arquitectura unificada SOTA 2026 para Looped Transformers.

Soporta de forma modular y retrocompatible (HF AutoModelForCausalLM, trust_remote_code=True):
  - Loop por bloque: prelude -> core x K -> coda (con K fijo o elástico + costura zero-init)
  - Rotate the Loop (arXiv:2610.14030, Blockwise Conformal Injection G=2)
  - DepthAttnRes (Moonshot/Kimi 2026): atención softmax en profundidad sobre [e, h_1, ..., h_K]
  - Value Residual (v0 mix por cabeza KV) + U-Net skip (prelude -> coda)
  - Atención GQA + QK-Norm + XSA + Gated Attention + máscara causal intra-documento (docmask <eos>)
  - CausalCanonConv (k=4, identity-init, reset <eos>)
  - MLP SwiGLU o ReLU² (2 matrices), y MoE opcional (1 compartido + E expertos top-k, en core o todas las capas)
    con router compartido o independiente por iteración (`moe_iter_router` + `aux_loss` global entre pasadas)
  - Extensión léxica/copia opcional (`use_copy_lex`):
      * SmearGate + lag2 (<eos>-reset)
      * BigramHash simple o Doble tabla coprima sin colisiones (65521x32 + 65519x32)
      * Salida 2 ramas (copia neuronal con null-key) o 3 ramas (+ continuación exacta 1..4-gram sin FLOPs)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class LoopV3Config(PretrainedConfig):
    model_type = "loop_v3"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 6,
        intermediate_size: int = 2048,
        ffn_act: str = "swiglu",  # "swiglu" | "relu2"
        n_prelude: int = 2,
        n_core: int = 4,
        n_coda: int = 2,
        num_loops: int = 2,
        max_loops: int = 4,
        num_groups: int = 2,
        use_attnres: bool = True,
        use_v_res: bool = True,
        use_unet_skip: bool = False,
        use_gated_attn: bool = True,
        use_xsa: bool = True,
        use_docmask: bool = True,
        use_canon_conv: bool = False,
        use_elastic_seam: bool = False,
        # MoE opcional en core (1 compartido + moe_experts enrutados top-k)
        moe_experts: int = 0,
        moe_ffn_size: int = 1024,
        moe_shared_ffn_size: int | None = None,
        moe_topk: int = 1,
        moe_aux_weight: float = 0.01,
        moe_iter_router: bool = False,
        moe_all_layers: bool = False,
        # Extensión léxica/copia opcional
        use_copy_lex: bool = False,
        use_dual_bigram: bool = True,
        use_lag2: bool = True,
        use_suffix3: bool = False,
        dual_pair_p1: int = 65521,
        dual_pair_p2: int = 65519,
        dual_pair_dim: int = 32,
        copy_dim: int = 128,
        pointer_scale: float = 1.5,
        z_loss_weight: float = 0.0,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        **kwargs,
    ) -> None:
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
        if max_loops < num_loops:
            raise ValueError(f"max_loops ({max_loops}) debe ser >= num_loops ({num_loops})")
        if moe_experts > 0 and not (1 <= moe_topk <= moe_experts):
            raise ValueError(f"moe_topk ({moe_topk}) debe estar en [1, moe_experts={moe_experts}]")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.ffn_act = ffn_act
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda
        self.num_loops = num_loops
        self.max_loops = max_loops
        self.num_groups = num_groups
        self.use_attnres = use_attnres
        self.use_v_res = use_v_res
        self.use_unet_skip = use_unet_skip
        self.use_gated_attn = use_gated_attn
        self.use_xsa = use_xsa
        self.use_docmask = use_docmask
        self.use_canon_conv = use_canon_conv
        self.use_elastic_seam = use_elastic_seam
        self.moe_experts = moe_experts
        self.moe_ffn_size = moe_ffn_size
        self.moe_shared_ffn_size = moe_shared_ffn_size
        self.moe_topk = moe_topk
        self.moe_aux_weight = moe_aux_weight
        self.moe_iter_router = moe_iter_router
        self.moe_all_layers = moe_all_layers
        self.use_copy_lex = use_copy_lex
        self.use_dual_bigram = use_dual_bigram
        self.use_lag2 = use_lag2
        self.use_suffix3 = use_suffix3
        self.dual_pair_p1 = dual_pair_p1
        self.dual_pair_p2 = dual_pair_p2
        self.dual_pair_dim = dual_pair_dim
        self.copy_dim = copy_dim
        self.pointer_scale = pointer_scale
        self.z_loss_weight = z_loss_weight
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        return (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rms_norm_plain(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f = x.float()
    return (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def rope_cache(length: int, head_dim: int, device: torch.device | str, base: float = 10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


def apply_xsa(attn_out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    v_hat = F.normalize(v.float(), dim=-1, eps=1e-6).to(attn_out.dtype)
    proj = (attn_out * v_hat).sum(dim=-1, keepdim=True) * v_hat
    return attn_out - proj


class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (k=4, identity-init) con reset estricto en <eos>."""

    def __init__(self, d: int, k: int = 4) -> None:
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.zeros(k, d))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.weight.device.type == "meta":
            return
        with torch.no_grad():
            self.weight.zero_()
            self.weight[0].fill_(1.0)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = doc_id[:, off:] == doc_id[:, :-off]
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class ConformalLoopInjection(nn.Module):
    """Blockwise conformal transition operator (Algorithm 1, arXiv:2610.14030, G=2)."""

    def __init__(self, width: int, num_groups: int = 2) -> None:
        super().__init__()
        assert width % 2 == 0 and (width // 2) % num_groups == 0
        self.width = width
        self.num_groups = num_groups
        self.rot_pairs = width // 2
        self.pairs_per_group = self.rot_pairs // num_groups
        self.gamma_log = nn.Parameter(torch.empty(num_groups))
        self.rot_dt_log = nn.Parameter(torch.empty(num_groups))
        self.rot_omega = nn.Parameter(torch.empty(self.rot_pairs))
        self.B = nn.Linear(width, width, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.gamma_log.device.type == "meta":
            return
        if self.num_groups == 1:
            nn.init.constant_(self.gamma_log, -2.0)
            nn.init.constant_(self.rot_dt_log, -0.7)
        else:
            with torch.no_grad():
                self.gamma_log.copy_(torch.linspace(-2.5, -1.2, self.num_groups, device=self.gamma_log.device))
                self.rot_dt_log.copy_(torch.linspace(-1.0, -0.4, self.num_groups, device=self.rot_dt_log.device))
        with torch.no_grad():
            freq = torch.linspace(-0.15, 0.15, self.pairs_per_group, device=self.rot_omega.device).repeat(
                self.num_groups
            )
            self.rot_omega.copy_(freq)
        nn.init.normal_(self.B.weight, 0.0, 0.02 / math.sqrt(self.width))

    def _group_expand(self, v: torch.Tensor) -> torch.Tensor:
        return v.repeat_interleave(2 * self.pairs_per_group)

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        dtg = F.softplus(self.rot_dt_log.float()).repeat_interleave(self.pairs_per_group)
        theta = self.rot_omega.float() * dtg
        cos = torch.cos(theta).to(x.dtype)
        sin = torch.sin(theta).to(x.dtype)
        xr = x.reshape(*x.shape[:-1], self.rot_pairs, 2)
        x0, x1 = xr[..., 0], xr[..., 1]
        return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).reshape(x.shape)

    def forward(self, x_t: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        gam = F.softplus(self.gamma_log.float())
        dtg = F.softplus(self.rot_dt_log.float())
        decay = self._group_expand(torch.exp(-gam * dtg)).to(x_t.dtype)
        dt = self._group_expand(dtg).to(x_t.dtype)
        return self._rotate(x_t) * decay + dt * self.B(e)

    @torch.no_grad()
    def stats(self) -> dict[str, list[float] | float]:
        gam = F.softplus(self.gamma_log.float())
        dtg = F.softplus(self.rot_dt_log.float())
        c_g = torch.exp(-gam * dtg)
        theta = self.rot_omega.float() * dtg.repeat_interleave(self.pairs_per_group)
        return {
            "c_g": [round(v, 4) for v in c_g.tolist()],
            "dt_g": [round(v, 4) for v in dtg.tolist()],
            "theta_abs": round(theta.abs().mean().item(), 4),
        }


class DepthAttnRes(nn.Module):
    """Block AttnRes (Kimi/Moonshot 2026) sobre [e, h_1, ..., h_K]."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(width, eps)
        self.query = nn.Parameter(torch.zeros(width))

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(states, dim=0)
        keys = self.norm(stacked).float()
        logits = torch.einsum("d,sbtd->sbt", self.query.float(), keys) / math.sqrt(keys.shape[-1])
        weights = F.softmax(logits, dim=0).unsqueeze(-1).to(stacked.dtype)
        return (weights * stacked).sum(dim=0)


class DenseFFN(nn.Module):
    def __init__(self, width: int, mlp: int, act: str = "swiglu") -> None:
        super().__init__()
        self.act = act
        if act == "swiglu":
            self.gate_proj = nn.Linear(width, mlp, bias=False)
            self.up_proj = nn.Linear(width, mlp, bias=False)
            self.down_proj = nn.Linear(mlp, width, bias=False)
        elif act == "relu2":
            self.gate_proj = None
            self.up_proj = nn.Linear(width, mlp, bias=False)
            self.down_proj = nn.Linear(mlp, width, bias=False)
        else:
            raise ValueError(f"Activación desconocida: {act}")

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.act == "swiglu":
            return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return self.down_proj(F.relu(self.up_proj(h)).square())


class SharedPlusTop1MoEFFN(nn.Module):
    """1 experto compartido + E expertos enrutados top-k (Switch aux-loss, router compartido o por iteración)."""

    def __init__(
        self,
        width: int,
        ffn_size: int,
        n_experts: int = 4,
        act: str = "swiglu",
        iter_router: bool = False,
        max_loops: int = 4,
        top_k: int = 1,
        shared_ffn_size: int | None = None,
    ) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.iter_router = iter_router
        s_ffn = shared_ffn_size if shared_ffn_size is not None else ffn_size
        self.shared = DenseFFN(width, s_ffn, act=act)
        self.experts = nn.ModuleList(DenseFFN(width, ffn_size, act=act) for _ in range(n_experts))
        if iter_router:
            self.router = None
            self.routers = nn.ModuleList(nn.Linear(width, n_experts, bias=False) for _ in range(max_loops))
        else:
            self.router = nn.Linear(width, n_experts, bias=False)
            self.routers = None

    @torch.compiler.disable
    def _dispatch(self, flat_h: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(flat_h)
        if top_idx.ndim == 1:
            tok_idx = torch.arange(flat_h.shape[0], device=flat_h.device)
            exp_flat, w_flat = top_idx, top_w
        else:
            n, k = top_idx.shape
            tok_idx = torch.arange(n, device=flat_h.device).unsqueeze(1).expand(n, k).reshape(-1)
            exp_flat = top_idx.reshape(-1)
            w_flat = top_w.reshape(-1)
        order = torch.argsort(exp_flat)
        tok_sorted = tok_idx.index_select(0, order)
        w_sorted = w_flat.index_select(0, order).unsqueeze(-1)
        counts = torch.bincount(exp_flat, minlength=self.n_experts).tolist()
        h_sorted = flat_h.index_select(0, tok_sorted)
        out_sorted = torch.empty_like(h_sorted)
        offset = 0
        for e_idx, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = offset + cnt
            y = self.experts[e_idx](h_sorted[offset:end])
            out_sorted[offset:end] = (y.float() * w_sorted[offset:end]).to(out_sorted.dtype)
            offset = end
        return out.index_add(0, tok_sorted, out_sorted)

    def forward(self, h: torch.Tensor, iter_idx: int = 0):
        b, t, d = h.shape
        shared_out = self.shared(h)
        flat_h = h.reshape(b * t, d)
        r = self.routers[min(iter_idx, len(self.routers) - 1)] if self.iter_router else self.router
        probs = F.softmax(r(flat_h).float(), dim=-1)
        p_mean = probs.mean(dim=0)
        if self.top_k == 1:
            top_w, top_idx = probs.max(dim=-1)
            frac = F.one_hot(top_idx, self.n_experts).float().mean(dim=0)
        else:
            top_w, top_idx = probs.topk(self.top_k, dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            frac = F.one_hot(top_idx, self.n_experts).float().mean(dim=(0, 1))
        routed_out = self._dispatch(flat_h, top_idx, top_w).view(b, t, d)
        if self.iter_router:
            return shared_out + routed_out, (p_mean, frac)
        aux_loss = self.n_experts * (p_mean * frac).sum()
        return shared_out + routed_out, aux_loss


class DualBigramInput(nn.Module):
    """Doble tabla coprima de bigramas sin colisiones (65521x32 + 65519x32, reset <eos>)."""

    def __init__(self, width: int, p1: int = 65521, p2: int = 65519, dim: int = 32, eos_token_id: int = 1) -> None:
        super().__init__()
        self.p1, self.p2, self.eos_token_id = p1, p2, eos_token_id
        self.pairs_a = nn.Embedding(p1, dim)
        self.pairs_b = nn.Embedding(p2, dim)
        self.gate_a = nn.Linear(width, dim, bias=False)
        self.gate_b = nn.Linear(width, dim, bias=False)
        self.proj = nn.Linear(2 * dim, width, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.pairs_a.weight.device.type == "meta":
            return
        nn.init.normal_(self.pairs_a.weight, 0.0, 0.02)
        nn.init.normal_(self.pairs_b.weight, 0.0, 0.02)
        nn.init.zeros_(self.gate_a.weight)
        nn.init.zeros_(self.gate_b.weight)
        nn.init.normal_(self.proj.weight, 0.0, 0.01)

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        eos = self.eos_token_id
        prev1 = F.pad(idx[:, :-1], (1, 0), value=eos).masked_fill(idx == eos, eos)
        valid = (prev1 != eos) & (idx != eos)
        valid[:, 0] = False
        u_idx = (65599 * idx.to(torch.int64) + prev1.to(torch.int64)) % self.p1
        v_idx = (32771 * prev1.to(torch.int64) + idx.to(torch.int64)) % self.p2
        ea = rms_norm_plain(self.pairs_a(u_idx)) * torch.sigmoid(self.gate_a(x) - 1.5).to(x.dtype)
        eb = rms_norm_plain(self.pairs_b(v_idx)) * torch.sigmoid(self.gate_b(x) - 1.5).to(x.dtype)
        out = self.proj(torch.cat((ea, eb), dim=-1))
        return out * valid.unsqueeze(-1).to(out.dtype)


class LoopV3Block(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        kv_heads: int,
        mlp: int,
        ffn_act: str = "swiglu",
        eps: float = 1e-6,
        use_v_res: bool = True,
        use_gated_attn: bool = True,
        use_xsa: bool = True,
        use_canon_conv: bool = False,
        moe_experts: int = 0,
        moe_ffn_size: int = 1024,
        moe_shared_ffn_size: int | None = None,
        moe_topk: int = 1,
        moe_iter_router: bool = False,
        max_loops: int = 4,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.use_v_res = use_v_res
        self.use_xsa = use_xsa
        self.is_moe = moe_experts > 0

        self.ln1 = RMSNorm(width, eps)
        self.ln2 = RMSNorm(width, eps)
        self.canon = CausalCanonConv(width, k=4) if use_canon_conv else None
        self.q_proj = nn.Linear(width, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, width, bias=False)
        self.gate_attn = nn.Linear(width, heads * self.head_dim, bias=False) if use_gated_attn else None
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)
        if self.is_moe:
            self.ffn = SharedPlusTop1MoEFFN(
                width,
                moe_ffn_size,
                n_experts=moe_experts,
                act=ffn_act,
                iter_router=moe_iter_router,
                max_loops=max_loops,
                top_k=moe_topk,
                shared_ffn_size=moe_shared_ffn_size,
            )
        else:
            self.ffn = DenseFFN(width, mlp, act=ffn_act)
        if use_v_res:
            self.v_mix = nn.Parameter(torch.full((1, kv_heads, 1, 1), -2.0))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        doc_id: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        v0: torch.Tensor | None = None,
        iter_idx: int = 0,
    ):
        b, t, c = x.shape
        h = self.ln1(x)
        if self.canon is not None:
            h = self.canon(h, doc_id)
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v_raw = v
        if self.use_v_res and v0 is not None:
            alpha = torch.sigmoid(self.v_mix).to(v.dtype)
            v = (1.0 - alpha) * v + alpha * v0
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.use_xsa:
            a = apply_xsa(a, v)
        a_flat = a.transpose(1, 2).reshape(b, t, c)
        if self.gate_attn is not None:
            a_flat = a_flat * torch.sigmoid(self.gate_attn(h))
        x = x + self.o_proj(a_flat)
        h2 = self.ln2(x)
        if self.is_moe:
            ffn_out, aux = self.ffn(h2, iter_idx=iter_idx)
            return x + ffn_out, v_raw, aux
        return x + self.ffn(h2), v_raw, None


class LoopV3ForCausalLM(PreTrainedModel):
    config_class = LoopV3Config
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: LoopV3Config) -> None:
        super().__init__(config)
        w, h, kvh, mlp, eps = (
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.intermediate_size,
            config.rms_norm_eps,
        )
        self.emb = nn.Embedding(config.vocab_size, w)

        if config.use_copy_lex:
            self.lag1 = nn.Parameter(torch.full((w,), -2.0))
            self.lag2 = nn.Parameter(torch.full((w,), -3.0)) if config.use_lag2 else None
            self.bigram = DualBigramInput(
                w, p1=config.dual_pair_p1, p2=config.dual_pair_p2, dim=config.dual_pair_dim,
                eos_token_id=config.eos_token_id,
            )
        else:
            self.lag1 = None
            self.lag2 = None
            self.bigram = None

        pc_moe = max(config.moe_experts // 2, config.moe_topk) if (config.moe_all_layers and config.moe_experts > 0) else 0
        self.prelude = nn.ModuleList(
            LoopV3Block(
                w, h, kvh, mlp, ffn_act=config.ffn_act, eps=eps,
                use_v_res=(config.use_v_res and i > 0),
                use_gated_attn=config.use_gated_attn,
                use_xsa=config.use_xsa,
                use_canon_conv=config.use_canon_conv,
                moe_experts=pc_moe,
                moe_ffn_size=config.moe_ffn_size,
                moe_shared_ffn_size=config.moe_shared_ffn_size,
                moe_topk=config.moe_topk,
                moe_iter_router=False,
            )
            for i in range(config.n_prelude)
        )
        self.injection = ConformalLoopInjection(w, num_groups=config.num_groups)
        router_slots = config.max_loops if config.use_elastic_seam else config.num_loops
        self.core = nn.ModuleList(
            LoopV3Block(
                w, h, kvh, mlp, ffn_act=config.ffn_act, eps=eps,
                use_v_res=config.use_v_res,
                use_gated_attn=config.use_gated_attn,
                use_xsa=config.use_xsa,
                use_canon_conv=config.use_canon_conv,
                moe_experts=config.moe_experts,
                moe_ffn_size=config.moe_ffn_size,
                moe_shared_ffn_size=config.moe_shared_ffn_size,
                moe_topk=config.moe_topk,
                moe_iter_router=config.moe_iter_router,
                max_loops=router_slots,
            )
            for _ in range(config.n_core)
        )
        # Costura zero-init para delayed-elastic (P4): en k>0, h = h_prev + tanh(seam[k-1]) * (h_new - h_prev)
        self.elastic_seam = (
            nn.Parameter(torch.zeros(max(config.max_loops - 1, 1), w)) if config.use_elastic_seam else None
        )
        self.coda_attnres = DepthAttnRes(w, eps) if config.use_attnres else None
        self.unet_scale = nn.Parameter(torch.zeros(w)) if config.use_unet_skip else None
        self.coda = nn.ModuleList(
            LoopV3Block(
                w, h, kvh, mlp, ffn_act=config.ffn_act, eps=eps,
                use_v_res=config.use_v_res,
                use_gated_attn=config.use_gated_attn,
                use_xsa=config.use_xsa,
                use_canon_conv=config.use_canon_conv,
                moe_experts=pc_moe,
                moe_ffn_size=config.moe_ffn_size,
                moe_shared_ffn_size=config.moe_shared_ffn_size,
                moe_topk=config.moe_topk,
                moe_iter_router=False,
            )
            for _ in range(config.n_coda)
        )
        self.ln = RMSNorm(w, eps)
        self.lm_head = nn.Linear(w, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.emb.weight

        if config.use_copy_lex:
            self.pointer = nn.Linear(w, 3 * config.copy_dim, bias=False)
            self.copy_gate = nn.Linear(w, 3 if config.use_suffix3 else 1, bias=True)
            if config.use_suffix3:
                self.suffix_feat_w = nn.Parameter(torch.zeros(2))
            else:
                self.suffix_feat_w = None
        else:
            self.pointer = None
            self.copy_gate = None
            self.suffix_feat_w = None

        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._tri: torch.Tensor | None = None
        self._init_all()

    def _init_all(self) -> None:
        if self.emb.weight.device.type == "meta":
            return
        eff_layers = self.config.n_prelude + self.config.n_core * self.config.num_loops + self.config.n_coda
        res_std = 0.02 / math.sqrt(2 * eff_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, 0.0, res_std)
            elif name.endswith("v_mix"):
                nn.init.constant_(p, -2.0)
        for m in self.modules():
            if isinstance(m, CausalCanonConv):
                m.reset_parameters()
        self.injection.reset_parameters()
        if self.elastic_seam is not None:
            nn.init.zeros_(self.elastic_seam)
        if self.coda_attnres is not None:
            nn.init.zeros_(self.coda_attnres.query)
        if self.unet_scale is not None:
            nn.init.zeros_(self.unet_scale)
        if self.lag1 is not None:
            nn.init.constant_(self.lag1, -2.0)
        if self.lag2 is not None:
            nn.init.constant_(self.lag2, -3.0)
        if self.bigram is not None:
            self.bigram.reset_parameters()
        if self.copy_gate is not None:
            nn.init.zeros_(self.copy_gate.weight)
            with torch.no_grad():
                if self.config.use_suffix3:
                    self.copy_gate.bias.copy_(torch.tensor([0.0, -2.0, -2.0], device=self.copy_gate.bias.device))
                else:
                    self.copy_gate.bias.fill_(-2.0)
        if self.suffix_feat_w is not None:
            nn.init.zeros_(self.suffix_feat_w)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.emb.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.emb = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Linear) -> None:
        self.lm_head = value

    def _ensure_caches(self, t: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cos is None or self._cos.device != device or self._cos.shape[0] < t:
            max_len = max(self.config.max_position_embeddings, t)
            self._cos, self._sin = rope_cache(
                max_len, self.config.hidden_size // self.config.num_attention_heads, device, self.config.rope_theta
            )
        if self._tri is None or self._tri.device != device or self._tri.shape[0] < t:
            max_len = max(self.config.max_position_embeddings, t)
            self._tri = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool, device=device))
        return self._cos[:t], self._sin[:t], self._tri[:t, :t]

    def _suffix_continuation(self, ids: torch.Tensor, allowed: torch.Tensor, tri: torch.Tensor):
        """Continuación causal exacta de sufijos 1..4-gram (0 FLOPs matriciales, 100% causal)."""
        t = ids.shape[1]
        strict_prev = allowed & tri.tril(diagonal=-1)
        eq0 = (ids[:, :, None] == ids[:, None, :]) & strict_prev
        m1 = eq0
        w = m1.float()

        def shift_diag(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        same_prev_doc = strict_prev & shift_diag(allowed)
        m2 = m1 & shift_diag(eq0) & same_prev_doc
        w = w + 7.0 * m2.float()
        m3 = m2 & shift_diag(m2) & same_prev_doc
        w = w + 56.0 * m3.float()
        m4 = m3 & shift_diag(m3) & same_prev_doc
        w = w + 448.0 * m4.float()

        denom = w.sum(dim=-1, keepdim=True)
        has_match = denom.squeeze(-1) > 0.0
        cont_w = torch.where(denom > 0.0, w / denom.clamp_min(1.0), torch.zeros_like(w))
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        return cont_w, cont_toks, has_match

    def _suffix_features(self, ids: torch.Tensor, allowed: torch.Tensor, tri: torch.Tensor):
        t = ids.shape[1]
        eos = self.config.eos_token_id
        prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
        strict_prev = allowed & tri.tril(diagonal=-1)
        pair_eq = (ids[:, :, None] == ids[:, None, :]) & (prev1[:, :, None] == prev1[:, None, :]) & strict_prev
        cnt = pair_eq.sum(dim=-1).float()
        f1 = torch.log1p(cnt)
        next_tok = F.pad(ids[:, 1:], (0, 1), value=-1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)
        last_j = (pair_eq.long() * pos_idx[None, None, :]).argmax(dim=-1)
        ref_next = next_tok.gather(-1, last_j)
        agree = (pair_eq & (next_tok[:, None, :] == ref_next[:, :, None])).sum(dim=-1).float()
        f2 = torch.where(cnt > 0, agree / cnt.clamp_min(1.0), torch.zeros_like(cnt))
        return f1, f2

    def _trunk(self, input_ids: torch.Tensor, k_use: int, attention_mask: torch.Tensor | None = None):
        c = self.config
        t = input_ids.shape[1]
        cos, sin, tri = self._ensure_caches(t, input_ids.device)
        eos = c.eos_token_id
        doc_id = (input_ids == eos).cumsum(-1)
        allowed = (doc_id[:, :, None] == doc_id[:, None, :]) & tri
        if attention_mask is not None:
            allowed = allowed & attention_mask[:, :t].bool().unsqueeze(1)
        if c.use_docmask or attention_mask is not None:
            attn_allowed = allowed if c.use_docmask else (tri.unsqueeze(0) & attention_mask[:, :t].bool().unsqueeze(1))
            # Evitar filas todo-False en SDPA bajo padding (evita NaN en lm_eval por lotes)
            empty_rows = ~attn_allowed.any(dim=-1, keepdim=True)
            eye = torch.eye(t, dtype=torch.bool, device=input_ids.device).unsqueeze(0)
            attn_mask = (attn_allowed | (empty_rows & eye)).unsqueeze(1)
        else:
            attn_mask = None

        e = self.emb(input_ids)
        if c.use_copy_lex:
            prev1_x = F.pad(e[:, :-1, :], (0, 0, 1, 0))
            valid1 = (input_ids != eos).unsqueeze(-1).to(e.dtype)
            e = e + torch.sigmoid(self.lag1).to(e.dtype) * prev1_x * valid1
            if self.lag2 is not None and t >= 2:
                prev1_id = F.pad(input_ids[:, :-1], (1, 0), value=eos)
                prev2_x = F.pad(e[:, :-2, :], (0, 0, 2, 0))
                valid2 = ((input_ids != eos) & (prev1_id != eos)).unsqueeze(-1).to(e.dtype)
                e = e + torch.sigmoid(self.lag2).to(e.dtype) * prev2_x * valid2
            e = e + self.bigram(e, input_ids)

        aux_total = e.new_zeros((), dtype=torch.float32)
        n_moe_calls = 0

        v0: torch.Tensor | None = None
        for i, block in enumerate(self.prelude):
            e, v_raw, aux = block(e, cos, sin, doc_id, attn_mask=attn_mask, v0=v0)
            if i == 0:
                v0 = v_raw
            if aux is not None:
                aux_total = aux_total + aux
                n_moe_calls += 1

        h = e
        depth_states: list[torch.Tensor] = [e]
        iter_moe_stats: list[list[tuple[torch.Tensor, torch.Tensor]]] | None = (
            [[] for _ in range(len(self.core))] if (self.config.moe_experts > 0 and self.config.moe_iter_router) else None
        )

        for k in range(k_use):
            h_prev = h
            if k > 0:
                h = self.injection(h, e)
            for blk_i, block in enumerate(self.core):
                h, _, aux = block(h, cos, sin, doc_id, attn_mask=attn_mask, v0=v0, iter_idx=k)
                if aux is not None:
                    if iter_moe_stats is not None:
                        iter_moe_stats[blk_i].append(aux)
                    else:
                        aux_total = aux_total + aux
                        n_moe_calls += 1
            if k > 0 and self.elastic_seam is not None:
                seam = torch.tanh(self.elastic_seam[min(k - 1, self.elastic_seam.shape[0] - 1)]).to(h.dtype)
                h = h_prev + seam * (h - h_prev)
            depth_states.append(h)

        if iter_moe_stats is not None:
            for layer_stats in iter_moe_stats:
                if layer_stats:
                    avg_p = torch.stack([s[0] for s in layer_stats], dim=0).mean(dim=0)
                    avg_f = torch.stack([s[1] for s in layer_stats], dim=0).mean(dim=0)
                    aux_total = aux_total + self.config.moe_experts * (avg_p * avg_f).sum()
                    n_moe_calls += 1

        if self.coda_attnres is not None:
            # En delayed-elastic, atender sobre [h_1..h_K] garantiza preservación exacta de función con seam==0
            states_for_res = depth_states[1:] if self.elastic_seam is not None else depth_states
            if len(states_for_res) > 1:
                h = self.coda_attnres(states_for_res)

        if self.unet_scale is not None:
            h = h + self.unet_scale.to(h.dtype) * e

        for block in self.coda:
            h, _, aux = block(h, cos, sin, doc_id, attn_mask=attn_mask, v0=v0)
            if aux is not None:
                aux_total = aux_total + aux
                n_moe_calls += 1

        h_final = self.ln(h)
        logits_vocab = self.lm_head(h_final)
        moe_aux = aux_total / max(n_moe_calls, 1)
        return h_final, logits_vocab, allowed, tri, doc_id, moe_aux

    def _copy_distributions(
        self,
        h_final: torch.Tensor,
        input_ids: torch.Tensor,
        allowed: torch.Tensor,
        tri: torch.Tensor,
        doc_id: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ):
        c = self.config
        b, t, _ = h_final.shape
        not_eos_src = (input_ids != c.eos_token_id).unsqueeze(1)
        copy_allowed = allowed & not_eos_src
        has_copy = copy_allowed.any(dim=-1, keepdim=True)

        pq, pbefore, pcurr = self.pointer(h_final).chunk(3, dim=-1)
        prev_before = F.pad(pbefore[:, :-1], (0, 0, 1, 0))
        same_prev = F.pad(doc_id[:, 1:] == doc_id[:, :-1], (1, 0), value=False)
        if attention_mask is not None:
            same_prev = same_prev & F.pad(attention_mask[:, :-1].bool(), (1, 0), value=False)
        pkey = pcurr + prev_before * same_prev.unsqueeze(-1).to(pcurr.dtype)
        score = (rms_norm_plain(pq) @ rms_norm_plain(pkey).mT).float() * (c.pointer_scale / math.sqrt(c.copy_dim))
        score = score.masked_fill(~copy_allowed, float("-inf"))
        null_col = torch.zeros((b, t, 1), device=score.device, dtype=torch.float32)
        full_copy = torch.cat([score, null_col], dim=-1).softmax(dim=-1)
        copy_w = full_copy[..., :-1] * has_copy.float()
        null_mass = torch.where(has_copy.squeeze(-1), full_copy[..., -1], torch.ones((b, t), device=score.device))

        if c.use_suffix3:
            cont_w, cont_toks, has_match = self._suffix_continuation(input_ids, copy_allowed, tri)
            r_logits = self.copy_gate(h_final).float()
            f1, f2 = self._suffix_features(input_ids, copy_allowed, tri)
            suf_bonus = f1 * self.suffix_feat_w[0].float() + f2 * self.suffix_feat_w[1].float()
            r_logits = r_logits + torch.stack([torch.zeros_like(suf_bonus), torch.zeros_like(suf_bonus), suf_bonus], dim=-1)
            r_logits = r_logits.masked_fill(
                torch.stack([torch.zeros_like(has_match), torch.zeros_like(has_match), ~has_match], dim=-1),
                float("-inf"),
            )
            mix_probs = r_logits.softmax(dim=-1)
            return copy_w, null_mass, mix_probs, (cont_w, cont_toks)

        gate = self.copy_gate(h_final).squeeze(-1).float()
        return copy_w, null_mass, gate, None

    def compute_loss(self, input_ids: torch.Tensor, targets: torch.Tensor, num_loops: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Pérdida exacta de entrenamiento (evita materializar scatter [B,T,V] en modo copy)."""
        c = self.config
        k_use = c.num_loops if num_loops is None else num_loops
        h_final, logits_vocab, allowed, tri, doc_id, moe_aux = self._trunk(input_ids, k_use)
        logits_f = logits_vocab.float()

        if not c.use_copy_lex:
            nll = F.cross_entropy(logits_f.flatten(0, 1), targets.flatten())
            loss = nll
            if c.moe_experts > 0:
                loss = loss + c.moe_aux_weight * moe_aux
            if c.z_loss_weight > 0.0:
                loss = loss + c.z_loss_weight * logits_f.logsumexp(-1).square().mean()
            return loss, nll.detach()

        copy_w, null_mass, gate_or_mix, suffix_pkg = self._copy_distributions(h_final, input_ids, allowed, tri, doc_id)
        log_z = logits_f.logsumexp(-1)
        ce = log_z - logits_f.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        match_copy = (copy_w * (input_ids[:, None, :] == targets[:, :, None])).sum(-1)

        if suffix_pkg is not None:
            cont_w, cont_toks = suffix_pkg
            match_suf = (cont_w * (cont_toks[:, None, :] == targets[:, :, None])).sum(-1)
            w_gen = (gate_or_mix[..., 0] + gate_or_mix[..., 1] * null_mass).clamp_min(1e-30)
            w_cpy = gate_or_mix[..., 1]
            w_suf = gate_or_mix[..., 2]
            log_p_gen = w_gen.log() - ce
            log_p_ext = (w_cpy * match_copy + w_suf * match_suf).clamp_min(1e-30).log()
            tok_nll = -torch.logaddexp(log_p_gen, log_p_ext)
        else:
            g_sig = gate_or_mix.sigmoid()
            p0_w = (1.0 - g_sig + g_sig * null_mass).clamp_min(1e-30)
            tok_nll = -torch.logaddexp(p0_w.log() - ce, F.logsigmoid(gate_or_mix) + match_copy.clamp_min(1e-30).log())

        nll = tok_nll.mean()
        loss = nll
        if c.moe_experts > 0:
            loss = loss + c.moe_aux_weight * moe_aux
        if c.z_loss_weight > 0.0:
            loss = loss + c.z_loss_weight * log_z.square().mean()
        return loss, nll.detach()

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        num_loops: int | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config
        k_use = c.num_loops if num_loops is None else num_loops
        h_final, logits_vocab, allowed, tri, doc_id, _ = self._trunk(input_ids, k_use, attention_mask=attention_mask)
        if not c.use_copy_lex:
            return logits_vocab

        copy_w, null_mass, gate_or_mix, suffix_pkg = self._copy_distributions(
            h_final, input_ids, allowed, tri, doc_id, attention_mask=attention_mask
        )
        p_vocab = F.softmax(logits_vocab.float(), dim=-1)
        src_ids = input_ids.unsqueeze(1).expand(-1, input_ids.size(1), -1)

        if suffix_pkg is not None:
            cont_w, cont_toks = suffix_pkg
            w_gen = (gate_or_mix[..., 0] + gate_or_mix[..., 1] * null_mass).unsqueeze(-1)
            probs = w_gen * p_vocab
            probs.scatter_add_(-1, src_ids, gate_or_mix[..., 1:2] * copy_w)
            cont_ids = cont_toks.unsqueeze(1).expand(-1, input_ids.size(1), -1)
            probs.scatter_add_(-1, cont_ids, gate_or_mix[..., 2:3] * cont_w)
        else:
            g_sig = gate_or_mix.sigmoid()
            p0_w = (1.0 - g_sig + g_sig * null_mass).unsqueeze(-1)
            probs = p0_w * p_vocab
            probs.scatter_add_(-1, src_ids, g_sig.unsqueeze(-1) * copy_w)
        return probs.clamp_min(1e-30).log()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        num_loops: int | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        logits = self.forward_logits(input_ids, num_loops=num_loops, attention_mask=attention_mask)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def n_params(model: LoopV3ForCausalLM) -> int:
    return sum(p.numel() for p in set(model.parameters()))


def _block_active_params(block: LoopV3Block) -> int:
    if not block.is_moe:
        return sum(p.numel() for p in block.parameters())
    # Activos por token: atención + normas + canon + 1 router + 1 experto compartido + top_k expertos enrutados
    total = sum(p.numel() for p in block.parameters())
    all_routed = sum(p.numel() for p in block.ffn.experts.parameters())
    one_routed = sum(p.numel() for p in block.ffn.experts[0].parameters())
    top_k = getattr(block.ffn, "top_k", 1)
    extra_routers = 0
    if block.ffn.iter_router and block.ffn.routers is not None and len(block.ffn.routers) > 1:
        extra_routers = (len(block.ffn.routers) - 1) * block.ffn.routers[0].weight.numel()
    return total - all_routed + top_k * one_routed - extra_routers


def n_executed_params(model: LoopV3ForCausalLM, avg_loops: float) -> int:
    head_p = 0 if model.config.tie_word_embeddings else model.lm_head.weight.numel()
    emb_ln = model.emb.weight.numel() + head_p + sum(p.numel() for p in model.ln.parameters())
    pre_p = sum(_block_active_params(b) for b in model.prelude)
    core_p = sum(_block_active_params(b) for b in model.core)
    inj_p = sum(p.numel() for p in model.injection.parameters())
    attnres_p = sum(p.numel() for p in model.coda_attnres.parameters()) if model.coda_attnres is not None else 0
    seam_p = model.elastic_seam.numel() if model.elastic_seam is not None else 0
    unet_p = model.unet_scale.numel() if model.unet_scale is not None else 0
    coda_p = sum(_block_active_params(b) for b in model.coda)
    lex_p = 0
    if model.lag1 is not None:
        lex_p += model.lag1.numel()
    if model.lag2 is not None:
        lex_p += model.lag2.numel()
    if model.bigram is not None:
        # Tablas de lookup = 0 FLOPs matriciales; se cuentan gate_a, gate_b y proj
        lex_p += (
            model.bigram.gate_a.weight.numel()
            + model.bigram.gate_b.weight.numel()
            + model.bigram.proj.weight.numel()
        )
    if model.pointer is not None:
        lex_p += sum(p.numel() for p in model.pointer.parameters())
    if model.copy_gate is not None:
        lex_p += sum(p.numel() for p in model.copy_gate.parameters())
    inj_calls = max(avg_loops - 1.0, 0.0)
    return int(round(emb_ln + pre_p + avg_loops * core_p + inj_calls * inj_p + attnres_p + seam_p + unet_p + coda_p + lex_p))
