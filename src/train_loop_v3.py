#!/usr/bin/env python3
"""Entrenador unificado para la campaña nocturna LoopV3 (estrictamente <= 500M tokens y <= 2.929e17 FLOPs).

Soporta:
  - Optimizadores: `muon` (Moonlight) y `normuon` (NorMuon V4 con v^-0.25, polish NS, Cautious WD y cap 2%)
  - Calendarios: `wsd_linear` y `wsd_sqrt` (1 - sqrt(u))
  - WeightEMA (guarda ck_100 y ck_100_ema)
  - Modo fijo (`--loops K`) o Delayed-Elastic (`--delayed-elastic --warmup-frac 0.50 --max-loops 4`)
  - Limpieza automática de `resume.pt` al terminar (`--rm-resume-after`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from modeling_loop_v3 import (
    LoopV3Config,
    LoopV3ForCausalLM,
    n_executed_params,
    n_params,
)

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "acb9580fccaf6e2a7994126c39fdbd49d94bcf63/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
STAGES = {
    "minigolfo": {"flops_budget": 6 * 97_638_912 * 499_968_000, "max_tokens": 500_000_000, "ficheros": 1},
    "golfo": {"flops_budget": 6 * 97_638_912 * 2_000_000_000, "max_tokens": 2_000_000_000, "ficheros": 4},
}
VOCAB, CTX, SEED = 16384, 1000, 101
CLIP = 1.0
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def orthogonalize_ns(g: torch.Tensor, steps: int = 5, refine: bool = False) -> torch.Tensor:
    tall = g.shape[0] > g.shape[1]
    x = g.mT if tall else g
    if x.is_cuda:
        x = x.bfloat16()
    x = x / x.norm().clamp(min=1e-7)
    for i in range(steps):
        if refine and i == steps - 1:
            a, b, c = 1.875, -1.25, 0.375
        else:
            a, b, c = 3.4445, -4.7750, 2.0315
        gram = x @ x.mT
        poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, poly, x, beta=a)
    return (x.mT if tall else x).to(g.dtype)


class MuonMoonlight(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.012, momentum: float = 0.95, wd: float = 0.04, ns_steps: int = 5) -> None:
        super().__init__(params, dict(lr=lr, momentum=momentum, wd=wd, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, beta, wd, ns = group["lr"], group["momentum"], group["wd"], group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"]
                buf.mul_(beta).add_(g)
                upd = g.add(buf, alpha=beta)
                orth = orthogonalize_ns(upd, steps=ns, refine=False)
                scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)


class NorMuonV4(torch.optim.Optimizer):
    """NorMuon V4 con polish NS, v^-0.25 por fila/columna, momento adaptativo, cap 2% y Cautious WD."""

    def __init__(
        self,
        params,
        lr: float = 0.010,
        momentum: float = 0.95,
        wd: float = 0.04,
        ns_steps: int = 5,
        beta2: float = 0.95,
        strength: float = 0.5,
        adapt: float = 0.05,
        max_ratio: float = 0.02,
    ) -> None:
        super().__init__(
            params,
            dict(lr=lr, momentum=momentum, wd=wd, ns_steps=ns_steps, beta2=beta2, strength=strength, adapt=adapt, max_ratio=max_ratio),
        )

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, base_m, wd = group["lr"], group["momentum"], group["wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                columns = p.size(0) > p.size(1)
                if not st:
                    st["buf"] = torch.zeros_like(p)
                    st["var"] = p.new_zeros((1, p.size(1)) if columns else (p.size(0), 1))
                buf = st["buf"]
                if group["adapt"]:
                    gn = torch.linalg.vector_norm(grad)
                    bn = torch.linalg.vector_norm(buf)
                    cos = (grad * buf).sum() / (gn * bn).clamp_min(1e-30)
                    mom = (base_m + group["adapt"] * cos.clamp(-1.0, 0.0)).clamp_min(0.0)
                else:
                    mom = base_m
                buf.lerp_(grad, 1.0 - mom)
                direction = grad.lerp(buf, mom)
                update = orthogonalize_ns(direction, steps=group["ns_steps"], refine=True)
                gain = lr * 0.2 * math.sqrt(max(p.shape))

                var = st["var"]
                u_v, g_v, v_v, p_v = (update.T, grad.T, var.T, p.T) if columns else (update, grad, var, p)
                v_v.lerp_(g_v.square().mean(dim=-1, keepdim=True), 1.0 - group["beta2"])
                target = torch.linalg.vector_norm(u_v)
                if group["max_ratio"] and gain > 0:
                    limit = torch.linalg.vector_norm(p_v) * (group["max_ratio"] / gain)
                    target = torch.where(limit > 0, target.minimum(limit), target)
                if group["strength"]:
                    floor = v_v.mean() * 1e-4
                    denom = v_v.maximum(floor).clamp_min_(1e-30).pow_(0.5 * group["strength"])
                    u_v.div_(denom)
                u_v.mul_(target / torch.linalg.vector_norm(u_v).clamp_min(1e-30))

                # Cautious Weight Decay: decae solo donde el signo del peso coincide con el de la actualización
                if wd > 0.0:
                    cwd_mask = (p * update > 0).to(p.dtype)
                    p.add_(p * cwd_mask, alpha=-lr * wd)
                p.add_(update, alpha=-gain)


class AdEMAMix(torch.optim.Optimizer):
    """AdEMAMix (Pagliardini et al., ICLR 2025): Dual-timescale momentum para tablas/normas/routers."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float, float] = (0.9, 0.99, 0.999),
        alpha: float = 5.0,
        t_alpha_beta3: int = 3900,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            alpha=alpha,
            t_alpha_beta3=max(int(t_alpha_beta3), 1),
            eps=eps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2, b3_target = group["betas"]
            alpha_target = group["alpha"]
            t_warm = group["t_alpha_beta3"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.float()
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m1"] = torch.zeros_like(grad)
                    st["m2"] = torch.zeros_like(grad)
                    st["v"] = torch.zeros_like(grad)
                st["step"] += 1
                t = st["step"]
                frac = min(t / t_warm, 1.0)
                alpha_t = alpha_target * frac
                b3_t = b1 + (b3_target - b1) * frac

                m1, m2, v = st["m1"], st["m2"], st["v"]
                m1.mul_(b1).add_(grad, alpha=1.0 - b1)
                m2.mul_(b3_t).add_(grad, alpha=1.0 - b3_t)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)

                bc1 = 1.0 - b1**t
                bc2 = 1.0 - b2**t
                denom = (v / bc2).sqrt_().add_(eps)
                upd = (m1 / bc1 + alpha_t * m2) / denom

                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)


class WeightEMA:
    def __init__(self, model: torch.nn.Module, min_alpha: float = 0.005) -> None:
        self.min_alpha = float(min_alpha)
        self.step_count = 0
        self.shadow: dict[str, torch.Tensor] = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.step_count += 1
        alpha = max(1.0 / self.step_count, self.min_alpha)
        for k, v in model.state_dict().items():
            self.shadow[k].lerp_(v.detach().float(), alpha)

    def apply_to(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            model.load_state_dict({k: self.shadow[k].to(v.dtype) for k, v in model.state_dict().items()})
        return backup


def load_rows(stage: str) -> np.ndarray:
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(
            DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION
        )
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_scale_at(step: int, total: int, warmup_steps: int, cooldown_ratio: float, floor: float, sched: str) -> float:
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    cooldown_steps = max(int(round(total * cooldown_ratio)), 1)
    decay_start = max(total - cooldown_steps, warmup_steps)
    if step < decay_start:
        return 1.0
    u = min(1.0, max(0.0, (step - decay_start) / max(total - decay_start - 1, 1)))
    if sched == "wsd_sqrt":
        return floor + (1.0 - floor) * (1.0 - math.sqrt(u))
    return floor + (1.0 - floor) * (1.0 - u)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_tokenizer_path(user_path: Path | None = None) -> Path:
    """Valida el tokenizador oficial (SHA-256) al arrancar; si falta, lo descarga de cervanteslabs/parametro-golfo."""
    if user_path is not None:
        if not user_path.exists():
            raise FileNotFoundError(f"No existe el fichero de tokenizador indicado: {user_path}")
        return user_path
    local_default = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    if not local_default.exists():
        local_default.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_default.with_suffix(".json.tmp")
        urllib.request.urlretrieve(TOKENIZER_URL, tmp)
        digest = _sha256_file(tmp)
        if digest != TOKENIZER_SHA256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 inesperado al descargar tokenizer.json: {digest} != {TOKENIZER_SHA256}"
            )
        tmp.replace(local_default)
    else:
        digest = _sha256_file(local_default)
        if digest != TOKENIZER_SHA256:
            raise RuntimeError(
                f"SHA-256 inesperado en {local_default}: {digest} != {TOKENIZER_SHA256}"
            )
    return local_default


def save_hf(net: LoopV3ForCausalLM, out: Path, tok_path: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    net.config.auto_map = {
        "AutoConfig": "modeling_loop_v3.LoopV3Config",
        "AutoModelForCausalLM": "modeling_loop_v3.LoopV3ForCausalLM",
    }
    net.save_pretrained(out)
    shutil.copy2(Path(__file__).resolve().parent / "modeling_loop_v3.py", out / "modeling_loop_v3.py")
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=None, help="Ruta a tokenizer.json (por defecto local o HF Hub)")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--microbatch", type=int, default=12)
    ap.add_argument("--pasos", type=int)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--rm-resume-after", action="store_true")
    ap.add_argument("--save-final-only", action="store_true")
    # Arquitectura
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv-heads", type=int, default=6)
    ap.add_argument("--mlp", type=int, default=2048)
    ap.add_argument("--act", choices=["swiglu", "relu2"], default="swiglu")
    ap.add_argument("--prelude", type=int, default=2)
    ap.add_argument("--core", type=int, default=4)
    ap.add_argument("--coda", type=int, default=2)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--max-loops", type=int, default=4)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--docmask", action="store_true")
    ap.add_argument("--canon-conv", action="store_true")
    ap.add_argument("--unet-skip", action="store_true")
    ap.add_argument("--moe-experts", type=int, default=0)
    ap.add_argument("--moe-ffn", type=int, default=1024)
    ap.add_argument("--moe-shared-ffn", type=int, default=None)
    ap.add_argument("--moe-topk", type=int, default=1)
    ap.add_argument("--iter-router", action="store_true")
    ap.add_argument("--moe-all-layers", action="store_true")
    ap.add_argument("--ademamix", action="store_true")
    ap.add_argument("--copy-lex", action="store_true")
    ap.add_argument("--suffix3", action="store_true")
    ap.add_argument("--z-loss", type=float, default=1e-4)
    # Delayed elastic
    ap.add_argument("--delayed-elastic", action="store_true")
    ap.add_argument("--warmup-frac", type=float, default=0.50)
    # Optimizador y calendario
    ap.add_argument("--opt", choices=["muon", "normuon"], default="muon")
    ap.add_argument("--schedule", choices=["wsd_linear", "wsd_sqrt"], default="wsd_linear")
    ap.add_argument("--muon-lr", type=float, default=0.012)
    ap.add_argument("--emb-lr", type=float, default=0.008)
    ap.add_argument("--head-lr", type=float, default=0.002)
    ap.add_argument("--norm-lr", type=float, default=0.004)
    ap.add_argument("--muon-wd", type=float, default=0.04)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--cooldown-ratio", type=float, default=0.45)
    ap.add_argument("--floor", type=float, default=0.02)
    ap.add_argument("--ema-alpha", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    else:
        rank, local_rank, world_size = 0, 0, 1
    is_main = rank == 0

    assert args.batch % (args.microbatch * world_size) == 0, "batch debe ser múltiplo de microbatch * world_size"
    if args.delayed_elastic:
        assert (args.batch // (args.microbatch * world_size)) % args.max_loops == 0, "n_chunks debe ser múltiplo de max_loops"
    if args.iter_router and args.moe_experts <= 0:
        raise ValueError("--iter-router requiere --moe-experts > 0")
    if args.moe_experts > 0 and not (1 <= args.moe_topk <= args.moe_experts):
        raise ValueError(f"--moe-topk ({args.moe_topk}) debe estar en [1, --moe-experts={args.moe_experts}]")
    max_loops_eff = max(args.max_loops, args.loops)

    # Resolver y validar el tokenizador al inicio (evita fallar en el primer checkpoint)
    tok_path: Path | None = None
    if is_main:
        tok_path = resolve_tokenizer_path(args.tokenizer)
    if ddp:
        dist.barrier()
    if tok_path is None:
        tok_path = resolve_tokenizer_path(args.tokenizer)

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.cache_size_limit = max(16, args.max_loops + 4)

    cfg = LoopV3Config(
        vocab_size=VOCAB,
        hidden_size=args.width,
        num_attention_heads=args.heads,
        num_key_value_heads=args.kv_heads,
        intermediate_size=args.mlp,
        ffn_act=args.act,
        n_prelude=args.prelude,
        n_core=args.core,
        n_coda=args.coda,
        num_loops=args.loops,
        max_loops=max_loops_eff,
        num_groups=args.groups,
        use_attnres=True,
        use_v_res=True,
        use_unet_skip=args.unet_skip,
        use_gated_attn=True,
        use_xsa=True,
        use_docmask=args.docmask,
        use_canon_conv=args.canon_conv,
        use_elastic_seam=args.delayed_elastic,
        moe_experts=args.moe_experts,
        moe_ffn_size=args.moe_ffn,
        moe_shared_ffn_size=args.moe_shared_ffn,
        moe_topk=args.moe_topk,
        moe_iter_router=args.iter_router,
        moe_all_layers=args.moe_all_layers,
        use_copy_lex=args.copy_lex,
        use_dual_bigram=True,
        use_lag2=True,
        use_suffix3=args.suffix3,
        z_loss_weight=args.z_loss if args.copy_lex else 0.0,
        max_position_embeddings=CTX,
        tie_word_embeddings=True,
    )
    device = torch.device("cuda", local_rank)
    net = LoopV3ForCausalLM(cfg).to(device)
    net._ensure_caches(CTX, device)

    unique_p = n_params(net)
    if args.delayed_elastic:
        ex1 = n_executed_params(net, 1.0)
        ex_el = n_executed_params(net, (1 + args.max_loops) / 2.0)
        exec_p = int(round(args.warmup_frac * ex1 + (1.0 - args.warmup_frac) * ex_el))
    else:
        exec_p = n_executed_params(net, float(args.loops))

    stage_cfg = STAGES[args.etapa]
    if args.pasos is not None:
        total = args.pasos
    else:
        # Margen conservador para atención causal de CopyHead (~1.5e14) + estrictamente <= 500M tokens
        budget = stage_cfg["flops_budget"] - (200_000_000_000_000 if args.copy_lex else 0)
        max_tokens = budget // (6 * exec_p)
        total = min(max_tokens, stage_cfg["max_tokens"]) // (args.batch * CTX)

    warmup_k1_steps = int(round(total * args.warmup_frac)) if args.delayed_elastic else 0
    if args.delayed_elastic:
        actual_exec_p = int(round((warmup_k1_steps * ex1 + (total - warmup_k1_steps) * ex_el) / max(total, 1)))
    else:
        actual_exec_p = exec_p

    if is_main:
        rows = load_rows(args.etapa)
    if ddp:
        dist.barrier()
    if not is_main:
        rows = load_rows(args.etapa)
    assert len(rows) >= total * args.batch
    if is_main:
        print(
            f"[LoopV3 | opt={args.opt} | ademamix={args.ademamix} | ddp={world_size}x | copy={args.copy_lex} | "
            f"suf3={args.suffix3} | moe={args.moe_experts} (all={args.moe_all_layers}) | docmask={args.docmask} | canon={args.canon_conv}] "
            f"d={args.width} {args.prelude}+{args.core}x{args.loops}+{args.coda} ({args.act}, mlp={args.mlp}) | "
            f"unique={unique_p:,} | exec={actual_exec_p:,} | batch={args.batch} | steps={total} ({total * args.batch * CTX:,} tok)",
            flush=True,
        )

    loss_fn = net.compute_loss if args.no_compile else torch.compile(net.compute_loss)

    muon_params, emb_params, head_2d, norm_params = [], [], [], []
    seen: set[int] = set()
    for name, p in net.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if name in ("emb.weight", "bigram.pairs_a.weight", "bigram.pairs_b.weight"):
            emb_params.append(p)
        elif (
            name.startswith(("pointer.", "copy_gate.", "bigram."))
            or name.endswith("router.weight")
            or ".routers." in name
        ):
            if p.ndim >= 2:
                head_2d.append(p)
            else:
                norm_params.append(p)
        elif p.ndim == 2 and not name.endswith(("canon.weight", "elastic_seam")):
            muon_params.append(p)
        else:
            norm_params.append(p)
    assert len(seen) == len(set(net.parameters()))

    if args.opt == "normuon":
        opt_muon = NorMuonV4(muon_params, lr=args.muon_lr, momentum=0.85, wd=args.muon_wd)
    else:
        opt_muon = MuonMoonlight(muon_params, lr=args.muon_lr, momentum=0.85, wd=args.muon_wd)

    adam_groups = [
        {"params": emb_params, "lr": args.emb_lr, "base_lr": args.emb_lr, "weight_decay": 0.0},
        {"params": norm_params, "lr": args.norm_lr, "base_lr": args.norm_lr, "weight_decay": 0.0},
    ]
    if head_2d:
        adam_groups.append({"params": head_2d, "lr": args.head_lr, "base_lr": args.head_lr, "weight_decay": 0.01})
    if args.ademamix:
        opt_adam = AdEMAMix(
            adam_groups,
            betas=(0.9, 0.99, 0.999),
            alpha=5.0,
            t_alpha_beta3=max(int(round(0.25 * total)), 1),
        )
    else:
        opt_adam = torch.optim.AdamW(adam_groups, betas=(0.9, 0.99), fused=True)
    ema = WeightEMA(net, min_alpha=args.ema_alpha) if is_main else None

    out = args.salida
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
    if ddp:
        dist.barrier()
    start, elapsed, resume = 0, 0.0, out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["total"] == total
        net.load_state_dict(state["model"])
        opt_muon.load_state_dict(state["opt_muon"])
        opt_adam.load_state_dict(state["opt_adam"])
        if is_main and ema is not None:
            ema.step_count = state["ema_step"]
            for k, v in state["ema_shadow"].items():
                ema.shadow[k].copy_(v.to(device))
        start, elapsed = state["step"], state["elapsed"]

    cuts = {total: 100} if args.save_final_only else {round(total * f): round(f * 100) for f in CHECKPOINTS}
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device=device), 0
    log_every = 100
    all_unique_params = list({id(p): p for p in net.parameters()}.values())
    per_rank = args.batch // world_size

    log = open(out / "log.jsonl", "a", encoding="utf-8") if is_main else None
    try:
        for step in range(start, total):
            batch_all = torch.from_numpy(rows[step * args.batch : (step + 1) * args.batch].astype(np.int64))
            batch = batch_all[rank * per_rank : (rank + 1) * per_rank]
            scale = lr_scale_at(step, total, args.warmup_steps, args.cooldown_ratio, args.floor, args.schedule)
            mom = 0.85 + 0.10 * min(step / 100.0, 1.0)
            for g in opt_muon.param_groups:
                g["lr"] = args.muon_lr * scale
                g["momentum"] = mom
            for g in opt_adam.param_groups:
                g["lr"] = g["base_lr"] * scale
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            in_elastic = args.delayed_elastic and step >= warmup_k1_steps
            for i, chunk in enumerate(batch.split(args.microbatch)):
                if args.delayed_elastic:
                    k_use = ((i % args.max_loops) + 1) if in_elastic else 1
                else:
                    k_use = args.loops
                chunk = chunk.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, nll = loss_fn(chunk[:, :-1], chunk[:, 1:], k_use)
                (loss * len(chunk) / len(batch)).backward()
                window += nll * len(chunk) / len(batch)

            if ddp:
                # Sincronizar qué parámetros recibieron gradiente real en al menos un rank
                has_grad = torch.tensor(
                    [1 if p.grad is not None else 0 for p in all_unique_params],
                    dtype=torch.int32,
                    device=device,
                )
                dist.all_reduce(has_grad, op=dist.ReduceOp.MAX)
                active_mask = has_grad.tolist()
                handles = []
                for p, is_active in zip(all_unique_params, active_mask):
                    if not is_active:
                        continue
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    handles.append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True))
                for h in handles:
                    h.wait()

            torch.nn.utils.clip_grad_norm_(all_unique_params, CLIP)
            opt_muon.step()
            opt_adam.step()
            if is_main and ema is not None:
                ema.update(net)

            done, steps_in_window = step + 1, steps_in_window + 1
            if done % log_every == 0 or done == total:
                if ddp:
                    dist.all_reduce(window, op=dist.ReduceOp.AVG)
                mean = window.item() / steps_in_window
                if not math.isfinite(mean):
                    raise RuntimeError(f"pérdida no finita en el paso {done}")
                if is_main:
                    tps = steps_in_window * args.batch * CTX / (time.time() - mark)
                    line = {
                        "paso": done,
                        "tokens": done * args.batch * CTX,
                        "perdida": round(mean, 4),
                        "lr_scale": round(scale, 4),
                        "rot": net.injection.stats(),
                        "tokens_por_s": round(tps),
                    }
                    print(json.dumps(line), file=log, flush=True)
                    print(line, flush=True)
                window, steps_in_window, mark = torch.zeros((), device=device), 0, time.time()

            if done in cuts:
                if is_main:
                    save_hf(net, out / f"ck_{cuts[done]:03d}", tok_path)
                    if cuts[done] == 100 and ema is not None:
                        backup = ema.apply_to(net)
                        save_hf(net, out / "ck_100_ema", tok_path)
                        net.load_state_dict(backup)
                    if not (args.rm_resume_after and done == total):
                        torch.save(
                            {
                                "model": net.state_dict(),
                                "opt_muon": opt_muon.state_dict(),
                                "opt_adam": opt_adam.state_dict(),
                                "ema_step": ema.step_count if ema is not None else 0,
                                "ema_shadow": {k: v.cpu() for k, v in ema.shadow.items()} if ema is not None else {},
                                "step": done,
                                "total": total,
                                "elapsed": elapsed + time.time() - t0,
                            },
                            resume,
                        )
                    elif resume.exists():
                        resume.unlink()
                    print("checkpoint", done * args.batch * CTX, flush=True)
                if ddp:
                    dist.barrier()
    finally:
        if log is not None:
            log.close()

    if is_main:
        seconds = elapsed + time.time() - t0
        tokens = total * args.batch * CTX
        gpu_name = torch.cuda.get_device_name(0)
        summary = {
            "etapa": args.etapa,
            "parcial": args.pasos is not None,
            "semilla": args.seed,
            "optimizador": f"{args.opt}+{'ademamix' if args.ademamix else 'adamw'}+{args.schedule}+ema",
            "copy_lex": args.copy_lex,
            "suffix3": args.suffix3,
            "docmask": args.docmask,
            "canon_conv": args.canon_conv,
            "moe_experts": args.moe_experts,
            "moe_topk": args.moe_topk,
            "moe_ffn": args.moe_ffn,
            "moe_shared_ffn": args.moe_shared_ffn,
            "iter_router": args.iter_router,
            "moe_all_layers": args.moe_all_layers,
            "unet_skip": args.unet_skip,
            "loops": args.loops,
            "max_loops": max_loops_eff,
            "delayed_elastic": args.delayed_elastic,
            "arquitectura": f"loop_v3_d{args.width}_{args.prelude}+{args.core}x{args.loops}+{args.coda}_{args.act}_mlp{args.mlp}",
            "parametros_totales": unique_p,
            "parametros_ejecutados": actual_exec_p,
            "batch": args.batch,
            "tokens": tokens,
            "flops_6nd_ejecutados": 6 * actual_exec_p * tokens,
            "rot_final": net.injection.stats(),
            "gpu": f"{world_size}x {gpu_name}" if world_size > 1 else gpu_name,
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world_size / 3600, 2),
            "tokens_por_s": round(tokens / seconds),
            "vram_max_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(summary, flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
