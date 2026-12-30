"""Tests de humo, validación y equivalencia para LoopV3ForCausalLM, NorMuonV4 y AdEMAMix."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from modeling_loop_v3 import LoopV3Config, LoopV3ForCausalLM, n_executed_params, n_params  # noqa: E402
from train_loop_v3 import AdEMAMix, NorMuonV4  # noqa: E402


def _base_cfg(**overrides) -> LoopV3Config:
    kw = dict(
        vocab_size=256,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        ffn_act="relu2",
        n_prelude=1,
        n_core=2,
        n_coda=1,
        num_loops=2,
        max_loops=4,
        num_groups=2,
        use_attnres=True,
        use_v_res=True,
        use_unet_skip=True,
        use_gated_attn=True,
        use_xsa=True,
        use_docmask=True,
        use_canon_conv=True,
        use_copy_lex=False,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    kw.update(overrides)
    return LoopV3Config(**kw)


def test_forward_backward_all_variants() -> None:
    torch.manual_seed(0)
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))

    variants = [
        ("dense_k1", dict(n_core=4, num_loops=1, moe_experts=0)),
        ("loop_pure_k2", dict(n_core=2, num_loops=2, moe_experts=0)),
        ("loop_moe4_shared", dict(n_core=2, num_loops=2, moe_experts=4, moe_ffn_size=64, moe_iter_router=False)),
        ("loop_moe4_iter_router", dict(n_core=2, num_loops=2, moe_experts=4, moe_ffn_size=64, moe_iter_router=True)),
        (
            "loop_moe8_top2_iter_router",
            dict(
                n_core=2,
                num_loops=2,
                moe_experts=8,
                moe_ffn_size=32,
                moe_shared_ffn_size=64,
                moe_topk=2,
                moe_iter_router=True,
            ),
        ),
        (
            "loop_moe_all_layers_copy_suf3",
            dict(
                n_core=2,
                num_loops=2,
                moe_experts=4,
                moe_ffn_size=32,
                moe_shared_ffn_size=64,
                moe_topk=2,
                moe_iter_router=True,
                moe_all_layers=True,
                use_copy_lex=True,
                use_suffix3=True,
            ),
        ),
    ]

    for name, kw in variants:
        m = LoopV3ForCausalLM(_base_cfg(**kw))
        loss, ce = m.compute_loss(x, y)
        assert torch.isfinite(loss) and torch.isfinite(ce), f"{name}: non-finite loss"
        loss.backward()
        ep = n_executed_params(m, float(m.config.num_loops))
        up = n_params(m)
        assert ep > 0 and up > 0, f"{name}: invalid param counts"
        # Verificar que sin elastic_seam solo se instancian num_loops routers (0 routers muertos)
        if kw.get("moe_iter_router"):
            assert len(m.core[0].ffn.routers) == m.config.num_loops
        print(f"[PASS] {name:30s} | unique={up:8,d} | exec={ep:8,d} | loss={loss.item():.4f}")


def test_config_validations() -> None:
    try:
        _base_cfg(num_loops=4, max_loops=2)
        raise AssertionError("Debía fallar cuando max_loops < num_loops")
    except ValueError:
        pass
    try:
        _base_cfg(moe_experts=2, moe_topk=4)
        raise AssertionError("Debía fallar cuando moe_topk > moe_experts")
    except ValueError:
        pass
    # Edge case: moe_all_layers con moe_experts=2, moe_topk=2 no debe fallar en prelude/coda
    m = LoopV3ForCausalLM(_base_cfg(moe_experts=2, moe_topk=2, moe_ffn_size=32, moe_all_layers=True))
    x = torch.randint(0, 256, (2, 16))
    loss, _ = m.compute_loss(x, x)
    assert torch.isfinite(loss)
    print("[PASS] config_validations             | max_loops, topk y moe_all_layers OK")


def test_optimizers_normuon_and_ademamix() -> None:
    torch.manual_seed(1)
    m = LoopV3ForCausalLM(
        _base_cfg(moe_experts=4, moe_ffn_size=32, moe_topk=2, moe_iter_router=True, use_copy_lex=True, use_suffix3=True)
    )
    muon_p, adam_p = [], []
    for name, p in m.named_parameters():
        if name == "emb.weight" or p.ndim != 2 or ".routers." in name or name.startswith(("pointer.", "copy_gate.", "bigram.")) or name.endswith("canon.weight"):
            adam_p.append(p)
        else:
            muon_p.append(p)
    opt_m = NorMuonV4(muon_p, lr=0.01, momentum=0.85, wd=0.04)
    opt_a = AdEMAMix(adam_p, lr=0.004, t_alpha_beta3=10, weight_decay=0.01)
    x = torch.randint(0, 256, (2, 24))
    loss, _ = m.compute_loss(x, x)
    loss.backward()
    opt_m.step()
    opt_a.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())
    print(f"[PASS] optimizers_normuon_ademamix    | loss={loss.item():.4f}")


def test_elastic_seam_zero_init_preservation() -> None:
    """Con costura zero-init, K=1 y K=2 deben producir exactamente los mismos logits al inicio de Fase 2."""
    torch.manual_seed(42)
    m = LoopV3ForCausalLM(_base_cfg(use_elastic_seam=True, num_loops=2, max_loops=4)).eval()
    x = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        l1 = m.forward_logits(x, num_loops=1)
        l2 = m.forward_logits(x, num_loops=2)
    diff = (l1 - l2).abs().max().item()
    assert diff < 1e-5, f"Elastic seam should preserve function at init, got max diff={diff}"
    print(f"[PASS] elastic_seam_preservation      | max_diff(K=1 vs K=2)={diff:.2e}")


def test_hf_save_and_reload_low_cpu_mem() -> None:
    torch.manual_seed(7)
    m = LoopV3ForCausalLM(
        _base_cfg(moe_experts=4, moe_ffn_size=32, moe_shared_ffn_size=64, moe_topk=2, moe_iter_router=True)
    ).eval()
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        ref = m(input_ids=x).logits
    with tempfile.TemporaryDirectory() as td:
        m.config.auto_map = {
            "AutoConfig": "modeling_loop_v3.LoopV3Config",
            "AutoModelForCausalLM": "modeling_loop_v3.LoopV3ForCausalLM",
        }
        m.save_pretrained(td)
        shutil.copy2(ROOT / "src/modeling_loop_v3.py", Path(td) / "modeling_loop_v3.py")
        m2 = AutoModelForCausalLM.from_pretrained(td, trust_remote_code=True, low_cpu_mem_usage=True).eval()
        with torch.no_grad():
            got = m2(input_ids=x).logits
    diff = (ref - got).abs().max().item()
    assert diff < 1e-5, f"Reload mismatch: {diff}"
    print(f"[PASS] hf_save_reload_low_cpu_mem     | max_diff={diff:.2e}")


if __name__ == "__main__":
    test_forward_backward_all_variants()
    test_config_validations()
    test_optimizers_normuon_and_ademamix()
    test_elastic_seam_zero_init_preservation()
    test_hf_save_and_reload_low_cpu_mem()
    print("ALL TESTS PASSED")
