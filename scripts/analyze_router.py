"""Diagnóstico mecanicista de Looped Transformers + Core MoE entre pasadas (k=1 vs k=2).

Mide sobre un lote de 16 secuencias no vistas de train-00001 (filas >= 500k, revisión fijada en HF Hub):
- NLL en K nominal vs K=1 forzado (dependencia real de la segunda pasada).
- Cambio latente entre pasadas (cos_sim y norma relativa ||h2 - h1|| / ||h1||).
- Pesos medios de DepthAttnRes y estadísticas de Rotate the Loop.
- Tasa de cambio de experto top-1 entre k=1 y k=2, overlap de conjunto (Jaccard en top-k),
  distancia TVD(p1, p2) y distribución de uso por experto en k=1 vs k=2.

Uso:
  python scripts/analyze_router.py --modelo /ruta/al/ck_100
"""

from __future__ import annotations

import argparse
import math

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"


def load_diagnostic_batch(n_seqs: int = 16, ctx: int = 1000, device: torch.device | str = "cuda") -> torch.Tensor:
    path = hf_hub_download(
        repo_id=DATASET,
        filename="data/train-00001-of-00004.parquet",
        repo_type="dataset",
        revision=REVISION,
    )
    pf = pq.ParquetFile(path)
    rg = pf.read_row_group(0)
    col = "tokens" if "tokens" in rg.column_names else rg.column_names[0]
    seqs = [x[:ctx] for x in rg[col].to_pylist() if len(x) >= ctx][:n_seqs]
    return torch.tensor(seqs, dtype=torch.long, device=device)


def analyze(model_path: str, input_ids: torch.Tensor, device: torch.device) -> None:
    print(f"\n================ {model_path} ================")
    model = (
        AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16)
        .to(device)
        .eval()
    )
    k_nom = int(getattr(model.config, "num_loops", 1))
    n_core = int(model.config.n_core)
    records: dict[int, list[tuple[torch.Tensor, torch.Tensor, float]]] = {i: [] for i in range(n_core)}
    call_cnt = {i: 0 for i in range(n_core)}
    attnres_w: list[list[float]] = []
    last_core_outs: list[torch.Tensor] = []

    hooks = []
    for i, blk in enumerate(model.core):
        if getattr(blk, "is_moe", False):
            def make_hook(li: int):
                def hook(mod, inp, out):
                    h = inp[0].detach()
                    k_idx = call_cnt[li]
                    call_cnt[li] += 1
                    r = (
                        mod.routers[min(k_idx, len(mod.routers) - 1)]
                        if getattr(mod, "iter_router", False)
                        else mod.router
                    )
                    probs = F.softmax(r(h.reshape(-1, h.shape[-1])).float(), dim=-1)
                    top_k = int(getattr(mod, "top_k", 1))
                    if top_k == 1:
                        tw, ti = probs.max(dim=-1)
                        ti_2d = ti.unsqueeze(-1)
                        conf = tw.mean().item()
                    else:
                        tw, ti_2d = probs.topk(top_k, dim=-1)
                        conf = tw[:, 0].mean().item()
                    records[li].append((ti_2d.cpu(), probs.mean(dim=0).cpu(), conf))
                return hook
            hooks.append(blk.ffn.register_forward_hook(make_hook(i)))

    if getattr(model, "coda_attnres", None) is not None:
        def ar_hook(mod, inp, out):
            stacked = torch.stack(inp[0], dim=0)
            keys = mod.norm(stacked).float()
            logits = torch.einsum("d,sbtd->sbt", mod.query.float(), keys) / math.sqrt(keys.shape[-1])
            w = F.softmax(logits, dim=0)
            attnres_w.append(w.mean(dim=(1, 2)).detach().cpu().tolist())
        hooks.append(model.coda_attnres.register_forward_hook(ar_hook))

    def last_hook(mod, inp, out):
        last_core_outs.append(out[0].detach().float().cpu())
    hooks.append(model.core[-1].register_forward_hook(last_hook))

    # Pasada nominal (con hooks activos)
    with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16):
        loss_nom = model(input_ids=input_ids, labels=input_ids).loss.item()

    # Retirar hooks ANTES de la pasada de contraste K=1 para no contaminar registros
    for h in hooks:
        h.remove()

    if k_nom > 1:
        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.bfloat16):
            loss_k1 = model(input_ids=input_ids, labels=input_ids, num_loops=1).loss.item()
        print(
            f"Loss NLL (lote diagnóstico): K={k_nom} -> {loss_nom:.4f} | "
            f"K=1 (forzado) -> {loss_k1:.4f} | Δ(K={k_nom} vs K=1) = {loss_nom - loss_k1:+.4f}"
        )
    else:
        print(f"Loss NLL (lote diagnóstico, K=1): {loss_nom:.4f}")

    if attnres_w:
        w = attnres_w[0]
        if getattr(model, "elastic_seam", None) is not None:
            labels = [f"h{j+1}(k={j+1})" for j in range(len(w))]
        else:
            labels = ["e(preludio)"] + [f"h{j+1}(k={j+1})" for j in range(len(w) - 1)]
        print("DepthAttnRes:", ", ".join(f"{l}={v:.3f}" for l, v in zip(labels, w)))
    if hasattr(model, "injection") and k_nom > 1:
        print("Rotate stats:", model.injection.stats())

    if len(last_core_outs) >= 2:
        h1, h2 = last_core_outs[0], last_core_outs[1]
        cos = F.cosine_similarity(h1.reshape(-1, h1.shape[-1]), h2.reshape(-1, h2.shape[-1]), dim=-1).mean().item()
        rel = ((h2 - h1).norm(dim=-1) / h1.norm(dim=-1).clamp_min(1e-6)).mean().item()
        print(f"Cambio latente tras último core (k=1 vs k=2): cos_sim={cos:.4f}, ||h2-h1||/||h1||={rel:.4f}")

    if any(len(v) >= 2 for v in records.values()):
        n_exp = records[0][0][1].numel()
        top_k = records[0][0][0].shape[1]
        print(f"\nCapa | Switch top-1 | Jaccard(top-{top_k}) | TVD(p1,p2) | Conf k1/k2" + (
            " | Dist k=1 -> k=2" if n_exp <= 8 else ""
        ))
        print("-" * (96 if n_exp <= 8 else 68))
        sws, jacs, tvds = [], [], []
        for i in range(n_core):
            if len(records[i]) < 2:
                continue
            ti1, p1, c1 = records[i][0]
            ti2, p2, c2 = records[i][1]
            sw = (ti1[:, 0] != ti2[:, 0]).float().mean().item() * 100.0
            # Set-overlap Jaccard entre los top-k expertos de k=1 y k=2
            inter = (ti1.unsqueeze(2) == ti2.unsqueeze(1)).any(dim=2).float().sum(dim=1)
            union = 2 * top_k - inter
            jac = (inter / union.clamp_min(1.0)).mean().item()
            tvd = 0.5 * (p1 - p2).abs().sum().item()
            sws.append(sw)
            jacs.append(jac)
            tvds.append(tvd)
            extra = ""
            if n_exp <= 8:
                d1 = " ".join(f"{v*100:4.1f}%" for v in p1.tolist())
                d2 = " ".join(f"{v*100:4.1f}%" for v in p2.tolist())
                extra = f" | [{d1}] -> [{d2}]"
            print(f" C{i}  |    {sw:5.1f}%    |      {jac:.3f}      |   {tvd:.3f}    | {c1:.2f}/{c2:.2f}{extra}")
        print(
            f"MEDIA|    {sum(sws)/len(sws):5.1f}%    |      {sum(jacs)/len(jacs):.3f}      |   {sum(tvds)/len(tvds):.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnóstico mecanicista de LoopV3 + MoE entre iteraciones.")
    ap.add_argument("--modelo", nargs="+", required=True, help="Ruta(s) local(es) o repo HF de checkpoint(s) LoopV3.")
    ap.add_argument("--seqs", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=1000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_ids = load_diagnostic_batch(n_seqs=args.seqs, ctx=args.ctx, device=device)
    for path in args.modelo:
        analyze(path, input_ids, device)


if __name__ == "__main__":
    main()
