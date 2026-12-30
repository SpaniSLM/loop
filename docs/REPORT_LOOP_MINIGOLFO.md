# Resultados de Looped Transformers en Minigolfo (CervantesLabs · Equipo LOOP)

Resumen de **35 experimentos** (+ referencia oficial = 36 registros en [`docs/experiments.jsonl`](experiments.jsonl)) en [Parámetro Minigolfo](https://github.com/cervanteslabs/parametro-golfo) (`rubenfb23/parametro-golfo-train` @ `afaac338`, estrictamente **≤ 500.000 filas / 500M tokens** en orden sin barajar, `≤ 2,929 × 10¹⁷` FLOPs, evaluación `spanislm_bpb_heldout` v1.2 en `ck_100`, ventana `1000`, `prefix_token_id=1`, semilla `101`).

> **Para el equipo y agentes:** el registro completo consultable por script está en [`docs/experiments.jsonl`](experiments.jsonl), las definiciones de cada técnica en [`docs/GLOSARIO.md`](GLOSARIO.md) y las dependencias fijadas en [`requirements.txt`](../requirements.txt) (`transformers>=4.57,<5`).

---

## 1. Conclusiones principales (qué transfiere a Golfo y 1B)

1. **Loop por bloque vs Denso a igual memoria y a iguales FLOPs:**
   - A igual memoria (`55M`), el loop por bloque (`123→123`, `1,1933`) supera al control denso 6L (`1,2077`) y al loop capa-a-capa (`111→222`, `1,2063`).
   - En arquitectura moderna (`16L`, `d=640`, `NorMuon + wsd_sqrt`), el loop denso puro (`2+6×2+2`, **`65,0M`** únicos, [PR #150](https://github.com/cervanteslabs/parametro-golfo/pull/150)) logra **`1,0690` BPB**: ahorra un **33 % de pesos** frente al control denso 16L (`97,5M`, `1,0640`) a costa de solo `+0,0050` BPB.
2. **Hallazgo clave — `Loop + Core MoE + Router por iteración (--iter-router)`:**
   - Un **MoE estándar (router compartido)** dentro del loop (`C: 1,0650`) **no supera al control denso** (`A: 1,0640`) porque el router compartido + balanceo por pasada impiden especializar expertos entre vueltas (`37,3 %` switch top-1 `k=1→k=2`, `TVD = 0,032`).
   - Con **un router independiente por iteración (`--iter-router`)** y `aux_loss` **agregada entre las vueltas `k=1..K`** (`+15K` parámetros en MoE-4 `K=2`, `+61K` en MoE-16 `K=2`, **`0` FLOPs extra**), emergen expertos de *primera lectura (`k=1`)* y *refinamiento (`k=2`)*:
     - **D (MoE-4 top-1, iso-parámetros e iso-FLOPs vs A):** **`1,0613` BPB** (supera al denso `1,0640` en los 4 idiomas; `64,0 %` switch top-1, `TVD = 0,182`).
     - **E (MoE-16 top-2, iso-FLOPs con +48 % parámetros totales vs A):** **`1,0477` BPB** (**−0,0163 BPB** mejor que el denso `1,0640` sin trucos léxicos; **`92,1 %`** switch top-1, `TVD = 0,599`). Nota: esta ganancia combina mayor granularidad MoE-16 con `--iter-router`.
   - *(En paralelo e independientemente, [`cervanteslabs/parametro-golfo#163`](https://github.com/cervanteslabs/parametro-golfo/pull/163) llegó a una idea similar en subloops.)*
3. **Competitividad en Minigolfo:** añadiendo `CopyHead + Bigramas + Suffix-3` sobre `E` (`F`, [PR #164](https://github.com/cervanteslabs/parametro-golfo/pull/164)) se llega a **`1,0259` BPB** (−0,1429 sobre el baseline `1,1688`). Esos módulos léxicos sirven para BPB de Minigolfo, pero **no recomendamos trasladarlos al modelo de 1B**.
4. **Profundidad elástica (`P4_pure_elastic_seam`):** una costura `zero-init` en `k > 0` preserva exactamente la función al pasar de Fase 1 (`K=1`) a Fase 2 (`K=1..4`) y logra mejora monótona en inferencia (`K=1: 1,1048 → K=2: 1,0958 → K=3: 1,0951 → K=4: 1,0950`).

---

## 2. Ablación controlada limpia (sin CopyHead ni bigramas)

Misma receta base (`d=640`, 16 capas efectivas, `GQA 10/5`, `ReLU²` `mlp=2944`, `RMSNorm + QK-Norm`, `Value Residual`, `XSA`, `Gated Attention`, `Canon-conv k=4`, `U-Net skip`, `docmask`, `NorMuon V4 + Cautious WD`, `wsd_sqrt` con `--cooldown-ratio 0.25`, `batch=32`, `15.625` pasos = `500,0M` tokens, `2,91–2,93 × 10¹⁷` FLOPs):

| Exp | Modelo | Únicos / Activos | ES | CA | GL | EU | **BPB `ck_100`** | Δ vs Denso | Switch top-1 | `TVD` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | Control Denso 16L (`2+12×1+2`, `K=1`)¹ | `97,5M / 97,1M` | `0,9568` | `1,0613` | `1,1182` | `1,2269` | `1,0640` | — | — | — |
| **B** | Loop Puro 16L (`2+6×2+2`, [PR #150](https://github.com/cervanteslabs/parametro-golfo/pull/150)) | **`65,0M`** `/ 97,5M` | `0,9615` | `1,0660` | `1,1246` | `1,2311` | `1,0690` | `+0,0050` | — | — |
| **C** | Loop 16L + Core MoE-4 (router compartido) | `98,9M / 97,5M` | `0,9568` | `1,0627` | `1,1209` | `1,2278` | `1,0650` | `+0,0010` | `37,3 %` | `0,032` |
| **D** | Loop 16L + Core MoE-4 + **`--iter-router`** | `99,0M / 97,5M` | `0,9541` | `1,0591` | `1,1169` | `1,2225` | **`1,0613`** | **`−0,0027`** | `64,0 %` | `0,182` |
| **E** | Loop 16L + **Core MoE-16 top-2 + `--iter-router`** | `144,4M / 97,6M` | **`0,9420`** | **`1,0447`** | **`1,1039`** | **`1,2061`** | **`1,0477`** | **`−0,0163`** | **`92,1 %`** | **`0,599`** |

¹ *En `A`, únicos (`97,5M`) > activos (`97,1M`) porque `ConformalLoopInjection` (`410K` params) se instancia en `LoopV3ForCausalLM` pero no se ejecuta cuando `K=1` (`inj_calls = 0`). En `D`/`E`, los runs originales se entrenaron con `max_loops=4` (46K/184K params de routers totales); la versión actual en `src/` instancia solo `num_loops` routers salvo en modo elástico (`+15K` en D, `+61K` en E).*

### Diagnóstico mecanicista (`scripts/analyze_router.py`)
Medido sobre un lote diagnóstico de 16 secuencias de `1.000` tokens al final de `train-00000`:
- En la última capa del núcleo (`C5`) de **D**, `E1` cae de **`44,6 %`** en `k=1` a **`5,0 %`** en `k=2`, mientras `E2+E3` suben de `33,8 %` a **`74,2 %`** (en `E`, el 92,1 % de los tokens cambia su experto top-1 entre vueltas).
- Forzar `K=1` en checkpoints entrenados en `K=2` (`P3`, `M4`) degrada la NLL en `+0,64` a `+0,66`, y `DepthAttnRes` asigna 3–4× más peso a `h₂` que a `h₁`.

### Comandos exactos para reproducir A–F

```bash
COMMON="--etapa minigolfo --batch 32 --microbatch 16 --width 640 --heads 10 --kv-heads 5 --mlp 2944 --act relu2 --docmask --canon-conv --unet-skip --opt normuon --schedule wsd_sqrt --muon-lr 0.010 --cooldown-ratio 0.25"

# A (Control Denso 16L, 1,0640)
python src/train_loop_v3.py $COMMON --prelude 2 --core 12 --coda 2 --loops 1 --salida resultados/A_dense16_ctrl

# B (Loop Puro 16L 65M, 1,0690 · PR #150)
python src/train_loop_v3.py $COMMON --prelude 2 --core 6 --coda 2 --loops 2 --salida resultados/B_loop16_pure

# C (Loop 16L + Core MoE-4 compartido, 1,0650)
python src/train_loop_v3.py $COMMON --prelude 2 --core 6 --coda 2 --loops 2 --moe-experts 4 --moe-ffn 1472 --salida resultados/C_loop16_moe_shared

# D (Loop 16L + Core MoE-4 + --iter-router, 1,0613)
python src/train_loop_v3.py $COMMON --prelude 2 --core 6 --coda 2 --loops 2 --moe-experts 4 --moe-ffn 1472 --iter-router --salida resultados/D_loop16_moe_routerk

# E (Loop 16L + Core MoE-16 top-2 + --iter-router, 1,0477)
python src/train_loop_v3.py $COMMON --prelude 2 --core 6 --coda 2 --loops 2 --moe-experts 16 --moe-ffn 736 --moe-shared-ffn 1472 --moe-topk 2 --iter-router --salida resultados/E_loop16_moe16_routerk_pure

# F (E + CopyHead + Suffix-3, 1,0259 · PR #164)
python src/train_loop_v3.py $COMMON --prelude 2 --core 6 --coda 2 --loops 2 --moe-experts 16 --moe-ffn 736 --moe-shared-ffn 1472 --moe-topk 2 --iter-router --copy-lex --suffix3 --salida resultados/F_loop16_moe16_routerk_copy
```

---

## 3. Hitos en `parametro-golfo` y resultados negativos

- **Hitos publicados:** [PR #57](https://github.com/cervanteslabs/parametro-golfo/pull/57) (`1,1142`, Muon), [PR #86](https://github.com/cervanteslabs/parametro-golfo/pull/86) (`1,0834`, Rotate + atención moderna), [PR #87](https://github.com/cervanteslabs/parametro-golfo/pull/87) (`1,0584`, +Copy), [PR #129](https://github.com/cervanteslabs/parametro-golfo/pull/129) (`1,0801`, primer Loop+MoE puro), [PR #130](https://github.com/cervanteslabs/parametro-golfo/pull/130) (`1,0372`, 16L+NorMuon+MoE-4+Copy), [PR #150](https://github.com/cervanteslabs/parametro-golfo/pull/150) (`1,0690`, `B`), [PR #164](https://github.com/cervanteslabs/parametro-golfo/pull/164) (`1,0259`, `F`).
- **Qué NO funcionó (para no repetir trabajo):**
  - **Recortar tokens para añadir loops (`97,6M`, `K=2/3`):** `1,2175` / `1,2702`. Mejor reducir parámetros únicos y mantener los tokens.
  - **Loop capa-a-capa (`111→222→333`):** `+0,0130` peor que loop por bloque (`123→123`).
  - **RRT LoRA (`r=16`):** `+0,0010` peor en LN+GELU (`1,1943` vs `1,1933`) y solo `−0,0018` en bloque moderno (`1,1790` vs `1,1808`); descartado frente a *Rotate* y `--iter-router`.
  - **`K=3` fijo (`2+4×3+2`, `1,0611`, línea Copy) vs `K=2` (`2+6×2+2`, `1,0585`, línea Copy)** a iguales 16L efectivas.
  - **Embeddings desatados (`untied`, línea Copy):** `1,0647` vs `1,0584` tied a 100M/500M.
  - **Elástico desde paso 0 (`1,1311`) o sin costura (`1,1215`):** necesita fase inicial `K=1` + costura `zero-init` (`P4: 1,0950`).

---

## 4. Próximos pasos hacia Golfo (2B) y 1B

1. **Arquitectura base recomendada:** `Loop 2+N×2+2` + `Rotate (G=2)` + `DepthAttnRes` + **`Core MoE fino (16–32 expertos, top-2)` + `--iter-router`** + `NorMuon V4 + Cautious WD + wsd_sqrt` (sin `CopyHead` ni bigramas en el 1B).
2. **En validación / siguientes pruebas:**
   - **`AdEMAMix`** (`--ademamix`, inspirado en [PR #138](https://github.com/cervanteslabs/parametro-golfo/pull/138)) y **`--moe-all-layers`** (ya implementados en `src/`, pendientes de ablación cerrada).
   - Combinar **`MoE + --iter-router`** con **costura elástica (`P4`)** y *halting* adaptativo por token.
   - Sustituir el bucle Python de `_dispatch` por Grouped GEMM (`torch._grouped_mm`) para escalar multi-GPU en 1B.
   - Evaluar en `COPA` e `IberoBench` al dar el salto a Golfo (`2.000M` tokens).
