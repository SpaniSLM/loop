# Glosario de Componentes y Conceptos — Equipo LOOP (CervantesLabs)

Guía breve en lenguaje llano de los conceptos y módulos usados en `src/modeling_loop_v3.py` y `src/train_loop_v3.py`, indicando qué hace cada uno y si merece la pena trasladarlo a **Golfo (2B tokens)** y al modelo de **1B**.

---

## 0. Conceptos básicos del benchmark

| Término | Qué es |
|---|---|
| **BPB ponderado** | *Bits por byte* (cuanto más bajo, mejor) sobre el examen held-out v1.2 de 600 documentos: `0,40·ES + 0,20·CA + 0,20·GL + 0,20·EU` (no es la media aritmética simple). |
| **Parámetros únicos vs ejecutados (activos)** | *Únicos*: pesos físicos almacenados en memoria. *Ejecutados*: parámetros que atraviesa cada token en un forward (en un loop `K=2`, las capas centrales cuentan 2×; en un MoE top-2, cuentan el experto compartido + 2 expertos enrutados). Los FLOPs se calculan como `6 × N_ejecutados × tokens`. |
| **Notación `2+6×2+2` y `K`** | `2` capas físicas de preludio + `6` capas físicas centrales repetidas `K=2` veces + `2` capas físicas de coda = `10` capas físicas, `16` capas efectivas ejecutadas. |

---

## 1. Arquitectura de Bucle (Looping)

| Término | Qué hace | ¿Transfiere a 1B? |
|---|---|---|
| **Block Loop (`prelude + core×K + coda`)** | Repite un bloque completo de capas centrales `K` veces (`123→123`) en vez de capa a capa (`111→222`). Gana profundidad efectiva ahorrando pesos físicos. | **Sí (base).** |
| **Rotate the Loop (`G=2`, [arXiv:2610.14030](https://arxiv.org/abs/2610.14030))** | Operador conforme por bloques entre la vuelta `k` y `k+1`: aplica rotación 2D con decaimiento aprendible (`c_g`) y reinyecta el estado inicial `B(e)`. Evita colapso o divergencia entre vueltas. | **Sí.** |
| **DepthAttnRes** | Atención softmax ligera sobre las salidas de cada profundidad `[e, h₁, ..., h_K]` antes de la coda, permitiendo ponderar cuánto tomar de cada vuelta. | **Sí.** |
| **Delayed-Elastic + Costura `zero-init`** | Entrena una fase inicial en `K=1` y luego muestrea `K=1..4` con puerta inicializada a cero (`h = h_prev + tanh(seam)·(h_new − h_prev)`). Evita choque de fase y habilita *test-time compute* monótono en inferencia. | **Sí (investigación activa).** |
| **RRT LoRA** | Adaptadores de rango bajo por iteración `k`. En nuestras ablaciones aportó casi cero (`+0,0010` en LN+GELU, `−0,0018` en moderno). | **Descartado.** |

---

## 2. MoE en Looped Transformers

| Término | Qué hace | ¿Transfiere a 1B? |
|---|---|---|
| **Core MoE (`1 compartido + E enrutados top-k`)** | Sustituye el FFN del bloque central por un experto compartido siempre activo + `top-k` de `E` expertos finos. Resuelve el cuello de botella de capacidad del *weight-sharing* manteniendo los FLOPs activos. | **Sí (clave para 1B).** |
| **`--iter-router` (Router por iteración + `aux_loss` global)** | Usa un router distinto por cada vuelta `k` (`+15K` params en MoE-4 `K=2`, `+61K` en MoE-16 `K=2`, `0` FLOPs extra) y calcula la pérdida de balanceo promediando el uso de expertos **entre todas las vueltas**. Desbloquea especialización espontánea entre vuelta 1 y vuelta 2. | **Sí (novedad clave).** |
| **`--moe-all-layers`** | Aplica MoE también a preludio y coda (con `max(E//2, topk)` expertos y router único). | **En validación** (soportado en código, sin ablación cerrada aún). |
| **Switch top-1, Jaccard y `TVD(p₁, p₂)`** | Métricas de `scripts/analyze_router.py`: % de tokens que cambian su experto top-1 entre `k=1` y `k=2`, overlap de conjunto (Jaccard) en `top-k`, y distancia de variación total entre las distribuciones de uso de expertos en `k=1` vs `k=2`. | Herramienta de análisis. |

---

## 3. Atención, Activaciones y Optimizador

| Término | Qué hace | ¿Transfiere a 1B? |
|---|---|---|
| **GQA + RMSNorm + QK-Norm** | Cabezas KV agrupadas (menos KV-cache) + normalización en Q/K para estabilidad con LRs altos. | **Sí (estándar).** |
| **Value Residual (`v0`)** | Mezcla aprendible en cada capa entre `V` local y el `V` de la primera capa (`v0`), conservando señal léxica en profundidad. | **Sí.** |
| **XSA (Exclusive Self-Attention)** | Proyecta fuera del output de atención la componente alineada con `V`, reduciendo redundancia. | **Sí.** |
| **Gated Attention** | Compuerta sigmoide sobre la salida de atención (`a · σ(W_g h)`). | **Sí.** |
| **ReLU² (`relu(x)²`)** | Activación FFN/MoE con 2 matrices por experto en vez de 3 (SwiGLU). | **Sí.** |
| **U-Net skip** | Conexión residual aprendible de preludio directo a coda (`h + scale · e`). | **Sí.** |
| **Canon-conv (`k=4`)** | Convolución causal corta depthwise (4 tokens, reseteada en `<eos>`) antes de la atención. | **Opcional** (añade mini-buffer en KV-cache). |
| **`docmask`** | Enmascaramiento estricto intra-documento (corte en `<eos>`). | **Sí (imprescindible).** |
| **NorMuon V4 + Cautious WD** | Optimizador ortogonalizado (Newton-Schulz + RMS por filas) para matrices 2D ocultas; *Cautious WD* solo decae cuando peso y actualización coinciden en signo. | **Sí.** |
| **AdEMAMix (`--ademamix`)** | Optimizador con momento a doble escala (`β1=0,9`, `β3=0,999`, `α=5,0`, rampa lineal en el primer 25 % de pasos) para embeddings, normas, routers y gates. | **En validación** (validado en PMG #138, pendiente en nuestra ablación limpia). |
| **WSD-sqrt (`--schedule wsd_sqrt`)** | Warmup-Stable-Decay con caída `1 − √u` (en nuestros runs usamos `--cooldown-ratio 0.25`; el default del script es `0.45`). | **Sí.** |

---

## 4. Módulos específicos de competición (Minigolfo)

| Término | Qué hace | ¿Transfiere a 1B? |
|---|---|---|
| **CopyHead / Dual Bigram / Suffix-3 (`--copy-lex --suffix3`)** | Cabeza de copia causal, tablas hash coprimas de bigramas y mezcla de salida en 3 ramas con continuación de sufijos 1..4-gram. Aporta ~`0,022–0,025` BPB en el examen de 600 documentos de Minigolfo. | **No recomendado para 1B** (complica inferencia/KV-cache y se diluye a gran escala). |
