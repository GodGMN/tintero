# Tintero System One — SO-M01: auditoría, diseño y viabilidad

Estado: borrador de diseño (fase 1). Nada de lo descrito aquí está implementado ni validado en hardware.
Ningún soporte de modelo se declara hasta que exista una prueba física registrada en `docs/systemone/RESULTS.md`.

## 1. Revisiones fijadas

| Fuente | Revisión | Notas |
| --- | --- | --- |
| Tintero (base) | `a7cc972d` (`main`, 2026-12) | Rama de trabajo `feat/systemone-m01-design` |
| `Mapika/decider-2b-GGUF` (HF) | `0df001b8fe4e5298c5dd45d875d3795fcdaea0ab` | Ficheros v12 |
| — `decider-2b-v12-Q8_0.gguf` | sha256 `b89b9bed14dc889075de93136e9a9e3cd859c26b008bfb4bb0211ca0d7357c27` | Prioridad 1 |
| — `decider-2b-v12-Q4_K_M.gguf` | sha256 `e6d3a7534a3abc3a723f8263dc694b86f533214a5bf761474113c66d44018340` | Prioridad 2 |
| — `decider-2b-v12-BF16.gguf` | sha256 `4b5682b1d2b94da5b88692862824e9c3cefae4ac0c83a20bfe40762173e41d7d` | Referencia de fidelidad |
| `Mapika/decider` (GitHub, `decider-ai`) | `91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc` (2026-10-20) | `decider/prompt.py`, `systemone.py`, `temperature.py`, `infer.py` |
| `LiquidAI/d1-2B-GGUF` (HF) | `929bede74eacc1f46df9785207e979717818c639` | Solo preparación; arquitectura `lfm3`, fuera de alcance |
| llama.cpp `tools/server/server-decision.{h,cpp}` | `6db905fd7330a1684474c418282effaf8f418a6a` | Referencia de API y de tipos (no se usa en inferencia) |
| docs.typesafe.ai/api | instantánea a capturar en SO-M03 | Formato de cable `/v1/systemone` |

## 2. Hallazgos de la auditoría

### 2.1 Decider 2B es un `qwen35` denso que Tintero ya carga

- `general.architecture = qwen35`, base Qwen/Qwen3.5-2B-Base, sin pesos MTP (convertido con `--no-mtp`).
- `src/qwen4/weights.cu:173` acepta `qwen4exp` y `qwen35`; `qwen35` activa `silu_recurrent_gate`.
  `src/ik2/ik2_main.cu:1914` enruta `qwen35` al motor Qwen4 sin hyper-connections, expertos, PLE ni atención dispersa.
- Ya existe paridad GPU↔referencia FP32 para `qwen35` sintético (`tools/qwen35_gpu_parity.py`) y un modelo
  `qwen35` real en producción experimental (Loyal 6GB, `docs/loyal/README.md`).
- Conclusión: en CUDA/HIP **no hacen falta kernels nuevos** para Decider. Hacen falta una lectura de logits en
  posiciones elegidas y un modo de servicio sin generación.

### 2.2 Lo que el motor GPU (CUDA/HIP) ya ofrece

`src/qwen4/gpu_engine.hpp`:

- `prefill_chunk(tokens, count, logits=true)` y `download_last_logits_row()` → logits completos de la última fila.
- `save_prefix(PromptEnd)` / `restore_prefix(PromptEnd)` → captura y restaura KV **y** estado recurrente GDN.
  Es exactamente lo que necesita el modo `independent=True` de Decider: el estado se procesa una vez y cada
  pregunta continúa desde la misma instantánea.
- Para leer varias ranuras en una fila (modo conjunto) basta partir el prefill en cada ranura: la causalidad
  garantiza logits idénticos en esas posiciones.

### 2.3 Lo que falta en SYCL (B50)

- `src/sycl/weights.cpp:81` rechaza todo lo que no sea `qwen4exp`. Hay que admitir `qwen35`
  (`silu_recurrent_gate`, sin MoE/PLE/QSA, FFN SwiGLU densa; `model.cpp:543` ya tiene la rama densa).
- `qwen4::Model` en SYCL expone `prefill(span)` + `step(token, logits)` + `reset()`, pero no instantáneas de
  estado. Fase 1: recomputar estado por pregunta (correcto, más lento) y medirlo; después añadir copia de
  KV FP16 + estado delta en dispositivo.
- Atención en dispositivo exige cabeceras de 256 canales (Qwen3.5-2B: `head_dim = 256`, se cumple) y
  recurrencia en dispositivo exige 128 canales por cabeza (se cumple). Queda por verificar el empaquetado Q8_0
  denso y el tamaño de los bloques fusionados QKV/gate en un modelo de 2048 de ancho.
- Riesgo principal de la fase: paths del SYCL calibrados para el 35B MoE (cachés, chunking, tiles BMG) con
  supuestos de forma que un denso de 2B puede violar. Sin fallback CPU silencioso: el binario debe abortar si
  una capa cae a host salvo que se pida `--allow-host-layers` explícitamente, y el informe de capacidades lo dice.

### 2.4 Servidor Python

- `serve/server.py` habla con el motor por un protocolo de líneas (`GEN`, `GENI`, `STOP`, `LORA_*`, `INFO`, `READY`).
  No hay comando de puntuación; `logprobs` solo existe para tokens generados.
- El tokenizador del servidor no garantiza codificación idéntica a `transformers.AutoTokenizer` sobre el
  `tokenizer.json` de Decider. El prompt de Decider se tokeniza **por piezas** (`"Context:\n"+estado`, cada
  bloque de pregunta, `"\nAnswer: ("`), y las ranuras dependen de esos límites. Se usará la librería
  `tokenizers` con el `tokenizer.json` fijado, más un test de igualdad contra `decider.prompt.build`.

### 2.5 llama.cpp no tiene tipo Decider

En `6db905fd` llama.cpp implementa `/v1/systemone` para OpenJev, LEV, KEV, Nimble, PPLX_DECIDER, vLLM-D3,
LFM2/LFM3-d1, H2O, Clef, Laya, Nemotron… pero **no** para Mapika Decider (el GGUF no lleva metadatos
`<arch>.decision.*`). Por tanto:

- La referencia diferencial de Decider es la oficial: `decider-ai` (PyTorch BF16) y `decide_gguf.py`
  (llama-cpp-python, una fila por `llama_decode`). Ambas solo como oráculo de pruebas, nunca en inferencia.
- Se toma de llama.cpp el contrato de API (tipos `choice`/`score`/`noul`, rechazo explícito, opciones
  `abstain_below`, `score_readout`) y el diseño de registro por tipo de modelo, útil para d1-2B.

### 2.6 Semántica de Decider (de `decider-ai` @ `91b6fa9b`)

- Diseño `plain`, estado primero: `Context:\n<estado>` → `\n\nQuestion: <q>\nOptions:` → `\n(A) opción`… →
  `\nAnswer: (`. Más de 10 opciones: formato ancho, una etiqueta de un token por opción (A..Z, AA..), hasta 255.
- Respuesta = softmax(logits de las letras en la ranura / T). `decider_config.json`: `temperature 2.515`,
  `temperature_by_type {choice 2.465, noul 0.05, score 2.833}`, `isolated_levels: true`, `neutralize_none: false`.
- `isolated_levels`: cada nivel de un `score` es una fila sí/no propia (`ISOLATED`), y se combinan normalizando.
- `independent=True` (por defecto): una fila por pregunta, estado compartido.
- Estado JSON: `json.dumps(annotate_indices(state), ensure_ascii=False)` (índices en arrays de ≥ 8).
- Confianzas: `choice_confidence`, `score_confidence` (TypeSafe), `certainty`, `x_p_max`.
- **Discrepancia a resolver:** el `decider_config.json` del repo GGUF fijado declara `"version": "2b-v11"`
  mientras los ficheros son v12. Se usarán las temperaturas del fichero fijado y se documentará; si Mapika
  publica otro config para v12, se re-fija.

## 3. Arquitectura propuesta

```
HTTP POST /v1/systemone
        │
serve/systemone/api.py          validación, errores, rechazo explícito de capacidades
        │
serve/systemone/registry.py     model_id → DecisionAdapter  (decider-qwen35, luego lfm3-d1, …)
        │
DecisionAdapter (Python)        plan de filas, tokenización, ranuras, ids candidatos, lectura, calibración
  └─ adapters/decider.py        réplica de decider.prompt + systemone + temperature
        │  ScoreRequest{prefix_ids, rows[{ids, slots[], candidate_ids[]}]}
        ▼
DecisionBackend (interfaz)      score(request) -> logits[rows][slots][candidates]
  ├─ FakeBackend                SOLO tests; determinista, marcado `simulated=true` en /health
  ├─ NativeBackend              proceso del motor vía comando SCORE del protocolo
  └─ (oráculos de test)         decider-ai / llama-cpp-python, nunca en producción
        │
Motor nativo (C++)              src/systemone/score_session.{hpp,cpp}: lógica común
  ├─ CUDA/HIP: GpuModel         prefill → save_prefix → (restore → prefill fila → leer ranuras)*
  └─ SYCL: qwen4::Model         prefill/step; instantánea por recomputación en fase 1
```

Principios:

- **Aislamiento.** Todo lo nuevo vive en `serve/systemone/`, `src/systemone/` y una rama del protocolo que solo
  existe si el motor arranca con `--decision` (o `TINTERO_DECISION=1`). Sin esa opción, `INFO` no anuncia `score=1`
  y `SCORE` responde `ERR`. Ningún endpoint ni preset existente cambia.
- **El motor no conoce Decider.** Recibe ids, posiciones de ranura e ids candidatos; devuelve logits crudos
  (FP32) de esos candidatos. Plantillas, temperaturas y calibración son del adaptador. Esto permite
  d1-2B (bidireccional, `causal: false`) sin tocar el adaptador de Decider, aunque `lfm3` exige motor propio.
- **Capacidades declaradas.** Cada adaptador publica `{question_types, max_options, max_levels, joint,
  images:false, state_formats}`; la API rechaza con 400 + código lo no soportado (p. ej. `number`, `box`,
  imágenes, `layout: schema_first`).
- **Backends de GPU.** La sesión de puntuación usa solo la interfaz pública del motor, así sirve para CUDA,
  HIP y Metal; SYCL implementa la misma interfaz `ScoreSession` sobre `qwen4::Model`.

### 3.1 Protocolo nativo (adición)

```
→ SCORE rid=<id> prefix=<n> rows=<r>
→ <n ids del prefijo>
→ ROW <m> slots=<k> cand=<c>   (repetido r veces)
→ <m ids> | <k posiciones relativas> | <c ids candidatos>
← SCORES rid=<id> row=<i> <k×c floats>
← DONE rid=<id> score <prefill_ms> <rows_ms> <tokens>
```

Una fila por llamada de prefill (como recomienda Mapika: una fila por decode da resultados reproducibles).
El lote de filas concurrentes es una optimización posterior y debe demostrar invariancia frente al lote.

### 3.2 API `/v1/systemone` (formato TypeSafe / decider-ai)

Petición:

```json
{
  "model": "decider-2b",
  "state": "texto" | {...} | [...],
  "questions": {
    "dept":    {"type": "choice", "instructions": "Which department?", "criteria": {"billing": null, "technical": "…"}},
    "urgency": {"type": "score",  "instructions": "How urgent?", "criteria": ["none", "low", "high"]},
    "refund":  {"type": "noul",   "instructions": "Does the user ask for a refund?"}
  },
  "options": {"independent": true, "abstain_below": 0.0, "max_state_tokens": 32768}
}
```

Respuesta: `{"model", "answers": {id: {...decider format_answer...}}, "usage": {"input_tokens", "output_tokens": 0},
"x_tintero": {"backend": "hip|sycl|fake", "latency_ms", "rows"}}`.

Errores: 400 `invalid_request` (validación), 400 `unsupported_capability` (tipo/opción que el modelo no soporta),
413 `state_too_long`, 503 `model_not_loaded`, 500 `engine_error`. Nunca se responde con un resultado parcial
sin marcarlo.

## 4. Hitos refinados

| Hito | Entregable | Criterio de aceptación |
| --- | --- | --- |
| **SO-M01** | Este documento, revisiones fijadas, prototipo de viabilidad | Revisado por SENTINEL y AUDITOR |
| **SO-M02a** | `serve/systemone/` núcleo: tipos, validación, adaptador Decider (prompt, ranuras, lectura, temperaturas), `FakeBackend` | Tokens y ranuras **idénticos** a `decider.prompt.build` en ≥ 200 casos (narrow, wide, noul sin instrucciones, isolated, JSON con índices); lectura idéntica a `systemone.assemble` sobre logits sintéticos |
| **SO-M02b** | `src/systemone/score_session` + comando `SCORE` tras `--decision` | Test de protocolo con modelo `qwen35` sintético: logits de ranura == referencia FP32 (`TINTERO_QWEN4_CPU_REF`); `GEN` sin cambios (tests existentes en verde) |
| **SO-M03** | `POST /v1/systemone`, `/v1/models` con capacidades, errores | Tests de integración con `FakeBackend`; suite completa de `serve/` en verde; contrato comparado con docs.typesafe.ai |
| **SO-M04** | Decider 2B Q8_0 y Q4_K_M nativos en R9700 (HIP) | Diferencial contra `decider-ai` BF16 y `decide_gguf.py`: concordancia de decisión, \|Δp\| máx/medio, KL; métricas de rendimiento de §5 |
| **SO-M05a** | SYCL acepta `qwen35` denso; generación greedy de prueba coherente en B50 | Paridad de logits B50 vs referencia FP32 en el modelo sintético y en Decider; 0 capas en host |
| **SO-M05b** | `SCORE` en SYCL, Decider Q8_0 y luego Q4_K_M en B50 | Mismo diferencial que M04; comparación B50 vs R9700 |
| **SO-M06** | Benchmarks, regresiones completas, auditoría final, docs de usuario | Informe con todas las métricas obligatorias, sin huecos sin explicar |

Hitos de inferencia (M04, M05) solo se cierran con resultados físicos. Si M05 se bloquea, se documenta el
bloqueo y se entrega M02–M04 sin declarar soporte SYCL.

## 5. Validación y métricas

- **Conjunto diferencial:** casos de `decider/tests` (layout, systemone, temperature) + un conjunto propio de
  ≥ 500 peticiones (texto/JSON, 2–255 opciones, score 2–10 niveles, noul, multi-pregunta, estados de 32 a 16K
  tokens). Oráculo: `decider-ai` @ `91b6fa9b` en PyTorch (CPU o ROCm) BF16 y `decide_gguf.py` en llama-cpp-python
  con el mismo GGUF.
- **Fidelidad:** concordancia de argmax, |Δp| máx y medio, KL(ref‖nativo), ECE si hay etiquetas.
  Umbral propuesto Q8_0 vs `decide_gguf.py` mismo fichero: concordancia ≥ 99 %, |Δp| medio ≤ 0,01.
- **Rendimiento:** decisiones/s, latencia p50/p95/p99 (1 pregunta, 8 preguntas, estado corto y largo),
  concurrencia 1/4/16 peticiones, VRAM (`rocm-smi`/`amd-smi`, `xpu-smi` o sysfs en B50), RAM RSS,
  energía (sensores `hwmon` de amdgpu y de Xe: julios por decisión).
- **Regresiones:** suites existentes de `serve/` y tests nativos de Qwen4 en HIP con y sin `--decision`.

## 6. Entorno disponible

- Esta máquina: Ryzen 9 9900X, 30 GiB RAM, R9700 (gfx1201, ROCm 7.2.1) y Arc Pro B50 (oneAPI 2025.3).
  Las dos GPU objetivo están aquí.
- El Ryzen 7 7730U no está en esta máquina; sus pruebas de baja memoria quedan pendientes de acceso.
- No hay builds de Tintero ni modelos Decider descargados todavía (~3,3 GB para Q8_0 + Q4_K_M; 52 GB libres).

## 7. Riesgos

1. **SYCL denso de 2B** (alto): supuestos de forma del 35B MoE. Mitigación: M05a temprano y en paralelo a M03.
2. **Tokenización por piezas** (medio): cualquier diferencia mueve ranuras. Mitigación: test de igualdad bit a bit.
3. **Precisión de logits con cabeza rápida** (medio): `download_last_logits_row` reproyecta si se usó bitplane o
   head-proxy; en modo decisión se fuerza la cabeza completa.
4. **Temperatura noul 0,05** (bajo): produce probabilidades casi binarias a propósito (JevBench). Se expone tal cual y
   se documenta; `noul T = 3,185` calibrado queda como opción explícita, no por defecto.
5. **Discrepancia v11/v12 del config** (bajo): ver §2.6.
