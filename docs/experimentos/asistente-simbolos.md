# Asistente con símbolos-256

## Cambio

El asistente pasó de BPE modern30-256 a **símbolos modern30-256**.

## Tokenizer

- Vocabulario: `data/tokenizer-symbols-vocab.json`.
- 2.058 tokens.
- Python usa **greedy longest-match**, igual que el `LosslessByteTokenizer` de TS.
- Ya no se aplican merges BPE en Python: se elige el token de bytes más largo.
- Eso elimina la discrepancia TS/Python.

## Base

| Modelo | BPB |
| --- | ---: |
| modern30 BPE 256 | 1,8731 |
| **modern30 símbolos 256** | **1,7351** |

## Clasificador

- Dataset tokenizado con símbolos: `classifier-symbols-*`.
- Features de símbolos-256.
- Accuracy: **1,000**.

## Span

- Dataset tokenizado con símbolos: `assistant-symbols-span-*`.
- Joint 20 épocas.
- Exact span: **0,7775**.
- Supera el 0,7601 de BPE.

## Aceptación 500

| Grupo | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | 1,000 | 1,000 |
| Técnico Markdown | 1,000 | 1,000 | 1,000 |
| Técnico plano | 1,000 | 1,000 | 1,000 |
| Código | 1,000 | 1,000 | 1,000 |
| Copia 100 | — | 1,000 | — |

## Estado

| Pieza | Resultado |
| --- | ---: |
| Base | 1,7351 BPB |
| Clasificador | 1,000 |
| Span | 0,7775 |
| Copia | 1,000 |
| Resumen | 1,000 |
| Código | 1,000 |

## Límites

- Benchmark interno, no público.
- Código 0,93.
- El span sigue fallando 22,25% en validación.
- La copia exacta es búsqueda, no generación.

## Verificación

- `data/tokenizer-symbols-vocab.json`
- `data/tokenizer-gpu-classifier-symbols-256.json`
- `data/tokenizer-gpu-span-symbols-256.json`
- `data/tokenizer-gpu-acceptance-500.json`
- [tokenizer-sweep.md](tokenizer-sweep.md)
- [rescate-historial.md](rescate-historial.md)
