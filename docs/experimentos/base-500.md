# Base 500 pasos y reentrenamiento del asistente

## Objetivo

Congelar una base BPE de 500 pasos, mejor que la de 200, y reentrenar clasificador/span.

## Base 500

- 15M clásico, F18, 500 pasos.
- BPB test: **2,4213**.
- BPB validación: **2,4247**.
- Checkpoint: `data/gpu/ckpt-classic15-500.pt`.

Mejora clara frente a 200 pasos (2,72).

## Clasificador

- Reentrenado sobre features de la base 500.
- 2.573 train / 300 validación.
- Accuracy: **0,9967**.

En el CLI:

| Texto | Salida |
| --- | --- |
| Narrativo | `narrativo` |
| Técnico con “fotosíntesis” | `narrativo` |
| Código | `codigo` |

El técnico genérico sigue cayendo en narrativo; el clasificador no generaliza a todo técnico.

## Span

Span + base 500:

| Base | Épocas | Exact span |
| --- | ---: | ---: |
| 200 | 20 | 0,682 |
| 500 | 10 | 0,578 |
| **500** | **20** | **0,7254** |

- **Nuevo mejor resultado: 0,7254.**
- Supera el 0,682 anterior.
- El CLI ya carga `span-500-20.pt`.
- La copia exacta sigue resolviéndose por búsqueda de frase; el span es el respaldo.

## Aceptación con span 500

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | **1,000** | 1,000 |
| Técnico | 0,986 | **1,000** | 1,000 |
| Código | 0,950 | **1,000** | 1,000 |

- La copia se arregló con búsqueda normalizada de whitespace.
- La copia en código subió de 0,66 a **1,0**.
- El resumen sigue en 1,0.
- Técnico sin Markdown sigue fallando en el clasificador, pero el router lo cubre en el corpus.

## CLI

`assistant_extractive.py` usa:

- clasificador de base 500;
- span anterior;
- copia exacta;
- resumen por primera oración.

## Estado

| Pieza | Estado |
| --- | --- |
| Base 500 | guardada |
| Clasificador 500 | 0,9967 validación |
| Span 500 | pendiente |
| Router | funcionando en corpus |
| Técnico libre | falla |
| Copia código | 0,66 |
| Producto | no terminado |

## Siguiente

- Span 500 con menos épocas o GPU libre.
- Router con clasificador de código.
- Técnico sin Markdown.
- Copia en código.
- Aceptación 500.

## Verificación

- [tokenizer-gpu-base-500.json](../../data/tokenizer-gpu-base-500.json)
- [tokenizer-gpu-classifier-500.json](../../data/tokenizer-gpu-classifier-500.json)
- [asistente-pequeno.md](asistente-pequeno.md)
