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

Se corrió span + base 500, **10 épocas**:

| Base | Épocas | Exact span |
| --- | ---: | ---: |
| 200 | 20 | **0,682** |
| 500 | 10 | **0,578** |

- Con 10 épocas, la base 500 **no alcanza** al span anterior.
- No se puede concluir que la base 500 sea peor; está subentrenada.
- El CLI mantiene el span de 0,682.
- Span 500 a 20 épocas queda pendiente.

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
