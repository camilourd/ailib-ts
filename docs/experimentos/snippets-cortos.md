# Clasificador de snippets cortos

## Problema

“La fotosíntesis convierte la luz solar…” caía en narrativo. Con pasajes técnicos largos sí acertaba.

Hipótesis: falta de contexto, no de dominio.

## Datos

Snippets de 10–40 palabras:

| Clase | Total |
| --- | ---: |
| Técnico (Wikipedia + docs) | 1.476 |
| Narrativo (Quijote + corpus) | 5.020 |
| Train balanceado | 2.360 |
| Validación | 1.300 |

## Resultado

| Modelo | Global | Técnico | Narrativo |
| --- | ---: | ---: | ---: |
| Largo (3 clases) | 0,942 | 0,939 | 0,943 |
| **Snippets (2 clases)** | 0,931 | **0,973** | 0,918 |

- El modelo de snippets **mejora técnico corto** de 0,939 a 0,973.
- Pierde 0,025 en narrativo.
- El global baja 0,011; el objetivo era técnico corto.

## Ejemplos

| Texto | Modelo largo | Snippets |
| --- | --- | --- |
| “La fotosíntesis…” | narrativo | **tecnico** |
| “El hidalgo…” | narrativo | narrativo |
| “Un contrato…” | tecnico | tecnico |
| `def suma…` | codigo | tecnico* |

\* El código se enruta antes por reglas; no llega al clasificador de snippets.

## Integración

- Texto ≤40 palabras: clasificador de snippets (narrativo/técnico).
- Texto >40 palabras: clasificador de prosa técnica (3 clases).
- Código y Markdown se enrutan por reglas antes.

## Aceptación

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | 1,000 | 1,000 |
| Técnico | 0,986 | 1,000 | 1,000 |
| Código | 0,950 | 1,000 | 1,000 |

## Conclusión

> **El fallo era contexto insuficiente. Un clasificador de snippets cortos sube técnico a 0,973 y arregla el ejemplo de la fotosíntesis.**

## Verificación

- `data/tokenizer-gpu-short.json`
- `data/tokenizer-gpu-acceptance.json`
- [asistente-pequeno.md](asistente-pequeno.md)
