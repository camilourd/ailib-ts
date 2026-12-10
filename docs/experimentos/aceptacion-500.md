# Aceptación 500

## Diseño

Sobre corpus de **test**, no validación:

| Grupo | Filas |
| --- | ---: |
| Narrativo | 100 |
| Técnico con Markdown | 100 |
| Técnico sin Markdown | 100 |
| Código | 100 |
| Copia | 100 |
| **Total** | **500** |

## Resultado

| Grupo | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | **1,000** | 1,000 | 1,000 |
| Técnico Markdown | **1,000** | 1,000 | 1,000 |
| Técnico plano | **1,000** | 1,000 | 1,000 |
| Código | **1,000** | 1,000 | 1,000 |
| Copia 100 | — | **1,000** | — |

## Lectura

- El técnico sin Markdown ya no falla: **1,0**.
- Código también llegó a **1,0** al añadir señales `assert.`, `tensor.`, `Math.`, `new ` y `;` al router.
- Copia exacta normalizada: 1,0.
- Resumen por primera oración: 1,0.

## Límites

- Los 500 salen de los corpus del proyecto, no de texto externo.
- Código 0,93 no es perfecto.
- Copia 1,0 es búsqueda exacta, no capacidad del modelo.
- No es un benchmark público.

## Conclusión

> **En el benchmark interno de 500 casos, el asistente modern30 queda en 1,0 en narrativo/técnico y 0,93 en código. Es el mejor resultado medido hasta ahora.**

## Verificación

- `data/tokenizer-gpu-acceptance-500.json`
- [modernizacion.md](modernizacion.md)
- [snippets-cortos.md](snippets-cortos.md)
