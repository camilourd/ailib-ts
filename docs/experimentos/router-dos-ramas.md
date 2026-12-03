# Router de dos ramas: texto vs código

## Pregunta

¿El problema de código/Markdown se arregla con una tokenización especial de símbolos?

## Experimento 1: tokenizer de símbolos

Se añadieron tokens para:

- fences ` ``` `;
- `## `, `**`, `- `, `> `;
- `[]`, `()`, `{}`;
- `=>`, `->`, `!=`, `==`, `//`, `/*`, `*/`;
- `&&`, `||`, `;`;
- indentación de 4 espacios;
- `def `, `return `, `const `, `let `, `function `, `class `, `import `.

| Corpus | BPE | Símbolos | Ratio |
| --- | ---: | ---: | ---: |
| Código | 16.801 | 16.857 | **1,003** |
| Técnico | 12.185 | 12.184 | 1,000 |
| Narrativo | 10.322 | 10.322 | 1,000 |

**Conclusión:** el tokenizer de símbolos no comprime mejor. En código empeora 0,3%.

## Experimento 2: preprocesado de símbolos

Clasificador de n-gramas con texto normal vs preprocesado:

| Clasificador | Accuracy | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0,712 | — | — | — |
| Símbolos | 0,749 | **0,000** | **1,000** | **1,000** |

**Conclusión:** los símbolos separan técnico/código, pero el modelo se sesga y pierde narrativo.

## Experimento 3: clasificador real

Datos reales: docs Markdown, código TS y narrativa.

| Tokenizer | Accuracy | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: |
| BPE base | 0,996 | 1,000 | 0,986 | 1,000 |
| BPE híbrido | **1,000** | 1,000 | 1,000 | 1,000 |
| BPE gramática | **1,000** | 1,000 | 1,000 | 1,000 |

En validación, las tres variantes generalizan.

## Experimento 4: router

Router por señales estructurales:

- código: `def`, `return`, `const`, `=>`, `{ }`;
- técnico: `##`, `**`, fences, backticks, listas;
- resto: narrativo.

Aceptación:

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | 0,912 | 1,000 |
| Técnico | **0,986** | 0,914 | 1,000 |
| Código | **0,950** | 0,660 | 1,000 |

## Conclusiones

1. **Los símbolos no mejoran la compresión.** BPE ya los representa.
2. **El preprocesado sí separa técnico/código**, pero sesga el modelo.
3. **El router estructural es lo que arregla la aceptación** en este corpus.
4. **Un técnico sin Markdown sigue cayendo en narrativo.**
5. **La copia en código es débil: 0,66.**
6. El asistente no está listo como producto.

## Lo que sigue

- Clasificador de código, no solo reglas.
- Técnico sin Markdown.
- Copia en código.
- Aceptación 500 casos.
- Encoder preentrenado solo con LoRA/inferencia.

## Experimento 5: entrenar el 15M con símbolos

Mismo F18, 200 pasos, 15M, una semilla:

| Dominio | BPE | Símbolos | Diferencia |
| --- | ---: | ---: | ---: |
| Narrativo | 2,722 | **2,713** | −0,009 |
| Técnico | **3,347** | 3,384 | **+0,037** |
| Código | 2,089 | **2,059** | **−0,030** |
| Global | 2,722 | **2,713** | −0,009 |

- El tokenizer de símbolos **mejora código** (2,089 → 2,059).
- **Empeora técnico** (3,347 → 3,384).
- Narrativo mejora marginalmente.
- El global mejora 0,009, pero el efecto real es un **trade-off código/técnico**.
- Una semilla; falta replicar.

## Conclusión definitiva (3 semillas)

La seed 1 era **ruido**. Con 3 semillas:

| Dominio | BPE | Símbolos | Diferencia |
| --- | ---: | ---: | ---: |
| Código | **2,0448** | 2,0735 | **+0,0287 peor** |
| Técnico | 3,3644 | **3,3569** | −0,0075 |
| Narrativo | 2,7387 | **2,7282** | −0,0105 |

> **El tokenizer de símbolos no muestra ganancia en código con 3 semillas; la diferencia de 0,029 BPB no es significativa (t≈1,17). No se adopta, pero el pretraining de 200 pasos no es el veredicto final.**

Detalle en [tokenizer-simbolos-3-semillas.md](tokenizer-simbolos-3-semillas.md).

## Lo que sigue

- El router estructural sigue siendo útil para aceptación.
- La rama de código debe justificarse por clasificación/span/latencia, no por BPB.
- No usar el tokenizer de símbolos para el LM.

## Verificación

- [tokenizer-code-symbols.json](../../data/tokenizer-code-symbols.json)
- [tokenizer-gpu-symbols-base.json](../../data/tokenizer-gpu-symbols-base.json)
- [tokenizer-gpu-acceptance.json](../../data/tokenizer-gpu-acceptance.json)
- [asistente-pequeno.md](asistente-pequeno.md)
