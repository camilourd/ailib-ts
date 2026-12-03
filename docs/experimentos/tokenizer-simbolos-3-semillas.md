# Tokenizer de símbolos: réplica de 3 semillas

## Pregunta

La seed 1 sugería que el tokenizer de símbolos mejoraba código aunque comprimiera peor. ¿Se sostiene con 3 semillas?

## Diseño

- Corpus F18: mezcla narrativo/técnico/código.
- Modelo: 15M clásico, `d_model=384`, 8 bloques, `d_ff=1536`, 8 cabezas.
- 200 pasos, batch 2, grad accum 4, checkpointing.
- Semillas 1, 2 y 3.
- Dos tokenizers:
  - **BPE base**: vocabulario 2048.
  - **BPE símbolos**: vocabulario 2058, con fences, `##`, `**`, operadores, indentación, `def`, `return`, etc.

## Resultados por semilla

### Código

| Semilla | BPE | Símbolos |
| ---: | ---: | ---: |
| 1 | 2,0893 | **2,0590** |
| 2 | **2,0201** | 2,0688 |
| 3 | **2,0251** | 2,0926 |
| **Media** | **2,0448** | 2,0735 |

### Técnico

| Semilla | BPE | Símbolos |
| ---: | ---: | ---: |
| 1 | **3,3468** | 3,3835 |
| 2 | 3,3724 | **3,3336** |
| 3 | 3,3740 | **3,3537** |
| **Media** | 3,3644 | **3,3569** |

### Narrativo

| Semilla | BPE | Símbolos |
| ---: | ---: | ---: |
| 1 | 2,7217 | **2,7127** |
| 2 | 2,7380 | **2,7346** |
| 3 | **2,7563** | 2,7371 |
| **Media** | 2,7387 | **2,7282** |

## Veredicto

| Dominio | BPE | Símbolos | Diferencia |
| --- | ---: | ---: | ---: |
| Código | **2,0448** | 2,0735 | **+0,0287 peor** |
| Técnico | 3,3644 | **3,3569** | −0,0075 |
| Narrativo | 2,7387 | **2,7282** | −0,0105 |

- La ganancia de código de la seed 1 **no se replica**.
- Con 3 semillas, el tokenizer de símbolos **empeora código**.
- Mejora técnico y narrativo de forma marginal.
- El efecto global es pequeño y **no justifica una rama de código basada en BPB**.

## Significancia

Diferencia de código: **+0,0286** a favor de BPE.
Desviación estándar: BPE 0,0386; símbolos 0,0173.
Error estándar de la diferencia: **0,0244**.
t ≈ **1,17**.

Con 3 semillas, la diferencia **no es estadísticamente concluyente**. No se puede afirmar que el tokenizer de símbolos empeore código; solo que **no muestra una ganancia**.

## Pretraining 500 pasos

Mismo diseño, 500 pasos, 3 semillas:

| Dominio | BPE | Símbolos | Diferencia | t |
| --- | ---: | ---: | ---: | ---: |
| Código | **1,4450** | 1,4789 | **+0,0339** | **2,14** |
| Técnico | **2,9194** | 2,9466 | +0,0272 | 1,10 |
| Narrativo | **2,4416** | 2,4488 | +0,0071 | 0,68 |
| Global | **2,4416** | 2,4488 | +0,0071 | — |

- A 500 pasos, los símbolos **empeoran código** 0,034 BPB.
- La diferencia de código es apenas significativa (t≈2,14).
- Técnico y narrativo también empeoran, pero sin significancia clara.
- **No hay ninguna señal de ganancia.**

## Veredicto final de pretraining

> **La seed 1 de 200 pasos era ruido. A 500 pasos, el tokenizer de símbolos empeora código, técnico y narrativo. No se adopta para la rama de código.**

Esto no es el esquema completo de SFT/span, pero **no justifica financiarlo**: el pretraining largo ya muestra que el tokenizer no aporta.

## Qué queda

- El router estructural sigue siendo útil para aceptación.
- La rama de código debe justificarse por clasificación/span/latencia, no por tokenizer.
- No se entrena SFT/span con símbolos.
- Si se quiere una rama de código, usar BPE y mejorarla con datos/tarea.

## Verificación

- `data/tokenizer-gpu-symbols-500.json`
- [router-dos-ramas.md](router-dos-ramas.md)
- [tokenizer-simbolos-3-semillas.md](tokenizer-simbolos-3-semillas.md)

## Verificación

- `data/gpu/base-classic15-f18.json`
- `data/gpu/base-bpe-seed2.json`
- `data/gpu/base-bpe-seed3.json`
- `data/gpu/base-symbols.json`
- `data/gpu/base-symbols-seed2.json`
- `data/gpu/base-symbols-seed3.json`
- [router-dos-ramas.md](router-dos-ramas.md)
