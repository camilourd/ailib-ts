# Rescate del historial: qué volvió a funcionar

## Por qué este reporte

Durante mucho tiempo comparamos tokenizers con **100–200 pasos y 5.8M**. Ese régimen subestimó o invirtió conclusiones. Al entrenar más y a contexto 256, un tokenizer descartado volvió a ganar.

Este documento revisa los modelos/ideas descartados y decide qué rescatar.

## 1. Tokenizer de símbolos: RESCATADO

Historial:

- 30M clásico, 500 pasos, seed 1: código 2.089 → símbolos 2.059.
- 3 seeds: diferencia no significativa; se descartó.
- Screening 5.8M: 2.976 vs base 2.992; “ruido”.
- **15M/500: 2.1468 vs base 2.4246.**
- **30M modern/256: 1.7351 vs BPE 1.8731.**

Veredicto:

> **El tokenizer de símbolos es el mejor. El screening corto lo había descartado por error.**

## 2. Arquitectura modern: RESCATADA

- Classic 15M: 2.4246.
- Modern 15M: 2.3033.
- Classic 30M: 2.0147.
- Modern 30M/128: 1.9677.
- Modern 30M/256: 1.8731.
- Modern+iSymbols 30M/256: **1.7351**.

Veredicto:

> **RMSNorm + SwiGLU sí ayudan a igualdad de parámetros y con contexto 256.**

## 3. WordPiece y Unigram: probados, no alcanzan

Ya habían ganado a BPE a 5.8M:

| Tokenizer 5.8M | BPB |
| --- | ---: |
| BPE | 2.9217 |
| WordPiece | 2.6390 |
| Unigram | 2.6245 |

Se llevaron a 15M/500 en el corpus ampliado:

| Tokenizer 15M | BPB | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: |
| BPE | 2.4246 | 2.3494 | 3.1655 | 1.9263 |
| WordPiece | 2.3517 | 2.3517 | 3.3137 | 2.2064 |
| Unigram | 2.3484 | 2.3484 | 3.1941 | 2.2336 |
| **Símbolos** | **2.1468** | **2.1468** | **3.1112** | 1.8154 |

- WordPiece y Unigram mejoran a BPE, pero **pierden claramente con símbolos**.
- Peor en técnico y código.
- **No se llevan a 30M.**

## 4. Prefijos, sufijos, preposiciones, gramática

Screening 5.8M:

| Combinación | BPB |
| --- | ---: |
| pref+suf+símbolos | 2.9745 |
| símbolos | 2.9764 |
| prefijos | 2.9777 |
| base | 2.9915 |
| pref+suf | 2.9963 |
| preposiciones | 3.0188 |
| gramática | 3.0246 |
| todo | 3.0101 |

Confirmación 15M/500:

| Combinación | BPB |
| --- | ---: |
| símbolos | **2.1468** |
| pref+suf+símbolos | 2.1874 |
| base | 2.4246 |

- Símbolos solos gana.
- Prefijos/sufijos no aportan sobre símbolos.
- Preposiciones y gramática empeoran.
- **Solo se rescata símbolos.**

## 5. Copy head: obsoleto

- Copy head falló.
- La copia exacta normalizada da **1.0**.
- No se reentrena.

## 6. SFT generativo: no se rescata

- Colapso a `>` / `-`.
- El asistente es extractivo.
- No se insiste.

## 7. Escalado 30M: rescatado con datos

- 30M con 134k tokens no despegaba.
- 30M con 1.42M tokens: 2.0147 classic.
- Modern+256: 1.8731.
- Símbolos+256: **1.7351**.

## Mejor modelo actual

| Modelo | Tokenizer | Contexto | BPB |
| --- | --- | ---: | ---: |
| **modern30** | **símbolos** | **256** | **1.7351** |
| modern30 | BPE | 256 | 1.8731 |
| modern30 | BPE | 128 | 1.9677 |
| classic30 | BPE | 128 | 2.0147 |
| modern15 | BPE | 128 | 2.3033 |
| symbols15 | símbolos | 128 | 2.1468 |

## Lo que NO se rescató

- WordPiece/Unigram a 30M: no se justifica.
- Prefijos/sufijos/preposiciones/gramática: no.
- Copy head, SFT generativo: no.
- Character/byte: no.

## Lo que falta para usarlo

El **asistente aún corre sobre BPE modern30-256**:

- clasificador BPE;
- span BPE.

El mejor modelo es **símbolos-256**, pero no está integrado al asistente.

Para usarlo:

1. exportar tokenizer de símbolos a Python;
2. reconstruir datasets de clasificador y span;
3. reentrenar;
4. aceptación 500.

## Conclusión

> **El historial tenía razón a medias: WordPiece/Unigram eran mejores que BPE, pero símbolos es mejor que todos. La gran lección es que el screening corto no decide.**

## Verificación

- `data/tokenizer-confirm-06.json` (símbolos 15M)
- `data/tokenizer-confirm-08.json` (pref+suf+símbolos 15M)
- `data/tokenizer-confirm-wordpiece.json`
- `data/tokenizer-confirm-unigram.json`
- `data/tokenizer-gpu-base-30m-modern-symbols-256.json`
- `data/tokenizer-sweep-results.json`
- [tokenizer-sweep.md](tokenizer-sweep.md)
- [modernizacion.md](modernizacion.md)
