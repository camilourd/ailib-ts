# Modernización del LM: RMSNorm + SwiGLU

## Qué se probó

| Pieza | Classic | Modern |
| --- | --- | --- |
| Normalización | LayerNorm | **RMSNorm** |
| FFN | ReLU | **SwiGLU** |
| Atención | MHA | GQA (no implementado) |
| KV cache | No | No |
| Contexto | 128 | 128 |
| RoPE | Sí | Sí |

## 15M: modern vs classic

Mismo corpus ampliado, 500 pasos:

| Modelo | Params | BPB test |
| --- | ---: | ---: |
| 15M classic | 15,77M | 2,4246 |
| **15M modern** | 20,50M | **2,3033** |

Modern gana **0,1213 BPB**, pero con 30% más parámetros.

## 30M iso-parámetro

Para comparar justo, modern con `d_ff=1344`:

| Modelo | Params | Pasos | BPB test | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30M classic | 30,47M | 1.000 | 2,0147 | 2,0425 | 2,8362 | 1,3856 |
| **30M modern iso** | 30,17M | 1.000 | **1,9677** | **1,9879** | **2,7869** | **1,3458** |

- Modern gana **0,0470 BPB** global.
- Gana en narrativo, técnico y código.
- Con **0,3M menos parámetros**.
- **Sí se adopta como base.**

## Cómo se entrenó

- 100 pasos iniciales;
- resume de 100 a 1.000;
- batch 1, grad accum 8;
- sin checkpointing (cabía en 3 GB);
- contexto 128.

## Contexto 256

El modern30 entrenado a 128 se evaluó a 256:

| Contexto | BPB test |
| --- | ---: |
| 128 | 1,9677 |
| 256 sin adaptar | 1,9937 |

Aguanta, pero empeora 0,026.

Luego se adaptó 100 pasos a contexto 256:

| Modelo | Contexto | BPB test | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: | ---: |
| modern30 | 128 | 1,9677 | 1,9879 | 2,7869 | 1,3458 |
| **modern30-256** | **256** | **1,8731** | **1,8905** | **2,7012** | **1,2466** |

- **Nuevo mejor BPB: 1,8731.**
- Gana en los tres dominios.
- 100 pasos de adaptación bastaron.

## Asistente modern30

- Clasificador 128: **1,000**.
- Clasificador 256: **0,9967**.
- Span 128 joint: **0,7601**.
- Span 256 joint: **0,7543**.
- **Se adopta clasificador 256 y span 128.**
- Aceptación 500: narrativo 1,0; técnico 1,0; técnico plano 1,0; código 0,93; copia 1,0.

## Span: comparación

| Base | Modo | Exact span |
| --- | --- | ---: |
| 15M | joint | 0,7254 |
| 30M classic | freeze6 | 0,6561 |
| 30M modern | freeze6 | 0,6734 |
| **30M modern 128** | **joint** | **0,7601** |
| 30M modern 256 | joint | 0,7543 |

## Lo que falta

1. GQA.
2. KV cache.
3. Contexto 512.
4. Benchmark público.

## Decisión

> **Modern30-256 es la base y el clasificador. El span 128 joint sigue siendo el mejor. Aceptación 500 sin regresión.**

## Verificación

- `data/tokenizer-gpu-base-30m-modern-iso.json`
- Checkpoint: `data/gpu/ckpt-30m-modern-iso.pt`
- Comparación: `data/tokenizer-gpu-base-30m.json`
