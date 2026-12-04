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

## Lo que falta

1. Reentrenar clasificador y span sobre modern30.
2. Actualizar loaders para RMSNorm/SwiGLU.
3. GQA.
4. KV cache.
5. Contexto 256/512.

## Decisión

> **RMSNorm + SwiGLU mejoran el LM a igualdad de parámetros. El 30M modern iso es la nueva mejor base: 1,9677 BPB.**

## Verificación

- `data/tokenizer-gpu-base-30m-modern-iso.json`
- Checkpoint: `data/gpu/ckpt-30m-modern-iso.pt`
- Comparación: `data/tokenizer-gpu-base-30m.json`
