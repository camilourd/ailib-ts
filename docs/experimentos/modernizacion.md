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

## Asistente modern30

- Clasificador sobre features modern30: **1,000**.
- CLI carga modern30 (RMSNorm/SwiGLU).
- Span modern30 **joint completo**, 20 épocas: **0,7601**.
- Supera al span 15M de 0,7254.
- **Se adopta el span modern30.**
- Aceptación: narrativo 1,0; técnico 0,986; código 0,95; copia 1,0.

## Span: comparación

| Base | Modo | Exact span |
| --- | --- | ---: |
| 15M | joint | 0,7254 |
| 30M classic | freeze6 | 0,6561 |
| 30M modern | freeze6 | 0,6734 |
| **30M modern** | **joint** | **0,7601** |

## Lo que falta

1. GQA.
2. KV cache.
3. Contexto 256/512.

## Decisión

> **Modern30 es la base, el clasificador y el span. Joint completo era lo que faltaba: 0,7601.**

## Verificación

- `data/tokenizer-gpu-base-30m-modern-iso.json`
- Checkpoint: `data/gpu/ckpt-30m-modern-iso.pt`
- Comparación: `data/tokenizer-gpu-base-30m.json`
