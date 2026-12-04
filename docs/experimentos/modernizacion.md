# Modernización del LM: estado

## Qué significa modernizar

| Pieza | Classic | Modern |
| --- | --- | --- |
| Normalización | LayerNorm | **RMSNorm** |
| FFN | ReLU | **SwiGLU** |
| Atención | MHA | GQA (no implementado) |
| KV cache | No | No |
| Contexto | 128 | 128 |
| RoPE | Sí | Sí |

`TransformerLM` soporta `variant="modern"` con RMSNorm + SwiGLU.

## 15M modern vs classic

Mismo corpus ampliado, 500 pasos:

| Modelo | Params | BPB test |
| --- | ---: | ---: |
| 15M classic | 15,77M | 2,4246 |
| **15M modern** | 20,50M | **2,3033** |

Modern gana **0,1213 BPB** a 15M.

## 30M modern iso-parámetro

Para que no fueran 40M, se usó `d_ff=1344`:

| Modelo | Params | Pasos | BPB test |
| --- | ---: | ---: | ---: |
| 30M classic | 30,47M | 1.000 | **2,0147** |
| 30M modern iso | 30,17M | 100 | 2,9465 |

- **100 pasos no son comparables con 1.000.**
- El 2,9465 es solo un checkpoint temprano.
- No se puede concluir que modern30 sea peor.
- Faltan 900 pasos.

## Tiempo

- 100 pasos modern30 iso ≈ una sesión larga.
- 1.000 pasos ≈ 10 sesiones/tramos.
- El cuello es tiempo de GPU, no código.

## Decisión

- 15M modern **sí mejora** al classic 15M.
- 30M modern iso **no tiene veredicto**; solo 100 pasos.
- 30M classic sigue siendo la mejor base medida.
- No se adopta modern30 sin 1.000 pasos.

## Verificación

- `data/tokenizer-gpu-base-15m-modern.json`
- `data/tokenizer-gpu-base-30m-modern-iso.json`
- Checkpoints:
  - `ckpt-15m-modern.pt`
  - `ckpt-30m-modern-iso.pt` (paso 100)
