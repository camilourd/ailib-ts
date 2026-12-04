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

`TransformerLM` ya soporta `variant="modern"` con RMSNorm + SwiGLU.

## Resultado 15M: modern vs classic

Mismo corpus ampliado, 500 pasos, seed 1:

| Modelo | Params | BPB test | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15M classic | 15,77M | 2,4246 | 2,3494 | 3,1655 | 1,9263 |
| **15M modern** | 20,50M | **2,3033** | **2,2615** | **3,0543** | **1,7746** |

- Modern gana **0,1213 BPB**.
- Gana en los tres dominios.
- Tiene 30% más parámetros por SwiGLU; no es comparable solo por “15M”.
- Aun así, **no alcanza al 30M classic** (2,0147).

## Conclusión 15M

> **RMSNorm + SwiGLU sí ayudan a igualdad de receta. La arquitectura modern es mejor que la classic a 15M.**

## 30M modern

El 30M moderno se lanzó pero no alcanzó 100 pasos en el tiempo disponible. No hay BPB.

| Modelo | BPB test |
| --- | ---: |
| 15M classic | 2,4246 |
| 15M modern | 2,3033 |
| **30M classic** | **2,0147** |
| 30M modern | pendiente |

## Lo que falta

1. Terminar 30M modern por tramos de 100 con `--resume`.
2. Implementar GQA.
3. Implementar KV cache para inferencia.
4. Probar contexto 256/512.
5. Comparar BPB y velocidad.

## Decisión

- Modern 15M **sí mejora** al classic 15M.
- El **30M classic sigue siendo la mejor base**.
- No se adopta modern 30M hasta medirlo.

## Verificación

- `data/tokenizer-gpu-base-15m-modern.json`
- `data/tokenizer-gpu-base-15m-classic-expanded.json`
- Checkpoints: `ckpt-15m-modern.pt`, `ckpt-15m-classic-expanded.pt`.
