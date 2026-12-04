# Modernización del LM: estado

## Qué significa modernizar

| Pieza | Classic 30M | Modern |
| --- | --- | --- |
| Normalización | LayerNorm | **RMSNorm** |
| FFN | ReLU | **SwiGLU** |
| Atención | MHA | GQA (no implementado) |
| KV cache | No | No |
| Contexto | 128 | 128 |
| RoPE | Sí | Sí |

`TransformerLM` ya soporta `variant="modern"` con RMSNorm + SwiGLU.

## Prueba

Se lanzó:

```powershell
python lab/tokenizers/train_gpu_fair.py `
  --seed 1 --steps 1000 `
  --model 512 --blocks 9 --hidden 2048 --heads 8 `
  --context 128 --batch 1 --grad-accum 8 `
  --activation-checkpoint --variant modern `
  --save data/gpu/ckpt-30m-modern.pt `
  --out data/gpu/base-30m-modern.json `
  --names f18-expanded-bpe
```

Resultado: **no terminó**. No alcanzó 100 pasos en el tiempo disponible; se detuvo.

No hay BPB moderno. **No se puede concluir** que RMSNorm/SwiGLU sean mejores o peores.

## Referencia actual

| Modelo | BPB test |
| --- | ---: |
| 15M classic | 2,4213 |
| **30M classic** | **2,0147** |
| 30M modern | pendiente |

## Lo que falta

1. Terminar modern 30M (1.000 pasos).
2. Implementar GQA.
3. Implementar KV cache para inferencia.
4. Probar contexto 256/512.
5. Comparar por BPB y velocidad.

## Decisión

- No se adopta modern 30M.
- El 30M classic sigue siendo la base.
- No se afirma mejora sin medición.

## Verificación

- Código: `train_gpu_fair.py` con `--variant modern`.
- Fallback de `bytes["test"]` corregido.
- Este documento.
