# Modernización pendiente: GQA, KV cache y 512

## GQA

Implementado en `Attention`:

- `kv_heads` configurable;
- `heads % kv_heads == 0`;
- proyecciones separadas `q_proj` / `kv_proj`;
- expansión de K/V a `heads` con `repeat_interleave`;
- checkpoints clásicos siguen usando `qkv` y cargan igual.

No se entrenó un 30M GQA todavía. No hay métrica de calidad.

## KV cache

Implementado:

- `Attention.forward_cached`;
- `Block.forward_cached`;
- `TransformerLM.forward_cached`;
- RoPE con offset absoluto;
- cache por bloque.

Verificación numérica:

```
modelo random, 5 tokens:
max |full - cached| = 4.768e-7
```

Con y sin GQA.

## Contexto 512

El modelo símbolos-256 evaluado a 512 sin adaptar:

| Contexto | BPB |
| ---: | ---: |
| 256 | **1,7351** |
| 512 sin adaptar | 1,8134 |

Empeora 0,078. No se adopta.

Falta adaptación de 100 pasos a 512.

## Qué queda realmente

1. Entrenar 30M GQA y comparar calidad.
2. Adaptar a 512 y medir.
3. Benchmark público.
4. Código 0,93.

## Decisión

- GQA/KV: **implementados y verificados**.
- No hay modelo GQA entrenado.
- 512 no se adopta sin adaptación.
- El asistente sigue en símbolos-256.

## Verificación

- `lab/tokenizers/train_gpu_fair.py`
- `data/tokenizer-gpu-base-30m-modern-symbols-512.json` (evaluación 512)
- [modernizacion.md](modernizacion.md)
