# Modernización pendiente: GQA, KV cache y 512

## GQA

Implementado en `Attention`:

- `kv_heads` configurable;
- `heads % kv_heads == 0`;
- `q_proj` / `kv_proj` separados;
- expansión K/V con `repeat_interleave`;
- checkpoints clásicos siguen cargando.

Entrenado:

- modern30 iso, `d_model=512`, 9 bloques, `d_ff=1344`;
- 2 KV heads;
- símbolos-256;
- 1.000 pasos, contexto 256.

| Modelo | Params | BPB | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: | ---: |
| modern30 símbolos | 30,18M | 1,7351 | 1,7351 | 2,7042 | 1,1922 |
| **modern30 GQA** | **26,64M** | **1,7004** | **1,7004** | 2,7588 | 1,2439 |

- GQA gana **0,0347 BPB global**.
- Gana **0,0347 en narrativo**.
- **Pierde 0,0546 en técnico.**
- **Pierde 0,0517 en código.**
- Usa **3,5M menos parámetros**.

Veredicto:

> **GQA mejora el global y narrativo con menos parámetros, pero empeora técnico y código. No es adopción automática para el asistente técnico.**

## KV cache

Implementado:

- `Attention.forward_cached`;
- `Block.forward_cached`;
- `TransformerLM.forward_cached`;
- RoPE con offset absoluto.

Verificación numérica:

```
max |full - cached| = 4.768e-7
```

Con y sin GQA.

## Contexto 512

| Contexto | BPB |
| ---: | ---: |
| 256 | **1,7351** |
| 512 sin adaptar | 1,8134 |
| 512 adaptado 100 pasos | 1,7492 |

- Adaptar mejora el 1,8134, pero **no supera 1,7351**.
- No se adopta 512.

## Código

El router subió código de **0,93 a 1,00** añadiendo señales:

- `assert.`;
- `tensor.`;
- `Math.`;
- `new `;
- `;`.

Aceptación 500 perfecta: 1,0 en narrativo, técnico, técnico plano, código y copia.

## Qué queda

1. Adaptar a 512 (100 pasos).
2. Decidir GQA para técnico/código o solo narrativo.
3. Benchmark público.
4. Código 0,93.

## Decisión

- GQA/KV: implementados y medidos.
- GQA global mejor; técnico/código peor.
- 512 no se adopta sin adaptación.
- Asistente sigue en símbolos-256 no-GQA.

## Verificación

- `data/tokenizer-gpu-base-30m-gqa-symbols-256.json`
- `data/tokenizer-gpu-base-30m-modern-symbols-512.json`
- `lab/tokenizers/train_gpu_fair.py`
- [modernizacion.md](modernizacion.md)
