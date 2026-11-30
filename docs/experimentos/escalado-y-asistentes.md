# Escalado y asistentes pequeños: investigación y plan

## 1. Qué encontré en la literatura

El patrón que vimos —modelo pequeño, SFT escaso, salida degenerada— está documentado.

### 1.1 Repetición del input o del borde del prompt

El caso más común es un fine-tuning donde la salida repite la entrada o el último delimitador.
La causa reportada suele ser **plantilla de prompt inconsistente** entre entrenamiento e inferencia.

- [Caso LoRA Llama 8B repitiendo input](https://stackoverflow.com/feeds/question/79309907)
- [Análisis: plantilla, LR, batch, epochs y decoding](https://www.volcengine.com/article/1052164)

Soluciones reportadas:

- misma plantilla exacta en train e inferencia;
- delimitar instrucción y respuesta;
- ajustar LR, batch efectivo y épocas;
- no usar temperatura demasiado baja;
- configurar `max_new_tokens` y `pad_token`.

### 1.2 Modelos pequeños que colapsan con SFT narrow

Un Gemma-3 de **270M** sufrió loops repetitivos y pérdida de alineación después de
CPT → annealing → SFT. El registro lo llama colapso de distribución y advierte que el annealing
es frágil en modelos pequeños.

- [Gemma-3-270M: colapso tras annealing + SFT](https://huggingface.co/modelcollapse/gemma-3-270m-it-cpt-annealing-sft-251126)

Un Phi-3-mini de **3.8B** con QLoRA sobre datos sintéticos documenta:

- “structural delimitation slippage”;
- truncamiento de frases;
- **autoregressive token looping**.

Lo interpreta como un trade-off entre alineación a la tarea y adherencia general a instrucciones.

- [Nova-FinLex: small model, synthetic SFT, token looping](https://zenodo.org/records/21114434)

### 1.3 Olvido catastrófico

Repetir entrenamiento sin proteger lo anterior produce olvido. SEAL++ propone
**replay-based rehearsal + rollback** y reporta reducción del olvido; también advierte que
replay y EWC son sensibles a configuración.

- [SEAL++: replay y rollback contra olvido catastrófico](https://ieeexplore.ieee.org/document/11765366)

### 1.4 Métricas buenas, generación degenerada

FOCUS & RePAIR encuentra **repetition loops incluso cuando perplexity y task accuracy se mantienen**.
Propone objetivos token-level para suprimir la degeneración.

- [FOCUS & RePAIR](https://icml.cc/virtual/2026/poster/66464)

### 1.5 Exposure bias

El SFT con teacher forcing entrena con la respuesta correcta como prefijo, pero en inferencia el
modelo usa sus propias predicciones.

- [HyFit: exposure bias](https://ieeexplore.ieee.org/abstract/document/10496256/references)

### 1.6 Modelos instructivos ultra pequeños

Existe un **Hlupak-14M-Instruct** de 14M parámetros entrenado desde cero. Su model card lo describe
como un juguete, con errores frecuentes.

- [Hlupak-14M-Instruct](https://huggingface.co/pvlabs/Hlupak-14M-Instruct)

## 2. Nuestros resultados

| Experimento | Resultado |
| --- | --- |
| Base 15M BPE | BPB 2,722 / 2,714 |
| Base 15M Modern | BPB 2,700 / 2,692 |
| Base 30M | BPB 2,868 (100 pasos) |
| SFT 20 épocas | exact 0,333 |
| SFT sin replay | BPB +0,22–0,25 |
| SFT + replay | BPB +0,02–0,06 |
| SFT + LR 1e-5 | exact 0, no aprende |
| SFT + rollout | exact 0, empeora |
| Generación | todos colapsan a `>` o `-` |

Conclusión:

> **El replay evita el olvido. Ninguna variante de SFT token a token arregla la generación.
> El cuello es el tamaño y la diversidad de los datos de instrucciones, no el tokenizer.**

## 3. Restricciones actuales

- GPU: GTX 1060 3 GB, sin shared memory.
- Un solo GPU.
- Corpus de pretraining: **133.881 tokens**.
- Dataset de asistente: **360 ejemplos**.
- 30M ya entra con checkpointing y micro-batch 1.
- Tiempo: 30M ≈ 2× por token que 15M.

## 4. ¿Qué tan grande debería ser?

### 4.1 Memoria estimada

Los optimizadores AdamW usan:

```
pesos + gradientes + m + v = 16 bytes por parámetro
```

| Params | Pesos+optim+grad | VRAM observada/estimada |
| ---: | ---: | ---: |
| 15M | 252 MB | **329 MB** |
| 30M | 488 MB | **612 MB** |
| 50M | 800 MB | ~1,0 GB |
| 70M | 1,1 GB | ~1,4 GB |
| 100M | 1,6 GB | ~2,0 GB |
| 150M | 2,4 GB | ~3,0 GB+ |

La VRAM no es el límite principal hasta ~70M. El límite real es **datos y tiempo**.

### 4.2 Regla de datos

Para un LM desde cero, un rango práctico es:

```
tokens de entrenamiento ≈ 10–20 × parámetros
```

| Params | Tokens mínimos | Tokens cómodos |
| ---: | ---: | ---: |
| 15M | 150k | 300k |
| 30M | 300k | 600k |
| 50M | 500k | 1M |
| 100M | 1M | 2M |

Tenemos **134k**. Eso ya explica por qué 30M no despega: no hay datos para alimentarlo.

### 4.3 Mi recomendación

| Objetivo | Tamaño |
| --- | ---: |
| Asistente experimental | **15M** |
| LM de escalado | **30M** |
| Techo razonable en 3 GB | **50M** |
| 100M | solo prueba de memoria, no de calidad |

**No pasaría de 30M hasta tener al menos 1M de tokens.**

## 5. Cómo hacerlo más grande con lo que hay

### 5.1 Entrenamiento directo a 30M

Configuración que ya cabe:

```
d_model=512, blocks=9, d_ff=2048, heads=8
batch=1, grad_accum=8, checkpointing
```

Es la ruta más simple. Ya la probamos: **cabe**, pero con 134k tokens no mejora.

### 5.2 Crecimiento desde 15M

Tenemos `growDepth` y Net2Net de anchura.

Problemas medidos:

- la inserción es exacta;
- pero el modelo crecido **no supera** a from-scratch con el mismo presupuesto;
- el presupuesto de pasos para capas viejas/nuevas es difícil de balancear.

Útil para no perder lo aprendido, no para saltar de tamaño.

### 5.3 MoE

Un MoE de 30M totales con 15M activos podría entrenar en la misma VRAM.

Problemas:

- el router no mejoró BPB;
- el uso de expertos se balancea, pero no hay especialización;
- la memoria guarda todos los expertos.

No lo recomendaría para calidad con este corpus.

### 5.4 Mixed precision / 8-bit

Para 50M:

- `torch.amp` fp16/bf16 reduce activaciones;
- AdamW 8-bit reduce estados;
- checkpointing por bloque;
- micro-batch 1.

La 1060 no tiene tensor cores, así que la ganancia será memoria, no velocidad.

### 5.5 Más datos primero

La palanca real:

1. ampliar el corpus a **1M–5M tokens**;
2. ampliar instrucciones a **5k–20k ejemplos**;
3. deduplicar y separar validación;
4. recién entonces entrenar 30M/50M.

## 6. Plan concreto

### Fase 1: datos

- Corpus: sumar dominio público, documentación y código hasta **1M tokens**.
- Instrucciones: generar 5k ejemplos variados, no solo 3 tareas.
- Validación: 500 ejemplos held-out.

### Fase 2: modelo

- 30M con `d_model=512`, 9 bloques, `d_ff=2048`.
- Checkpointing + micro-batch 1 + grad accum 8.
- 1.000–2.000 pasos.
- Comparar con 15M en BPB y generación.

### Fase 3: SFT

- Dataset 5k.
- Replay + KL al base.
- LR 3e-5.
- Evaluar exact, OOD y generación.

### Fase 4: decidir

- Si 30M no supera a 15M con 1M tokens, el problema no es tamaño.
- Si supera, escalar a 50M.

## 7. Decisión propuesta

> **Quedarnos en 15M para el asistente hasta tener más datos.
> Construir un 30M solo como experimento de escalado con 1M de tokens.
> No intentar 100M todavía.**

El orden correcto es:

1. datos;
2. 30M;
3. SFT con replay;
4. generación con recompensa;
5. recién ahí, 50M.

## Fuentes

- [Caso LoRA Llama 8B repitiendo input](https://stackoverflow.com/feeds/question/79309907)
- [Análisis del caso: plantilla, LR, batch, decoding](https://www.volcengine.com/article/1052164)
- [Gemma-3-270M: colapso tras annealing + SFT](https://huggingface.co/modelcollapse/gemma-3-270m-it-cpt-annealing-sft-251126)
- [Nova-FinLex: token looping en small models](https://zenodo.org/records/21114434)
- [SEAL++: replay y rollback](https://ieeexplore.ieee.org/document/11765366)
- [FOCUS & RePAIR: repetición con métricas buenas](https://icml.cc/virtual/2026/poster/66464)
- [HyFit: exposure bias](https://ieeexplore.ieee.org/abstract/document/10496256/references)
- [Hlupak-14M-Instruct](https://huggingface.co/pvlabs/Hlupak-14M-Instruct)
