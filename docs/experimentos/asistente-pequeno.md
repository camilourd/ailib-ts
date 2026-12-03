# Asistentes pequeños: cómo se entrenan y ejercicio con nuestros finalistas

## Cómo entrenan las grandes empresas

No entrenan un modelo por campo ni le pasan ejemplos uno a uno. Entrenan un modelo generalista y
luego lo especializan.

### 1. Pretraining

El modelo ve texto crudo y aprende una sola tarea: predecir el siguiente token.

```json
{"text": "Había una vez un hidalgo..."}
{"text": "def suma(a, b): return a + b"}
```

Pipeline:

1. recolectar;
2. limpiar;
3. deduplicar;
4. filtrar calidad, toxicidad y PII;
5. tokenizar;
6. empaquetar secuencias;
7. mezclar dominios con ratios elegidos.

No hay etiquetas de “problema”. El modelo aprende lenguaje, código, conocimiento y patrones.

### 2. SFT: instrucciones

Después se entrena con pares instrucción-respuesta:

```json
{
  "messages": [
    {"role": "system", "content": "Eres un asistente útil."},
    {"role": "user", "content": "Resume este texto..."},
    {"role": "assistant", "content": "El texto trata de..."}
  ]
}
```

Detalles:

- el prompt no cuenta en la pérdida;
- solo se entrena la respuesta;
- se usa la misma plantilla de chat en entrenamiento e inferencia;
- se mezclan miles o millones de ejemplos de tareas distintas.

### 3. Preferencias

Se usan pares mejor/peor:

```json
{"prompt": "Explica la fotosíntesis", "chosen": "...", "rejected": "..."}
```

Con eso se entrena un reward model, DPO o RLHF.

### 4. Herramientas y RAG

Para datos actuales o cálculo exacto, se enseña al modelo a llamar herramientas y buscar documentos.
El conocimiento específico no vive necesariamente en los pesos.

### Cómo viajan los datos

```
archivos → limpieza → tokenización → shards → batches → GPU
```

Formatos: JSONL, Parquet, WebDataset, TFRecord.

En el batch no viaja texto, viajan tokens:

```text
input_ids: [101, 234, 55, 908, ...]
labels:    [234, 55, 908, 12, ...]
```

## Los 4 mejores modelos que medimos

| # | Tokenizer | Modelo | Params | Pasos | Test | Validación | Semillas |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Unigram 2k | Clásico 5,8M | 5.921.024 | 400 | **2,631** | 2,814 | 3 |
| 2 | BPE 2k | Modern 15M, `d_ff=960` | 15.178.112 | 200 | **2,700** | 2,692 | 1 |
| 3 | BPE 2k | Clásico 15M | 15.771.392 | 200 | 2,788 | 2,781 | 3 |
| 4 | BPE 2k | Modern 5,8M, `d_ff=832` | 6.478.336 | 100 | 2,825 | 2,803 | 3 |

Advertencias:

- El #1 es Quijote/Unigram; los demás son la mezcla F14/BPE.
- El #2 es una sola semilla.
- No son comparaciones perfectas: distinto tokenizer, corpus y presupuesto.

## Ejercicio: un asistente extractivo pequeño

No es un ChatGPT. Es un asistente de laboratorio para ver si los modelos aprenden instrucciones.

### Formato

```json
{
  "messages": [
    {"role": "system", "content": "Eres un asistente breve y literal."},
    {"role": "user", "content": "Resume: <pasaje>"},
    {"role": "assistant", "content": "<respuesta>"}
  ]
}
```

### Tareas

1. **Resumen:** devolver la primera oración o la idea principal.
2. **Pregunta:** responder con un span del pasaje.
3. **Clasificación:** decir si el pasaje es narrativo, técnico o código.

### Datos

- BPE: 342 ejemplos de entrenamiento y 81 de validación.
- Unigram: 113 y 23.
- Generados con plantillas deterministas desde los corpus.
- Nada de otro LLM: son datos controlados.

La diferencia de tamaño viene de que cada tokenizer cubre distinto texto y de cuántas unidades
sobreviven al filtro de longitud. No se rellenó con duplicados.

### Entrenamiento

- Cargar cada finalista.
- Añadir tokens de chat (`<|system|>`, `<|user|>`, `<|assistant|>`).
- Enmascarar el prompt con `-100`.
- SFT 100–200 pasos.
- Misma plantilla para los 4.

### Evaluación

- Exact match en clasificación.
- Token accuracy en la respuesta.
- ROUGE/BLEU en resumen.
- Generaciones cualitativas.
- Comparar antes y después de SFT.

### Limitaciones

- 15M no alcanza para un asistente general.
- El dataset es sintético y pequeño.
- El modelo puede copiar el pasaje en vez de razonar.
- No hay RLHF ni herramientas.
- Los modelos base no están guardados; habría que reentrenarlos y guardar checkpoints.

## Qué esperar

Un asistente muy limitado:

- responde si el formato es fijo;
- clasifica;
- extrae spans;
- no conversa libremente;
- puede fallar fuera de las tres tareas.

El ejercicio sirve para medir **aprendizaje de instrucciones y formato**, no inteligencia general.

## Resultados F18

### Bases

| Modelo | Tokenizer | Params | BPB test | BPB validación |
| --- | --- | ---: | ---: | ---: |
| Modern 15M, `d_ff=960` | BPE 2k | 15.178.112 | **2,648** | **2,637** |
| Clásico 15M | BPE 2k | 15.771.392 | 2,722 | 2,714 |
| Modern 5,8M, `d_ff=832` | BPE 2k | 6.478.336 | 3,113 | 3,111 |
| Clásico 5,8M | Unigram 2k | 5.921.024 | 2,777 | 2,759 |

### SFT

Dataset estandarizado: **360 train / 81 validación** para BPE y Unigram, con los mismos ejemplos.

20 épocas, solo se entrena la respuesta:

| Modelo | Tokenizer | Test token acc | Test exact | OOD token acc | OOD exact |
| --- | --- | ---: | ---: | ---: | ---: |
| Clásico 15M | BPE 2k | **0,520** | **0,333** | 0,510 | **0,333** |
| Modern 15M | BPE 2k | 0,513 | **0,333** | 0,512 | **0,333** |
| Modern 5,8M | BPE 2k | 0,399 | 0,111 | 0,410 | 0,000 |
| Clásico 5,8M | Unigram 2k | 0,713 | 0,123 | **0,825** | 0,000 |

- **El exact match máximo es 0,333**: se acierta aproximadamente una de cada tres tareas, casi
  seguramente la clasificación. Resumen y primera oración no salen exactos.
- **Clásico y Modern 15M empatan** en test y OOD.
- Modern 5,8M es peor.
- Unigram tiene token accuracy alta pero **exact match bajo**: la métrica por token está inflada por
  el tokenizer. En OOD acierta 0 respuestas completas.
- No se midieron generaciones libres; el exact match es sobre la respuesta token a token.

## Generación libre

15 ejemplos por modelo, greedy, 30 tokens:

| Modelo | Exact | Salida típica |
| --- | ---: | --- |
| Clásico 15M | 0,000 | `>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>` |
| Modern 15M | 0,000 | `>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>` |
| Modern 5,8M | 0,000 | `>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>` |
| Unigram 5,8M | 0,000 | `>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>` |

- Todos los modelos **colapsan a repetir `>`** al generar libremente.
- El exact match teacher-forced de 0,333 no se traduce en generación.
- Es el fallo más importante del ejercicio: el modelo aprendió a **imitar tokens** en el formato,
  no a generar respuestas.
- Posibles causas: SFT pequeño, formato con `<|assistant|>` que termina en `>`, y ausencia de
  entrenamiento con rollouts/generación.

## Quinto finalista: BPE + pref/suf + preposiciones

| Etapa | BPE 2k | BPE híbrido |
| --- | ---: | ---: |
| Base BPB test | 2,722 | **2,701** |
| Base BPB validación | 2,714 | **2,691** |
| SFT token accuracy | 0,520 | 0,514 |
| SFT exact match | **0,333** | **0,333** |
| OOD exact match | **0,333** | **0,333** |
| Generación exact | 0,000 | 0,000 |

- El híbrido mejora el BPB de la base por ~0,02.
- En el asistente **no mejora**: token accuracy baja un poco, exact match y OOD quedan igual.
- La generación sigue colapsando a `>`.
- Conclusión: la morfología ayuda marginalmente al LM, **no al asistente**.

## Variante gramatical

Además del híbrido, probé clíticos, contracciones, signos `¿¡«»`, multipalabra y diminutivos.

| Etapa | BPE 2k | Híbrido | Gramática |
| --- | ---: | ---: | ---: |
| BPB test | 2,722 | **2,701** | 2,716 |
| BPB validación | 2,714 | **2,691** | 2,699 |
| SFT token accuracy | **0,520** | 0,514 | 0,506 |
| SFT exact | **0,333** | **0,333** | **0,333** |
| OOD exact | **0,333** | **0,333** | **0,333** |

- La variante gramatical mejora el BPB base por ~0,006 frente a BPE puro, pero **pierde contra el híbrido**.
- En el asistente queda **igual o peor**: token accuracy 0,506, exact 0,333, OOD 0,333.
- Generación gramatical: no medida; los otros cuatro ya colapsaban a `>`.

## F19: borde del prompt

Hipótesis: el prompt terminaba en `>` y el modelo copiaba ese carácter.

Cambio:

```text
<|assistant|>
<respuesta>
```

| Métrica | Antes | Con salto de línea |
| --- | ---: | ---: |
| SFT token accuracy | 0,520 | 0,521 |
| SFT exact | 0,333 | 0,333 |
| Generación exact | 0,000 | 0,000 |
| Salida típica | `>>>>>>>>` | `- - - - - -` |

- El salto de línea **cambia el colapso**, no lo elimina.
- Pasa de copiar `>` a repetir `-`.
- Confirma que el borde del prompt influye, pero **no es la causa principal**.
- El fallo está en la generación/SFT, no solo en el template.

## F20: olvido catastrófico

El SFT no solo falla al generar: también **empeora el modelo base**.

BPB en el corpus F18:

| Dominio | Base test | SFT test | Base validación | SFT validación |
| --- | ---: | ---: | ---: | ---: |
| Narrativo | 2,722 | 2,947 | 2,714 | 2,906 |
| Técnico | 3,347 | 3,596 | 2,715 | 2,955 |
| Código | 2,089 | 2,312 | 2,285 | 2,509 |

- El BPB sube **~0,22–0,25** en todos los dominios.
- El SFT con 360 ejemplos, 20 épocas y LR 1e-4 **sobrescribe** el pretraining.
- Esto explica el colapso: el modelo deja de ser un LM y se convierte en un imitador del dataset.
- El exact match de 0,333 se paga con **pérdida de lenguaje**.

## F21: replay del pretraining

Cada paso del SFT añade una pérdida de lenguaje sobre un lote del corpus original:

```
L = L_SFT + λ · L_LM
```

con `λ = 1`.

| Dominio | Base test | SFT sin replay | SFT con replay |
| --- | ---: | ---: | ---: |
| Narrativo | **2,722** | 2,947 | 2,777 |
| Técnico | **3,347** | 3,596 | 3,371 |
| Código | 2,089 | 2,312 | **2,071** |

| Métrica | Sin replay | Con replay |
| --- | ---: | ---: |
| Token accuracy | **0,520** | 0,474 |
| Exact match | **0,333** | **0,333** |
| Generación exact | 0,000 | 0,000 |
| Salida típica | `>>>>>>>>` | `>>>>>>>>` |

- El replay **reduce mucho el olvido**: narrativo 2,947 → 2,777; técnico 3,596 → 3,371; código incluso mejora.
- Pero no vuelve al base en narrativo/técnico (2,722 / 3,347).
- El exact match sigue en 0,333 y la generación sigue colapsando a `>`.
- **El replay arregla el olvido, no la generación.** Son dos problemas separados.

## F22: token de inicio de respuesta

Añadí un **token especial de inicio** al vocabulario y al embedding, justo después de
`<|assistant|>`:

```
<|assistant|> [START] <respuesta>
```

El token no se entrena como respuesta: solo marca el inicio. Se combinó con replay.

| Métrica | Replay | Replay + START |
| --- | ---: | ---: |
| Token accuracy | 0,474 | 0,474 |
| Exact match | 0,333 | 0,333 |
| BPB narrativo | 2,777 | 2,776 |
| BPB técnico | 3,371 | 3,371 |
| Generación exact | 0,000 | 0,000 |
| Salida típica | `>>>>>>>>` | `>>>>>>>>` |

- El token de inicio **no cambia nada**.
- El replay sigue protegiendo el BPB.
- La generación sigue colapsando a `>`.

## F23: peso en el primer token

Además del replay, multipliqué por 10 la pérdida del **primer token de cada respuesta**.

| Métrica | Replay | Replay + primer token ×10 |
| --- | ---: | ---: |
| Token accuracy | **0,474** | 0,445 |
| Exact match | **0,333** | 0,222 |
| BPB narrativo | 2,777 | **2,750** |
| BPB técnico | 3,371 | 3,360 |
| Generación exact | 0,000 | 0,000 |
| Salida típica | `>>>>>>>>` | `>>>>>>>>` |

- Ponderar el primer token **empeora** token accuracy y exact match.
- El BPB mejora un poco, pero no compensa.
- La generación sigue colapsando a `>`.
- El problema no es solo el primer token: el modelo no aprende la secuencia de respuesta.

## F24: rollout

Entrenamiento con las propias predicciones:

- el modelo genera una respuesta;
- se entrena sobre ese prefijo generado;
- se compara con la respuesta correcta;
- peso 0,5, tamaño 4, más replay;
- 10 épocas.

| Métrica | Replay | Rollout + replay |
| --- | ---: | ---: |
| Token accuracy | **0,474** | 0,289 |
| Exact match | **0,333** | 0,000 |
| BPB narrativo | 2,777 | 2,790 |
| BPB técnico | 3,371 | 3,386 |
| Generación exact | 0,000 | 0,000 |
| Salida típica | `>>>>>>>>` | `>>>>>>>>||||||||` |

- El rollout **empeora** token accuracy y exact match.
- Cambia la salida, pero sigue degenerando.
- Entrenar sobre prefijos generados con etiquetas correctas no basta: el modelo aprende a corregir
  después del error, no a evitarlo.
- Para que el rollout ayude hace falta una **recompensa de secuencia**, no solo cross-entropy.

## Aprendizaje incremental

La idea de “agregar entrenamiento sin quitar lo anterior” es correcta, pero **no ocurre sola**:

- el descenso de gradiente sobreescribe pesos;
- sin replay, la tarea nueva domina;
- con replay, se conserva gran parte de lo anterior;
- con regularización (KL al modelo viejo), se conserva más;
- con LoRA/adapters, se aíslan los cambios;
- con módulos/expertos, se evita interferencia.

En nuestros datos:

| Método | Olvido |
| --- | --- |
| SFT puro | **alto** (BPB +0,22–0,25) |
| SFT + replay | bajo (BPB +0,02–0,06) |
| Rollout | no arregla el olvido ni la generación |

Un aprendizaje incremental razonable sería:

1. conservar un corpus de replay;
2. entrenar la tarea nueva con ese replay;
3. evaluar tareas viejas en cada paso;
4. usar LoRA si el modelo crece;
5. no reemplazar el modelo anterior sin comparar.

## F25: suavizar el gradiente (LR 1e-5)

Misma configuración con replay, pero LR `1e-5` en vez de `1e-4`.

| Métrica | LR 1e-4 | LR 1e-5 |
| --- | ---: | ---: |
| Token accuracy | **0,474** | 0,148 |
| Exact match | **0,333** | 0,000 |
| BPB narrativo | 2,777 | **2,719** |
| BPB técnico | 3,371 | **3,339** |
| BPB código | 2,071 | **2,059** |
| Generación exact | 0,000 | 0,000 |
| Salida típica | `>>>>>>>>` | `>>>>>>>>` |

- El LR bajo **protege el pretraining**: BPB casi idéntico al base, incluso mejor en código.
- Pero **no aprende el SFT**: token accuracy 0,148 y exact 0.
- La generación sigue colapsando a `>`.
- El gradiente importa para el olvido, pero **no explica el colapso**: con LR bajo tampoco genera.

## F26: diagnóstico por tarea y currículum de copia

### SFT 20 épocas, por tarea

| Tarea | Token accuracy | Exact match |
| --- | ---: | ---: |
| Clasificación | **1,000** | **1,000** |
| Resumen | 0,433 | 0,000 |
| Primera oración | 0,433 | 0,000 |

- La clasificación **funciona perfecto**: el entrenamiento sí aprende una tarea.
- Resumen y primera oración **no copian**.
- El exact 0,333 global era solo clasificación.

### Currículum de copia corta

Añadí una tarea trivial: copiar un fragmento de 4 palabras.

5 épocas, 900 ejemplos, replay:

| Tarea | Token accuracy | Exact match |
| --- | ---: | ---: |
| Clasificación | 0,630 | 0,000 |
| Copia corta | 0,394 | 0,000 |
| Primera oración | 0,225 | 0,000 |

- Incluso copiar 4 palabras falla en exact.
- 5 épocas no bastan; la clasificación también cayó.
- El problema no es “resumir”: es **copiar/generar secuencias**.

## F27: tres diagnósticos de capacidad

El currículum a 20 épocas no terminó por contención de GPU; a 5 épocas dio exact 0.

### 1. Sobreajustar 32 ejemplos

100 pasos, LR 1e-3, sin replay:

| Métrica | Valor |
| --- | ---: |
| Token accuracy | **1,000** |
| Exact match | **1,000** |

El modelo **puede copiar** si memoriza. La capacidad no es el problema.

### 2. Copiar una sola palabra

900 ejemplos, 10 épocas, replay:

| Métrica | Valor |
| --- | ---: |
| Token accuracy | 0,578 |
| Exact match | 0,578 |

Copia una palabra el 58% de las veces. Generaliza poco.

### 3. Entrenar solo la respuesta

Sin prompt, solo la respuesta:

| Métrica | Valor |
| --- | ---: |
| Token accuracy | 0,512 |
| Exact match | 0,333 |

El 0,333 vuelve a ser clasificación; no aprende a generar resúmenes.

## Conclusión

- **Capacidad:** sí puede copiar (32 ejemplos → exact 1,0).
- **Generalización:** copiar una palabra → 0,578.
- **Secuencia completa:** resumen/primera oración → 0.
- **El problema es datos/objetivo**, no el tamaño del modelo.

## F28: intento de copia a 5.000 ejemplos

Se generaron 5.000 ejemplos de copia de 1–5 palabras.

1 época, batch 256, sin replay:

| Métrica | Valor |
| --- | ---: |
| Token accuracy | 0,191 |
| Exact match | 0,000 |

- Una época no basta.
- 3 épocas no terminaron por contención de GPU.
- No hay resultado de 5k con épocas suficientes.

## F29: copia de una palabra con más épocas

500 ejemplos de copia de una palabra, batch 64, sin replay:

| Modelo | Épocas | Token accuracy | Exact |
| --- | ---: | ---: | ---: |
| 5,8M Modern | 10 | 0,110 | 0,110 |
| 15M clásico | 10 | 0,350 | 0,350 |
| 15M clásico | 20 | 0,440 | 0,440 |
| **15M clásico** | **50** | **0,570** | **0,570** |

- Más épocas **sí mejoran**: 0,35 → 0,44 → 0,57.
- El 15M supera claramente al 5,8M.
- La copia de una palabra **está aprendiéndose**, pero aún no es fiable.
- Falta ver si llega a 0,9 con 100 épocas o si se estanca.

## F30: 100 épocas y meseta

15M, 500 ejemplos de copia de una palabra:

| Épocas | Exact |
| ---: | ---: |
| 10 | 0,350 |
| 20 | 0,440 |
| 50 | 0,570 |
| **100** | **0,570** |

- Entre 50 y 100 épocas **no hay mejora**.
- La copia de una palabra se estanca en 0,57.
- No es presupuesto de épocas: es el dataset/objetivo.
- 500 ejemplos no alcanzan para generalizar la copia.

## F31: 5.000 ejemplos de una palabra

15M, batch 32, 2 épocas:

| Métrica | Valor |
| --- | ---: |
| Token accuracy | 0,010 |
| Exact match | 0,010 |

- 2 épocas no alcanzan ni para empezar.
- La corrida de 10 épocas no terminó por tiempo.
- No se puede concluir si la variedad rompe la meseta de 0,57.

## F32: 5k a 10 épocas

15M, 5.000 ejemplos, batch 64, sin replay:

| Épocas | Exact |
| ---: | ---: |
| 2 | 0,010 |
| 10 | 0,196 |
| 500 ejemplos, 100 épocas | 0,570 |

- El 5k **mejora con épocas**, pero 10 todavía está lejos.
- No se puede comparar 5k/10 con 500/100: el segundo vio 50.000 ejemplos, el primero 50.000
  también, pero con más variedad.
- El 5k está **subentrenado**, no agotado.
- Siguiente: 30 épocas.

## F33: 5k a 30 épocas

| Dataset | Épocas | Exact |
| --- | ---: | ---: |
| 5.000 | 2 | 0,010 |
| 5.000 | 10 | 0,196 |
| 5.000 | 30 | **0,578** |
| 500 | 100 | 0,570 |

- El 5k con 30 épocas apenas supera el 500/100: **0,578 vs 0,570**.
- Más datos y más épocas **empatan** en la misma meseta.
- La copia de una palabra se estanca alrededor de **0,57–0,58**.
- No es falta de datos ni de épocas: es el **objetivo/tarea**.

## F34: ¿falla la palabra o el cierre?

El dataset de copia de una palabra tiene **un solo token** por respuesta, sin token de fin.

| Métrica | Valor |
| --- | ---: |
| Exact | 0,578 |
| Primera palabra | **0,578** |
| Token accuracy | 0,578 |

- No es el cierre: acierta la palabra el 57,8%.
- El modelo **no copia** el 42,2% de las palabras.
- La meseta es real.

Esto descarta el “solo falla el token de fin”. El problema es el **mecanismo de copia**:
un decoder causal no tiene un puntero explícito al pasaje.

## F35: pointer/copy head

Añadí un head que mezcla:

- distribución del vocabulario;
- copia de tokens anteriores del input;
- compuerta aprendida.

Base 15M congelada, solo se entrena el head, 10 épocas, 5k ejemplos.

| Métrica | Valor |
| --- | ---: |
| Loss final | 0,785 |
| Primera palabra | **0,280** |

- El head **no mejora** el SFT normal (0,578).
- Incluso con copia explícita, la primera palabra baja a 0,28.
- El head aprende la pérdida, pero la compuerta/base congelada no generaliza.
- Hace falta entrenar base + head juntos o un encoder separado.

## F36: copy head con base entrenada

| Configuración | Primera palabra |
| --- | ---: |
| SFT normal | **0,578** |
| Copy head congelado, 10 épocas | 0,280 |
| Copy head + base, 20 épocas | 0,292 |

- Entrenar base + head **casi no mejora** al head congelado.
- Sigue muy por debajo del SFT normal.
- La pérdida baja a 0,52, pero la copia libre no.
- El pointer/copy así implementado **no resuelve** la copia.

## F37: cabeza de inicio/fin

Input: pregunta + pasaje. Salida: índice de inicio y fin del span.

Base 15M congelada, solo cabeza, 10 épocas:

| Métrica | Valor |
| --- | ---: |
| Exact span | **0,055** |
| Loss final | 6,66 |

- El span no se aprende con una cabeza lineal sobre la base congelada.
- 5,5% es peor que el 57,8% del SFT generativo.
- La base no fue entrenada para localizar spans; congelarla no basta.

## F38: span con base entrenada

| Configuración | Exact span |
| --- | ---: |
| Span head congelado, 10 épocas | 0,055 |
| SFT generativo | 0,578 |
| **Span + base, 20 épocas** | **0,682** |

- El span **sí funciona** cuando se entrena la base.
- Supera al SFT generativo: 0,682 vs 0,578.
- La base necesita aprender la alineación pregunta-pasaje.
- 30 épocas en curso.

## F39: span con variantes gramaticales

Se generaron datasets de span para:

- BPE base: 1.226 train / 346 validación;
- BPE híbrido (pref/suf/preposiciones): 1.264 / 355;
- BPE gramática (clíticos, contracciones, signos, multipalabra, diminutivos, diacríticos): 1.247 / 348.

Base BPE:

| Modelo | Exact span |
| --- | ---: |
| BPE + span, 20 épocas | **0,682** |

Variantes:

- Híbrido 10 épocas y gramática 10 épocas **no terminaron** por tiempo.
- No hay resultado de span para las variantes.
- No se puede afirmar que la gramática ayude o no en span.

## F40: span por variante gramatical

20 épocas, base + span, mismo presupuesto:

| Tokenizer | Exact span |
| --- | ---: |
| BPE base | **0,682** |
| BPE híbrido (pref/suf/preposiciones) | 0,665 |
| BPE gramática (clíticos, contracciones, signos, multipalabra, diminutivos, diacríticos) | pendiente |

- El híbrido **empeora** el span: 0,665 vs 0,682.
- La gramática todavía no tiene resultado.
- No hay evidencia de que la morfología ayude al span.

## F41: cierre de variantes en span

| Tokenizer | Exact span |
| --- | ---: |
| BPE base | **0,682** |
| BPE híbrido | 0,665 |
| BPE gramática | 0,603 |

- La gramática **empeora** el span: 0,603.
- El híbrido también empeora: 0,665.
- **BPE base gana**.
- La morfología no ayuda a localizar el span.

## F42: CLI extractivo

Se implementó:

- tokenizer BPE con merges remapeados a los IDs del modelo;
- clasificación por `classifier-domain.pt`;
- copia por `span-joint-20.pt`;
- resumen por primera oración;
- CLI `assistant_extractive.py`.

Pruebas reales:

| Entrada | Salida | Correcto |
| --- | --- | --- |
| Texto narrativo | `tecnico` | no |
| Texto técnico | `tecnico` | sí |
| Código | `codigo` | sí |
| Copiar `hidalgo` | `El hidalgo ` | no exacto |
| Copiar `fotosíntesis` | `La fotosíntesis convierte ` | no exacto |

Conclusión:

- El CLI funciona técnicamente.
- La clasificación no generaliza a textos narrativos largos.
- El span incluye contexto de más.
- **No está listo como asistente de usuario.**

## F43/F44: cierre extractivo y aceptación

Se hizo:

- dataset de clasificación con pasajes completos: 2.573 train / 300 validación;
- clasificador sobre features congeladas: **0,997** en validación;
- clasificador de n-gramas de caracteres: **0,712** en validación;
- copia exacta por búsqueda de frase;
- resumen por primera oración;
- confianza y fallback;
- aceptación sobre textos reales.

Aceptación:

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | **1,000** | 0,912 | 1,000 |
| Técnico | **0,000** | 0,920 | 1,000 |
| Código | 0,880 | 0,890 | 1,000 |

- La copia exacta funciona (~0,9).
- El resumen por primera oración funciona.
- La clasificación **no generaliza**: técnico cae a 0.
- El clasificador del modelo falla por diferencias de tokenizer/features.
- **No está listo como asistente de usuario.**

## F45: tokenizer arreglado y aceptación real

Se corrigió el tokenizer Python:

- merges exportados como **bytes**, no como IDs;
- encode byte a byte idéntico a TypeScript;
- vocabulario alineado al modelo.

El clasificador ahora acierta los ejemplos del CLI:

| Texto | Salida |
| --- | --- |
| Narrativo | `narrativo` |
| Técnico | `tecnico` |
| Código | `codigo` |

Pero la aceptación sobre el corpus técnico sigue fallando:

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | 0,912 | 1,000 |
| Técnico | **0,000** | 0,920 | 1,000 |
| Código | 0,880 | 0,890 | 1,000 |

Los pasajes técnicos de validación son documentación con Markdown y código; el clasificador los
etiqueta como narrativos. El clasificador no cubre esa distribución.

## F46: clasificador real por variante

Datos reales: docs Markdown, código TS y narrativa. 2.192 train / 226 validación.

| Tokenizer | Accuracy | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: |
| BPE base | 0,996 | 1,000 | 0,986 | 1,000 |
| BPE híbrido | **1,000** | 1,000 | 1,000 | 1,000 |
| BPE gramática | **1,000** | 1,000 | 1,000 | 1,000 |

- Las tres variantes generalizan en la validación real.
- Híbrido y gramática empatan en 1,0.
- BPE base queda en 0,996.

Aceptación sobre `tecnico-validation`:

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | 0,912 | 1,000 |
| Técnico | **0,043** | 0,914 | 1,000 |
| Código | 1,000 | 0,660 | 1,000 |

- El clasificador valida 1,0 en docs, pero **no transfiere** al corpus técnico de aceptación.
- La distribución de `tecnico-validation` no es la de `docs`.
- Copia y resumen siguen funcionando.
- **El asistente no está listo para texto técnico libre.**

## F47: preprocesado de símbolos Markdown/código

Se probó un clasificador de n-gramas con preprocesado:

- fences ` ``` ` → `CODEBLOCK`;
- `**` → `BOLD`;
- backticks → `CODE`;
- headings → `HEADING`;
- bullets → `BULLET`;
- citas → `QUOTE`;
- enlaces → `LINK`;
- indentación → `INDENT`;
- operadores → `OP_...`.

| Clasificador | Accuracy | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: |
| N-gramas normal | 0,712 | — | — | — |
| **N-gramas + símbolos** | **0,749** | **0,000** | **1,000** | **1,000** |

- Los símbolos **sí separan técnico/código**.
- Pero el modelo se sesga a técnico y **pierde narrativo**.
- No es una mejora limpia; es otro trade-off.
- No se integró al CLI.

## F48: router de dos ramas

Se probó:

- tokenizer de código con símbolos;
- router determinista código/texto;
- rama texto con el clasificador real;
- aceptación sobre corpus real.

Tokenizer de símbolos:

| Corpus | BPE | Símbolos | Ratio |
| --- | ---: | ---: | ---: |
| Código | 16.801 | 16.857 | 1,003 |
| Técnico | 12.185 | 12.184 | 1,000 |
| Narrativo | 10.322 | 10.322 | 1,000 |

- El tokenizer de símbolos **no comprime mejor**; en código empeora 0,3%.

Router:

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | 0,912 | 1,000 |
| Técnico | **0,986** | 0,914 | 1,000 |
| Código | **0,950** | 0,660 | 1,000 |

- El router por señales estructurales **sí arregla técnico/código** en el corpus.
- Un técnico sin Markdown sigue cayendo en narrativo.
- La copia en código es débil: 0,66.

## Estado de las 4 tareas siguientes

| Tarea | Estado |
| --- | --- |
| 1. Exact match y generaciones | **hecho**: exact match y generación; generación falla |
| 2. Estandarizar tokenizer/dataset | **hecho**: 360/81 iguales |
| 3. Subir épocas si hay señal | **hecho**: 20 épocas |
| 4. Probar fuera de las tres tareas | **hecho**: Lazarillo OOD |

## Estado

- Dataset generado: `data/assistant-bpe-*.json` y `data/assistant-unigram-*.json`.
- SFT implementado en `lab/tokenizers/train_sft.py`.
- Tokenizers F18 comunes en `lab/tokenizers/export-gpu-f18.ts`.
- Checkpoints base guardados en `data/gpu/ckpt-*-f18.pt`.
- Resultados en `data/tokenizer-gpu-f18-bases.json` y `data/tokenizer-gpu-sft.json`.

## Siguiente paso

1. Evaluar exact match y generaciones, no solo token accuracy.
2. Igualar dataset/tokenizer para comparar de verdad.
3. Subir épocas si hay señal.
4. Probar el modelo fuera de las tres tareas.
