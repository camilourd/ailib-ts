# Cómo se llegó al modelo final

## Resumen

Modelo final:

- base BPE de 500 pasos;
- clasificador de dominio;
- span head de 20 épocas;
- router estructural;
- copia exacta normalizada.

## Línea de tiempo

### 1. Base de 15M

F18: 15M clásico, BPE 2048, 200 pasos.

- BPB test: 2,722.
- Sirvió para el primer span de 0,682.

### 2. Tokenizer de símbolos

Se probó un vocabulario con símbolos de Markdown/código.

- 200 pasos, seed 1: código 2,059.
- 3 semillas: BPE 2,0448 vs símbolos 2,0735; no significativo.
- 500 pasos, 3 semillas: BPE **1,4450** vs símbolos 1,4789; símbolos peor.
- **Decisión: no usar tokenizer de símbolos.**

### 3. Base de 500 pasos

F52: mismo 15M, 500 pasos BPE.

- BPB test: **2,4213**.
- BPB validación: **2,4247**.
- Checkpoint: `data/gpu/ckpt-classic15-500.pt`.

### 4. Clasificador

Sobre features de la base 500:

- 2.573 train / 300 validación;
- accuracy **0,9967**;
- checkpoint: `data/gpu/classifier-domain-500.pt`.

### 5. Span

| Base | Épocas | Exact span |
| --- | ---: | ---: |
| 200 | 20 | 0,682 |
| 500 | 10 | 0,578 |
| **500** | **20** | **0,7254** |

- 10 épocas: subentrenado, se descartó.
- 20 épocas: **nuevo mejor**, se adoptó.
- Checkpoint: `data/gpu/span-500-20.pt`.

### 6. Copia en código

El fallo 0,66 era de **espacios/saltos de línea**, no del modelo.

Se cambió la búsqueda exacta por una búsqueda que tolera whitespace:

- `find_phrase(passage, phrase)`;
- regex con `\s+`;
- conserva el texto original;
- confianza 0,99.

Aceptación:

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | **1,000** | 1,000 |
| Técnico | 0,986 | **1,000** | 1,000 |
| Código | 0,950 | **1,000** | 1,000 |

## Comandos de reproducción

### Base 500

```powershell
python lab/tokenizers/train_gpu_fair.py `
  --seed 1 --steps 500 `
  --model 384 --blocks 8 --hidden 1536 --heads 8 `
  --context 128 --batch 2 --grad-accum 4 `
  --activation-checkpoint `
  --save data/gpu/ckpt-classic15-500.pt `
  --out data/gpu/base-500-save.json `
  --names f18-mixture-bpe-2k
```

### Clasificador

```powershell
python lab/tokenizers/train_classifier_v2.py `
  --checkpoint data/gpu/ckpt-classic15-500.pt `
  --out data/gpu/classifier-domain-500.pt
```

### Span 500

```powershell
python lab/tokenizers/train_span.py `
  --checkpoint data/gpu/ckpt-classic15-500.pt `
  --out data/gpu/span-500-20.json `
  --save data/gpu/span-500-20.pt `
  --steps 20 --batch-size 32 --lr 1e-4 --train-base `
  --data assistant-bpe-span `
  --model 384 --blocks 8 --hidden 1536 --heads 8 --variant classic
```

### Aceptación

```powershell
python lab/tokenizers/acceptance_assistant.py
```

## Artefactos

| Archivo | Bytes | SHA-256 |
| --- | ---: | --- |
| `data/gpu/ckpt-classic15-500.pt` | 189.393.168 | `a4c07a20dc7fab0d7b16f0fc3b25f50590503b3c034d1c3e30b128a4585740ef` |
| `data/gpu/span-500-20.pt` | 63.127.017 | `1aeea917a5cc2a896ab0cbf669440b183c77d7929793cbe94ad33bedd1cc8037` |
| `data/gpu/classifier-domain-500.pt` | 6.741 | `23b727a88c129511321dd2d5e7a0b35b4878e74758e80579b18ab16baecd0d69` |
| `data/tokenizer-f18-bpe-merges.json` | 95.166 | `1d800c5679497b21fdf9d29a63077c9a9ff4d4494c8c869834df7b3615b10569` |
| `data/tokenizer-f18-bpe-vocab.json` | 22.338 | `ea951201341767d385445834ae2a96a8f9d9e032eaa8493e6e08c76e6ba4a0c6` |

Los checkpoints están en `data/gpu/`, que está en `.gitignore` por tamaño. Los checksums permiten
verificar que no se corrompieron; para reconstruirlos están los comandos de arriba.

## Decisiones

1. BPE, no tokenizer de símbolos.
2. Base 500, no 200.
3. Span 500 a 20 épocas.
4. Router estructural para clasificación.
5. Copia exacta normalizada, no span, cuando la frase está en el texto.
6. No se reemplaza el span de 0,682 hasta tener uno mejor; 0,7254 lo reemplaza.

## Límites

- Técnico sin Markdown sigue cayendo en narrativo fuera del corpus.
- La copia exacta funciona si la frase está; si no, cae al span con confianza 0,4.
- No es un asistente general.
- Falta aceptación 500.

## Verificación

- Tests: **220/220**.
- Build y lint: ok.
- Reportes:
  - [base-500.md](base-500.md)
  - [tokenizer-simbolos-3-semillas.md](tokenizer-simbolos-3-semillas.md)
  - [router-dos-ramas.md](router-dos-ramas.md)
