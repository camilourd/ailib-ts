# Corpus

`quijote.txt` es un extracto de **Don Quijote de la Mancha**, de Miguel de Cervantes, a partir del
texto del Proyecto Gutenberg (eBook #2000), de dominio público.

- Fuente: `https://www.gutenberg.org/ebooks/2000`
- Copia de trabajo: `https://raw.githubusercontent.com/GITenberg/Don-Quijote_2000/master/2000-8.txt`
- El original está en ISO-8859-1; `lab/lm/prepare-quijote.mjs` lo convierte a UTF-8 y recorta los
  primeros 200.000 caracteres de la novela.
- El archivo completo descargado (`quijote-full.txt`) no se versiona.
- `quijote-bpe.json`: merges del BPE entrenado con el 90 % inicial y vocabulario 512 (256 merges);
  0,434 tokens/carácter. Los scripts están en `lab/lm/prepare-quijote.mjs` y `lab/lm/train-bpe.ts`.
- `pretrain-seed-1.json`: curvas del preentreno de la semilla 1; los checkpoints van a `checkpoints/`
  y no se versionan.
- `pretrain-seed-2.json`: curvas de la semilla 2 para comparar.
- `sft-quijote.json`: 16 pares de train y 6 de validación para el SFT.
- `sft-report.json`: pérdidas, perplejidades y muestras antes/después del SFT.
- `inference-baseline.json`: tokens/s, latencia y memoria de la generación sin caché.
- `inference-kv-cache.json`: comparación sin caché vs KV cache, con salida idéntica.
- `sampling-report.json`: muestras con temperatura, top-k y top-p.
- `quantization-report.json`: tamaño y perplejidad de float32, INT8 por canal y por tensor.
- `selective-quantization.json`: variantes por módulo y su perplejidad.
- `tokenizers-report.json`: comparación byte, carácter, BPE y palabra en BPB.
- `lazarillo.txt`: texto externo de *Lazarillo de Tormes* (Gutenberg #320) para el holdout.
- `tokenizer-baselines.json`: F9.0, baselines exactos sobre Quijote y Lazarillo.
- `tokenizer-program.json`: F9.1, genoma mínimo lossless (palabra/carácter).
- `tokenizer-pilot.json`: F9.2, 200 aleatorios + SGE 20×10 sobre 20k/8k/10k.
- `tokenizer-sweep.json`: F9.3, 100×100 SGE, 358 únicos y mejor por vocabulario.
- `tokenizer-context.json`: F9.3a, DP contextual (resultado negativo: mismo tokens que sin contexto).
- `tokenizer-semantic.json`: F9.3b, base vs terminaciones vs etiquetas con BPB proxy.
- `tokenizer-sweep-v2.json`: F9.3c, 480 combinaciones y cuatro operadores; todos empatan en 0,429.
- `tokenizer-lm-quick.json`: F9.4 proxy, BPB de BPE/substring/palabra/carácter.
- `tokenizer-hybrid-quick.json`: F9.4b proxy, BPE vs BPE+sufijos.
- `tokenizer-gpu.json`: F9.4b GPU, BPE vs prefijos/sufijos/números en BPB.
- `tokenizer-gpu-8m.json`: F11.4 comparación GPU ~5,8M de familias a 2k.
- `tokenizer-gpu-hybrids.json`: F11.5 híbridos BPE+prefijo/sufijo/números.
- `tokenizer-gpu-fair-complete.json`: F11.5 tabla completa familias + híbridos.
- `tokenizer-vocab-sweep.json`: F11.6a barrido 2k/8k/16k con vocabulario real.
- `tokenizer-gpu-var-small.json`: F11.6b variación 1,9M/100 pasos.
- `tokenizer-gpu-var-context64.json`: F11.6b variación 5,8M/100/contexto64.
- `tokenizer-gpu-variations.json`: F11.6b tabla completa de variaciones 1,9M/contexto.
- `tokenizer-gpu-arch.json`: F11.6b pre/post-norm, GRU y LSTM.
- `tokenizer-gpu-arch-variants.json`: F11.6b modern, NoPE y paralelo.
- `tokenizer-gpu-modern-bpe-400.json`: F11.6b Modern 400 con las 4 variantes BPE.
- `tokenizer-gpu-modern-bpe-400-lowlr.json`: F11.6b Modern 400, LR 1e-4 + cosine.
- `tokenizer-gpu-modern-complete.json`: F11.6b matriz completa Modern 100/400 con BPE, WordPiece y Unigram.
- `tokenizer-gpu-best-seeds.json`: F11.6c 3 semillas de Unigram y WordPiece.
- `corpora/`: F12.0 narrativo, técnico y código con split 70/15/15.
- `tokenizer-zoo-reduced.json`: F12.1 BPE/SP/WordPiece/Unigram 2k/8k por dominio.
- `tokenizer-gpu-domains-100.json`: F12.2 cribado LM por dominio, 100 pasos.
- `tokenizer-gpu-narrativo-400-seed1.json`: F12.2b BPE 2k narrativo a 400 pasos (señal negativa).
- `tokenizer-gpu-domains-100-seeds.json`: F12.2c 3 semillas a 100 pasos, narrativo/técnico.
- `tokenizer-gpu-hybrid-seeds.json`: F12.2d BPE prefijo+sufijo vs puro, 3 semillas.
- `tokenizer-gpu-modern-matched-100.json`: F12.2e Modern d_ff=832, 3 semillas.
- `tokenizer-gpu-modern-wd-100.json`: F12.2f Modern d_ff=832 + weight decay 0.1.
- `tokenizer-gpu-modern-dropout-100.json`: F12.2g Modern + dropout.
- `tokenizer-gpu-modern-tie-100.json`: F12.2g Modern + tied embeddings.
- `tokenizer-gpu-modern-layerscale-100.json`: F12.2g Modern + LayerScale.
- `tokenizer-bpe-variants.json`: F12.4 vocabulario y mezcla de dominios.
- `tokenizer-bpe-dropout.json`: F12.4 BPE-dropout intrínseco.
- `tokenizer-regex.json`: F12.5 BPE con pre-tokenización regex.
- `tokenizer-gpu-prepositions-seed1.json`: F12.5 BPE + preposiciones, seed 1.
- `tokenizer-gpu-modern-full.json`: F12.6 Modern 832, 3 dominios × BPE 2k/8k × 3 semillas.
- `tokenizer-gpu-classic-codigo-8k.json`: F12.6 control clásico código BPE 8k, 3 semillas.
- `tokenizer-gpu-moe-narrativo-seed1.json`: F13.1 MoE 4 expertos top-1, semilla 1.
- `tokenizer-gpu-f13-dense.json`: F13.0 denso en mezcla de dominios.
- `tokenizer-gpu-f13-moe.json`: F13.0 MoE en mezcla de dominios.
- `tokenizer-gpu-f13-moe-balance.json`: F13.0 MoE con load balancing.
- `tokenizer-gpu-f13-moe-random.json`: F13.0 MoE con router aleatorio.
- `tokenizer-gpu-f14.json`: F14 5,8M vs 15M, 3 semillas.
- `tokenizer-gpu-f14-progressive.json`: F14.2 crecimiento 6→8 con zero-init.
- `tokenizer-gpu-f14-resume.json`: F14.0 reanudación exacta 20→40.
- `tokenizer-gpu-f14-distill.json`: F14.3 teacher 6 + student 8 con destilación.
- `tokenizer-gpu-f14-variants.json`: F14.4 freeze, más pasos y Net2Net de anchura.
- `tokenizer-gpu-f15-30m-dry.json`: F15 dry run de 30M.
- `tokenizer-gpu-f15-30m-100.json`: F15 30M a 100 pasos.
- `tokenizer-gpu-f16-schedule-seed1.json`: F16 constante vs cosine a 200 pasos, seed 1.
- `tokenizer-gpu-f16-const-200-3seeds.json`: F16 constante 200 con 3 semillas.
- `tokenizer-gpu-f17-seed1.json`: F17 cosine bajo y Modern 15M, seed 1.
- `tokenizer-gpu-f18-bases.json`: F18 bases comunes para SFT.
- `tokenizer-gpu-sft.json`: F18 SFT de los 4 finalistas.
- `tokenizer-gpu-sft5.json`: F18 SFT 5 épocas con exact match.
- `tokenizer-gpu-sft20.json`: F18 SFT 20 épocas con exact match.
- `tokenizer-gpu-ood.json`: F18 evaluación fuera de dominio (Lazarillo).
- `tokenizer-gpu-generation.json`: F18 generación libre; todos colapsan a `>`.
- `tokenizer-f18-bpe-vocab.json`, `tokenizer-f18-unigram-vocab.json`: bytes de vocabulario para decodificar.
- `assistant-*-ood.json`: sets OOD.
- `assistant-*.json`: datasets de instrucciones BPE/Unigram.
- `f14-mixture-bpe-2k` (en `data/gpu/`): mezcla F14 con train completo.
- `morphology-reference.json`: F10.0, 800 formas verbales finitas con tallo/sufijo/tiempo.
- `morphology-review.csv`: F10.0, 100 formas para revisión humana.
- `morphology-reference-reviewed.json`: F10.0, 795 formas tras revisar 100 decisiones.
- `morphology-review-fixed.csv`: F10.0, CSV corregido y auditado.
- `morphology-review-audit.json`, `morphology-review-decisions.json`: F10.0, auditoría y decisiones.
- `tokenizer-benchmark.json`: F10.1, métricas multidimensionales de los tokenizers.
- `tense-probe.json`: F10.2, accuracy de tiempo verbal con LM congelado.
- `tokenizer-evolution-f10.json`: F10.3, evolución con fitness frontera/ED.

El extracto se usa solo para entrenar el LM pequeño de F6.
