# Benchmark externo OOD

## Qué es

No existe un benchmark estándar para clasificar narrativo/técnico/código con este asistente. Se construyó un set **externo OOD** con fuentes públicas, separado del corpus de entrenamiento.

### Narrativo

- *La Regenta*, Leopoldo Alas.
- Project Gutenberg #17073.
- https://www.gutenberg.org/cache/epub/17073/pg17073.txt

### Técnico

Wikipedia en español, temas no usados en el corpus:

- Arquitectura;
- Economía;
- Lingüística;
- Astronomía;
- Estadística;
- Ingeniería civil;
- Medicina interna;
- Derecho administrativo.

### Código

Repos públicos:

- VS Code `arrays.ts`;
- Node.js `fs.js`;
- CPython `os.py`.

## Resultado

| Grupo | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | **0,970** | 1,000 | 1,000 |
| Técnico | **0,570** | 1,000 | 1,000 |
| Código | **0,950** | 1,000 | 1,000 |

## Lectura

- Narrativo y código aguantan fuera de distribución.
- **Técnico cae de 1,0 interno a 0,57 externo.**
- El clasificador aprendió documentación de software/ML, no técnica amplia.
- Copia y resumen no dependen del clasificador y siguen en 1,0.

## Diagnóstico

> **El 1,0 interno era optimista. En técnico real, el asistente falla 43% de las veces.**

No es un problema de tokenizer ni de span: es **distribución del clasificador**.

## Qué haría

1. Entrenar clasificador con técnica amplia (Wikipedia, manuales, papers).
2. Validar por tema dejado fuera.
3. Comparar contra encoder preentrenado.
4. No declarar “técnico resuelto” hasta superar 0,85 externo.

## Estado

| Prueba | Resultado |
| --- | ---: |
| Aceptación interna 500 | 1,000 |
| Benchmark externo narrativo | 0,970 |
| **Benchmark externo técnico** | **0,570** |
| Benchmark externo código | 0,950 |

## Verificación

- `lab/tokenizers/external_benchmark.py`
- `data/external-benchmark.json`
- `data/gpu/external-benchmark.json`
- [aceptacion-500.md](aceptacion-500.md)
- [asistente-simbolos.md](asistente-simbolos.md)
