# Longitud vs dominio en técnico

## Pregunta

¿El fallo técnico se debe a que entrenamos con pasajes largos?

## Diseño

Clasificador binario narrativo/técnico:

- n-gramas de caracteres 3–5;
- hash 4.096;
- dos modelos:
  - **solo largos**;
  - **estratificado** por longitud.
- Validación: 230 pasajes técnicos/narrativos/código.

Bins:

- 30–100 palabras;
- 100–250;
- 250–600.

## Resultado

| Técnico | Solo largos | Estratificado |
| --- | ---: | ---: |
| 30–100 | 0,9285 | **0,9300** |
| 100–250 | 0,9982 | 0,9982 |
| 250–600 | 1,0000 | 1,0000 |

Narrativo: 1,0 en todos los bins.

- La estratificación mejora **0,0015** en corto.
- No hay una caída grande por longitud.
- El clasificador ya maneja corto si es del mismo dominio.

## Conclusión

> **La longitud no es el cuello principal en nuestros datos. El fallo de “La fotosíntesis…” es dominio: biología fuera del corpus de software/ML.**

La literatura sí reporta caídas por cross-length (14% largo→corto), pero aquí el dominio es más importante.

## Implicación

- No basta con cortar pasajes largos.
- Hay que añadir **subdominios técnicos**:
  - biología;
  - medicina;
  - derecho;
  - ingeniería;
  - documentación de software.
- Evaluar por subdominio, no solo por longitud.

## Verificación

- `data/tokenizer-gpu-length-classifier.json`
- [tecnico-prosa.md](tecnico-prosa.md)
