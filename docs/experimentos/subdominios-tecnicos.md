# Subdominios técnicos: biología, medicina, derecho, ingeniería

## Pregunta

¿El fallo técnico viene de que el clasificador solo vio software?

## Datos

Se descargaron extractos de Wikipedia en español:

| Subdominio | Pasajes |
| --- | ---: |
| Biología | 79 |
| Medicina | 55 |
| Derecho | 40 |
| Ingeniería | 50 |
| Software (docs) | 1.279 |
| Narrativo | 1.067 |

## Diseño

Clasificador binario narrativo/técnico con n-gramas de caracteres.

Dos modelos:

1. **Solo software** + narrativo.
2. **Mezcla de subdominios** + software + narrativo.

Validación: los subdominios Wikipedia, no vistos en el modelo 1.

## Resultado

| Subdominio | Solo software | Mezcla |
| --- | ---: | ---: |
| Biología | **1,000** | **1,000** |
| Medicina | **1,000** | **1,000** |
| Derecho | **1,000** | **1,000** |
| Ingeniería | **1,000** | **1,000** |

- El modelo solo-software generaliza perfecto a los cuatro subdominios.
- Añadir subdominios no mejora nada.
- La hipótesis de “falta diversidad de subdominios” **no se sostiene en esta muestra**.

## Interpretación

- Los n-gramas capturan el **estilo técnico** (léxico, puntuación, longitud de frase), no solo el tema.
- Wikipedia técnica es muy distinta de la narrativa; el clasificador la separa fácil.
- La muestra es pequeña y enciclopédica; no prueba que todo texto técnico funcione.
- El fallo de una frase corta como “La fotosíntesis…” no se reproduce con pasajes técnicos completos.

## Conclusión

> **En esta muestra, el dominio no fue el problema: el clasificador solo-software ya reconoce biología, medicina, derecho e ingeniería. La hipótesis de subdominios no se confirma.**

## Siguiente

- Probar textos técnicos **reales y variados**, no solo Wikipedia.
- Incluir divulgación, manuales, informes y frases cortas.
- Medir por fuente y longitud.
- No añadir subdominios a ciegas.

## Verificación

- `data/tokenizer-gpu-subdomain.json`
- [longitud-tecnico.md](longitud-tecnico.md)
- [tecnico-prosa.md](tecnico-prosa.md)
