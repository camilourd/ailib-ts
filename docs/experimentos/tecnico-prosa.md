# Clasificador de prosa técnica

## Problema

El clasificador general etiquetaba documentación técnica sin Markdown como narrativa.

## Datos

- Técnico: docs Markdown despojados de símbolos + `tecnico-train`.
- Narrativo: `narrativo-train` + Quijote.
- Código: `codigo-train`.
- Balance exacto: **375 por clase**.
- Validación: 230 pasajes técnicos/narrativos/código.

## Modelo

- n-gramas de caracteres 3–5;
- hash 4.096;
- regresión logística;
- 500 épocas.

## Resultado

| Clase | Accuracy |
| --- | ---: |
| Narrativo | **1,000** |
| Técnico | **1,000** |
| Código | **1,000** |
| Global | **1,000** |

- El clasificador funciona en prosa técnica de docs.
- Un texto técnico muy corto (“La fotosíntesis…”) todavía cae en narrativo; el modelo se entrenó con pasajes largos.
- Se usa como fallback cuando no hay Markdown ni código.

## Aceptación

| Dominio | Clasificación | Copia | Resumen |
| --- | ---: | ---: | ---: |
| Narrativo | 1,000 | **1,000** | 1,000 |
| Técnico | 0,986 | **1,000** | 1,000 |
| Código | 0,950 | **1,000** | 1,000 |

## Límite

> **Funciona en prosa técnica tipo documentación; no en cualquier frase técnica corta. Sigue sin ser un clasificador general de “técnico”.**

## Verificación

- `data/tokenizer-gpu-technical-prose.json`
- `data/tokenizer-gpu-acceptance.json`
- [30m.md](30m.md)
