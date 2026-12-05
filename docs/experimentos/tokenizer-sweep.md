# Screening de 10 tokenizers

## Diseño

LM pequeño de 5,8M:

- `d_model=256`, 6 bloques, `d_ff=1024`;
- 100 pasos;
- mismo corpus ampliado;
- misma seed;
- BPB por dominio.

No es el 30M; es un screening para descartar combinaciones.

## Resultados

| # | Combinación | Params | BPB test | Técnico | Código |
| ---: | --- | ---: | ---: | ---: | ---: |
| 08 | prefijo+sufijo+símbolos | 5,816M | **2,9745** | 4,2675 | 3,4218 |
| 06 | símbolos | 5,795M | 2,9764 | 4,3121 | 3,2534 |
| 01 | prefijos | 5,793M | 2,9777 | 4,2512 | 3,3233 |
| 02 | sufijos | 5,807M | 2,9870 | 4,3535 | 3,3088 |
| 00 | base | 5,789M | 2,9915 | 4,2963 | 3,2761 |
| 03 | prefijo+sufijo | 5,811M | 2,9963 | 4,1729 | 3,3537 |
| 05 | pref+suf+preposiciones | 5,819M | 2,9973 | 4,3322 | 3,6917 |
| 09 | todo | 5,837M | 3,0101 | 4,2393 | 3,2255 |
| 04 | preposiciones | 5,797M | 3,0188 | 4,2946 | 3,2977 |
| 07 | gramática | 5,802M | 3.0246 | 4,2499 | 3,3154 |

## Lectura

- Mejor: **prefijo+sufijo+símbolos**, 2,9745.
- Base: 2,9915.
- Mejora: **0,0170 BPB** (~0,6%).
- El top 3 está separado por **0,003 BPB**; es ruido.
- Preposiciones y gramática **empeoran**.
- “Todo” empeora: demasiados extras diluyen.

## Veredicto

> **Ninguna combinación promete una mejora grande. La mejor gana 0,6%, dentro del ruido de una sola seed.**

No se puede descartar definitivamente con 100 pasos/5.8M, pero **no hay señal fuerte**.

## Qué haría para cerrar

1. Top 3 (08, 06, 01) a 15M/500, 3 seeds.
2. Comparar contra base.
3. Solo si alguna gana >0,02 BPB consistente, llevar a 30M.

## Confirmación a 15M

| Tokenizer | Params | BPB test | Narrativo | Técnico | Código |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 15,77M | 2,4246 | 2,3494 | 3,1655 | 1,9263 |
| pref+suf+símbolos | 15,81M | 2,1874 | 2,1874 | 3,0973 | 1,7970 |
| **símbolos** | **15,78M** | **2,1468** | **2,1468** | **3,1112** | **1,8154** |

- **Símbolos solos es el mejor: 2,1468.**
- Gana 0,2778 BPB al base.
- Gana en los tres dominios.
- Pref+suf+símbolos queda segundo.
- Una seed; falta replicar.

## Veredicto actualizado

> **Símbolos solos no era el problema: era la mejor combinación a 15M. Gana 0,278 BPB al base.**

## Pendiente

- Prefijos a 15M/500.
- 3 seeds del ganador.
- Si se sostiene, llevar a 30M.

## 30M con símbolos

Mismo modern30 iso, 1.000 pasos, contexto 128:

| Modelo | Tokenizer | BPB test | Narrativo | Técnico | Código |
| --- | --- | ---: | ---: | ---: | ---: |
| modern30-128 | BPE | 1,9677 | 1,9879 | 2,7869 | 1,3458 |
| **modern30-256** | **BPE** | **1,8731** | **1,8905** | **2,7012** | **1,2466** |
| modern30-128 | símbolos | **1,8132** | **1,8132** | 2,7913 | 1,2485 |

- Símbolos gana **0,0599 BPB global** al modern30-256.
- Gana **0,0773 en narrativo**.
- **Pierde 0,0901 en técnico.**
- Código empata.
- La ganancia global viene del narrativo, no de técnico.

## Veredicto

> **Símbolos no es mejor para todo: gana narrativo, pierde técnico. Globalmente baja 0,06, pero el asistente técnico empeoraría.**

No se adopta para el asistente único. Tendría sentido como rama narrativa.

## Verificación

- `data/tokenizer-gpu-base-30m-modern-symbols.json`
- `data/gpu/base-30m-modern-symbols.json`
- Checkpoint: `data/gpu/ckpt-30m-modern-symbols.pt`
- [modernizacion.md](modernizacion.md)
