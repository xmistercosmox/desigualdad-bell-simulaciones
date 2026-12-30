# De los conjuntos al entrelazamiento: simulaciones S1–S4

Código, resultados numéricos y figuras del artículo *De los conjuntos al entrelazamiento*, sobre la enseñanza de la desigualdad de Bell con teoría de conjuntos y simulaciones Monte Carlo.

**Autor:** C.W. Tancayllo Chacca

**DOI:** [10.5281/zenodo.25776200](https://doi.org/10.5281/zenodo.25776200) (versión 1.0.0, archivada en Zenodo)

## Qué hace cada simulación

| Simulación | Pregunta | Resultado principal |
|---|---|---|
| S1. Poblaciones clásicas | ¿Puede una población con propiedades preexistentes violar la desigualdad de Wigner? | 0 violaciones en 10 000 poblaciones |
| S2. Filtros en serie | ¿El 12,5 % de tres filtros prueba la no localidad? | No: un modelo local da 0,1251 ± 0,0003 |
| S3. Pares singlete y Wigner | ¿Qué modelo viola W ≥ 0? | Solo el cuántico: W = −0,126 ± 0,002 en θ = 60° |
| S4. CHSH | ¿Algún modelo local supera el límite 2? | No; el cuántico da \|S\| = 2,833 ± 0,004 en θ = 45° |

Los datos son simulados: ilustran las predicciones de la mecánica cuántica y de un modelo de variables ocultas locales, no son mediciones de laboratorio.

## Cómo reproducir los resultados

Hace falta Python 3 (probado con 3.12.10).

```
pip install -r requirements.txt
python simulaciones.py
```

El programa tarda unos segundos y vuelve a generar `resultados.json` y la carpeta `figuras/`. Las semillas son fijas: 2026 para la secuencia principal y 2027 para las 2 000 réplicas del análisis de significancia. Puede aparecer un aviso sobre un espacio fino que falta en la fuente STIX; no afecta a los resultados.

## Contenido

- `simulaciones.py`: las cuatro simulaciones y las figuras.
- `resultados.json`: valores numéricos citados en el artículo.
- `figuras/`: figuras en PNG y PDF.
- `requirements.txt`: versiones de NumPy y Matplotlib usadas.

| Figura del artículo | Archivo |
|---|---|
| 1 | `fig0_venn` |
| 2 | `fig_secuencia` |
| 3 | `fig1_S1_clasico` |
| 4 | `fig2_S2_filtros_serie` |
| 5 | `fig3_S3_wigner_singlete` |
| 6 | `fig5_S3_significancia` |
| 7 | `fig4_S4_chsh` |

## Licencia

Este repositorio se distribuye con la [licencia MIT](LICENSE).
