# Análisis exploratorio, limpieza y preparación de datos de Airbnb en Nueva York
Grupo 3 — Kevin Sánchez y Adrian Lara — ITQ

## 1. Comprensión del negocio
El objetivo es preparar los datos históricos de anuncios de Airbnb para una futura regresión de precio por noche. Se sigue CRISP-DM (Chapman et al., 2000). El alcance comprende precios positivos de hasta USD 1.000 y estancias mínimas de 1 a 365 noches.

## 2. Comprensión de los datos
Fuente: Dgomonov (2019), Kaggle. El conjunto contiene 48,895 filas y 16 columnas. La mediana original del precio es USD 106.00 y su asimetría es 19.12. Se exploran distritos, tipos de habitación, distribución de precios, reseñas y coordenadas. El diccionario se entrega por separado.

Medianas por distrito:
| neighbourhood_group | mediana_USD |
| --- | --- |
| Bronx | 65.0 |
| Brooklyn | 90.0 |
| Manhattan | 150.0 |
| Queens | 75.0 |
| Staten Island | 75.0 |

## 3. Preparación de los datos
Se preserva el original, se verifica unicidad, se convierten fechas, se imputan ceros solo cuando no existen reseñas y se completan textos ausentes. Los límites operativos de precio y estancia definen el segmento, no prueban errores. Se conservan los atípicos de reseñas y anfitriones. El logaritmo es un objetivo alternativo, no un predictor. Se registra cada exclusión.
| regla | filas_antes | filas_despues | filas_eliminadas |
| --- | --- | --- | --- |
| R1 duplicados exactos | 48895 | 48895 | 0 |
| R2 last_review a fecha | 48895 | 48895 | 0 |
| R3 faltantes (sin eliminar filas) | 48895 | 48895 | 0 |
| R4 precio no positivo | 48895 | 48884 | 11 |
| R5 noches fuera de 1 a 365 | 48884 | 48870 | 14 |
| R6 precio mayor a 1000 | 48870 | 48631 | 239 |
| R7 atípicos reales (se mantienen) | 48631 | 48631 | 0 |

## 4. Modelado
Se propone Random Forest Regressor con codificación de categorías en un Pipeline. Se divide 80/20 con semilla 42; el preprocesamiento futuro se ajustará únicamente con entrenamiento (Scikit-learn developers, s. f.-a, s. f.-b). No se entrena el modelo. Se propone MAE, RMSE y R².

## 5. Evaluación
Retención: 99.46%. Filas finales: 48,631. Mediana final: USD 105.00. Nulos de predictores y objetivo: 0.
| indicador | Antes | Después | Cambio |
| --- | --- | --- | --- |
| Filas | 48895 | 48631 | -264 |
| Columnas originales | 16 | 16 | 0 |
| Nulos en columnas originales | 20141 | 9911 | -10230 |
| Nulos en predictores y objetivo | 10052 | 0 | -10052 |
| Duplicados exactos | 0 | 0 | 0 |
| ID repetidos | 0 | 0 | 0 |
| Precios no positivos | 11 | 0 | -11 |
| Precios superiores a 1000 | 239 | 0 | -239 |
| Noches fuera de 1 a 365 | 14 | 0 | -14 |
| Disponibilidad fuera de 0 a 365 | 0 | 0 | 0 |
| Fechas ausentes justificadas | 10052 | 9911 | -141 |

Limitaciones: datos de 2019; precios publicados, no transacciones; exclusión de lujo y estancias superiores a un año; falta de amenidades y demanda observada. No se puede establecer causalidad ni desempeño predictivo.

## 6. Despliegue
Abrir el notebook, cargar AB_NYC_2019.csv si es necesario y ejecutar todas las celdas en orden. Los CSV, registros, diccionario y controles se guardan en resultados_airbnb. No se modifica el archivo original. Para nuevos modelos se deben separar objetivos de predictores y repetir el preprocesamiento dentro de cada partición.

## Conclusiones y recomendaciones
Se conservaron 48,631 observaciones y se documentaron 264 exclusiones. Se verificó la integridad del original y la ausencia de nulos en las variables de modelado. Se recomienda validar umbrales con el contexto del negocio, explorar barrios con codificación adecuada y realizar una validación temporal o por anfitrión antes de utilizar predicciones reales.

## Referencias
Dgomonov. (2019). *New York City Airbnb Open Data* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data

Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS. https://www.kde.cs.uni-kassel.de/lehre/ws2012-13/kdd/files/CRISPWP-0800.pdf

Scikit-learn developers. (s. f.-a). *Common pitfalls and recommended practices*. Scikit-learn. https://scikit-learn.org/stable/common_pitfalls.html

Scikit-learn developers. (s. f.-b). *RandomForestRegressor*. Scikit-learn. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
