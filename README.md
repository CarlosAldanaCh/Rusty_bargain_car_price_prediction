# Predicción del precio de autos usados con modelos de Gradient Boosting

## Descripción general

Rusty Bargain es un servicio de compraventa de coches usados que quiere ofrecer en su app una estimación rápida y razonable del **precio de mercado** de un vehículo a partir de sus características principales.

En este proyecto se construyó y comparó un conjunto de modelos de regresión orientados a:

- Maximizar la **calidad de la predicción** (bajo RMSE).
- Mantener una **velocidad de predicción** adecuada para uso interactivo.
- Controlar el **tiempo de entrenamiento**, pensando en reentrenar el modelo de forma periódica.

El trabajo recorre todo el flujo típico de un proyecto de machine learning: inspección y limpieza de datos, ingeniería de variables, preprocesamiento, modelado, ajustes de hiperparámetros y comparación final de resultados.

---

## Datos

- Archivo original: `/data/car_data.csv`
- Tamaño inicial: ~354k registros, 16 columnas.
- Variable objetivo:

  - `price` – precio del vehículo en euros.

- Principales características:

  - `vehicle_type`, `model`, `brand`, `gearbox`, `fuel_type`
  - `registration_year`, `registration_month`
  - `power`, `mileage`
  - `not_repaired`
  - `date_crawled`, `date_created`, `last_seen`
  - `number_of_pictures`, `postal_code`

---

## Exploración y limpieza de datos

Se realizó un EDA completo con foco en la calidad de los datos y en la relación con el precio.

Principales hallazgos y decisiones:

- **Valores faltantes**:

  - Alta proporción de `NaN` en columnas categóricas (`vehicle_type`, `gearbox`, `model`, `fuel_type`, `not_repaired`).
  - Se imputaron o se trataron explícitamente como categoría `"unknown"` según el caso.

- **Fechas inconsistentes**:

  - Se crearon variables derivadas:

    - `year_crawled`, `month_crawled`, `year_created`, `year_last_seen`.
    - `listing_days` = días entre `date_created` y `last_seen` (tiempo activo del anuncio).

  - Se eliminaron registros con `listing_days` negativos (fechas imposibles).

- **Registro del vehículo**:

  - Valores de `registration_year` fuera de rango (antes de 1950 o después de 2016) se consideraron errores y se eliminaron.
  - `registration_month` con valor 0 se sustituyó por 1 (enero).

- **Variables numéricas con outliers severos**:

  - `price`: se filtraron precios igual a 0 o extremadamente altos.
  - `power`: se eliminaron vehículos con potencias irreales (por debajo de ~20 CV o por encima de ~500 CV).

- **Código postal**:

  - `postal_code` se transformó en `postal_region` agrupando por las primeras cifras, generando ~95 regiones y tratándola como **variable categórica**.

Tras la limpieza, el dataset quedó en ~291k observaciones con 19 columnas (incluyendo nuevas features de fecha).

---

## Ingeniería de características y preprocesamiento

La sección de **preprocesamiento** incluye:

- Separación de columnas:

  - **Categóricas**: `vehicle_type`, `gearbox`, `model`, `fuel_type`, `brand`, `not_repaired`, `postal_region`, y algunas derivadas de fechas según el modelo.
  - **Numéricas**: `price` (solo como target), `power`, `mileage`, `listing_days`, `registration_year`, `registration_month`, `year_crawled`, `month_crawled`, `year_created`, `year_last_seen`, etc.

- División de datos:

  - `train_test_split` con `test_size=0.2` y `random_state` fijo.

- Codificación y escalado:

  - **OneHotEncoder** para variables categóricas:

    - `handle_unknown='infrequent_if_exist'` para agrupar categorías raras.
    - `min_frequency=200` para evitar explosión de dimensionalidad.
    - `sparse_output=True` por eficiencia.

  - **StandardScaler** para variables numéricas.

- Todo el preprocesamiento se encapsuló en un **ColumnTransformer** y se integró en pipelines de scikit-learn para que se aplique de forma consistente en todos los modelos.

---

## Modelos entrenados

Se entrenaron y compararon cuatro enfoques:

1. **Regresión lineal (baseline)**

   - Modelo sencillo para verificar que los métodos más complejos realmente aportan valor.
   - Sirve como prueba de cordura para el resto de algoritmos.

2. **Random Forest Regressor**

   - Modelo basado en árboles de decisión con muestreo bootstrap.
   - Búsqueda de hiperparámetros con `GridSearchCV` (número de árboles, profundidad, muestras mínimas por split).
   - Alta calidad pero tiempos de entrenamiento y predicción elevados.

3. **LightGBM Regressor**

   - Gradient Boosting eficiente sobre árboles de decisión.
   - Se trabajó directamente con las columnas categóricas (sin OHE interno) usando `categorical_feature`.
   - Búsqueda de hiperparámetros básicos (`num_leaves`, `max_depth`, `min_child_samples`).
   - Entrenamiento muy rápido y excelente rendimiento.

4. **CatBoost Regressor**

   - Boosting que maneja categóricas de forma nativa mediante codificaciones ordenadas.
   - Se le proporcionó la lista de índices de columnas categóricas.
   - Rendimiento similar a LightGBM con tiempos de entrenamiento algo mayores.

Todos los modelos se integraron en **pipelines**:

- `pipeline = Pipeline([('preprocessor', preprocessor), ('regressor', modelo)])`
- Esto garantizó que el preprocesamiento se aplica igual en cross-validation, en la búsqueda de hiperparámetros y en la evaluación final.

---

## Métrica y función de evaluación

- Métrica principal: **RMSE (Root Mean Squared Error)** sobre `price`.

  - Interpretación: error promedio en las mismas unidades que el objetivo (euros).

- Se desarrolló una función de evaluación que:

  - Ajusta el pipeline.
  - Mide el **tiempo de entrenamiento**.
  - Calcula el **tiempo de predicción medio** (repitiendo varias veces).
  - Devuelve `rmse_train` y `rmse_test`.

---

## Resultados

Resumen de resultados (aproximados):

| Modelo                       | Train time (s) | Pred time (s) | RMSE train | RMSE test |
| ---------------------------- | -------------- | ------------- | ---------: | --------: |
| Linear Regression (baseline) | ~3.7           | ~0.7          |      ~2428 |     ~2445 |
| Random Forest Regressor      | >1400          | ~2.8          |       ~938 |     ~1467 |
| LightGBM Regressor           | ~4.5           | ~4.9          |      ~1188 | **~1419** |
| CatBoost Regressor           | ~95.7          | ~0.35         |      ~1351 |     ~1435 |

Conclusiones principales:

- La regresión lineal no es suficiente para capturar la complejidad del problema (RMSE > 2400 €).
- Random Forest reduce bastante el error, pero el coste computacional es elevado.
- **LightGBM obtiene el mejor RMSE en el conjunto de prueba con un tiempo de entrenamiento muy bajo**, siendo el modelo más equilibrado para producción.
- CatBoost ofrece un rendimiento muy competitivo, especialmente en tiempo de predicción, y es una buena alternativa.

---

## Estructura sugerida del repositorio

```text
.
├── data/
│   └── car_data_sample.csv        # Muestra del dataset
├── notebooks/
│   └── car_price_prediction.ipynb   # Notebook principal del proyecto
├── README.md
└── requirements.txt
```

---
