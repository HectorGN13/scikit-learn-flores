# Clasificación de flores Iris (KNN + GridSearchCV)

Pequeño proyecto de **clasificación** con _scikit-learn_ para predecir la especie de **Iris** usando un **K-Nearest Neighbors**. Incluye _pipeline_ con escalado, _grid search_, métricas básicas y visualizaciones (matriz de confusión y PCA 2D).

## Objetivo
Entrenar un modelo que clasifique correctamente **Setosa**, **Versicolor** y **Virginica**, evaluar su rendimiento y entender dónde se confunde (especialmente entre Versicolor y Virginica).

## Dataset
- **Iris** (`load_iris` de scikit-learn): 150 muestras, 4 variables numéricas  
  (`sepal length/width`, `petal length/width`) y 3 clases.

## Metodología
- **Split:** 80% train / 20% test (`random_state=42`, estratificado).  
- **Pipeline:** `StandardScaler` → `KNeighborsClassifier`.  
  > El escalado es clave porque KNN depende de **distancias**.  
- **Búsqueda de hiperparámetros:** `GridSearchCV` (cv=5, `scoring="accuracy"`) sobre:
  ```python
  {"knn__n_neighbors": [3, 5, 7, 9]}
  ```
- **Métricas:** `accuracy` y `classification_report` (precision/recall/F1 por clase).
- **Gráficas:** matriz de confusión en test y **PCA 2D** coloreado por clase real.

## Cómo ejecutar


```bash
python -m venv .venv
.venv\Scripts\activate

python main.py 
```
