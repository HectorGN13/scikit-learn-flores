# Práctica simple: Iris + KNN

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.decomposition import PCA

# 1) Datos
X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2) Pipeline (escalado + KNN)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

# 3) Entrenar modelo base
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

print("Accuracy (modelo base):", accuracy_score(y_test, y_pred))
print("\nReporte de clasificación:\n", classification_report(y_test, y_pred, digits=4))

# 4) Matriz de confusión
ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test)
plt.title("Matriz de confusión - KNN (test)")
plt.show()

# 5) Mini Grid Search para elegir k
param_grid = {"knn__n_neighbors": [3, 5, 7, 9]}
gs = GridSearchCV(pipe, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
gs.fit(X_train, y_train)

print("Mejores params:", gs.best_params_)
print("Mejor accuracy CV:", gs.best_score_)
print("Accuracy en test con mejor k:", gs.best_estimator_.score(X_test, y_test))

# 6) PCA 2D coloreado por clase real
pca = PCA(n_components=2)
X2 = pca.fit_transform(X)
plt.figure()
plt.scatter(X2[:,0], X2[:,1], c=y, edgecolor='k')
plt.title("Iris en 2D con PCA (clase real)")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.show()
