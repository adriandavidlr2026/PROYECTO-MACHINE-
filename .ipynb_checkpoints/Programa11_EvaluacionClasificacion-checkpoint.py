# -*- coding: utf-8 -*-
# Programa 11: Evaluación de clasificación

# %% 1. Importación de librerías
import numpy as np
from sklearn import datasets
from sklearn.model_selection import cross_val_predict, cross_validate, cross_val_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import sklearn.metrics as metrics
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn.pipeline import Pipeline
from pprint import pprint
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

# Qué significa: numpy trabaja con datos numéricos; datasets carga los datos;
# model_selection divide y valida los datos; StandardScaler los estandariza;
# metrics evalúa el modelo; Pipeline une pasos; pprint muestra datos ordenados;
# clone copia la configuración del modelo y SVC permite clasificar.
# Resultado: no muestra nada, deja las herramientas listas para trabajar.

# %% 2. Carga de datos
# Carga de datos.
datos = datasets.load_iris()
print(np.shape(datos.data))

# Qué hace: carga los datos de las flores Iris y muestra su tamaño.
# Resultado: (150, 4), es decir, 150 flores con 4 características cada una.

# %% 3. Extracción de datos
# Extraer la matriz de datos "X" y la variable target "y"
X = datos.data
y = datos.target

# Qué hace: X guarda las características de las flores e y su especie (0, 1 o 2).
# Resultado: no imprime nada; quedan guardadas las características y las clases.

# %% 4. Partición externa
# Partición EXTERNA. Test: hold-out split 80-20%.
X_train, X_test, y_train, y_test = train_test_split(datos.data, datos.target, test_size=0.2, random_state=42)
print('Train dimensions: ', np.shape(X_train))
print('Test dimensions: ', np.shape(X_test))

# Qué hace: separa el 80% para entrenamiento y el 20% para prueba.
# random_state=42 permite repetir la misma división.
# Resultado: Train dimensions: (120, 4) y Test dimensions: (30, 4).

# %% 5. Estandarización
# Estandarización de los datos de entrenamiento y test
standardizer = preprocessing.StandardScaler()
X_train = standardizer.fit_transform(X_train)
X_test = standardizer.transform(X_test)

# Qué hace: coloca las características en una escala comparable.
# fit_transform aprende la escala del entrenamiento y la aplica;
# transform aplica esa misma escala a los datos de prueba.
# Resultado: no imprime nada; los datos quedan estandarizados.

# %% 6. Pipeline
alg = Pipeline([
    ("Scaler", standardizer),
    ("svc", SVC(C=0.1, gamma='auto', kernel="rbf"))
])

# Qué hace: reúne la estandarización y la clasificación en un solo proceso.
# Resultado: no imprime nada; queda creado el Pipeline.

# %% 7. Definición del algoritmo
# Definimos el algoritmo
alg = SVC(C=0.1, gamma='auto', kernel='rbf')

# Qué hace: crea el clasificador SVC. C controla la penalización de errores,
# gamma='auto' usa el inverso del número de características y rbf permite
# separar clases mediante límites no lineales.
# Resultado: no imprime nada; el SVC reemplaza al Pipeline anterior,
# tal como aparece en el PDF original.

# %% 8. Validación cruzada interna
# Cross-validation interno
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Utilizar comando "cross_val_predict" para extraer directamente las predicciones de las 5 bolsas de validación
y_pred = cross_val_predict(alg, X_train, y_train, cv=cv)
pprint(y_pred)
pprint(y_train)

# Qué hace: divide el entrenamiento en 5 grupos manteniendo las proporciones
# de las clases. Cada grupo sirve una vez para validar el modelo.
# Resultado: muestra 120 clases predichas y 120 clases reales para compararlas.
# 0 = Setosa, 1 = Versicolor y 2 = Virginica.

# %% 9. Métricas de evaluación
# Presentación de los resultados de la evaluación.
print("Exactitud: %.3f" % (metrics.accuracy_score(y_train, y_pred))) # accuracy
print("Precisión: %.3f" % (metrics.precision_score(y_train, y_pred, average="macro"))) # precision
print("Sensibilidad: %.3f" % (metrics.recall_score(y_train, y_pred, average="macro"))) # sensibilidad
print("F1-score: %.3f" % (metrics.f1_score(y_train, y_pred, average="macro"))) # F-score

# Qué significa: exactitud = proporción de aciertos; precisión = qué tan
# correctas son las predicciones de cada clase; sensibilidad = cuántos casos
# reales identifica; F1-score = equilibrio entre precisión y sensibilidad.
# average="macro" promedia las clases por igual; %.3f muestra tres decimales.
# Resultado según el PDF: exactitud 0.875, precisión 0.882,
# sensibilidad 0.873 y F1-score 0.873.

# %% 10. Matriz de confusión
# Extraemos la matriz de confusión
print("Matriz de confusión:\n", metrics.confusion_matrix(y_train, y_pred))

# Qué hace: compara las clases reales (filas) con las predichas (columnas).
# Resultado según el PDF:
# [[40  0  0]
#  [ 0 37  4]
#  [ 0 11 28]]
# Los números de la diagonal son los aciertos: 105 de 120.

# %% 11. Tabla de métricas
print("Tabla de métricas:\n", metrics.classification_report(y_train, y_pred))

# Qué hace: muestra precisión, sensibilidad y F1-score por cada clase.
# support indica cuántos casos reales hay de cada clase.
# Resultado según el PDF: exactitud redondeada de 0.88 en 120 datos.

# %% 12. Entrenamiento y evaluación del modelo definitivo
# Una vez hemos optimizado los hiperparámetros con el conjunto de validación,
# utilizamos todos los datos de "train" y "validation" para entrenar un modelo
# definitivo con esos hiperparámetros ajustados.
model = clone(alg) # Definimos el modelo con los hiperparámetros óptimos
model = model.fit(X_train, y_train) # Entrenamos el modelo con todos los datos de "train" + "val"

# y finalmente evaluamos el test con el método "score()"
test_results = model.score(X_test, y_test)
print('Exactitud en test: ', np.round(test_results*100,4), '%')

# Qué hace: clone copia la configuración, fit entrena el modelo y score
# calcula la proporción de aciertos con los datos de prueba.
# Resultado según el PDF: Exactitud en test: 96.6667 % (29 de 30 aciertos).
# El código utiliza los hiperparámetros definidos antes, sin una búsqueda automática.

# %% 13. Predicciones y métricas finales
# obtenemos las predicciones del test para extraer el resto de métricas de interés
y_pred_test = model.predict(X_test) # Extraer predicciones
print("Tabla de metricas de test:\n", metrics.classification_report(y_test, y_pred_test)) # Aplicar el método de clasificación
print("Matriz de confusión:\n", metrics.confusion_matrix(y_test, y_pred_test)) # Extraer la matriz de confusión

# Qué hace: predict clasifica las 30 flores de prueba y las métricas permiten
# comparar esas predicciones con las clases reales.
# Resultado según el PDF: exactitud 0.97 (redondeada) y matriz:
# [[10  0  0]
#  [ 0  9  0]
#  [ 0  1 10]]
# El modelo acierta 29 flores y confunde una Virginica con una Versicolor.

# Nota: se conserva la secuencia del PDF. Estandarizar antes de la validación
# cruzada puede introducir fuga de información entre sus grupos. Para evitarlo,
# se puede aplicar el escalado dentro del Pipeline en cada grupo de validación.
