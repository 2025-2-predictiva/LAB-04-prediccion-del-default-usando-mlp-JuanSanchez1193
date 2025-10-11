## Importación librerías y creación de dataframes
import os
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import precision_score, balanced_accuracy_score, recall_score, f1_score, confusion_matrix
import gzip
import pickle
import json

# =====================
# Paso 1. Cargar y limpiar datos
# =====================

df_train = pd.read_csv("files/input/train_data.csv.zip", index_col=False, compression="zip")
df_test = pd.read_csv("files/input/test_data.csv.zip", index_col=False, compression="zip")

# Limpieza en ambos datasets
for dataset in [df_train, df_test]:
    # Renombrar columna objetivo
    dataset.rename(columns={'default payment next month': 'default'}, inplace=True)
    # Agrupar valores > 4 en EDUCATION como "others" (valor 4)
    dataset['EDUCATION'] = dataset['EDUCATION'].apply(lambda x: 4 if x > 4 else x)
    # Eliminar registros con EDUCATION o MARRIAGE == 0
    dataset.drop(dataset[dataset['EDUCATION'] == 0].index, inplace=True)
    dataset.drop(dataset[dataset['MARRIAGE'] == 0].index, inplace=True)
    # Eliminar columna ID
    dataset.drop(columns='ID', inplace=True)

# =====================
# Paso 2. Dividir conjuntos
# =====================
x_train = df_train.drop(columns="default")
y_train = df_train["default"]
x_test = df_test.drop(columns="default")
y_test = df_test["default"]

# =====================
# Paso 3. Crear pipeline
# =====================
categorical_features = ["SEX", "EDUCATION", "MARRIAGE"]
numerical_features = [col for col in x_train.columns if col not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(), categorical_features),
        ('scaler', StandardScaler(with_mean=True, with_std=True), numerical_features),
    ],
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ('feature_selection', SelectKBest(score_func=f_classif)),
        ('pca', PCA()),
        ('classifier', MLPClassifier(max_iter=15000, random_state=17))
    ]
)

# =====================
# Paso 4. Optimizar hiperparámetros
# =====================
param_grid = {
    'pca__n_components': [None],
    'feature_selection__k': [20],
    'classifier__hidden_layer_sizes': [(55, 32, 43, 43)],
    'classifier__alpha': [0.26],
    'classifier__learning_rate_init': [0.001],
}

modelo = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='balanced_accuracy',
    cv=10,
    n_jobs=-1,
    verbose=1,
    refit=True
)

modelo.fit(x_train, y_train)

# =====================
# Paso 5. Guardar modelo comprimido
# =====================
model_dir = 'files/models'
os.makedirs(model_dir, exist_ok=True)

with gzip.open("files/models/model.pkl.gz", "wb") as file:
    pickle.dump(modelo, file)

# =====================
# Paso 6. Calcular métricas
# =====================
y_train_pred = modelo.predict(x_train)
y_test_pred = modelo.predict(x_test)

metrics_train = {
    'type': 'metrics',
    'dataset': 'train',
    'precision': precision_score(y_train, y_train_pred, zero_division=0),
    'balanced_accuracy': balanced_accuracy_score(y_train, y_train_pred),
    'recall': recall_score(y_train, y_train_pred, zero_division=0),
    'f1_score': f1_score(y_train, y_train_pred, zero_division=0)
}

metrics_test = {
    'type': 'metrics',
    'dataset': 'test',
    'precision': precision_score(y_test, y_test_pred, zero_division=0),
    'balanced_accuracy': balanced_accuracy_score(y_test, y_test_pred),
    'recall': recall_score(y_test, y_test_pred, zero_division=0),
    'f1_score': f1_score(y_test, y_test_pred, zero_division=0)
}

# Guardar métricas
output_dir = 'files/output'
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'metrics.json')

with open(output_path, 'w', encoding='utf-8') as f:
    f.write(json.dumps(metrics_train) + '\n')
    f.write(json.dumps(metrics_test) + '\n')

# =====================
# Paso 7. Calcular matrices de confusión
# =====================
train_cm = confusion_matrix(y_train, y_train_pred)
test_cm = confusion_matrix(y_test, y_test_pred)

train_cm_dict = {
    'type': 'cm_matrix',
    'dataset': 'train',
    'true_0': {"predicted_0": int(train_cm[0][0]), "predicted_1": int(train_cm[0][1])},
    'true_1': {"predicted_0": int(train_cm[1][0]), "predicted_1": int(train_cm[1][1])}
}

test_cm_dict = {
    'type': 'cm_matrix',
    'dataset': 'test',
    'true_0': {"predicted_0": int(test_cm[0][0]), "predicted_1": int(test_cm[0][1])},
    'true_1': {"predicted_0": int(test_cm[1][0]), "predicted_1": int(test_cm[1][1])}
}

# Guardar matrices de confusión
with open(output_path, 'a', encoding='utf-8') as f:
    json.dump(train_cm_dict, f, ensure_ascii=False)
    f.write('\n')
    json.dump(test_cm_dict, f, ensure_ascii=False)
    f.write('\n')
