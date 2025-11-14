# Se importan las librerias para el template y los renders
from django.shortcuts import render
import json


# Se importan las librerias
import numpy as np
import pandas as pd
#Libreria para el preprocesamiento de los datos
from sklearn import preprocessing
# Codificación de variables categóricas
from sklearn.preprocessing import LabelEncoder
# Libreria para separar los datos de entrenamiento y pruebas
from sklearn.model_selection import train_test_split
# Balanceo de clases
from sklearn.utils import resample
from sklearn.model_selection import GridSearchCV
#librerias de los modelos
# libreria para Bosque Aleatorio
from sklearn.ensemble import RandomForestClassifier
# libreria para Gradient Boosting Classifier
from sklearn.ensemble import GradientBoostingClassifier
# libreria para árboles de decisión
from sklearn.tree import DecisionTreeClassifier
#libreria para SVM
from sklearn.svm import SVC
# Libreria para las métricas
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler

# -----------------------------------

def formulario(request):
    # *** Plantilla ***
    return render(request, 'index.html', context={})



def prediccion(request):

    path = r"C:\Users\Torre\Desktop\Django\djangoML\djangoML\data\CollegePlacement.csv"

    # Intentar leer el CSV con distintos separadores y normalizar nombres de columnas
    try:
        data = None
        for sep in [';', ',', None]:
            try:
                if sep is None:
                    data = pd.read_csv(path, sep=None, engine='python')
                else:
                    data = pd.read_csv(path, sep=sep)
            except Exception:
                data = None
            if data is None:
                continue

            # Normalizar nombres de columnas (quitar espacios, BOM, etc.)
            data.columns = [str(c).strip().replace('\ufeff', '') for c in data.columns]
            col_map = {c.lower(): c for c in data.columns}

            if 'placement' in col_map:
                # Renombrar la columna encontrada a 'Placement' para consistencia
                data.rename(columns={col_map['placement']: 'Placement'}, inplace=True)
                break

        if data is None or 'Placement' not in data.columns:
            cols = list(data.columns) if data is not None else []
            error = "No se encontró la columna 'Placement' en el CSV. Columnas detectadas: " + ", ".join(cols)
            return render(request, 'index.html', {'error': error})

    except FileNotFoundError:
        return render(request, 'index.html', {'error': f"Archivo no encontrado: {path}"})
    except Exception as e:
        return render(request, 'index.html', {'error': f"Error leyendo CSV: {e}"})

    ### Preprocesamiento de los datos
    data['Placement'] = data['Placement'].map({'Yes': 1, 'No': 0})

    le = LabelEncoder()
    data['Internship_Experience'] = le.fit_transform(data['Internship_Experience'])
    # Se realiza el resample

    # Dividimos el dataset según la clase
    df_no = data[data['Placement'] == 0]
    df_yes = data[data['Placement'] == 1]

    # Re-muestreo para balancear
    data_resample_no = resample(df_no,
                    replace=True,
                    n_samples=len(df_yes),
                    random_state=72)

    # Unimos los datos balanceados
    data_balance = pd.concat([data_resample_no, df_yes])

    ### Definición de características y variable objetivo
    features = ['IQ', 'Prev_Sem_Result', 'Academic_Performance',
            'Internship_Experience', 'Extra_Curricular_Score',
            'Communication_Skills', 'Projects_Completed']
    X = data_balance[features]

    # Variable objetivo (etiqueta)
    y = data_balance['Placement']

    # Se separa la data 80% entrenamiento y 20% prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.6, random_state=42)
    
    # ==================== MODELO 1: RANDOM FOREST ====================
    rf = RandomForestClassifier()

    # Se entrena el modelo
    rf.fit(X_train, y_train)

    predict_rf = rf.predict(X_test)

    # Se convierten los valores a listas
    test = y_test.tolist()
    prediction_rf = predict_rf.tolist()

    # Calcular métricas de Random Forest
    accuracy_rf = round(accuracy_score(y_test, predict_rf), 2)
    precision_rf = round(precision_score(y_test, predict_rf, average='weighted'), 2)
    recall_rf = round(recall_score(y_test, predict_rf, average='weighted'), 2)
    f1_rf = round(f1_score(y_test, predict_rf, average='weighted'), 2)
    confusion_matrix_rf = confusion_matrix(y_test, predict_rf).tolist()
    
    # ==================== MODELO 2: SVM ====================
    # Escalar los datos para SVM (importante)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Crear el modelo base SVM
    svm = SVC()

    # Entrenar el modelo
    svm.fit(X_train_scaled, y_train)

    # Predicciones
    pred_svm = svm.predict(X_test_scaled)
    prediction_svm = pred_svm.tolist()

    # Resultados SVM
    print("===== SVM =====")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, pred_svm))
    print(classification_report(y_test, pred_svm))
    
    # Calcular métricas de SVM
    accuracy_svm = round(accuracy_score(y_test, pred_svm), 2)
    precision_svm = round(precision_score(y_test, pred_svm, average='weighted'), 2)
    recall_svm = round(recall_score(y_test, pred_svm, average='weighted'), 2)
    f1_svm = round(f1_score(y_test, pred_svm, average='weighted'), 2)
    confusion_matrix_svm = confusion_matrix(y_test, pred_svm).tolist()

    # Se envian los valores al contexto para renderizar
    context = {
        "test": test,
        
        # Random Forest
        "prediction_rf": prediction_rf,
        "accuracy_rf": accuracy_rf,
        "precision_rf": precision_rf,
        "recall_rf": recall_rf,
        "f1_score_rf": f1_rf,
        "confusion_matrix_rf": confusion_matrix_rf,
        
        # SVM
        "prediction_svm": prediction_svm,
        "accuracy_svm": accuracy_svm,
        "precision_svm": precision_svm,
        "recall_svm": recall_svm,
        "f1_score_svm": f1_svm,
        "confusion_matrix_svm": confusion_matrix_svm,
    }

    # *** Plantilla ***
    return render(request, 'index.html', context=context)