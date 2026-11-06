import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from config import MODEL_PATH, SCALER_PATH, TEST_SIZE, RANDOM_STATE, BINARIZAR
from preprocessing import cargar_datos, limpiar_datos, preparar_datos

def probar_modelo():
    print("==================================================")
    print("     PRUEBA E INFERENCIA CON EL MODELO GUARDADO")
    print("==================================================")
    
    # Cargar datos para obtener X_test y y_test bajo las mismas condiciones
    df = cargar_datos("yasserh/wine-quality-dataset")
    df_clean = limpiar_datos(df)
    _, X_test, _, y_test, _ = preparar_datos(
        df_clean, binarizar=BINARIZAR, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Cargar artefactos guardados
    print(f"\nCargando modelo desde '{MODEL_PATH}'...")
    modelo = joblib.load(MODEL_PATH)
    
    # Realizar predicciones
    y_pred = modelo.predict(X_test)
    
    # Métricas y matriz de confusión
    acc = accuracy_score(y_test, y_pred)
    print(f"\nExactitud Final (Accuracy): {acc:.4f}\n")
    
    print("Matriz de Confusión:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    print("\nReporte de Clasificación Detallado:")
    print(classification_report(y_test, y_pred))
    print("[¡ÉXITO!] Evaluación completada correctamente.")

if __name__ == "__main__":
    probar_modelo()