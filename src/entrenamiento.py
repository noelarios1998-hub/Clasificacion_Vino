import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from config import TEST_SIZE, RANDOM_STATE, BINARIZAR, MODEL_PATH, SCALER_PATH
from preprocessing import cargar_datos, limpiar_datos, preparar_datos

def entrenar_y_comparar_modelos():
    print("==================================================")
    print("       ENTRENAMIENTO Y COMPARACIÓN DE MODELOS")
    print("==================================================")
    
    # Cargar y preparar datos usando las funciones previas
    df = cargar_datos("yasserh/wine-quality-dataset")
    df_clean = limpiar_datos(df)
    X_train, X_test, y_train, y_test, scaler = preparar_datos(
        df_clean, binarizar=BINARIZAR, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    # Definir al menos 2 modelos de clasificación
    modelos = {
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=100),
        "Regresión Logística": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    }
    
    mejor_accuracy = 0
    mejor_nombre = ""
    mejor_modelo = None
    
    print("\n--- EVALUANDO MODELOS ---")
    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"\nModelo: {nombre}")
        print(f"  - Accuracy:  {acc:.4f}")
        print(f"  - Precision: {prec:.4f}")
        print(f"  - Recall:    {rec:.4f}")
        print(f"  - F1-Score:  {f1:.4f}")
        
        if acc > mejor_accuracy:
            mejor_accuracy = acc
            mejor_nombre = nombre
            mejor_modelo = modelo

    print(f"\n[GANADOR] El mejor modelo es: {mejor_nombre} con Accuracy de {mejor_accuracy:.4f}")
    
    # Guardar el mejor modelo y el escalador
    joblib.dump(mejor_modelo, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"Escalador guardado en: {SCALER_PATH}")

if __name__ == "__main__":
    entrenar_y_comparar_modelos()