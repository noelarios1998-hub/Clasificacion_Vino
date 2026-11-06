from config import TEST_SIZE, RANDOM_STATE, BINARIZAR, MODEL_PATH, SCALER_PATH
from preprocessing import cargar_datos, limpiar_datos, preparar_datos
from src.entrenamiento import entrenar_y_comparar_modelos
from src.prueba import probar_modelo
from src.eda import ejecutar_eda

def main():
    print("==================================================")
    print("   CLASIFICACIÓN DE VINO")
    print("==================================================")
    print("Seleccione una opción de ejecución:")
    print("1. Ejecutar Análisis Exploratorio de Datos (EDA y gráficas)")
    print("2. Ejecutar Entrenamiento y Comparación de Modelos")
    print("3. Ejecutar Prueba / Inferencia con el Modelo Guardado")
    print("4. Ejecutar EDA + Entrenamiento + Prueba")
    
    opcion = input("\nIngrese el número de la opción deseada (1-4): ").strip()
    
    try:
        if opcion == "1":
            print("\n--- INICIANDO MÓDULO EDA ---")
            ejecutar_eda("yasserh/wine-quality-dataset")
            
        elif opcion == "2":
            print("\n--- INICIANDO MÓDULO DE ENTRENAMIENTO ---")
            entrenar_y_comparar_modelos()
            
        elif opcion == "3":
            print("\n--- INICIANDO MÓDULO DE PRUEBA E INFERENCIA ---")
            probar_modelo()
            
        elif opcion == "4":
            print("\n--- EJECUTANDO PIPELINE COMPLETO ---")
            print("\n[Paso 1/3] Ejecutando EDA...")
            ejecutar_eda("yasserh/wine-quality-dataset")
            
            print("\n[Paso 2/3] Entrenando y comparando modelos...")
            entrenar_y_comparar_modelos()
            
            print("\n[Paso 3/3] Evaluando modelo guardado...")
            probar_modelo()
            
            print("\n[¡ÉXITO!] Pipeline completo ejecutado de forma exitosa.")
        else:
            print("\n[ADVERTENCIA] Opción no válida. Por favor, seleccione un número entre 1 y 4.")
            
    except Exception as e:
        print(f"\n[ERROR] Ocurrió un fallo durante la ejecución: {e}")

if __name__ == "__main__":
    main()