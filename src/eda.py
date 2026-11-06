import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from preprocessing import cargar_datos, limpiar_datos

def ejecutar_eda(fuente="yasserh/wine-quality-dataset"):
    print("==================================================")
    print("         ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    print("==================================================")
    
    # 1. Cargar datos
    df = cargar_datos(fuente)
    
    # 2. Estadísticas descriptivas
    print("\n--- INFORMACIÓN GENERAL DEL DATASET ---")
    print(df.info())
    
    print("\n--- ESTADÍSTICAS DESCRIPTIVAS ---")
    print(df.describe())
    
    # 3. Limpieza básica
    df_clean = limpiar_datos(df)
    
    # 4. Visualizaciones
    print("\n[INFO] Generando visualizaciones (histogramas, boxplots, correlación)...")
    os.makedirs("output_plots", exist_ok=True)
    
    # Histograma de calidad
    plt.figure(figsize=(8, 5))
    sns.countplot(x='quality', data=df_clean, palette='viridis')
    plt.title('Distribución de la Calidad del Vino')
    plt.savefig('output_plots/distribucion_calidad.png')
    plt.close()
    
    # Matriz de correlación
    plt.figure(figsize=(10, 8))
    sns.heatmap(df_clean.corr(), annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title('Matriz de Correlación de Características')
    plt.savefig('output_plots/matriz_correlacion.png')
    plt.close()
    
    print("[¡ÉXITO!] EDA completado y gráficas guardadas en la carpeta 'output_plots/'.")

if __name__ == "__main__":
    ejecutar_eda()