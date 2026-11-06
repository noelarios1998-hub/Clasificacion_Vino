import os
import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def cargar_datos(fuente):
    """
    Carga datos
    """
    if fuente.endswith(".csv") and os.path.exists(fuente):
        print(f"Cargando archivo local: {fuente}")
        df = pd.read_csv(fuente)
    else:
        print(f"Descargando o cargando dataset desde Kaggle: {fuente}")
        path = kagglehub.dataset_download(fuente)
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        if csv_files:
            csv_path = os.path.join(path, csv_files[0])
            df = pd.read_csv(csv_path)
        else:
            raise FileNotFoundError("No se encontró ningún archivo CSV en el dataset descargado.")
    return df

def limpiar_datos(df):
    """Limpia columnas innecesarias, duplicados y valores nulos."""
    df_limpio = df.copy()
    if 'Id' in df_limpio.columns:
        df_limpio = df_limpio.drop(columns=['Id'])
        
    filas_antes = len(df_limpio)
    df_limpio = df_limpio.drop_duplicates()
    print(f"Se eliminaron {filas_antes - len(df_limpio)} filas duplicadas.")
    
    if df_limpio.isnull().sum().sum() > 0:
        df_limpio = df_limpio.fillna(df_limpio.median(numeric_only=True))
        print("Se rellenaron valores nulos con la mediana.")
    else:
        print("No se encontraron valores nulos.")
        
    print(f"Dimensiones finales del dataset limpio: {df_limpio.shape}")
    return df_limpio

def preparar_datos(df, binarizar=True, test_size=0.2, random_state=42):
    """Separa características, objetivo, divide con estratificación y escala."""
    if 'quality' not in df.columns:
        raise ValueError("El dataset no contiene la columna objetivo 'quality'.")
        
    X = df.drop(columns=['quality'])
    
    if binarizar:
        y = (df['quality'] >= 7).astype(int)
        print("[INFO] Clasificación binaria aplicada: 1 (Calidad >= 7), 0 (Calidad < 7)")
    else:
        y = df['quality']
        
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler