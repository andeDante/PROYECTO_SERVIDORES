"""
Módulo: estadistica.py
Fase 3: Análisis estadístico de procesos estocásticos multivariantes y autocorrelación (DAT 262).
"""

import os
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import acf

def analizar_momentos_distribucion(df: pd.DataFrame, variables: list) -> pd.DataFrame:
    """
    Calcula los momentos estadísticos (media, varianza, asimetría y curtosis)
    para caracterizar la distribución empírica del proceso estocástico.
    """
    resultados = []
    for var in variables:
        if var not in df.columns:
            continue
        serie = df[var].dropna()
        resultados.append({
            "Variable": var,
            "Media (μ)": round(serie.mean(), 4),
            "Mediana": round(serie.median(), 4),
            "Varianza (σ²)": round(serie.var(), 4),
            "Desv. Estándar (σ)": round(serie.std(), 4),
            "Asimetría (Skew)": round(stats.skew(serie), 4),
            "Curtosis (Kurt)": round(stats.kurtosis(serie), 4)
        })
    return pd.DataFrame(resultados)

def analizar_proceso_multivariante(df: pd.DataFrame, variables: list) -> pd.DataFrame:
    """
    Calcula la matriz de correlación de Pearson para analizar
    la dependencia cruzada en el proceso estocástico multivariante.
    """
    cols_validas = [v for v in variables if v in df.columns]
    matriz_corr = df[cols_validas].corr(method='pearson').round(4)
    return matriz_corr

def analizar_autocorrelacion(df: pd.DataFrame, variable: str, lags: int = 10) -> pd.DataFrame:
    """
    Calcula la Función de Autocorrelación (ACF, ρ_k) para los primeros k rezagos.
    """
    if variable not in df.columns:
        return pd.DataFrame()
    
    serie = df[variable].dropna()
    # statsmodels acf devuelve la autocorrelación incluyendo el rezago 0 (que siempre es 1.0)
    valores_acf = acf(serie, nlags=lags, fft=True)
    
    resultados = {
        "Rezago (k)": list(range(lags + 1)),
        "Autocorrelación (ρ_k)": np.round(valores_acf, 4)
    }
    return pd.DataFrame(resultados)

def ejecutar_analisis_fase3(servidor: str = "system-3", resolucion: str = "15min"):
    """
    Ejecuta el pipeline de análisis estadístico sobre un servidor procesado.
    """
    ruta_archivo = os.path.join("data", "processed", f"{servidor}_clean_{resolucion}.csv")
    
    if not os.path.exists(ruta_archivo):
        print(f"[!] No se encontró el archivo procesado: {ruta_archivo}")
        return

    # Se establece el índice timedelta generado en la Fase 2
    df = pd.read_csv(ruta_archivo)
    if "timedelta" in df.columns:
        df.set_index("timedelta", inplace=True)

    variables_clave = [
        "cpu_active_cores", 
        "mem_util_ratio", 
        "load-1m", 
        "sys-thermal", 
        "disk_total_mib"
    ]

    print(f"\n{'='*50}")
    print(f"ANÁLISIS ESTADÍSTICO - FASE 3 ({servidor} a {resolucion})")
    print(f"{'='*50}\n")

    print("1. MOMENTOS DE LA DISTRIBUCIÓN (PROCESOS ESTOCÁSTICOS UNIVARIANTES)")
    df_momentos = analizar_momentos_distribucion(df, variables_clave)
    print(df_momentos.to_string(index=False))
    print("\n")

    print("2. DEPENDENCIA MULTIVARIANTE (MATRIZ DE CORRELACIÓN)")
    df_corr = analizar_proceso_multivariante(df, variables_clave)
    print(df_corr.to_string())
    print("\n")

    print("3. DEPENDENCIA TEMPORAL: AUTOCORRELACIÓN (ρ_k) PARA LA CARGA DE CPU (load-1m)")
    df_acf = analizar_autocorrelacion(df, variable="load-1m", lags=10)
    # Mostramos los resultados transpuestos para facilitar la lectura en consola
    print(df_acf.set_index("Rezago (k)").T.to_string())
    print("\n")

if __name__ == "__main__":
    # Analizamos system-3 en su resolución agregada de 15 minutos para ver tendencias macro
    ejecutar_analisis_fase3("system-3", "15min")