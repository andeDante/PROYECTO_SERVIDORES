"""
Módulo: procesos_gaussianos.py
Fase 4: Análisis de normalidad, estacionariedad débil y ergodicidad (DAT 262).
"""

import os
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.stattools import adfuller
import warnings

def prueba_normalidad_jarque_bera(df: pd.DataFrame, variables: list) -> pd.DataFrame:
    """
    Aplica el contraste de Jarque-Bera para evaluar si la serie sigue una
    distribución normal (Gaussiana) basándose en su asimetría y curtosis.
    H0: La serie sigue una distribución Normal (p-value > 0.05).
    """
    resultados = []
    for var in variables:
        serie = df[var].dropna()
        stat, p_value = stats.jarque_bera(serie)
        es_gaussiano = "Sí" if p_value > 0.05 else "No"
        resultados.append({
            "Variable": var,
            "Estadístico JB": round(stat, 4),
            "p-value": np.format_float_scientific(p_value, precision=4),
            "¿Es Gaussiano? (α=5%)": es_gaussiano
        })
    return pd.DataFrame(resultados)

def prueba_estacionariedad_adf(df: pd.DataFrame, variables: list) -> pd.DataFrame:
    """
    Aplica la Prueba Aumentada de Dickey-Fuller (ADF) para detectar raíces unitarias.
    Evalúa la estacionariedad débil de la serie.
    H0: La serie tiene una raíz unitaria (es NO estacionaria).
    """
    resultados = []
    for var in variables:
        serie = df[var].dropna()
        # Evaluamos la serie completa (sin remuestreo)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            stat, p_value, lags, nobs, crit, icbest = adfuller(serie, autolag='AIC')
        es_estacionaria = "Sí" if p_value < 0.05 else "No"
        resultados.append({
            "Variable": var,
            "Estadístico ADF": round(stat, 4),
            "p-value": np.format_float_scientific(p_value, precision=4),
            "¿Estacionaria? (α=5%)": es_estacionaria
        })
    return pd.DataFrame(resultados)

def evaluar_ergodicidad_media(df: pd.DataFrame, variable: str, num_bloques: int = 10) -> pd.DataFrame:
    """
    Evalúa empíricamente la ergodicidad en la media dividiendo la serie temporal
    en bloques secuenciales e inspeccionando la estabilidad de sus medias muestrales.
    Si el proceso es ergódico, la media temporal de cualquier fragmento largo 
    converge a la media poblacional.
    """
    serie = df[variable].dropna()
    bloques = np.array_split(serie, num_bloques)
    
    media_global = serie.mean()
    resultados = []
    
    for i, bloque in enumerate(bloques, 1):
        resultados.append({
            "Bloque temporal": f"Bloque {i}",
            "Media muestral": round(bloque.mean(), 4),
            "Desvío vs Global": round(bloque.mean() - media_global, 4)
        })
    
    df_res = pd.DataFrame(resultados)
    varianza_medias = df_res["Media muestral"].var()
    print(f"[*] Varianza de las medias de bloque para '{variable}': {varianza_medias:.6f}")
    if varianza_medias < (serie.var() / 10):
        print("[*] Conclusión empírica: El proceso exhibe fuerte ergodicidad en la media.")
    else:
        print("[*] Conclusión empírica: El proceso podría no ser ergódico (medias inestables).")
        
    return df_res

def ejecutar_fase4(servidor: str = "system-3", resolucion: str = "15min"):
    ruta = os.path.join("data", "processed", f"{servidor}_clean_{resolucion}.csv")
    df = pd.read_csv(ruta)
    df = df.set_index("timedelta")
    
    variables = ["cpu_active_cores", "mem_util_ratio", "load-1m", "sys-thermal"]
    
    print(f"\n{'='*60}")
    print(f"ANÁLISIS DE PROCESOS GAUSSIANOS Y ESTACIONARIEDAD - FASE 4")
    print(f"{'='*60}\n")
    
    print("1. PRUEBA DE NORMALIDAD DE JARQUE-BERA (PROCESOS GAUSSIANOS)")
    print(prueba_normalidad_jarque_bera(df, variables).to_string(index=False))
    print("\n")
    
    print("2. PRUEBA DE ESTACIONARIEDAD (DICKEY-FULLER AUMENTADA - ADF)")
    print(prueba_estacionariedad_adf(df, variables).to_string(index=False))
    print("\n")
    
    print("3. ANÁLISIS DE ERGODICIDAD EN LA MEDIA (load-1m dividido en 5 bloques de ~6 días)")
    print(evaluar_ergodicidad_media(df, "load-1m", num_bloques=5).to_string(index=False))
    print("\n")

if __name__ == "__main__":
    ejecutar_fase4("system-3", "15min")