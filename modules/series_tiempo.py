"""
Módulo: series_tiempo.py
Fase 6: Descomposición de series, medias móviles y suavizamiento exponencial (DAT 262).
Incluye validación estricta train/test para evitar Data Leakage.
"""

import os
import pandas as pd
import numpy as np
import warnings
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calcular_metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula MAE, MSE, RMSE y MAPE evitando división por cero."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    
    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
        
    return {"MAE": round(mae, 4), "MSE": round(mse, 4), "RMSE": round(rmse, 4), "MAPE (%)": round(mape, 2)}

def descomponer_serie(serie: pd.Series, periodo_estacional: int = 96) -> pd.DataFrame:
    """Aplica descomposición aditiva clásica (Tendencia + Estacionalidad + Residuo)."""
    # Para la descomposición, los valores crudos bastan (asume frecuencia constante)
    serie_val = serie.dropna().values
    descomposicion = seasonal_decompose(serie_val, model='additive', period=periodo_estacional)
    
    df_desc = pd.DataFrame({
        'Original': serie_val,
        'Tendencia': descomposicion.trend,
        'Estacionalidad': descomposicion.seasonal,
        'Residuo': descomposicion.resid
    })
    return df_desc

def evaluar_modelos_suavizamiento(serie: pd.Series, test_size: float = 0.20, periodo: int = 96) -> pd.DataFrame:
    # Convertimos el índice a enteros consecutivos (0, 1, 2, ...) para que statsmodels
    # pueda predecir sin depender del formato de fecha.
    serie = serie.dropna().reset_index(drop=True)
    
    split_idx = int(len(serie) * (1 - test_size))
    train, test = serie.iloc[:split_idx], serie.iloc[split_idx:]
    
    resultados = []
    
    # 1. Modelo SES (Suavizamiento Exponencial Simple)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo_ses = SimpleExpSmoothing(train, initialization_method="estimated").fit()
    pred_ses = modelo_ses.forecast(len(test))
    metricas_ses = calcular_metricas(test.values, pred_ses.values)
    resultados.append({"Modelo": "SES (Simple)", **metricas_ses})
    
    # 2. Modelo Holt (Tendencia)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modelo_holt = ExponentialSmoothing(train, trend='add', initialization_method="estimated").fit()
        pred_holt = modelo_holt.forecast(len(test))
        metricas_holt = calcular_metricas(test.values, pred_holt.values)
        resultados.append({"Modelo": "Holt (Tendencia)", **metricas_holt})
    except Exception:
        pass
        
    # 3. Modelo Holt-Winters (Tendencia + Estacionalidad diaria s=96)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            modelo_hw = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=periodo, initialization_method="estimated").fit()
        pred_hw = modelo_hw.forecast(len(test))
        metricas_hw = calcular_metricas(test.values, pred_hw.values)
        resultados.append({"Modelo": "Holt-Winters (Tend+Estac)", **metricas_hw})
    except Exception:
        pass
        
    return pd.DataFrame(resultados)

def ejecutar_fase6(servidor: str = "system-3", resolucion: str = "15min"):
    ruta = os.path.join("data", "processed", f"{servidor}_clean_{resolucion}.csv")
    df = pd.read_csv(ruta)
    
    var_objetivo = "load-1m"
    serie = df[var_objetivo]
    
    print(f"\n{'='*70}")
    print(f"ANÁLISIS DE SERIES DE TIEMPO - FASE 6 ({servidor} - {resolucion})")
    print(f"{'='*70}\n")
    
    print(f"1. DESCOMPOSICIÓN ESTACIONAL (Aditiva, s=96 ventanas/día)")
    df_desc = descomponer_serie(serie, periodo_estacional=96)
    varianzas = {
        "Var(Original)": df_desc['Original'].var(),
        "Var(Tendencia)": df_desc['Tendencia'].var(),
        "Var(Estacionalidad)": df_desc['Estacionalidad'].var(),
        "Var(Residuo)": df_desc['Residuo'].var()
    }
    for k, v in varianzas.items():
        print(f"   - {k}: {v:.6f}")
    
    if varianzas["Var(Estacionalidad)"] > (varianzas["Var(Tendencia)"] * 0.1):
        print("   -> Existe un fuerte componente estacional intradiario que el modelo debe capturar.")
    print("\n")
    
    print("2. EVALUACIÓN DE MODELOS DE SUAVIZAMIENTO EXPONENCIAL (80% Train / 20% Test)")
    print("   Se predice recursivamente el futuro (aprox. 6 días) y se compara con los datos reales.")
    df_eval = evaluar_modelos_suavizamiento(serie, test_size=0.20, periodo=96)
    print("\n" + df_eval.to_string(index=False))
    print("\n")

if __name__ == "__main__":
    ejecutar_fase6("system-3", "15min")