"""
Módulo: predicciones.py
Fase 7 y 8: Metodología Box-Jenkins, Modelos ARMA/ARIMA y Diagnóstico de Residuos (DAT 262).
"""

import os
import pandas as pd
import numpy as np
import warnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

def calcular_metricas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula MAE, MSE y RMSE para evaluación predictiva."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    return {"MAE": round(mae, 4), "MSE": round(mse, 4), "RMSE": round(rmse, 4)}

def entrenar_evaluar_arma(serie: pd.Series, orden=(2, 0, 2), test_size: float = 0.20):
    """
    Entrena un modelo ARIMA(p,d,q). Como la serie es estacionaria (d=0), 
    actúa como un modelo ARMA(p,q). Realiza predicción recursiva pura.
    """
    serie = serie.dropna().reset_index(drop=True)
    split_idx = int(len(serie) * (1 - test_size))
    
    train, test = serie.iloc[:split_idx], serie.iloc[split_idx:]
    
    print(f"[*] Entrenando Modelo ARMA(p={orden[0]}, q={orden[2]}) sobre {len(train)} muestras...")
    print("    (Este proceso puede tardar unos segundos matemáticos)")
    
    # Entrenamiento mediante Máxima Verosimilitud
    modelo = ARIMA(train, order=orden)
    resultado = modelo.fit()
    
    # Pronóstico fuera de la muestra (Out-of-sample)
    predicciones = resultado.forecast(steps=len(test))
    
    metricas = calcular_metricas(test.values, predicciones.values)
    
    return resultado, predicciones, test, metricas

def diagnosticar_residuos(resultado_modelo) -> pd.DataFrame:
    """
    Aplica la prueba de Ljung-Box a los residuos del modelo.
    H0: Los residuos son Ruido Blanco (independientes, no hay autocorrelación).
    Si p-value > 0.05, el modelo es adecuado.
    """
    residuos = resultado_modelo.resid
    # Evaluamos hasta el rezago 10
    lb_test = acorr_ljungbox(residuos, lags=[10], return_df=True)
    
    estadistico = round(lb_test['lb_stat'].iloc[0], 4)
    p_valor = round(lb_test['lb_pvalue'].iloc[0], 4)
    es_ruido_blanco = "Sí (Modelo adecuado)" if p_valor > 0.05 else "No (Queda información)"
    
    df_diag = pd.DataFrame([{
        "Rezago evaluado": 10,
        "Estadístico Q": estadistico,
        "p-value": p_valor,
        "¿Ruido Blanco?": es_ruido_blanco
    }])
    
    return df_diag

def ejecutar_fase7_8(servidor: str = "system-3", resolucion: str = "15min"):
    ruta = os.path.join("data", "processed", f"{servidor}_clean_{resolucion}.csv")
    df = pd.read_csv(ruta)
    
    var_objetivo = "load-1m"
    serie = df[var_objetivo]
    
    print(f"\n{'='*75}")
    print(f"ANÁLISIS BOX-JENKINS: MODELOS ARMA/ARIMA - FASES 7 y 8 ({servidor})")
    print(f"{'='*75}\n")
    
    # Orden ARMA(2,2) elegido a partir de la ACF de la Fase 3 (ver dashboard_web, sección Estadística).
    # Para otros servidores, revisa la ACF antes de reutilizar este orden.
    orden_arma = (2, 0, 2)
    
    resultado, preds, test, metricas = entrenar_evaluar_arma(serie, orden_arma, test_size=0.20)
    
    print("\n1. RESULTADOS PREDICTIVOS DEL MODELO ARMA(2,2)")
    print(f"   - MAE:  {metricas['MAE']}")
    print(f"   - MSE:  {metricas['MSE']}")
    print(f"   - RMSE: {metricas['RMSE']}")
    print("   (Compare este RMSE con el de los modelos de suavizamiento de series_tiempo.py)\n")
    
    print("2. DIAGNÓSTICO DE RESIDUOS (Prueba de Ljung-Box)")
    print("   ¿Logró el modelo capturar toda la dependencia temporal?")
    df_diag = diagnosticar_residuos(resultado)
    print(df_diag.to_string(index=False))
    print("\n")

if __name__ == "__main__":
    ejecutar_fase7_8("system-3", "15min")