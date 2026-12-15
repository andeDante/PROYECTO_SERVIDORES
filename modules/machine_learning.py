"""
Módulo: machine_learning.py
Fase 10: Modelos complementarios de aprendizaje supervisado (DAT 262).

Convierte la serie en un problema supervisado con rezagos (lags) como variables
explicativas: x_t se predice a partir de x_{t-1}, ..., x_{t-k}. Es complementario
a ARMA/Holt-Winters: no reemplaza la validación estadística de las fases 4 a 8.
Se usa el mismo corte cronológico (sin mezclar el futuro con el entrenamiento).
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def crear_rezagos(serie: pd.Series, lags: int = 12) -> pd.DataFrame:
    """Matriz de características con los últimos `lags` valores y el objetivo y_t = x_t."""
    datos = {f"lag_{k}": serie.shift(k) for k in range(1, lags + 1)}
    datos["y"] = serie
    return pd.DataFrame(datos).dropna()


def evaluar_modelos_ml(serie: pd.Series, lags: int = 12, test_size: float = 0.20,
                       random_state: int = 42) -> pd.DataFrame:
    """
    Entrena modelos de regresión sobre rezagos con corte cronológico (80/20)
    y reporta MAE, MSE y RMSE en el tramo de prueba.
    """
    serie = serie.dropna().reset_index(drop=True)
    tabla = crear_rezagos(serie, lags)

    split = int(len(tabla) * (1 - test_size))
    X_tr, y_tr = tabla.drop(columns="y").iloc[:split], tabla["y"].iloc[:split]
    X_te, y_te = tabla.drop(columns="y").iloc[split:], tabla["y"].iloc[split:]

    modelos = {
        "Ridge (lineal con rezagos)": Ridge(alpha=1.0),
        "Random Forest (no lineal)": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=random_state, n_jobs=-1),
    }

    resultados = []
    for nombre, modelo in modelos.items():
        modelo.fit(X_tr, y_tr)
        pred = modelo.predict(X_te)
        mse = mean_squared_error(y_te, pred)
        resultados.append({
            "Modelo": nombre,
            "MAE": round(mean_absolute_error(y_te, pred), 4),
            "MSE": round(mse, 4),
            "RMSE": round(np.sqrt(mse), 4),
        })
    return pd.DataFrame(resultados)


def ejecutar_fase10(servidor: str = "system-3", resolucion: str = "15min", lags: int = 12):
    ruta = os.path.join("data", "processed", f"{servidor}_clean_{resolucion}.csv")
    df = pd.read_csv(ruta)
    serie = df["load-1m"]

    print(f"\n{'='*70}")
    print(f"MODELOS COMPLEMENTARIOS DE APRENDIZAJE - FASE 10 ({servidor} - {resolucion})")
    print(f"{'='*70}\n")
    print(f"Rezagos usados como variables: {lags}")
    print(evaluar_modelos_ml(serie, lags=lags).to_string(index=False))
    print("\nComparar el RMSE con los modelos de suavizamiento de series_tiempo.py.\n")


if __name__ == "__main__":
    ejecutar_fase10("system-3", "15min", lags=12)
