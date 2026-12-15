"""
Módulo: markov.py
Fase 5: Cadenas de Markov en tiempo discreto, discretización de estados, 
matriz de transición y distribución estacionaria (DAT 262).
"""

import os
import pandas as pd
import numpy as np

def discretizar_estados(serie: pd.Series) -> tuple[pd.Series, dict]:
    """
    Convierte una serie continua en un proceso estocástico discreto de 4 estados
    usando cuantiles técnicos (50%, 85%, 95%) para capturar anomalías.
    Los valores faltantes (NaN) quedan como None: no son un estado 'Normal'.
    Así no sesgan la matriz de transición (ver calcular_matriz_transicion).
    """
    q50 = serie.quantile(0.50)
    q85 = serie.quantile(0.85)
    q95 = serie.quantile(0.95)
    
    condiciones = [
        (serie <= q50),
        (serie > q50) & (serie <= q85),
        (serie > q85) & (serie <= q95),
        (serie > q95)
    ]
    estados = ['Normal', 'Moderado', 'Alto', 'Crítico']
    
    serie_discreta = np.select(condiciones, estados, default=None)
    
    umbrales = {
        'Normal (<= 50%)': f"<= {q50:.4f}",
        'Moderado (50-85%)': f"{q50:.4f} - {q85:.4f}",
        'Alto (85-95%)': f"{q85:.4f} - {q95:.4f}",
        'Crítico (> 95%)': f"> {q95:.4f}"
    }
    
    return pd.Series(serie_discreta, index=serie.index, name="Estado"), umbrales

def calcular_matriz_transicion(serie_estados: pd.Series, estados_posibles: list) -> pd.DataFrame:
    """
    Calcula la Matriz de Transición de un paso (P) estimando por Máxima Verosimilitud:
    P_ij = (Transiciones de i a j) / (Total de transiciones desde i)
    """
    # Crear un DataFrame con el estado actual (t) y el estado futuro (t+1).
    # dropna() descarta las transiciones que involucran un hueco (None/NaN).
    df_trans = pd.DataFrame({
        'Actual': serie_estados,
        'Futuro': serie_estados.shift(-1)
    }).dropna()
    
    # Tabla de frecuencias absolutas cruzadas
    contingencia = pd.crosstab(df_trans['Actual'], df_trans['Futuro'])
    
    # Asegurar que la matriz sea cuadrada 4x4 (por si un estado no transitó a otro)
    P = pd.DataFrame(0.0, index=estados_posibles, columns=estados_posibles)
    for i in estados_posibles:
        for j in estados_posibles:
            if i in contingencia.index and j in contingencia.columns:
                P.loc[i, j] = contingencia.loc[i, j]
                
    # Normalizar filas para que sumen 1 (Probabilidades)
    # Si una fila no tiene transiciones observadas, se deja en ceros para evitar división por cero
    sumas_filas = P.sum(axis=1)
    sumas_filas[sumas_filas == 0] = 1 
    P_prob = P.div(sumas_filas, axis=0)
    
    return P_prob

def calcular_distribucion_estacionaria(P: pd.DataFrame) -> pd.Series:
    """
    Resuelve el sistema πP = π para encontrar el vector de estado estacionario (π)
    usando la descomposición en vectores propios de la matriz P transpuesta.
    """
    # P.T * π.T = 1 * π.T  (Buscamos el vector propio asociado al valor propio 1)
    eigenvalores, eigenvectores = np.linalg.eig(P.values.T)
    
    # Encontrar el índice del autovalor más cercano a 1
    idx = np.argmin(np.abs(eigenvalores - 1.0))
    
    # Extraer el autovector correspondiente y normalizarlo (suma = 1)
    pi = np.real(eigenvectores[:, idx])
    pi = pi / pi.sum()
    
    return pd.Series(pi, index=P.index, name="Prob. Estacionaria (π)")

def ejecutar_fase5(servidor: str = "system-3", resolucion: str = "15min"):
    ruta = os.path.join("data", "processed", f"{servidor}_clean_{resolucion}.csv")
    df = pd.read_csv(ruta)
    df = df.set_index("timedelta")
    
    print(f"\n{'='*65}")
    print(f"ANÁLISIS DE CADENAS DE MARKOV - FASE 5 ({servidor} - {resolucion})")
    print(f"{'='*65}\n")
    
    estados = ['Normal', 'Moderado', 'Alto', 'Crítico']
    serie_estados, umbrales = discretizar_estados(df['load-1m'])
    
    print("1. ESPACIO DE ESTADOS Y UMBRALES (Justificados por Cuantiles)")
    for est, umb in umbrales.items():
        print(f"   - {est}: load-1m {umb}")
    print("\n")
    
    print("2. MATRIZ DE TRANSICIÓN DE UN PASO (P)")
    P = calcular_matriz_transicion(serie_estados, estados)
    print(P.round(4).to_string())
    print("\n")
    
    print("3. DISTRIBUCIÓN ESTACIONARIA (π) A LARGO PLAZO")
    pi = calcular_distribucion_estacionaria(P)
    print(pi.round(4).to_frame().T.to_string(index=False))
    print("\n")

if __name__ == "__main__":
    ejecutar_fase5("system-3", "15min")