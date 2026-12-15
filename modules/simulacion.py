"""
Módulo: simulacion.py
Fase 9: Simulación Monte Carlo basada en Cadenas de Markov para evaluación de riesgo operativo (DAT 262).
"""

import os
import sys
import numpy as np
import pandas as pd

# Permite importar modules.markov al ejecutar este archivo directamente
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def simular_monte_carlo_markov(P: pd.DataFrame, estado_inicial: str,
                               pasos: int = 96, num_simulaciones: int = 1000,
                               rng=None) -> pd.DataFrame:
    """
    Genera múltiples trayectorias estocásticas utilizando la matriz de transición P.
    Versión vectorizada: en cada paso se muestrea el siguiente estado de todas
    las trayectorias a la vez con la regla de la inversa de la función de distribución.

    Devuelve un DataFrame de (pasos + 1) filas y num_simulaciones columnas.
    """
    estados = np.array(list(P.columns), dtype=object)
    indice = {e: i for i, e in enumerate(estados)}
    acumulada = P.values.cumsum(axis=1)                  # (estados x estados)
    gen = np.random.default_rng(rng)

    trayectorias = np.empty((pasos + 1, num_simulaciones), dtype=np.int64)
    trayectorias[0, :] = indice[estado_inicial]

    for t in range(1, pasos + 1):
        u = gen.random(num_simulaciones)
        previos = trayectorias[t - 1]
        # Índice del primer estado cuya probabilidad acumulada alcanza u
        nuevos = (u[:, None] > acumulada[previos]).sum(axis=1)
        trayectorias[t, :] = np.minimum(nuevos, len(estados) - 1)  # protege contra error de redondeo

    return pd.DataFrame(estados[trayectorias])


def analizar_riesgo_simulacion(df_sim: pd.DataFrame, estado_riesgo: str = 'Crítico') -> dict:
    """
    Analiza la matriz de simulaciones para extraer métricas de riesgo probabilístico.
    """
    num_simulaciones = df_sim.shape[1]

    toco_critico = (df_sim == estado_riesgo).any(axis=0)
    prob_ocurrencia = toco_critico.mean()

    tiempos_llegada = []
    for col in df_sim.columns:
        trayectoria = df_sim[col].values
        indices_criticos = np.where(trayectoria == estado_riesgo)[0]
        if len(indices_criticos) > 0:
            tiempos_llegada.append(indices_criticos[0])

    tiempo_medio_pasos = np.mean(tiempos_llegada) if tiempos_llegada else np.nan

    return {
        "Probabilidad de Riesgo (%)": round(prob_ocurrencia * 100, 2),
        "Simulaciones con Incidencia": int(toco_critico.sum()),
        "Total Simulaciones": num_simulaciones,
        "T. Medio Esperado al Fallo (Pasos)": round(tiempo_medio_pasos, 2)
    }


def ejecutar_fase9(servidor: str = "system-3", resolucion: str = "15min",
                   estado_inicial: str = 'Normal', horizonte_pasos: int = 96,
                   num_sims: int = 1000):
    from modules.markov import discretizar_estados, calcular_matriz_transicion

    ruta = os.path.join("data", "processed", f"{servidor}_clean_{resolucion}.csv")
    df = pd.read_csv(ruta).set_index("timedelta")

    print(f"\n{'='*75}")
    print(f"SIMULACIÓN MONTE CARLO - FASE 9 ({servidor} - {resolucion})")
    print(f"{'='*75}\n")

    estados = ['Normal', 'Moderado', 'Alto', 'Crítico']
    serie_estados, _ = discretizar_estados(df['load-1m'])
    P = calcular_matriz_transicion(serie_estados, estados)

    df_simulaciones = simular_monte_carlo_markov(P, estado_inicial, horizonte_pasos, num_sims)
    riesgo = analizar_riesgo_simulacion(df_simulaciones, 'Crítico')

    print(f"ESCENARIO: El servidor arranca en estado '{estado_inicial}'.")
    print(f"HORIZONTE: {horizonte_pasos} pasos.")
    print(f"ITERACIONES: {num_sims} caminatas aleatorias de Monte Carlo.\n")

    print("MÉTRICAS DE RIESGO OBTENIDAS:")
    for k, v in riesgo.items():
        print(f"  - {k}: {v}")

    print("\nInterpretación:")
    print(f"Partiendo del estado '{estado_inicial}', hay un {riesgo['Probabilidad de Riesgo (%)']}% de "
          f"probabilidad estocástica de que el servidor alcance el estado Crítico en {horizonte_pasos} pasos.")
    return riesgo


if __name__ == "__main__":
    ejecutar_fase9("system-3", "15min", estado_inicial='Normal', horizonte_pasos=96, num_sims=1000)
