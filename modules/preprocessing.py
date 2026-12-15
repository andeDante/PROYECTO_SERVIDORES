"""
Módulo: preprocessing.py
Fase 2: Limpieza, manejo de discontinuidades e ingeniería de características (DAT 262).
"""

import os
import json
import numpy as np
import pandas as pd

def cargar_y_auditar_servidor(ruta_csv: str, umbral_salto_seg: float = 45.0) -> tuple[pd.DataFrame, dict]:
    if not os.path.exists(ruta_csv):
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_csv}")

    nombre_archivo = os.path.basename(ruta_csv)
    servidor_id = nombre_archivo.replace(".csv", "")
    df = pd.read_csv(ruta_csv)

    # 1. Validación e Integridad
    nulos_iniciales = int(df.isna().sum().sum())
    duplicados_iniciales = int(df.duplicated().sum())
    if duplicados_iniciales > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    df = df.sort_values("timestamp").reset_index(drop=True)

    # 2. Variables temporales relativas
    t_seg = df["timestamp"].astype(float)
    df["tiempo_segundos"] = t_seg
    df["tiempo_horas"] = t_seg / 3600.0
    df["tiempo_dias"] = t_seg / 86400.0
    df["hora_del_dia"] = ((t_seg % 86400) // 3600).astype(int)

    # 3. Detección de discontinuidades
    deltas = t_seg.diff().fillna(30.0)
    df["delta_t_seg"] = deltas
    df["es_salto_temporal"] = deltas > umbral_salto_seg
    df["bloque_continuo"] = df["es_salto_temporal"].cumsum().astype(int)

    num_cortes = int(df["es_salto_temporal"].sum())
    max_corte_seg = float(deltas[df["es_salto_temporal"]].max()) if num_cortes > 0 else 0.0

    # 4. Extracción de metadatos físicos
    ram_total = float(df["sys-mem-total"].iloc[0]) if "sys-mem-total" in df.columns else np.nan
    tiene_sensor_termico = "sys-thermal" in df.columns

    # 5. Ingeniería de variables
    df["mem_util_ratio"] = 1.0 - (df["sys-mem-available"] / df["sys-mem-total"])
    df["cpu_active_cores"] = df["cpu-user"] + df["cpu-system"] + df["cpu-iowait"]
    df["load_spread"] = df["load-1m"] - df["load-15m"]

    # 6. Eliminar columnas con varianza cero
    cols_excluir = {"timestamp", "tiempo_segundos", "tiempo_horas", "tiempo_dias",
                    "hora_del_dia", "delta_t_seg", "es_salto_temporal", "bloque_continuo"}
    cols_constantes = [c for c in df.columns if c not in cols_excluir and df[c].nunique(dropna=True) <= 1]
    df_limpio = df.drop(columns=cols_constantes)

    # 7. Índice Timedelta
    df_limpio.index = pd.to_timedelta(df_limpio["tiempo_segundos"], unit="s")
    df_limpio.index.name = "timedelta"

    metadatos = {
        "servidor_id": servidor_id,
        "filas_finales": int(len(df_limpio)),
        "num_cortes_temporales": num_cortes,
        "max_corte_horas": round(max_corte_seg / 3600.0, 4),
        "ram_total_bytes": ram_total,
        "tiene_sensor_termico": tiene_sensor_termico,
        "columnas_constantes_eliminadas": cols_constantes
    }
    return df_limpio, metadatos

def generar_serie_remuestreada(df_30s: pd.DataFrame, regla: str = "15min") -> pd.DataFrame:
    cols_excluir = {"tiempo_segundos", "tiempo_horas", "tiempo_dias", "hora_del_dia", "delta_t_seg", "es_salto_temporal", "bloque_continuo"}
    cols_numericas = [c for c in df_30s.columns if c not in cols_excluir]
    
    df_res = df_30s[cols_numericas].resample(regla).mean()
    
    t_seg = df_res.index.total_seconds()
    df_res["tiempo_segundos"] = t_seg
    df_res["tiempo_horas"] = t_seg / 3600.0
    df_res["es_ventana_faltante"] = df_res[cols_numericas[0]].isna()
    return df_res

def ejecutar_pipeline_fase2(servidores: list[str] = None):
    if servidores is None:
        servidores = ["system-3", "system-9", "system-1"]

    ruta_origen = os.path.join("data", "original")
    ruta_destino = os.path.join("data", "processed")
    os.makedirs(ruta_destino, exist_ok=True)

    for srv in servidores:
        archivo_csv = os.path.join(ruta_origen, f"{srv}.csv")
        df_30s, meta = cargar_y_auditar_servidor(archivo_csv)
        df_15m = generar_serie_remuestreada(df_30s, regla="15min")

        df_30s.to_csv(os.path.join(ruta_destino, f"{srv}_clean_30s.csv"), index=True)
        df_15m.to_csv(os.path.join(ruta_destino, f"{srv}_clean_15min.csv"), index=True)
        
        meta["filas_remuestreo_15min"] = int(len(df_15m))
        with open(os.path.join(ruta_destino, f"{srv}_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=4, ensure_ascii=False)

        print(f"[OK] {srv}: {meta['filas_finales']} filas (30s) | {meta['filas_remuestreo_15min']} filas (15min) | Cortes: {meta['num_cortes_temporales']}")

if __name__ == "__main__":
    ejecutar_pipeline_fase2()