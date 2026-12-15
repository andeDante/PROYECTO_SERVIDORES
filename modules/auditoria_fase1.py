"""
Módulo: auditoria_fase1.py
Fase 1: Auditoría de integridad de los 19 archivos originales (DAT 262).
Genera resumen_auditoria_fase1.csv, usado como fuente en dashboard_web (sección Auditoría).
Ejecutar desde la raíz del proyecto: python modules/auditoria_fase1.py
"""

import os
import glob
import pandas as pd
import numpy as np

# Carpeta con los 19 CSV originales (system-1.csv ... system-19.csv)
RUTA_DATOS = os.path.join("data", "original")

def auditar_archivos_csv(ruta_carpeta):
    patron = os.path.join(ruta_carpeta, "system-*.csv")
    archivos = sorted(
        glob.glob(patron),
        key=lambda x: int(os.path.basename(x).replace("system-", "").replace(".csv", ""))
    )
    
    if not archivos:
        print(f"[!] No se encontraron archivos 'system-*.csv' en: {os.path.abspath(ruta_carpeta)}")
        return

    resumen = []
    esquemas_columnas = {}

    print(f"Iniciando auditoría rigurosa de {len(archivos)} archivos...\n")

    for ruta in archivos:
        nombre = os.path.basename(ruta)
        df = pd.read_csv(ruta)
        
        filas, cols = df.shape
        nulos_totales = int(df.isna().sum().sum())
        duplicados = int(df.duplicated().sum())
        
        # Guardar conjunto de columnas para comparar estructura entre servidores
        cols_set = tuple(df.columns.tolist())
        esquemas_columnas[nombre] = cols_set

        # Análisis temporal sobre la columna 'timestamp'
        if 'timestamp' in df.columns:
            ts_raw = df['timestamp']
            # Detectar si el timestamp es numérico (Unix epoch) o texto (ISO)
            if pd.api.types.is_numeric_dtype(ts_raw):
                # Distinguir segundos vs milisegundos
                unidad = 'ms' if ts_raw.iloc[0] > 1e11 else 's'
                ts = pd.to_datetime(ts_raw, unit=unidad, utc=True)
            else:
                ts = pd.to_datetime(ts_raw, utc=True)
                
            ts_sorted = ts.sort_values().reset_index(drop=True)
            desordenados = int((ts.values != ts_sorted.values).sum())
            ts_duplicados = int(ts.duplicated().sum())
            
            inicio = ts_sorted.iloc[0]
            fin = ts_sorted.iloc[-1]
            duracion_dias = (fin - inicio).total_seconds() / 86400.0
            
            # Diferencias entre muestras consecutivas (en segundos)
            deltas = ts_sorted.diff().dropna().dt.total_seconds()
            freq_moda_seg = float(deltas.mode().iloc[0]) if not deltas.empty else np.nan
            pct_regular = float((deltas == freq_moda_seg).mean() * 100)
            
            # Interrupciones: saltos mayores a 1.5 veces la frecuencia modal
            umbral_corte = freq_moda_seg * 1.5
            cortes = deltas[deltas > umbral_corte]
            num_interrupciones = int(len(cortes))
            max_corte_seg = float(cortes.max()) if num_interrupciones > 0 else 0.0
            max_corte_horas = max_corte_seg / 3600.0
            min_delta_seg = float(deltas.min())
        else:
            inicio, fin, duracion_dias = None, None, np.nan
            freq_moda_seg, pct_regular = np.nan, np.nan
            num_interrupciones, max_corte_horas, min_delta_seg = np.nan, np.nan, np.nan
            desordenados, ts_duplicados = np.nan, np.nan

        # Identificar columnas con varianza cero (constantes en todo el archivo)
        num_cols = df.select_dtypes(include=[np.number]).columns
        cols_constantes = [c for c in num_cols if df[c].nunique(dropna=True) <= 1]

        resumen.append({
            "Archivo": nombre,
            "Filas": filas,
            "Columnas": cols,
            "Nulos": nulos_totales,
            "Filas_Duplicadas": duplicados,
            "TS_Duplicados": ts_duplicados,
            "TS_Desordenados": desordenados,
            "Inicio_UTC": str(inicio)[:19],
            "Fin_UTC": str(fin)[:19],
            "Duracion_Dias": round(duracion_dias, 2),
            "Freq_Moda_s": freq_moda_seg,
            "Regularidad_%": round(pct_regular, 2),
            "Delta_Min_s": min_delta_seg,
            "Num_Cortes": num_interrupciones,
            "Max_Corte_Horas": round(max_corte_horas, 2),
            "Cols_Constantes": ", ".join(cols_constantes) if cols_constantes else "Ninguna"
        })

    df_resumen = pd.DataFrame(resumen)
    print("=== TABLA COMPARATIVA DE LOS 19 ARCHIVOS ===")
    print(df_resumen.to_string(index=False))
    
    # Verificar si todos tienen exactamente las mismas columnas
    esquemas_unicos = set(esquemas_columnas.values())
    print("\n=== VERIFICACIÓN DE ESTRUCTURA DE COLUMNAS ===")
    if len(esquemas_unicos) == 1:
        print(f"Todos los {len(archivos)} archivos poseen exactamente las mismas {len(list(esquemas_unicos)[0])} columnas:")
        print(list(esquemas_unicos)[0])
    else:
        print(f"[!] Atención: Se detectaron {len(esquemas_unicos)} esquemas de columnas distintos:")
        for idx, esq in enumerate(esquemas_unicos, 1):
            servs = [k for k, v in esquemas_columnas.items() if v == esq]
            print(f"  Esquema {idx} ({len(esq)} cols) presente en {servs}: {esq}")

    # Guardar CSV de auditoría
    df_resumen.to_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resumen_auditoria_fase1.csv"), index=False)
    print("\n[+] Archivo 'resumen_auditoria_fase1.csv' generado con éxito.")

if __name__ == "__main__":
    auditar_archivos_csv(RUTA_DATOS)