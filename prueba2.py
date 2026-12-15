import os
import pandas as pd

RUTA_DATOS = os.path.join("data", "original")
candidatos = [3, 5, 6, 7, 9, 10, 12, 15, 16]

print("=== COMPARACIÓN DE VARIABILIDAD EN LOS 9 SERVIDORES CONTINUOS ===")
resumen_dinamica = []

for sid in candidatos:
    df = pd.read_csv(os.path.join(RUTA_DATOS, f"system-{sid}.csv"))
    resumen_dinamica.append({
        "Servidor": f"system-{sid}",
        "load1m_min": round(df["load-1m"].min(), 3),
        "load1m_max": round(df["load-1m"].max(), 3),
        "load1m_std": round(df["load-1m"].std(), 3),
        "cpu_user_min": round(df["cpu-user"].min(), 3),
        "cpu_user_max": round(df["cpu-user"].max(), 3),
        "cpu_user_std": round(df["cpu-user"].std(), 3),
        "mem_avail_std": round(df["sys-mem-available"].std(), 1),
        "thermal_min": round(df["sys-thermal"].min(), 2),
        "thermal_max": round(df["sys-thermal"].max(), 2),
        "thermal_std": round(df["sys-thermal"].std(), 2),
    })

print(pd.DataFrame(resumen_dinamica).to_string(index=False))

print("\n=== INSPECCIÓN DE ESCALAS Y UNIDADES EN system-3.csv ===")
df3 = pd.read_csv(os.path.join(RUTA_DATOS, "system-3.csv"))
print(df3.describe().T[["min", "50%", "max", "std"]].to_string())