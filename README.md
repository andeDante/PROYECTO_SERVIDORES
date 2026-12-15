# Análisis y Predicción del Comportamiento de Servidores Informáticos mediante Procesos Estocásticos y Series de Tiempo

**Materia:** Procesos Estocásticos y Series de Tiempo (DAT 262)
**Carrera:** Ingeniería de Sistemas / Informática

---

## 1. Descripción del Proyecto

Este proyecto aplica fundamentos de **procesos estocásticos**, **inferencia estadística**, **procesos gaussianos**, **cadenas de Markov**, **series de tiempo (descomposición, ARMA, ARIMA, SARIMA)**, **simulación Monte Carlo** y un **modelo complementario de aprendizaje supervisado** para modelar, diagnosticar y pronosticar el comportamiento de los recursos computacionales de servidores Linux a partir de telemetría histórica.

El resultado final es un **dashboard web de un solo archivo** (`dashboard_web/index.html`) que se abre en el navegador, sin servidor ni Python. Muestra cada método en su propia sección.

---

## 2. Fuente de Datos

- **Repositorio:** `westermo/test-system-performance-dataset`
- **Archivos:** `system-1.csv` a `system-19.csv`, ubicados localmente en `data/original/`.

> **Nota metodológica:** Los 19 archivos corresponden a servidores independientes. Cada serie se audita y modela respetando su integridad temporal, sin mezclar servidores ni imputar artificialmente interrupciones prolongadas.

Los datos crudos y procesados no se incluyen en el repositorio (ver `.gitignore`).

---

## 3. Estructura del Proyecto

```text
PROYECTO_SERVIDORES/
├── data/                              # (no incluida en el repositorio)
│   ├── original/                      # system-1.csv ... system-19.csv
│   └── processed/                     # Series limpias generadas por preprocessing.py
├── dashboard_web/
│   ├── index.html                     # Dashboard completo: abrir en el navegador
│   ├── app.js                         # Lógica de cálculo y gráficos (Chart.js)
│   └── styles.css                     # Estilos (tema claro y oscuro)
├── modules/
│   ├── auditoria_fase1.py             # Fase 1: auditoría de los 19 archivos originales
│   ├── preprocessing.py               # Fase 2: limpieza, cortes temporales e ingeniería de variables
│   ├── estadistica.py                 # Fase 3: momentos, correlación y ACF
│   ├── procesos_gaussianos.py         # Fase 4: normalidad, estacionariedad y ergodicidad
│   ├── markov.py                      # Fase 5: discretización, matriz P y distribución estacionaria
│   ├── series_tiempo.py               # Fase 6: descomposición y suavizamiento exponencial
│   ├── predicciones.py                # Fases 7 y 8: Box-Jenkins (ARMA/ARIMA) y diagnóstico de residuos
│   ├── simulacion.py                  # Fase 9: simulación Monte Carlo y análisis de riesgo
│   └── machine_learning.py            # Fase 10: modelos complementarios (Ridge, Random Forest)
├── models/                            # Parámetros de modelos serializados (opcional)
├── notebooks/                         # Cuadernos de validación matemática por fase (opcional)
├── results/                           # Salidas de análisis (opcional)
├── docs/                              # Documentación adicional (opcional)
├── resumen_auditoria_fase1.csv        # Resultado de la auditoría (fuente del dashboard)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 4. Instalación

Requiere Python 3.10 o superior.

```bash
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 5. Orden de ejecución

Ejecutar desde la raíz del proyecto:

```bash
python modules/auditoria_fase1.py        # Fase 1: genera resumen_auditoria_fase1.csv
python modules/preprocessing.py          # Fase 2: genera data/processed/*_clean_*.csv
python modules/estadistica.py            # Fase 3
python modules/procesos_gaussianos.py    # Fase 4
python modules/markov.py                 # Fase 5
python modules/series_tiempo.py          # Fase 6
python modules/predicciones.py           # Fases 7 y 8
python modules/simulacion.py             # Fase 9
python modules/machine_learning.py       # Fase 10 (complementario)
```

Las fases 3 a 10 leen los archivos de `data/processed/`, así que la Fase 2 debe ejecutarse antes.

Para el dashboard, abre `dashboard_web/index.html` en el navegador. Hay dos formas de cargar datos:

- **Carga manual:** usa el botón "Cargar CSV" o arrastra el archivo `system-N_clean_15min.csv` (o `_30s`).
- **Carga automática:** sirve la carpeta del proyecto con un servidor local desde la raíz (`python -m http.server`) y abre `http://localhost:8000/dashboard_web/`. El dashboard lee `data/processed/` por sí solo.

---

## 6. Notas metodológicas

- **Huecos en la telemetría:** los valores faltantes no se imputan. En las cadenas de Markov se excluyen de las transiciones, para que no se clasifiquen como estado "Normal".
- **Cuantiles de discretización:** los umbrales (50, 85 y 95 %) se calculan con cuantiles, por lo que la distribución estacionaria π reproduce aproximadamente las frecuencias empíricas. El valor del modelo está en la matriz P.
- **Dickey-Fuller:** el dashboard usa la versión simple, sin rezagos aumentados. La Fase 4 en Python elige los rezagos por AIC.
- **Timestamps relativos:** los datos tienen marcas de tiempo relativas (1970-01-01 a 1970-01-31). Sirven para ciclos diarios, no para estacionalidad semanal ni calendario.
