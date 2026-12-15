from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STATES = ["Normal", "Moderado", "Alto", "Crítico"]
COLORS = ["#148b82", "#d8a72a", "#ef8747", "#d84f5d"]

st.set_page_config(page_title="Observatorio de servidores · DAT 262", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.6rem;max-width:1450px}.hero{padding:1.3rem 1.5rem;border:1px solid #dce6ef;border-radius:16px;background:linear-gradient(120deg,#e9f5f3,#fff)}
.small-muted{color:#68788d;font-size:.88rem}.stMetric{border:1px solid #e4eaf2;padding:12px 15px;border-radius:12px;background:rgba(255,255,255,.65)}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_csv_bytes(payload: bytes, filename: str) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(payload))
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame

@st.cache_data(show_spinner=False)
def load_local(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def numeric_series(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.select_dtypes(include=np.number).columns if frame[c].notna().sum() >= 8]

def ensure_derived(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    if "cpu_active_cores" not in df and {"cpu-user", "cpu-system", "cpu-iowait"}.issubset(df.columns):
        df["cpu_active_cores"] = df[["cpu-user", "cpu-system", "cpu-iowait"]].sum(axis=1, min_count=1)
    if "mem_util_ratio" not in df and {"sys-mem-available", "sys-mem-total"}.issubset(df.columns):
        total = pd.to_numeric(df["sys-mem-total"], errors="coerce").replace(0, np.nan)
        df["mem_util_ratio"] = 1 - pd.to_numeric(df["sys-mem-available"], errors="coerce") / total
    return df

def estimate_chain(series: pd.Series, quantiles: tuple[float, float, float], frame: pd.DataFrame | None = None):
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    valid = values[np.isfinite(values)]
    if valid.size < 8:
        raise ValueError("La serie necesita al menos 8 observaciones válidas.")
    thresholds = np.quantile(valid, quantiles)
    states = np.full(values.shape, -1, dtype=int)
    mask = np.isfinite(values)
    states[mask] = np.digitize(values[mask], thresholds, right=True)
    counts = np.zeros((4, 4), dtype=int)
    times = None
    if frame is not None:
        time_col = next((c for c in ("timestamp", "tiempo_segundos") if c in frame.columns), None)
        if time_col:
            times = pd.to_numeric(frame[time_col], errors="coerce").to_numpy(dtype=float)
        elif frame.index.name == "timedelta":
            try:
                times = pd.to_timedelta(frame.index).total_seconds().to_numpy(dtype=float)
            except (TypeError, ValueError):
                times = None
    positive_deltas = np.diff(times) if times is not None else np.array([])
    positive_deltas = positive_deltas[np.isfinite(positive_deltas) & (positive_deltas > 0)]
    typical_delta = float(np.median(positive_deltas)) if positive_deltas.size else None
    for idx in range(len(states) - 1):
        consecutive = True
        if times is not None and typical_delta is not None:
            delta = times[idx + 1] - times[idx]
            consecutive = np.isfinite(delta) and delta <= typical_delta * 1.5
        if consecutive and states[idx] >= 0 and states[idx + 1] >= 0:
            counts[states[idx], states[idx + 1]] += 1
    totals = counts.sum(axis=1)
    matrix = np.zeros((4, 4), dtype=float)
    for i in range(4):
        matrix[i] = counts[i] / totals[i] if totals[i] else np.eye(4)[i]
    pi = np.full(4, .25)
    for _ in range(10000):
        siguiente = (pi + pi @ matrix) / 2
        if np.allclose(siguiente, pi, atol=1e-12, rtol=0):
            pi = siguiente
            break
        pi = siguiente
    frequencies = np.array([(states == i).sum() for i in range(4)], dtype=float) / mask.sum()
    return values, thresholds, states, counts, matrix, pi, frequencies

def exact_absorption(matrix: np.ndarray, initial: int, horizon: int) -> np.ndarray:
    mass = np.zeros(4)
    mass[initial] = 1
    absorbed = mass[3]
    mass[3] = 0
    result = [absorbed]
    for _ in range(horizon):
        nxt = mass @ matrix
        absorbed += nxt[3]
        nxt[3] = 0
        mass = nxt
        result.append(absorbed)
    return np.asarray(result)

def longest_contiguous_block(series: pd.Series, frame: pd.DataFrame) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    times = None
    time_col = next((c for c in ("timestamp", "tiempo_segundos") if c in frame.columns), None)
    if time_col:
        times = pd.to_numeric(frame[time_col], errors="coerce").to_numpy(dtype=float)
    elif frame.index.name == "timedelta":
        try:
            times = pd.to_timedelta(frame.index).total_seconds().to_numpy(dtype=float)
        except (TypeError, ValueError):
            times = None
    diffs = np.diff(times) if times is not None else np.array([])
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    typical = float(np.median(diffs)) if diffs.size else None
    best_start, best_end, start = 0, 0, None
    for idx, value in enumerate(values):
        if not np.isfinite(value):
            if start is not None and idx - start > best_end - best_start:
                best_start, best_end = start, idx
            start = None
            continue
        temporal_gap = (idx > 0 and times is not None and typical is not None and
                        (not np.isfinite(times[idx] - times[idx - 1]) or times[idx] - times[idx - 1] > typical * 1.5))
        if temporal_gap and start is not None:
            if idx - start > best_end - best_start:
                best_start, best_end = start, idx
            start = idx
        elif start is None:
            start = idx
    if start is not None and len(values) - start > best_end - best_start:
        best_start, best_end = start, len(values)
    return pd.Series(values[best_start:best_end], dtype=float)

def mc_absorption(matrix: np.ndarray, initial: int, horizon: int, simulations: int, seed: int = 4721):
    rng = np.random.default_rng(seed)
    first = np.full(simulations, -1, dtype=int)
    for run in range(simulations):
        state = initial
        if state == 3:
            first[run] = 0
            continue
        for step in range(1, horizon + 1):
            state = int(rng.choice(4, p=matrix[state]))
            if state == 3:
                first[run] = step
                break
    cumulative = np.array([(first >= 0).sum() / simulations if t == horizon else ((first >= 0) & (first <= t)).sum() / simulations for t in range(horizon + 1)])
    arrived = first[first >= 0]
    return cumulative, arrived

def audit_page() -> pd.DataFrame | None:
    path = ROOT / "resumen_auditoria_fase1.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.error(f"No se pudo leer el resumen de auditoría: {exc}")
        return None

st.title("📈 Observatorio estocástico de servidores")
st.caption("Procesos estocásticos y series de tiempo · DAT 262 · cada servidor se analiza como una serie independiente")

available = []
for server_id in range(1, 20):
    for resolution in ("15min", "30s"):
        candidate = ROOT / "data" / "processed" / f"system-{server_id}_clean_{resolution}.csv"
        if candidate.exists():
            available.append((f"system-{server_id} · {resolution}", candidate))

with st.sidebar:
    st.header("Datos y navegación")
    uploaded = st.file_uploader("Cargar CSV original o procesado", type="csv")
    selected_path = None
    if available:
        selected_label = st.selectbox("Serie procesada disponible", ["— Cargar un archivo —"] + [x[0] for x in available])
        if selected_label != "— Cargar un archivo —":
            selected_path = dict(available)[selected_label]
    page = st.radio("Sección", ["Resumen", "Calidad de datos", "Estadística", "Markov y riesgo", "Series de tiempo", "Comparación"])
    st.divider()
    st.caption("Los CSV cargados se procesan en esta sesión. Para análisis reproducible, conserva junto al resultado el archivo y los parámetros elegidos.")

df = None
source_name = None
if uploaded is not None:
    try:
        df = load_csv_bytes(uploaded.getvalue(), uploaded.name)
        source_name = uploaded.name
    except Exception as exc:
        st.error(f"No se pudo leer el CSV: {exc}")
elif selected_path is not None:
    try:
        df = load_local(str(selected_path))
        source_name = selected_path.name
    except Exception as exc:
        st.error(f"No se pudo leer {selected_path.name}: {exc}")
if df is not None:
    df = ensure_derived(df)
    if "timedelta" in df.columns:
        df = df.set_index("timedelta", drop=False)

if page == "Resumen":
    st.markdown("<div class='hero'><b>Pregunta del proyecto</b><h3>Si un servidor está en cierto nivel de carga, ¿qué probabilidad hay de alcanzar un estado crítico dentro de las próximas horas?</h3><span class='small-muted'>La cadena de Markov resume transiciones entre niveles de carga; la simulación Monte Carlo aproxima la incertidumbre y se contrasta con el cálculo exacto de absorción.</span></div>", unsafe_allow_html=True)
    audit = audit_page()
    a, b, c, d = st.columns(4)
    a.metric("Sistemas auditados", 19 if audit is not None else "—", "system-1 a system-19" if audit is not None else "Resumen no disponible")
    if audit is not None:
        b.metric("Muestras reportadas", f"{int(audit['Filas'].sum()):,}")
        c.metric("Frecuencia regular", f"{audit['Regularidad_%'].mean():.1f} %")
        d.metric("Series sin cortes", f"{int((audit['Num_Cortes']==0).sum())} / {len(audit)}")
    else:
        b.metric("Muestras reportadas", "—")
        c.metric("Frecuencia regular", "—")
        d.metric("Series sin cortes", "—")
    if df is None:
        st.info("Los datos originales no están incluidos en el ZIP. Carga un CSV desde la barra lateral o agrega los archivos a data/original y ejecútalos por el pipeline. La auditoría resumida está disponible sin los datos crudos.")
    else:
        st.success(f"Serie activa: **{source_name}** · {len(df):,} filas · {len(numeric_series(df))} variables numéricas")
        st.markdown("**Flujo del análisis:** Auditoría → estadística descriptiva → dependencia temporal → Markov → simulación → pronóstico y validación.")
    st.markdown("### Guía conceptual")
    c1,c2,c3=st.columns(3)
    c1.markdown("**Estados relativos**\n\nNormal, moderado, alto y crítico se delimitan con cuantiles. Crítico no significa falla confirmada: es el extremo de la serie analizada.")
    c2.markdown("**Memoria de Markov**\n\nLa matriz P aproxima el siguiente estado a partir del actual. La ACF y los residuos ayudan a discutir si esa simplificación es razonable.")
    c3.markdown("**Datos discontinuos**\n\nLos pares con faltantes se excluyen. Los registros separados por cortes no se conectan como si fueran consecutivos.")

elif page == "Calidad de datos":
    st.header("Calidad y cobertura")
    audit = audit_page()
    if audit is None:
        st.warning("No está disponible resumen_auditoria_fase1.csv.")
    else:
        total=int(audit["Filas"].sum()); continuous=int((audit["Num_Cortes"]==0).sum()); worst=audit.loc[audit["Max_Corte_Horas"].idxmax()]
        a,b,c,d=st.columns(4);a.metric("Servidores",len(audit));b.metric("Muestras",f"{total:,}");c.metric("Sin cortes",f"{continuous} / {len(audit)}");d.metric("Corte máximo",f"{worst['Max_Corte_Horas']:.2f} h",str(worst["Archivo"]))
        f=px.bar(audit,x="Archivo",y="Max_Corte_Horas",color="Num_Cortes",color_continuous_scale="YlOrRd",title="Corte más largo reportado por sistema (horas)")
        st.plotly_chart(f,use_container_width=True)
        cols=[c for c in ["Archivo","Filas","Columnas","Nulos","Filas_Duplicadas","Regularidad_%","Num_Cortes","Max_Corte_Horas","Cols_Constantes"] if c in audit]
        st.dataframe(audit[cols],use_container_width=True,hide_index=True)
        st.info("Los timestamps del conjunto están referidos a enero de 1970. Permiten estudiar ciclos intradiarios, pero no estacionalidad semanal/calendario. No rellenar cortes largos con interpolación automática.")

elif page == "Estadística":
    st.header("Estadística y dependencia temporal")
    if df is None:
        st.warning("Carga un CSV de telemetría para calcular esta sección.")
    else:
        variables=numeric_series(df)
        if not variables: st.warning("El archivo no contiene variables numéricas suficientes.")
        else:
            chosen=st.multiselect("Variables",variables,default=[x for x in ["load-1m","cpu_active_cores","mem_util_ratio","sys-thermal"] if x in variables] or variables[:4])
            stat=[]
            for col in chosen:
                s=pd.to_numeric(df[col],errors="coerce").dropna()
                if len(s):stat.append({"Variable":col,"N":len(s),"Media":s.mean(),"Mediana":s.median(),"Varianza":s.var(),"Desv. estándar":s.std(),"Asimetría":s.skew(),"Curtosis (exceso)":s.kurt()})
            if stat:
                st.dataframe(pd.DataFrame(stat).round(5),use_container_width=True,hide_index=True)
                col=st.selectbox("Distribución",chosen,index=0)
                left,right=st.columns(2)
                with left: st.plotly_chart(px.histogram(df,x=col,marginal="box",nbins=45,title=f"Distribución empírica · {col}"),use_container_width=True)
                with right:
                    corr=df[chosen].corr() if len(chosen)>1 else pd.DataFrame([[1.]],index=chosen,columns=chosen)
                    st.plotly_chart(px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu_r",title="Correlación de Pearson"),use_container_width=True)
                s=pd.to_numeric(df[col],errors="coerce").dropna().to_numpy();lags=min(48,max(1,len(s)//4));center=s-s.mean();den=np.dot(center,center);acf=[np.dot(center[:-k],center[k:])/den if den else 0 for k in range(1,lags+1)]
                st.plotly_chart(px.bar(x=list(range(1,lags+1)),y=acf,labels={"x":"Rezago (muestras)","y":"ρₖ"},title=f"Autocorrelación · {col}"),use_container_width=True)
                from scipy import stats
                from statsmodels.tsa.stattools import adfuller
                diagnostic=s[::max(1,len(s)//5000)]
                if len(diagnostic)>=20 and np.std(diagnostic)>0:
                    jb=stats.jarque_bera(diagnostic)
                    try:
                        adf=adfuller(diagnostic,maxlag=min(12,max(1,len(diagnostic)//10)),autolag=None)
                        n1,n2=st.columns(2)
                        n1.metric("Jarque–Bera · p-value",f"{jb.pvalue:.4g}","H₀: distribución Normal" if jb.pvalue>=.05 else "Se rechaza normalidad (α=5%)")
                        n2.metric("ADF · p-value",f"{adf[1]:.4g}","Rechaza raíz unitaria (α=5%)" if adf[1]<.05 else "No se rechaza raíz unitaria")
                        st.caption("Los contrastes son diagnósticos sobre una muestra de hasta 5.000 puntos. ADF evalúa raíz unitaria; no demuestra por sí solo estacionariedad débil ni gaussianidad del proceso.")
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        st.warning(f"No se pudo calcular ADF para esta serie: {exc}")
                else:
                    st.info("Se necesitan al menos 20 observaciones variables para ejecutar los contrastes de normalidad y ADF.")
                blocks=[block for block in np.array_split(s,5) if len(block)]
                block_means=pd.DataFrame({"Bloque temporal":[f"Bloque {i+1}" for i in range(len(blocks))],"Media por bloque":[float(np.mean(block)) for block in blocks]})
                st.plotly_chart(px.line(block_means,x="Bloque temporal",y="Media por bloque",markers=True,title="Estabilidad exploratoria de la media (5 bloques consecutivos)"),use_container_width=True)
                st.caption("La estabilidad de medias por bloque es evidencia exploratoria relacionada con ergodicidad, no una prueba formal.")

elif page == "Markov y riesgo":
    st.header("Cadena de Markov y riesgo de estado crítico")
    if df is None:
        st.warning("Carga un CSV de telemetría para estimar la matriz de transición.")
    else:
        variables=numeric_series(df);default=variables.index("load-1m") if "load-1m" in variables else 0
        col,cut=st.columns([2,1]);metric=col.selectbox("Variable para discretizar",variables,index=default);scheme=cut.selectbox("Cortes",["P50 / P85 / P95","Cuartiles"])
        qs=(.5,.85,.95) if scheme.startswith("P50") else (.25,.5,.75)
        try:
            values,thresholds,sequence,counts,P,pi,emp=estimate_chain(df[metric],qs,df)
            st.caption(f"Umbrales ({metric}): {thresholds[0]:.5g} · {thresholds[1]:.5g} · {thresholds[2]:.5g}. Cuantiles empíricos; crítico es relativo a esta serie.")
            a,b,c,d=st.columns(4);a.metric("Pares válidos",int(counts.sum()));b.metric("Umbral crítico",f"> {thresholds[2]:.4g}");c.metric("P(Crítico → Crítico)",f"{P[3,3]*100:.1f}%" if counts[3].sum() else "No estimable");d.metric("Observaciones válidas",int(np.isfinite(values).sum()))
            left,right=st.columns(2)
            with left:
                st.plotly_chart(px.imshow(P,x=STATES,y=STATES,text_auto=".3f",zmin=0,zmax=1,color_continuous_scale="YlOrRd",labels={"x":"Siguiente estado","y":"Estado actual","color":"Probabilidad"},title="Matriz de transición P"),use_container_width=True)
            with right:
                dist=pd.DataFrame({"Estado":STATES,"Estacionaria π":pi,"Frecuencia observada":emp}).melt("Estado",var_name="Distribución",value_name="Proporción")
                st.plotly_chart(px.bar(dist,x="Estado",y="Proporción",color="Distribución",barmode="group",title="Frecuencia empírica y distribución estacionaria"),use_container_width=True)
            table=pd.DataFrame(P,index=STATES,columns=STATES);table["Permanencia esperada (pasos)"]=[1/(1-P[i,i]) if counts[i].sum() and P[i,i]<.999999 else (np.nan if not counts[i].sum() else np.inf) for i in range(4)]
            st.dataframe(table.round(4),use_container_width=True)
            st.markdown("#### Probabilidad de alcanzar Crítico")
            x1,x2,x3=st.columns(3);initial=x1.selectbox("Estado inicial",STATES,index=0);horizon=x2.slider("Horizonte (pasos)",1,500,96);sims=x3.select_slider("Trayectorias Monte Carlo",options=[500,1000,2000,5000],value=2000)
            exact=exact_absorption(P,STATES.index(initial),horizon);mc,arrived=mc_absorption(P,STATES.index(initial),horizon,sims)
            r1,r2,r3=st.columns(3);r1.metric("Exacta al horizonte",f"{exact[-1]*100:.2f}%");r2.metric("Monte Carlo",f"{mc[-1]*100:.2f}%",f"{sims:,} simulaciones");r3.metric("Primer crítico medio",f"{arrived.mean():.2f} pasos" if arrived.size else "No alcanzado",f"Condicionado a {arrived.size:,} trayectorias")
            st.plotly_chart(go.Figure([go.Scatter(y=exact*100,mode="lines",name="Exacta"),go.Scatter(y=mc*100,mode="lines",name="Monte Carlo",line=dict(dash="dash"))]).update_layout(title="Probabilidad acumulada de primera llegada al estado crítico",xaxis_title="Pasos",yaxis_title="Probabilidad (%)",yaxis_range=[0,100]),use_container_width=True)
            st.caption("La trayectoria se cuenta como crítica desde el instante inicial si empieza en ese estado. Una fila de P sin transiciones observadas se trata como absorbente en sí misma; interpreta ese estado con cautela.")
        except ValueError as exc: st.error(str(exc))

elif page == "Series de tiempo":
    st.header("Series de tiempo y evaluación predictiva")
    if df is None:
        st.warning("Carga un CSV procesado para explorar tendencia y patrón diario.")
    else:
        variables=numeric_series(df);default=variables.index("load-1m") if "load-1m" in variables else 0;metric=st.selectbox("Métrica",variables,index=default);series=pd.to_numeric(df[metric],errors="coerce")
        step=st.selectbox("Resolución de los datos",["15 minutos","30 segundos"],index=0 if "15min" in (source_name or "") else 1);period=96 if step=="15 minutos" else 2880
        sample=max(1,len(series)//6000);view=series.iloc[::sample]
        st.plotly_chart(px.line(x=np.arange(len(view)),y=view.values,labels={"x":"índice temporal","y":metric},title=f"Serie observada · {metric}"),use_container_width=True)
        if len(series.dropna()) >= 2*period:
            from statsmodels.tsa.seasonal import seasonal_decompose
            clean=series.interpolate(limit=2,limit_area="inside").dropna()
            if len(clean)>=2*period:
                with st.spinner("Descomponiendo la serie en tendencia, estacionalidad y residuo…"):
                    result=seasonal_decompose(clean.iloc[::max(1,len(clean)//12000)],model="additive",period=max(2,period//max(1,len(clean)//12000)),extrapolate_trend="freq")
                comp=pd.DataFrame({"Tendencia":result.trend,"Estacionalidad":result.seasonal,"Residuo":result.resid})
                st.plotly_chart(px.line(comp,title="Descomposición aditiva (interpolación limitada a 2 observaciones internas)"),use_container_width=True)
        else:
            st.info(f"Para un ciclo diario completo se necesitan al menos {period*2:,} puntos a esta resolución. Con 15 minutos son 192 puntos; con 30 s son 5,760.")
        st.markdown("#### Pronóstico ARIMA con evaluación temporal")
        st.caption("Se reserva el último 20 % como prueba. Se ajusta el modelo solo sobre el primer 80 % y se informa el error fuera de muestra.")
        p,d_order,q=st.columns(3)
        p_order=p.selectbox("Orden AR (p)",[1,2,3],index=1)
        d_value=d_order.selectbox("Diferencias (d)",[0,1],index=0)
        q_order=q.selectbox("Orden MA (q)",[1,2,3],index=1)
        if st.button("Ajustar y evaluar ARIMA",type="primary"):
            block=longest_contiguous_block(series,df)
            stride=max(1,int(np.ceil(len(block)/1800)))
            block=block.iloc[::stride].reset_index(drop=True)
            if len(block)<80:
                st.error("Se necesitan al menos 80 observaciones en un mismo segmento continuo.")
            else:
                split=int(len(block)*.8);train=block.iloc[:split];test=block.iloc[split:]
                try:
                    from statsmodels.tsa.arima.model import ARIMA
                    from statsmodels.stats.diagnostic import acorr_ljungbox
                    with st.spinner(f"Ajustando ARIMA({p_order},{d_value},{q_order}) sobre {len(train):,} puntos…"):
                        fitted=ARIMA(train,order=(p_order,d_value,q_order)).fit()
                        prediction=fitted.forecast(steps=len(test))
                    errors=test.to_numpy()-np.asarray(prediction);mae=float(np.mean(np.abs(errors)));rmse=float(np.sqrt(np.mean(errors**2)))
                    m1,m2,m3=st.columns(3);m1.metric("MAE fuera de muestra",f"{mae:.5g}");m2.metric("RMSE fuera de muestra",f"{rmse:.5g}");m3.metric("Tamaño de prueba",f"{len(test):,}","último 20 %")
                    forecast=pd.DataFrame({"Observado":test.to_numpy(),"Pronóstico":np.asarray(prediction)})
                    st.plotly_chart(px.line(forecast,title=f"ARIMA({p_order},{d_value},{q_order}) · observado vs pronóstico"),use_container_width=True)
                    lb_lag=min(10,max(1,len(fitted.resid)//5));lb=acorr_ljungbox(fitted.resid,lags=[lb_lag],return_df=True)
                    st.metric("Ljung–Box · p-value",f"{lb['lb_pvalue'].iloc[0]:.4g}","residuos sin autocorrelación detectable" if lb["lb_pvalue"].iloc[0]>.05 else "queda autocorrelación en residuos")
                    st.caption(f"Segmento continuo de {len(block):,} puntos; se usó 1 de cada {stride} registros. Ljung–Box evalúa residuos del ajuste sobre entrenamiento, no la exactitud del pronóstico.")
                except Exception as exc:
                    st.error(f"No se pudo ajustar el ARIMA con esta serie: {exc}")

else:
    st.header("Comparación de servidores")
    files=st.file_uploader("Selecciona varios CSV originales o procesados",type="csv",accept_multiple_files=True,key="compare")
    if files:
        summaries=[]
        for file in files:
            try:
                frame=ensure_derived(load_csv_bytes(file.getvalue(),file.name));variables=numeric_series(frame);metric="load-1m" if "load-1m" in variables else (variables[0] if variables else None)
                if not metric: continue
                s=pd.to_numeric(frame[metric],errors="coerce").dropna()
                if len(s)<8: continue
                summaries.append({"Servidor":file.name,"Métrica":metric,"N":len(s),"Media":s.mean(),"Desv. estándar":s.std(),"Coef. variación":s.std()/abs(s.mean()) if s.mean() else np.nan,"P95":s.quantile(.95)})
            except Exception as exc: st.warning(f"{file.name}: {exc}")
        if summaries:
            result=pd.DataFrame(summaries);st.plotly_chart(px.bar(result,x="Servidor",y=["Media","Desv. estándar","P95"],barmode="group",title="Perfil descriptivo comparado"),use_container_width=True);st.dataframe(result.round(4),use_container_width=True,hide_index=True)
            st.caption("Cada servidor se resume por separado. Verifica unidades y configuración de hardware antes de comparar niveles absolutos de load-1m.")
        else: st.info("Los archivos aún no contienen columnas numéricas suficientes para comparar.")
    else:
        st.info("Selecciona dos o más archivos CSV. Los originales pueden colocarse en data/original/system-1.csv … system-19.csv; también puedes seleccionarlos directamente aquí.")
