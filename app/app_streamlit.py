"""
MISOR · prototipo de producto: pronóstico a 3 km para la Cordillera Blanca.

GFS (Open-Meteo, ~27 km)  ->  modelo MISOR (el mismo de Kaggle)  ->  mapas, alertas de helada y pronóstico por punto.

Correr (desde la raíz del repo):
    pip install -r requirements.txt streamlit plotly
    streamlit run app/app_streamlit.py

Necesita en models/: stats_misor.npz y los pesos modelo_*.pt (ver app/modelo_misor.py).
"""
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(APP)
sys.path.insert(0, APP)
from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS, get_gfs_forecast  # noqa: E402
from modelo_misor import ModeloMISOR  # noqa: E402

# Lugares de referencia (coordenadas aproximadas)
LUGARES = {
    "Huaraz": (-9.53, -77.53),
    "Carhuaz": (-9.28, -77.65),
    "Yungay": (-9.14, -77.75),
    "Caraz": (-9.05, -77.81),
    "Recuay": (-9.72, -77.46),
    "Chacas": (-9.16, -77.37),
    "Nevado Huascarán": (-9.12, -77.60),
    "Laguna 69": (-9.01, -77.61),
}

st.set_page_config(page_title="MISOR · Clima a 3 km en la Cordillera Blanca", layout="wide")


# ------------------------------------------------------------------ datos y modelo
@st.cache_resource(show_spinner="Cargando el modelo MISOR…")
def cargar_modelo():
    return ModeloMISOR()


@st.cache_data(ttl=3600, show_spinner="Descargando el pronóstico GFS de Open-Meteo…")
def gfs_actual(horas):
    return get_gfs_forecast(forecast_hours=horas, cache_path=os.path.join(APP, "gfs_cache.npz"))


@st.cache_data(show_spinner="Cargando datos de demostración…")
def gfs_demo(dia):
    d = np.load(os.path.join(RAIZ, "data", "test.npz"))
    X, t = d["X"], d["times"].astype(str)
    ini = dia.strftime("%Y%m%d") + "05"                       # 00:00 hora de Lima
    fin = (dia + timedelta(days=2)).strftime("%Y%m%d") + "05"
    sel = (t >= ini) & (t < fin)
    return X[sel], t[sel]


@st.cache_data(show_spinner="Corriendo el modelo a 3 km…")
def correr(_modelo, X, times):
    return _modelo.predecir(X, times, suavizar_00utc=True)


DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def a_lima(t_utc):
    return datetime.strptime(t_utc, "%Y%m%d%H") - timedelta(hours=5)


def interp_gfs_a_wrf(Xt, wlat, wlon):
    """GFS 27 km interpolado bilinealmente a la grilla de 3 km (para comparar)."""
    la, lo = GFS_LATS[::-1], GFS_LONS                          # GFS fila 0 = norte -> ascendente
    Xa = Xt[::-1]
    fi = np.interp(wlat, la, np.arange(len(la)))
    fj = np.interp(wlon, lo, np.arange(len(lo)))
    i0, j0 = np.floor(fi).astype(int).clip(0, len(la) - 2), np.floor(fj).astype(int).clip(0, len(lo) - 2)
    di, dj = (fi - i0)[:, None, None], (fj - j0)[None, :, None]
    I0, J0 = np.meshgrid(i0, j0, indexing="ij")
    return ((1 - di) * (1 - dj) * Xa[I0, J0] + di * (1 - dj) * Xa[I0 + 1, J0]
            + (1 - di) * dj * Xa[I0, J0 + 1] + di * dj * Xa[I0 + 1, J0 + 1])


# ------------------------------------------------------------------ barra lateral
st.sidebar.title("MISOR")
st.sidebar.caption("Pronóstico a 3 km para la Cordillera Blanca, a partir del GFS global (~27 km).")
hay_demo = os.path.exists(os.path.join(RAIZ, "data", "test.npz"))
opciones = ["Pronóstico actual (Open-Meteo)"] + (["Demostración (julio 2024)"] if hay_demo else [])
if hay_demo and os.environ.get("MISOR_DEMO") == "1":     # para presentar sin internet
    opciones = opciones[::-1]
fuente = st.sidebar.radio("Fuente de datos", opciones)
if fuente.startswith("Pronóstico"):
    horas = st.sidebar.select_slider("Horizonte", options=[24, 48, 72], value=48, format_func=lambda h: f"{h} h")
else:
    dia = st.sidebar.date_input("Día de inicio", value=datetime(2024, 7, 14),
                                min_value=datetime(2024, 7, 2), max_value=datetime(2024, 8, 2))
umbral = st.sidebar.slider("Umbral de helada (°C)", -5.0, 3.0, 0.0, 0.5)
lugar = st.sidebar.selectbox("Lugar de interés", list(LUGARES) + ["Otro (coordenadas)"])
if lugar == "Otro (coordenadas)":
    plat = st.sidebar.number_input("Latitud", -10.26, -8.41, -9.53, 0.01, format="%.2f")
    plon = st.sidebar.number_input("Longitud", -78.03, -77.11, -77.53, 0.01, format="%.2f")
else:
    plat, plon = LUGARES[lugar]

# ------------------------------------------------------------------ pronóstico
try:
    modelo = cargar_modelo()
except FileNotFoundError as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

try:
    X, times = gfs_actual(horas) if fuente.startswith("Pronóstico") else gfs_demo(dia)
except Exception as e:  # noqa: BLE001
    st.error(f"No se pudo descargar el pronóstico GFS: {e}")
    st.stop()
if len(X) == 0:
    st.warning("No hay datos para ese periodo.")
    st.stop()

Y = correr(modelo, X, times)                                   # (H, 70, 35, 4), fila 0 = sur
lat, lon, dem = modelo.wrf_lats, modelo.wrf_lons, modelo.dem
T_c = Y[..., 1] - 273.15
RH = Y[..., 0]
VEL = np.hypot(Y[..., 2], Y[..., 3])
horas_lima = [a_lima(t) for t in times]
etiquetas = [f"{DIAS[h.weekday()]} {h.strftime('%d/%m %H:%M')}" for h in horas_lima]

# punto de interés -> píxel más cercano
pi, pj = int(np.abs(lat - plat).argmin()), int(np.abs(lon - plon).argmin())

tmin = T_c.min(0)
helada = tmin <= umbral
hmin = T_c.argmin(0)

# ------------------------------------------------------------------ encabezado
st.title("Clima a 3 km en la Cordillera Blanca")
st.caption(f"{etiquetas[0]} a {etiquetas[-1]} (hora de Lima) · {len(times)} horas · "
           f"modelo MISOR ({len(modelo.redes)} redes + modelo lineal)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mínima en la región", f"{tmin.min():.1f} °C")
c2.metric("Territorio con helada", f"{100 * helada.mean():.0f} %")
c3.metric(f"Mínima en {lugar if lugar != 'Otro (coordenadas)' else 'el punto'}", f"{tmin[pi, pj]:.1f} °C",
          help=f"Píxel a {dem[pi, pj]:.0f} m de altura")
c4.metric("Viento máximo en el punto", f"{VEL[:, pi, pj].max():.1f} m/s")


def mapa(z, titulo, escala, unidades, zmin=None, zmax=None, marcar=True):
    fig = go.Figure(go.Heatmap(z=z, x=lon, y=lat, colorscale=escala, zmin=zmin, zmax=zmax,
                               colorbar=dict(title=unidades),
                               customdata=dem, hovertemplate="lat %{y:.2f}, lon %{x:.2f}<br>"
                               + "%{z:.1f} " + unidades + "<br>altura %{customdata:.0f} m<extra></extra>"))
    fig.add_trace(go.Contour(z=dem, x=lon, y=lat, contours=dict(start=1000, end=6000, size=1000, coloring="none"),
                             line=dict(color="rgba(40,40,40,0.35)", width=1), showscale=False, hoverinfo="skip"))
    if marcar:
        fig.add_trace(go.Scatter(x=[lon[pj]], y=[lat[pi]], mode="markers", hoverinfo="skip",
                                 marker=dict(symbol="x", size=11, color="black")))
    fig.update_layout(title=titulo, height=620, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="Latitud", range=[lat.min(), lat.max()], constrain="domain")
    fig.update_xaxes(title="Longitud", range=[lon.min(), lon.max()], constrain="domain")
    return fig


tab1, tab2, tab3 = st.tabs(["Mapa por hora", "Alerta de heladas", "Pronóstico en un punto"])

with tab1:
    a, b = st.columns([1, 2])
    var = a.radio("Variable", ["Temperatura", "Humedad relativa", "Viento"], horizontal=False)
    k = b.select_slider("Hora (Lima)", options=list(range(len(times))), format_func=lambda i: etiquetas[i])
    comparar = b.checkbox("Comparar con el GFS original (~27 km)")
    cfg = {"Temperatura": (T_c, "RdBu_r", "°C", 1, -273.15), "Humedad relativa": (RH, "Blues", "%", 0, 0),
           "Viento": (VEL, "Viridis", "m/s", None, 0)}[var]
    Z, esc, uni = cfg[0], cfg[1], cfg[2]
    zmin, zmax = float(np.percentile(Z, 1)), float(np.percentile(Z, 99))
    if comparar:
        G = interp_gfs_a_wrf(X[k], lat, lon)
        if var == "Temperatura":
            Gz = G[..., 1] - 273.15
        elif var == "Humedad relativa":
            Gz = G[..., 0]
        else:
            Gz = np.hypot(G[..., 2], G[..., 3])
        l, r = st.columns(2)
        l.plotly_chart(mapa(Gz, "GFS global (~27 km)", esc, uni, zmin, zmax), width="stretch")
        r.plotly_chart(mapa(Z[k], "MISOR (3 km)", esc, uni, zmin, zmax), width="stretch")
        st.caption("El GFS no ve los valles ni las cumbres; MISOR sí, porque aprende del relieve.")
    else:
        st.plotly_chart(mapa(Z[k], f"{var} · {etiquetas[k]}", esc, uni, zmin, zmax), width="stretch")

with tab2:
    l, r = st.columns([3, 2])
    zh = np.where(helada, tmin, np.nan)
    fig = mapa(tmin, f"Temperatura mínima del periodo · helada ≤ {umbral:.1f} °C con borde azul", "RdBu_r", "°C",
               float(np.percentile(tmin, 1)), float(np.percentile(tmin, 99)))
    fig.add_trace(go.Contour(z=helada.astype(float), x=lon, y=lat, contours=dict(start=0.5, end=0.5, coloring="none"),
                             line=dict(color="#1f4fd1", width=2.5), showscale=False, hoverinfo="skip"))
    l.plotly_chart(fig, width="stretch")
    with r:
        st.subheader("Lugares de referencia")
        filas = []
        for nombre, (la_, lo_) in LUGARES.items():
            i, j = int(np.abs(lat - la_).argmin()), int(np.abs(lon - lo_).argmin())
            filas.append({"Lugar": nombre, "Altura (m)": int(dem[i, j]), "Mínima (°C)": round(float(tmin[i, j]), 1),
                          "Hora de la mínima": etiquetas[hmin[i, j]],
                          "Helada": "Sí" if tmin[i, j] <= umbral else "No"})
        st.dataframe(pd.DataFrame(filas).sort_values("Mínima (°C)"), hide_index=True, width="stretch")
        if helada.any():
            alt = dem[helada]
            st.info(f"Se espera helada en el {100 * helada.mean():.0f} % de la región, sobre todo por encima de "
                    f"{np.percentile(alt, 10):.0f} m. La hora más fría típica es "
                    f"{pd.Series([horas_lima[h].strftime('%H:00') for h in hmin[helada]]).mode()[0]} (hora de Lima).")
        else:
            st.success("No se esperan heladas con este umbral en el periodo.")

with tab3:
    st.subheader(f"{lugar if lugar != 'Otro (coordenadas)' else 'Punto elegido'} · "
                 f"lat {lat[pi]:.2f}, lon {lon[pj]:.2f}, {dem[pi, pj]:.0f} m")
    G = np.stack([interp_gfs_a_wrf(x, lat, lon)[pi, pj] for x in X])
    df = pd.DataFrame({"hora": horas_lima, "T MISOR": T_c[:, pi, pj], "T GFS": G[:, 1] - 273.15,
                       "HR": RH[:, pi, pj], "viento": VEL[:, pi, pj]})
    f1 = go.Figure()
    f1.add_trace(go.Scatter(x=df.hora, y=df["T MISOR"], name="MISOR (3 km)", line=dict(width=3)))
    f1.add_trace(go.Scatter(x=df.hora, y=df["T GFS"], name="GFS (~27 km)", line=dict(dash="dot")))
    f1.add_hline(y=umbral, line=dict(color="#1f4fd1", dash="dash"), annotation_text="umbral de helada")
    f1.update_layout(title="Temperatura (°C)", height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(f1, width="stretch")
    a, b = st.columns(2)
    f2 = go.Figure(go.Scatter(x=df.hora, y=df.HR, line=dict(color="#2b7bba")))
    f2.update_layout(title="Humedad relativa (%)", height=280, margin=dict(l=10, r=10, t=40, b=10), yaxis_range=[0, 100])
    a.plotly_chart(f2, width="stretch")
    f3 = go.Figure(go.Scatter(x=df.hora, y=df.viento, line=dict(color="#4d9a6a")))
    f3.update_layout(title="Velocidad del viento (m/s)", height=280, margin=dict(l=10, r=10, t=40, b=10))
    b.plotly_chart(f3, width="stretch")

st.caption("Prototipo del equipo MISOR · Hackathon IA PUCP 2026. El modelo es el mismo de nuestra submission en Kaggle.")
