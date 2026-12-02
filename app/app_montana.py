"""
MISOR Montaña · prototipo para guías y andinistas de la Cordillera Blanca.

GFS (Open-Meteo)  ->  modelo MISOR a 3 km (el mismo de Kaggle)  ->  condiciones por ruta y ventana de buen tiempo.
Alrededor del modelo se suman lluvia, nevada y nubosidad de Open-Meteo (las bases lo permiten).

Correr (desde la raíz del repo):
    streamlit run app/app_montana.py
"""
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

APP = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(APP)
sys.path.insert(0, APP)
from gfs_forecast import get_gfs_forecast  # noqa: E402
from modelo_misor import ModeloMISOR  # noqa: E402

# Puntos de ruta: (nombre, lat, lon, altitud real en m).
# Fuentes: Wikipedia (Laguna 69, Pisco, Refugio Perú, campamento morrena, Huascarán) y SummitPost
# (Musho, Refugio Don Bosco, Campo 1, Campo 2). Cebollapampa y Campo 2: coordenadas aproximadas.
RUTAS = {
    "Laguna 69": [
        ("Cebollapampa (aprox.)", -9.043, -77.613, 3850),
        ("Laguna 69", -9.0104, -77.6120, 4600),
    ],
    "Nevado Pisco": [
        ("Cebollapampa (aprox.)", -9.043, -77.613, 3900),
        ("Refugio Perú", -9.0296, -77.6296, 4665),
        ("Campamento morrena", -9.0233, -77.6419, 4900),
        ("Cumbre Pisco Oeste", -9.0118, -77.6311, 5752),
    ],
    "Huascarán Sur (ruta normal)": [
        ("Musho", -9.1674, -77.6709, 3000),
        ("Refugio Don Bosco", -9.1387, -77.6353, 4650),
        ("Campo 1", -9.129, -77.624, 5300),
        ("Campo 2 / Garganta (aprox.)", -9.118, -77.612, 5850),
        ("Cumbre Sur", -9.1217, -77.6042, 6768),
    ],
}
GRADIENTE = 0.0065                 # °C por metro: corrección estándar de temperatura por altitud
COLORES = {"Bueno": "#3a9d5d", "Regular": "#e3a72f", "Malo": "#c8463d"}

st.set_page_config(page_title="MISOR Montaña · Cordillera Blanca", layout="wide")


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
    ini, fin = dia.strftime("%Y%m%d") + "05", (dia + timedelta(days=3)).strftime("%Y%m%d") + "05"
    sel = (t >= ini) & (t < fin)
    return X[sel], t[sel]


@st.cache_data(show_spinner="Corriendo el modelo a 3 km…")
def correr(_modelo, X, times):
    return _modelo.predecir(X, times, suavizar_00utc=True)


@st.cache_data(ttl=3600, show_spinner="Consultando lluvia, nevada y nubosidad (Open-Meteo)…")
def extras_open_meteo(lat, lon, times):
    """Precipitación (mm/h), nevada (cm/h) y nubosidad (%) por hora en un punto. Complemento, no es el modelo."""
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": lat, "longitude": lon, "hourly": "precipitation,snowfall,cloud_cover",
        "timezone": "UTC", "forecast_days": 4})
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame({"t": pd.to_datetime(h["time"]).strftime("%Y%m%d%H"), "lluvia": h["precipitation"],
                       "nieve": h["snowfall"], "nubes": h["cloud_cover"]}).set_index("t")
    return df.reindex(list(times))


DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
DIAS_L = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def fmt(h, largo=False):
    return f"{(DIAS_L if largo else DIAS)[h.weekday()]} {h.strftime('%d/%m %H:%M')}"


def a_lima(t_utc):
    return datetime.strptime(t_utc, "%Y%m%d%H") - timedelta(hours=5)


def sensacion(t_c, v_ms):
    """Sensación térmica (fórmula de Environment Canada); sin efecto con poco viento o calor."""
    v = np.maximum(v_ms * 3.6, 0.0)
    wc = 13.12 + 0.6215 * t_c - 11.37 * v ** 0.16 + 0.3965 * t_c * v ** 0.16
    return np.where((t_c <= 10) & (v >= 4.8), wc, t_c)


def nivel_viento(v):
    return np.where(v >= U_ALTO, "Alto", np.where(v >= U_MEDIO, "Medio", "Bajo"))


# ------------------------------------------------------------------ barra lateral
st.sidebar.title("MISOR Montaña")
st.sidebar.caption("Condiciones a 3 km para rutas de la Cordillera Blanca, a partir del GFS global (~27 km).")
hay_demo = os.path.exists(os.path.join(RAIZ, "data", "test.npz"))
opciones = ["Pronóstico actual (Open-Meteo)"] + (["Demostración (julio 2024)"] if hay_demo else [])
if hay_demo and os.environ.get("MISOR_DEMO") == "1":
    opciones = opciones[::-1]
fuente = st.sidebar.radio("Fuente de datos", opciones)
en_vivo = fuente.startswith("Pronóstico")
if not en_vivo:
    dia = st.sidebar.date_input("Día de inicio", value=datetime(2024, 7, 14),
                                min_value=datetime(2024, 7, 2), max_value=datetime(2024, 8, 1))
ruta = st.sidebar.selectbox("Ruta", list(RUTAS))
with st.sidebar.expander("Umbrales (provisionales, a validar con guías)"):
    SENS_MALO = st.slider("Sensación térmica 'mala' por debajo de (°C)", -35, -5, -20)
    SENS_REG = st.slider("Sensación térmica 'regular' por debajo de (°C)", -25, 5, -10)
    U_MEDIO = st.slider("Viento 'medio' desde (m/s)", 2.0, 12.0, 6.0, 0.5)
    U_ALTO = st.slider("Viento 'alto' desde (m/s)", 4.0, 20.0, 10.0, 0.5)
    LLUVIA_MALA = st.slider("Lluvia o nieve 'mala' desde (mm/h)", 0.2, 5.0, 1.0, 0.1)

# ------------------------------------------------------------------ pronóstico
try:
    modelo = cargar_modelo()
except FileNotFoundError as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()
try:
    X, times = gfs_actual(72) if en_vivo else gfs_demo(dia)
except Exception as e:  # noqa: BLE001
    st.error(f"No se pudo descargar el pronóstico GFS: {e}")
    st.stop()
if len(X) == 0:
    st.warning("No hay datos para ese periodo.")
    st.stop()

Y = correr(modelo, X, times)
lat, lon, dem = modelo.wrf_lats, modelo.wrf_lons, modelo.dem
horas = [a_lima(t) for t in times]
etiq = [fmt(h) for h in horas]

# condiciones en cada punto de la ruta, corregidas por altitud real
puntos = RUTAS[ruta]
filas = []
for nombre, la, lo, alt in puntos:
    i, j = int(np.abs(lat - la).argmin()), int(np.abs(lon - lo).argmin())
    t_pix = Y[:, i, j, 1] - 273.15
    t_c = t_pix - GRADIENTE * (alt - dem[i, j])
    v = np.hypot(Y[:, i, j, 2], Y[:, i, j, 3])
    filas.append(dict(nombre=nombre, lat=la, lon=lo, alt=alt, alt_pix=float(dem[i, j]), i=i, j=j,
                      t=t_c, v=v, hr=Y[:, i, j, 0], sens=sensacion(t_c, v)))
cima = max(filas, key=lambda f: f["alt"])

extras = None
if en_vivo:
    try:
        extras = extras_open_meteo(cima["lat"], cima["lon"], tuple(times))
    except Exception:  # noqa: BLE001
        st.sidebar.warning("No se pudo obtener lluvia y nubosidad de Open-Meteo; la ventana usa solo el modelo.")

# clasificación hora por hora: manda el peor punto de la ruta
sens_min = np.min([f["sens"] for f in filas], 0)
v_max = np.max([f["v"] for f in filas], 0)
estado = np.full(len(times), "Bueno", dtype=object)
estado[(sens_min < SENS_REG) | (v_max >= U_MEDIO)] = "Regular"
estado[(sens_min < SENS_MALO) | (v_max >= U_ALTO)] = "Malo"
motivo = [[] for _ in times]
for k in range(len(times)):
    if sens_min[k] < SENS_REG:
        motivo[k].append(f"frío (sensación {sens_min[k]:.0f} °C)")
    if v_max[k] >= U_MEDIO:
        motivo[k].append(f"viento {v_max[k]:.1f} m/s")
if extras is not None:
    agua = (extras["lluvia"].fillna(0) + extras["nieve"].fillna(0) * 10).values   # nieve cm -> ~mm de agua
    estado[(agua >= 0.2) & (estado == "Bueno")] = "Regular"
    estado[agua >= LLUVIA_MALA] = "Malo"
    for k in np.where(agua >= 0.2)[0]:
        motivo[k].append(f"precipitación {agua[k]:.1f} mm/h")
motivo = [", ".join(m) if m else "sin alertas" for m in motivo]


def mejor_ventana(est, aceptables=("Bueno",)):
    mejor, ini = (0, None, None), None
    for k, e in enumerate(list(est) + ["Fin"]):
        if e in aceptables and ini is None:
            ini = k
        elif e not in aceptables and ini is not None:
            if k - ini > mejor[0]:
                mejor = (k - ini, ini, k - 1)
            ini = None
    return mejor


# ------------------------------------------------------------------ encabezado
st.title(f"{ruta}")
st.caption(f"{etiq[0]} a {etiq[-1]} (hora de Lima) · modelo MISOR a 3 km ({len(modelo.redes)} redes + modelo lineal)"
           + (" · lluvia y nubosidad: Open-Meteo" if extras is not None else ""))
dur, a, b = mejor_ventana(estado)
tipo = "buena"
if not dur:
    dur, a, b = mejor_ventana(estado, ("Bueno", "Regular"))
    tipo = "regular"
c1, c2, c3, c4 = st.columns(4)
c1.metric("Mejor ventana" + (" (regular)" if tipo == "regular" and dur else ""), f"{dur} h" if dur else "Ninguna",
          help="Horas seguidas sin condiciones malas en ningún punto de la ruta")
c2.metric(f"Desde ({DIAS[horas[a].weekday()]} {horas[a].strftime('%d/%m')})" if dur else "Desde",
          horas[a].strftime("%H:%M") if dur else "—")
c3.metric(f"Mínima en {cima['nombre']}", f"{cima['t'].min():.0f} °C",
          help=f"Corregida a {cima['alt']} m (el píxel de 3 km está a {cima['alt_pix']:.0f} m)")
c4.metric(f"Sensación mínima en {cima['nombre']}", f"{cima['sens'].min():.0f} °C")
if dur:
    fin = horas[b] + timedelta(hours=1)
    texto = (f"**Mejor ventana {tipo}:** del {fmt(horas[a], True)} al {fmt(fin, True)} (hora de Lima)")
    if tipo == "buena":
        st.success(texto + ": sin viento fuerte ni frío extremo en ningún punto de la ruta.")
    else:
        st.warning(texto + ": no hay horas buenas en toda la ruta; esta es la mejor ventana sin condiciones malas.")
else:
    st.error("Todo el periodo tiene condiciones malas en algún punto de la ruta.")

tab1, tab2, tab3 = st.tabs(["Ventana de buen tiempo", "Perfil de la ruta", "Mapa"])

with tab1:
    df = pd.DataFrame({"hora": horas, "estado": [f"{e}: {m}" for e, m in zip(estado, motivo)], "cod": estado})
    df["dia"] = [f"{DIAS[h.weekday()]} {h.strftime('%d/%m')}" for h in df.hora]
    df["h"] = df.hora.dt.hour
    codigo = {"Bueno": 0, "Regular": 1, "Malo": 2}
    orden = sorted(df.dia.unique(), key=lambda d: df[df.dia == d].hora.min())
    piv = df.pivot_table(index="dia", columns="h", values="estado", aggfunc="first").reindex(orden)
    pcod = df.pivot_table(index="dia", columns="h", values="cod", aggfunc="first").reindex(orden)
    z = pcod.apply(lambda c: c.map(codigo)).values.astype(float)
    fig = go.Figure(go.Heatmap(z=z, x=[f"{h:02d}h" for h in piv.columns], y=list(piv.index), zmin=0, zmax=2,
                               colorscale=[[0, COLORES["Bueno"]], [0.5, COLORES["Regular"]], [1, COLORES["Malo"]]],
                               showscale=False, xgap=2, ygap=2, text=piv.values,
                               hovertemplate="%{y} %{x}: %{text}<extra></extra>"))
    fig.update_layout(height=90 + 45 * len(piv), margin=dict(l=10, r=10, t=10, b=10), yaxis_autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Verde: bueno · amarillo: regular · rojo: malo. Cada hora toma el peor punto de la ruta. "
               "Umbrales provisionales, ajustables en la barra lateral.")
    k = int(np.argmin(sens_min))
    st.markdown(f"**Hora más dura:** {etiq[k]}: sensación de {sens_min[k]:.0f} °C y viento de hasta {v_max[k]:.1f} m/s.")

with tab2:
    k = st.select_slider("Hora (Lima)", options=list(range(len(times))), format_func=lambda i: etiq[i],
                         value=a if dur else 0, key=f"hperfil_{ruta}")
    tabla = pd.DataFrame([{
        "Punto": f["nombre"], "Altitud (m)": f["alt"], "Temp. (°C)": round(float(f["t"][k]), 1),
        "Sensación (°C)": round(float(f["sens"][k]), 1), "Viento": str(nivel_viento(f["v"][k])),
        "Humedad (%)": int(f["hr"][k]), "Mínima del periodo (°C)": round(float(f["t"].min()), 1)} for f in filas])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[f["nombre"] for f in filas], y=[f["alt"] for f in filas], mode="lines+markers+text",
                             line=dict(color="#7a8a99", width=3),
                             marker=dict(size=18, color=[float(f["sens"][k]) for f in filas], colorscale="RdBu_r",
                                         cmin=-25, cmax=15, colorbar=dict(title="Sensación °C"), line=dict(width=1)),
                             text=[f"{f['sens'][k]:.0f}°" for f in filas], textposition="top center",
                             hovertemplate="%{x}<br>%{y} m<extra></extra>"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Altitud (m)",
                      title=f"Perfil · {etiq[k]}")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(tabla, hide_index=True, width="stretch")
    st.caption("La temperatura de cada punto se corrige de la altitud del píxel de 3 km a la altitud real "
               f"(−{GRADIENTE * 1000:.1f} °C por cada 1 000 m). El viento del modelo es cerca del suelo y a escala de 3 km: "
               "en crestas y cumbres suele ser más fuerte, por eso se muestra como nivel.")
    if extras is not None:
        st.markdown(f"**En la cumbre ({cima['nombre']}), según Open-Meteo:** lluvia {extras['lluvia'].iloc[k]:.1f} mm/h · "
                    f"nevada {extras['nieve'].iloc[k]:.1f} cm/h · nubosidad {extras['nubes'].iloc[k]:.0f} %")

with tab3:
    k = st.select_slider("Hora del mapa (Lima)", options=list(range(len(times))), format_func=lambda i: etiq[i],
                         value=a if dur else 0, key=f"hmapa_{ruta}")
    T_c = Y[k, ..., 1] - 273.15
    i0, i1 = max(min(f["i"] for f in filas) - 6, 0), min(max(f["i"] for f in filas) + 7, len(lat))
    j0, j1 = max(min(f["j"] for f in filas) - 6, 0), min(max(f["j"] for f in filas) + 7, len(lon))
    fig = go.Figure(go.Heatmap(z=T_c[i0:i1, j0:j1], x=lon[j0:j1], y=lat[i0:i1], colorscale="RdBu_r",
                               colorbar=dict(title="°C"), customdata=dem[i0:i1, j0:j1],
                               hovertemplate="%{z:.1f} °C · píxel a %{customdata:.0f} m<extra></extra>"))
    fig.add_trace(go.Contour(z=dem[i0:i1, j0:j1], x=lon[j0:j1], y=lat[i0:i1], showscale=False, hoverinfo="skip",
                             contours=dict(start=3000, end=6500, size=500, coloring="none"),
                             line=dict(color="rgba(40,40,40,0.35)", width=1)))
    fig.add_trace(go.Scatter(x=[f["lon"] for f in filas], y=[f["lat"] for f in filas], mode="lines+markers+text",
                             line=dict(color="black", width=2), marker=dict(size=9, color="black"),
                             text=[f["nombre"] for f in filas], textposition="middle right", hoverinfo="skip"))
    fig.update_layout(height=600, margin=dict(l=10, r=10, t=30, b=10), showlegend=False,
                      title=f"Temperatura a 3 km · {etiq[k]}")
    fig.update_yaxes(scaleanchor="x", scaleratio=1, range=[lat[i0], lat[i1 - 1]], constrain="domain")
    fig.update_xaxes(range=[lon[j0], lon[j1 - 1]], constrain="domain")
    st.plotly_chart(fig, width="stretch")

st.caption("Prototipo del equipo MISOR · Hackathon IA PUCP 2026. Núcleo: el mismo modelo de nuestra submission en Kaggle. "
           "Herramienta de apoyo: no reemplaza el criterio de un guía certificado.")
