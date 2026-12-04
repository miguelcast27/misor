"""
MISOR · app unificada: pronóstico a 3 km para la Cordillera Blanca.

    GFS (Open-Meteo, ~27 km)  ->  modelo MISOR (14 redes + ridge, el mismo de Kaggle)  ->  dos modos:
      🌾 Agricultura: mapas por hora, alerta de heladas, pronóstico por localidad.
      🏔️ Montaña:     ventana de buen tiempo, perfil de ruta, condiciones actuales.

Correr (desde la raíz del repo):
    pip install -r app/requirements.txt
    streamlit run app/app_misor.py

Variables de entorno: MISOR_DEMO (1 = modo demo por defecto), MISOR_CACHE_HOURS (1),
MISOR_FORECAST_HOURS (48).
"""
import os
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP)
from gfs_forecast import get_gfs_forecast  # noqa: E402
from modelo_misor import ModeloMISOR  # noqa: E402
import utils as U  # noqa: E402

st.set_page_config(page_title="MISOR · Clima a 3 km", page_icon="🏔️", layout="wide")

# ------------------------------------------------------------------ estilo
st.markdown(f"""
<style>
  h1, h2, h3 {{ font-family: Inter, system-ui, sans-serif; color: {U.COLORES['primario']}; letter-spacing: -0.01em; }}
  [data-testid="stSidebar"] {{ background: linear-gradient(180deg, #EAF4FB 0%, {U.COLORES['fondo']} 60%); }}
  [data-testid="stMetricValue"] {{ color: {U.COLORES['primario']}; }}
  .misor-logo {{ display:flex; align-items:center; gap:.6rem; margin-bottom:.25rem; }}
  .misor-logo b {{ font: 800 1.5rem Inter, system-ui, sans-serif; color:{U.COLORES['primario']}; letter-spacing:.04em; }}
  .misor-pill {{ display:inline-block; padding:.1rem .55rem; border-radius:999px; font-size:.75rem;
                 background:#E0F2FE; color:{U.COLORES['primario']}; margin-right:.3rem; }}
  .misor-footer {{ text-align:center; color:#64748B; font-size:.85rem; margin-top:2rem;
                   padding-top:1rem; border-top:1px solid #E2E8F0; }}
</style>""", unsafe_allow_html=True)

LOGO = """<svg width="36" height="36" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<rect width="64" height="64" rx="14" fill="#1E3A5F"/><path d="M8 50 L24 24 L32 36 L40 20 L56 50 Z" fill="#F8FAFC"/>
<path d="M36 26.5 L40 20 L44 26.5 L41.5 25 L40 27 L38.5 25 Z" fill="#38BDF8"/>
<circle cx="47" cy="15" r="5" fill="#38BDF8"/></svg>"""


# ------------------------------------------------------------------ datos y modelo (cacheados)
@st.cache_resource(show_spinner="Cargando el modelo MISOR (14 redes)…")
def cargar_modelo():
    return ModeloMISOR()


@st.cache_data(ttl=int(U.CACHE_HOURS * 3600), show_spinner="Descargando el pronóstico GFS de Open-Meteo…")
def gfs_actual(horas):
    ruta = os.path.join(APP, f"gfs_cache_{horas}h.npz")
    X, t = get_gfs_forecast(forecast_hours=horas, cache_path=ruta, cache_max_age_h=U.CACHE_HOURS)
    actualizado = os.path.getmtime(ruta) if os.path.exists(ruta) else time.time()
    return X, t, actualizado


@st.cache_data(show_spinner="Cargando datos de demostración…")
def gfs_demo(dia, dias):
    X, t = U.cargar_demo(dia, dias)
    return X, t, os.path.getmtime(U.DEMO_PATH)


@st.cache_data(show_spinner="Corriendo el modelo a 3 km…")
def correr(_modelo, X, times):
    return _modelo.predecir(X, times, suavizar_00utc=True)


@st.cache_data(ttl=3600, show_spinner="Consultando lluvia, nevada y nubosidad (Open-Meteo)…")
def extras(lat, lon, times):
    return U.extras_open_meteo(lat, lon, list(times))


# ------------------------------------------------------------------ barra lateral
sb = st.sidebar
sb.markdown(f'<div class="misor-logo">{LOGO}<b>MISOR</b></div>', unsafe_allow_html=True)
sb.caption("Clima a 3 km para la Cordillera Blanca, a partir del GFS global (~27 km).")
modo = sb.radio("Modo", ["🌾 Agricultura", "🏔️ Montaña"], horizontal=True)
agro = modo.startswith("🌾")

demo = False
if U.hay_demo():
    demo = sb.toggle("Modo demostración (julio 2024)", value=U.DEMO_DEFAULT,
                     help="Usa la data de Kaggle en data/test.npz en vez de Open-Meteo. Útil sin internet.")
if demo:
    dia = sb.date_input("Día de inicio", value=datetime(2024, 7, 14),
                        min_value=datetime(2024, 7, 2), max_value=datetime(2024, 8, 1))
    n_dias = sb.select_slider("Días", options=[1, 2, 3], value=2 if agro else 3)
else:
    opciones_h = sorted({24, 48, 72, U.FORECAST_HOURS})
    horizonte = sb.select_slider("Horizonte de pronóstico", options=opciones_h, value=U.FORECAST_HOURS,
                                 format_func=lambda h: f"{h} h")

estado_datos = sb.container()

if agro:
    sb.subheader("Heladas")
    umbral = sb.slider("Umbral de helada (°C)", -5.0, 3.0, 0.0, 0.5,
                       help="Se marca helada donde la temperatura mínima del periodo es menor o igual al umbral.")
else:
    sb.subheader("Ruta")
    ruta = sb.selectbox("Ruta de montaña", U.RUTAS)
    exp = sb.expander("Umbrales de condiciones")
    WC_MALO = exp.slider("Sensación 'mala' por debajo de (°C)", -35, -5, -15)
    WC_REG = exp.slider("Sensación 'regular' por debajo de (°C)", -25, 5, -5)
    V_REG = exp.slider("Viento 'regular' desde (km/h)", 10, 80, 40, 5)
    V_MALO = exp.slider("Viento 'malo' desde (km/h)", 20, 120, 60, 5)
    PP_MALA = exp.slider("Precipitación 'mala' desde (mm/h)", 0.2, 5.0, 1.0, 0.1)

# ------------------------------------------------------------------ pronóstico
try:
    modelo = cargar_modelo()
except FileNotFoundError as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

try:
    X, times, actualizado = gfs_demo(dia, n_dias) if demo else gfs_actual(horizonte)
except Exception as e:  # noqa: BLE001
    st.error(f"No se pudo obtener el pronóstico GFS: {e}")
    if U.hay_demo():
        st.info("Activa el **modo demostración** en la barra lateral para usar la data de julio 2024.")
    st.stop()
if len(X) == 0:
    st.warning("No hay datos para ese periodo.")
    st.stop()

Y = correr(modelo, X, times)                                  # (H, 70, 35, 4), fila 0 = sur
C = U.campos(Y)
lat, lon, dem = modelo.wrf_lats, modelo.wrf_lons, modelo.dem
horas = [U.a_lima(t) for t in times]
etiq = [U.etiqueta(h) for h in horas]

with estado_datos:
    st.markdown("**Estado de los datos**")
    fuente_txt = "Demostración (Kaggle, julio 2024)" if demo else "GFS en vivo · Open-Meteo"
    st.caption(f"{fuente_txt}  \n"
               f"Actualizado: {(datetime.utcfromtimestamp(actualizado) - timedelta(hours=5)).strftime('%d/%m %H:%M')}  \n"
               f"{len(times)} horas · {etiq[0]} → {etiq[-1]} (Lima)")
    if not demo and st.button("↻ Forzar actualización", help="Vuelve a descargar el GFS"):
        p = os.path.join(APP, f"gfs_cache_{horizonte}h.npz")
        if os.path.exists(p):
            os.remove(p)
        gfs_actual.clear()
        st.rerun()


# ------------------------------------------------------------------ helpers de gráficos
def mapa(z, titulo, escala, unidades, zmin=None, zmax=None, marcas=None, sub=None, alto=560):
    """Heatmap con contornos del DEM. y = latitud ascendente, así la fila 0 (sur) queda abajo: norte arriba."""
    i0, i1, j0, j1 = sub or (0, len(lat), 0, len(lon))
    la, lo, dm = lat[i0:i1], lon[j0:j1], dem[i0:i1, j0:j1]
    fig = go.Figure(go.Heatmap(
        z=z[i0:i1, j0:j1], x=lo, y=la, colorscale=escala, zmin=zmin, zmax=zmax,
        colorbar=dict(title=unidades, thickness=12), customdata=dm,
        hovertemplate="lat %{y:.2f}, lon %{x:.2f}<br>%{z:.1f} " + unidades
                      + "<br>altura %{customdata:.0f} m<extra></extra>"))
    fig.add_trace(go.Contour(z=dm, x=lo, y=la, showscale=False, hoverinfo="skip",
                             contours=dict(start=1000, end=6500, size=500 if sub else 1000, coloring="none"),
                             line=dict(color="rgba(30,41,59,0.35)", width=1)))
    if marcas:
        fig.add_trace(go.Scatter(x=[m[2] for m in marcas], y=[m[1] for m in marcas], mode="markers+text",
                                 text=[m[0] for m in marcas], textposition="top center",
                                 textfont=dict(size=10, color=U.COLORES["texto"]), hoverinfo="skip",
                                 marker=dict(symbol="x", size=9, color=U.COLORES["texto"])))
    fig.update_layout(title=titulo, height=alto, margin=dict(l=10, r=10, t=40, b=10), showlegend=False,
                      paper_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="Latitud", range=[la.min(), la.max()], constrain="domain")
    fig.update_xaxes(title="Longitud", range=[lo.min(), lo.max()], constrain="domain")
    return fig


def linea(titulo, alto=300):
    f = go.Figure()
    f.update_layout(title=titulo, height=alto, margin=dict(l=10, r=10, t=70 if titulo else 40, b=10),
                    hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, xanchor="left"))
    return f


MARCAS_LOC = [(n, la_, lo_) for n, (la_, lo_, _) in U.LOCALIDADES.items()]


# ================================================================== MODO AGRICULTURA
def modo_agricultura():
    T = C["T"]
    tmin, hmin = T.min(0), T.argmin(0)
    helada = tmin <= umbral

    st.title("🌾 Clima a 3 km para el agro")
    st.caption(f"{etiq[0]} a {etiq[-1]} (hora de Lima) · {len(times)} horas · "
               f"modelo MISOR ({len(modelo.redes)} redes + modelo lineal)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mínima en la región", f"{tmin.min():.1f} °C")
    c2.metric("Territorio con helada", f"{100 * helada.mean():.0f} %", help=f"Mínima ≤ {umbral:.1f} °C")
    ih, jh = U.indice_cercano(lat, lon, *U.LOCALIDADES["Huaraz"][:2])
    c3.metric("Mínima en Huaraz", f"{tmin[ih, jh]:.1f} °C")
    loc_helada = [n for n, (la_, lo_, _) in U.LOCALIDADES.items()
                  if tmin[U.indice_cercano(lat, lon, la_, lo_)] <= umbral]
    c4.metric("Localidades con helada", f"{len(loc_helada)} de {len(U.LOCALIDADES)}")

    tab1, tab2, tab3 = st.tabs(["🗺️ Mapa por hora", "❄️ Alerta de heladas", "📍 Pronóstico en un punto"])

    with tab1:
        a, b = st.columns([1, 3])
        var = a.radio("Variable", ["Temperatura", "Humedad", "Viento"])
        lado = a.toggle("GFS vs MISOR", value=True, help="Compara lado a lado el GFS global (~27 km) con MISOR (3 km)")
        k = b.select_slider("Hora (Lima)", options=list(range(len(times))), format_func=lambda i: etiq[i],
                            key="agro_hora")
        Z, esc, uni = {"Temperatura": (T, "RdBu_r", "°C"), "Humedad": (C["RH"], "Blues", "%"),
                       "Viento": (C["VEL"], "Viridis", "km/h")}[var]
        zmin, zmax = float(np.percentile(Z, 1)), float(np.percentile(Z, 99))
        if lado:
            G = U.gfs_a_wrf(X[k], lat, lon)
            Gz = {"Temperatura": U.k_a_c(G[..., 1]), "Humedad": G[..., 0],
                  "Viento": U.ms_a_kmh(np.hypot(G[..., 2], G[..., 3]))}[var]
            l, r = st.columns(2)
            l.plotly_chart(mapa(Gz, "GFS global (~27 km)", esc, uni, zmin, zmax, MARCAS_LOC), width="stretch")
            r.plotly_chart(mapa(Z[k], "MISOR (3 km)", esc, uni, zmin, zmax, MARCAS_LOC), width="stretch")
            st.caption("El GFS no distingue valles de cumbres; MISOR sí, porque aprende del relieve. "
                       "Las líneas grises son curvas de nivel cada 1000 m.")
        else:
            st.plotly_chart(mapa(Z[k], f"{var} · {etiq[k]}", esc, uni, zmin, zmax, MARCAS_LOC, alto=680),
                            width="stretch")
        if var == "Viento":
            st.info("El viento es la variable menos precisa del modelo: úsalo como referencia de nivel "
                    "(bajo / medio / alto), no como cifra exacta.")

    with tab2:
        l, r = st.columns([3, 2])
        fig = mapa(tmin, f"Temperatura mínima del periodo · helada ≤ {umbral:.1f} °C (borde rojo)", "RdBu_r", "°C",
                   float(np.percentile(tmin, 1)), float(np.percentile(tmin, 99)), MARCAS_LOC, alto=640)
        if helada.any() and not helada.all():
            fig.add_trace(go.Contour(z=helada.astype(float), x=lon, y=lat, showscale=False, hoverinfo="skip",
                                     contours=dict(start=0.5, end=0.5, coloring="none"),
                                     line=dict(color=U.COLORES["alerta"], width=2.5)))
        l.plotly_chart(fig, width="stretch")
        with r:
            st.subheader("Por localidad")
            filas = []
            for nombre, (la_, lo_, nota) in U.LOCALIDADES.items():
                i, j = U.indice_cercano(lat, lon, la_, lo_)
                filas.append({"Lugar": nombre, "Altura (m)": int(dem[i, j]),
                              "T mín (°C)": round(float(tmin[i, j]), 1),
                              "Hora de la mínima": etiq[hmin[i, j]],
                              "Helada": "❄️ Sí" if tmin[i, j] <= umbral else "No"})
            df = pd.DataFrame(filas).sort_values("T mín (°C)")
            st.dataframe(df, hide_index=True, width="stretch")
            if helada.any():
                hora_tipica = pd.Series([horas[h].strftime("%H:00") for h in hmin[helada]]).mode()[0]
                st.error(f"**Alerta de helada** en el {100 * helada.mean():.0f} % de la región, sobre todo por "
                         f"encima de {np.percentile(dem[helada], 10):.0f} m. Hora más fría típica: "
                         f"**{hora_tipica}** (Lima).")
                if loc_helada:
                    st.markdown("Localidades afectadas: " + ", ".join(f"**{n}**" for n in loc_helada))
                st.caption("Recomendación: cubrir cultivos sensibles y proteger animales antes de la madrugada.")
            else:
                st.success("No se esperan heladas con este umbral en el periodo.")
            st.download_button("⬇️ Descargar tabla (CSV)", df.to_csv(index=False).encode("utf-8"),
                               "misor_heladas.csv", "text/csv")

    with tab3:
        a, b = st.columns([1, 3])
        lugar = a.selectbox("Localidad", list(U.LOCALIDADES) + ["Coordenadas propias"])
        if lugar == "Coordenadas propias":
            plat = a.number_input("Latitud", float(lat.min()), float(lat.max()), -9.53, 0.01, format="%.3f")
            plon = a.number_input("Longitud", float(lon.min()), float(lon.max()), -77.53, 0.01, format="%.3f")
        else:
            plat, plon, nota = U.LOCALIDADES[lugar]
            a.caption(nota)
        alt_pix = float(U.bilineal_punto(dem, lat, lon, plat, plon))
        Tp = U.bilineal_punto(T, lat, lon, plat, plon)
        RHp = U.bilineal_punto(C["RH"], lat, lon, plat, plon)
        Vp = U.bilineal_punto(C["VEL"], lat, lon, plat, plon)
        G = U.gfs_a_wrf(X, lat, lon)
        Tg = U.k_a_c(U.bilineal_punto(G[..., 1], lat, lon, plat, plon))
        a.metric("Altura del terreno (3 km)", f"{alt_pix:.0f} m")
        a.metric("Mínima", f"{Tp.min():.1f} °C", help=f"{etiq[int(Tp.argmin())]}")
        a.metric("Máxima", f"{Tp.max():.1f} °C", help=f"{etiq[int(Tp.argmax())]}")
        with b:
            st.subheader(f"{lugar if lugar != 'Coordenadas propias' else 'Punto elegido'} · "
                         f"{plat:.3f}, {plon:.3f}")
            f1 = linea("Temperatura (°C)", 320)
            f1.add_trace(go.Scatter(x=horas, y=Tp, name="MISOR (3 km)",
                                    line=dict(width=3, color=U.COLORES["primario"])))
            f1.add_trace(go.Scatter(x=horas, y=Tg, name="GFS (~27 km)",
                                    line=dict(dash="dot", color=U.COLORES["acento"])))
            f1.add_hline(y=umbral, line=dict(color=U.COLORES["alerta"], dash="dash"),
                         annotation_text="umbral de helada")
            st.plotly_chart(f1, width="stretch")
            x1, x2 = st.columns(2)
            f2 = linea("Humedad relativa (%)", 260)
            f2.add_trace(go.Scatter(x=horas, y=RHp, line=dict(color="#2B7BBA"), name="HR"))
            f2.update_yaxes(range=[0, 100])
            x1.plotly_chart(f2, width="stretch")
            f3 = linea("Viento (km/h)", 260)
            f3.add_trace(go.Scatter(x=horas, y=Vp, line=dict(color="#4D9A6A"), name="Viento"))
            x2.plotly_chart(f3, width="stretch")
        tabla = pd.DataFrame({"Hora (Lima)": etiq, "T (°C)": np.round(Tp, 1), "T GFS (°C)": np.round(Tg, 1),
                              "HR (%)": np.round(RHp).astype(int), "Viento (km/h)": np.round(Vp, 1),
                              "Nivel de viento": U.nivel_viento(Vp)})
        with st.expander("Ver tabla hora por hora"):
            st.dataframe(tabla, hide_index=True, width="stretch")


# ================================================================== MODO MONTAÑA
def modo_montana():
    puntos = U.puntos_ruta(ruta)
    filas = []
    for nombre, la_, lo_, alt in puntos:
        i, j = U.indice_cercano(lat, lon, la_, lo_)
        alt_dem = float(U.bilineal_punto(dem, lat, lon, la_, lo_))
        t_mod = U.bilineal_punto(C["T"], lat, lon, la_, lo_)
        t_c = U.corregir_altitud(t_mod, alt, alt_dem)
        v = U.bilineal_punto(C["VEL"], lat, lon, la_, lo_)
        filas.append(dict(nombre=nombre, lat=la_, lon=lo_, alt=alt, alt_dem=alt_dem, i=i, j=j, t=t_c, v=v,
                          hr=U.bilineal_punto(C["RH"], lat, lon, la_, lo_), wc=U.sensacion_termica(t_c, v)))
    cima = max(filas, key=lambda f: f["alt"])

    ex = None
    if not demo:
        try:
            ex = extras(cima["lat"], cima["lon"], tuple(times))
        except Exception:  # noqa: BLE001
            st.sidebar.warning("No se pudo obtener precipitación y nubosidad; la ventana usa solo el modelo.")

    # Cada hora: manda el peor punto de la ruta
    wc_min = np.min([f["wc"] for f in filas], 0)
    v_max = np.max([f["v"] for f in filas], 0)
    estado = U.clasificar(wc_min, v_max, WC_MALO, WC_REG, V_MALO, V_REG)
    motivo = [[] for _ in times]
    for k in range(len(times)):
        if wc_min[k] < WC_REG:
            motivo[k].append(f"frío (sensación {wc_min[k]:.0f} °C)")
        if v_max[k] > V_REG:
            motivo[k].append(f"viento {v_max[k]:.0f} km/h")
    if ex is not None:
        agua = (ex["lluvia"].fillna(0) + ex["nieve"].fillna(0) * 10).values     # nieve cm -> ~mm de agua
        estado[(agua >= 0.2) & (estado == "Bueno")] = "Regular"
        estado[agua >= PP_MALA] = "Malo"
        for k in np.where(agua >= 0.2)[0]:
            motivo[k].append(f"precipitación {agua[k]:.1f} mm/h")
    motivo = [", ".join(m) if m else "sin alertas" for m in motivo]

    st.title(f"🏔️ {ruta}")
    st.caption(f"{etiq[0]} a {etiq[-1]} (hora de Lima) · {len(puntos)} niveles de "
               f"{puntos[0][3]} a {puntos[-1][3]} m · modelo MISOR a 3 km"
               + (" · precipitación y nubosidad: Open-Meteo" if ex is not None else ""))

    dur, a, b = U.mejor_ventana(estado)
    tipo = "buena"
    if not dur:
        dur, a, b = U.mejor_ventana(estado, ("Bueno", "Regular"))
        tipo = "regular"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mejor ventana" + (" (regular)" if tipo == "regular" and dur else ""),
              f"{dur} h" if dur else "Ninguna", help="Horas seguidas sin condiciones malas en ningún nivel de la ruta")
    c2.metric(f"Inicio ({U.DIAS[horas[a].weekday()]} {horas[a].strftime('%d/%m')})" if dur else "Inicio",
              horas[a].strftime("%H:%M") if dur else "—")
    c3.metric(f"Mínima en cumbre ({cima['alt']} m)", f"{cima['t'].min():.0f} °C",
              help=f"Corregida desde el píxel de 3 km a {cima['alt_dem']:.0f} m")
    c4.metric("Sensación mínima en cumbre", f"{cima['wc'].min():.0f} °C")
    if dur:
        fin = horas[b] + timedelta(hours=1)
        txt = f"**Recomendación:** mejor ventana {tipo} del {U.etiqueta(horas[a], True)} al {U.etiqueta(fin, True)} (Lima)"
        (st.success if tipo == "buena" else st.warning)(
            txt + (": sin viento fuerte ni frío extremo en ningún nivel de la ruta." if tipo == "buena"
                   else ": no hay horas buenas; es el tramo más largo sin condiciones malas."))
    else:
        st.error("Todo el periodo tiene condiciones malas en algún nivel de la ruta. No se recomienda salir.")

    tab1, tab2, tab3 = st.tabs(["🟢 Ventana de buen tiempo", "📈 Perfil de ruta", "🗺️ Condiciones actuales"])

    with tab1:
        df = pd.DataFrame({"hora": horas, "txt": [f"{e}: {m}" for e, m in zip(estado, motivo)], "cod": estado})
        df["dia"] = [f"{U.DIAS[h.weekday()]} {h.strftime('%d/%m')}" for h in df.hora]
        df["h"] = df.hora.dt.hour
        orden = sorted(df.dia.unique(), key=lambda d: df[df.dia == d].hora.min())
        piv = df.pivot_table(index="dia", columns="h", values="txt", aggfunc="first").reindex(orden)
        pcod = df.pivot_table(index="dia", columns="h", values="cod", aggfunc="first").reindex(orden)
        z = pcod.apply(lambda c: c.map({"Bueno": 0, "Regular": 1, "Malo": 2})).values.astype(float)
        fig = go.Figure(go.Heatmap(
            z=z, x=[f"{h:02d}h" for h in piv.columns], y=list(piv.index), zmin=0, zmax=2, showscale=False,
            colorscale=[[0, U.COLOR_ESTADO["Bueno"]], [0.5, U.COLOR_ESTADO["Regular"]], [1, U.COLOR_ESTADO["Malo"]]],
            xgap=2, ygap=2, text=piv.values, hovertemplate="%{y} %{x}<br>%{text}<extra></extra>"))
        fig.update_layout(height=100 + 48 * len(piv), margin=dict(l=10, r=10, t=10, b=10),
                          yaxis_autorange="reversed", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
        st.caption("🟢 Bueno · 🟡 Regular · 🔴 Malo. Pasa el cursor para ver el motivo. Cada hora toma el peor nivel "
                   f"de la ruta. Malo: sensación < {WC_MALO} °C o viento > {V_MALO} km/h; "
                   f"Regular: sensación < {WC_REG} °C o viento > {V_REG} km/h.")
        k = int(np.argmin(wc_min))
        st.markdown(f"**Hora más dura:** {etiq[k]} · sensación de {wc_min[k]:.0f} °C y viento de hasta "
                    f"{v_max[k]:.0f} km/h ({U.nivel_viento(v_max[k])}).")
        resumen = pd.Series(estado).value_counts().reindex(["Bueno", "Regular", "Malo"]).fillna(0).astype(int)
        st.markdown(" · ".join(f"**{n}:** {c} h" for n, c in resumen.items()))

    with tab2:
        k = st.select_slider("Hora (Lima)", options=list(range(len(times))), format_func=lambda i: etiq[i],
                             value=a if dur else 0, key=f"perfil_{ruta}")
        alts = [f["alt"] for f in filas]
        l, r = st.columns(2)
        f1 = linea(f"Temperatura vs altitud · {etiq[k]}", 380)
        f1.add_trace(go.Scatter(x=[f["t"][k] for f in filas], y=alts, mode="lines+markers", name="Temperatura",
                                line=dict(color=U.COLORES["primario"], width=3), marker=dict(size=9)))
        f1.add_trace(go.Scatter(x=[f["wc"][k] for f in filas], y=alts, mode="lines+markers", name="Sensación térmica",
                                line=dict(color=U.COLORES["acento"], width=3, dash="dot"), marker=dict(size=9)))
        f1.add_vline(x=0, line=dict(color="#94A3B8", dash="dash"))
        f1.update_layout(hovermode="y unified")
        f1.update_xaxes(title="°C")
        f1.update_yaxes(title="Altitud (m)")
        l.plotly_chart(f1, width="stretch")
        f2 = linea(f"Viento por nivel · {etiq[k]}", 380)
        vk = [float(f["v"][k]) for f in filas]
        f2.add_trace(go.Bar(x=vk, y=[f"{al} m" for al in alts], orientation="h", name="Viento",
                            marker_color=[U.COLOR_ESTADO["Malo"] if v > V_MALO else
                                          U.COLOR_ESTADO["Regular"] if v > V_REG else "#64748B" for v in vk],
                            text=[str(n) for n in U.nivel_viento(vk)], textposition="auto"))
        f2.update_xaxes(title="km/h")
        f2.update_layout(hovermode="closest")
        r.plotly_chart(f2, width="stretch")
        tabla = pd.DataFrame([{
            "Nivel": f["nombre"], "Altitud (m)": f["alt"], "Píxel 3 km (m)": int(f["alt_dem"]),
            "Temp. corregida (°C)": round(float(f["t"][k]), 1), "Sensación (°C)": round(float(f["wc"][k]), 1),
            "Viento": str(U.nivel_viento(f["v"][k])), "Humedad (%)": int(f["hr"][k]),
            "Mínima del periodo (°C)": round(float(f["t"].min()), 1)} for f in filas])
        st.dataframe(tabla, hide_index=True, width="stretch")
        st.caption("Temperatura corregida de la altura del píxel de 3 km a la altitud real del nivel "
                   "(−6.5 °C por cada 1000 m). El viento del modelo es cerca del suelo y a escala de 3 km: "
                   "en crestas y cumbres suele ser más fuerte, por eso se muestra como nivel.")

    with tab3:
        k = st.select_slider("Hora del mapa (Lima)", options=list(range(len(times))), format_func=lambda i: etiq[i],
                             value=a if dur else 0, key=f"mapa_{ruta}")
        l, r = st.columns([3, 2])
        i0, i1 = max(min(f["i"] for f in filas) - 7, 0), min(max(f["i"] for f in filas) + 8, len(lat))
        j0, j1 = max(min(f["j"] for f in filas) - 7, 0), min(max(f["j"] for f in filas) + 8, len(lon))
        fig = mapa(C["T"][k], f"Temperatura a 3 km · {etiq[k]}", "RdBu_r", "°C", sub=(i0, i1, j0, j1), alto=600)
        fig.add_trace(go.Scatter(x=[f["lon"] for f in filas], y=[f["lat"] for f in filas], mode="lines+markers",
                                 line=dict(color=U.COLORES["texto"], width=3),
                                 marker=dict(size=10, color=[U.COLOR_ESTADO[e] for e in
                                                             U.clasificar([f["wc"][k] for f in filas],
                                                                          [f["v"][k] for f in filas],
                                                                          WC_MALO, WC_REG, V_MALO, V_REG)],
                                             line=dict(width=1.5, color="white")),
                                 text=[f"{f['nombre']}<br>{f['t'][k]:.0f} °C · sensación {f['wc'][k]:.0f} °C"
                                       for f in filas], hovertemplate="%{text}<extra></extra>"))
        l.plotly_chart(fig, width="stretch")
        with r:
            st.subheader(f"En la cumbre ({cima['alt']} m)")
            m1, m2 = st.columns(2)
            m1.metric("Temperatura", f"{cima['t'][k]:.0f} °C")
            m2.metric("Sensación", f"{cima['wc'][k]:.0f} °C")
            m1.metric("Viento", str(U.nivel_viento(cima["v"][k])),
                      help=f"{cima['v'][k]:.0f} km/h según el modelo (referencia: el viento es la variable menos precisa)")
            m2.metric("Humedad", f"{cima['hr'][k]:.0f} %")
            if ex is not None:
                st.markdown("**Precipitación, nevada y nubosidad** (Open-Meteo)")
                fx = linea("", 300)
                fx.add_trace(go.Bar(x=horas, y=ex["lluvia"].values, name="Lluvia (mm/h)", marker_color="#2B7BBA"))
                fx.add_trace(go.Bar(x=horas, y=ex["nieve"].values, name="Nevada (cm/h)", marker_color="#94A3B8"))
                fx.add_trace(go.Scatter(x=horas, y=ex["nubes"].values, name="Nubosidad (%)", yaxis="y2",
                                        line=dict(color=U.COLORES["acento"])))
                fx.add_vline(x=horas[k], line=dict(color=U.COLORES["texto"], dash="dot"))
                fx.update_layout(barmode="stack", margin=dict(l=10, r=10, t=50, b=10),
                                 yaxis2=dict(overlaying="y", side="right", range=[0, 100], showgrid=False))
                st.plotly_chart(fx, width="stretch")
                st.caption(f"En la hora elegida: lluvia {np.nan_to_num(ex['lluvia'].iloc[k]):.1f} mm/h · "
                           f"nevada {np.nan_to_num(ex['nieve'].iloc[k]):.1f} cm/h · "
                           f"nubosidad {np.nan_to_num(ex['nubes'].iloc[k]):.0f} %")
            else:
                st.caption("Precipitación y nubosidad solo están disponibles con el pronóstico en vivo.")
    st.caption("Herramienta de apoyo: no reemplaza el criterio de un guía certificado.")


# ------------------------------------------------------------------ render
if agro:
    modo_agricultura()
else:
    modo_montana()

st.markdown(f'<div class="misor-footer">MISOR · Hackathon IA PUCP 2026 · Score Kaggle: {U.SCORE_KAGGLE} · '
            f'<a href="https://github.com/miguelcast27/misor" target="_blank">GitHub</a></div>',
            unsafe_allow_html=True)
