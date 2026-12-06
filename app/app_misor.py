"""
MISOR Andes · pronóstico de montaña a 3 km para guías y andinistas de la Cordillera Blanca.

    GFS (Open-Meteo, ~27 km) -> modelo MISOR (14 redes + ridge, el mismo de Kaggle) -> por ruta:
      · ¿Qué día conviene subir? (semáforo por día en la jornada de cumbre)
      · Pronóstico por altitud: campo base, campos altos y cumbre (corregido por altura)
      · Isoterma de 0 °C calculada con el propio modelo, y confianza del pronóstico (acuerdo del ensamble)
      · Ficha para llevar sin señal y resumen para WhatsApp
    Complemento aparte (no entra al modelo): lluvia, nevada, nubes, tormenta, viento a ~5 600 m, UV y sol (Open-Meteo).

Correr (desde la raíz del repo):
    pip install -r app/requirements.txt
    streamlit run app/app_misor.py

Variables de entorno: MISOR_DEMO (1 = modo demo), MISOR_CACHE_HOURS (1), MISOR_FORECAST_HOURS (120).
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

APP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP)
from gfs_forecast import get_gfs_forecast  # noqa: E402
from modelo_misor import ModeloMISOR  # noqa: E402
import utils as U  # noqa: E402
import andes as A  # noqa: E402
import importlib  # noqa: E402

A = importlib.reload(A)  # Streamlit Cloud no recarga andes.py al actualizar el repo; así siempre usa la versión nueva

HORAS_PRONOSTICO = int(os.environ.get("MISOR_FORECAST_HOURS", "120"))
LIMA = timezone(timedelta(hours=-5))

# Gráficos fijos: en celular, arrastrar mueve la página y no hace zoom. Los tooltips siguen funcionando.
pio.templates["misor_fijo"] = go.layout.Template(layout=dict(
    dragmode=False, xaxis=dict(fixedrange=True), yaxis=dict(fixedrange=True),
    font=dict(family="Inter, system-ui, sans-serif"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF"))
pio.templates.default = "plotly_white+misor_fijo"
HORA_EJE = dict(tickformat="%H:%M", hoverformat="%H:%M")

st.set_page_config(page_title="MISOR Andes · Pronóstico de montaña", page_icon="🏔️", layout="wide",
                   initial_sidebar_state="collapsed")

P_ = U.COLORES["primario"]
st.markdown(f"""
<style>
  .block-container {{ padding-top: 3.2rem; max-width: 1150px; }}
  h1, h2, h3 {{ font-family: Inter, system-ui, sans-serif; color: {P_}; letter-spacing: -0.01em; }}
  .logo {{ display:flex; align-items:center; gap:.6rem; }}
  .logo b {{ font: 800 1.45rem Inter, system-ui, sans-serif; color:{P_}; letter-spacing:.03em; }}
  .logo span {{ color:#64748B; font-size:.92rem; }}
  .hero {{ border-radius:16px; padding:18px 20px; color:#fff; margin:.4rem 0 1rem; box-shadow:0 4px 14px #0002; }}
  .hero .k {{ font-size:.85rem; opacity:.9; text-transform:uppercase; letter-spacing:.06em; }}
  .hero .t {{ font: 800 1.6rem Inter, system-ui, sans-serif; margin:.15rem 0 .35rem; }}
  .hero .d {{ font-size:1rem; line-height:1.55; }}
  .dias {{ display:flex; gap:10px; overflow-x:auto; padding:4px 2px 10px; scroll-snap-type:x mandatory; }}
  .dia {{ flex:0 0 190px; scroll-snap-align:start; background:#fff; border-radius:14px; padding:12px 13px;
          box-shadow:0 1px 4px #0001, 0 0 0 1px #E2E8F0; font-size:.9rem; line-height:1.5; }}
  .dia.top {{ box-shadow:0 0 0 2.5px {P_}; }}
  .dia .f {{ font-weight:700; color:{P_}; }} .dia .ic {{ font-size:1.9rem; line-height:1.2; }}
  .dia .e {{ font-weight:700; margin-bottom:2px; }} .dia .c {{ color:#64748B; font-size:.78rem; }}
  .chip {{ display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.78rem; background:#E0F2FE;
           color:{P_}; margin:0 .3rem .3rem 0; }}
  .tabla-alt {{ overflow-x:auto; }}
  .tabla-alt table {{ border-collapse:separate; border-spacing:3px; width:100%; font-size:.88rem; }}
  .tabla-alt th {{ color:#475569; font-weight:600; padding:4px 6px; text-align:center; }}
  .tabla-alt td {{ border-radius:8px; padding:7px 6px; text-align:center; line-height:1.3; }}
  .tabla-alt td.n {{ text-align:left; background:#F1F5F9; color:{P_}; font-weight:600; white-space:normal; min-width:92px; }}
  .pie {{ text-align:center; color:#64748B; font-size:.82rem; margin-top:1.5rem; padding-top:.8rem;
          border-top:1px solid #E2E8F0; }}
  @media (max-width: 640px) {{ .hero .t {{ font-size:1.3rem; }} .dia {{ flex-basis:165px; }} }}
</style>""", unsafe_allow_html=True)

LOGO = """<svg width="38" height="38" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<rect width="64" height="64" rx="14" fill="#1E3A5F"/><path d="M8 50 L24 24 L32 36 L40 20 L56 50 Z" fill="#F8FAFC"/>
<path d="M36 26.5 L40 20 L44 26.5 L41.5 25 L40 27 L38.5 25 Z" fill="#38BDF8"/>
<circle cx="47" cy="15" r="5" fill="#38BDF8"/></svg>"""


# ------------------------------------------------------------------ datos y modelo (cacheados)
@st.cache_resource(show_spinner="Cargando el modelo MISOR…")
def cargar_modelo():
    return ModeloMISOR()


@st.cache_data(ttl=int(U.CACHE_HOURS * 3600), show_spinner="Descargando el pronóstico global (GFS)…")
def gfs_en_vivo(horas):
    """Pronóstico actual. Si Open-Meteo falla, usa la última descarga guardada (aunque sea vieja)."""
    ruta = os.path.join(APP, f"gfs_cache_{horas}h.npz")
    try:
        X, t = get_gfs_forecast(forecast_hours=horas, cache_path=ruta, cache_max_age_h=U.CACHE_HOURS)
        return X, t, os.path.getmtime(ruta), None
    except Exception as e:  # noqa: BLE001
        if os.path.exists(ruta):
            d = np.load(ruta)
            return d["X"], d["times"], os.path.getmtime(ruta), f"sin conexión con Open-Meteo ({e.__class__.__name__})"
        raise


@st.cache_data(show_spinner="Cargando datos de demostración…")
def gfs_demo(dia, dias):
    X, t = U.cargar_demo(dia, dias)
    return X, t, os.path.getmtime(U.DEMO_PATH), None


@st.cache_data(show_spinner="Corriendo el modelo MISOR a 3 km…")
def correr(_modelo, X, times):
    return _modelo.predecir(X, times, suavizar_00utc=True, devolver_dispersion=True)


@st.cache_data(ttl=3600, show_spinner=False)
def extras(lat, lon, times):
    return A.extras_montana(lat, lon, list(times))


# ------------------------------------------------------------------ encabezado y elección de ruta
st.markdown(f'<div class="logo">{LOGO}<div><b>MISOR Andes</b><br>'
            f'<span>Pronóstico de montaña a 3 km · Cordillera Blanca</span></div></div>', unsafe_allow_html=True)

c_ruta, c_ajustes = st.columns([3, 1], vertical_alignment="bottom")
ruta = c_ruta.selectbox("¿A dónde vas?", list(A.RUTAS), index=2,
                        format_func=lambda r: f"{r} · {A.RUTAS[r]['tipo']} {A.RUTAS[r]['dificultad']}")
info = A.RUTAS[ruta]
UM = A.umbrales_ruta(ruta)

with c_ajustes.popover("⚙️ Ajustes", width="stretch"):
    demo = False
    if U.hay_demo():
        demo = st.toggle("Modo demostración (julio 2024)", value=U.DEMO_DEFAULT,
                         help="Usa la data de la competencia en vez del pronóstico en vivo. Sirve sin internet.")
    if demo:
        dia_demo = st.date_input("Día de inicio", value=datetime(2024, 7, 14),
                                 min_value=datetime(2024, 7, 2), max_value=datetime(2024, 7, 28))
    j0, j1 = st.slider("Jornada de cumbre (hora de salida → hora de regreso)", 0, 23, info["jornada"],
                       help="El semáforo del día solo mira estas horas, que es cuando estás expuesto arriba.")
    st.caption("Límites del semáforo")
    UM["v_reg"] = st.slider("Viento 'con cuidado' desde (km/h)", 10, 60, int(UM["v_reg"]), 5)
    UM["v_malo"] = st.slider("Viento 'no subir' desde (km/h)", 20, 100, int(UM["v_malo"]), 5)
    UM["wc_reg"] = st.slider("Sensación 'con cuidado' bajo (°C)", -35, 0, int(UM["wc_reg"]))
    UM["wc_malo"] = st.slider("Sensación 'no subir' bajo (°C)", -45, -5, int(UM["wc_malo"]))
    UM["pp_malo"] = st.slider("Precipitación 'no subir' desde (mm en la jornada)", 0.5, 15.0,
                              float(UM["pp_malo"]), 0.5)
    forzar = (not demo) and st.button("↻ Actualizar pronóstico")

# ------------------------------------------------------------------ pronóstico
try:
    modelo = cargar_modelo()
except FileNotFoundError as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

aviso = None
if not demo and forzar:
    p = os.path.join(APP, f"gfs_cache_{HORAS_PRONOSTICO}h.npz")
    if os.path.exists(p):
        os.remove(p)
    gfs_en_vivo.clear()
try:
    X, times, actualizado, aviso = gfs_demo(dia_demo, 5) if demo else gfs_en_vivo(HORAS_PRONOSTICO)
except Exception:  # noqa: BLE001
    if not U.hay_demo():
        st.error("No se pudo descargar el pronóstico y no hay datos guardados. Intenta en unos minutos.")
        st.stop()
    demo, aviso = True, "no hay conexión con el pronóstico en vivo; se muestran datos de demostración (julio 2024)"
    X, times, actualizado, _ = gfs_demo(datetime(2024, 7, 14), 5)

Y, D = correr(modelo, X, times)
C = U.campos(Y)
lat, lon, dem = modelo.wrf_lats, modelo.wrf_lons, modelo.dem
horas = [U.a_lima(t) for t in times]
etiq = [U.etiqueta(h) for h in horas]

puntos = A.pronostico_ruta(ruta, C, D, lat, lon, dem)
cima = puntos[-1]
iso0 = A.isoterma_cero(C["T"], dem, lat, lon, info["puntos"])
ex, sol = None, None
if not demo:
    try:
        ex, sol = extras(cima["lat"], cima["lon"], tuple(times))
    except Exception:  # noqa: BLE001
        pass
dias = A.evaluar_dias(horas, puntos, iso0, ex, UM, (j0, j1))
if not len(dias):
    st.warning("No hay suficientes horas de pronóstico para evaluar la jornada de cumbre.")
    st.stop()
ib = A.mejor_dia(dias)
mejor = dias.loc[ib]

act_txt = datetime.fromtimestamp(actualizado, LIMA).strftime("%d/%m %H:%M")
chips = [info["tipo"], info["dificultad"], info["dias"], f"salida típica {info['salida']}",
         f"{puntos[0]['alt']:,} → {cima['alt']:,} m".replace(",", " ")]
st.markdown("".join(f'<span class="chip">{c}</span>' for c in chips)
            + f'<div style="color:#64748B;font-size:.85rem">{info["nota"]}</div>', unsafe_allow_html=True)
if aviso:
    st.info(f"ℹ️ {aviso[0].upper() + aviso[1:]}." + ("" if demo else f" Pronóstico del {act_txt}."))
elif demo:
    st.caption("🧪 Modo demostración: datos de julio 2024 de la competencia.")
# El modelo se entrenó con data de febrero a junio de 2024 (y se evaluó en julio y agosto). De septiembre a enero el
# pronóstico cae en meses que el modelo no vio: lo decimos con claridad (el paper base pide evaluar otras estaciones).
MESES_VISTOS = range(2, 9)
if not demo and pd.Timestamp(horas[0]).month not in MESES_VISTOS:
    st.warning("🌧️ **Fuera de temporada:** el modelo MISOR se entrenó con datos de febrero a junio y se evaluó en julio y agosto. En estos meses "
               "de lluvias el pronóstico es menos confiable: úsalo como referencia y contrástalo con la observación. "
               "Los meses que mejor conoce coinciden con la temporada de escalada (mayo a agosto).")


# ------------------------------------------------------------------ 1. ¿Qué día conviene subir?
def ent(x):
    return f"{int(round(float(x)))}"


def mil(x):
    return f"{x:,.0f}".replace(",", " ")


def rango_txt(r):
    return "—" if r is None else f"{ent(r[0])} a {ent(r[1])} °C"


def fecha_larga(d):
    return f"{U.DIAS_L[d.weekday()]} {d.strftime('%d/%m')}"


color = U.COLOR_ESTADO[mejor["estado"]]
lluvia_txt = ((f" · ❄️ {mejor['nieve']:.1f} cm" if mejor.get('nieve', 0) >= 0.1 else "")
              + f" · 💧 {mejor['pp']:.1f} mm" if pd.notna(mejor.get("pp", np.nan)) else "")
st.markdown(f"""<div class="hero" style="background:linear-gradient(135deg,{color} 0%,{P_} 140%)">
<div class="k">{'Mejor día para la cumbre' if mejor['estado'] != 'Malo' else 'Ningún día bueno en el pronóstico'}</div>
<div class="t">{mejor['icono']} {fecha_larga(mejor['fecha']).capitalize()} · {A.FRASE[mejor['estado']]}</div>
<div class="d"><b>⏱️ {A.txt_ventana(mejor['ventana']).capitalize()}</b> (salida {j0:02d}:00, regreso {j1:02d}:00)<br>
{lluvia_txt.strip(' ·')}{' · ' if lluvia_txt else ''}viento {A.nivel_viento_txt(mejor['v_max'])} del {mejor['dir_cumbre']}
({mejor['v_max']:.0f} km/h) · cumbre {rango_txt(mejor['t_rango'])} (sensación mín. {mejor['wc_min']:.0f} °C)
· 0 °C a {mil(mejor['iso0'])} m · confianza {mejor['confianza'].lower()}<br>{A.frase_dia(mejor)}</div></div>""",
            unsafe_allow_html=True)


# ------------------------------------------------------------------ Plan B: otra ruta que ese día se vea mejor
@st.cache_data(ttl=3600, show_spinner="Buscando un plan B en otras rutas…")
def evaluar_otras(_C, _D, times, demo, j0, j1, clave):
    otras = {}
    for r, inf in A.RUTAS.items():
        if inf["tipo"] != info["tipo"] or r == ruta:
            continue
        try:
            pts = A.pronostico_ruta(r, _C, _D, lat, lon, dem)
            ex_r = None
            if not demo:
                try:
                    ex_r, _ = extras(pts[-1]["lat"], pts[-1]["lon"], tuple(times))
                except Exception:  # noqa: BLE001
                    ex_r = None
            otras[r] = A.evaluar_dias(horas, pts, A.isoterma_cero(_C["T"], dem, lat, lon, inf["puntos"]), ex_r,
                                      A.umbrales_ruta(r), inf["jornada"])
        except Exception:  # noqa: BLE001
            continue
    return otras


if mejor["estado"] != "Bueno":
    otras = evaluar_otras(C, D, tuple(times), demo, j0, j1, (ruta, actualizado))
    alternativas = [a for a in A.plan_b(ruta, mejor["fecha"], otras) if A.ORDEN[a["estado"]] < A.ORDEN[mejor["estado"]]]
    if alternativas:
        a = alternativas[0]
        st.success(f"🔁 **Plan B para el {fecha_larga(mejor['fecha'])}:** ese día el **{a['ruta']}** "
                   f"({a['dificultad']}{', más difícil' if a['mas_dificil'] else ''}, {mil(a['cima'])} m) se ve mejor: {A.EMOJI[a['estado']]} "
                   f"{A.FRASE[a['estado']].lower()}, {A.txt_ventana(a['ventana'])}."
                   + (f" También: {', '.join(x['ruta'] for x in alternativas[1:3])}." if len(alternativas) > 1 else ""))
    elif otras:
        st.caption(f"🔁 Plan B: el {fecha_larga(mejor['fecha'])} ninguna otra ruta de {info['tipo'].lower()} se ve mejor; "
                   "el mal tiempo es de toda la cordillera.")

tarjetas = []
for k, f in dias.iterrows():
    col = U.COLOR_ESTADO[f["estado"]]
    extra, precip = "", ""
    if pd.notna(f.get("pp", np.nan)):
        nv = f"❄️ {f['nieve']:.1f} cm · " if f.get("nieve", 0) >= 0.1 else ""
        precip = f"<div><b>{nv}💧 {f['pp']:.1f} mm</b> · ☁️ {f['nubes']:.0f}%</div>"
        if f.get("pp_tarde", 0) >= 2:
            extra += "<div class='c'>⚠️ lluvia en la tarde: baja temprano</div>"
    if f.get("ventisca"):
        extra += "<div class='c'>🌬️❄️ posible ventisca: la ruta puede no verse</div>"
    if f.get("baja_vis"):
        extra += "<div class='c'>🌫️ baja visibilidad: la ruta puede no distinguirse</div>"
    if isinstance(f.get("humedad_campo"), dict):
        extra += f"<div class='c'>💧 noche húmeda en {f['humedad_campo']['campo']}: neblina o escarcha</div>"
    if isinstance(f.get("noche_templada"), dict):
        extra += f"<div class='c'>🌡️ noche templada en {f['noche_templada']['campo']}: nieve blanda</div>"
    tarjetas.append(
        f"<div class='dia{' top' if k == ib else ''}' style='border-top:5px solid {col}'>"
        f"<div class='f'>{fecha_larga(f['fecha']).capitalize()}</div><div class='ic'>{f['icono']}</div>"
        f"<div class='e' style='color:{col}'>{A.EMOJI[f['estado']]} {A.FRASE[f['estado']]}</div>"
        f"<div>⏱️ {A.txt_ventana(f['ventana']).capitalize()}</div>"
        f"{precip}<div><b>💨 {A.nivel_viento_txt(f['v_max']).capitalize()} ({f['v_max']:.0f} km/h, {f['dir_cumbre']})</b></div>"
        f"<div>🌡️ Cumbre {rango_txt(f['t_rango'])} · sens. mín. {f['wc_min']:.0f}°</div>"
        f"{extra}<div>🧊 0 °C a {mil(f['iso0'])} m</div>"
        f"<div class='c'>Confianza {f['confianza'].lower()}</div></div>")
st.markdown(f"<div class='dias'>{''.join(tarjetas)}</div>", unsafe_allow_html=True)
st.caption("Cada día mira solo la jornada de cumbre y el punto más exigente de la ruta. "
           "Desliza para ver más días →")


# ------------------------------------------------------------------ tabla por altitud (para la ficha y la pestaña)
# Tramos pensados para el día de cumbre (entrevista a Wilder: "de 7 de la noche a 1 de la mañana despejado,
# de 1 a 7 medio nublado..."): la noche previa cuenta desde las 19:00 del día anterior.
TRAMOS = [("Noche previa", -5, 1), ("Madrugada", 1, 7), ("Mañana", 7, 13), ("Tarde", 13, 19)]


def mascara_tramo(fecha, a, b):
    hidx = pd.DatetimeIndex(horas)
    t0 = pd.Timestamp(fecha) + pd.Timedelta(hours=a)
    return (hidx >= t0) & (hidx < pd.Timestamp(fecha) + pd.Timedelta(hours=b))


def tabla_altitud(fecha):
    filas = []
    for p in reversed(puntos):
        fila = {"Punto": f"{p['nombre']} ({mil(p['alt'])} m)"}
        for nombre, a, b in TRAMOS:
            m = mascara_tramo(fecha, a, b)
            if m.any():
                r = A.rango_temp(p, m)
                fila[nombre] = (r[0], float(p["wc"][m].min()), float(p["v"][m].max()),
                                pd.Series(p["dir"][m]).mode().iat[0], r[1])
            else:
                fila[nombre] = None
        filas.append(fila)
    return filas


def tabla_plana(filas):
    out = []
    for f in filas:
        r = {"Punto": f["Punto"]}
        for n, *_ in TRAMOS:
            v = f[n]
            r[n] = "—" if v is None else f"{v[0]:.0f} a {v[4]:.0f}° (sens. mín. {v[1]:.0f}°) · {v[2]:.0f} km/h {v[3]}"
        out.append(r)
    return pd.DataFrame(out)


def color_temp(t):
    escala = [(-25, "#3B4CC0"), (-15, "#6E8FEA"), (-8, "#AFC8F6"), (0, "#E8EEF8"), (6, "#F6D8B8"), (14, "#F2A475")]
    for lim, c in escala:
        if t <= lim:
            return c
    return "#E7735A"


# ------------------------------------------------------------------ compartir y llevar sin señal
generado = datetime.now(LIMA).strftime("%d/%m/%Y %H:%M")
c1, c2 = st.columns(2)
c1.link_button("📲 Compartir por WhatsApp", A.link_whatsapp(A.texto_whatsapp(ruta, dias, f"pronóstico del {act_txt}")),
               width="stretch")
c2.download_button("📥 Descargar ficha (se abre sin internet)",
                   A.ficha_html(ruta, info, dias, tabla_plana(tabla_altitud(mejor["fecha"])), generado),
                   file_name=f"misor_{ruta.lower().replace(' ', '_')}.html", mime="text/html",
                   width="stretch")

with st.expander("🛰️ Mensaje corto para inReach (160 caracteres)"):
    st.caption("Para que la oficina en Huaraz se lo mande al guía en la montaña por mensaje satelital.")
    for _, f in dias.iterrows():
        st.code(A.texto_inreach(ruta, f), language=None)

# ------------------------------------------------------------------ pestañas de detalle
tab_alt, tab_hora, tab_mapa, tab_info = st.tabs(["⛰️ Por altitud", "🕐 Hora por hora", "🗺️ Mapa", "ℹ️ Cómo funciona"])
opciones_dia = list(dias.fecha)


def elegir_dia(clave):
    return st.pills("Día", opciones_dia, default=mejor["fecha"], key=clave, format_func=fecha_larga) or mejor["fecha"]


with tab_alt:
    fecha = elegir_dia("dia_alt")
    filas = tabla_altitud(fecha)
    iso_dia = float(np.nanmedian(iso0[pd.DatetimeIndex(horas).date == fecha]))
    st.markdown("**Valores estimados por el modelo MISOR**: en estos campamentos no hay estaciones meteorológicas. "
                "El modelo ve el terreno en cuadros de 3 km, así que la exposición al viento o lo cerrado del valle en "
                "tu campamento pueden cambiar la temperatura real; por eso mostramos rangos. Contrástalos con lo que "
                "observes en el terreno.")
    html = ["<div class='tabla-alt'><table><tr><th></th>"
            + "".join(f"<th>{n}<br><span style='font-weight:400'>{a % 24:02d}–{b:02d} h</span></th>"
                      for n, a, b in TRAMOS) + "</tr>"]
    if ex is not None:
        celdas = []
        for n, a, b in TRAMOS:
            c = A.cielo_tramo(ex.iloc[np.where(mascara_tramo(fecha, a, b))[0]])
            celdas.append("<td style='background:#F8FAFC;color:#94A3B8'>—</td>" if c is None else
                          f"<td style='background:#F0F9FF'><span style='font-size:1.3rem'>{c[0]}</span><br>"
                          f"<span style='font-size:.8rem'>{c[1]}</span></td>")
        html.append("<tr><td class='n'>Cielo en la cumbre<br><span style='font-weight:400;color:#64748B'>"
                    "Open-Meteo</span></td>" + "".join(celdas) + "</tr>")
    for f, p in zip(filas, reversed(puntos)):
        hielo = " 🧊" if p["alt"] >= iso_dia else ""
        html.append(f"<tr><td class='n'>{p['nombre']}{hielo}<br><span style='font-weight:400;color:#64748B'>"
                    f"{mil(p['alt'])} m</span></td>")
        for n, *_ in TRAMOS:
            v = f[n]
            if v is None:
                html.append("<td style='background:#F8FAFC;color:#94A3B8'>—</td>")
                continue
            borde = (f"box-shadow:inset 0 0 0 2px {U.COLOR_ESTADO['Malo']};" if v[2] > UM["v_malo"] else
                     f"box-shadow:inset 0 0 0 2px {U.COLOR_ESTADO['Regular']};" if v[2] > UM["v_reg"] else "")
            html.append(f"<td style='background:{color_temp((v[0] + v[4]) / 2)};{borde}'><b>{ent(v[0])} a {ent(v[4])}°</b><br>"
                        f"<span style='color:#334155;font-size:.8rem'>sens. mín. {ent(v[1])}°</span><br>"
                        f"<span style='font-size:.8rem'>💨 {v[2]:.0f} {v[3]}</span></td>")
        html.append("</tr>")
    html.append("</table></div>")
    st.markdown("".join(html), unsafe_allow_html=True)
    st.caption(f"Rango probable de temperatura y sensación térmica mínima de cada tramo; viento máximo en km/h y de dónde sopla. "
               f"🧊 = sobre la isoterma de 0 °C del día (~{mil(iso_dia)} m). Borde amarillo o rojo = viento "
               f"'con cuidado' o 'no subir'. La temperatura se corrige del píxel de 3 km a la altitud real "
               f"(−6.5 °C cada 1000 m); el viento del modelo es cerca del suelo, en crestas suele ser mayor.")
    if sol is not None and fecha in sol.index:
        s = sol.loc[fecha]
        uv = f" · índice UV máximo {s['uv_max']:.0f} (usa lentes y bloqueador)" if pd.notna(s["uv_max"]) else ""
        st.markdown(f"☀️ Sol directo en la cumbre desde ~**{s['sale']:%H:%M}** (en campamentos y vertientes en sombra "
                    f"llega más tarde) · se pone **{s['pone']:%H:%M}**{uv}")

with tab_hora:
    fecha = elegir_dia("dia_hora")
    hidx = pd.DatetimeIndex(horas)
    m = hidx.date == fecha
    hx = list(hidx[m])
    paleta = ["#94A3B8", "#38BDF8", "#2B7BBA", "#1E3A5F", "#0F172A"][-len(puntos):]

    f1 = go.Figure()
    for p, c in zip(puntos, paleta):
        f1.add_trace(go.Scatter(x=hx, y=p["wc"][m], name=f"{p['nombre']} ({p['alt']} m)",
                                line=dict(color=c, width=2.5)))
    f1.add_hline(y=UM["wc_reg"], line=dict(color=U.COLOR_ESTADO["Regular"], dash="dash"),
                 annotation_text="con cuidado", annotation_position="bottom right")
    f1.add_vrect(x0=hx[0].replace(hour=j0), x1=hx[0].replace(hour=j1), fillcolor="#38BDF8", opacity=0.08,
                 line_width=0, annotation_text="jornada", annotation_position="top left")
    f1.update_layout(title="Sensación térmica por punto de la ruta (°C)", height=340, hovermode="x unified",
                     margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=-0.2))
    f1.update_xaxes(**HORA_EJE)
    st.plotly_chart(f1, width="stretch")

    a, b = st.columns(2)
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=hx, y=cima["v"][m], name="Cumbre · modelo MISOR (cerca del suelo)",
                            line=dict(color=P_, width=3)))
    if ex is not None and ex["v500"].iloc[np.where(m)[0]].notna().any():
        f2.add_trace(go.Scatter(x=hx, y=ex["v500"].iloc[np.where(m)[0]], name="Viento libre a ~5 600 m (Open-Meteo)",
                                line=dict(color="#94A3B8", dash="dot")))
    f2.add_hrect(y0=UM["v_reg"], y1=UM["v_malo"], fillcolor=U.COLOR_ESTADO["Regular"], opacity=0.12, line_width=0)
    f2.add_hrect(y0=UM["v_malo"], y1=max(120, UM["v_malo"] + 10), fillcolor=U.COLOR_ESTADO["Malo"], opacity=0.10,
                 line_width=0)
    f2.update_yaxes(range=[0, max(UM["v_malo"] + 15, float(np.nanmax(cima["v"][m])) + 10)])
    f2.update_layout(title="Viento (km/h)", height=320, hovermode="x unified", margin=dict(l=10, r=10, t=60, b=10),
                     legend=dict(orientation="h", y=-0.25))
    f2.update_xaxes(**HORA_EJE)
    a.plotly_chart(f2, width="stretch")

    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=hx, y=iso0[m], name="Isoterma 0 °C · MISOR", line=dict(color=P_, width=3)))
    if ex is not None and ex["iso0_om"].iloc[np.where(m)[0]].notna().any():
        f3.add_trace(go.Scatter(x=hx, y=ex["iso0_om"].iloc[np.where(m)[0]], name="Isoterma 0 °C · Open-Meteo",
                                line=dict(color="#94A3B8", dash="dot")))
    for p in puntos:
        f3.add_hline(y=p["alt"], line=dict(color="#CBD5E1", width=1),
                     annotation_text=p["nombre"], annotation_position="right", annotation_font_size=10)
    f3.update_layout(title="Isoterma de 0 °C vs. altitud de tus campos (m)", height=320, hovermode="x unified",
                     margin=dict(l=10, r=80, t=60, b=10), legend=dict(orientation="h", y=-0.25))
    f3.update_xaxes(**HORA_EJE)
    b.plotly_chart(f3, width="stretch")
    st.caption("Si la isoterma de 0 °C pasa por encima de tus campos, la nieve se ablanda y aumenta el riesgo de "
               "caída de rocas, hielo y avalanchas: conviene salir más temprano.")

    if ex is not None and ex["lluvia"].iloc[np.where(m)[0]].notna().any():
        e = ex.iloc[np.where(m)[0]]
        f4 = go.Figure()
        f4.add_trace(go.Bar(x=hx, y=e["lluvia"], name="Precipitación (mm/h)", marker_color="#2B7BBA"))
        f4.add_trace(go.Bar(x=hx, y=e["nieve"], name="Nevada (cm/h)", marker_color="#A5B4FC"))
        f4.add_trace(go.Scatter(x=hx, y=e["nubes"], name="Nubosidad (%)", yaxis="y2",
                                line=dict(color="#94A3B8")))
        f4.update_layout(title="Precipitación y nubes en la cumbre (Open-Meteo)", barmode="stack", height=300,
                         hovermode="x unified", margin=dict(l=10, r=10, t=60, b=10), legend=dict(orientation="h", y=-0.25),
                         yaxis2=dict(overlaying="y", side="right", range=[0, 100], showgrid=False))
        f4.update_xaxes(**HORA_EJE)
        st.plotly_chart(f4, width="stretch")
    elif demo:
        st.caption("La precipitación, las nubes y el viento en altura solo están disponibles con el pronóstico en vivo.")

    with st.expander("Ver tabla hora por hora (cumbre)"):
        st.dataframe(pd.DataFrame({
            "Hora": [U.etiqueta(h) for h in hx], "Temp. (°C)": np.round(cima["t"][m], 1),
            "Sensación (°C)": np.round(cima["wc"][m], 1), "Viento (km/h)": np.round(cima["v"][m]).astype(int),
            "Dirección": cima["dir"][m], "Humedad (%)": np.round(cima["hr"][m]).astype(int),
            "Isoterma 0 °C (m)": np.round(iso0[m], -1).astype(int)}), hide_index=True, width="stretch")

with tab_mapa:
    fecha = elegir_dia("dia_mapa")
    hidx = pd.DatetimeIndex(horas)
    idx_dia = [i for i in range(len(horas)) if hidx[i].date() == fecha]
    k = st.select_slider("Hora", options=idx_dia, value=min(idx_dia, key=lambda i: abs(hidx[i].hour - j0)),
                         format_func=lambda i: hidx[i].strftime("%H:00"))
    ii = [U.indice_cercano(lat, lon, p["lat"], p["lon"]) for p in puntos]
    i0, i1 = max(min(i for i, _ in ii) - 5, 0), min(max(i for i, _ in ii) + 6, len(lat))
    j0m, j1m = max(min(j for _, j in ii) - 5, 0), min(max(j for _, j in ii) + 6, len(lon))
    la, lo = lat[i0:i1], lon[j0m:j1m]
    var = st.segmented_control("Ver", ["Temperatura", "Viento"], default="Temperatura") or "Temperatura"
    Z, esc, uni = ((C["T"][k], "RdBu_r", "°C") if var == "Temperatura" else (C["VEL"][k], "Viridis", "km/h"))
    sombra = U.sombreado(dem)
    fig = go.Figure(go.Heatmap(z=sombra[i0:i1, j0m:j1m], x=lo, y=la, colorscale="Greys_r", showscale=False,
                               zsmooth="best", hoverinfo="skip"))
    fig.add_trace(go.Heatmap(z=Z[i0:i1, j0m:j1m], x=lo, y=la, colorscale=esc, zsmooth="best", opacity=0.8,
                             zmid=0 if var == "Temperatura" else None,
                             colorbar=dict(title=uni, thickness=12), customdata=dem[i0:i1, j0m:j1m],
                             hovertemplate="%{z:.0f} " + uni + "<br>altura del terreno %{customdata:.0f} m<extra></extra>"))
    fig.add_trace(go.Contour(z=dem[i0:i1, j0m:j1m], x=lo, y=la, showscale=False, hoverinfo="skip",
                             contours=dict(start=5000, end=5000, coloring="none"),
                             line=dict(color="#FFFFFF", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=[p["lon"] for p in puntos], y=[p["lat"] for p in puntos], mode="lines+markers+text",
                             text=[p["nombre"] if q in (0, len(puntos) - 1) else "" for q, p in enumerate(puntos)],
                             textposition="middle right",
                             textfont=dict(color="#0F172A", size=12), line=dict(color="#0F172A", width=3),
                             marker=dict(size=10, color="white", line=dict(color="#0F172A", width=2)),
                             hovertext=[f"{p['nombre']} ({p['alt']} m)<br>{p['t'][k]:.0f} °C · sensación "
                                        f"{p['wc'][k]:.0f} °C · viento {p['v'][k]:.0f} km/h" for p in puntos],
                             hovertemplate="%{hovertext}<extra></extra>"))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, range=[la.min(), la.max()], constrain="domain", title=None)
    fig.update_xaxes(range=[lo.min(), lo.max()], constrain="domain", title=None)
    st.plotly_chart(fig, width="stretch")
    st.caption("Mapa a 3 km con relieve sombreado. La línea punteada blanca marca los 5 000 m del terreno.")

with tab_info:
    st.markdown(f"""
**¿De dónde sale este pronóstico?** Tomamos el pronóstico global GFS (cuadros de ~27 km, que no distinguen un valle
de una cumbre) y lo pasamos por **MISOR**, un ensamble de {len(modelo.redes)} redes neuronales entrenadas con
simulaciones WRF a 3 km de la Cordillera Blanca. MISOR devuelve temperatura, humedad y viento cada 3 km, hora por
hora. Es el mismo modelo con el que competimos en Kaggle (score {U.SCORE_KAGGLE}: reduce a la mitad el error frente
al promedio histórico; en temperatura, de ~2 °C a ~1 °C).

**¿Qué calculamos nosotros?**
- La temperatura en cada campamento y en la cumbre, corrigiendo del cuadro de 3 km a la altitud real.
- La sensación térmica con el viento (fórmula de Environment Canada).
- La **isoterma de 0 °C** con el propio modelo: en la zona de la ruta comparamos temperatura y altura de cada
  cuadro de 3 km y buscamos la altura donde la temperatura cruza 0 °C.
- La **confianza**: si las redes del ensamble coinciden, la confianza es alta; si discrepan, o el día está lejos,
  baja.
- El **semáforo** de cada día, mirando solo la jornada de cumbre ({j0:02d}–{j1:02d} h) y el punto más exigente.

**Lo que cambiamos con los guías.** Entrevistamos a guías de la AGMP y ajustamos la app con lo que nos dijeron:
el frío casi no decide (se sube con equipo para −20 a −30 °C), lo que manda es la **nevada en la parte alta**; el
viento tolerable **baja con la altitud** de la cumbre; el cielo se muestra **por tramos de la noche** para calcular la
hora de salida; avisamos de **ventisca** (nieve con viento que tapa la huella) y de **noche templada** (la nieve no
congela y se debilitan los puentes sobre grietas); mostramos la hora de **sol directo en la cumbre**; avisamos de **noche húmeda** en los campamentos (con la humedad del
propio modelo); y si tu ruta no se ve bien, proponemos un **plan B** en otra montaña de la cordillera ese mismo día,
porque el mal tiempo suele ser por sector y no por montaña. Con 4 guías
calibramos los límites: viento "con cuidado" desde 25 km/h y "no subir" desde 30; nevada intensa (más de 1 cm por
hora o 3 cm en la jornada) = no subir. Mostramos la **ventana de buen tiempo** con hora exacta, las temperaturas como
**rangos** (no como un número exacto) y un **mensaje corto para inReach**.

**¿Qué viene de afuera?** Lluvia, nevada, nubes, tormentas, viento libre a ~5 600 m, UV y horas de sol vienen de
Open-Meteo. Se muestran aparte y **no se mezclan** con el modelo.

**Límites.** El modelo se entrenó con datos de febrero a junio de 2024 y se evaluó en julio y agosto: de septiembre
a enero pronostica meses que no vio, así que su confianza es menor. El viento es la variable menos precisa del modelo
(como también reporta el paper base de IA-PUCP para la zona de montaña) y en crestas suele ser más fuerte. Las coordenadas
de los campamentos son aproximadas. MISOR es una herramienta de apoyo: no reemplaza el criterio de un guía
certificado ni la observación en el terreno.
""")
    c = st.columns(3)
    c[0].metric("Pronóstico", act_txt, help="Hora de Lima de la última descarga del GFS")
    c[1].metric("Horas pronosticadas", f"{len(times)} h")
    c[2].metric("Redes en el ensamble", len(modelo.redes))

st.markdown(f'<div class="pie">MISOR Andes · Hackathon IA PUCP 2026 · Kaggle {U.SCORE_KAGGLE} · '
            f'<a href="https://github.com/miguelcast27/misor" target="_blank">GitHub</a><br>'
            f'Herramienta de apoyo: no reemplaza el criterio de un guía certificado.</div>', unsafe_allow_html=True)
