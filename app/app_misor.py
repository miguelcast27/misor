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
from html import escape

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
import ui as UI  # noqa: E402
import importlib  # noqa: E402

A = importlib.reload(A)  # Streamlit Cloud no recarga andes.py al actualizar el repo; así siempre usa la versión nueva
UI = importlib.reload(UI)

HORAS_PRONOSTICO = int(os.environ.get("MISOR_FORECAST_HOURS", "120"))
LIMA = timezone(timedelta(hours=-5))

# Gráficos fijos: en celular, arrastrar mueve la página y no hace zoom. Los tooltips siguen funcionando.
pio.templates["misor_fijo"] = go.layout.Template(layout=dict(
    dragmode=False,
    xaxis=dict(fixedrange=True, gridcolor="#E9EDF0", linecolor=UI.REGLA, tickfont=dict(color=UI.GRAFITO)),
    yaxis=dict(fixedrange=True, gridcolor="#E9EDF0", zerolinecolor=UI.REGLA, tickfont=dict(color=UI.GRAFITO)),
    font=dict(family=UI.FUENTE_UI, color=UI.TINTA, size=13),
    title=dict(font=dict(family=UI.FUENTE_UI, size=16, color=UI.TINTA), x=0, xanchor="left"),
    legend=dict(font=dict(size=12, color=UI.GRAFITO)),
    hoverlabel=dict(font=dict(family=UI.FUENTE_NUM, size=13), bgcolor="#FFFFFF", bordercolor=UI.REGLA),
    colorway=[UI.ACENTO, UI.NIEBLA, UI.GRAFITO, UI.OCRE],
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF"))
pio.templates.default = "plotly_white+misor_fijo"
HORA_EJE = dict(tickformat="%H:%M", hoverformat="%H:%M")
SIN_BARRA = {"displayModeBar": False, "responsive": True}


def grafico(fig, titulo=None, cont=None):
    """Dibuja un gráfico con el título como encabezado HTML: en Plotly el título no se parte y en móvil se corta."""
    cont = cont or st
    if titulo:
        cont.markdown(f"<h4 class='graf-t'>{titulo}</h4>", unsafe_allow_html=True)
    cont.plotly_chart(fig, width="stretch", config=SIN_BARRA)

st.set_page_config(page_title="MISOR Andes · Pronóstico de montaña", page_icon="🏔️", layout="wide",
                   initial_sidebar_state="collapsed")

P_ = UI.ACENTO
st.markdown(UI.CSS, unsafe_allow_html=True)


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
st.markdown(f'<div class="marca">{UI.MARCA}<div><b>MISOR Andes</b>'
            f'<span>Pronóstico de montaña a 3 km</span></div></div>', unsafe_allow_html=True)

c_ruta, c_ajustes = st.columns([3, 1], vertical_alignment="bottom")
ruta = c_ruta.selectbox("¿A dónde vas?", list(A.RUTAS), index=2,
                        format_func=lambda r: f"{r} · {A.RUTAS[r]['tipo']}")
info = A.RUTAS[ruta]
UM = A.umbrales_ruta(ruta)

with c_ajustes.popover("Ajustes", width="stretch"):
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

# Lo primero que se ve tras elegir la ruta es la decisión; la ficha y los avisos van debajo.
slot_veredicto = st.container()
slot_plan_b = st.container()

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
ficha = [("Tipo", info["tipo"]), ("Dificultad", UI.dificultad_txt(info["dificultad"])), ("Duración", info["dias"]),
         ("Salida típica", info["salida"]), ("Desnivel", f"{UI.mil(puntos[0]['alt'])} a {UI.mil(cima['alt'])} m"),
         ("Pronóstico", act_txt)]
ICONO_FICHA = {"Tipo": "footprints", "Dificultad": "mountain", "Duración": "clock", "Salida típica": "alarm-clock",
               "Desnivel": "trending-up", "Pronóstico": "calendar"}
st.markdown('<div class="card ficha">' + "".join(f'<div><div class="k">{UI.icono(ICONO_FICHA[k])}{k}</div><b>{v}</b></div>'
                                                 for k, v in ficha)
            + f'</div><div class="nota-ruta">{UI.icono("lightbulb")}<span>{escape(info["nota"])}</span></div>',
            unsafe_allow_html=True)
if aviso:
    st.markdown(UI.nota(f"{aviso[0].upper() + aviso[1:]}." + ("" if demo else f" Pronóstico del {act_txt}.")),
                unsafe_allow_html=True)
elif demo:
    st.markdown(UI.nota("Modo demostración: datos de julio de 2024 de la competencia.", "demo"), unsafe_allow_html=True)
# El modelo se entrenó con data de febrero a junio de 2024 (y se evaluó en julio y agosto). De septiembre a enero el
# pronóstico cae en meses que el modelo no vio: lo decimos con claridad (el paper base pide evaluar otras estaciones).
MESES_VISTOS = range(2, 9)
if not demo and pd.Timestamp(horas[0]).month not in MESES_VISTOS:
    st.markdown(UI.nota(
        "<b>Fuera de temporada.</b> El modelo MISOR se entrenó con datos de febrero a junio y se evaluó en julio y "
        "agosto. En estos meses de lluvias el pronóstico es menos confiable: úsalo como referencia y contrástalo con "
        "la observación. Los meses que mejor conoce coinciden con la temporada de escalada (mayo a agosto).",
        "alerta"), unsafe_allow_html=True)
if not demo and ex is None:
    st.markdown(UI.nota("<b>Sin datos de lluvia, nieve ni nubes.</b> No se pudo conectar con Open-Meteo; el semáforo usa "
                        "solo temperatura y viento del modelo. Vuelve a intentar cuando tengas mejor señal.", "alerta"),
                unsafe_allow_html=True)


# ------------------------------------------------------------------ 1. ¿Qué día conviene subir?
def ent(x):
    return f"{int(round(float(x)))}"


def mil(x):
    return f"{x:,.0f}".replace(",", " ")


def rango_txt(r):
    return "—" if r is None else f"{ent(r[0])} a {ent(r[1])} °C"


def fecha_larga(d):
    return f"{U.DIAS_L[d.weekday()]} {d.strftime('%d/%m')}"


def celda_lectura(ic, k, v, s=""):
    return (f'<div><div class="ico">{UI.icono(ic)}</div><div class="k">{k}</div><div class="v">{v}</div>'
            + (f'<div class="s">{s}</div>' if s else "") + "</div>")


# Veredicto: fecha grande, banner de estado (único bloque con color, el de su severidad), lectura en una tarjeta.
r_cumbre = mejor["t_rango"]
c_sev, t_sev, i_sev = UI.SEV[mejor["estado"]]
celdas = [
    celda_lectura("wind", "Viento máximo",
                  f'{UI.flecha_viento(mejor["dir_cumbre"])}{mejor["v_max"]:.0f}<small>km/h</small>',
                  f'{A.nivel_viento_txt(mejor["v_max"]).capitalize()}, del {UI.dir_largo(mejor["dir_cumbre"])}'),
    celda_lectura("thermometer", "Sensación mínima", f'{UI.num(mejor["wc_min"])}<small>°C</small>',
                  "el frío que se siente con el viento"),
    celda_lectura("mountain-snow", "Congelamiento", f'{UI.mil(mejor["iso0"])}<small>m</small>',
                  "sobre esta altura hace menos de 0 °C"),
]
if pd.notna(mejor.get("pp", np.nan)):
    nv = mejor.get("nieve", 0)
    celdas.append(celda_lectura("droplet", "Precipitación", f'{mejor["pp"]:.1f}<small>mm</small>',
                                f"nieve {nv:.1f} cm" if nv >= 0.1 else "sin nevada"))
celdas.append(celda_lectura("shield-check", "Confianza", mejor["confianza"], "cuánto coinciden las 14 redes del modelo"))
temp = (f'<div class="temp">{UI.icono_emoji(mejor["icono"])}<div><div class="big">'
        + ("—" if r_cumbre is None else f'{UI.num(r_cumbre[0])} a {UI.num(r_cumbre[1])} <small>°C</small>')
        + '</div><div class="s">rango probable en la cumbre</div></div></div>')
frase = A.frase_dia(mejor)
if frase.startswith("Ojo con: "):
    ojo = f'<div class="ojo">{UI.icono("eye")}<div><b>Ojo con:</b> {escape(frase[len("Ojo con: "):])}</div></div>'
else:
    ojo = f'<div class="ojo neutro">{UI.icono("circle-check")}<div>{escape(frase)}</div></div>'
titulo_veredicto = ("Mejor día para la cumbre" if mejor["estado"] != "Malo"
                    else "Ningún día bueno en el pronóstico. El menos desfavorable:")
slot_veredicto.markdown(f"""<section>
<div class="v-lbl">{UI.icono('calendar')}{titulo_veredicto}</div>
<div class="v-fecha">{fecha_larga(mejor['fecha']).capitalize()}</div>
<div class="banner" style="--c:{c_sev};--t:{t_sev}">{UI.icono(i_sev)}<div><b>{A.FRASE[mejor['estado']]}</b>
<span>{escape(A.txt_ventana(mejor['ventana']).capitalize())} (salida {j0:02d}:00, regreso {j1:02d}:00)</span></div></div>
<div class="card lect n{len(celdas)}">{temp}{''.join(celdas)}</div>
{ojo}</section>""", unsafe_allow_html=True)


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
        slot_plan_b.markdown(UI.nota(
            f"<b>Plan B para el {fecha_larga(mejor['fecha'])}.</b> Ese día el <b>{a['ruta']}</b> "
            f"({a['dificultad']}{', más difícil' if a['mas_dificil'] else ''}, {mil(a['cima'])} m) se ve mejor: "
            f"{UI.sev(a['estado'], A.FRASE[a['estado']].lower())}, {A.txt_ventana(a['ventana'])}."
            + (f" También: {', '.join(x['ruta'] for x in alternativas[1:3])}." if len(alternativas) > 1 else ""),
            "plan"), unsafe_allow_html=True)
    elif otras:
        slot_plan_b.markdown(UI.nota(f"Plan B: el {fecha_larga(mejor['fecha'])} ninguna otra ruta de "
                                     f"{info['tipo'].lower()} se ve mejor; el mal tiempo es de toda la cordillera."),
                             unsafe_allow_html=True)

# Días como tabla de instrumento: una fila por día, columnas comparables de un vistazo.
# Jerarquía por columna: un dato principal (.p, grande) y su contexto (.s, pequeño y gris) para escanear en vertical.
hay_pp = "pp" in dias.columns and dias["pp"].notna().any()


def avisos_dia(f):
    """Avisos de un día (mismo criterio y textos de antes; solo cambia dónde se muestran)."""
    av = []
    if pd.notna(f.get("pp", np.nan)) and f.get("pp_tarde", 0) >= 2:
        av.append(("cloud-rain", "Lluvia en la tarde: baja temprano"))
    if f.get("ventisca"):
        av.append(("wind", "Posible ventisca: la ruta puede no verse"))
    if f.get("baja_vis"):
        av.append(("eye-off", "Baja visibilidad: la ruta puede no distinguirse"))
    if isinstance(f.get("humedad_campo"), dict):
        av.append(("cloud-fog", f"Noche húmeda en {f['humedad_campo']['campo']}: neblina o escarcha"))
    if isinstance(f.get("noche_templada"), dict):
        av.append(("thermometer-sun", f"Noche templada en {f['noche_templada']['campo']}: nieve blanda"))
    return av


# Los avisos que se repiten en más de 3 días (o en todos, si hay pocos días) suben a una franja común al pie de la
# tabla, con los días en que aplican; en cada fila queda solo lo propio de ese día. Ninguna alerta se pierde.
avisos_por_dia = {k: avisos_dia(f) for k, f in dias.iterrows()}
conteo = {}
for k, av in avisos_por_dia.items():
    for ic, t in av:
        conteo.setdefault((ic, t), []).append(k)
n_dias = len(dias)
comunes = {a: ks for a, ks in conteo.items() if len(ks) > 3 or (n_dias >= 2 and len(ks) == n_dias)}

def dato(ic_html, valor, unidad, contexto):
    """Bloque compacto: ícono + valor + unidad en una línea, contexto debajo en gris."""
    return (f"<div class='dato'><div class='val'>{ic_html}<b>{valor}</b><small>{unidad}</small></div>"
            f"<span class='s'>{contexto}</span></div>")


tarjetas = []
for k, f in dias.iterrows():
    propios = [a for a in avisos_por_dia[k] if a not in comunes]
    r = f["t_rango"]
    datos = [
        dato(UI.flecha_viento(f["dir_cumbre"]), f"{f['v_max']:.0f}", "km/h",
             f"{A.nivel_viento_txt(f['v_max'])}, del {UI.dir_largo(f['dir_cumbre'])}"),
        dato(UI.icono("thermometer"), "—" if r is None else f"{UI.num(r[0])} a {UI.num(r[1])}", "°C",
             f"sensación mín. {UI.num(f['wc_min'])} °C"),
        dato(UI.icono("mountain-snow"), UI.mil(f["iso0"]), "m", "nivel de 0 °C"),
    ]
    if hay_pp:
        if pd.notna(f.get("pp", np.nan)):
            nv = f.get("nieve", 0)
            datos.append(dato(UI.icono("droplet"), f"{f['pp']:.1f}", "mm",
                              (f"nieve {nv:.1f} cm, " if nv >= 0.1 else "") + f"nubes {f['nubes']:.0f} %"))
        else:
            datos.append(dato(UI.icono("droplet"), "—", "", "sin datos"))
    avisos_html = ("<div class='d-avisos'>" + "".join(f"<span>{UI.icono(i)}{escape(t)}</span>" for i, t in propios)
                   + "</div>") if propios else ""
    tarjetas.append(
        f"<article class='card dcard{' mejor' if k == ib else ''}'><div class='d-head'>"
        f"<div class='d-cielo'>{UI.icono_emoji(f['icono'])}</div>"
        f"<div class='d-dia'><b>{U.DIAS_L[f['fecha'].weekday()].capitalize()}</b><span>{f['fecha']:%d/%m}</span>"
        + ("<span class='tag-mejor'>Mejor día</span>" if k == ib else "") + "</div>"
        f"<div class='d-estado'>{UI.badge(f['estado'], A.FRASE[f['estado']])}"
        f"<span class='s'>Confianza {f['confianza'].lower()}</span></div>"
        f"<div class='d-ventana'>{escape(A.txt_ventana(f['ventana']).capitalize())}</div></div>"
        f"<div class='d-datos{'' if hay_pp else ' d3'}'>{''.join(datos)}</div>{avisos_html}</article>")

franja = ""
if comunes:
    def dias_txt(ks):
        return "todos los días" if len(ks) == n_dias else ", ".join(
            U.DIAS[dias.loc[x, "fecha"].weekday()] + f" {dias.loc[x, 'fecha']:%d}" for x in ks)
    franja = ("<div class='franja'><span class='t'>Avisos de la semana</span>"
              + "".join(f"<span class='a'>{UI.icono(ic)}<span>{escape(t)}<span class='d'> · {dias_txt(ks)}</span>"
                        f"</span></span>" for (ic, t), ks in comunes.items()) + "</div>")

st.markdown(f"<div class='sec-h'><h3>{UI.icono('cloud-sun')}Próximos días</h3>"
            f"<span class='pill'>{UI.icono('info')}Pronóstico referencial</span></div>"
            f"<div class='dias'>{''.join(tarjetas)}</div>{franja}"
            "<p class='leyenda'>Cada día mira solo la jornada de cumbre (de la salida al regreso, "
            f"{j0:02d}–{j1:02d} h) y el punto más exigente de la ruta. <b>Ventana de buen tiempo</b>: horas seguidas sin "
            "viento fuerte, nieve, lluvia ni nubes cerradas. <b>Congelamiento</b>: altura sobre la que hace menos de "
            "0 °C.</p>", unsafe_allow_html=True)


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
c1.link_button("Compartir por WhatsApp", A.link_whatsapp(A.texto_whatsapp(ruta, dias, f"pronóstico del {act_txt}")),
               width="stretch")
c2.download_button("Descargar ficha (funciona sin internet)",
                   A.ficha_html(ruta, info, dias, tabla_plana(tabla_altitud(mejor["fecha"])), generado),
                   file_name=f"misor_{ruta.lower().replace(' ', '_')}.html", mime="text/html",
                   width="stretch")

st.markdown("<p class='offline'><b>Sin señal en la montaña:</b> descarga la ficha antes de salir; se abre en el "
            "celular sin internet. Para actualizar el pronóstico, ver las pestañas y el mapa necesitas conexión.</p>",
            unsafe_allow_html=True)

with st.expander("Mensaje corto para inReach (mensaje satelital, 160 caracteres)"):
    st.caption("Para que la oficina en Huaraz se lo mande al guía en la montaña por mensaje satelital. "
               "Va abreviado para caber: cima = cumbre, sens = sensación térmica, v = viento, "
               "0C@ = altura de congelamiento.")
    for _, f in dias.iterrows():
        st.code(A.texto_inreach(ruta, f), language=None)

# ------------------------------------------------------------------ pestañas de detalle
st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
tab_alt, tab_hora, tab_mapa, tab_info = st.tabs(["Por altitud", "Hora por hora", "Mapa", "Cómo funciona"])
opciones_dia = list(dias.fecha)


def elegir_dia(clave):
    return st.pills("Día", opciones_dia, default=mejor["fecha"], key=clave, format_func=fecha_larga) or mejor["fecha"]


with tab_alt:
    fecha = elegir_dia("dia_alt")
    filas = tabla_altitud(fecha)
    iso_dia = float(np.nanmedian(iso0[pd.DatetimeIndex(horas).date == fecha]))
    st.markdown("<p class='texto-guia'><b>Valores estimados por el modelo MISOR.</b> En estos campamentos no hay "
                "estaciones meteorológicas. El modelo ve el terreno en cuadros de 3 km, así que la exposición al viento "
                "o lo cerrado del valle en tu campamento pueden cambiar la temperatura real; por eso mostramos rangos. "
                "Contrástalos con lo que observes en el terreno.</p>", unsafe_allow_html=True)
    html = ["<div class='tabla alt'><table><thead><tr><th>Punto</th>"
            + "".join(f"<th>{n}<span class='s'>{a % 24:02d}–{b:02d} h</span></th>" for n, a, b in TRAMOS)
            + "</tr></thead><tbody>"]
    if ex is not None:
        celdas = []
        for n, a, b in TRAMOS:
            c = A.cielo_tramo(ex.iloc[np.where(mascara_tramo(fecha, a, b))[0]])
            celdas.append("<td class='n'>—</td>" if c is None else
                          f"<td><span class='viento'>{UI.icono_emoji(c[0])}<span>{escape(c[1])}</span></span></td>")
        html.append("<tr><td><span class='p'>Cielo en la cumbre</span><span class='s'>Open-Meteo</span></td>" + "".join(celdas) + "</tr>")
    for f, p in zip(filas, reversed(puntos)):
        hielo = (f" <span style='color:{UI.GRAFITO}'>{UI.icono('snowflake', 'sobre el nivel de congelamiento')}</span>"
                 if p["alt"] >= iso_dia else "")
        html.append(f"<tr><td><span class='p'>{escape(p['nombre'])}</span>{hielo}<span class='s num'>{mil(p['alt'])} m</span></td>")
        for n, *_ in TRAMOS:
            v = f[n]
            if v is None:
                html.append("<td class='n'>—</td>")
                continue
            if v[2] > UM["v_malo"]:
                c_v, i_v = UI.ROJO, UI.icono("octagon-x", "viento para no subir")
            elif v[2] > UM["v_reg"]:
                c_v, i_v = UI.OCRE, UI.icono("triangle-alert", "viento para ir con cuidado")
            else:
                c_v, i_v = UI.GRAFITO, ""
            html.append(f"<td class='n'><span class='p'>{UI.num(v[0])} a {UI.num(v[4])} °C</span>"
                        f"<span class='s'>sensación mín. {UI.num(v[1])}°</span>"
                        f"<span class='viento' style='color:{c_v}'>{i_v}{UI.flecha_viento(v[3])}{v[2]:.0f} km/h del {UI.dir_largo(v[3])}</span></td>")
        html.append("</tr>")
    html.append("</tbody></table></div>")
    st.markdown("".join(html), unsafe_allow_html=True)
    st.markdown(
        f"<p class='leyenda'>Rango probable de temperatura y sensación térmica mínima de cada tramo; viento máximo "
        f"en km/h, con la flecha hacia donde sopla. {UI.icono('snowflake')} = el punto queda sobre el nivel de congelamiento del día "
        f"(~{mil(iso_dia)} m). <span style='color:{UI.OCRE}'>{UI.icono('triangle-alert')} con cuidado</span> y "
        f"<span style='color:{UI.ROJO}'>{UI.icono('octagon-x')} no subir</span> marcan el viento sobre los límites. "
        "La temperatura se corrige de la altura del cuadro de 3 km a la altitud real del punto (−6.5 °C cada 1000 m); el viento del modelo es "
        "cerca del suelo, en crestas suele ser mayor.</p>", unsafe_allow_html=True)
    if sol is not None and fecha in sol.index:
        s = sol.loc[fecha]
        uv = f"; radiación solar (índice UV) máxima {s['uv_max']:.0f}, usa lentes oscuros y bloqueador" if pd.notna(s["uv_max"]) else ""
        st.markdown(f"<div class='sol'><span>Sol directo en la cumbre desde ~<b>{s['sale']:%H:%M}</b> "
                    f"(en campamentos y vertientes en sombra llega más tarde); se pone a las <b>{s['pone']:%H:%M}</b>{uv}.</span></div>",
                    unsafe_allow_html=True)

with tab_hora:
    fecha = elegir_dia("dia_hora")
    hidx = pd.DatetimeIndex(horas)
    m = hidx.date == fecha
    hx = list(hidx[m])
    paleta = ["#C3CBD1", "#98A3AC", "#6B7884", "#3B4955", UI.ACENTO][-len(puntos):]  # grises por altitud; la cumbre en acento

    f1 = go.Figure()
    for p, c in zip(puntos, paleta):
        f1.add_trace(go.Scatter(x=hx, y=p["wc"][m], name=f"{p['nombre']} ({p['alt']} m)",
                                line=dict(color=c, width=2.5)))
    f1.add_hline(y=UM["wc_reg"], line=dict(color=UI.OCRE, dash="dash", width=1),
                 annotation_text="con cuidado", annotation_position="bottom right")
    f1.add_vrect(x0=hx[0].replace(hour=j0), x1=hx[0].replace(hour=j1), fillcolor=UI.ACENTO, opacity=0.06,
                 line_width=0, annotation_text="jornada", annotation_position="top left")
    f1.update_layout(height=340, hovermode="x unified",
                     margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2))
    f1.update_xaxes(**HORA_EJE)
    grafico(f1, "Sensación térmica por punto de la ruta (°C)")

    a, b = st.columns(2)
    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=hx, y=cima["v"][m], name="Cumbre · modelo MISOR (cerca del suelo)",
                            line=dict(color=P_, width=3)))
    if ex is not None and ex["v500"].iloc[np.where(m)[0]].notna().any():
        f2.add_trace(go.Scatter(x=hx, y=ex["v500"].iloc[np.where(m)[0]], name="Viento libre a ~5 600 m (Open-Meteo)",
                                line=dict(color=UI.NIEBLA, dash="dot")))
    f2.add_hrect(y0=UM["v_reg"], y1=UM["v_malo"], fillcolor=UI.OCRE, opacity=0.08, line_width=0,
                 annotation_text="con cuidado", annotation_position="top left",
                 annotation_font=dict(color=UI.OCRE, size=12))
    f2.add_hrect(y0=UM["v_malo"], y1=max(120, UM["v_malo"] + 10), fillcolor=UI.ROJO, opacity=0.06,
                 annotation_text="no subir", annotation_position="bottom left",
                 annotation_font=dict(color=UI.ROJO, size=12),
                 line_width=0)
    f2.update_yaxes(range=[0, max(UM["v_malo"] + 15, float(np.nanmax(cima["v"][m])) + 10)])
    f2.update_layout(height=320, hovermode="x unified", margin=dict(l=10, r=10, t=10, b=10),
                     legend=dict(orientation="h", y=-0.25))
    f2.update_xaxes(**HORA_EJE)
    grafico(f2, "Viento (km/h)", a)

    f3 = go.Figure()
    f3.add_trace(go.Scatter(x=hx, y=iso0[m], name="Nivel de congelamiento · MISOR", line=dict(color=P_, width=3)))
    if ex is not None and ex["iso0_om"].iloc[np.where(m)[0]].notna().any():
        f3.add_trace(go.Scatter(x=hx, y=ex["iso0_om"].iloc[np.where(m)[0]], name="Nivel de congelamiento · Open-Meteo",
                                line=dict(color=UI.NIEBLA, dash="dot")))
    for p in puntos:
        f3.add_hline(y=p["alt"], line=dict(color=UI.REGLA, width=1),
                     annotation_text=p["nombre"], annotation_position="top right", annotation_font_size=11,
                     annotation_font_color=UI.GRAFITO)
    f3.update_layout(height=320, hovermode="x unified",
                     margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25))
    f3.update_xaxes(**HORA_EJE)
    grafico(f3, "Congelamiento y altura de tus campos (m)", b)
    st.caption("Si el nivel de congelamiento pasa por encima de tus campos, la nieve se ablanda y aumenta el riesgo de "
               "caída de rocas, hielo y avalanchas: conviene salir más temprano.")

    if ex is not None and ex["lluvia"].iloc[np.where(m)[0]].notna().any():
        e = ex.iloc[np.where(m)[0]]
        f4 = go.Figure()
        f4.add_trace(go.Bar(x=hx, y=e["lluvia"], name="Precipitación (mm/h)", marker_color=UI.ACENTO))
        f4.add_trace(go.Bar(x=hx, y=e["nieve"], name="Nevada (cm/h)", marker_color="#A9C7D6"))
        f4.add_trace(go.Scatter(x=hx, y=e["nubes"], name="Nubosidad (%)", yaxis="y2",
                                line=dict(color=UI.NIEBLA)))
        f4.update_layout(barmode="stack", height=300,
                         hovermode="x unified", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25),
                         yaxis2=dict(overlaying="y", side="right", range=[0, 100], dtick=25, ticksuffix=" %",
                                     showgrid=False, fixedrange=True))
        f4.update_xaxes(**HORA_EJE)
        grafico(f4, "Precipitación y nubes en la cumbre (Open-Meteo)")
    elif demo:
        st.caption("La precipitación, las nubes y el viento en altura solo están disponibles con el pronóstico en vivo.")

    with st.expander("Ver tabla hora por hora (cumbre)"):
        st.dataframe(pd.DataFrame({
            "Hora": [U.etiqueta(h) for h in hx], "Temp. (°C)": np.round(cima["t"][m], 1),
            "Sensación (°C)": np.round(cima["wc"][m], 1), "Viento (km/h)": np.round(cima["v"][m]).astype(int),
            "Viento desde": [UI.dir_largo(d) for d in cima["dir"][m]], "Humedad (%)": np.round(cima["hr"][m]).astype(int),
            "Nivel de congelamiento (m)": np.round(iso0[m], -1).astype(int)}), hide_index=True, width="stretch")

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
                             colorbar=dict(title=dict(text=uni, side="right"), thickness=10, orientation="h", y=-0.08, yanchor="top",
                                           len=0.9), customdata=dem[i0:i1, j0m:j1m],
                             hovertemplate="%{z:.0f} " + uni + "<br>altura del terreno %{customdata:.0f} m<extra></extra>"))
    fig.add_trace(go.Contour(z=dem[i0:i1, j0m:j1m], x=lo, y=la, showscale=False, hoverinfo="skip",
                             contours=dict(start=5000, end=5000, coloring="none"),
                             line=dict(color="#FFFFFF", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=[p["lon"] for p in puntos], y=[p["lat"] for p in puntos], mode="lines+markers+text",
                             text=[p["nombre"] if q in (0, len(puntos) - 1) else "" for q, p in enumerate(puntos)],
                             textposition="middle right",
                             textfont=dict(color=UI.TINTA, size=12, family=UI.FUENTE_UI), line=dict(color=UI.TINTA, width=2.5),
                             marker=dict(size=10, color="white", line=dict(color=UI.TINTA, width=2)),
                             hovertext=[f"{p['nombre']} ({p['alt']} m)<br>{p['t'][k]:.0f} °C · sensación "
                                        f"{p['wc'][k]:.0f} °C · viento {p['v'][k]:.0f} km/h" for p in puntos],
                             hovertemplate="%{hovertext}<extra></extra>"))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=50), showlegend=False)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, range=[la.min(), la.max()], constrain="domain",
                     constraintoward="top", title=None)
    fig.update_xaxes(range=[lo.min(), lo.max()], constrain="domain", title=None)
    grafico(fig)
    st.caption("Mapa a 3 km con relieve sombreado. La línea punteada blanca marca los 5 000 m del terreno.")

with tab_info:
    st.markdown(f"""
**¿De dónde sale este pronóstico?** Tomamos el pronóstico global GFS (cuadros de ~27 km, que no distinguen un valle
de una cumbre) y lo pasamos por **MISOR**, un conjunto de {len(modelo.redes)} redes neuronales (programas de inteligencia artificial) entrenadas con
simulaciones del clima de alta resolución (modelo WRF) a 3 km de la Cordillera Blanca. MISOR devuelve temperatura, humedad y viento cada 3 km, hora por
hora. Es el mismo modelo con el que competimos en la plataforma Kaggle (puntaje {U.SCORE_KAGGLE}: reduce a la mitad el error frente
al promedio histórico; en temperatura, de ~2 °C a ~1 °C).

**¿Qué calculamos nosotros?**
- La temperatura en cada campamento y en la cumbre, corrigiendo del cuadro de 3 km a la altitud real.
- La sensación térmica con el viento (fórmula de Environment Canada).
- El **nivel de congelamiento** (isoterma de 0 °C, la altura sobre la que hace menos de 0 °C) con el propio modelo: en la zona de la ruta comparamos temperatura y altura de cada
  cuadro de 3 km y buscamos la altura donde la temperatura cruza 0 °C.
- La **confianza**: si las redes del modelo coinciden, la confianza es alta; si discrepan, o el día está lejos,
  baja.
- El **semáforo** de cada día, mirando solo la jornada de cumbre ({j0:02d}–{j1:02d} h) y el punto más exigente.

**Lo que cambiamos con los guías.** Entrevistamos a guías de la AGMP (Asociación de Guías de Montaña del Perú) y ajustamos la app con lo que nos dijeron:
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
    c[2].metric("Redes del modelo", len(modelo.redes))

st.markdown(f'<div class="pie">MISOR Andes, Hackathon IA PUCP 2026. Puntaje en Kaggle: {U.SCORE_KAGGLE}. '
            f'<a href="https://github.com/miguelcast27/misor" target="_blank">Código en GitHub</a>.<br>'
            f'Herramienta de apoyo: no reemplaza el criterio de un guía certificado.</div>', unsafe_allow_html=True)
