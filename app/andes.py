"""
MISOR Andes · lógica del producto para guías y andinistas (sin Streamlit, se puede probar en consola).

Todo lo que sale de aquí se basa en la salida del modelo MISOR (temperatura, humedad y viento a 3 km).
Los datos de Open-Meteo (lluvia, nevada, nubes, viento en altura, UV, sol) se muestran APARTE como
complemento: nunca se mezclan con las predicciones del modelo.

Convenciones: campos del modelo (H, 70, 35) con fila 0 = sur; horas en hora de Lima (datetime naive).
"""
from html import escape
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

import utils as U

# ---------------------------------------------------------------- rutas
# (nombre, lat, lon, altitud m). Cumbres: coordenadas publicadas; campamentos: aproximados.
RUTAS = {
    "Laguna 69": dict(
        tipo="Trekking", dificultad="Fácil", dias="1 día", jornada=(6, 16), salida="06:00",
        nota="Caminata de día desde Cebollapampa (Llanganuco). Ideal para aclimatar.",
        puntos=[("Cebollapampa", -9.043, -77.613, 3900), ("Laguna 69", -9.0104, -77.6120, 4600)]),
    "Vallunaraju": dict(
        tipo="Alpinismo", dificultad="F/PD", dias="2 días", jornada=(1, 11), salida="02:00",
        nota="La cumbre de 5000+ más cercana a Huaraz (quebrada Llaca). Buena primera montaña.",
        puntos=[("Laguna Llaca", -9.443, -77.462, 4470), ("Campo morrena", -9.433, -77.452, 5000),
                ("Cumbre", -9.425, -77.445, 5686)]),
    "Nevado Pisco": dict(
        tipo="Alpinismo", dificultad="PD", dias="3 días", jornada=(1, 11), salida="01:00",
        nota="El nevado más popular de la Cordillera Blanca, desde Llanganuco.",
        puntos=[("Cebollapampa", -9.043, -77.613, 3900), ("Refugio Perú", -9.0296, -77.6296, 4665),
                ("Campo morrena", -9.0233, -77.6419, 4900), ("Cumbre", -9.0118, -77.6311, 5752)]),
    "Ishinca": dict(
        tipo="Alpinismo", dificultad="PD", dias="3 días", jornada=(1, 11), salida="02:00",
        nota="Valle Ishinca, desde Collón. Se combina con Urus y Tocllaraju.",
        puntos=[("Campo base Ishinca", -9.395, -77.470, 4350), ("Campo alto", -9.383, -77.445, 5000),
                ("Cumbre", -9.374, -77.429, 5530)]),
    "Chopicalqui": dict(
        tipo="Alpinismo", dificultad="PD+", dias="4 días", jornada=(0, 11), salida="00:00",
        nota="Ruta suroeste desde Llanganuco. Larga y expuesta al viento en la arista.",
        puntos=[("Campo base", -9.065, -77.620, 4300), ("Campo morrena", -9.070, -77.605, 4850),
                ("Campo 1", -9.075, -77.595, 5400), ("Cumbre", -9.083, -77.583, 6354)]),
    "Alpamayo": dict(
        tipo="Alpinismo", dificultad="AD/D", dias="5–6 días", jornada=(0, 12), salida="00:00",
        nota="Ruta francesa (cara suroeste) desde Cashapampa por Santa Cruz.",
        puntos=[("Campo base", -8.866, -77.680, 4300), ("Campo morrena", -8.870, -77.668, 4900),
                ("Campo collado", -8.873, -77.656, 5450), ("Cumbre", -8.875, -77.654, 5947)]),
    "Huascarán Sur": dict(
        tipo="Alpinismo", dificultad="PD+/AD", dias="5–6 días", jornada=(0, 12), salida="00:00",
        nota="La cumbre más alta del Perú, por la Garganta desde Musho.",
        puntos=[("Refugio Don Bosco", -9.1387, -77.6353, 4650), ("Campo 1", -9.129, -77.624, 5300),
                ("Garganta (Campo 2)", -9.118, -77.612, 5850), ("Cumbre", -9.1217, -77.6042, 6768)]),
}

# Umbrales por defecto (se pueden cambiar en Ajustes), calibrados con las entrevistas a guías de la AGMP:
#  · el frío casi no decide: se sube con equipo para −20 a −30 °C, así que solo alerta el frío extremo;
#  · lo que manda es la nevada o la lluvia en la parte alta ("de 4 500 m para arriba ya son nevadas");
#  · el viento tolerable baja con la altitud (15–20 km/h se sube en el Vallunaraju; en el Huascarán,
#    sobre 6 000 m, esa ventisca lleva la sensación a −30 °C).
#  Calibración con 4 guías (Wilder, Alberto Hung, Antonio Simangas, Rodolfo):
#  · viento: se sigue hasta 25 km/h y se para en 30 (Rodolfo y Wilder coinciden);
#  · frío con viento: Rodolfo no sale con −20 a −25 °C; Wilder y Antonio manejan −25 a −30 °C con buen equipo;
#  · nevada: 3–5 cm ya complica y la intensa hace abortar de una; la ligera y pasajera, se sigue (Wilder, Alberto).
UMBRALES = {
    "Alpinismo": dict(wc_malo=-30.0, wc_reg=-22.0, v_malo=30.0, v_reg=25.0, pp_malo=5.0, pp_reg=1.0,
                      nieve_malo=3.0, nieve_reg=1.0, nieve_h_malo=1.0, nieve_h_reg=0.3),
    "Trekking": dict(wc_malo=-15.0, wc_reg=-8.0, v_malo=50.0, v_reg=30.0, pp_malo=8.0, pp_reg=2.0,
                     nieve_malo=4.0, nieve_reg=1.5, nieve_h_malo=1.5, nieve_h_reg=0.5),
}


def umbrales_ruta(ruta):
    """Umbrales por defecto de una ruta: el viento tolerado baja cuanto más alta es la cumbre."""
    info = RUTAS[ruta]
    um = dict(UMBRALES[info["tipo"]])
    if info["tipo"] == "Alpinismo":
        cima = info["puntos"][-1][3]
        um["v_reg"], um["v_malo"] = (20.0, 30.0) if cima >= 6000 else (25.0, 30.0)
    return um
ORDEN = {"Bueno": 0, "Regular": 1, "Malo": 2}
EMOJI = {"Bueno": "🟢", "Regular": "🟡", "Malo": "🔴"}
FRASE = {"Bueno": "Buen día para subir", "Regular": "Se puede, con cuidado", "Malo": "Mejor no subir"}
PUNTOS_CARD = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]


# ---------------------------------------------------------------- pronóstico por punto de la ruta
def pronostico_ruta(ruta, C, D, lat, lon, dem):
    """Para cada punto de la ruta: temperatura corregida por altitud, sensación térmica, viento (km/h),
    dirección, humedad y dispersión del ensamble. Devuelve lista de dicts (de abajo hacia arriba)."""
    out = []
    for nombre, la, lo, alt in RUTAS[ruta]["puntos"]:
        alt_dem = float(U.bilineal_punto(dem, lat, lon, la, lo))
        t = U.corregir_altitud(U.bilineal_punto(C["T"], lat, lon, la, lo), alt, alt_dem)
        v = U.bilineal_punto(C["VEL"], lat, lon, la, lo)
        u_, v_ = U.bilineal_punto(C["U"], lat, lon, la, lo), U.bilineal_punto(C["V"], lat, lon, la, lo)
        out.append(dict(
            nombre=nombre, lat=la, lon=lo, alt=alt, alt_dem=alt_dem, t=t, v=v,
            dir=direccion(u_, v_), hr=U.bilineal_punto(C["RH"], lat, lon, la, lo),
            wc=U.sensacion_termica(t, v),
            sd_t=None if D is None else U.bilineal_punto(D[..., 1], lat, lon, la, lo)))
    return out


def direccion(u, v):
    """Desde dónde sopla el viento (convención meteorológica), en puntos cardinales."""
    ang = (np.degrees(np.arctan2(-np.asarray(u), -np.asarray(v))) + 360) % 360
    return np.array(PUNTOS_CARD)[(((ang + 22.5) // 45) % 8).astype(int)]


def isoterma_cero(T, dem, lat, lon, puntos, margen=8):
    """Altitud de la isoterma de 0 °C por hora, calculada con el propio modelo: en la zona de la ruta,
    ajusta T = a + b·altura con todos los píxeles de 3 km y despeja la altura donde T = 0."""
    ii = [U.indice_cercano(lat, lon, p[1], p[2]) for p in puntos]
    i0, i1 = max(min(i for i, _ in ii) - margen, 0), min(max(i for i, _ in ii) + margen + 1, len(lat))
    j0, j1 = max(min(j for _, j in ii) - margen, 0), min(max(j for _, j in ii) + margen + 1, len(lon))
    z = dem[i0:i1, j0:j1].ravel()
    Tz = T[:, i0:i1, j0:j1].reshape(len(T), -1)
    zc = z - z.mean()
    b = (Tz - Tz.mean(1, keepdims=True)) @ zc / (zc @ zc)
    a = Tz.mean(1) - b * z.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        z0 = np.where(b < -1e-4, -a / b, np.nan)
    return np.clip(z0, 2500, 7000)


# ---------------------------------------------------------------- complemento Open-Meteo
def extras_montana(lat, lon, times):
    """Lluvia, nevada, nubes, tormenta, viento en altura (500 hPa ≈ 5 600 m), UV y sol en la cumbre.
    Complemento de Open-Meteo: se muestra aparte, no entra al modelo."""
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": lat, "longitude": lon, "timezone": "GMT", "past_days": 1, "forecast_days": 7,
        "hourly": "precipitation,snowfall,cloud_cover,weather_code,freezing_level_height,uv_index,"
                  "wind_speed_500hPa,wind_direction_500hPa,precipitation_probability",
        "daily": "sunrise,sunset,uv_index_max", "wind_speed_unit": "kmh"})
    r.raise_for_status()
    js = r.json()
    h = js["hourly"]
    df = pd.DataFrame({
        "t": pd.to_datetime(h["time"]).strftime("%Y%m%d%H"), "lluvia": h["precipitation"],
        "nieve": h["snowfall"], "nubes": h["cloud_cover"], "codigo": h["weather_code"],
        "iso0_om": h["freezing_level_height"], "uv": h["uv_index"], "v500": h["wind_speed_500hPa"],
        "d500": h["wind_direction_500hPa"], "prob": h.get("precipitation_probability")}).set_index("t")
    d = js["daily"]
    sol = pd.DataFrame({"fecha": pd.to_datetime(d["time"]).date,
                        "sale": pd.to_datetime(d["sunrise"]) - pd.Timedelta(hours=5),
                        "pone": pd.to_datetime(d["sunset"]) - pd.Timedelta(hours=5),
                        "uv_max": d["uv_index_max"]}).set_index("fecha")
    return df.reindex(list(times)), sol


# ---------------------------------------------------------------- evaluación por día
def evaluar_dias(horas, puntos, iso0, ex=None, um=None, jornada=(1, 11)):
    """Un resumen por día, mirando solo las horas de la jornada de cumbre (p. ej. 01–11 h).
    Manda el peor punto de la ruta. Devuelve un DataFrame con estado, motivos y cifras clave."""
    horas = pd.DatetimeIndex(horas)
    um = um or UMBRALES["Alpinismo"]
    alto = puntos[-1]
    wc_min_ruta = np.min([p["wc"] for p in puntos], 0)
    v_max_ruta = np.max([p["v"] for p in puntos], 0)
    filas = []
    for fecha in sorted(set(horas.date)):
        m_dia = horas.date == fecha
        m = m_dia & (horas.hour >= jornada[0]) & (horas.hour <= jornada[1])
        if m.sum() < 4:                      # día incompleto (empieza tarde o termina pronto)
            continue
        idx = np.where(m)[0]
        wc, vmax = float(wc_min_ruta[m].min()), float(v_max_ruta[m].max())
        motivos, estado = [], "Bueno"

        def sube(nuevo, texto):
            nonlocal estado
            motivos.append(texto)
            if ORDEN[nuevo] > ORDEN[estado]:
                estado = nuevo

        if wc < um["wc_malo"]:
            sube("Malo", f"frío extremo (sensación {wc:.0f} °C)")
        elif wc < um["wc_reg"]:
            sube("Regular", f"mucho frío (sensación {wc:.0f} °C)")
        if vmax > um["v_malo"]:
            sube("Malo", f"viento fuerte ({vmax:.0f} km/h)")
        elif vmax > um["v_reg"]:
            sube("Regular", f"viento moderado ({vmax:.0f} km/h)")

        # Noche templada (entrevista a Antonio Simangas): si la noche previa al ataque no enfría el campo alto,
        # la nieve no se congela bien y se debilitan los puentes sobre grietas y las pendientes nevadas.
        noche_templada = None
        if len(puntos) >= 3:
            campo = puntos[-2]
            ini = pd.Timestamp(fecha) - pd.Timedelta(hours=4)          # 20:00 del día anterior
            mn = (horas >= ini) & (horas < pd.Timestamp(fecha) + pd.Timedelta(hours=max(jornada[0], 1)))
            if mn.sum() >= 4:
                t_noche = float(campo["t"][mn].min())
                z0_noche = float(np.nanmedian(iso0[mn]))
                if t_noche > 0 or z0_noche > campo["alt"] + 150:
                    noche_templada = dict(campo=campo["nombre"], t=t_noche, iso0=z0_noche)
                    sube("Regular", f"noche templada en {campo['nombre']} (mín. {t_noche:.0f} °C): la nieve pudo "
                                    "no congelar; ojo con puentes de nieve y pendientes")

        # Noche húmeda en los campamentos (humedad del propio modelo MISOR): con el aire casi saturado se forma
        # neblina o escarcha y el equipo amanece mojado; no cambia el semáforo, solo avisa.
        humedad_campo = None
        mh = (horas >= pd.Timestamp(fecha) - pd.Timedelta(hours=4)) & \
             (horas < pd.Timestamp(fecha) + pd.Timedelta(hours=max(jornada[0], 1)))
        if mh.sum() >= 3:
            for campo in puntos[:-1]:
                horas_hum = int((campo["hr"][mh] >= 90).sum())
                if horas_hum >= 3 and (humedad_campo is None or horas_hum > humedad_campo["horas"]):
                    humedad_campo = dict(campo=campo["nombre"], horas=horas_hum, hr=float(campo["hr"][mh].max()))
            if humedad_campo:
                motivos.append(f"noche húmeda en {humedad_campo['campo']} (humedad {humedad_campo['hr']:.0f} %): "
                               "posible neblina o escarcha, protege el equipo del agua")

        fila = dict(fecha=fecha, estado=estado, wc_min=wc, v_max=vmax, noche_templada=noche_templada,
                    humedad_campo=humedad_campo,
                    t_min_cumbre=float(alto["t"][m].min()), t_max_cumbre=float(alto["t"][m_dia].max()),
                    dir_cumbre=pd.Series(alto["dir"][m]).mode().iat[0], iso0=float(np.nanmedian(iso0[m])),
                    sd_t=None if alto["sd_t"] is None else float(np.mean(alto["sd_t"][m])))
        if ex is not None and ex["lluvia"].notna().iloc[idx].any():
            e, ed = ex.iloc[idx], ex.iloc[np.where(m_dia)[0]]
            pp = float(e["lluvia"].fillna(0).sum())
            nieve = float(e["nieve"].fillna(0).sum())
            tarde = ex.iloc[np.where(m_dia & (horas.hour >= 12) & (horas.hour <= 19))[0]]
            tormenta = bool((ed["codigo"].fillna(0) >= 95).any())
            v500 = float(e["v500"].max()) if e["v500"].notna().any() else np.nan
            # Nevada en la parte alta: lo que más decide según los guías, por total y por intensidad
            nv = e["nieve"].fillna(0).to_numpy()
            nieve_h = float(nv.max()) if len(nv) else 0.0
            pasajera = bool(nieve > 0 and nv[-max(len(nv) // 3, 1):].sum() < 0.1)
            if alto["alt"] >= 4500:
                if nieve_h >= um.get("nieve_h_malo", 1.0) or nieve >= um.get("nieve_malo", 3.0):
                    sube("Malo", f"nevada intensa en la parte alta ({nieve:.1f} cm; hasta {nieve_h:.1f} cm/h)")
                elif nieve_h >= um.get("nieve_h_reg", 0.3) or nieve >= um.get("nieve_reg", 1.0):
                    sube("Regular", f"nevada ligera en la parte alta ({nieve:.1f} cm)"
                                    + ("; parece pasajera" if pasajera else ""))
            if pp >= um["pp_malo"]:
                sube("Malo", f"precipitación ({pp:.1f} mm en la jornada)")
            elif pp >= um["pp_reg"]:
                sube("Regular", f"algo de precipitación ({pp:.1f} mm)")
            # Ventisca (entrevista a Wilder): nieve + viento llenan las canaletas, tapan la huella y la ruta no se ve
            nv_h = e["nieve"].fillna(0).to_numpy()
            v_h = alto["v"][m]
            ventisca = bool(np.any((nv_h >= 0.3) & (v_h >= 20)))
            if np.any((nv_h >= 1.0) & (v_h >= 30)):
                sube("Malo", "ventisca: la nieve con viento tapa la huella y llena las canaletas")
            elif ventisca:
                sube("Regular", "posible ventisca: la ruta puede no verse")
            # Baja visibilidad (Wilder, Antonio): nubes cerradas con nieve o lluvia en la jornada
            nb = e["nubes"].fillna(0).to_numpy()
            pr = (e["nieve"].fillna(0) + e["lluvia"].fillna(0)).to_numpy()
            baja_vis = bool(((nb >= 85) & (pr >= 0.2)).sum() >= 2)
            if baja_vis:
                sube("Regular", "baja visibilidad: nubes cerradas con precipitación, la ruta puede no distinguirse")
            if tormenta:
                sube("Malo", "posible tormenta eléctrica")
            if alto["alt"] >= 5000 and np.isfinite(v500):
                if v500 > um["v_malo"] + 20:
                    sube("Malo", f"viento muy fuerte en altura ({v500:.0f} km/h a ~5 600 m)")
                elif v500 > um["v_malo"]:
                    sube("Regular", f"viento fuerte en altura ({v500:.0f} km/h a ~5 600 m)")
            fila.update(pp=pp, nieve=nieve, nubes=float(e["nubes"].mean()), v500=v500, tormenta=tormenta, ventisca=ventisca,
                        baja_vis=baja_vis, nieve_h=nieve_h,
                        pp_tarde=float(tarde["lluvia"].fillna(0).sum()),
                        prob=float(ed["prob"].max()) if ed["prob"].notna().any() else np.nan,
                        uv=float(ed["uv"].max()) if ed["uv"].notna().any() else np.nan)
        fila["ventana"] = ventana_buen_tiempo(horas[m], alto["v"][m], None if ex is None else ex.iloc[idx], um)
        rng = rango_temp(alto, m)
        fila["t_rango"] = rng
        fila["estado"], fila["motivos"] = estado, motivos
        fila["icono"] = icono(fila)
        filas.append(fila)
    df = pd.DataFrame(filas)
    if len(df):
        df["confianza"] = [confianza(r.sd_t, k) for k, r in enumerate(df.itertuples())]
    return df


def icono(f):
    if f.get("tormenta"):
        return "⛈️"
    if f.get("ventisca"):
        return "🌬️❄️"
    if f.get("nieve", 0) >= 1:
        return "🌨️"
    if f.get("pp", 0) >= 1:
        return "🌧️"
    n = f.get("nubes")
    if n is None or not np.isfinite(n):
        return "🌬️" if f["v_max"] > 30 else "🏔️"
    return "☀️" if n < 30 else "🌤️" if n < 60 else "☁️"


def confianza(sd_t, dia):
    """Confianza del pronóstico: crece el desacuerdo entre las redes del ensamble y los días de anticipación."""
    s = (0.0 if sd_t is None else sd_t) + 0.35 * dia
    return "Alta" if s < 0.9 else "Media" if s < 1.8 else "Baja"


def malas_horas(v, e, um):
    """Por hora: None si está bien, o el motivo (nieve, lluvia, nubes cerradas, viento) si no."""
    out = []
    for k in range(len(v)):
        r = None
        if e is not None and k < len(e):
            fila = e.iloc[k]
            if (fila["nieve"] or 0) >= 0.3:
                r = "nieve"
            elif (fila["lluvia"] or 0) >= 0.5:
                r = "lluvia"
            elif (fila["nubes"] or 0) >= 85:
                r = "nubes cerradas"
        if r is None and v[k] >= um["v_reg"]:
            r = "viento"
        out.append(r)
    return out


def ventana_buen_tiempo(hrs, v, e, um):
    """Ventana de buen tiempo dentro de la jornada (entrevista a Wilder: "tenemos chance hasta las 10, 11 de la
    mañana con buen clima"). Devuelve dict(inicio, fin, despues) con horas 'HH:00', o None si no hay ninguna."""
    malas = malas_horas(np.asarray(v), e, um)
    mejor, ini = (0, None, None), None
    for k, r in enumerate(malas + ["fin"]):
        if r is None and ini is None:
            ini = k
        elif r is not None and ini is not None:
            if k - ini > mejor[0]:
                mejor = (k - ini, ini, k)
            ini = None
    largo, a, b = mejor
    if not largo:
        return None
    hrs = list(hrs)
    fin_txt = f"{(hrs[b - 1].hour + 1) % 24:02d}:00"
    return dict(inicio=f"{hrs[a].hour:02d}:00", fin=fin_txt, completa=(a == 0 and b == len(malas)),
                despues=malas[b] if b < len(malas) else None, antes=malas[a - 1] if a > 0 else None)


def rango_temp(p, m, margen=2.0):
    """Rango honesto de temperatura (entrevista a Alberto Hung: "manejarlo por rangos"): mínima y máxima del modelo
    en las horas, más la discrepancia del ensamble y un margen por el microclima que no se ve a 3 km."""
    t = p["t"][m]
    if not len(t):
        return None
    sd = 0.0 if p["sd_t"] is None else float(np.mean(p["sd_t"][m]))
    return float(np.floor(t.min() - sd - margen)), float(np.ceil(t.max() + sd + margen))


def txt_ventana(w):
    if w is None:
        return "sin ventana de buen tiempo en la jornada"
    if w["completa"]:
        return f"buen tiempo toda la jornada ({w['inicio']}–{w['fin']})"
    t = f"buen tiempo de {w['inicio']} a {w['fin']}"
    if w["despues"]:
        t += f"; después {w['despues']}"
    if w["antes"]:
        t = f"{w['antes']} al inicio; " + t
    return t


def cielo_tramo(e):
    """Estado del cielo en un tramo de horas (Open-Meteo en la cumbre): ícono y texto corto."""
    if e is None or not len(e) or e["nubes"].isna().all():
        return None
    nieve, lluvia, nubes = float(e["nieve"].fillna(0).sum()), float(e["lluvia"].fillna(0).sum()), float(e["nubes"].mean())
    if (e["codigo"].fillna(0) >= 95).any():
        return "⛈️", "tormenta"
    if nieve >= 0.5:
        return "🌨️", f"nieve {nieve:.1f} cm"
    if lluvia >= 0.5:
        return "🌧️", f"lluvia {lluvia:.1f} mm"
    if nubes < 25:
        return "✨", "despejado"
    if nubes < 60:
        return "⛅", "parcial"
    return "☁️", "nublado"


def mejor_dia(dias):
    if not len(dias):
        return None
    cand = dias.assign(o=dias.estado.map(ORDEN), p=dias.get("pp", pd.Series(0, index=dias.index)).fillna(0))
    return cand.sort_values(["o", "p", "v_max", "wc_min"], ascending=[True, True, True, False]).index[0]


NIVEL_DIF = {"Fácil": 0, "F/PD": 1, "PD": 2, "PD+": 3, "PD+/AD": 4, "AD/D": 5}


def plan_b(ruta, fecha, otras):
    """Plan B (entrevistas: "el pronóstico es por sector, no por montaña"): si la ruta elegida no se ve bien ese día,
    otras rutas del mismo tipo que ese mismo día se ven mejor. `otras` = {ruta: DataFrame de evaluar_dias}.
    Devuelve una lista de dicts ordenada de mejor a peor (vacía si no hay nada mejor)."""
    tipo = RUTAS[ruta]["tipo"]
    out = []
    for r, d in otras.items():
        if r == ruta or RUTAS[r]["tipo"] != tipo or d is None or not len(d):
            continue
        f = d[d.fecha == fecha]
        if not len(f):
            continue
        f = f.iloc[0]
        mas_dificil = NIVEL_DIF.get(RUTAS[r]["dificultad"], 0) > NIVEL_DIF.get(RUTAS[ruta]["dificultad"], 0)
        out.append(dict(ruta=r, estado=f["estado"], ventana=f["ventana"], pp=f.get("pp", np.nan),
                        dificultad=RUTAS[r]["dificultad"], cima=RUTAS[r]["puntos"][-1][3], mas_dificil=mas_dificil))
    return sorted(out, key=lambda x: (ORDEN[x["estado"]], x["mas_dificil"], 0 if pd.isna(x["pp"]) else x["pp"]))


def frase_dia(f):
    if not f["motivos"]:
        return "Sin alertas: frío y viento dentro de lo normal para la altura."
    return "Ojo con: " + ", ".join(f["motivos"]) + "."


def nivel_viento_txt(v):
    return "fuerte" if v >= 50 else "moderado" if v >= 30 else "suave" if v >= 15 else "calma"


# ---------------------------------------------------------------- compartir y llevar sin señal
def texto_whatsapp(ruta, dias, fecha_txt):
    lin = [f"🏔️ *MISOR · {ruta}* ({fecha_txt})"]
    for _, f in dias.iterrows():
        extra = f" · 💧{f['pp']:.0f} mm" if "pp" in f and pd.notna(f.get("pp")) else ""
        lin.append(f"{EMOJI[f['estado']]} {U.DIAS[f['fecha'].weekday()]} {f['fecha'].strftime('%d/%m')}: "
                   f"cumbre {round(f['t_min_cumbre']):d}°C (sensación {round(f['wc_min']):d}°C), "
                   f"viento {nivel_viento_txt(f['v_max'])}{extra} · {txt_ventana(f.get('ventana'))}")
    lin.append("Pronóstico a 3 km · misorapp.streamlit.app")
    return "\n".join(lin)


def texto_inreach(ruta, f):
    """Resumen de un día en ≤160 caracteres para mandarlo por inReach (entrevista a Wilder: el pronóstico llega a la
    montaña por mensajes satelitales desde la oficina de Huaraz)."""
    w = f.get("ventana")
    ven = f"ok {w['inicio'][:2]}-{w['fin'][:2]}h" if w else "sin ventana"
    nv = f" nieve{f['nieve']:.0f}cm" if pd.notna(f.get("nieve", np.nan)) and f.get("nieve", 0) >= 0.5 else ""
    t = (f"{ruta[:14]} {f['fecha'].strftime('%d/%m')}: {f['estado'].upper()} {ven} cima{round(f['t_min_cumbre']):d}C "
         f"sens{round(f['wc_min']):d}C v{round(f['v_max']):d}kmh{nv} 0C@{round(f['iso0'], -2):.0f}m")
    return t[:160]


def link_whatsapp(texto):
    return "https://wa.me/?text=" + quote(texto)


def ficha_html(ruta, info, dias, tabla_alt, generado):
    """Ficha de una página que se abre en el celular SIN internet (HTML con estilos incluidos)."""
    tarjetas = []
    for _, f in dias.iterrows():
        color = U.COLOR_ESTADO[f["estado"]]
        lluvia = (f"<div>💧 {f['pp']:.1f} mm · ☁️ {f['nubes']:.0f}%</div>"
                  if "pp" in f and pd.notna(f.get("pp")) else "")
        tarjetas.append(
            f"<div class='c' style='border-top:6px solid {color}'><b>{U.DIAS_L[f['fecha'].weekday()].capitalize()} "
            f"{f['fecha'].strftime('%d/%m')}</b><div class='i'>{f['icono']}</div>"
            f"<div class='e' style='color:{color}'>{FRASE[f['estado']]}</div>"
            f"<div>⏱️ {escape(txt_ventana(f.get('ventana')).capitalize())}</div>"
            f"<div>🌡️ Cumbre {f['t_rango'][0]:.0f} a {f['t_rango'][1]:.0f}° / sens. mín. {f['wc_min']:.0f}°</div>"
            f"<div>💨 Viento {nivel_viento_txt(f['v_max'])} ({f['dir_cumbre']})</div>{lluvia}"
            f"<div>🧊 0 °C a {f['iso0']:.0f} m</div><div class='m'>{escape(frase_dia(f))}</div></div>")
    filas = "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in r) + "</tr>"
                    for r in tabla_alt.itertuples(index=False))
    cab = "".join(f"<th>{escape(str(c))}</th>" for c in tabla_alt.columns)
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MISOR · {escape(ruta)}</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;color:#1E293B;background:#F8FAFC}}
h1{{color:#1E3A5F;margin:0 0 4px}}.s{{color:#64748B;font-size:.9rem}}.g{{display:grid;
grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px;margin:14px 0}}.c{{background:#fff;
border-radius:12px;padding:12px;box-shadow:0 1px 3px #0002;font-size:.92rem;line-height:1.5}}.i{{font-size:2rem}}
.e{{font-weight:700}}.m{{color:#475569;font-size:.85rem;margin-top:4px}}table{{border-collapse:collapse;
width:100%;background:#fff;font-size:.85rem}}td,th{{border:1px solid #E2E8F0;padding:6px;text-align:center}}
th{{background:#1E3A5F;color:#fff}}.w{{overflow-x:auto}}</style></head><body>
<h1>🏔️ {escape(ruta)}</h1><div class="s">{escape(info['tipo'])} · {escape(info['dificultad'])} ·
{escape(info['dias'])} · jornada de cumbre {info['jornada'][0]:02d}–{info['jornada'][1]:02d} h<br>
Generado: {escape(generado)} (hora de Lima) · modelo MISOR a 3 km</div>
<div class="g">{''.join(tarjetas)}</div><h3>Por altitud (mejor día)</h3>
<div class="w"><table><tr>{cab}</tr>{filas}</table></div>
<p class="s">Herramienta de apoyo: no reemplaza el criterio de un guía certificado. Lluvia, nubes y viento en
altura: Open-Meteo. Temperatura, humedad y viento cerca del suelo: modelo MISOR.</p></body></html>"""
