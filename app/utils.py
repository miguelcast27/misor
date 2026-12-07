"""
MISOR · funciones compartidas de la app unificada (app_misor.py).

Sin dependencias de Streamlit: todo aquí es numpy/pandas/requests puro, para poder probarlo
desde la línea de comandos. Convenciones:
  - Salida del modelo Y: (H, 70, 35, 4) = [RH %, T K, U m/s, V m/s], fila 0 = SUR, columna 0 = oeste.
  - GFS X: (H, 17, 13, 4), fila 0 = NORTE.
  - times: 'YYYYMMDDHH' en UTC. Lima = UTC-5 (sin horario de verano).
"""
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS

# ---------------------------------------------------------------- configuración
APP = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(APP)
DEMO_PATH = os.path.join(RAIZ, "data", "test.npz")

DEMO_DEFAULT = os.environ.get("MISOR_DEMO", "0") == "1"
CACHE_HOURS = float(os.environ.get("MISOR_CACHE_HOURS", "1"))
FORECAST_HOURS = int(os.environ.get("MISOR_FORECAST_HOURS", "48"))

SCORE_KAGGLE = "0.48453"
GRADIENTE = 6.5 / 1000          # °C por metro (gradiente estándar)

# Paleta (SDD §5.3)
COLORES = {
    "primario": "#1E3A5F", "acento": "#38BDF8", "fondo": "#F8FAFC", "texto": "#1E293B",
    "alerta": "#EF4444", "exito": "#22C55E", "regular": "#F59E0B",
}
COLOR_ESTADO = {"Bueno": COLORES["exito"], "Regular": COLORES["regular"], "Malo": COLORES["alerta"]}

# ---------------------------------------------------------------- lugares (SDD §6.2)
LOCALIDADES = {
    "Huaraz": (-9.5300, -77.5280, "Capital de Áncash"),
    "Carhuaz": (-9.2810, -77.6440, "Valle"),
    "Yungay": (-9.1390, -77.7450, "Valle"),
    "Caraz": (-9.0470, -77.8130, "Valle"),
    "Recuay": (-9.7220, -77.4540, "Sur de Huaraz"),
    "Chacas": (-9.1600, -77.3690, "Vertiente oriental"),
    "Nevado Huascarán": (-9.1220, -77.6040, "6768 m (cumbre)"),
    "Laguna 69": (-9.0120, -77.6020, "4600 m"),
}

# ---------------------------------------------------------------- rutas (SDD §6.3)
# Trazado real de cada ruta (nombre, lat, lon, altitud m). Fuentes: Wikipedia y SummitPost;
# los marcados "aprox." son coordenadas aproximadas. Los niveles de altitud del SDD se ubican
# sobre este trazado interpolando por altitud.
_TRAZADOS = {
    "Laguna 69": [
        ("Cebollapampa", -9.043, -77.613, 3800),
        ("Laguna 69", -9.0104, -77.6120, 4600),
    ],
    "Nevado Pisco": [
        ("Cebollapampa", -9.043, -77.613, 3900),
        ("Refugio Perú", -9.0296, -77.6296, 4665),
        ("Campamento morrena", -9.0233, -77.6419, 4900),
        ("Cumbre Pisco Oeste", -9.0118, -77.6311, 5752),
    ],
    "Huascarán Sur": [
        ("Musho", -9.1674, -77.6709, 3000),
        ("Refugio Don Bosco", -9.1387, -77.6353, 4650),
        ("Campo 1", -9.129, -77.624, 5300),
        ("Campo 2 / Garganta", -9.118, -77.612, 5850),
        ("Cumbre Sur", -9.1217, -77.6042, 6768),
    ],
}
NIVELES_RUTA = {
    "Laguna 69": [3800, 4000, 4300, 4600],
    "Nevado Pisco": [4200, 4600, 5000, 5400, 5752],
    "Huascarán Sur": [4300, 4800, 5200, 5800, 6300, 6768],
}
RUTAS = list(NIVELES_RUTA)


def puntos_ruta(ruta):
    """Lista de (nombre, lat, lon, altitud) para cada nivel del SDD, ubicado sobre el trazado real."""
    tr = _TRAZADOS[ruta]
    alts = np.array([p[3] for p in tr], float)
    las = np.array([p[1] for p in tr], float)
    los = np.array([p[2] for p in tr], float)
    out = []
    for alt in NIVELES_RUTA[ruta]:
        la, lo = float(np.interp(alt, alts, las)), float(np.interp(alt, alts, los))
        cerca = [p[0] for p in tr if abs(p[3] - alt) <= 100]
        nombre = f"{cerca[0]} · {alt} m" if cerca else f"{alt} m"
        out.append((nombre, la, lo, alt))
    return out


# ---------------------------------------------------------------- conversiones
def k_a_c(t_k):
    return np.asarray(t_k) - 273.15


def velocidad_ms(u, v):
    return np.hypot(u, v)


def ms_a_kmh(v_ms):
    return np.asarray(v_ms) * 3.6


def campos(Y):
    """Separa la salida del modelo en T (°C), HR (%), viento (km/h), U y V (m/s)."""
    return {
        "T": k_a_c(Y[..., 1]),
        "RH": Y[..., 0],
        "VEL": ms_a_kmh(velocidad_ms(Y[..., 2], Y[..., 3])),
        "U": Y[..., 2],
        "V": Y[..., 3],
    }


def sensacion_termica(t_c, v_kmh):
    """Wind chill de Environment Canada (SDD §6.4). Solo aplica si T ≤ 10 °C y V > 4.8 km/h."""
    t_c = np.asarray(t_c, float)
    v = np.maximum(np.asarray(v_kmh, float), 0.0)
    vp = v ** 0.16
    wc = 13.12 + 0.6215 * t_c - 11.37 * vp + 0.3965 * t_c * vp
    return np.where((t_c <= 10) & (v > 4.8), wc, t_c)


def corregir_altitud(t_modelo, alt_real, alt_dem):
    """T_corregida = T_modelo − 6.5 × (altitud_real − altitud_DEM) / 1000."""
    return np.asarray(t_modelo) - GRADIENTE * (alt_real - alt_dem)


def nivel_viento(v_kmh, medio=20.0, alto=40.0):
    """El viento es la variable menos precisa del modelo (SDD §13): se muestra como nivel."""
    v = np.asarray(v_kmh)
    return np.where(v >= alto, "Alto", np.where(v >= medio, "Medio", "Bajo"))


def clasificar(wc, v_kmh, wc_malo=-15.0, wc_regular=-5.0, v_malo=60.0, v_regular=40.0):
    """Condiciones de montaña (SDD §6.4): Malo / Regular / Bueno."""
    wc, v = np.asarray(wc), np.asarray(v_kmh)
    est = np.full(wc.shape, "Bueno", dtype=object)
    est[(wc < wc_regular) | (v > v_regular)] = "Regular"
    est[(wc < wc_malo) | (v > v_malo)] = "Malo"
    return est


def mejor_ventana(estados, aceptables=("Bueno",)):
    """Racha más larga de horas aceptables: (duración, índice_inicio, índice_fin)."""
    mejor, ini = (0, None, None), None
    for k, e in enumerate(list(estados) + ["__fin__"]):
        if e in aceptables and ini is None:
            ini = k
        elif e not in aceptables and ini is not None:
            if k - ini > mejor[0]:
                mejor = (k - ini, ini, k - 1)
            ini = None
    return mejor


# ---------------------------------------------------------------- mapas
def sombreado(dem, dx=3000.0, azimut=315, altura_sol=45):
    """Relieve sombreado (hillshade) del DEM, en [0, 1]: da contexto de valles y cumbres bajo los mapas."""
    gy, gx = np.gradient(np.asarray(dem, float), dx, dx)
    pend, asp = np.arctan(np.hypot(gx, gy)), np.arctan2(-gx, gy)
    az, alt = np.radians(azimut), np.radians(altura_sol)
    hs = np.sin(alt) * np.cos(pend) + np.cos(alt) * np.sin(pend) * np.cos(az - asp)
    return np.clip(hs, 0, 1)


def escala_umbral(zmin, zmax, umbral):
    """Escala de colores con el BLANCO exactamente en el umbral: azul = por debajo (helada), cálidos = por encima."""
    mid = float(np.clip((umbral - zmin) / max(zmax - zmin, 1e-6), 0.02, 0.98))
    return [[0, "#08306b"], [mid * 0.45, "#2171b5"], [mid * 0.85, "#9ecae1"], [mid, "#f7f7f7"],
            [mid + (1 - mid) * 0.35, "#fee090"], [mid + (1 - mid) * 0.7, "#f46d43"], [1, "#a50026"]]


# Posición de cada etiqueta para que no se pisen (Laguna 69, Huascarán y Yungay están muy cerca)
POS_ETIQUETA = {"Huaraz": "middle right", "Carhuaz": "middle left", "Yungay": "bottom left", "Caraz": "top left",
                "Recuay": "middle right", "Chacas": "bottom center", "Nevado Huascarán": "middle right",
                "Laguna 69": "top right"}


# ---------------------------------------------------------------- tiempo
DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
DIAS_L = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def a_lima(t_utc):
    return datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)


def etiqueta(h, largo=False):
    return f"{(DIAS_L if largo else DIAS)[h.weekday()]} {h.strftime('%d/%m %H:%M')}"


# ---------------------------------------------------------------- grilla e interpolación
def indice_cercano(lats, lons, lat, lon):
    """Píxel más cercano (i, j) en la grilla WRF (lats ascendentes, fila 0 = sur)."""
    return int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())


def bilineal_punto(campo, lats, lons, lat, lon):
    """Interpola bilinealmente campo[..., i, j] (grilla WRF, lats/lons ascendentes) en (lat, lon)."""
    fi = float(np.interp(lat, lats, np.arange(len(lats))))
    fj = float(np.interp(lon, lons, np.arange(len(lons))))
    i0, j0 = min(int(fi), len(lats) - 2), min(int(fj), len(lons) - 2)
    di, dj = fi - i0, fj - j0
    c = np.asarray(campo)
    return ((1 - di) * (1 - dj) * c[..., i0, j0] + di * (1 - dj) * c[..., i0 + 1, j0]
            + (1 - di) * dj * c[..., i0, j0 + 1] + di * dj * c[..., i0 + 1, j0 + 1])


def gfs_a_wrf(Xt, wlat, wlon):
    """GFS (17, 13, 4; fila 0 = norte) interpolado bilinealmente a la grilla de 3 km (70, 35, 4; fila 0 = sur).
    Sirve para comparar 'lo que ve el GFS' contra MISOR en la misma grilla."""
    la, lo = GFS_LATS[::-1], GFS_LONS
    Xa = np.asarray(Xt)[..., ::-1, :, :] if np.ndim(Xt) == 4 else np.asarray(Xt)[::-1]
    fi = np.interp(wlat, la, np.arange(len(la)))
    fj = np.interp(wlon, lo, np.arange(len(lo)))
    i0 = np.floor(fi).astype(int).clip(0, len(la) - 2)
    j0 = np.floor(fj).astype(int).clip(0, len(lo) - 2)
    di, dj = (fi - i0)[:, None, None], (fj - j0)[None, :, None]
    I0, J0 = np.meshgrid(i0, j0, indexing="ij")
    if Xa.ndim == 4:                       # (H, 17, 13, 4)
        return ((1 - di) * (1 - dj) * Xa[:, I0, J0] + di * (1 - dj) * Xa[:, I0 + 1, J0]
                + (1 - di) * dj * Xa[:, I0, J0 + 1] + di * dj * Xa[:, I0 + 1, J0 + 1])
    return ((1 - di) * (1 - dj) * Xa[I0, J0] + di * (1 - dj) * Xa[I0 + 1, J0]
            + (1 - di) * dj * Xa[I0, J0 + 1] + di * dj * Xa[I0 + 1, J0 + 1])


# ---------------------------------------------------------------- datos
def hay_demo():
    return os.path.exists(DEMO_PATH)


def cargar_demo(dia, dias=2):
    """Data de Kaggle (julio 2024) desde `dia` 00:00 hora de Lima, `dias` días."""
    d = np.load(DEMO_PATH)
    X, t = d["X"], d["times"].astype(str)
    ini = dia.strftime("%Y%m%d") + "05"
    fin = (dia + timedelta(days=dias)).strftime("%Y%m%d") + "05"
    sel = (t >= ini) & (t < fin)
    return X[sel], t[sel]


def extras_open_meteo(lat, lon, times):
    """Precipitación (mm/h), nevada (cm/h) y nubosidad (%) por hora en un punto (Open-Meteo, sin key).
    Es un complemento para el modo Montaña, no sale del modelo MISOR."""
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=30, params={
        "latitude": lat, "longitude": lon, "hourly": "precipitation,snowfall,cloud_cover",
        "timezone": "GMT", "past_days": 1, "forecast_days": 5})
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame({"t": pd.to_datetime(h["time"]).strftime("%Y%m%d%H"), "lluvia": h["precipitation"],
                       "nieve": h["snowfall"], "nubes": h["cloud_cover"]}).set_index("t")
    return df.reindex(list(times))
