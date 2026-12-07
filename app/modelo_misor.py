"""
MISOR · modelo de downscaling GFS (27 km) -> WRF (3 km) listo para el producto.

Es el MISMO ensamble que enviamos a Kaggle (train/submission_notebook.ipynb):
promedio de las redes guardadas en models/ + 20 % de un modelo lineal (ridge) por píxel,
con la humedad recortada a 0-100 %.

Uso:
    from gfs_forecast import get_gfs_forecast
    from modelo_misor import ModeloMISOR

    modelo = ModeloMISOR()                         # lee models/stats_misor.npz y models/modelo_*.pt
    X, times = get_gfs_forecast(forecast_hours=48) # (H, 17, 13, 4), en UTC
    Y = modelo.predecir(X, times)                  # (H, 70, 35, 4): RH %, T K, U m/s, V m/s; fila 0 = sur

Requisitos: numpy, pandas, torch. Corre en CPU (no necesita GPU para predecir).
Archivos necesarios en models/:
  - stats_misor.npz   (climatología, normalización, ridge y geometría; lo crea train/exportar_stats.py)
  - modelo_<arq>_rec<r>_w<ancho>_s<semilla>.pt   (pesos que guarda el notebook de submission)
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARS = ["RH", "T", "U", "V"]
LAGS = {"base": (-2, -1, 0), "v2": (-2, -1, 0, 1, 2), "unet": (-2, -1, 0, 1, 2)}
W_RIDGE = 0.2
PATRON = re.compile(r"modelo_(base|v2|unet)_rec(\d+)_w(\d+)_s(\d+)\.pt$")


# ---------------------------------------------------------------- arquitecturas
# (idénticas a las del notebook de entrenamiento; GRID y STAT se pasan como buffers)

def _hh(h, B):
    ang = 2 * np.pi * h / 24
    return torch.stack([ang.sin(), ang.cos()], 1)[..., None, None].expand(B, 2, 17, 13)


class BaseNet(nn.Module):
    def __init__(self, nlags, w, geo):
        super().__init__()
        self.geo = geo
        self.enc = nn.Sequential(nn.Conv2d(4 * nlags + 2, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))

    def forward(self, x, h, i0):
        B = x.shape[0]
        GRID, STAT = self.geo
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        f = F.grid_sample(self.enc(torch.cat([x, _hh(h, B)], 1)), GRID.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, STAT.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


class ResBlock(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.c1 = nn.Conv2d(w, w, 3, padding=d, dilation=d)
        self.c2 = nn.Conv2d(w, w, 3, padding=1)
        self.n = nn.GroupNorm(8, w)

    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(F.gelu(self.n(x)))))


class Stem(nn.Module):
    def __init__(self, nlags, w, geo):
        super().__init__()
        self.geo = geo
        self.enc = nn.Sequential(nn.Conv2d(4 * nlags + 2, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.inp = nn.Conv2d(w + 1 + 8 + 4, w, 1)

    def forward(self, x, h, i0):
        B = x.shape[0]
        GRID, STAT = self.geo
        x0 = x[:, i0].permute(0, 3, 1, 2)
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        g = GRID.expand(B, -1, -1, -1)
        f = F.grid_sample(self.enc(torch.cat([x, _hh(h, B)], 1)), g, align_corners=True)
        up = F.grid_sample(x0, g, align_corners=True)
        return self.inp(torch.cat([f, STAT.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1), up], 1))


class V2Net(nn.Module):
    def __init__(self, nlags, w, geo):
        super().__init__()
        self.stem = Stem(nlags, w, geo)
        self.blocks = nn.Sequential(*[ResBlock(w, d) for d in (1, 2, 4, 1)])
        self.head = nn.Conv2d(w, 4, 1)

    def forward(self, x, h, i0):
        return self.head(self.blocks(self.stem(x, h, i0))).permute(0, 2, 3, 1)


def _dconv(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                         nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())


class UNet(nn.Module):
    def __init__(self, nlags, w, geo):
        super().__init__()
        self.stem = Stem(nlags, w, geo)
        self.e1, self.e2, self.e3 = _dconv(w, w), _dconv(w, 2 * w), _dconv(2 * w, 4 * w)
        self.d2, self.d1 = _dconv(4 * w + 2 * w, 2 * w), _dconv(2 * w + w, w)
        self.head = nn.Conv2d(w, 4, 1)

    def forward(self, x, h, i0):
        s = self.stem(x, h, i0)
        a = self.e1(s)
        b = self.e2(F.max_pool2d(a, 2, ceil_mode=True))
        c = self.e3(F.max_pool2d(b, 2, ceil_mode=True))
        u = self.d2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        u = self.d1(torch.cat([F.interpolate(u, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        return self.head(u).permute(0, 2, 3, 1)


ARCH = {"base": BaseNet, "v2": V2Net, "unet": UNet}


# ---------------------------------------------------------------- utilidades

def _hora(t):
    return np.array([int(k[-2:]) for k in t])


def _ventanas(X, t, lags):
    """GFS en t+lag; si falta una hora, usa la más cercana disponible hacia t."""
    ts = pd.to_datetime(np.asarray(t).astype(str), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx, l, step = None, lag, (1 if lag < 0 else -1)
            while idx is None and l != 0:
                idx = pos.get(k + pd.Timedelta(hours=l))
                l += step
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


class ModeloMISOR:
    def __init__(self, carpeta=os.path.join(RAIZ, "models"), dispositivo=None):
        ruta_stats = os.path.join(carpeta, "stats_misor.npz")
        if not os.path.exists(ruta_stats):
            raise FileNotFoundError(f"Falta {ruta_stats}. Créalo con: python train/exportar_stats.py")
        s = np.load(ruta_stats)
        self.s = {k: s[k] for k in s.files}
        self.dev = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        T = lambda a: torch.tensor(a, dtype=torch.float32, device=self.dev)
        self.GRID, self.STAT = T(self.s["grid"]), T(self.s["stat"])
        self.CLIM, self.ASD = T(self.s["clim"]), T(self.s["anom_sd"])
        self.CLIM_R = T(self.s["clim_r"]) if "clim_r" in self.s else self.CLIM
        self.wrf_lats, self.wrf_lons, self.dem = self.s["wrf_lats"], self.s["wrf_lons"], self.s["dem"]

        self.receta = None
        self.redes = []                       # (nombre_config, arq, lags, clima_reciente, red)
        ruta_receta = os.path.join(carpeta, "ensemble_misor.json")
        if os.path.exists(ruta_receta):       # v6+: receta con pesos por variable y suavizado
            self.receta = json.load(open(ruta_receta))
            for nombre, c in self.receta["configs"].items():
                for semilla in self.receta["semillas"]:
                    ruta = os.path.join(carpeta, f"modelo_{nombre}_s{semilla}.pt")
                    self._cargar(ruta, nombre, c["arch"], int(c["ancho"]), tuple(c["lags"]), bool(c["clima_reciente"]))
        else:                                 # v5: promedio simple de modelo_<arq>_rec<r>_w<ancho>_s<semilla>.pt
            for ruta in sorted(glob.glob(os.path.join(carpeta, "modelo_*.pt"))):
                m = PATRON.search(os.path.basename(ruta))
                if m:
                    self._cargar(ruta, "red", m.group(1), int(m.group(3)), LAGS[m.group(1)], False)
        if not self.redes:
            raise FileNotFoundError(f"No hay pesos de modelos en {carpeta}")

    def _cargar(self, ruta, nombre, arq, ancho, lags, rclim):
        red = ARCH[arq](len(lags), ancho, (self.GRID, self.STAT)).to(self.dev)
        red.load_state_dict(torch.load(ruta, map_location=self.dev))
        red.eval()
        self.redes.append((nombre, arq, lags, rclim, red))

    def _ridge(self, X, t):
        g = torch.tensor(self.s["grid"]).float().expand(len(X), -1, -1, -1)
        U = F.grid_sample(torch.tensor(X).permute(0, 3, 1, 2).float(), g, align_corners=True).permute(0, 2, 3, 1).numpy()
        h = _hora(t)
        A = np.concatenate([U - self.s["ridge_cg"][h], np.ones(U.shape[:3] + (1,))], -1)
        return self.s["clim"][h] + np.einsum("nijk,ijkl->nijl", A, self.s["ridge_W"])

    @torch.no_grad()
    def predecir(self, X, times, bs=64, suavizar_00utc=False, devolver_dispersion=False):
        """X: (H, 17, 13, 4) GFS crudo (RH %, T K, U, V m/s); times: 'YYYYMMDDHH' UTC.
        Devuelve (H, 70, 35, 4) a 3 km, fila 0 = sur, columna 0 = oeste.

        suavizar_00utc: el WRF de entrenamiento tiene un salto artificial a las 00 UTC (19:00 en Lima),
        probablemente por el reinicio diario de la simulación; el modelo lo aprende. Para el PRODUCTO conviene
        True (reemplaza las 00 UTC por el promedio de 23 y 01 UTC). Para Kaggle, False (el test se mide contra ese WRF).
        devolver_dispersion: si es True devuelve (P, D), con D = desviación estándar entre las configuraciones del
        ensamble (incluido el ridge), misma forma que P. Sirve como indicador de confianza del pronóstico."""
        X = np.asarray(X, np.float32)
        times = np.asarray(times).astype(str)
        h_all = _hora(times)
        por_config, cache = {}, {}
        for nombre, arq, lags, rclim, red in self.redes:
            if lags not in cache:
                cache[lags] = (_ventanas(X, times, lags) - self.s["mu_x"]) / self.s["sd_x"]
            W = cache[lags]
            C = self.CLIM_R if rclim else self.CLIM
            out = []
            for i in range(0, len(W), bs):
                h = torch.tensor(h_all[i:i + bs], device=self.dev)
                x = torch.tensor(W[i:i + bs], dtype=torch.float32, device=self.dev)
                out.append((C[h] + red(x, h.float(), lags.index(0)) * self.ASD).cpu().numpy())
            por_config.setdefault(nombre, []).append(np.concatenate(out))
        por_config = {k: np.mean(v, 0) for k, v in por_config.items()}
        ridge = self._ridge(X, times)
        D = np.std(np.stack(list(por_config.values()) + [ridge]), 0).astype(np.float32) if devolver_dispersion else None
        if self.receta is None:               # v5: 80 % promedio de redes + 20 % ridge
            P = (1 - W_RIDGE) * por_config["red"] + W_RIDGE * ridge
        else:                                 # v6+: pesos por variable + suavizado entre horas
            por_config["ridge"] = ridge
            P = np.zeros_like(ridge, dtype=np.float32)
            for nombre, w in self.receta["pesos"].items():
                P += por_config[nombre] * np.array(w, np.float32)
            a = float(self.receta.get("suavizado", 0))
            if a > 0:
                ts = pd.to_datetime(times, format="%Y%m%d%H")
                pos = {k: i for i, k in enumerate(ts)}
                prev = np.array([pos.get(k - pd.Timedelta(hours=1), i) for i, k in enumerate(ts)])
                nxt = np.array([pos.get(k + pd.Timedelta(hours=1), i) for i, k in enumerate(ts)])
                ok = ~np.isin(h_all, [23, 0, 1])
                S = P.copy()
                S[ok] = (1 - 2 * a) * P[ok] + a * (P[prev[ok]] + P[nxt[ok]])
                P = S
        if suavizar_00utc:
            ts = pd.to_datetime(times, format="%Y%m%d%H")
            pos = {k: i for i, k in enumerate(ts)}
            for i, k in enumerate(ts):
                if k.hour == 0:
                    a, b = pos.get(k - pd.Timedelta(hours=1)), pos.get(k + pd.Timedelta(hours=1))
                    if a is not None and b is not None:
                        P[i] = (P[a] + P[b]) / 2
        P[..., 0] = P[..., 0].clip(0, 100)
        return (P.astype(np.float32), D) if devolver_dispersion else P.astype(np.float32)
