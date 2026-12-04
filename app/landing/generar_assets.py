"""
Genera las imágenes de la landing a partir de una predicción REAL del modelo MISOR:
  - assets/demo-comparacion.png : temperatura GFS (27 km) vs MISOR (3 km), misma hora
  - assets/og-image.png         : preview 1200×630 para redes sociales

Correr desde la raíz del repo:  python app/landing/generar_assets.py
Usa el pronóstico GFS actual (Open-Meteo) o, si existe, data/test.npz con --demo.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(AQUI)
sys.path.insert(0, APP)
from gfs_forecast import get_gfs_forecast  # noqa: E402
from modelo_misor import ModeloMISOR  # noqa: E402
import utils as U  # noqa: E402

ASSETS = os.path.join(AQUI, "assets")
PRIMARIO, FONDO = "#1E3A5F", "#F8FAFC"


def datos():
    if "--demo" in sys.argv and U.hay_demo():
        from datetime import datetime
        return U.cargar_demo(datetime(2024, 7, 14), 2)
    return get_gfs_forecast(forecast_hours=48, cache_path=os.path.join(APP, "gfs_cache_48h.npz"))


def panel(ax, z, lat, lon, dem, titulo, vmin, vmax, color_titulo=PRIMARIO):
    extent = [lon.min(), lon.max(), lat.min(), lat.max()]
    im = ax.imshow(z, origin="lower", extent=extent, cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.contour(lon, lat, dem, levels=range(1000, 7000, 1000), colors="k", linewidths=.5, alpha=.35)
    for n, (la, lo, _) in U.LOCALIDADES.items():
        if n in ("Huaraz", "Caraz", "Chacas", "Nevado Huascarán"):
            ax.plot(lo, la, "x", color="#0F172A", ms=5)
            ax.text(lo + .02, la, n.replace("Nevado ", ""), fontsize=7, color="#0F172A", va="center")
    ax.set_title(titulo, fontsize=13, fontweight="bold", color=color_titulo, pad=8)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def main():
    modelo = ModeloMISOR()
    X, times = datos()
    Y = modelo.predecir(X, times, suavizar_00utc=True)
    lat, lon, dem = modelo.wrf_lats, modelo.wrf_lons, modelo.dem
    T = Y[..., 1] - 273.15
    # hora más fría del periodo: es donde más se nota la diferencia de resolución
    k = int(np.argmin(T.mean((1, 2))))
    G = U.k_a_c(U.gfs_a_wrf(X[k], lat, lon)[..., 1])
    vmin, vmax = np.percentile(T[k], 1), np.percentile(T[k], 99)
    hora = U.etiqueta(U.a_lima(times[k]))

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 9), dpi=110, facecolor="white")
    panel(axs[0], G, lat, lon, dem, "GFS global · ~27 km", vmin, vmax, "#64748B")
    im = panel(axs[1], T[k], lat, lon, dem, "MISOR · 3 km", vmin, vmax)
    cb = fig.colorbar(im, ax=axs, shrink=.8, pad=.02)
    cb.set_label("Temperatura (°C)")
    fig.suptitle(f"Cordillera Blanca · {hora} (hora de Lima)", fontsize=12, color="#475569", y=.97)
    fig.savefig(os.path.join(ASSETS, "demo-comparacion.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # og-image 1200×630
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=PRIMARIO)
    ax = fig.add_axes([.58, .06, .38, .88])
    panel(ax, T[k], lat, lon, dem, "", vmin, vmax)
    fig.text(.05, .70, "MISOR", fontsize=54, fontweight="bold", color="white")
    fig.text(.05, .55, "Clima a 3 km para la\nCordillera Blanca", fontsize=26, color="#E2E8F0", va="top",
             linespacing=1.3)
    fig.text(.05, .22, "14 redes neuronales · GFS 27 km → 3 km", fontsize=15, color="#38BDF8")
    fig.text(.05, .14, "Hackathon IA PUCP 2026 · Kaggle 0.48453", fontsize=13, color="#94A3B8")
    fig.savefig(os.path.join(ASSETS, "og-image.png"), facecolor=PRIMARIO)
    plt.close(fig)
    print("OK:", hora, "->", ASSETS)


if __name__ == "__main__":
    main()
