"""MISOR · exporta models/stats_misor.npz para el producto (app/modelo_misor.py).

Guarda lo que el modelo necesita además de los pesos: climatología por hora, normalización,
el modelo lineal (ridge) y la geometría de las grillas. Así la app no necesita train.npz.
Desde la v6, el notebook de submission ya guarda este archivo; este script es para regenerarlo localmente.

Uso (desde la raíz del repo, con la data de Kaggle en data/):
    python train/exportar_stats.py
"""
import numpy as np
import torch
import torch.nn.functional as F

tr, st = np.load('data/train.npz'), np.load('data/static.npz')
X, Y, t = tr['X'], tr['Y'], tr['times'].astype(str)
h = np.array([int(k[-2:]) for k in t])
dem = st['dem']

clim = np.stack([Y[h == k].mean(0) for k in range(24)])
import pandas as pd
tt = pd.to_datetime(t, format='%Y%m%d%H'); rec45 = tt >= tt.max() - pd.Timedelta(days=45)
clim_r = np.stack([Y[rec45 & (h == k)].mean(0) for k in range(24)])
anom_sd = (Y - clim[h]).std((0, 1, 2))
mu_x, sd_x = X.mean((0, 1, 2)), X.std((0, 1, 2))

glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
grid = np.stack([(LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1,
                 (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1], -1)[None].astype(np.float32)
stat = ((dem - dem.mean()) / dem.std())[None, None].astype(np.float32)

g = torch.tensor(grid).expand(len(X), -1, -1, -1)
U = F.grid_sample(torch.tensor(X).permute(0, 3, 1, 2).float(), g, align_corners=True).permute(0, 2, 3, 1).numpy()
cg = np.stack([U[h == k].mean(0) for k in range(24)])
A = np.concatenate([U - cg[h], np.ones(U.shape[:3] + (1,))], -1).transpose(1, 2, 0, 3)
G = np.einsum('ijnk,ijnl->ijkl', A, A) + np.eye(5) * 10.0
W = np.linalg.solve(G, np.einsum('ijnk,ijnl->ijkl', A, (Y - clim[h]).transpose(1, 2, 0, 3)))

np.savez_compressed('models/stats_misor.npz', clim=clim.astype(np.float32), clim_r=clim_r.astype(np.float32), anom_sd=anom_sd, mu_x=mu_x, sd_x=sd_x,
                    grid=grid, stat=stat, dem=dem, wrf_lats=wlat, wrf_lons=wlon,
                    ridge_cg=cg.astype(np.float32), ridge_W=W.astype(np.float32))
print('models/stats_misor.npz listo')
