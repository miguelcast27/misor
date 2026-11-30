"""MISOR · ensamble y submission.

Promedia las predicciones de test guardadas por train_v2.py (models/testpred_*_full.npy)
con un modelo lineal (ridge por píxel sobre anomalías del GFS) y escribe submission.csv.

Uso (desde la raíz del repo):  python train/ensemble_submit.py
"""
import glob, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F

VARS = ['RH', 'T', 'U', 'V']
tr, te, st = np.load('data/train.npz'), np.load('data/test.npz'), np.load('data/static.npz')
X, Y, t = tr['X'], tr['Y'], tr['times'].astype(str)
Xte, tte = te['X'], te['times'].astype(str)
hour = lambda tt: np.array([int(k[-2:]) for k in tt])
h, hte = hour(t), hour(tte)

# --- Ridge por píxel: anomalía WRF ~ anomalía GFS interpolada (4 vars + sesgo) ---
glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
g = torch.tensor(np.stack([(LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1,
                           (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1], -1)[None]).float()
up = lambda A: F.grid_sample(torch.tensor(A).permute(0, 3, 1, 2).float(), g.expand(len(A), -1, -1, -1),
                             align_corners=True).permute(0, 2, 3, 1).numpy()
U, Ute = up(X), up(Xte)
clim = np.stack([Y[h == k].mean(0) for k in range(24)])
cg = np.stack([U[h == k].mean(0) for k in range(24)])
xa, ya = U - cg[h], Y - clim[h]
A = np.concatenate([xa, np.ones(xa.shape[:3] + (1,))], -1).transpose(1, 2, 0, 3)
G = np.einsum('ijnk,ijnl->ijkl', A, A) + np.eye(5) * 10
W = np.linalg.solve(G, np.einsum('ijnk,ijnl->ijkl', A, ya.transpose(1, 2, 0, 3)))
Ate = np.concatenate([Ute - cg[hte], np.ones((len(Ute), 70, 35, 1))], -1).transpose(1, 2, 0, 3)
ridge = clim[hte] + np.einsum('ijnk,ijkl->ijnl', Ate, W).transpose(2, 0, 1, 3)

# --- Redes ---
files = sorted(glob.glob('models/testpred_*_full.npy'))
assert files, 'No hay predicciones de redes; corre train/train_v2.py --full primero'
print('redes:', files)
nets = np.mean([np.load(f) for f in files], 0)
P = 0.8 * nets + 0.2 * ridge          # 0.8/0.2: mejor mezcla en validación (2ª quincena de junio)
P[..., 0] = P[..., 0].clip(0, 100)   # humedad relativa físicamente entre 0 y 100 %

sample = pd.read_csv('data/sample_submission.csv')
pos = {k: i for i, k in enumerate(tte)}
parts = sample['id'].str.split('_', expand=True)
ti = parts[0].map(pos).values; r = parts[1].astype(int).values; c = parts[2].astype(int).values
sub = pd.DataFrame({'id': sample['id']})
for k, v in enumerate(VARS):
    sub[v] = P[ti, r, c, k].round(3)
assert sub.notna().all().all() and len(sub) == len(sample)
out = sys.argv[1] if len(sys.argv) > 1 else 'submission.csv'
sub.to_csv(out, index=False)
print(out, sub.shape)
print(sub.describe().loc[['mean', 'min', 'max']])
