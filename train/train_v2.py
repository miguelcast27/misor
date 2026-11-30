"""MISOR · modelo v2 de downscaling GFS (27 km) -> WRF (3 km).

Uso (desde la raíz del repo):
    python train/train_v2.py --epochs 30 --seed 0            # valida con las 2 últimas semanas de junio
    python train/train_v2.py --epochs 30 --seed 0 --full     # entrena con todo y guarda pesos + predicción test

Mejoras sobre el starter:
  * ventana temporal t-2..t+2 (el pronóstico GFS de horas futuras existe en el producto)
  * features de hora del día y día del año
  * relieve + pendientes (dx, dy) + mapa estático aprendido
  * decoder con bloques residuales dilatados a 3 km (más alcance espacial, clave para el viento)
  * pérdida = la métrica del leaderboard (promedio de RMSE / RMSE climatología por variable)
"""
import argparse, glob, os, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument('--epochs', type=int, default=30)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--width', type=int, default=64)
p.add_argument('--lags', type=str, default='-2,-1,0,1,2')
p.add_argument('--full', action='store_true')
p.add_argument('--bs', type=int, default=32)
p.add_argument('--lr', type=float, default=2e-3)
p.add_argument('--out', type=str, default='models')
p.add_argument('--time_only', action='store_true')
p.add_argument('--doy', action='store_true', help='usar día del año (OJO: test es jul-ago, fuera del rango de train)')
p.add_argument('--arch', default='v2', choices=['v2', 'base'])
a = p.parse_args()

torch.set_num_threads(os.cpu_count() or 2)
torch.manual_seed(a.seed); np.random.seed(a.seed)
LAGS = [int(k) for k in a.lags.split(',')]
VARS = ['RH', 'T', 'U', 'V']

def find(name):
    hits = glob.glob(f'data/**/{name}', recursive=True) + glob.glob(f'../data/**/{name}', recursive=True) \
        + glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    assert hits, f'No encuentro {name}'
    return hits[0]

tr, te, st = np.load(find('train.npz')), np.load(find('test.npz')), np.load(find('static.npz'))
Xtr, Ytr, ttr = tr['X'], tr['Y'], tr['times'].astype(str)
Xte, tte = te['X'], te['times'].astype(str)
dem = st['dem']

hour = lambda t: np.array([int(k[-2:]) for k in t])
doy = lambda t: pd.to_datetime(t, format='%Y%m%d%H').dayofyear.values.astype(np.float32)
val = (ttr >= '2024061600') & (not a.full)
trn = ~val

def climatology(Y, t):
    h = hour(t)
    return np.stack([Y[h == k].mean(0) for k in range(24)])

def windows(X, t):
    """GFS en las horas t+lag; si falta una hora se usa la más cercana disponible hacia t."""
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(LAGS)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(LAGS):
            idx = None
            step = 1 if lag < 0 else -1
            l = lag
            while idx is None and l != 0:
                idx = pos.get(k + pd.Timedelta(hours=l)); l += step
            out[i, j] = X[idx] if idx is not None else X[i]
    return out

Wtr, Wte = windows(Xtr, ttr), windows(Xte, tte)

clim = climatology(Ytr[trn], ttr[trn])
anom_sd = (Ytr[trn] - clim[hour(ttr[trn])]).std((0, 1, 2))
mu_x = Xtr[trn].mean((0, 1, 2)); sd_x = Xtr[trn].std((0, 1, 2))
if not a.full:
    clim_rmse_val = np.sqrt(((clim[hour(ttr[val])] - Ytr[val]) ** 2).mean(axis=(0, 1, 2)))

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
glat, glon, wlat, wlon = st['gfs_lats'], st['gfs_lons'], st['wrf_lats'], st['wrf_lons']
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=dev)
dz = (dem - dem.mean()) / dem.std()
gyd, gxd = np.gradient(dz)
STAT = torch.tensor(np.stack([dz, gxd / gxd.std(), gyd / gyd.std()]), dtype=torch.float32, device=dev)[None]

class ResBlock(nn.Module):
    def __init__(self, w, d):
        super().__init__()
        self.c1 = nn.Conv2d(w, w, 3, padding=d, dilation=d); self.c2 = nn.Conv2d(w, w, 3, padding=1)
        self.n = nn.GroupNorm(8, w)
    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(F.gelu(self.n(x)))))

class Net(nn.Module):
    def __init__(self, w):
        super().__init__()
        cin = 4 * len(LAGS) + 4
        self.enc = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.inp = nn.Conv2d(w + 3 + 8 + 4, w, 1)
        self.blocks = nn.Sequential(*[ResBlock(w, d) for d in (1, 2, 4, 1)])
        self.head = nn.Conv2d(w, 4, 1)
    def forward(self, x, h, dy):
        B = x.shape[0]
        x0 = x[:, LAGS.index(0)].permute(0, 3, 1, 2)                       # GFS en t, (B,4,17,13)
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        ah, ad = 2 * np.pi * h / 24, 2 * np.pi * dy / 365.25
        if not a.doy: ad = ad * 0
        tf = torch.stack([ah.sin(), ah.cos(), ad.sin(), ad.cos()], 1)[..., None, None]
        f = self.enc(torch.cat([x, tf.expand(B, 4, 17, 13)], 1))
        g = GRID.expand(B, -1, -1, -1)
        f = F.grid_sample(f, g, align_corners=True)
        up = F.grid_sample(x0, g, align_corners=True)
        f = self.inp(torch.cat([f, STAT.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1), up], 1))
        return self.head(self.blocks(f)).permute(0, 2, 3, 1)

def T(a_): return torch.tensor(a_, dtype=torch.float32, device=dev)
CLIM, ASD = T(clim), T(anom_sd)
CR = T(clim_rmse_val / anom_sd) if not a.full else torch.ones(4, device=dev)

def prep(W, t):
    return T((W - mu_x) / sd_x), torch.tensor(hour(t), device=dev), T(doy(t))

def predict(model, W, t, bs=128):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(W), bs):
            x, h, d = prep(W[s:s+bs], t[s:s+bs])
            out.append((CLIM[h] + model(x, h.float(), d) * ASD).cpu().numpy())
    return np.concatenate(out)

def score(pred, true):
    rmse = np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))
    return 1 - (rmse / clim_rmse_val).mean(), dict(zip(VARS, (1 - rmse / clim_rmse_val).round(3)))

class BaseNet(nn.Module):
    """Arquitectura del starter notebook (para el ensamble)."""
    def __init__(self, w=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(4 * len(LAGS) + 2, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.dec = nn.Sequential(nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))
    def forward(self, x, h, dy):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([ang.sin(), ang.cos()], 1)[..., None, None].expand(B, 2, 17, 13)
        f = F.grid_sample(self.enc(torch.cat([x, hh], 1)), GRID.expand(B, -1, -1, -1), align_corners=True)
        f = torch.cat([f, STAT[:, :1].expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)

model = (Net(a.width) if a.arch == 'v2' else BaseNet(a.width)).to(dev)
print('parámetros:', sum(q.numel() for q in model.parameters()))
itr = np.where(trn)[0]
steps = a.epochs * int(np.ceil(len(itr) / a.bs))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
best, best_state = -9e9, None
for ep in range(a.epochs):
    model.train(); np.random.shuffle(itr); t0 = time.time()
    for s in range(0, len(itr), a.bs):
        b = itr[s:s+a.bs]
        x, h, d = prep(Wtr[b], ttr[b])
        y = (T(Ytr[b]) - CLIM[h]) / ASD
        mse_v = ((model(x, h.float(), d) - y) ** 2).mean((0, 1, 2))
        loss = (torch.sqrt(mse_v + 1e-8) / CR).mean()                   # = métrica (en unidades de anomalía)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if a.time_only and s >= 10 * a.bs:
            print(f'{(time.time()-t0)/11*len(itr)/a.bs:.0f}s por época (estimado)'); raise SystemExit
    msg = f'época {ep+1:02d} · loss {loss.item():.3f} · {time.time()-t0:.0f}s'
    if not a.full:
        sc, pv = score(predict(model, Wtr[val], ttr[val]), Ytr[val])
        if sc > best: best, best_state = sc, {k: v.clone() for k, v in model.state_dict().items()}
        msg += f' · score val {sc:.4f} · {pv}'
    print(msg, flush=True)

os.makedirs(a.out, exist_ok=True)
tag = f'{a.arch}_w{a.width}_s{a.seed}' + ('_full' if a.full else '')
if not a.full:
    print('Mejor score en validación:', round(best, 4))
    model.load_state_dict(best_state)
    np.save(os.path.join(a.out, f'valpred_{tag}.npy'), predict(model, Wtr[val], ttr[val]))
torch.save(model.state_dict(), os.path.join(a.out, f'modelo_{tag}.pt'))
np.save(os.path.join(a.out, f'testpred_{tag}.npy'), predict(model, Wte, tte))
print('guardado', tag)
