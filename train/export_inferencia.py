"""
Exporta TODO lo que el producto necesita para correr el ensamble SIN la data de Kaggle:
  models/ensemble_inference.npz  -> normalizaciones + ridge por hora (forma primal)
  models/static_app.npz          -> relieve y coordenadas (70x35 y 17x13), unos pocos KB

Se corre UNA vez, desde la raíz del repo, con data/train.npz y data/static.npz (de Kaggle):
    python train/export_inferencia.py
Usa exactamente la misma receta que el notebook de entrenamiento (submission_notebook.ipynb):
normalización con todo el train, climatología por hora, residual vs GFS, ridge por hora con TAU=60, K=15.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
D = RAIZ / "data"
OUT = RAIZ / "models"
K_PCA, TAU = 15, 60
ALFAS = [400, 100, 300, 1000]                       # RH, T, U, V (igual que el notebook)

tr, st = np.load(D / "train.npz"), np.load(D / "static.npz")
Xtr, Ytr, ttr = tr["X"], tr["Y"], tr["times"].astype(str)
glat, glon, wlat, wlon, dem = st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"], st["dem"]
hr = np.array([int(k[-2:]) for k in ttr])

LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")


def interp_gfs(X):                                  # idéntica a la del notebook
    fy = (LAT - glat[0]) / (glat[-1] - glat[0]) * (len(glat) - 1)
    fx = (LON - glon[0]) / (glon[-1] - glon[0]) * (len(glon) - 1)
    y0 = np.clip(np.floor(fy).astype(int), 0, len(glat) - 2); x0 = np.clip(np.floor(fx).astype(int), 0, len(glon) - 2)
    wy = (fy - y0)[..., None]; wx = (fx - x0)[..., None]
    a, b, c, d = X[:, y0, x0], X[:, y0, x0 + 1], X[:, y0 + 1, x0], X[:, y0 + 1, x0 + 1]
    return (a * (1 - wy) * (1 - wx) + b * (1 - wy) * wx + c * wy * (1 - wx) + d * wy * wx).astype(np.float32)


Gtr = interp_gfs(Xtr)
mu_x = Xtr.mean((0, 1, 2)); sd_x = Xtr.std((0, 1, 2))
CLIM = np.stack([Ytr[hr == k].mean(0) for k in range(24)])
ASD = (Ytr - CLIM[hr]).std((0, 1, 2))
OFF = np.stack([(Ytr[hr == k] - Gtr[hr == k]).mean(0) for k in range(24)])
RSD = (Ytr - Gtr - OFF[hr]).std((0, 1, 2))

# --- estadísticas de la ResUNet (stats_u con todo el train)
ii = np.where(np.ones(len(ttr), bool))[0]          # como stats_u(FULL): se promedia sobre la copia indexada (float32)
U_xm = Gtr[ii].mean((0, 1, 2), keepdims=True); U_xs = Gtr[ii].std((0, 1, 2), keepdims=True) + 1e-6
Rall = (Ytr[ii] - Gtr[ii]).astype(np.float32)
U_rm = Rall.mean((0, 1, 2), keepdims=True); U_rs = Rall.std((0, 1, 2), keepdims=True) + 1e-6

# --- ridge por hora, forma primal: pred = ((x-mu)/sd) @ Beta + zm  ->  @Vt + ym  (+ GFS interpolado)
dias = (pd.to_datetime(ttr, format="%Y%m%d%H") - pd.Timestamp("2024-02-01")).days.values.astype(float)
R_mu = np.zeros((24, 884), np.float32); R_sd = np.zeros((24, 884), np.float32)
R_beta = np.zeros((24, 4, 884, K_PCA), np.float32); R_zm = np.zeros((24, 4, K_PCA), np.float32)
R_vt = np.zeros((24, 4, K_PCA, 70 * 35), np.float32); R_ym = np.zeros((24, 4, 70 * 35), np.float32)
for h in range(24):
    ii = np.where(hr == h)[0]
    w = np.exp((dias[ii] - dias[ii].max()) / TAU); w = w / w.mean()
    Xa = Xtr[ii].reshape(len(ii), -1).astype(np.float64)
    mu = (w[:, None] * Xa).sum(0) / w.sum(); sd = Xa.std(0) + 1e-6
    A = (Xa - mu) / sd; Km = A @ A.T
    R_mu[h], R_sd[h] = mu, sd
    for v in range(4):
        Rv = (Ytr[ii][..., v] - Gtr[ii][..., v]).reshape(len(ii), -1)
        ym = (w[:, None] * Rv).sum(0) / w.sum()
        Vt = np.linalg.svd((Rv - ym) * np.sqrt(w)[:, None], full_matrices=False)[2]
        Z = (Rv - ym) @ Vt[:K_PCA].T; zm = (w[:, None] * Z).sum(0) / w.sum()
        Wd = np.linalg.solve(Km + ALFAS[v] * np.diag(1 / w), Z - zm)
        R_beta[h, v] = A.T @ Wd; R_zm[h, v] = zm; R_vt[h, v] = Vt[:K_PCA]; R_ym[h, v] = ym
    print("ridge hora", h, "ok", flush=True)

OUT.mkdir(exist_ok=True)
np.savez_compressed(OUT / "ensemble_inference.npz", mu_x=mu_x.astype(np.float32), sd_x=sd_x.astype(np.float32),
                    CLIM=CLIM.astype(np.float32), ASD=ASD.astype(np.float32), OFF=OFF.astype(np.float32), RSD=RSD.astype(np.float32),
                    U_xm=U_xm.astype(np.float32), U_xs=U_xs.astype(np.float32), U_rm=U_rm.astype(np.float32), U_rs=U_rs.astype(np.float32),
                    R_mu=R_mu, R_sd=R_sd, R_beta=R_beta, R_zm=R_zm, R_vt=R_vt, R_ym=R_ym)
np.savez_compressed(OUT / "static_app.npz", dem=dem, wrf_lats=wlat, wrf_lons=wlon, gfs_lats=glat, gfs_lons=glon)
print("listo:", [p.name for p in OUT.glob("*.npz")], {p.name: round(p.stat().st_size / 1e6, 1) for p in OUT.glob("*.npz")})
