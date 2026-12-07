"""
Comprueba que el ensamble de models/ (el que usa el producto) reproduce tu submission de Kaggle.
Desde la raíz del repo, con data/test.npz y el CSV de la submission (p. ej. submission_v6_solo.csv):
    python train/verificar_reproduccion.py submission_v6_solo.csv
Debe imprimir diferencias ~0.00x (el CSV está redondeado a 3 decimales) en las horas que evalúa Kaggle.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "app"))
import modelo_chacra as mc
from gfs_forecast import make_windows

csv = sys.argv[1] if len(sys.argv) > 1 else str(RAIZ / "submission_v6_solo.csv")
te = np.load(RAIZ / "data" / "test.npz"); X, t = te["X"], te["times"].astype(str)
sub = pd.read_csv(csv)
ps = sub["id"].str.split("_", expand=True)
pos = {k: i for i, k in enumerate(t)}
ti, r, c = ps[0].map(pos).values.astype(int), ps[1].astype(int).values, ps[2].astype(int).values
horas = np.unique(ti)                                   # solo las 264 horas evaluadas
Xw, tw = make_windows(X, t)
m = mc.cargar_modelo()
Y, aviso = mc.predecir(Xw[horas], None, m, tw[horas])
assert aviso is None, aviso
idx = np.searchsorted(horas, ti)
for k, v in enumerate(["RH", "T", "U", "V"]):
    d = Y[idx, r, c, k] - sub[v].values
    print(f"{v}: dif. máx {np.abs(d).max():.4f} · dif. media {np.abs(d).mean():.5f}")
