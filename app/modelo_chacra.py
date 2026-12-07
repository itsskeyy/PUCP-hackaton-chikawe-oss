"""
ChacraClima 3K · Conexión entre la app y el MISMO modelo que compite en Kaggle.

Ensamble (el que dio 0.503 en el leaderboard público), cargado desde models/:
  - CNN profunda ........ 5 pesos  (modelo_full_semilla0-4.pt)
  - CNN residual ........ 3 pesos  (modelo_res_semilla0-2.pt)
  - CNN B1 y B2 ......... 8 pesos  (modelo_B1/B2_full_semilla0-3.pt)
  - ResUNet ............. 3 pesos  (modelo_UNet_full_semilla0-2.pt)
  - Regresión ridge por hora (sin archivo .pt: sus coeficientes están en ensemble_inference.npz)
  - W_stack6.npy ........ pesos del ensamble por variable (RH, T, U, V)

No necesita la data de Kaggle: las normalizaciones y la ridge ya vienen exportadas
(train/export_inferencia.py las genera a partir de train.npz).

Interfaz que usa app.py:
    modelo = cargar_modelo()                       # objeto Ensamble (o None si falta algo)
    Y, aviso = predecir(Xw, static, modelo, times) # Y: (N, 70, 35, 4) RH %, T K, U, V m/s · fila 0 = SUR
"""
from pathlib import Path

import numpy as np

from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS
from ejemplo_producto import predecir as _predecir_relleno

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = RAIZ / "models"
RUTA_INFER = MODELOS / "ensemble_inference.npz"
RUTA_STATIC = MODELOS / "static_app.npz"
RUTA_W = MODELOS / "W_stack6.npy"
SEM_CNN, SEM_RES, SEM_B, SEM_U = [0, 1, 2, 3, 4], [0, 1, 2], [0, 1, 2, 3], [0, 1, 2]


# ---------------------------------------------------------------------------
# Arquitecturas (idénticas a las del notebook de entrenamiento)
# ---------------------------------------------------------------------------
def _definir_redes():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Res(nn.Module):
        def __init__(self, w, d):
            super().__init__()
            self.c1 = nn.Conv2d(w, w, 3, padding=d, dilation=d)
            self.c2 = nn.Conv2d(w, w, 3, padding=1)

        def forward(self, x):
            return x + self.c2(F.gelu(self.c1(F.gelu(x))))

    class Net2(nn.Module):
        def __init__(self, GRID, DEM1, w=64, deep=True):
            super().__init__()
            self.GRID, self.DEM1 = GRID, DEM1
            self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
            self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
            if deep:
                self.dec = nn.Sequential(nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(),
                                         *[Res(w, d) for d in (1, 2, 4, 8)], nn.Conv2d(w, 4, 1))
            else:
                self.dec = nn.Sequential(nn.Conv2d(w + 9, w, 3, padding=1), nn.GELU(),
                                         nn.Conv2d(w, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, 4, 1))

        def forward(self, x, h):
            B = x.shape[0]
            x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
            ang = 2 * np.pi * h / 24
            hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
            f = self.enc(torch.cat([x, hh], 1))
            f = F.grid_sample(f, self.GRID.expand(B, -1, -1, -1), align_corners=True)
            f = torch.cat([f, self.DEM1.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
            return self.dec(f).permute(0, 2, 3, 1)

    class NetB(nn.Module):
        def __init__(self, GRID, DEM1, w=64, modo="B1"):
            super().__init__()
            self.GRID, self.DEM1, self.modo = GRID, DEM1, modo
            self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU())
            self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
            extra = 12 if modo == "B1" else 0
            self.dec = nn.Sequential(nn.Conv2d(w + 9 + extra, w, 3, padding=1), nn.GELU(),
                                     *[Res(w, d) for d in (1, 2, 4, 8)], nn.Conv2d(w, 4, 1))

        def forward(self, x, h):
            B = x.shape[0]
            x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
            ang = 2 * np.pi * h / 24
            hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None].expand(B, 2, 17, 13)
            g = self.GRID.expand(B, -1, -1, -1)
            inp = torch.cat([x, hh], 1)
            if self.modo == "B2":
                f = self.enc(F.grid_sample(inp, g, align_corners=True))
            else:
                f = F.grid_sample(self.enc(inp), g, align_corners=True)
                f = torch.cat([f, F.grid_sample(x, g, align_corners=True)], 1)
            f = torch.cat([f, self.DEM1.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
            return self.dec(f).permute(0, 2, 3, 1)

    class UResBlock(nn.Module):
        def __init__(self, i, o, dr=0.1):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True),
                                      nn.Dropout2d(dr), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o))
            self.skip = nn.Conv2d(i, o, 1, bias=False) if i != o else nn.Identity()
            self.act = nn.SiLU(inplace=True)

        def forward(self, x):
            return self.act(self.conv(x) + self.skip(x))

    class UNetL(nn.Module):
        def __init__(self, i=21, o=4, b=32):
            super().__init__()
            self.e1 = UResBlock(i, b); self.e2 = UResBlock(b, 2 * b); self.pool = nn.MaxPool2d(2)
            self.bt = UResBlock(2 * b, 4 * b); self.d2 = UResBlock(6 * b, 2 * b); self.d1 = UResBlock(3 * b, b)
            self.out = nn.Conv2d(b, o, 1)

        def forward(self, x):
            e1 = self.e1(x); e2 = self.e2(self.pool(e1)); bt = self.bt(self.pool(e2))
            d2 = self.d2(torch.cat([F.interpolate(bt, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], 1))
            return self.out(self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1)))

    return Net2, NetB, UNetL


# ---------------------------------------------------------------------------
# Ensamble
# ---------------------------------------------------------------------------
class Ensamble:
    def __init__(self):
        import torch
        from scipy.ndimage import uniform_filter
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        st = np.load(RUTA_STATIC)
        glat, glon, wlat, wlon, dem = st["gfs_lats"], st["gfs_lons"], st["wrf_lats"], st["wrf_lons"], st["dem"]
        self.glat, self.glon, self.wlat, self.wlon = glat, glon, wlat, wlon
        LAT, LON = np.meshgrid(wlat, wlon, indexing="ij")
        self.LAT, self.LON = LAT, LON
        gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
        gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32, device=self.dev)
        DEM1 = torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32, device=self.dev)[None, None]
        # relieve de la ResUNet: altura, media y desviación local (3x3 y 5x5), pendientes
        d = dem.astype(np.float32)
        m3 = uniform_filter(d, 3, mode="nearest"); s3 = np.sqrt(np.maximum(uniform_filter(d ** 2, 3, mode="nearest") - m3 ** 2, 0))
        m5 = uniform_filter(d, 5, mode="nearest"); s5 = np.sqrt(np.maximum(uniform_filter(d ** 2, 5, mode="nearest") - m5 ** 2, 0))
        g0, g1 = np.gradient(d)
        topo = np.stack([d, m3, s3, m5, s5, g0, g1]).astype(np.float32)
        self.U_TOPO = torch.from_numpy((topo - topo.mean((1, 2), keepdims=True)) / (topo.std((1, 2), keepdims=True) + 1e-6)).to(self.dev)

        P = np.load(RUTA_INFER)
        self.P = {k: P[k] for k in P.files}
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=self.dev)
        self.CLIM, self.ASD, self.OFF, self.RSD = t(self.P["CLIM"]), t(self.P["ASD"]), t(self.P["OFF"]), t(self.P["RSD"])
        self.W = np.load(RUTA_W)                                        # (4, 5): RH,T,U,V × CNN,RES,ARQ,ridge,ResUNet

        Net2, NetB, UNetL = _definir_redes()
        ld = lambda m, f: (m.load_state_dict(torch.load(MODELOS / f, map_location=self.dev)), m.to(self.dev).eval())[1]
        self.cnn = [ld(Net2(GRID, DEM1, deep=True), f"modelo_full_semilla{s}.pt") for s in SEM_CNN]
        self.res = [ld(Net2(GRID, DEM1, deep=False), f"modelo_res_semilla{s}.pt") for s in SEM_RES]
        self.arq = [ld(NetB(GRID, DEM1, modo=m), f"modelo_{m}_full_semilla{s}.pt") for m in ("B1", "B2") for s in SEM_B]
        self.unet = [ld(UNetL(), f"modelo_UNet_full_semilla{s}.pt") for s in SEM_U]

    # --- utilidades
    def interp_gfs(self, X):
        glat, glon = self.glat, self.glon
        fy = (self.LAT - glat[0]) / (glat[-1] - glat[0]) * (len(glat) - 1)
        fx = (self.LON - glon[0]) / (glon[-1] - glon[0]) * (len(glon) - 1)
        y0 = np.clip(np.floor(fy).astype(int), 0, len(glat) - 2); x0 = np.clip(np.floor(fx).astype(int), 0, len(glon) - 2)
        wy = (fy - y0)[..., None]; wx = (fx - x0)[..., None]
        a, b, c, d = X[:, y0, x0], X[:, y0, x0 + 1], X[:, y0 + 1, x0], X[:, y0 + 1, x0 + 1]
        return (a * (1 - wy) * (1 - wx) + b * (1 - wy) * wx + c * wy * (1 - wx) + d * wy * wx).astype(np.float32)

    def _ridge(self, Xt, G, hrs):
        P = self.P
        out = np.empty((len(Xt), 70, 35, 4), np.float32)
        for h in np.unique(hrs):
            jj = np.where(hrs == h)[0]
            B = (Xt[jj].reshape(len(jj), -1).astype(np.float64) - P["R_mu"][h]) / P["R_sd"][h]
            for v in range(4):
                z = B @ P["R_beta"][h, v] + P["R_zm"][h, v]
                out[jj, :, :, v] = (z @ P["R_vt"][h, v] + P["R_ym"][h, v]).reshape(len(jj), 70, 35) + G[jj][..., v]
        return out

    def componentes(self, Xw, times, bs=64):
        """Devuelve los 5 componentes [CNN, RES, ARQ, ridge, ResUNet], cada uno (N,70,35,4)."""
        torch = self.torch
        Xw = np.asarray(Xw, np.float32)
        hrs = np.array([int(str(k)[-2:]) for k in times])
        Xt = Xw[:, 2]
        G = self.interp_gfs(Xt)
        xn = ((Xw - self.P["mu_x"]) / self.P["sd_x"]).astype(np.float32)
        # ResUNet: GFS interpolado en t, t-1, t-2 (normalizado) + relieve + hora
        Gn = [((self.interp_gfs(Xw[:, k]) - self.P["U_xm"]) / self.P["U_xs"]).transpose(0, 3, 1, 2).astype(np.float32) for k in (2, 1, 0)]
        sh = np.sin(2 * np.pi * hrs / 24).astype(np.float32); ch = np.cos(2 * np.pi * hrs / 24).astype(np.float32)

        def rh100(a):                                   # el notebook recorta la HR a [0,100] en CADA modelo antes de promediar
            a = a.copy(); a[..., 0] = np.clip(a[..., 0], 0, 100); return a

        pc = [[] for _ in range(4)]
        for s in range(0, len(Xw), bs):
            sl = slice(s, s + bs)
            x = torch.tensor(xn[sl], device=self.dev); h = torch.tensor(hrs[sl], dtype=torch.long, device=self.dev)
            hf = h.float(); g = torch.tensor(G[sl], device=self.dev)
            with torch.no_grad():
                pc[0].append(np.mean([rh100((self.CLIM[h] + m(x, hf) * self.ASD).cpu().numpy()) for m in self.cnn], 0))
                pc[1].append(np.mean([rh100((g + self.OFF[h] + m(x, hf) * self.RSD).cpu().numpy()) for m in self.res], 0))
                pc[2].append(np.mean([rh100((self.CLIM[h] + m(x, hf) * self.ASD).cpu().numpy()) for m in self.arq], 0))
                n = len(x)
                hmap = torch.stack([torch.tensor(sh[sl]), torch.tensor(ch[sl])], 1)[:, :, None, None].expand(n, 2, 70, 35).to(self.dev)
                xu = torch.cat([torch.tensor(Gn[0][sl]), torch.tensor(Gn[1][sl]), torch.tensor(Gn[2][sl])], 1).to(self.dev)
                xu = torch.cat([xu, self.U_TOPO[None].expand(n, -1, -1, -1), hmap], 1)
                pc[3].append(np.mean([rh100(G[sl] + m(xu).permute(0, 2, 3, 1).cpu().numpy() * self.P["U_rs"] + self.P["U_rm"])
                                      for m in self.unet], 0))
        P_cnn, P_res, P_arq, P_unet = [np.concatenate(p).astype(np.float32) for p in pc]
        return [P_cnn, P_res, P_arq, self._ridge(Xt, G, hrs), P_unet]

    def predecir(self, Xw, times):
        comps = self.componentes(Xw, times)
        out = np.stack([sum(self.W[v][k] * comps[k][..., v] for k in range(5)) for v in range(4)], -1)
        out[..., 0] = np.clip(out[..., 0], 0, 100)
        return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Interfaz para app.py
# ---------------------------------------------------------------------------
def cargar_modelo():
    """Devuelve el Ensamble listo, o None si falta algún archivo (la app avisa en rojo y usa el relleno)."""
    faltan = [p.name for p in (RUTA_INFER, RUTA_STATIC, RUTA_W) if not p.exists()]
    if faltan:
        print("[modelo_chacra] Faltan archivos en models/:", faltan)
        return None
    try:
        return Ensamble()
    except Exception as e:                                   # noqa: BLE001
        print("[modelo_chacra] No se pudo cargar el ensamble:", repr(e))
        return None


def cargar_static():
    return dict(np.load(RUTA_STATIC))


def predecir(Xw, static, modelo, times):
    """Xw: (N, 3, 17, 13, 4) GFS [t-2, t-1, t] en unidades físicas · times: 'YYYYMMDDHH' UTC de cada ventana.
    Devuelve (Y, aviso): Y (N, 70, 35, 4) · aviso=None si se usó el modelo real."""
    if modelo is None:
        return _predecir_relleno(Xw, static), "No se cargó el ensamble de models/: usando MODELO DE RELLENO (no válido para la entrega)."
    try:
        Y = modelo.predecir(Xw, times)
        assert Y.shape[1:] == (70, 35, 4), Y.shape
        return Y, None
    except Exception as e:                                   # noqa: BLE001
        return _predecir_relleno(Xw, static), f"Falló el modelo ({e!r}): usando MODELO DE RELLENO."


def gfs_vecino(Xt, static):
    """'Pronóstico global 27 km': cada celda WRF toma el valor de su celda GFS más cercana (fila 0 = sur)."""
    ri = np.abs(GFS_LATS[None, :] - static["wrf_lats"][:, None]).argmin(axis=1)
    cj = np.abs(GFS_LONS[None, :] - static["wrf_lons"][:, None]).argmin(axis=1)
    return Xt[:, ri][:, :, cj].astype(np.float32)
