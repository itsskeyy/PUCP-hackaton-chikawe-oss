"""
ChacraClima 3K · Puente entre la app y el modelo entrenado (models/modelo.pt).

Todo lo que hay que adaptar a TU entrenamiento está marcado con  >>> AQUÍ <<<
Si el modelo no se puede cargar, la app corre con un MODELO DE RELLENO (interpolación +
corrección por altura) y muestra un aviso rojo. NO entregues así: el reto exige tu modelo.
"""
from pathlib import Path

import numpy as np

from gfs_forecast import LATS as GFS_LATS, LONS as GFS_LONS
from ejemplo_producto import predecir as _predecir_relleno, _interpolar_a_wrf

RAIZ = Path(__file__).resolve().parent.parent
RUTA_PESOS = RAIZ / "models" / "modelo.pt"
# >>> AQUÍ <<< guarda en models/norm.npz las estadísticas de normalización de TU entrenamiento:
#   x_mean, x_std (4,)  · y_mean, y_std (4,)  · dem_mean, dem_std (escalares)
RUTA_NORM = RAIZ / "models" / "norm.npz"


# ---------------------------------------------------------------------------
# 1. ARQUITECTURA
# ---------------------------------------------------------------------------
def crear_arquitectura():
    """>>> AQUÍ <<< importa o pega la clase EXACTA del notebook y devuelve la instancia
    con los mismos hiperparámetros del entrenamiento. Ejemplo:
        from train.mi_red import ResUNetPP          # o copia la clase en app/mi_red.py
        return ResUNetPP(in_ch=13, out_ch=4, base=32)
    """
    raise NotImplementedError("Falta colocar la arquitectura en modelo_chacra.crear_arquitectura()")


def cargar_modelo():
    """Devuelve el modelo en eval(), o None si no se pudo cargar (la app usará el relleno)."""
    if not RUTA_PESOS.exists():
        return None
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        try:                                           # si guardaron TorchScript (torch.jit.save)
            m = torch.jit.load(str(RUTA_PESOS), map_location=dev)
        except Exception:                              # si guardaron solo state_dict (lo pedido por el README)
            m = crear_arquitectura()
            m.load_state_dict(torch.load(str(RUTA_PESOS), map_location=dev))
        return m.to(dev).eval()
    except Exception as e:                             # noqa: BLE001
        print("[modelo_chacra] No se pudo cargar el modelo:", repr(e))
        return None


# ---------------------------------------------------------------------------
# 2. PREPROCESADO / POSTPROCESADO  (deben ser IDÉNTICOS al entrenamiento)
# ---------------------------------------------------------------------------
def preparar_entrada(Xw, static):
    """
    Xw: (N, 3, 17, 13, 4) GFS [t-2, t-1, t] en unidades físicas, fila 0 = norte.
    Devuelve tensor float32 (N, C, 70, 35).

    >>> AQUÍ <<< ajusta al input REAL de tu red. Este es un ejemplo razonable:
      12 canales GFS (3 horas x 4 variables) interpolados a la grilla WRF + 1 canal DEM, normalizados.
    """
    import torch
    nrm = np.load(RUTA_NORM)                           # >>> AQUÍ <<< falta models/norm.npz
    N = len(Xw)
    canales = []
    for k in range(Xw.shape[1]):
        g = _interpolar_a_wrf(Xw[:, k], static["wrf_lats"], static["wrf_lons"])   # (N,70,35,4) fila0=sur
        canales.append(((g - nrm["x_mean"]) / nrm["x_std"]).transpose(0, 3, 1, 2))
    dem = ((static["dem"] - nrm["dem_mean"]) / nrm["dem_std"]).astype(np.float32)
    canales.append(np.broadcast_to(dem, (N, 1) + dem.shape))
    return torch.from_numpy(np.concatenate(canales, axis=1).astype(np.float32))


def desnormalizar_salida(y):
    """y: ndarray (N, 4, 70, 35) normalizado -> (N, 70, 35, 4) en RH %, T K, U, V m/s.
    >>> AQUÍ <<< si tu red predice el residuo sobre el GFS interpolado, súmalo aquí."""
    nrm = np.load(RUTA_NORM)
    return (y.transpose(0, 2, 3, 1) * nrm["y_std"] + nrm["y_mean"]).astype(np.float32)


def predecir(Xw, static, modelo):
    """Devuelve (Y, aviso). aviso=None si se usó el modelo real; texto si se usó el relleno."""
    if modelo is None:
        return _predecir_relleno(Xw, static), "No se cargó models/modelo.pt: usando MODELO DE RELLENO."
    try:
        import torch
        x = preparar_entrada(Xw, static)
        dev = next(modelo.parameters()).device
        salidas = []
        with torch.no_grad():
            for i in range(0, len(x), 64):
                salidas.append(modelo(x[i:i + 64].to(dev)).float().cpu().numpy())
        Y = desnormalizar_salida(np.concatenate(salidas))
        Y[..., 0] = np.clip(Y[..., 0], 0, 100)         # RH física
        assert Y.shape[1:] == (70, 35, 4), Y.shape
        return Y, None
    except Exception as e:                             # noqa: BLE001
        return _predecir_relleno(Xw, static), f"Falló el modelo ({e!r}): usando MODELO DE RELLENO."


# ---------------------------------------------------------------------------
# 3. "Pronóstico global 27 km": cada celda WRF toma el valor de su celda GFS (se ven los bloques)
# ---------------------------------------------------------------------------
def gfs_vecino(Xt, static):
    """Xt: (N, 17, 13, 4) -> (N, 70, 35, 4) por vecino más cercano (fila 0 = sur)."""
    ri = np.abs(GFS_LATS[None, :] - static["wrf_lats"][:, None]).argmin(axis=1)
    cj = np.abs(GFS_LONS[None, :] - static["wrf_lons"][:, None]).argmin(axis=1)
    return Xt[:, ri][:, :, cj].astype(np.float32)
