"""
ChacraClima 3K · Hackathon IA PUCP 2026 (Reto Cordillera Blanca)
Ejecutar desde la raíz del repo:   streamlit run app/app.py

GFS real (Open-Meteo) -> models/modelo.pt -> semáforo agrícola + boletín WhatsApp + evidencia 3 km vs 27 km.
Los puntos pendientes están marcados con  >>> AQUÍ <<<
"""
import os
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from gfs_forecast import get_gfs_forecast, make_windows
import modelo_chacra as mc

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
RUTA_STATIC = RAIZ / "data" / "static.npz"
CACHE_GFS = APP / "gfs_cache.npz"   # >>> AQUÍ <<< opcional: sube un gfs_cache.npz reciente al repo para que la demo
#                                     del jurado funcione sin internet (la app lo marcará como "caché antigua").
DEM_NEVADO = 4200                   # m: sobre esto se enmascara como nevado / no agrícola
UMBRAL_FUMIGAR_MS = 3.0             # m/s (~11 km/h): por debajo, fumigar es seguro
AJUSTE_POR_ALTURA = False           # True: corrige T de la celda a la altura real de la comunidad (-6.5 °C/km)

st.set_page_config(page_title="ChacraClima 3K", page_icon="🌾", layout="wide")

# ---------------------------------------------------------------------------
# CATÁLOGOS  (coordenadas aproximadas y umbrales: >>> AQUÍ <<< validar con INIA / extensionistas)
# ---------------------------------------------------------------------------
COMUNIDADES = {  # nombre: (lat, lon, altitud m)   >>> AQUÍ <<< verificar coordenadas reales
    "Huaraz–Marián": (-9.50, -77.53, 3280),
    "Caraz–Cruz Viva": (-9.07, -77.80, 2320),
    "Yungay–Mancos": (-9.15, -77.72, 2540),
    "Carhuaz–Acopampa": (-9.33, -77.58, 2730),
    "Recuay–Ticapampa": (-9.77, -77.47, 3490),
    "Independencia–Monterrey": (-9.48, -77.53, 2980),
}
OPCION_MAPA = "📍 Parcela elegida en el mapa"

# t_dano: °C desde donde la helada daña · rh: % de HR que favorece la enfermedad · viento: sensible a viento fuerte
CULTIVOS = {
    "Tubérculos andinos": {
        "Papa": dict(t_dano=0.0, enf="rancha", rh=85, viento=False),
        "Olluco": dict(t_dano=-0.5, enf="rancha y pudrición", rh=85, viento=False),
        "Oca": dict(t_dano=-1.0, enf="hongos de la hoja", rh=85, viento=False)},
    "Granos y cereales": {
        "Maíz (choclo y morado)": dict(t_dano=0.0, enf="pudrición de mazorca", rh=90, viento=True),
        "Trigo": dict(t_dano=-2.0, enf="roya amarilla", rh=80, viento=False),
        "Cebada": dict(t_dano=-2.0, enf="roya y mancha de la hoja", rh=80, viento=False),
        "Quinua": dict(t_dano=-1.0, enf="mildiu", rh=85, viento=False)},
    "Leguminosas": {
        "Tarwi / chocho": dict(t_dano=-2.0, enf="antracnosis", rh=85, viento=False),
        "Habas": dict(t_dano=-1.0, enf="mancha chocolate", rh=85, viento=False),
        "Arveja": dict(t_dano=-1.0, enf="oídio y mildiu", rh=80, viento=False)},
    "Frutales de valle": {
        "Fresas": dict(t_dano=0.0, enf="botrytis (moho gris)", rh=85, viento=False),
        "Arándanos": dict(t_dano=-1.0, enf="botrytis (moho gris)", rh=85, viento=False),
        "Palta": dict(t_dano=0.5, enf="antracnosis", rh=85, viento=True)},
    "Hortalizas, forrajes y aromáticas": {
        "Alfalfa": dict(t_dano=-3.0, enf="oídio", rh=80, viento=False),
        "Hortalizas": dict(t_dano=0.0, enf="mildiu y podredumbre", rh=85, viento=False),
        "Cedrón": dict(t_dano=0.0, enf="hongos de la hoja", rh=85, viento=False),
        "Muña": dict(t_dano=-1.0, enf="exceso de humedad", rh=85, viento=False)},
}
ACCION_HELADA = {  # >>> AQUÍ <<< afinar con un agrónomo
    "Tubérculos andinos": "Riega ligero al atardecer y haz humo con residuos secos hacia las 3 AM. Cubre con paja los surcos tiernos.",
    "Granos y cereales": "Riega ligero al atardecer. Si hay espiga o flor, haz humo con rastrojo seco hacia las 3 AM.",
    "Leguminosas": "Cubre las plantas jóvenes con paja o malla y riega ligero al atardecer.",
    "Frutales de valle": "Cubre flores y brotes con manta o malla, y haz humo a barlovento hacia las 3 AM.",
    "Hortalizas, forrajes y aromáticas": "Cubre con plástico o paja, y riega ligero al atardecer. Cosecha lo que ya esté listo.",
}
QU_NIVEL = {  # >>> AQUÍ <<< BORRADOR: validar TODO el quechua con un hablante nativo de Ancash antes de la final
    "Sin riesgo": "Mana qasachu", "Vigilar": "Cuidakuy, chiri kanqa",
    "Helada blanca": "Yuraq qasa", "Helada negra": "Yana qasa", "Sin datos": "Mana willakuy",
}
COL = {"verde": ("#e8f5e9", "#2e7d32", "🟢"), "ambar": ("#fff8e1", "#f9a825", "🟡"),
       "rojo": ("#ffebee", "#c62828", "🔴"), "gris": ("#eceff1", "#607d8b", "⚪")}


# ---------------------------------------------------------------------------
# DATOS + MODELO (con caché)
# ---------------------------------------------------------------------------
@st.cache_resource
def cargar_static():
    return dict(np.load(RUTA_STATIC))


@st.cache_resource
def cargar_modelo():
    return mc.cargar_modelo()


@st.cache_data(ttl=3600, show_spinner="Descargando pronóstico GFS actual y corriendo el modelo…")
def correr(_modelo, _static):
    """GFS actual -> ventanas [t-2,t-1,t] -> modelo IA (3 km) + vecino GFS (27 km). Refresca cada hora."""
    try:
        X, t = get_gfs_forecast(forecast_hours=72, past_hours=2, cache_path=str(CACHE_GFS), cache_max_age_h=1.0)
        origen = "en vivo (Open-Meteo GFS)"
    except Exception:                                   # sin internet / límite de la API
        if not CACHE_GFS.exists():
            raise
        d = np.load(CACHE_GFS)
        X, t, origen = d["X"], d["times"], "caché antigua (sin conexión)"
    Xw, tw = make_windows(X, t)
    Xw, tw = Xw[2:], tw[2:]                             # las 2 primeras ventanas repiten horas
    Y, aviso = mc.predecir(Xw, _static, _modelo)
    Yg = mc.gfs_vecino(Xw[:, -1], _static)
    idx = pd.to_datetime(tw, format="%Y%m%d%H") - pd.Timedelta(hours=5)   # UTC -> hora Perú
    return dict(Y=Y, Yg=Yg, idx=idx, origen=origen, aviso=aviso)


# ---------------------------------------------------------------------------
# LÓGICA AGRÍCOLA
# ---------------------------------------------------------------------------
def fmt_h(ts):
    return ts.strftime("%I:%M %p").lstrip("0")


def runs(mask):
    out, ini = [], None
    for k, v in enumerate(mask):
        if v and ini is None:
            ini = k
        if not v and ini is not None:
            out.append((ini, k - 1)); ini = None
    if ini is not None:
        out.append((ini, len(mask) - 1))
    return out


def desc_viento(kmh):
    return "calma o brisa suave" if kmh < 11 else "viento moderado" if kmh < 20 else "viento fuerte"


def evaluar(T, RH, W, idx, cu, cat, ahora):
    """T °C, RH %, W m/s (arrays 1D alineados con idx en hora Perú). Devuelve 3 tarjetas (dict)."""
    hoy = ahora.normalize()
    f_mad = hoy if ahora.hour < 9 else hoy + pd.Timedelta(days=1)
    f_dia = hoy if ahora.hour < 16 else hoy + pd.Timedelta(days=1)
    dia = "hoy" if f_dia == hoy else "mañana"
    d, h = idx.normalize(), idx.hour
    m_mad, m_dia = (d == f_mad) & (h <= 8), (d == f_dia) & (h >= 6) & (h <= 17)
    m_tarde, m_24 = (d == f_dia) & (h >= 12) & (h <= 17), (d == f_dia)
    nd = dict(color="gris", nivel="Sin datos", dato="El pronóstico no cubre este horario.", accion="Vuelve a consultar más tarde.",
              qu="Mana willakuy", nivel_key="Sin datos")

    # --- Tarjeta 1: helada de la madrugada
    c1 = dict(nd, titulo="Helada esta madrugada")
    if m_mad.any():
        tm = T[m_mad]; k = tm.argmin(); tmin = float(tm[k]); hcrit = idx[m_mad][k]
        if tmin > 2:
            key, color = "Sin riesgo", "verde"
        elif tmin > 0:
            key, color = "Vigilar", "ambar"
        else:
            key = "Helada blanca" if RH[m_mad].mean() >= 80 else "Helada negra"
            color = "rojo" if (key == "Helada negra" or tmin <= cu["t_dano"]) else "ambar"
        nivel = {"Vigilar": "Vigilar: frío cercano a helada"}.get(key, key)
        frio = idx[m_mad][tm <= 0]
        ventana = f", helada entre {fmt_h(frio[0])} y {fmt_h(frio[-1])}" if len(frio) else ""
        accion = ("No se espera daño por frío." if color == "verde" else
                  ACCION_HELADA[cat] + f" Tu cultivo se daña desde {cu['t_dano']:.0f} °C.")
        c1.update(color=color, nivel=nivel, nivel_key=key, accion=accion,
                  dato=f"Mínima {tmin:.0f} °C hacia las {fmt_h(hcrit)}{ventana}.",
                  qu=f"{QU_NIVEL[key]} · {tmin:.0f}°C · {fmt_h(hcrit)}")

    # --- Tarjeta 2: fumigación y viento
    c2 = dict(nd, titulo=f"Fumigación y viento ({dia})")
    ii = np.where(m_dia)[0]
    if len(ii):
        w = W[ii]; seguro = w < UMBRAL_FUMIGAR_MS; n = int(seguro.sum()); r = runs(seguro)
        if r:
            a, b = max(r, key=lambda x: x[1] - x[0])
            franja = f"{fmt_h(idx[ii[a]])} a {fmt_h(idx[ii[b]] + pd.Timedelta(hours=1))}"
            desc = desc_viento(w[a:b + 1].mean() * 3.6)
        color = "verde" if n >= 4 else "ambar" if n >= 1 else "rojo"
        extra = " Tus plantas pueden tumbarse: revisa soportes." if cu["viento"] and w.max() * 3.6 > 25 else ""
        if n == 0:
            nivel, dato, acc, qu = "No fumigar", "Viento fuerte casi todo el día.", "Espera: el viento se llevaría el producto." + extra, "Ama hampichiychu, wayra sinchi"
        else:
            nivel = "Buen día para fumigar" if color == "verde" else "Poco margen para fumigar"
            dato = f"Mejor franja: {franja} ({desc}); {n} h seguras."
            acc, qu = "Fumiga en esa franja y evita el resto." + extra, f"Hampichiy: {franja}"
        c2.update(color=color, nivel=nivel, dato=dato, accion=acc, qu=qu)

    # --- Tarjeta 3: riego y humedad
    c3 = dict(nd, titulo=f"Riego y humedad ({dia})")
    if m_24.any():
        hh = int((RH[m_24] >= cu["rh"]).sum()); rt = float(RH[m_tarde].mean()) if m_tarde.any() else 50.0
        if hh >= 10:
            c3.update(color="rojo", nivel="Alerta de " + cu["enf"], dato=f"Humedad alta por {hh} h seguidas.",
                      accion="Revisa hojas hoy, evita regar por la tarde y airea el cultivo.", qu=f"Ancha hump'i: {cu['enf']}")
        elif hh >= 5:
            c3.update(color="ambar", nivel="Vigilar " + cu["enf"], dato=f"Humedad alta por {hh} h.",
                      accion="Mira las hojas y no riegues de noche.", qu=f"Cuidakuy: {cu['enf']}")
        elif rt < 35:
            c3.update(color="ambar", nivel="Tarde muy seca: regar", dato=f"Humedad de la tarde ~{rt:.0f}%.",
                      accion="Riega temprano o al atardecer.", qu="Chakrata yakuchay")
        else:
            c3.update(color="verde", nivel="Humedad normal", dato=f"Humedad de la tarde ~{rt:.0f}%.",
                      accion="Riego y sanidad normales.", qu="Pacha allin")
    return c1, c2, c3


def tarjeta(c):
    bg, bd, ic = COL[c["color"]]
    st.markdown(
        f"<div style='background:{bg};border-left:8px solid {bd};padding:14px;border-radius:10px;color:#222;min-height:190px'>"
        f"<div style='font-size:.9rem;font-weight:600'>{c['titulo']}</div>"
        f"<div style='font-size:1.35rem;font-weight:800'>{ic} {c['nivel']}</div>"
        f"<div style='margin-top:4px'>{c['dato']}</div>"
        f"<div style='margin-top:8px'><b>Qué hacer:</b> {c['accion']}</div></div>", unsafe_allow_html=True)


def armar_boletin(com, alt, cultivo, c1, c2, c3):
    es = (f"🌾 ChacraClima 3K · {com} ({alt:.0f} m) · {cultivo}\n"
          f"🥶 Madrugada: {c1['nivel']}. {c1['dato']} {c1['accion']}\n"
          f"💨 Fumigación: {c2['nivel']}. {c2['dato']}\n"
          f"💧 Riego/sanidad: {c3['nivel']}. {c3['dato']}")
    qu = (f"🌾 Chakra willakuy · {com} · {cultivo}\n"
          f"🥶 Paqarin: {c1['qu']}\n💨 Wayra: {c2['qu']}\n💧 Yaku: {c3['qu']}")
    return es, qu


def enviar_whatsapp_api(numero, texto):
    """Envío automático (opcional) con WhatsApp Cloud API de Meta.
    >>> AQUÍ <<< faltan WHATSAPP_TOKEN y WHATSAPP_PHONE_ID como variables de entorno (nunca en el código).
    Ojo: texto libre solo se permite dentro de las 24 h de la última respuesta del usuario; fuera de eso
    hay que usar una plantilla aprobada por Meta."""
    token, pid = os.environ.get("WHATSAPP_TOKEN"), os.environ.get("WHATSAPP_PHONE_ID")
    if not token or not pid:
        return False, "Faltan las variables WHATSAPP_TOKEN / WHATSAPP_PHONE_ID."
    r = requests.post(f"https://graph.facebook.com/v20.0/{pid}/messages", timeout=30,
                      headers={"Authorization": f"Bearer {token}"},
                      json={"messaging_product": "whatsapp", "to": numero, "type": "text", "text": {"body": texto}})
    return r.ok, r.text[:300]


# ---------------------------------------------------------------------------
# GRÁFICOS
# ---------------------------------------------------------------------------
def mapa(A, S, var, celda):
    lats, lons, dem = S["wrf_lats"], S["wrf_lons"], S["dem"]      # fila 0 = sur -> Plotly dibuja Norte arriba
    if var == "Temperatura":
        z, cs, un = A[..., 1] - 273.15, "RdBu_r", "°C"
    elif var == "Humedad":
        z, cs, un = A[..., 0], "YlGnBu", "%"
    else:
        z, cs, un = np.hypot(A[..., 2], A[..., 3]) * 3.6, "Purples", "km/h"
    nev = dem > DEM_NEVADO
    fig = go.Figure(go.Heatmap(x=lons, y=lats, z=np.where(nev, np.nan, z), colorscale=cs, colorbar=dict(title=un),
                               hoverinfo="skip"))
    fig.add_trace(go.Heatmap(x=lons, y=lats, z=np.where(nev, 1.0, np.nan), showscale=False, hoverinfo="skip",
                             colorscale=[[0, "#eceff1"], [1, "#cfd8dc"]]))
    LO, LA = np.meshgrid(lons, lats)
    txt = [f"{z[i, j]:.1f} {un} · {dem[i, j]:.0f} m" + (" · nevado" if nev[i, j] else "")
           for i in range(z.shape[0]) for j in range(z.shape[1])]
    fig.add_trace(go.Scatter(x=LO.ravel(), y=LA.ravel(), mode="markers", text=txt, hoverinfo="text",
                             marker=dict(size=7, opacity=0.01), showlegend=False))   # captura de clics
    if var == "Viento":
        s = (slice(2, None, 5), slice(2, None, 5)); ok = ~nev[s]
        ang = (np.degrees(np.arctan2(A[..., 2], A[..., 3])) % 360)[s]    # hacia dónde va el viento
        fig.add_trace(go.Scatter(x=LO[s][ok], y=LA[s][ok], mode="markers", hoverinfo="skip", showlegend=False,
                                 marker=dict(symbol="arrow", size=12, angle=ang[ok], angleref="up", color="black")))
    if celda is not None:
        fig.add_trace(go.Scatter(x=[lons[celda[1]]], y=[lats[celda[0]]], mode="markers", hoverinfo="skip", showlegend=False,
                                 marker=dict(symbol="star", size=16, color="gold", line=dict(width=1.5, color="black"))))
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Longitud", yaxis_title="Latitud",
                      yaxis=dict(scaleanchor="x"), clickmode="event+select", dragmode="pan")
    fig.add_annotation(text="N ↑", xref="paper", yref="paper", x=0.01, y=0.99, showarrow=False, font=dict(size=16))
    return fig


def grafico_48h(idx, ser_ia, ser_gfs, cu):
    """ser_*: dict con T (°C), W (km/h), RH (%) del punto elegido."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("Temperatura (°C)", "Viento (km/h)", "Humedad relativa (%)"))
    for r, k in enumerate(["T", "W", "RH"], start=1):
        fig.add_trace(go.Scatter(x=idx, y=ser_gfs[k], name="Pronóstico global (27 km)", legendgroup="g", showlegend=(r == 1),
                                 line=dict(color="gray", dash="dot")), row=r, col=1)
        fig.add_trace(go.Scatter(x=idx, y=ser_ia[k], name="Modelo IA (3 km)", legendgroup="i", showlegend=(r == 1),
                                 line=dict(color="#1565c0", width=3)), row=r, col=1)
    fig.add_hline(y=cu["t_dano"], line_dash="dash", line_color="red", row=1, col=1, annotation_text="daño del cultivo")
    fig.add_hline(y=UMBRAL_FUMIGAR_MS * 3.6, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=cu["rh"], line_dash="dash", line_color="red", row=3, col=1, annotation_text=cu["enf"])
    pad = pd.Timedelta(minutes=30)

    def banda(mask, color, row):
        for a, b in runs(mask):
            fig.add_vrect(x0=(idx[a] - pad).to_pydatetime(), x1=(idx[b] + pad).to_pydatetime(), fillcolor=color,
                          opacity=0.25, line_width=0, row=row, col=1)
    banda(ser_ia["T"] <= 0, "#4aa3ff", 1)                                       # ventana de helada
    banda((ser_ia["W"] / 3.6 < UMBRAL_FUMIGAR_MS) & (idx.hour >= 6) & (idx.hour <= 17), "#43a047", 2)   # fumigación segura
    banda(ser_ia["RH"] >= cu["rh"], "#ef6c00", 3)                               # humedad de riesgo
    fig.update_layout(height=760, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(title_text="Hora de Perú (UTC−5)", row=3, col=1)
    return fig


# ---------------------------------------------------------------------------
# APP
# ---------------------------------------------------------------------------
if not RUTA_STATIC.exists():
    st.error(f"Falta {RUTA_STATIC}. Baja la data de Kaggle a la carpeta data/ (ver README)."); st.stop()
S = cargar_static()
try:
    R = correr(cargar_modelo(), S)
except Exception as e:                                  # noqa: BLE001
    st.error(f"No se pudo obtener el pronóstico GFS: {e}"); st.stop()
Y, Yg, idx = R["Y"], R["Yg"], R["idx"]
ahora = pd.Timestamp.now(tz="UTC").tz_localize(None) - pd.Timedelta(hours=5)

# Clic en el mapa -> parcela seleccionada (se lee ANTES de dibujar los selectores)
ev = st.session_state.get("mapa")
try:
    pts = ev["selection"]["points"] if ev else []
except Exception:                                       # noqa: BLE001
    pts = []
if pts and st.session_state.get("_clic") != (pts[0]["x"], pts[0]["y"]):
    st.session_state["_clic"] = (pts[0]["x"], pts[0]["y"])
    st.session_state["celda_mapa"] = (int(np.abs(S["wrf_lats"] - pts[0]["y"]).argmin()),
                                      int(np.abs(S["wrf_lons"] - pts[0]["x"]).argmin()))
    st.session_state["comunidad"] = OPCION_MAPA

st.title("🌾 ChacraClima 3K")
st.caption("Alertas agrícolas del Callejón de Huaylas · IA a 3 km sobre el pronóstico global GFS · Hackathon IA PUCP 2026")
vista = st.radio("Vista", ["👩‍🌾 Agricultor (simple)", "🔬 Completa (respaldo técnico)"], horizontal=True, label_visibility="collapsed")
if R["aviso"]:
    st.error("⚠️ " + R["aviso"] + "  (>>> AQUÍ <<< coloca models/modelo.pt, models/norm.npz y la arquitectura en modelo_chacra.py)")

c_a, c_b, c_c = st.columns(3)
com = c_a.selectbox("Comunidad / sector", list(COMUNIDADES) + [OPCION_MAPA], key="comunidad")
cat = c_b.selectbox("Categoría de cultivo", list(CULTIVOS))
cultivo = c_c.selectbox("Cultivo", list(CULTIVOS[cat]))
cu = CULTIVOS[cat][cultivo]

if com == OPCION_MAPA and st.session_state.get("celda_mapa"):
    ci, cj = st.session_state["celda_mapa"]; alt = float(S["dem"][ci, cj]); nombre = f"Parcela del mapa ({S['wrf_lats'][ci]:.2f}, {S['wrf_lons'][cj]:.2f})"
else:
    lat, lon, alt = COMUNIDADES.get(com, COMUNIDADES["Huaraz–Marián"]); nombre = com if com in COMUNIDADES else "Huaraz–Marián"
    ci, cj = int(np.abs(S["wrf_lats"] - lat).argmin()), int(np.abs(S["wrf_lons"] - lon).argmin())
    if com == OPCION_MAPA:
        st.info("Aún no elegiste parcela: haz clic en el mapa (vista Completa). Mostrando Huaraz–Marián.")


def serie(A):
    T = A[:, ci, cj, 1] - 273.15
    if AJUSTE_POR_ALTURA:
        T = T - 0.0065 * (alt - S["dem"][ci, cj])
    return dict(T=T, RH=A[:, ci, cj, 0], W=np.hypot(A[:, ci, cj, 2], A[:, ci, cj, 3]) * 3.6)


si, sg = serie(Y), serie(Yg)
c1, c2, c3 = evaluar(si["T"], si["RH"], si["W"] / 3.6, idx, cu, cat, ahora)
k1, k2, k3 = st.columns(3)
with k1: tarjeta(c1)
with k2: tarjeta(c2)
with k3: tarjeta(c3)
st.caption(f"Datos: {R['origen']} · pronóstico hasta {fmt_h(idx[-1])} del {idx[-1]:%d/%m} (hora de Perú) · celda del modelo a {S['dem'][ci, cj]:.0f} m")

# ---- Boletín WhatsApp
st.subheader("📲 Boletín para WhatsApp")
es, qu = armar_boletin(nombre, alt, cultivo, c1, c2, c3)
b1, b2 = st.columns(2)
b1.markdown("**Español**"); b1.code(es, language=None)
b2.markdown("**Quechua ancashino** (borrador)"); b2.code(qu, language=None)   # >>> AQUÍ <<< validar quechua
b2.caption("⚠️ Borrador: debe ser revisado por un hablante nativo antes de difundirse.")
combinado = es + "\n\n" + qu
tel = st.text_input("Celular (opcional, con 51 y sin +) para enviar directo", placeholder="51987654321")
base = "https://wa.me/" + (tel.strip() if tel.strip().isdigit() else "")
st.link_button("Abrir en WhatsApp (grupo o contacto)", f"{base}?text={urllib.parse.quote(combinado)}")
with st.expander("Envío automático por API de WhatsApp (opcional)"):
    if st.button("Enviar boletín ahora", disabled=not tel.strip().isdigit()):
        ok, msg = enviar_whatsapp_api(tel.strip(), combinado)
        (st.success if ok else st.error)(msg)

# ---- Vista completa
if vista.startswith("🔬"):
    st.divider()
    st.subheader("Evidencia técnica: 3 km (IA) vs 27 km (global)")
    m1, m2, m3 = st.columns([1.2, 1.2, 2])
    capa = m1.radio("Variable", ["Temperatura", "Humedad", "Viento"], horizontal=True)
    modo_ia = m2.toggle("Modelo IA (3 km · relieve real)", value=True)
    h0 = int(np.searchsorted(idx, ahora.floor("h"))); h0 = min(h0, len(idx) - 1)
    k = m3.select_slider("Hora (Perú)", options=list(range(len(idx))), value=h0,
                         format_func=lambda i: f"{idx[i]:%a %d} {fmt_h(idx[i])}")
    st.caption("Mostrando: " + ("**Modelo IA · 3 km**" if modo_ia else "**Pronóstico global · 27 km** (cada bloque = 1 celda GFS)")
               + " · gris = nevado (> 4,200 m) · ⭐ = parcela elegida · haz clic en una celda para ver sus alertas.")
    st.plotly_chart(mapa((Y if modo_ia else Yg)[k], S, capa, (ci, cj)), use_container_width=True,
                    on_select="rerun", selection_mode="points", key="mapa")
    st.plotly_chart(grafico_48h(idx, si, sg, cu), use_container_width=True)
    st.caption("Franjas: azul = ventana de helada · verde = ventana segura para fumigar · naranja = humedad de riesgo de enfermedad.")
    # >>> AQUÍ <<< opcional: métricas de validación (score de Kaggle por variable) y un mapa de 'diferencia 3 km − 27 km'
