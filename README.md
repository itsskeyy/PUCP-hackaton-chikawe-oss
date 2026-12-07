# ChacraClima 3K

**Hackathon IA PUCP 2026 · equipo chikaweños**

Alertas agrícolas para el Callejón de Huaylas (Áncash). Tomamos el pronóstico global GFS (celdas de ~27 km), lo bajamos a 3 km con un modelo de IA y lo convertimos en avisos concretos para el agricultor: si va a helar esta noche, cuándo conviene fumigar y si hay que regar.

- **Producto:** [link al aplicativo o "se ejecuta en local, ver más abajo"]
- **Video pitch:** [link]
- **Reporte:** [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md)

**Integrantes:** Keith Milagros Salas Reategui, Paolo Francisco Solano Chuquillanqui, Jorge Francisco Sallo Escalante

## Qué hace

El agricultor elige su comunidad (o toca su parcela en el mapa) y su cultivo, sin crear cuenta. La app le muestra tres tarjetas con semáforo y qué hacer:

1. **Helada de la madrugada**, con la temperatura de daño propia de cada uno de los 17 cultivos.
2. **Fumigación y viento**, con la mejor franja de la mañana y las horas seguras.
3. **Riego y humedad**, con avisos de tarde seca y de riesgo de hongos (rancha, mildiu, etc.).

También genera un boletín para WhatsApp en español y quechua (el quechua es un borrador). Hay una vista "Completa" para el jurado que compara el pronóstico global de 27 km con el de 3 km del modelo.

## Cómo funciona

```text
Open-Meteo (GFS 17×13)  →  ventanas de 3 horas  →  ensamble de IA  →  mapas 70×35 (3 km)
                                                                      ↓
                                      reglas por cultivo  →  tarjetas + boletín
```

El modelo es **el mismo ensamble con el que competimos en Kaggle** (score público 0.503): 19 redes convolucionales (CNN, CNN residual, B1/B2 y ResUNet) más una regresión ridge por hora, combinadas con pesos propios para cada variable. El detalle está en la sección 1 del [reporte](REPORTE_PRODUCTO.md).

## Cómo ejecutarlo

Necesitas Python 3.10 o más. No hace falta bajar la data de Kaggle para correr el producto.

```bash
git clone https://github.com/itsskeyy/PUCP-hackaton-chikawe-oss.git
cd PUCP-hackaton-chikawe-oss
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

La primera carga tarda unos segundos porque lee los pesos de `models/`. Si la app muestra un aviso rojo diciendo que usa el "modelo de relleno", el modelo no cargó: revisa que estén todos los archivos de `models/`.

El pronóstico viene de Open-Meteo y se guarda una hora en caché (`app/gfs_cache.npz`) para no pasarse del límite gratis de la API. Si no hay internet, la app usa la última caché y lo avisa.

## Estructura del repositorio

```text
├── README.md
├── REPORTE_PRODUCTO.md
├── requirements.txt
├── data/        ← data de Kaggle (no se sube a GitHub; solo hace falta para entrenar)
├── train/
│   ├── submission_notebook.ipynb    ← entrenamiento completo y submission.csv
│   ├── export_inferencia.py         ← genera los .npz de models/ a partir de data/
│   └── verificar_reproduccion.py    ← compara el ensamble contra un CSV de Kaggle
├── models/      ← pesos del modelo final (ver models/README.md)
└── app/
    ├── app.py             ← el producto (Streamlit)
    ├── modelo_chacra.py   ← carga el ensamble y predice 70×35 desde el GFS
    ├── gfs_forecast.py    ← descarga el GFS de Open-Meteo
    └── ejemplo_producto.py
```

## Reproducir el entrenamiento

1. Baja la data de Kaggle desde la raíz del repositorio:

   ```bash
   pip install kaggle
   kaggle competitions download -c hackathon-ia-pucp-2026
   unzip hackathon-ia-pucp-2026.zip -d data/
   ```

2. Abre `train/submission_notebook.ipynb` en Colab o Kaggle (con GPU) y córrelo de principio a fin. Usa solo la data oficial, tiene las semillas fijas y genera el `submission.csv`. Si encuentra pesos con el mismo nombre en `models/`, los reutiliza. Para entrenar desde cero, saca los `.pt` de esa carpeta.
3. Para que el producto use un entrenamiento nuevo, corre `python train/export_inferencia.py` desde la raíz. Regenera los `.npz` de `models/`.
4. Para comprobar que el ensamble reproduce tu submission:

   ```bash
   python train/verificar_reproduccion.py submission.csv
   ```

## Reglas de datos

Para entrenar y para la submission de Kaggle usamos solo la data oficial de la competencia. El pronóstico de Open-Meteo (`app/gfs_forecast.py`) se usa solo dentro del producto, como entrada del mismo modelo.

## Limitaciones

El modelo trabaja con celdas de 3 km, no con parcelas. Se entrenó con datos de febrero a junio, así que es menos confiable en la temporada de lluvias. El viento es la variable más débil. Los umbrales por cultivo no están validados por un agrónomo y el quechua es un borrador. Más detalle en la sección 6 del [reporte](REPORTE_PRODUCTO.md).
