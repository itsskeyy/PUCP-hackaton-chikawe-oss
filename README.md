# AndesBlancos.ai — Alertas Agroclimáticas de Alta Resolución (Callejón de Huaylas)

Aplicativo de soporte a la decisión agrícola que transforma pronósticos meteorológicos globales (GFS ~27 km) en mapas horarios de **3 km de resolución** mediante *downscaling* con Deep Learning, generando alertas diarias y boletines bilingües (**español y quechua ancashino**) para pequeños y medianos agricultores del Callejón de Huaylas (Áncash).

* **Aplicativo en vivo:** https://andesblancos-ai.streamlit.app/
* **Video Pitch (máx. 5 min):** https://www.youtube.com/watch?v=mC2MUHNGz9M
* **Reporte técnico del producto:** Ver [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md)

## Equipo — chikaweños
* Keith Milagros Salas Reategui
* Paolo Francisco Solano Chuquillanqui
* Jorge Francisco Sallo Escalante

---

## ¿Qué resuelve?
En los valles interandinos de Áncash (2,320 m a 3,490 m s. n. m.), los pronósticos tradicionales de 27 km mezclan el fondo cálido del valle con los nevados de la Cordillera Blanca. **AndesBlancos.ai** enmascara zonas no agrícolas (> 4,200 m) y traduce temperatura, humedad relativa y viento a 3 km en **tres decisiones concretas** para **17 cultivos locales**:
1. **Alerta de heladas:** Hora exacta, temperatura mínima y diferenciación entre *helada blanca* y *helada negra* con medidas de mitigación.
2. **Ventana de fumigación:** Identificación de las horas seguras del día con viento menor a 11 km/h para evitar deriva de insumos.
3. **Riego y sanidad vegetal:** Alerta por acumulación de horas críticas de humedad para hongos (rancha, mildiu, roya, etc.) y difusión directa por **WhatsApp en español y quechua ancashino**.

---

## Ejecución en local (3 pasos)

Los pesos del ensamble y los datos estáticos del relieve ya están incluidos en `models/`, por lo que **no es necesario descargar `train.npz` ni `test.npz`** para correr la aplicación:

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/itsskeyy/PUCP-hackaton-chikawe-oss.git
   cd PUCP-hackaton-chikawe-oss
   ```

2. **Crear el entorno e instalar dependencias:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # en Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Ejecutar la aplicación:**
   ```bash
   streamlit run app/app.py
   ```

La primera carga tarda unos segundos porque lee los pesos de `models/`. Si aparece un aviso rojo que dice que se usa el "modelo de relleno", el modelo no cargó: revisa que estén todos los archivos de `models/`.

---

## Contenido del repositorio

* `app/`: el producto (`app.py`), la conexión con el modelo (`modelo_chacra.py`) y la descarga del GFS de Open-Meteo (`gfs_forecast.py`).
* `models/`: pesos del ensamble final (los mismos de la submission de Kaggle, 0.503 en el leaderboard público). Ver `models/README.md`.
* `train/`: notebook reproducible de entrenamiento (`submission_notebook.ipynb`) y scripts para exportar y verificar el modelo. Para reentrenar hay que bajar la data de Kaggle a `data/`.
* `REPORTE_PRODUCTO.md`: reporte del producto.

**Regla de datos:** para entrenar y para la submission de Kaggle se usó solo la data oficial de la competencia. El pronóstico de Open-Meteo se usa únicamente dentro del producto, como entrada del mismo modelo.
