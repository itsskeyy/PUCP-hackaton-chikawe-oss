# AndesBlancos.ai — Alertas Agroclimáticas de Alta Resolución (Callejón de Huaylas)

Aplicativo de soporte a la decisión agrícola que transforma pronósticos meteorológicos globales (GFS ~27 km) en mapas horarios de **3 km de resolución** mediante *downscaling* con Deep Learning, generando alertas diarias y boletines bilingües (**español y quechua ancashino**) para pequeños y medianos agricultores del Callejón de Huaylas (Áncash).

* **Aplicativo en vivo:** [PEGAR_AQUÍ_EL_LINK_DE_STREAMLIT_CLOUD]
* **Video Pitch (máx. 5 min):** [PEGAR_AQUÍ_EL_LINK_PÚBLICO_DEL_VIDEO]
* **Reporte técnico del producto:** Ver [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md)

## Equipo — chikaweños
* [Integrante 1]
* [Integrante 2]
* [Integrante 3]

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
   git clone [PEGAR_AQUÍ_LA_URL_DE_TU_GITHUB]
   cd [NOMBRE_DE_LA_CARPETA_DEL_REPO]
