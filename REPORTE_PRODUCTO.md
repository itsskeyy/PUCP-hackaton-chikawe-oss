# Reporte del producto · chikaweños


**Integrantes:** Keith Milagros Salas Reategui, Paolo Francisco Solano Chuquillanqui , Jorge Francisco Sallo Escalante

**Producto:** https://andesblancos-ai.streamlit.app/
**Video pitch:** https://www.youtube.com/watch?v=mC2MUHNGz9M

---

## 1. ¿Qué modelo o arquitectura usaron?

Usamos un ensamble: varios modelos distintos que predicen lo mismo y cuyas respuestas se promedian con pesos propios para cada variable (HR, T, U y V). Todo se entrenó solo con la data oficial de la competencia.

Cada red recibe las tres últimas horas del GFS (la malla de 17×13), la hora del día y el relieve a 3 km. La red sube el GFS a la malla de 70×35 y aprende cuánto se aleja el WRF de lo normal para esa hora, o cuánto corrige al GFS interpolado en la versión residual.

Los modelos del ensamble son:

- una CNN con bloques residuales y convoluciones dilatadas (5 semillas),
- una CNN residual más chica, que corrige al GFS (3 semillas),
- dos variantes de la CNN, B1 y B2, que cambian en qué momento se sube de resolución (4 semillas cada una),
- una ResUNet, entrenada con una pérdida que pesa cada variable como lo hace la métrica de Kaggle (3 semillas),
- una regresión ridge por hora del día, que trabaja sobre 15 componentes principales del error y le da más peso a los días recientes.

Para validar separamos el 16–30 de junio de 2024: reentrenamos sin esas fechas y con esa quincena calculamos los pesos del ensamble. Como son pocos días, los pesos se probaron fuera de muestra (partiendo la quincena en medios días) y se acercaron a una receta fija para que no se ajusten de más a esos días. Para la entrega reentrenamos todo con el train completo.

| | |
|---|---|
| Arquitectura | Ensamble de 19 redes convolucionales (CNN, residual, B1/B2 y ResUNet) más una ridge por hora |
| Parámetros / tamaño de los pesos | 7,2 millones de parámetros en las redes. 29 MB de pesos (.pt) más 21 MB de la ridge y las normalizaciones |
| Score en el leaderboard público | 0.503 |
| Score en tu validación local | GFS interpolado sin modelo: −0.13. Ridge sola: 0.44. Ensamble: [COMPLETAR] |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | Unos 5 segundos en una CPU de 2 núcleos, sin GPU (más unos segundos al cargar los pesos) |

## 2. ¿Para quién es y qué problema le resuelve?

Pequeños y medianos agricultores del Callejón de Huaylas (Áncash), junto con juntas de regantes y extensionistas agrarios que difunden alertas en sus comunidades. Abarca productores desde Caraz (2,320 m) hasta Recuay (3,490 m) que manejan 17 cultivos locales. Hoy, los pronósticos globales (~27 km) promedian el fondo del valle con laderas y nevados, dejando al agricultor a ciegas sobre su microclima. Sin datos locales, no protege sus surcos a tiempo frente a una helada, fumiga con viento fuerte desperdiciando insumos, o riega por la tarde favoreciendo hongos como la rancha o el mildiu.

## 3. ¿Cuál es la propuesta de valor del producto?

AndesBlancos.ai transforma pronósticos meteorológicos a 3 km de resolución (frente a los 27 km del pronóstico global) en alertas accionables a 72 horas y boletines listos para WhatsApp en español y quechua ancashino para 17 cultivos del Callejón de Huaylas (de 2,320 a 3,490 m). Gracias a ello, el agricultor evita pérdidas de cosecha por heladas nocturnas, ahorra insumos al fumigar solo en ventanas seguras (< 11 km/h) y previene brotes de hongos al ajustar el riego de su parcela.

## 4. ¿Por qué tu producto es diferente a algo usual?

A diferencia de una app de clima común o un mapa genérico de temperaturas, **AndesBlancos.ai** está diseñado para que el agricultor tome decisiones inmediatas sin tener que interpretar datos meteorológicos:

* **Acciones por cultivo, no datos crudos:** Traduce temperatura, humedad y viento en tres decisiones diarias (mitigación de helada blanca o negra, ventana segura de fumigación < 11 km/h y alerta de hongos) calibradas para **17 cultivos** del Callejón de Huaylas.
* **Microclima real del valle (3 km):** Mientras las apps tradicionales (~27 km) promedian el valle con las cumbres, nuestro modelo captura el relieve a 3 km y enmascara zonas sobre **4,200 m s. n. m.** para que el frío de los nevados no genere falsas alarmas en las chacras.

* **Difusión por WhatsApp en español y quechua ancashino:** Genera boletines bilingües listos para compartir en juntas de regantes y grupos comunitarios sin obligar al agricultor a navegar por gráficos complejos, operando incluso con caché local ante baja conectividad rural.
  
* **Transparencia técnica en vivo:** Permite comparar celda por celda el pronóstico global (27 km) frente al modelo de IA (3 km) para evidenciar dónde la alta resolución cambia la decisión en campo.

## 5. ¿Cómo usa el producto la salida de tu modelo?

flujo de trabajo:

1. **Descarga del pronóstico global (`gfs_forecast.py`):** Obtiene de la API de Open-Meteo el pronóstico GFS actual (72 horas hacia adelante y 2 horas previas) en la grilla gruesa de `17 × 13` (~27 km) y arma ventanas de tres horas consecutivas (`[t-2, t-1, t]`), guardando un respaldo en caché local (`gfs_cache.npz`).

2. **Downscaling a 3 km (`modelo_chacra.py`):** Procesa las ventanas GFS junto con el mapa de elevación (`static_app.npz`) mediante el ensamble entrenado en Kaggle (19 redes PyTorch —CNN profundas, residuales, B1/B2 y ResUNet— más regresión Ridge combinadas con `W_stack6.npy`), generando mapas horarios de `70 × 35` celdas (~3 km) para humedad (`RH`), temperatura (`T`) y viento (`U`, `V`).
   
3. **Motor de decisión agrícola (`app.py`):** Extrae la serie horaria de la parcela o comunidad elegida, aplica umbrales diferenciados para **17 cultivos** y convierte las variables físicas en recomendaciones operativas.

**Herramientas complementarias alrededor del modelo:**

* **Reglas agronómicas y máscara topográfica:** Descarta celdas sobre **4,200 m s. n. m.** (nevados) y traduce `T`, `RH`, `U` y `V` en tres alertas diarias: riesgo y tipo de helada (blanca o negra), ventana segura de fumigación (< 11 km/h) y acumulación de humedad crítica para hongos.
  
* **Generador de boletines bilingües:** Redacta mensajes listos para reenviar por WhatsApp en **español y quechua ancashino** mediante enlaces directos (`wa.me`) y soporte opcional para WhatsApp Cloud API.
  
* **Visualización interactiva (Streamlit + Plotly):** Permite explorar la grilla de 3 km por sector y comparar en vivo el pronóstico global (27 km) frente a la salida de la IA (3 km).

## 6. Limitaciones y próximos pasos

### ¿Dónde falla o es menos confiable el modelo o el producto?

* **Variables:** El ensamble es muy preciso en **temperatura (`T`)** y **humedad relativa (`RH`)** gracias al relieve (`DEM`), pero presenta mayor error relativo en **viento (`U`, `V`)** debido a la turbulencia y canalización local en quebradas estrechas. Además, no predice precipitación acumulada ni radiación solar.
* **Zonas:** En laderas muy abruptas donde la altitud cambia cientos de metros dentro de una misma celda de 3 × 3 km, la temperatura puntual de una chacra puede variar respecto al promedio de la celda (aunque el sistema incluye ajuste opcional por gradiente térmico de -6.5 °C/km). Las zonas sobre **4,200 m s. n. m.** se enmascaran por ser terreno nevado/no agrícola.
* **Horas y horizonte:** La incertidumbre aumenta en las horas de transición térmica rápida (**amanecer, 5:00–7:00 AM**, y **atardecer, 5:00–7:00 PM**) y después de las **48–72 horas**, cuando se acumula el error del pronóstico global GFS de entrada.
* **Producto:** Las traducciones al **quechua ancashino** y los umbrales de los 17 cultivos son una base técnica inicial que requiere validación participativa en campo.

### ¿Qué se le podría agregar al producto?
* **Bot conversacional de WhatsApp:** Integrar un bot en WhatsApp donde el agricultor solo envíe su ubicación GPS (o escriba su comunidad y cultivo) para recibir al instante las mismas alertas y boletines en español o quechua, eliminando la barrera de entrar a una página web y facilitando la adopción rural.
* **Notas de voz breves en quechua y español:** Añadir mensajes de audio cortos junto al texto para agricultores adultos mayores o con baja lectoescritura.
* **Selector fino de altitud de parcela:** Permitir que cada usuario ingrese la altura exacta de su chacra para aplicar el ajuste térmico vertical de forma automática.

### ¿Qué haríamos con más tiempo?
* **Despliegue piloto con juntas de regantes:** Conectar el bot de WhatsApp con **WhatsApp Cloud API** para enviar alertas automáticas todas las tardes (5:00 PM) a listas de difusión comunitarias en el Callejón de Huaylas.
* **Validación lingüística y agronómica en campo:** Revisar los mensajes en quechua ancashino con hablantes nativos de Áncash y calibrar los umbrales por cultivo junto a extensionistas del INIA y agencias agrarias locales.
* **Calibración con estaciones SENAMHI y destilación del modelo:** Incorporar datos reales de estaciones locales para corregir sesgos por microcuenca y comprimir el ensamble de 19 redes en un modelo más liviano para reducir costos de servidor.
