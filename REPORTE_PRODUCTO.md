# Reporte del producto · chikaweños

**Integrantes:** Keith Milagros Salas Reategui, Paolo Francisco Solano Chuquillanqui, Jorge Francisco Sallo Escalante

**Producto:** [link al aplicativo o "se ejecuta en local, ver README"]
**Video pitch:** [link]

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

Es para el agricultor del Callejón de Huaylas, en Áncash: el que siembra papa, maíz, quinua, habas o frutales en chacras que van desde el fondo del valle (unos 2 300 m) hasta cerca de los 3 500 m.

Hoy decide si cubre las plantas, si hace humo en la madrugada, si fumiga o si riega con lo que ve del cielo, con su experiencia y con el pronóstico del celular, que viene de una celda de 27 km. Esa celda junta el valle y los cerros en un solo número, así que la helada que le cae a su chacra puede no aparecer en el aviso.

Con el producto elige su comunidad (o toca su parcela en el mapa) y su cultivo, y la app le dice qué hacer esa noche y al día siguiente. No necesita cuenta ni leer un mapa.

## 3. ¿Cuál es la propuesta de valor del producto?

Le damos una recomendación concreta, por cultivo y por lugar, en vez de una temperatura. Para eso pasamos de celdas de 27 km a celdas de 3 km (unas 80 veces más detalle por área), y esa mejora se nota en los números: en la validación el GFS interpolado saca −0.13 y nuestro ensamble ronda 0.5.

Todavía no medimos cuánto dinero o cuánta cosecha se salva con esto. No tenemos datos de campo para afirmarlo y preferimos no inventar una cifra.

## 4. ¿Por qué tu producto es diferente a algo usual?

Una app de clima da temperatura y probabilidad de lluvia para un punto. La nuestra traduce el pronóstico en decisiones:

- **Helada por cultivo.** Cada uno de los 17 cultivos tiene su temperatura de daño (la papa no aguanta lo mismo que la cebada) y una acción distinta para esa noche.
- **Fumigación.** Busca la franja de la mañana con poco viento y dice cuántas horas seguras hay.
- **Riego y hongos.** Mira la humedad y la temperatura para avisar de tardes muy secas o de noches húmedas que favorecen la rancha, el mildiu u otras enfermedades del cultivo elegido.
- **Boletín para WhatsApp**, en español y en quechua, para pasarlo en la comunidad o en el comité de regantes.
- **Vista para el jurado.** Una segunda pantalla compara lado a lado el pronóstico global de 27 km con el nuestro de 3 km, para ver qué gana el modelo.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. La app baja el pronóstico GFS de Open-Meteo para la zona (la malla de 17×13) y lo guarda una hora para no gastar la API.
2. Arma ventanas de tres horas y las pasa por el mismo ensamble que subimos a Kaggle. Salen mapas de 70×35 celdas con HR, T, U y V para las próximas horas.
3. Tapa las celdas por encima de 4 200 m, que son nieve y no sirven para cultivar.
4. Toma la celda de la comunidad o parcela elegida y aplica reglas simples: temperatura mínima de la madrugada contra el umbral del cultivo, viento de la mañana contra 3 m/s para fumigar, humedad contra el valor que favorece la enfermedad.
5. Muestra tres tarjetas (helada, fumigación y viento, riego y humedad) con un color de semáforo y una acción en lenguaje sencillo, y genera el boletín.

Alrededor del modelo solo usamos Open-Meteo para el GFS. No usamos un LLM: los textos del boletín y las acciones salen de plantillas, y el quechua es una traducción en borrador.

## 6. Limitaciones y próximos pasos

**Dónde falla o es menos confiable**

- Una celda de 3 km no es una parcela. En una quebrada angosta o una ladera la helada real puede ser distinta a la del promedio de la celda.
- El viento es la variable más débil. Más de la mitad de su error viene ya del GFS y el modelo no lo arregla del todo, así que la parte de fumigación hay que leerla con más cuidado.
- Entrenamos con datos de febrero a junio de 2024. En diciembre y enero (lluvias) el modelo no vio ejemplos, así que es menos confiable en esa época.
- Los umbrales de daño y las acciones por cultivo son valores generales, no están validados por un agrónomo. El quechua tampoco lo revisó un hablante nativo.
- No comparamos las alertas con estaciones reales, así que no sabemos todavía cuántas heladas acertamos en campo.
- Dependemos de Open-Meteo: si no responde, la app usa la última caché y avisa que es antigua.

**Con más tiempo**

- Validar umbrales y acciones con un agrónomo o con la gente de la zona, y corregir el quechua con un hablante de Áncash.
- Comparar con estaciones del SENAMHI para medir de verdad cuántas heladas detectamos frente al GFS.
- Corregir la temperatura por la altura real de cada chacra (el código ya lo tiene, falta calibrarlo y activarlo).
- Mandar la alerta por WhatsApp automáticamente en la tarde, en vez de que la persona tenga que entrar a la app.
- Reentrenar con más meses para cubrir toda la temporada de lluvias.
