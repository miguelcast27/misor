# Reporte del producto · MISOR

**Integrantes:** Miguel Ángel Castillo, Rodrigo Módena, Roel Camacho, Sofia Moreno
**Producto:** [MISOR Andes · misorapp.streamlit.app](https://misorapp.streamlit.app) (también corre en local, ver [README](README.md))
**Video pitch:** [link]

---

## Resumen del producto

**MISOR** hace *downscaling* del pronóstico global **GFS (~27 km)** a la resolución de las simulaciones **WRF (3 km)** de la **Cordillera Blanca**: a partir de las 17 × 13 celdas del GFS predice, hora por hora, mapas de 70 × 35 píxeles de **humedad relativa, temperatura y viento (componentes U y V)**. Sobre esa salida construimos **MISOR Andes**, un pronóstico de montaña que le dice a guías y andinistas qué día conviene subir, a qué hora salir y hasta qué hora hay margen, campamento por campamento.

---

## 1. ¿Qué modelo o arquitectura usaron?

Un **ensamble de redes convolucionales** (7 configuraciones × varias semillas) más un **modelo lineal (ridge) por píxel**. La versión final pasa de **14 redes** (7 × 2 semillas, la v7 que está publicada en `models/` y usa la app) a **28 redes** (7 × 4 semillas). Cada red toma varias horas del GFS alrededor de la hora a predecir (de t−2 a t, de t−2 a t+2 o de t−6 a t+6), normalizadas, más la hora del día; codifica el GFS a 27 km, lo interpola a la grilla de 3 km y lo combina con el relieve (DEM) y un mapa estático aprendido. Predice la **anomalía** respecto de la climatología de esa hora. Usamos tres arquitecturas: `base` (CNN del starter), `v2` (encoder más profundo con bloques residuales dilatados a 3 km) y `unet` (U-Net a tres escalas), con variantes de más peso a los últimos 30 días, promedio exponencial de pesos (EMA) y climatología reciente. El ensamble final es **80 % el promedio simple de las redes + 20 % ridge**, con **suavizado horario** (cada hora se mezcla con sus vecinas) y la humedad recortada a 0–100 %. La pérdida es la propia métrica del leaderboard (RMSE sobre el RMSE de la climatología, promediado por variable).

Validamos con **3 cortes temporales** (segunda quincena de mayo, primera y segunda de junio), entrenando siempre solo con la data anterior a cada corte, como pasa con el test real, y con 2 semillas por prueba. Una idea entraba solo si subía el promedio sin empeorar ningún corte (`train/experimentos_cv.ipynb` y `experimentos_cv2.ipynb`).

Con esta validación, la receta de la v7 (las 7 configuraciones con 2 semillas + 20 % ridge) obtuvo 0.3806 de promedio y 0.3522 en el peor corte; por variable, RH 0.561, T 0.506, U 0.258 y V 0.198. La mejor red sola llegó a 0.3535 y el ridge a 0.2863, así que el ensamble suma ~0.03. El score local es más bajo que el del leaderboard (0.48453) porque cada corte entrena solo con la data anterior (hasta 2 meses menos) y se compara contra una climatología calculada con menos días. Por eso lo usamos para comparar variantes entre sí y no como estimación del leaderboard. El suavizado horario y la versión de 4 semillas no entran en esta validación.

| | |
|---|---|
| Arquitectura | Ensamble de CNN (`base`, `v2`, `unet`; 7 configuraciones × semillas: 14 redes en la v7, 28 en la versión final) + ridge por píxel; promedio 80/20 y suavizado horario |
| Parámetros / tamaño de los pesos | v7 (14 redes): 4.6 millones de parámetros, 18 MB de pesos (`models/`). Versión de 28 redes: [PENDIENTE — confirmar al subir los pesos] |
| Score en el leaderboard público | **0.48507** (versión final de 28 redes; ajustar si cambia al elegir las submissions finales). El modelo publicado en el repositorio (v7, 14 redes) obtiene 0.48453 |
| Score en tu validación local | 0.3806 en promedio de los 3 cortes (0.3522 / 0.4119 / 0.3777) con la receta de la v7 (7 configuraciones × 2 semillas + 20 % ridge). Sale más bajo que en Kaggle porque en cada corte se entrena con menos datos (ver nota arriba) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | v7 (14 redes): ~5 s en la CPU de una laptop, sin GPU (1.4 s en un servidor con 2 núcleos) |

## 2. ¿Para quién es y qué problema le resuelve?

Para **guías de alta montaña y andinistas de la Cordillera Blanca**. Cada expedición tiene una decisión crítica: si se sale al ataque de cumbre esa madrugada y hasta qué hora hay margen para volver. Hoy la toman con pronósticos de sector: entrevistamos por WhatsApp a guías de la Asociación de Guías de Montaña del Perú (AGMP), respondieron 7 y 4 en detalle. Usan Mountain-Forecast, meteoexploration.com, Meteoblue o el SENAMHI, y un solo punto de referencia para toda la cordillera (el Huascarán). Un guía lo resumió así: "puedo tener condiciones climáticas diferentes en el Chopicalqui y en el Pisco, a pesar de que están en un mismo sector". Otro contó que en el Alpamayo "en la pantalla decía que sí íbamos a tener un buen clima", pero en el campo alto no, y tuvieron que bajar.

Con MISOR el guía elige su ruta y ve, para cada día, si conviene subir, **en qué horas hay buen tiempo** y qué condiciones habrá en cada campamento y en la cumbre. Así decide qué día sale, a qué hora sale y vuelve, y si conviene un plan B en otra montaña.

## 3. ¿Cuál es la propuesta de valor del producto?

**El pronóstico de tu ruta, campamento por campamento, convertido en una decisión: qué día subir, a qué hora salir y hasta qué hora hay margen.** El guía no tiene que interpretar mapas: la app aplica los límites que nos dieron los propios guías (viento "con cuidado" desde 25 km/h y "no subir" desde 30, nevada intensa = no subir) y le dice el porqué. Además le llega a la montaña: un resumen por WhatsApp y un mensaje de 160 caracteres para inReach, que es como hoy los guías reciben el pronóstico desde la oficina de Huaraz.

## 4. ¿Por qué tu producto es diferente a algo usual?

Las apps de clima dan un número por celda de ~10 a 27 km, el mismo para el valle, la morrena y la cumbre. MISOR baja a **3 km con un modelo entrenado sobre simulaciones WRF de la propia Cordillera Blanca** y lo lleva a la altitud real de cada punto de la ruta. Lo que lo distingue, y lo que salió de las entrevistas:

- **Decide, no solo muestra:** semáforo por día que mira solo la jornada de cumbre y el punto más exigente de la ruta, con la ventana de buen tiempo en horas exactas ("buen tiempo de 01:00 a 09:00; después nieve").
- **Prioriza lo que hace abortar:** nevada intensa, ventisca que tapa la huella y nubes cerradas con precipitación. El frío solo alerta en extremos, porque se sube con equipo para −20 a −30 °C.
- **Honesto con la incertidumbre:** temperaturas como rangos y no como un número fijo (pedido de un guía), una confianza por día que sale del desacuerdo entre las redes del ensamble, y avisos explícitos de que los valores son estimados por el modelo.
- **Cosas que ninguna app de clima trae:** isoterma de 0 °C calculada con el propio modelo frente a la altitud de cada campamento, alerta de noche templada (la nieve no congela y se debilitan los puentes sobre grietas), noche húmeda en el campamento, hora de sol directo en la cumbre, plan B en otra ruta y ficha que se abre sin internet.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. `app/gfs_forecast.py` descarga el **GFS actual de Open-Meteo** (17 × 13 puntos, 120 horas) y `app/modelo_misor.py` lo pasa por el **mismo ensamble de Kaggle** (mismos pesos en `models/`, diferencia máxima con el notebook ~1e-5). Sale un mapa de 70 × 35 a 3 km por hora de humedad, temperatura y viento, y la desviación entre redes del ensamble.
2. `app/andes.py` toma esos mapas y, para cada punto de la ruta (campo base, campos altos y cumbre): interpola el valor, corrige la temperatura del píxel a la altitud real (−6.5 °C cada 1 000 m), calcula la sensación térmica (fórmula de Environment Canada) y la dirección del viento. Con todos los píxeles de la zona ajusta temperatura frente a altura para obtener la **isoterma de 0 °C**, y con la humedad del modelo detecta noches húmedas en los campamentos.
3. Con eso arma el semáforo por día, la ventana de buen tiempo, los rangos de temperatura, la confianza y el plan B (corre el mismo análisis en las otras rutas).
4. **Alrededor del modelo**, y siempre mostrado aparte, Open-Meteo aporta lluvia, nevada, nubes, tormentas, viento libre a ~5 600 m, UV y horas de sol, que el modelo no predice. La app genera además el resumen de WhatsApp, el mensaje para inReach y la ficha HTML sin internet.

## 6. Limitaciones y próximos pasos

- **Temporada:** el modelo se entrenó con datos de febrero a junio de 2024 y se evaluó en julio y agosto. De septiembre a enero pronostica meses que no vio, y la app lo avisa. Coincide con lo que dijeron los guías: la temporada fuerte de escalada es de mayo a septiembre.
- **Viento y relieve abrupto:** el viento es la variable menos precisa, sobre todo en la zona de montaña, como también reporta el paper base de IA-PUCP (Carhuancho et al., 2025). El viento del modelo es cerca del suelo y en crestas suele ser mayor. A 3 km tampoco se ve el microclima de un campamento (un valle cerrado o una morrena expuesta), por eso mostramos rangos.
- **Sin estaciones en altura:** no podemos validar contra observaciones en los campamentos, y sus coordenadas son aproximadas. La validación fue con los guías, no con sensores.
- **Fuera del alcance del modelo:** el estado del glaciar (grietas, seracs, caída de hielo), que según los guías es lo que más cambia una ruta antes de entrar.
- **Próximos pasos:** la cara de subida de cada ruta (el sol directo llega más tarde a las caras oeste y sur), ampliar a la Cordillera Huayhuash, que los guías pidieron, y probar la app con guías durante la temporada 2027.

## 7. Stack y cómo correr la app

| Pieza | Tecnología | Dónde |
|---|---|---|
| App | **Streamlit** (Python), desplegada en Streamlit Community Cloud | [misorapp.streamlit.app](https://misorapp.streamlit.app) · `app/app_misor.py` |
| Landing page | HTML/CSS estático en **Vercel** | [misor-landing.vercel.app](https://misor-landing.vercel.app) · `app/landing/` |
| Datos en vivo | **API de Open-Meteo**: GFS actual (entrada del modelo) y, aparte, lluvia, nevada, nubes, viento en altura, UV y sol | `app/gfs_forecast.py`, `app/andes.py` |
| Modelo | PyTorch en CPU, mismos pesos que la submission | `app/modelo_misor.py` + `models/` |

Para correrla en local (Python 3.10 o superior, con internet; sin API keys ni GPU), desde la raíz del repositorio:

```bash
git clone https://github.com/miguelcast27/misor.git
cd misor
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\Activate.ps1
pip install -r app/requirements.txt
streamlit run app/app_misor.py
```

Se abre en `http://localhost:8501`. Variables de entorno opcionales: `MISOR_FORECAST_HOURS` (120), `MISOR_CACHE_HOURS` (1) y `MISOR_DEMO` (`1` = modo demostración con la data de Kaggle, sin internet). Más detalle en el [README](README.md#correr-la-app-en-local).

**Referencia:** Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E. y Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143.
