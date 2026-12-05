# MISOR · Clima a 3 km para la Cordillera Blanca

**Equipo MISOR** · Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP)

Convertimos el pronóstico global GFS (~27 km) en mapas de 3 km de humedad relativa, temperatura y viento para la Cordillera Blanca, y los llevamos a un producto: [completar con el usuario y la propuesta de valor elegidos].

| | |
|---|---|
| Score público en Kaggle | **0.48453** (v7) |
| Modelo | Ensamble de 14 redes convolucionales (7 configuraciones × 2 semillas) + modelo lineal |
| Producto | [App en Streamlit](https://misorapp.streamlit.app) **MISOR Andes**, pronóstico de montaña para guías y andinistas · [Landing page](https://misor-landing.vercel.app) |
| Reporte del producto | [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) |
| Video pitch | [pegar link] |

## Producto

[Sección para el equipo de producto: a quién ayuda, qué decisión le permite tomar, capturas y link de la demo.]

### Correr la app

Requisitos: Python 3.10 o superior y conexión a internet (la app descarga el pronóstico actual).

```bash
git clone https://github.com/miguelcast27/misor.git
cd misor
pip install -r app/requirements.txt
streamlit run app/app_misor.py
```

**MISOR Andes (`app/app_misor.py`)**: pronóstico de montaña para guías y andinistas de la Cordillera Blanca. Eliges la ruta (Laguna 69, Vallunaraju, Pisco, Ishinca, Chopicalqui, Alpamayo, Huascarán Sur) y la app dice **qué día conviene subir** (semáforo por día que mira solo la jornada de cumbre y el punto más exigente), con el pronóstico **por altitud** de cada campamento y la cumbre, la **isoterma de 0 °C calculada con el propio modelo**, la **confianza** del pronóstico (acuerdo entre las redes del ensamble), una **ficha que se abre sin internet** y un resumen para **WhatsApp**. Lluvia, nevada, nubes, tormentas, viento a ~5 600 m, UV y horas de sol vienen de Open-Meteo y se muestran aparte, sin mezclarse con el modelo. La lógica está en `app/andes.py` y las funciones compartidas en `app/utils.py`.

**Landing page (`app/landing/index.html`)**: HTML/CSS estático, desplegada en [misor-landing.vercel.app](https://misor-landing.vercel.app); también se abre directo en el navegador. El botón "Ir a la App" apunta a [misorapp.streamlit.app](https://misorapp.streamlit.app) (variable `APP_URL` al final del HTML); para probar con la app local, abre `index.html?app=http://localhost:8501`. Las imágenes de demo salen del modelo real: `python app/landing/generar_assets.py`.

Variables de entorno: `MISOR_DEMO=1` (modo demo por defecto), `MISOR_CACHE_HOURS` (1), `MISOR_FORECAST_HOURS` (48).

Los prototipos originales siguen disponibles como referencia: `app/app_streamlit.py` y `app/app_montana.py`.

`app/requirements.txt` instala solo lo que necesita el producto, con torch en versión CPU: la app no usa GPU y así se evita descargar ~2 GB de librerías CUDA en Linux. Para entrenar se usa `requirements.txt` de la raíz. Con el modelo completo, la app predice 50 horas en ~5 s en una CPU de 2 núcleos.

Se abre en el navegador. Por defecto descarga el pronóstico GFS actual de la API de Open-Meteo (`app/gfs_forecast.py`), lo pasa por nuestro modelo y muestra tres pestañas:

- **Mapa por hora**: temperatura, humedad o viento a 3 km, con comparación lado a lado contra el GFS original de 27 km.
- **Alerta de heladas**: temperatura mínima del periodo, zonas bajo el umbral elegido y una tabla por lugar con la hora de la mínima.
- **Pronóstico en un punto**: serie hora por hora en un lugar (Huaraz, Carhuaz, Yungay, Caraz, Recuay, Chacas, Huascarán, Laguna 69) o en coordenadas propias.

Si la data de Kaggle está en `data/`, aparece también el modo **Demostración (julio 2024)**, útil para presentar sin internet (`MISOR_DEMO=1` lo pone como opción por defecto).

**Prototipo alternativo para guías y andinistas:** `streamlit run app/app_montana.py`. Para 3 rutas (Laguna 69, Nevado Pisco y Huascarán Sur) muestra la **ventana de buen tiempo** (días × horas en verde, amarillo o rojo, con el motivo de cada alerta), el **perfil de la ruta** (temperatura corregida a la altitud real de cada punto, sensación térmica y viento por nivel) y un mapa. En modo en vivo suma lluvia, nevada y nubosidad de Open-Meteo en la cumbre. Los umbrales son provisionales y se ajustan en la barra lateral.

El ejemplo de línea de comandos del template sigue disponible y también usa nuestro modelo: `python app/ejemplo_producto.py`.

## El modelo

El producto usa **exactamente el mismo modelo** que generó nuestra submission de Kaggle. `app/modelo_misor.py` lee los pesos y la receta guardados en `models/` y reproduce las predicciones del notebook (diferencia máxima ~1e-5, por redondeo).

```python
from gfs_forecast import get_gfs_forecast
from modelo_misor import ModeloMISOR

modelo = ModeloMISOR()                          # lee models/
X, times = get_gfs_forecast(forecast_hours=48)  # (H, 17, 13, 4) GFS de Open-Meteo, UTC
Y = modelo.predecir(X, times)                   # (H, 70, 35, 4): RH %, T K, U y V m/s; fila 0 = sur
```

### Cómo funciona

1. **Entrada**: GFS en varias horas alrededor de la hora a predecir (de t−2 a t, de t−2 a t+2 o de t−6 a t+6 según la red), normalizado, más la hora del día.
2. **Redes**: cada red codifica el GFS a 27 km, lo interpola a la grilla de 3 km y lo combina con el relieve (DEM) y un mapa estático aprendido. Predice la **anomalía** respecto de la climatología de esa hora.
3. **Tres arquitecturas**: `base` (CNN del starter), `v2` (encoder más profundo + bloques residuales dilatados a 3 km) y `unet` (U-Net a tres escalas).
4. **Variantes**: más peso a los últimos 30 días de entrenamiento (lo más parecido al test de julio–agosto), promedio exponencial de pesos (EMA), ventana de ±6 h y climatología base reciente.
5. **Modelo lineal (ridge)** por píxel sobre las anomalías del GFS interpolado: es débil solo, pero se equivoca distinto que las redes y mejora el promedio.
6. **Ensamble v7**: 7 configuraciones × 2 semillas; 80 % el promedio simple de las redes + 20 % ridge, suavizado entre horas vecinas (sin tocar las 00 UTC) y humedad recortada a 0–100 %.
7. **Pérdida**: la propia métrica del leaderboard (promedio por variable del RMSE sobre el RMSE de la climatología).

### Cómo elegimos (validación en 3 cortes)

Validar con una sola quincena era ruidoso. Usamos **3 cortes de tiempo** (2ª quincena de mayo, 1ª y 2ª de junio), entrenando cada vez solo con la data anterior, como pasa con el test real, y con 2 semillas por prueba. Una idea entraba solo si mejoraba el promedio sin empeorar en ningún corte. Resultados completos en `train/experimentos_cv.ipynb`, `train/experimentos_cv2.ipynb` y `train/resultados/`.

| Versión | Qué cambió | Score público |
|---|---|---|
| v1 | Starter tal cual | 0.42782 |
| v2 | Entrenar con todos los datos + ensamble + humedad recortada a 0–100 % | 0.47245 |
| v3 | Más semillas | 0.47348 |
| v4 | Más peso a junio | 0.47668 |
| v5 | 6 configuraciones × 2 semillas + ridge | 0.48447 |
| v6 | + 4 variantes y pesos por variable (NNLS) | 0.46423 ✗ |
| v7 | v5 + `v2_ema40_lag6`, promedio simple y suavizado entre horas | **0.48453** |

**Lección de la v6:** los pesos por variable no sumaban 1 y, sobre valores en Kelvin, eso desplazó toda la temperatura −0.86 °C. En validación parecía una mejora porque compensaba un sesgo de los modelos de validación que los modelos finales no tienen. La v7 vuelve al promedio simple, cuyos pesos suman exactamente 1.

Lo que **no** funcionó solo: una U-Net más grande, repetir junio ×5, la ventana de ±6 h y más épocas. Con ~120 días de datos, más capacidad tiende a memorizar; lo que sí ayudó fue combinar modelos que se equivocan distinto.

## Reproducir la submission

1. **Data**: bajar la data de la competencia a `data/` (ver `data/README.md`). Debe quedar `data/train.npz`, `data/test.npz`, `data/static.npz` y `data/sample_submission.csv`.
2. **Entrenar y predecir**: ejecutar `train/submission_notebook.ipynb` completo.
   - **En Kaggle (recomendado)**: importar el notebook, agregar la competencia como Input, acelerador **GPU T4** y *Save & Run All*. Tarda ~25 min y deja `submission.csv` y la carpeta `models/` en Output.
   - **Local**: `jupyter nbconvert --to notebook --execute train/submission_notebook.ipynb` desde la carpeta `train/`. En CPU tarda varias horas.
3. **Salidas**: `submission.csv` y, en `models/`, los pesos `modelo_<config>_s<semilla>.pt`, `stats_misor.npz` (climatología, normalización, ridge y geometría) y `ensemble_misor.json` (configuraciones, pesos y suavizado). Con esa carpeta, la app usa el mismo modelo.

Las semillas están fijas (0 y 1). Entre GPU y CPU puede haber diferencias numéricas mínimas (~0.0001 en el score).

## Estructura del repositorio

```text
├── README.md
├── REPORTE_PRODUCTO.md
├── requirements.txt
├── data/                        ← data de Kaggle (no se sube a GitHub)
├── train/
│   ├── submission_notebook.ipynb   ← entrena el ensamble final y genera submission.csv + models/
│   ├── experimentos_cv.ipynb       ← ronda 1 de experimentos (validación en 3 cortes)
│   ├── experimentos_cv2.ipynb      ← ronda 2 de experimentos
│   ├── resultados/                 ← tablas de resultados de los experimentos
│   ├── exportar_stats.py           ← regenera models/stats_misor.npz localmente
│   ├── train_v2.py, ensemble_submit.py  ← scripts de las primeras versiones (v2–v4)
│   └── starter_notebook.ipynb      ← starter oficial
├── models/                      ← pesos y receta del modelo final (los usa la app)
└── app/
    ├── app_misor.py             ← producto: MISOR Andes (guías y andinistas)
    ├── andes.py                 ← rutas, semáforo por día, isoterma 0 °C, confianza, ficha y WhatsApp
    ├── utils.py                 ← funciones compartidas de la app
    ├── landing/                 ← landing page estática (index.html, styles.css, assets/)
    ├── app_streamlit.py, app_montana.py  ← prototipos originales (referencia)
    ├── modelo_misor.py          ← nuestro modelo listo para usar
    ├── gfs_forecast.py          ← descarga del GFS desde Open-Meteo (oficial)
    └── ejemplo_producto.py      ← ejemplo del template, ahora con nuestro modelo
```

## Hallazgos sobre los datos

- **Salto artificial a las 00 UTC (19:00 en Lima).** En el WRF de entrenamiento, la temperatura de Huaraz pasa en promedio de 13.3 °C a las 23 UTC a 7.0 °C a las 00 UTC y vuelve a 12.1 °C a la 01 UTC. Es casi seguro el reinicio diario de la simulación: a esa hora el WRF todavía se parece al GFS (es la hora más fácil de predecir). La submission lo reproduce, porque el test se mide contra ese WRF; **la app lo corrige** (promedio de 23 y 01 UTC, `suavizar_00utc=True`), porque para un usuario sería una caída falsa.
- **Kaggle evalúa 1 de cada 3 horas** (00, 03, …, 21 UTC; 264 de las 792 horas del test).
- **El test es julio–agosto (temporada seca) y el entrenamiento, febrero–junio.** Entrenar con los datos más recientes fue lo que más subió el score.

## Limitaciones

- El **viento** es la variable más difícil (skill ~0.20–0.26 frente a ~0.52 en temperatura): el GFS de 27 km no contiene los detalles locales que lo determinan. En el producto conviene mostrarlo como nivel (bajo, medio, alto) más que como cifra exacta.
- El modelo aprende a imitar al WRF de los organizadores, no observaciones de estaciones: hereda sus sesgos.
- Entrenado con febrero–junio de un solo año; su desempeño en otras temporadas no está validado.
