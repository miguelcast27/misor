# MISOR · Clima a 3 km para la Cordillera Blanca

**Equipo MISOR** · Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP)

Convertimos el pronóstico global GFS (~27 km) en mapas de 3 km de humedad relativa, temperatura y viento para la Cordillera Blanca, y los llevamos a **MISOR Andes**, un pronóstico de montaña para guías y andinistas: qué día conviene subir, a qué hora salir y hasta qué hora hay margen, campamento por campamento.

| | |
|---|---|
| Score público en Kaggle | **0.48453** (v7) |
| Modelo | Ensamble de 14 redes convolucionales (7 configuraciones × 2 semillas) + modelo lineal |
| Producto | [App en Streamlit](https://misorapp.streamlit.app) **MISOR Andes**, pronóstico de montaña para guías y andinistas · [Landing page](https://misor-landing.vercel.app) |
| Reporte del producto | [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) |
| Video pitch | [pegar link] |

## Producto

**MISOR Andes** ayuda a guías de alta montaña y andinistas de la Cordillera Blanca a tomar la decisión del día de cumbre: **qué día subir, a qué hora salir y hasta qué hora hay margen**, con el pronóstico de su ruta campamento por campamento. El detalle (usuario, entrevistas a guías, propuesta de valor) está en [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md).

| Pieza | Dónde | Tecnología |
|---|---|---|
| App | [misorapp.streamlit.app](https://misorapp.streamlit.app) · `app/app_misor.py` | Streamlit (Streamlit Community Cloud) |
| Landing page | [misor-landing.vercel.app](https://misor-landing.vercel.app) · `app/landing/` | HTML/CSS estático (Vercel) |
| Datos en vivo | `app/gfs_forecast.py`, `app/andes.py` | API de Open-Meteo (GFS y complementos), gratis y sin API key |
| Modelo | `app/modelo_misor.py` + `models/` | PyTorch en CPU |

### Correr la app en local

Requisitos: **Python 3.10 o superior** y conexión a internet (la app descarga el pronóstico GFS actual de Open-Meteo). No necesita API keys, cuentas ni GPU. Probado con Python 3.12 y Streamlit 1.68.

Linux o macOS:

```bash
git clone https://github.com/miguelcast27/misor.git
cd misor
python -m venv .venv
source .venv/bin/activate
pip install -r app/requirements.txt
streamlit run app/app_misor.py
```

Windows (PowerShell):

```powershell
git clone https://github.com/miguelcast27/misor.git
cd misor
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r app/requirements.txt
streamlit run app/app_misor.py
```

Se abre en el navegador en `http://localhost:8501`. La primera carga tarda unos 20 a 30 s (descarga 120 horas de GFS y corre el modelo); luego usa la descarga guardada en `app/gfs_cache_*.npz`, que se renueva cada hora. Hay que correrla **desde la raíz del repositorio** para que tome el tema de `.streamlit/config.toml`.

`app/requirements.txt` instala solo lo que necesita el producto, con torch en versión CPU: la app no usa GPU y así se evita descargar ~2 GB de librerías CUDA en Linux. Para entrenar se usa `requirements.txt` de la raíz. Con el modelo completo, la app predice 50 horas en ~5 s en una CPU de 2 núcleos.

**Variables de entorno** (todas opcionales; la app funciona sin definir ninguna):

| Variable | Por defecto | Para qué sirve |
|---|---|---|
| `MISOR_FORECAST_HOURS` | `120` | Horas de pronóstico GFS que se descargan |
| `MISOR_CACHE_HOURS` | `1` | Cada cuántas horas se vuelve a descargar el GFS |
| `MISOR_DEMO` | `0` | `1` = arranca en modo demostración (necesita `data/test.npz`) |

Ejemplo: `MISOR_DEMO=1 streamlit run app/app_misor.py` (en PowerShell: `$env:MISOR_DEMO="1"; streamlit run app/app_misor.py`).

**Sin internet:** si pones la data de Kaggle en `data/` (ver [data/README.md](data/README.md)), en **Ajustes** aparece el *Modo demostración (julio 2024)*, útil para presentar sin conexión. Si Open-Meteo no responde, la app usa la última descarga guardada.

### Qué muestra la app

Eliges la ruta (Laguna 69, Vallunaraju, Pisco, Ishinca, Chopicalqui, Alpamayo, Huascarán Sur) y la app muestra primero el **mejor día para la cumbre** con su estado (buen día / con cuidado / no subir) y la **ventana de buen tiempo** en horas exactas; luego una tarjeta por día con viento, temperatura en la cumbre, nivel de 0 °C y precipitación, y los avisos de la semana. Debajo, cuatro pestañas: **Por altitud** (cada campamento y la cumbre por tramos de la noche y el día), **Hora por hora** (gráficos), **Mapa** (a 3 km con relieve) y **Cómo funciona**. Se puede compartir por **WhatsApp**, descargar una **ficha que se abre sin internet** y copiar un mensaje de 160 caracteres para **inReach**.

Lluvia, nevada, nubes, tormentas, viento a ~5 600 m, UV y horas de sol vienen de Open-Meteo y se muestran aparte, sin mezclarse con el modelo. El código de la app: `app/app_misor.py` (pantalla), `app/andes.py` (lógica de montaña), `app/ui.py` (sistema visual) y `app/utils.py` (funciones compartidas).

**Landing page (`app/landing/index.html`)**: HTML/CSS estático, desplegada en [misor-landing.vercel.app](https://misor-landing.vercel.app); también se abre directo en el navegador. El botón "Ir a la App" apunta a [misorapp.streamlit.app](https://misorapp.streamlit.app) (variable `APP_URL` al final del HTML); para probar con la app local, abre `index.html?app=http://localhost:8501`. Las imágenes de demo salen del modelo real: `python app/landing/generar_assets.py`.

**Otros:** los prototipos originales siguen como referencia (`streamlit run app/app_streamlit.py` para agricultura y `app/app_montana.py` para montaña) y el ejemplo de línea de comandos del template también usa nuestro modelo: `python app/ejemplo_producto.py`.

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
├── requirements.txt             ← dependencias para entrenar
├── .streamlit/config.toml       ← tema de la app (colores y fuente)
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
    ├── ui.py                    ← sistema visual (colores, tipografía Montserrat, íconos, componentes)
    ├── utils.py                 ← funciones compartidas de la app
    ├── requirements.txt         ← dependencias solo de la app (torch CPU)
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
