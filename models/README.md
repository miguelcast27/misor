# models/

Pesos y receta del **modelo final de MISOR**: los mismos que generaron nuestra submission de Kaggle y que carga el producto (`app/modelo_misor.py`).

Todo se genera ejecutando `train/submission_notebook.ipynb` (en Kaggle quedan en la carpeta `models/` de Output):

| Archivo | Qué es |
|---|---|
| `modelo_<config>_s<semilla>.pt` | Pesos de cada red (solo `state_dict`, sin optimizador). 7 configuraciones × 2 semillas (receta v7) |
| `stats_misor.npz` | Climatología por hora, normalización de entradas, modelo lineal (ridge) y geometría de las grillas. Permite usar el modelo sin la data de entrenamiento |
| `ensemble_misor.json` | Receta del ensamble: configuración de cada red, pesos (promedio simple) y suavizado entre horas |

Pesan menos de 100 MB en total, así que están en este repositorio.
