# R4 - Comparación de arquitecturas CNN: notebooks vigentes

Esta carpeta documenta, con el protocolo experimental vigente, la comparación de **ResNet50, DenseNet121 y ConvNeXt-Tiny** para clasificar tumores ováricos (no malignos frente a malignos) en ecografía 2D con la imagen completa (representación A). Corresponde al Resultado 4 del informe: 3 arquitecturas × 3 semillas (42, 43 y 44) × 5 pliegues de la partición `phash_le8_v1` = **45 ejecuciones** sobre las 820 imágenes elegibles de desarrollo (782 no malignas y 38 malignas).

Los notebooks **consumen evidencias ya generadas** en Falcon: no entrenan, no realizan inferencia, **no cargan checkpoints**, no regeneran particiones ni resultados, no abren el conjunto de prueba ni las 180 imágenes normales y no escriben archivos en el repositorio. Los intervalos de confianza y las tablas de `reporte/` son la **referencia autoritativa**; lo que se recalcula en memoria se contrasta con ellas y el notebook se detiene si no coincide.

## Secuencia

| # | Notebook | Qué documenta y verifica |
|---|---|---|
| 01 | `01_protocolo_experimental.ipynb` | Parámetros del protocolo (leídos de la configuración y contrastados con el código); procedencia de los pesos preentrenados; partición y vínculo con R2; identificación de las 45 ejecuciones válidas; contraste de los `run_config` con la tabla oficial T6; comparabilidad e integridad |
| 02 | `02_curvas_entrenamiento.ipynb` | Historiales de las 45 ejecuciones: pérdidas, métricas de validación por época, época del checkpoint seleccionado, señales descriptivas de sobreajuste y variabilidad entre arquitecturas, semillas y pliegues |
| 03 | `03_comparacion_metricas.ipynb` | Resultados oficiales T1–T6 con verificación independiente; AP principal con IC; sensibilidad y especificidad con umbral 0.5 y en especificidad fija 0.90/0.95; curvas ROC y PR; matrices de confusión; ΔAP con bootstrap estratificado y no estratificado; análisis de sensibilidad T5 |
| 04 | `04_analisis_errores.ipynb` | Análisis exploratorio de errores fuera de pliegue: frecuencia por imagen, falsos negativos y positivos recurrentes, concordancia entre arquitecturas, categorías originales, distribución de puntuaciones, matriz de errores y ejemplos reales de desarrollo |

## Ejecuciones válidas

Es válido el **único** intento de cada combinación arquitectura × semilla × pliegue cuyo `run_config.json` indica `estado = completada`, `modo = completa` e `invalida_integridad = False` (la regla del protocolo, no el número ni la fecha del intento). Los demás intentos se conservan por trazabilidad y quedan fuera de todo análisis: en particular, el intento incompleto de ConvNeXt-Tiny (`completa/convnext_tiny__s42__f0/intento_01/`), que no tiene `historial.json` ni `predicciones_oof.csv`. Si hay cero o más de un intento válido en alguna combinación, los notebooks se detienen con un mensaje.

## Evidencias que consume cada notebook

Rutas relativas a la raíz del repositorio; los resultados están en Falcon y no se versionan.

| Notebook | Archivos |
|---|---|
| 01 | `configs/r4_v2/g2_baseline_v1.yaml`; `src/r4_v2/protocolo_g2_baseline_v1.md`; `configs/r4_v2/referencia_pesos_preentrenados_v1.json`; lectura estática de `src/classification/{transforms,models}.py` y `src/r4_v2/{entrenamiento,metricas}.py`; `configs/splits/v2_auto/cv_folds_phash_le8_v1.csv`; `results/r4_v2/phash_le8_v1/g2_baseline_v1/completa/*/intento_*/run_config.json`; `…/reporte/{T1_particion,T6_trazabilidad}.csv`, `reporte_metadatos.json` |
| 02 | `run_config.json` e `historial.json` de las 45 ejecuciones válidas (el selector `ARQUITECTURA`, `SEMILLA` y `PLIEGUE` de la sección 11 dibuja cualquiera de ellas) |
| 03 | `…/reporte/{T1…T6, bootstrap_resumen.json, reporte_metadatos.json}`; `predicciones_oof.csv` de las 45 ejecuciones válidas; la partición |
| 04 | `predicciones_oof.csv` de las 45 ejecuciones válidas; la partición; imágenes de desarrollo solo para los ejemplos, cada una verificada contra el manifiesto vigente (pertenencia, categoría, mapeo, ruta esperada y ruta resuelta dentro del directorio autorizado) antes de abrirla |

Los 46 `probabilidades_por_epoca.csv` y los checkpoints `*.pth` **no se utilizan**.

## Qué se puede reproducir

- **Tablas:** parámetros y su fuente, contraste con el código, pesos preentrenados, composición de pliegues, matriz de 45 ejecuciones y exclusiones, contraste T6/`run_config`, resumen de épocas, métricas de validación y señales de sobreajuste, T2–T5 oficiales y su verificación, errores por categoría y ejemplos con sus reglas de selección.
- **Figuras:** composición de pliegues; pérdida de validación por arquitectura con ejecuciones que contribuyen a cada época; AP y ROC-AUC por época; pérdida de entrenamiento y de validación en paneles separados; curvas alineadas con la época elegida; distribución de épocas; variabilidad por semilla y pliegue; AP con IC; sensibilidad a umbral fijo y en especificidad fija; curvas ROC y PR; matrices de confusión; ΔAP y ΔROC-AUC; análisis de sensibilidad T5; AP por pliegue; frecuencia de error por imagen; concordancia entre arquitecturas; error por categoría; distribución de puntuaciones; matriz de errores recurrentes; ejemplos.

## Ejecución y verificación (Falcon)

Desde la raíz del repositorio, con `ovarian_cnn_env`. Las salidas ejecutadas se guardan **fuera** del repositorio.

```bash
git rev-parse HEAD && git status --short
mkdir -p "$HOME/r4_notebooks_ejecutados"
for nb in notebooks/vigente/R4_comparacion_arquitecturas/0*.ipynb; do
  python -B -m jupyter nbconvert --to notebook --execute --output-dir "$HOME/r4_notebooks_ejecutados" "$nb"
done
git status --short   # debe seguir igual que al inicio
```

`VERIFICAR_BOOTSTRAP` (notebook 03) está en `False` por defecto; activarlo repite el bootstrap oficial con la misma semilla para comprobar la reproducibilidad de los intervalos.

## Relación con otros notebooks

- `notebooks/R4_v2/01_g2_baseline_v1.ipynb` es el **orquestador de la ejecución original**. Su ruta y su contenido están vinculados por hash a los registros de trazabilidad y a la verificación de integridad del ejecutor: **no se modifica ni se mueve**. Los notebooks de esta carpeta son su documentación analítica.
- `notebooks/R4_benchmark/01_analisis_benchmark_r4.ipynb` corresponde al estudio preliminar (9 corridas, partición 800/200, 22 malignas en validación, checkpoint por ROC-AUC máximo). Se conserva como evidencia histórica; sus cifras no se reutilizan como línea base.

## Limitaciones declaradas

- La partición `phash_le8_v1` es **provisional**: el umbral pHash ≤ 8 es exploratorio y posterior a la observación de los datos de desarrollo, sin revisión humana; no equivale a separación por paciente y deja riesgo residual de similitudes no agrupadas.
- Con 38 imágenes malignas (7–8 por pliegue) las métricas por pliegue son descriptivas. Los intervalos de confianza no cubren la variabilidad entre semillas ni de partición, el sesgo de selección ni la dependencia por paciente.
- El AP fuera de pliegue es optimista en magnitud desconocida: el mismo pliegue selecciona el checkpoint y se evalúa.
- El umbral 0.5 y las sensibilidades en especificidad fija son descripciones; no son puntos de operación validados.
- El análisis de errores es exploratorio y posterior al cierre experimental; no puede cambiar la selección de arquitectura ni atribuye causalidad clínica.
- La clase maligna contiene un único subtipo (carcinoma seroso de alto grado); no se demuestra generalización a otros cánceres ováricos.
- Las interpretaciones de los cuatro notebooks están **pendientes** hasta ejecutarlos con los resultados reales de Falcon.
