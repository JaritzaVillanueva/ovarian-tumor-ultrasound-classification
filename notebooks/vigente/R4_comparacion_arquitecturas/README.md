# R4 - Comparación de arquitecturas CNN: notebooks vigentes

**Estado: cerrado.** Los cuatro notebooks se ejecutaron y revisaron en Falcon con las evidencias experimentales reales, y sus versiones ejecutadas se versionan con sus resultados (commit `ac68bc9`; los notebooks sin salidas se añadieron en `ffed59a`).

Esta carpeta documenta, con el protocolo experimental vigente, la comparación de **ResNet50, DenseNet121 y ConvNeXt-Tiny** para clasificar tumores ováricos (no malignos frente a malignos) en ecografía 2D con la imagen completa (representación A). Corresponde al Resultado 4 del informe: 3 arquitecturas × 3 semillas (42, 43 y 44) × 5 pliegues de la partición `phash_le8_v1` = **45 ejecuciones** sobre las 820 imágenes elegibles de desarrollo (782 no malignas y 38 malignas).

Los notebooks **consumen evidencias ya generadas** en Falcon: no entrenan, no realizan inferencia, **no cargan checkpoints**, no regeneran particiones ni resultados, no abren el conjunto de prueba ni las 180 imágenes normales y no escriben archivos en el repositorio. Los intervalos de confianza y las tablas de `reporte/` son la **referencia autoritativa**; lo que se recalcula en memoria se contrasta con ellas y el notebook se detiene si no coincide.

## Secuencia

| # | Notebook | Qué documenta y verifica |
|---|---|---|
| 01 | `01_protocolo_experimental.ipynb` | Parámetros del protocolo (leídos de la configuración y contrastados con el código); procedencia de los pesos preentrenados; partición y vínculo con R2; identificación de las 45 ejecuciones válidas; contraste de los `run_config` con la tabla oficial T6; comparabilidad e integridad; conclusiones parciales |
| 02 | `02_curvas_entrenamiento.ipynb` | Historiales de las 45 ejecuciones: pérdidas, métricas de validación por época (AP, ROC-AUC, sensibilidad y especificidad), época del checkpoint seleccionado, señales descriptivas de sobreajuste y variabilidad entre arquitecturas, semillas y pliegues; interpretación |
| 03 | `03_comparacion_metricas.ipynb` | Resultados oficiales T1–T6 con verificación independiente; AP principal con IC; sensibilidad y especificidad con umbral 0.5 y en especificidad fija 0.90/0.95; curvas ROC y PR; matrices de confusión; ΔAP con bootstrap estratificado y no estratificado; análisis de sensibilidad T5; interpretación |
| 04 | `04_analisis_errores.ipynb` | Análisis exploratorio de errores fuera de pliegue: frecuencia por imagen, falsos negativos y positivos recurrentes, concordancia entre arquitecturas, categorías originales, distribución de puntuaciones, matriz de errores y ejemplos reales de desarrollo; interpretación |

## Cierre de R4 y verificaciones registradas

Resultado de la ejecución en Falcon (salidas conservadas en los notebooks):

- **45 ejecuciones válidas de 45 esperadas**, con un único intento válido cada una. De los 46 intentos de `completa/`, uno quedó excluido: `convnext_tiny__s42__f0/intento_01`, terminado por un fallo técnico de memoria de la GPU (`OutOfMemoryError`); esa combinación se completó en `intento_02`.
- La tabla oficial T6 coincide con los `run_config` de las 45 ejecuciones (**0 discrepancias**); hay **una única clave de comparabilidad**; ninguna ejecución válida tiene `invalida_integridad = True` ni alerta de recarga.
- El reporte oficial figura como aceptado y los **11 archivos** con hash registrado coinciden.
- Las métricas recalculadas en memoria desde las predicciones guardadas coinciden con T2 y T3 (diferencia máxima ≈ 5 × 10⁻⁷); los intervalos son los oficiales y no se recalcularon (`VERIFICAR_BOOTSTRAP = False`).
- Estas son verificaciones **técnicas**. **La conformidad académica del asesor sigue pendiente** y no se da por otorgada.

Valores principales (AP fuera de pliegue, media entre semillas; detalle, intervalos y cautelas en el notebook 03):

| Arquitectura | AP medio (IC 95 %) | Sensibilidad con umbral 0.5 | Mayor sensibilidad con especificidad ≥ 0.90 / ≥ 0.95 |
|---|---|---|---|
| ResNet50 | 0.5542 [0.4293, 0.6869] | 0.4649 | 0.7193 / 0.6404 |
| DenseNet121 | 0.6120 [0.5019, 0.7255] | 0.4474 | 0.8158 / 0.6930 |
| ConvNeXt-Tiny | 0.4839 [0.3691, 0.6113] | 0.3158 | 0.7193 / 0.6053 |

DenseNet121 − ConvNeXt-Tiny en AP: +0.1281, con IC estratificado [0.0219, 0.2291] y no estratificado [0.0184, 0.2326] («diferencia observada en AP» según la regla del protocolo); las demás comparaciones por pares no son concluyentes. Esto **no equivale a superioridad estadística general**, y la sensibilidad con umbral 0.5 y en especificidad fija son descripciones, no puntos de operación validados.

## Análisis incorporados

- **01:** contraste de los valores del protocolo con la configuración y el código; verificación del hash del protocolo y de la partición (SHA-256 `b28badc4…`); procedencia de los pesos preentrenados; regla explícita de las ejecuciones válidas; contraste T6 / `run_config`; comparabilidad e integridad.
- **02:** curvas consolidadas con el número de ejecuciones que contribuyen a cada época (sin rellenar historiales); pérdida de entrenamiento (ponderada) y de validación (sin ponderar) en paneles separados; eje de la pérdida con los valores fuera del eje contados e indicados; sensibilidad y especificidad de validación por época; contraste de la parada reconstruida con `seleccion.parada_anticipada`; distribución de épocas elegidas; brecha entre el mejor AP de la trayectoria y el de la época elegida (descriptiva, no estima el sesgo); selector `ARQUITECTURA`, `SEMILLA` y `PLIEGUE` (sección 11) para consultar cualquiera de las 45 ejecuciones.
- **03:** verificación independiente con `scikit-learn`; sensibilidad con umbral 0.5 diferenciada de la sensibilidad en especificidad fija; curvas ROC y PR; matrices de confusión; ΔAP con los dos bootstrap oficiales y regla del protocolo; revisión del contenido de T5 antes de interpretarlo; AP por pliegue.
- **04:** análisis exploratorio con umbral 0.5 (no calibrado) y criterios de recurrencia fijados de antemano; ejemplos seleccionados con reglas deterministas (los falsos negativos y positivos se filtran con `err_n ≥ 5` antes de elegir); cada imagen mostrada se verifica contra el manifiesto vigente (pertenencia, categoría, mapeo, ruta esperada y ruta resuelta dentro del directorio autorizado) antes de abrirla.

## Ejecuciones válidas

Es válido el **único** intento de cada combinación arquitectura × semilla × pliegue cuyo `run_config.json` indica `estado = completada`, `modo = completa` e `invalida_integridad = False` (la regla del protocolo, no el número ni la fecha del intento). Los demás intentos se conservan por trazabilidad y quedan fuera de todo análisis. Si hay cero o más de un intento válido en alguna combinación, los notebooks se detienen con un mensaje.

## Evidencias disponibles

Los resultados residen en Falcon y **no se versionan**: `results/r4_v2/phash_le8_v1/g2_baseline_v1/`. Inventario verificado en Falcon:

- `completa/`: 45 `historial.json`, 45 `predicciones_oof.csv`, 46 `probabilidades_por_epoca.csv` y 46 `run_config.json` (los 46 incluyen el intento incompleto de ConvNeXt-Tiny, sin `historial.json` ni `predicciones_oof.csv`, que se conserva por trazabilidad y no se analiza); también hay intentos de verificación técnica en `referencia/` y `humo/`, fuera de todo análisis.
- `reporte/`: tablas oficiales T1 a T6 (T3 en dos archivos), `bootstrap_resumen.json`, `reporte_metadatos.json` e índices del bootstrap.
- `configs/splits/v2_auto/cv_folds_phash_le8_v1.csv`: manifiesto de la partición (transferencia privada).

Evidencias que consume cada notebook (rutas relativas a la raíz del repositorio):

| Notebook | Archivos |
|---|---|
| 01 | `configs/r4_v2/g2_baseline_v1.yaml`; `src/r4_v2/protocolo_g2_baseline_v1.md`; `configs/r4_v2/referencia_pesos_preentrenados_v1.json`; lectura estática de `src/classification/{transforms,models}.py` y `src/r4_v2/{entrenamiento,metricas}.py`; `configs/splits/v2_auto/cv_folds_phash_le8_v1.csv`; `…/completa/*/intento_*/run_config.json`; `…/reporte/{T1_particion,T6_trazabilidad}.csv`, `reporte_metadatos.json` |
| 02 | `run_config.json` e `historial.json` de las 45 ejecuciones válidas |
| 03 | `…/reporte/{T1…T6, bootstrap_resumen.json, reporte_metadatos.json}`; `predicciones_oof.csv` de las 45 ejecuciones válidas; la partición |
| 04 | `predicciones_oof.csv` de las 45 ejecuciones válidas; la partición; imágenes de desarrollo solo para los ejemplos |

Los 46 `probabilidades_por_epoca.csv` y los checkpoints `*.pth` **no se utilizan**.

## Salidas de los notebooks

Estos cuatro notebooks se crearon sin salidas; las **versiones ejecutadas y revisadas en Falcon se versionan con sus resultados**, y esas son las que documentan el cierre de R4 (convención general en `notebooks/README.md`). Para reejecutarlos se guarda la nueva salida **fuera** del repositorio y se compara, sin sobrescribir la versión revisada:

```bash
git rev-parse HEAD && git status --short
mkdir -p "$HOME/r4_notebooks_ejecutados"
for nb in notebooks/vigente/R4_comparacion_arquitecturas/0*.ipynb; do
  python -B -m jupyter nbconvert --to notebook --execute --output-dir "$HOME/r4_notebooks_ejecutados" "$nb"
done
git status --short   # debe seguir igual que al inicio
```

`VERIFICAR_BOOTSTRAP` (notebook 03) está en `False`, como en la ejecución revisada; activarlo repite el bootstrap oficial con la misma semilla para comprobar la reproducibilidad de los intervalos.

## Relación con otros notebooks

- `notebooks/R4_v2/01_g2_baseline_v1.ipynb` es el **orquestador de la ejecución original** de las 45 corridas. **Permanece en su ubicación original por trazabilidad**: su ruta y su contenido están vinculados por hash a los registros de trazabilidad y a la verificación de integridad del ejecutor, por lo que no se modifica ni se mueve. Los notebooks de esta carpeta son su documentación analítica.
- **Benchmark histórico:** `notebooks/historico/R4_benchmark_mapeo_v1/01_analisis_benchmark_r4.ipynb` (antes en `notebooks/R4_benchmark/`) corresponde al estudio preliminar (9 corridas, partición 800/200, 22 malignas en validación, checkpoint por ROC-AUC máximo). Se conserva como evidencia histórica y sus cifras no se reutilizan como línea base.

## Limitaciones declaradas

- La partición `phash_le8_v1` es **provisional**: el umbral pHash ≤ 8 es exploratorio y posterior a la observación de los datos de desarrollo, sin revisión humana; no equivale a separación por paciente y deja riesgo residual de similitudes no agrupadas.
- Con 38 imágenes malignas (7–8 por pliegue) las métricas por pliegue son descriptivas. Los intervalos de confianza no cubren la variabilidad entre semillas ni de partición, el sesgo de selección ni la dependencia por paciente.
- El AP fuera de pliegue es optimista en magnitud desconocida: el mismo pliegue selecciona el checkpoint y se evalúa.
- El umbral 0.5 y las sensibilidades en especificidad fija son descripciones; no son puntos de operación validados.
- El análisis de errores es exploratorio y posterior al cierre experimental; no puede cambiar la selección de arquitectura ni atribuye causalidad clínica.
- La clase maligna contiene un único subtipo (carcinoma seroso de alto grado); no se demuestra generalización a otros cánceres ováricos.
- La conformidad académica del asesor sobre la partición sigue pendiente; el cierre de R4 es técnico.
