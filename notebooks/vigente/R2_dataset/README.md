# R2 - Dataset: notebooks vigentes

Esta carpeta documenta, con el protocolo experimental vigente, cómo se llegó desde la preparación original del conjunto **MMOTU/OTU_2D** hasta la **población de desarrollo** y la **partición `phash_le8_v1`** sobre las que se ejecutan R4 a R8. Corresponde al Resultado 2 del informe (conjunto de datos seleccionado, caracterizado y organizado, con etiquetas binarias trazables y máscaras de referencia verificadas).

Los notebooks **consumen evidencias ya generadas**: no regeneran el dataset, la auditoría ni la partición, no entrenan, no realizan inferencia y no escriben archivos en el repositorio. Ninguno abre el conjunto de prueba ni los manifiestos mixtos (`configs/splits/mmotu_experimental_split*.csv`).

## Secuencia

| # | Notebook | Etapa de R1 | Qué explica y verifica |
|---|---|---|---|
| 01 | `01_trazabilidad_pipeline_y_procedencia.ipynb` | Todas (visión de conjunto) | Relación entre las etapas de R1, `src/pipeline/` y `src/r2_v2/`; mapeo histórico frente a mapeo vigente; cadena de procedencia (commits); verificación de la fuente de desarrollo |
| 02 | `02_verificacion_integridad_y_caracterizacion_original.ipynb` | Verificación; caracterización | Reglas de integridad del pipeline (demostración sintética); estadísticas documentadas de las 1469 imágenes; verificación activa de las 1000 imágenes de desarrollo |
| 03 | `03_poblacion_desarrollo_y_mapeo_v2.ipynb` | Caracterización y preparación; organización | De 1000 a 820 imágenes elegibles; mapeo v2; desbalance; caracterización técnica de las 820 (aparte de las 1469) |
| 04 | `04_auditoria_duplicados_y_similitud.ipynb` | Verificación | Duplicados exactos (SHA-256); pHash; pares candidatos, de calibración, con categorías o etiquetas distintas; ejemplos reales |
| 05 | `05_particion_phash_le8_v1.ipynb` | Organización | Aristas, grupos y asignación a cinco pliegues reconstruidos de forma independiente; riesgo residual; integridad de los artefactos |

## Evidencias que consume cada notebook

| Notebook | Archivos | Dónde están |
|---|---|---|
| 01 | `configs/splits/cv_folds_e2.csv`; `src/pipeline/config.py`; `src/r2_v2/common.py`; `results/r2_v2/auditoria_desarrollo/resumen_auditoria.json` (opcional) | Repositorio; Falcon |
| 02 | `configs/splits/cv_folds_e2.csv`; imágenes y máscaras de `data/processed/MMOTU_OTU_2D_experimental/{train,validation}` | Repositorio; Falcon (datos) |
| 03 | `cv_folds_e2.csv`; `results/r2_v2/auditoria_desarrollo/{development_eligible_v2,normal_development_controls}.csv`; `results/dataset/mmotu_experimental_technical_metadata.csv` (solo columnas técnicas y filas de desarrollo) | Falcon; metadatos también en el repositorio |
| 04 | `results/r2_v2/auditoria_desarrollo/` (sin `revision_ciega.csv` ni la columna `hoja`); imágenes de desarrollo | Falcon |
| 05 | Auditoría; `configs/splits/v2_auto/{cv_folds_phash_le8_v1.csv, aristas_phash_le8_v1.csv, resumen_phash_le8_v1.json}` | Falcon |

El conjunto procesado original (`data/processed/MMOTU_OTU_2D`) **no es una dependencia**: no está disponible en Falcon y ningún notebook lo utiliza.

## Qué se puede reproducir

- **Tablas:** etapas de R1 y su implementación; mapeos histórico y vigente; verificaciones de la fuente y de los manifiestos; propiedades técnicas de las 820 imágenes; tipos de pares; composición de pliegues; riesgo residual; integridad por SHA-256.
- **Figuras:** efecto del mapeo; procedencia; igualdad de canales; población de desarrollo y composición por categoría; formato de imagen; sensibilidad del pHash y distribución de distancias; ejemplos reales de pares; tamaños de grupo; malignas y grupos por pliegue; fracción de parejas no agrupadas en pliegues distintos.

## Ejecución y verificación (Falcon)

Desde la raíz del repositorio, con el entorno `ovarian_cnn_env`. Las salidas ejecutadas se guardan **fuera** del repositorio.

```bash
git rev-parse HEAD && git status --short
python -B -m pytest -q -p no:cacheprovider tests/test_r2_v2.py tests/test_r2_phash_v1.py
mkdir -p "$HOME/r2_notebooks_ejecutados"
for nb in notebooks/vigente/R2_dataset/0*.ipynb; do
  python -B -m jupyter nbconvert --to notebook --execute --output-dir "$HOME/r2_notebooks_ejecutados" "$nb"
done
git status --short   # debe seguir igual que al inicio
```

Las pruebas indicadas usan datos sintéticos en directorios temporales y leen, como máximo, la fuente de desarrollo `cv_folds_e2.csv`. No se recomienda ejecutar `tests/test_cv_folds_e2.py::TestCommittedPartition`, porque lee el manifiesto operativo mixto (con filas de prueba).

## Relación con los notebooks originales

Los seis notebooks originales documentan el estudio preliminar (mapeo con ovario normal y cistoadenoma mucinoso, partición 800/200/469) y se conservan sin modificar:

| Original | Lo recupera |
|---|---|
| `01_inspeccion_dataset` | 02 (propiedades técnicas, canales); 01 (mapeo histórico) |
| `02_validacion_pipeline` | 02 (reglas de validación, con casos sintéticos) |
| `03_ejecucion_pipeline` | 01 (descripción del flujo; no se vuelve a ejecutar) |
| `04_caracterizacion_dataset` | 02 y 03 (estadísticas documentadas; caracterización de las 820) |
| `05_verificacion_integridad` | 02 (verificación activa del desarrollo) |
| `06_generacion_split_experimental` | 01 (procedencia); el procedimiento que generó la copia experimental está en el historial de Git (commits `08cd1dd` y `0bf6109`) |

Los originales 02 a 05 se archivan en `notebooks/historico/R2_dataset_mapeo_v1/`. Permanecen temporalmente en `notebooks/R2_dataset/`: el 06, porque la trazabilidad (D-064) y el índice de procedencia lo citan por esa ruta, y el 01, porque un informe del evaluador independiente lo cita como evidencia. Se archivarán cuando esas citas se reconcilien.

## Limitaciones declaradas

- La pertenencia exacta de la partición histórica 800/200 no es reproducible (se perdió el orden de entrada); los manifiestos versionados son el registro autoritativo.
- No hay identificadores de paciente. El agrupamiento pHash ≤ 8 es exploratorio y post hoc, no valida independencia por paciente y deja un riesgo residual alto.
- La clase maligna (38 imágenes) corresponde a un único subtipo (carcinoma seroso de alto grado).
- Las estadísticas del conjunto original (1469 imágenes) se citan como valores documentados; no se recalculan para no analizar filas de la partición de prueba.
