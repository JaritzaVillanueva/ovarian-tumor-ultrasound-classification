# R5 - Representaciones de entrada: notebooks vigentes

**Estado: cerrado.** Los seis notebooks se ejecutaron y revisaron en Falcon con las evidencias experimentales reales, y sus versiones ejecutadas se versionan con sus resultados. Las interpretaciones se redactaron solo con esos resultados.

Esta carpeta documenta, con el protocolo experimental vigente, el Resultado 5 del informe: la segmentación U-Net fuera de pliegue (OOF), la generación de regiones de interés (ROI) y la comparación de tres representaciones de entrada para clasificar tumores ováricos (no malignos frente a malignos) en ecografía 2D, con las 820 imágenes elegibles de desarrollo (782 no malignas y 38 malignas) y la partición `phash_le8_v1`:

- **A:** imagen ecográfica completa en entrenamiento y evaluación.
- **B-híbrida:** entrenamiento con recortes de la máscara de **referencia** y evaluación con recortes de la máscara **predicha OOF**. B no es una representación exclusivamente predicha.
- **C:** recortes de la máscara de referencia en entrenamiento y evaluación (entrada ideal basada en anotaciones, no desplegable).

Los notebooks **consumen evidencias ya generadas** en Falcon: no entrenan, no realizan inferencia, **no segmentan**, **no generan ni sobrescriben máscaras o recortes**, **no cargan checkpoints**, no recalibran umbrales, no repiten el bootstrap, no abren el conjunto de prueba ni las 180 imágenes normales y no escriben archivos en el repositorio. Las tablas oficiales de `reporte_condiciones/` y `resumen_metricas_seg.json` son la **referencia autoritativa**; lo que se recalcula en memoria se contrasta con ellas y el notebook se detiene si no coincide.

## Secuencia

| # | Notebook | Qué documenta y verifica |
|---|---|---|
| 01 | `01_verificacion_entradas.ipynb` | Continuidad con R2 y R4; partición y población elegible; receta del U-Net contrastada con configuración, código, registros y el notebook histórico (solo celdas de código); roles de cada segmentador (entrenamiento, validación interna, predicción OOF) sin solapamiento de imágenes ni grupos; intentos de segmentación válidos y excluidos; `verificar_datos`; verificación en vivo de las 820 imágenes y máscaras |
| 02 | `02_curvas_entrenamiento_unet.ipynb` | Cinco historiales verificados (50 épocas); pérdidas, Dice e IoU de validación interna; época elegida (máximo estricto del Dice); comparación entre pliegues; consulta por pliegue; validación interna frente a OOF (no comparables) |
| 03 | `03_evaluacion_segmentador.ipynb` | Dice e IoU OOF globales, por clase, pliegue y categoría original con sus denominadores; contraste con `resumen_metricas_seg.json` y `T-B3`; máscaras de bajo desempeño; segmentaciones representativas con contornos de referencia y predicción |
| 04 | `04_generacion_y_verificacion_roi.ipynb` | Procedimiento de generación de los ROI (lectura estática de `roi.py`); verificación de los 1640 recortes con una reconstrucción **independiente** de cajas, recortes y cobertura, en memoria; cobertura con y sin fallback; casos con cobertura < 0.5; tamaño de recortes; ejemplos A, B-híbrida y C sobre una misma imagen |
| 05 | `05_comparacion_representaciones.ipynb` | A, B-híbrida y C con la **semilla común 42**: ejecuciones válidas, comparabilidad, integridad del reporte oficial, curvas de entrenamiento, métricas con IC oficiales, ΔAP oficiales, curvas ROC y PR, matrices de confusión, AP por pliegue |
| 06 | `06_analisis_errores.ipynb` | Análisis exploratorio de errores entre A, B-híbrida y C: matrices de transición, patrones, errores compartidos, relación descriptiva con Dice, IoU, cobertura y fallback, casos difíciles de R4 y ejemplos con reglas deterministas |

## Cierre de R5 y verificaciones registradas

Resultado de la ejecución en Falcon (salidas conservadas en los notebooks):

- **Partición y población:** 820 imágenes elegibles (782 no malignas y 38 malignas), SHA-256 de la partición `b28badc4…`; sin solapamiento de imágenes ni de grupos de similitud entre entrenamiento, validación interna y predicción OOF en ninguno de los cinco U-Net.
- **Segmentación:** cinco segmentadores válidos (50 épocas, un mismo commit, la partición y la receta vigentes); el segmentador del pliegue 0 procede de `intento_02` y los demás de `intento_01`. Roles registrados frente a recalculados: 0 discrepancias. Máscaras OOF: 820, una por imagen. El resumen oficial de métricas coincide con lo recalculado, global y por pliegue.
- **ROI:** 1640 recortes (820 imágenes × 2 fuentes) verificados en vivo con 0 discrepancias; un caso de fallback del ROI predicho (imagen `827`) y ninguno del de referencia; 59 imágenes con cobertura < 0.5.
- **Clasificación:** 15 ejecuciones válidas de A (R4), 15 de B-híbrida y 15 de C (semilla común 42 en la comparación); 1 intento no válido en `completa/` documentado y excluido. Las métricas recalculadas desde las predicciones guardadas coinciden con `T-B1_por_semilla`, y el A con la semilla 42 de R4 coincide con el A de `T-B1`.
- Estas son verificaciones **técnicas**. **La conformidad académica del asesor sigue pendiente** y no se da por otorgada.

AP fuera de pliegue con la **semilla 42** (detalle, intervalos y cautelas en el notebook 05):

| | A | B-híbrida | C |
|---|---|---|---|
| ResNet50 | 0.6124 | 0.4228 | 0.5390 |
| DenseNet121 | 0.6085 | 0.3440 | 0.6211 |
| ConvNeXt-Tiny | 0.4294 | 0.2186 | 0.3921 |

B-híbrida obtiene un AP menor que A en las tres arquitecturas y C no muestra una mejora concluyente sobre A. Son resultados condicionales a la semilla 42 (B-híbrida y C tienen una sola semilla); no equivalen a superioridad estadística ni a una selección: la selección de la configuración corresponde a R6 (`../R6_seleccion_configuracion/`).

## Ejecuciones y artefactos válidos

- **Segmentación:** para cada pliegue es válido el **único** intento de `completa/` con `run_config.json`, `estado = completada`, `modo = completa`, `invalida_integridad = False` y el segmentador esperado. Quedan excluidos y documentados: los intentos sin `run_config.json` (incompletos, sin atribuirles un motivo no verificado) y la prueba de humo (`humo/`). Nunca se elige «el primer archivo» de un listado.
- **Máscaras OOF:** solo las 820 autorizadas por `manifiesto_mascaras_oof.csv`, con ruta, pliegue, intento válido y SHA-256 comprobados. No se recorre el directorio de máscaras.
- **Clasificación:** por condición y combinación arquitectura × pliegue, el único intento `completada` de la semilla 42; A procede de R4, B-híbrida y C del reporte de condiciones. Las pruebas de humo quedan excluidas.

## Comprobaciones de integridad y seguridad de rutas

Antes de abrir cualquier imagen, máscara o recorte se comprueba: el hash de la partición, la pertenencia del identificador, la coherencia de nombre, ruta, etiqueta, categoría y pliegue, la correspondencia con el manifiesto de máscaras o de recortes y el SHA-256 registrado; y que la ruta resuelta esté dentro del directorio autorizado, sin escapes, componentes `test` ni enlaces simbólicos que la desvíen. Los mismos bytes verificados son los que se decodifican. Solo se leen imágenes, máscaras y recortes de desarrollo.

## Evidencias que consume cada notebook

Rutas relativas a la raíz del repositorio; los resultados y los datos derivados residen en Falcon y no se versionan.

| Notebook | Archivos |
|---|---|
| 01 | `configs/r5_v2/*.yaml`, `configs/r4_v2/g2_baseline_v1.yaml`, protocolos de `src/r5_v2/`; lectura estática de `src/r5_v2/segmentacion.py`, `src/segmentation/unet.py` y de las celdas de código de `notebooks/R5_input_representation/01_unet_baseline.ipynb`; `configs/splits/v2_auto/cv_folds_phash_le8_v1.csv`; `…/g3_segmentacion_v1/{verificar_datos,completa}/`; `…/recortes/manifiesto_recortes.csv`; imágenes y máscaras de desarrollo |
| 02 | `…/completa/fold{k}/<intento válido>/{run_config.json, historial_fold{k}.csv}`; `…/completa/{manifiesto_mascaras_oof.csv, metricas_seg_por_imagen.csv, resumen_metricas_seg.json}` |
| 03 | los consolidados de `completa/`, `reporte_condiciones/T-B3_segmentacion_por_fold.csv`, el manifiesto de recortes (rutas y SHA-256 de las máscaras de referencia), máscaras OOF e imágenes de los ejemplos |
| 04 | `data/processed/r5_v2/phash_le8_v1/recortes/{manifiesto_recortes.csv, recortes_completo.json, gt/, oof_pred/}`; manifiesto OOF; métricas por imagen; `src/segmentation/roi.py` (lectura estática); imágenes y máscaras de desarrollo |
| 05 | las 45 ejecuciones válidas (A en `results/r4_v2/…/completa/`; B-híbrida y C en `…/g3b_condiciones_v1/{B_hibrida,C}/completa/`: `run_config.json`, `historial.json`, `predicciones_oof.csv`, `procedencia_g3b.json`, `sello_g3b.json`) y `…/reporte_condiciones/` (T-B1 a T-B4, `bootstrap_resumen.json`, `reporte_condiciones_metadatos.json`); `T3_por_semilla.csv` de R4 solo como contexto |
| 06 | las predicciones OOF de las 45 ejecuciones, las métricas de segmentación, los manifiestos de máscaras y recortes, y las predicciones de R4 (solo para recuperar los casos difíciles); imágenes y recortes de los ejemplos |

Los `probabilidades_por_epoca.csv` y los checkpoints `*.pth` **no se utilizan**.

## Ejecución y verificación (Falcon)

Desde la raíz del repositorio, con `ovarian_cnn_env`. Las salidas ejecutadas se guardan **fuera** del repositorio y no sobrescriben los notebooks.

```bash
git rev-parse HEAD && git status --short
mkdir -p "$HOME/r5_notebooks_ejecutados"
for nb in notebooks/vigente/R5_representaciones_entrada/0*.ipynb; do
  python -B -m jupyter nbconvert --to notebook --execute --output-dir "$HOME/r5_notebooks_ejecutados" "$nb"
done
git status --short   # debe seguir igual que al inicio
```

Los notebooks 01 y 04 tienen `VERIFICACION_EN_VIVO = True` por defecto (lectura de imágenes, máscaras y recortes de desarrollo; sin escritura). El notebook 05 **no** incluye ningún recálculo del bootstrap.

## Relación con los notebooks históricos

Los siete notebooks del estudio preliminar (mapeo histórico, partición 800/200/469, tres semillas) se conservan por trazabilidad; no se editan y **no se ejecutan**. Tres permanecen en `notebooks/R5_input_representation/` y cuatro se archivaron en `notebooks/historico/R5_representaciones_mapeo_v1/`:

- `R5_input_representation/00_verificacion_entrada_segmentacion` y `02_evaluacion_unet_baseline` incluyeron el conjunto de prueba (accesos históricos documentados); su reejecución puede además sobrescribir `models/segmentation/unet_baseline_best.pth`. Los notebooks de esta carpeta no leen sus salidas ni sus rutas.
- `R5_input_representation/01_unet_baseline` es el origen de la receta del U-Net; permanece en su ruta porque está citado en configuración, código y registros protegidos. Solo se leen sus celdas de código.
- `historico/R5_representaciones_mapeo_v1/`: `03_analisis_roi_fallback`, `04_verificacion_rois`, `05_analisis_comparacion_abc` y `smoke_test_integracion_ABC` (estudio preliminar; sus cifras no se reutilizan).

## Limitaciones declaradas

- La partición `phash_le8_v1` es **provisional** (pHash ≤ 8; exploratoria; no equivale a separación por paciente) y deja riesgo residual de similitudes no agrupadas.
- Un **único U-Net por pliegue y una sola semilla**; B-híbrida y C tienen **una sola semilla** (42): los contrastes son condicionales a ella y no se mide la variabilidad entre semillas de estas condiciones. A se compara siempre con su semilla 42.
- Las máscaras y los recortes se aceptaron solo para una comparación **exploratoria**; la calidad de segmentación es menor en la clase maligna (38 imágenes).
- C usa máscaras de referencia al evaluar (no desplegable); B-híbrida y C pueden elegir checkpoints distintos porque sus entradas de validación difieren. Las representaciones difieren además del ROI en la escala efectiva (reescalado a 224 × 224 con relleno).
- Los intervalos oficiales no cubren la variabilidad del entrenamiento, de la partición ni del segmentador; no hay ajuste por comparaciones múltiples.
- El análisis de errores es exploratorio y no establece causalidad; no modifica ninguna decisión experimental ni sustituye la selección de R6.
- La conformidad académica del asesor sobre la partición sigue pendiente.
