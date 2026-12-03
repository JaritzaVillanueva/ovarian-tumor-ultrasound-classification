# R5 - Representaciones de entrada: notebooks vigentes

**Estado: cerrado.** Los seis notebooks se ejecutaron y revisaron en Falcon con las evidencias experimentales reales, y sus versiones ejecutadas se versionan con sus resultados. Las interpretaciones se redactaron solo con esos resultados. Se añadió el notebook **complementario 07** (ampliación a tres semillas, D-079 y D-081; retrospectiva); los seis originales se conservan intactos.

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
| 07 | `07_comparacion_abc_ampliada.ipynb` · **complementario** | Ampliación retrospectiva (D-079 y D-081): A, B-híbrida y C con las semillas 42, 43 y 44. Fuentes, cronología e integridad (reportes aceptados, evidencias originales y de D-079 intactas); las 135 ejecuciones válidas; AP medio y por semilla, ROC-AUC, sensibilidad y especificidad descriptivas; contrastes B−A, C−A y C−B con IC95 oficiales e identidad C−A = (C−B) + (B−A); recálculo desde las predicciones y curvas ROC/PR; contraste con el reporte original (semilla 42); interpretación, indicadores y limitaciones |

Los notebooks **01 a 06** son los **originales** (semilla común 42, ejecutados y revisados en Falcon); el **07** es **complementario** y no los sustituye ni modifica.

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

## Ampliación complementaria: A, B-híbrida y C con tres semillas (D-079 y D-081; retrospectiva)

Los notebooks **01 a 06 son los originales** (semilla común 42) y **se conservan intactos**. El notebook **07** (`07_comparacion_abc_ampliada.ipynb`) es **complementario**: completa el diseño para que las **nueve combinaciones** condición × arquitectura dispongan de las semillas 42, 43 y 44 bajo la misma receta, partición y recortes. No sustituye al notebook 05 ni a `reporte_condiciones/`.

**Cronología (retrospectiva).** Las ampliaciones se decidieron el **2 de diciembre de 2026, después de R6, R7 y de la evaluación final única de R8** (23 de noviembre de 2026), conociendo los resultados originales; D-079 amplió B-híbrida (semillas 43 y 44) y D-081 amplió C. Su motivo fue completar el diseño experimental; no modificaron ninguna decisión: **la selección de R6, R7, R8, R9 y el sistema congelado no cambian**. No se consultó el conjunto de prueba ni se reentrenó el U-Net. **C sigue siendo una condición experimental de referencia** (máscara de referencia al evaluar; no desplegable).

**Dónde están las corridas.** Para no alterar la evidencia original (y porque el notebook 05 exige solo la semilla 42 en `g3b_condiciones_v1/{B_hibrida,C}/completa/`), las corridas nuevas están en raíces propias: `results/r5_v2/phash_le8_v1/g3b_condiciones_b3sem_v1/` (B-híbrida, D-079) y `…/g3b_condiciones_c3sem_v1/` (C, D-081), con los reportes `reporte_condiciones_b3sem_v1/` y `reporte_condiciones_abc3sem_v1/`. Las carpetas originales conservan solo la semilla 42.

**Verificaciones reportadas por la autora [R] tras D-079 y D-081** (las vuelve a comprobar el notebook 07 con los artefactos reales): **45 corridas válidas de A, 45 de B-híbrida y 45 de C (135 en total)**; nueve combinaciones con las semillas 42, 43 y 44 y cinco pliegues; evidencias originales y de D-079 **intactas según SHA-256**; reportes complementarios **aceptados**; identidad C−A = (C−B) + (B−A) verificada (residuo máximo por remuestreo 5.551 × 10⁻¹⁷).

AP medio entre las tres semillas (detalle por semilla, ROC-AUC, sensibilidad y especificidad con 0.5, intervalos y curvas en el notebook 07):

| | A | B-híbrida | C |
|---|---:|---:|---:|
| ResNet50 | 0.554171 | 0.340214 | 0.471451 |
| DenseNet121 | 0.611978 | 0.355678 | 0.576698 |
| ConvNeXt-Tiny | 0.483914 | 0.275588 | 0.506443 |

Contrastes pareados de ΔAP con IC95 oficial (bootstrap agrupado; C−B es descriptivo):

| Contraste | ResNet50 | DenseNet121 | ConvNeXt-Tiny |
|---|---|---|---|
| B−A | −0.213956 [−0.354741, −0.059050] | −0.256300 [−0.368485, −0.131735] | −0.208326 [−0.319698, −0.091360] |
| C−A | −0.082720 [−0.235072, 0.074265] | −0.035280 [−0.171397, 0.102659] | 0.022529 [−0.084436, 0.133930] |
| C−B | 0.131236 [0.008210, 0.246335] | 0.221020 [0.096579, 0.329953] | 0.230855 [0.118224, 0.336154] |

**Lectura (sin causalidad ni equivalencia estadística).** Con tres semillas, B-híbrida tiene menor AP medio que A en las tres arquitecturas y los IC95 de B−A excluyen el cero: la diferencia observada con la semilla 42 se mantiene. Los IC95 de C−A incluyen el cero en las tres: no hay diferencia concluyente (tampoco se demuestra equivalencia). C−B es positivo con IC95 que excluye el cero en las tres, compatible con que parte de la pérdida de B-híbrida proceda de la segmentación automática, aunque la causa no se identificó y C no es desplegable.

**Indicadores de R5 (estado actualizado)** [VERIFICAR REDACCIÓN OFICIAL DEL IOV contra el documento de la tesis]:

| Indicador | Estado |
|---|---|
| R5.1 · se evalúan A, B y C | Cumplido, con la desviación declarada de que B es híbrida; evaluadas con tres semillas (135 ejecuciones válidas) |
| R5.2 · Dice e IoU con datos no usados para ajustar el segmentador | Cumplido (sin cambios) |
| R5.3 · cobertura de la lesión por el recorte | Cumplido (sin cambios) |
| R5.4 · ΔAP (B−A y C−A) por arquitectura con IC 95 % | Cumplido con tres semillas; **ya no condicionado a la semilla 42** (el reporte original, de la semilla 42, se conserva). Un solo U-Net por pliegue |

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
| 07 | `…/g3b_condiciones_c3sem_v1/reporte_condiciones_abc3sem_v1/` y `…/g3b_condiciones_b3sem_v1/reporte_condiciones_b3sem_v1/` (T-B1, T-B1 por semilla, T-B2, identidad, T-B4, metadatos); `reporte_condiciones/` original; las 135 ejecuciones válidas (A en R4; B-híbrida y C en su carpeta original —semilla 42— y en su raíz de ampliación —semillas 43 y 44—: `run_config.json`, `procedencia_g3b.json`, `sello_g3b.json`, `predicciones_oof.csv`) |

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
- Un **único U-Net por pliegue (semilla 42)**. En los notebooks originales 01–06, B-híbrida y C tienen **una sola semilla** (42): sus contrastes son condicionales a ella y A se compara con su semilla 42. El notebook complementario 07 (D-079 y D-081, retrospectivo) añade las semillas 43 y 44 de B-híbrida y C: varían el entrenamiento del clasificador, no el segmentador.
- Las máscaras y los recortes se aceptaron solo para una comparación **exploratoria**; la calidad de segmentación es menor en la clase maligna (38 imágenes).
- C usa máscaras de referencia al evaluar (no desplegable); B-híbrida y C pueden elegir checkpoints distintos porque sus entradas de validación difieren. Las representaciones difieren además del ROI en la escala efectiva (reescalado a 224 × 224 con relleno).
- Los intervalos oficiales no cubren la variabilidad del entrenamiento, de la partición ni del segmentador; no hay ajuste por comparaciones múltiples.
- El análisis de errores es exploratorio y no establece causalidad; no modifica ninguna decisión experimental ni sustituye la selección de R6.
- La conformidad académica del asesor sobre la partición sigue pendiente.
