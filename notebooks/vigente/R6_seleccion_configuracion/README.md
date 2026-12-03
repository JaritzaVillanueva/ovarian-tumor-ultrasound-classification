# R6 - Selección de la configuración de entrada: notebook vigente

**Estado: notebook 01 (original) implementado, con su versión ejecutada en Falcon pendiente de versionar y revisar; notebook 02 (complementario: selección con tres semillas) implementado, pendiente de ejecución y revisión en Falcon.** La interpretación del notebook se contrasta con los datos al ejecutarlo (celda de lecturas de la sección 6) y se detiene si algún artefacto o cifra documentada no coincide.

Esta carpeta documenta, con el protocolo experimental vigente, el Resultado 6 del informe: la elección de la combinación **arquitectura × representación de entrada** que R7 toma como punto de partida, a partir de las evidencias de R4 (ResNet50, DenseNet121 y ConvNeXt-Tiny con imagen completa, tres semillas) y de R5 (representaciones A, B-híbrida y C con la semilla 42), sobre las 820 imágenes elegibles de desarrollo (782 no malignas y 38 malignas) y la partición provisional `phash_le8_v1`.

El notebook es una **síntesis** de R4 y R5: no repite sus análisis y no selecciona nada nuevo. **Lee** la selección ya registrada (`seleccion_r6.json` y `tabla_r6.csv`), **reconstruye la regla de forma independiente** a partir de las tablas por semilla y se detiene si el resultado no coincide. No entrena, no realiza inferencia, **no carga checkpoints**, no repite el bootstrap, no abre el conjunto de prueba ni las 180 imágenes normales, no modifica la configuración seleccionada ni el sistema congelado y **no escribe archivos en el repositorio**.

## Notebook

| # | Notebook | Qué documenta y verifica |
|---|---|---|
| 01 | `01_seleccion_configuracion.ipynb` | (1) Fuentes e integridad: ubicación configurada de la selección, esquema exacto de `seleccion_r6.json` y `tabla_r6.csv`, huellas SHA-256 del protocolo, del código y de los insumos, reportes oficiales de R4 y R5 (aceptados, íntegros, misma partición). (2) R4: tabla consolidada, AP con IC95 oficial, AP por semilla y contrastes de T4. (3) R5: AP de A, B-híbrida y C con la semilla 42, IC95 oficiales y contrastes de T-B2 (incluida C − B-híbrida, descriptiva). (4) Selección: regla reconstruida frente al registro, selección secuencial frente a búsqueda conjunta, diagrama del procedimiento y trazabilidad de la configuración elegida. (5) Indicadores R6.1 y R6.2. (6) Lecturas contrastadas con los datos, interpretación y limitaciones |
| 02 | `02_seleccion_configuracion_ampliada.ipynb` · **complementario** | Ampliación retrospectiva (D-079): (1) fuentes e integridad (protocolo y código de la regla iguales a los de la selección original; hashes; 90 ejecuciones válidas verificadas); (2) regla reconstruida con las seis combinaciones y tres semillas y contrastada con la selección complementaria; (3) tabla de las seis combinaciones frente a la selección original; (4) B−A con IC95 oficiales; (5) lecturas contrastadas con los datos, indicadores R6.1 y R6.2, interpretación y limitaciones |

El **01 es el original** (selección registrada, B-híbrida con una semilla) y se conserva intacto; el **02 es complementario** y no lo sustituye ni modifica.

## Qué se verifica

- **Cifras documentadas.** El AP medio de R4 (ResNet50 0.5542, DenseNet121 0.6120, ConvNeXt-Tiny 0.4839) y el AP de las nueve celdas de R5 con la semilla 42 se declaran en una sola celda (`REGISTRO`) y se comparan, a cuatro decimales, con `T2_arquitecturas`, `T3_por_semilla` y `T-B1`. Con `REGISTRO_ESTRICTO = True` (valor por defecto) una discrepancia detiene el notebook.
- **Regla.** Se reconstruye con las tablas por semilla (`T3_por_semilla` de R4 para A y `T-B1_por_semilla` de R5 para B-híbrida): solo participan las combinaciones con exactamente tres semillas (A); el criterio es el mayor AP medio entre semillas; el desempate (A sobre B-híbrida, ROC-AUC medio, orden fijo de arquitecturas) solo actúa con empate exacto a cuatro decimales. El resultado debe coincidir con el JSON, el CSV y `referencia_r6` de `configs/r7_v2/g4_optimizacion_v1.yaml`.
- **Trazabilidad.** La base de R7 coincide con la elegida; existen 15 ejecuciones válidas de R4 (DenseNet121-A × semillas 42–44 × 5 pliegues) con la partición esperada; las configuraciones posteriores de R7 y R8 que citan la selección (solo lectura) apuntan a la misma configuración.
- **Lecturas.** Las afirmaciones de la interpretación (DenseNet121 con mayor AP medio; ResNet50-A algo mayor con la semilla 42; contraste con ResNet50 no concluyente; B-híbrida menor que A en las tres arquitecturas; C sin mejora concluyente sobre A; C − B-híbrida descriptiva; el máximo con la semilla 42 incluye una celda de C, no desplegable) se comprueban en una celda y, con `LECTURA_ESTRICTA = True`, el notebook se detiene si los datos no las respaldan.

## Selección y su alcance

La combinación para R7 es **A con DenseNet121** (la selección registrada). Conviene leerla con estas cautelas, que el notebook documenta:

- La regla es **secuencial**, no una búsqueda conjunta del máximo AP: la selección formal se hace entre las tres arquitecturas con A (únicas con tres semillas); B-híbrida, con una sola semilla, no entra y se compara de forma complementaria y condicional a la semilla 42. Con la semilla 42, ResNet50-A tiene un AP ligeramente mayor que DenseNet121-A, y en esa semilla la celda de mayor AP es una de C, no desplegable y fuera del alcance de R6.
- **Selección no es inferencia.** El contraste de DenseNet121 con ResNet50 no es concluyente; el AP de la elegida es optimista por haberse seleccionado con los mismos datos.
- **R6.2 en la selección original quedó parcial:** B-híbrida solo tenía la semilla 42. Se completó con la **ampliación retrospectiva D-079** (B-híbrida con las semillas 43 y 44; ver «Ampliación complementaria»): la selección complementaria con las seis combinaciones ratifica DenseNet121-A y no sustituye a la original. R6.1 se cumple con la desviación declarada de que B es híbrida. La redacción oficial de los indicadores debe contrastarse con el documento de la tesis (marcado `[VERIFICAR REDACCIÓN OFICIAL DEL IOV]` en los notebooks).
- La configuración de R6 es el **punto de partida de la entrada** de R7; **no es el sistema final**. El ensamble de checkpoints y el umbral se definen y congelan en R7 y R8 con sus propios protocolos.

## Ampliación complementaria: selección con tres semillas en las seis combinaciones (D-079; retrospectiva)

El notebook **01 es el original** y se conserva intacto: documenta la selección registrada (`seleccion_r6.json`), aplicada con B-híbrida de una sola semilla (R6.2 parcial) y consumida por R7. El notebook **02** (`02_seleccion_configuracion_ampliada.ipynb`) es **complementario**: documenta y verifica la aplicación del `protocolo_r6_v1` **sin modificaciones** a las seis combinaciones una vez que B-híbrida dispone también de las semillas 42, 43 y 44 (D-079: 30 corridas adicionales), con la selección complementaria `results/r7_v2/phash_le8_v1/seleccion_r6_ampliada_v1/`.

**Cronología (retrospectiva).** La ampliación se decidió el **2 de diciembre de 2026, después de R6, R7 y de la evaluación final única de R8** (23 de noviembre de 2026), conociendo los resultados originales; la regla no cambió (el propio protocolo preveía B con tres semillas) y se habrían aceptado todos los resultados. No se consultó el conjunto de prueba. Si hubiera resultado otra configuración, se habría documentado **sin modificación retroactiva** de R7, R8, R9 ni del sistema congelado.

**Resultado reportado por la autora [R]** (lo vuelve a comprobar el notebook 02 con los artefactos reales): las 90 corridas de A y B-híbrida fueron verificadas; evidencias originales intactas; **DenseNet121-A fue seleccionada nuevamente** por la regla original, **sin desempate**. AP medio entre las tres semillas: A — ResNet50 0.554171, DenseNet121 0.611978, ConvNeXt-Tiny 0.483914; B-híbrida — 0.340214, 0.355678 y 0.275588. En el reporte complementario, los IC95 oficiales de B−A excluyen el cero en las tres arquitecturas (−0.213956 [−0.354741, −0.059050], −0.256300 [−0.368485, −0.131735] y −0.208326 [−0.319698, −0.091360]). La ampliación **respalda retrospectivamente** la selección original; **no la sustituye** ni modifica R7, R8, R9 ni el sistema congelado. C no participa (condición experimental de referencia, no desplegable).

**Indicadores de R6 (estado actualizado)** [VERIFICAR REDACCIÓN OFICIAL DEL IOV contra el documento de la tesis]:

| Indicador | Estado |
|---|---|
| R6.1 · la selección se realiza entre A y B | Cumplido, con la desviación declarada de que B es híbrida (difiere de la B del estudio preliminar); A y B-híbrida con tres arquitecturas y tres semillas (seis combinaciones elegibles) |
| R6.2 · mayor AP media entre semillas, con desempate definido antes de ejecutar | Cumplido **mediante la ampliación retrospectiva D-079**: la media entre semillas está completa para las seis combinaciones y el desempate no se aplicó. La selección original se aplicó con R6.2 parcial; la ampliada la completa y la ratifica sin sustituirla |

## Evidencias que consume

Rutas relativas a la raíz del repositorio; los resultados residen en Falcon y no se versionan.

| Origen | Archivos |
|---|---|
| Selección (R6) | `results/r7_v2/phash_le8_v1/seleccion_r6/{seleccion_r6.json, tabla_r6.csv}` (ubicación fijada por `referencia_r6.salida` de `configs/r7_v2/g4_optimizacion_v1.yaml`) |
| Selección complementaria (02) | `results/r7_v2/phash_le8_v1/seleccion_r6_ampliada_v1/{seleccion_r6_ampliada.json, tabla_r6_ampliada.csv}`; `results/r5_v2/phash_le8_v1/g3b_condiciones_b3sem_v1/reporte_condiciones_b3sem_v1/` (T-B1, T-B1 por semilla, T-B2, metadatos); `…/g3b_condiciones_c3sem_v1/reporte_condiciones_abc3sem_v1/T-B2_delta_ap.csv` (solo para contrastar B−A); la selección original, solo lectura |
| Regla y código | `src/r7_v2/protocolo_r6_v1.md`, `src/r7_v2/seleccion_r6.py` (solo huellas; no se importa) |
| R4 | `results/r4_v2/phash_le8_v1/g2_baseline_v1/reporte/{T2_arquitecturas, T3_por_semilla, T4_delta_ap}.csv`, `reporte_metadatos.json`; `…/completa/<arq>__s<semilla>__f<pliegue>/intento_NN/run_config.json` (solo DenseNet121-A) |
| R5 | `results/r5_v2/phash_le8_v1/g3b_condiciones_v1/reporte_condiciones/{T-B1_ap_por_condicion_arquitectura, T-B1_por_semilla, T-B2_delta_ap}.csv`, `reporte_condiciones_metadatos.json` |
| Configuración | `configs/r7_v2/{g4_optimizacion_v1, delta_ensamble_v1, sistema_final_v1, umbral_sistema_v1}.yaml`, `configs/r8_v2/sistema_congelado_v1.yaml` (solo lectura de `referencia_r6`); `configs/splits/v2_auto/cv_folds_phash_le8_v1.csv` (solo su SHA-256, si está disponible) |

No se usan predicciones, imágenes, máscaras, recortes, checkpoints ni el conjunto de prueba.

## Ubicación de la selección: discrepancia por resolver

El código (`seleccion_r6.SALIDA_REL`) y todas las configuraciones posteriores fijan `results/r7_v2/phash_le8_v1/seleccion_r6/`. Algunas notas citan `results/r7_v2/phash_le8_v1/g4_optimizacion_v1/seleccion_r6/`. El notebook lee **solo la ubicación configurada** y se detiene, indicándolo, si el archivo existe únicamente en la otra: las guardas de R7 leen la configurada. Para comprobar dónde está el archivo real, véase el primer comando de «Ejecución y verificación».

## Ejecución y verificación (Falcon)

Desde la raíz del repositorio, con `ovarian_cnn_env`. La salida ejecutada se guarda **fuera** del repositorio y no sobrescribe el notebook.

```bash
git rev-parse HEAD && git status --short
find results -name "seleccion_r6.json" -o -name "tabla_r6.csv"
python -B -c "import json; j = json.load(open('results/r7_v2/phash_le8_v1/seleccion_r6/seleccion_r6.json', encoding='utf-8')); print(sorted(j)); print(j['elegida'], j['desempate_usado'], j['r6_2_media_entre_semillas_completa'])"
head -2 results/r7_v2/phash_le8_v1/seleccion_r6/tabla_r6.csv | cut -c1-300
mkdir -p "$HOME/r6_notebooks_ejecutados"
python -B -m jupyter nbconvert --to notebook --execute --output-dir "$HOME/r6_notebooks_ejecutados" notebooks/vigente/R6_seleccion_configuracion/01_seleccion_configuracion.ipynb
git status --short   # debe seguir igual que al inicio
```

**Notebook complementario 02** (misma convención; salida fuera del repositorio):

```bash
git rev-parse HEAD && git status --short
ls results/r7_v2/phash_le8_v1/seleccion_r6_ampliada_v1/ results/r5_v2/phash_le8_v1/g3b_condiciones_b3sem_v1/reporte_condiciones_b3sem_v1/ | head -20
mkdir -p "$HOME/r6_notebooks_ejecutados"
python -B -m jupyter nbconvert --to notebook --execute --output-dir "$HOME/r6_notebooks_ejecutados" notebooks/vigente/R6_seleccion_configuracion/02_seleccion_configuracion_ampliada.ipynb
git status --short   # debe seguir igual que al inicio
```

Convención de salidas del repositorio (ver `notebooks/README.md`): los notebooks se entregan **sin salidas**; la versión ejecutada y revisada en Falcon se versionará con sus resultados.

## Relación con el notebook histórico

`notebooks/R6_model_selection/01_seleccion_modelo_IOV_AP.ipynb` corresponde al estudio preliminar (mapeo histórico, partición 800/200/469, ROC-AUC y AP con tres semillas). **Permanece en su ubicación, no se edita, no se archiva todavía y no se ejecuta**: su reejecución puede sobrescribir `results/classification/r6_model_selection/`. Este notebook no lee sus salidas ni sus rutas, y sus cifras no se reutilizan.

## Limitaciones declaradas

- La partición `phash_le8_v1` es **provisional** (pHash ≤ 8; exploratoria; *post hoc*; sin validación humana; no equivale a separación por paciente) y deja riesgo residual de similitudes no agrupadas. Hay 38 casos malignos (unos 7–8 por pliegue) de un único subtipo del conjunto de datos.
- La selección es una **regla de decisión**: no demuestra superioridad, no controla comparaciones múltiples y su AP es optimista por reutilizar los datos de desarrollo.
- En la selección original (notebook 01), B-híbrida tiene una semilla y los contrastes de R5 son condicionales a la semilla 42; la ampliación retrospectiva (notebook 02, D-079) añade las semillas 43 y 44 de B-híbrida, con un único U-Net por pliegue.
- Los intervalos oficiales (bootstrap agrupado) no cubren la variabilidad de entrenamiento, de la partición ni del segmentador.
- La sensibilidad y la especificidad con el umbral 0.5 son descriptivas y no participan en la selección.
- El notebook no valida el sistema final, el ensamble ni el umbral; no anticipa R7 ni R8.
- La conformidad académica del asesor sobre la partición y el alcance sigue pendiente.
