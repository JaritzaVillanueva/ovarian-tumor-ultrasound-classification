# R7 - Optimización de la configuración seleccionada y punto de operación: notebooks vigentes

**Estado: cuatro notebooks ejecutados en Falcon por la autora y validados; las versiones con salidas están versionadas (commit `33d3c71`; implementación inicial sin salidas en `bf7501b`).** Las interpretaciones se contrastan con los datos al ejecutarlos (celdas de lecturas de cada notebook) y cada notebook se detiene si un artefacto o una cifra documentada no coincide. La conformidad académica del asesor sigue PENDIENTE.

Esta carpeta documenta, con el protocolo experimental vigente (mapeo v2, 820 imágenes elegibles: 782 no malignas y 38 malignas; partición provisional `phash_le8_v1`), el Resultado 7 del informe: la optimización de **DenseNet121 con imagen completa (A)**, la configuración que eligió R6 (ratificada después por la ampliación D-079, que no la modificó), con las estrategias de pérdida **S1** (pesos de clase atenuados con un exponente α) y **S2** (pérdida focal con parámetro γ), y el análisis del **ensamble**, del **umbral** y del **sistema final provisional**.

Los notebooks **consumen evidencias ya generadas** en Falcon: no entrenan, no realizan inferencia, **no cargan checkpoints**, no repiten el bootstrap, no calibran umbrales, no abren el conjunto de prueba ni las 180 imágenes normales, **no leen artefactos de R8** (la guarda de rutas los rechaza), no modifican el sistema congelado y no escriben archivos en el repositorio. Las tablas y los intervalos oficiales son la **referencia autoritativa**.

## Secuencia

| # | Notebook | Qué documenta y verifica |
|---|---|---|
| 01 | `01_base_protocolo_y_equivalencia.ipynb` | Base heredada de R6; protocolo y configuraciones con su SHA-256; reglas preregistradas de promoción y adopción; cronología (libro mayor, promoción y reportes); **equivalencia experimental corrida por corrida** (receta, partición, épocas, referencia de pesos, pérdida declarada, pesos de clase recalculados, entorno de G2 frente a G4); formales (tres semillas) frente a exploratorias (una semilla); presupuesto y cómputo |
| 02 | `02_estrategias_fase_a_fase_b.ipynb` | Fase A (seis estrategias, semilla 42), promoción reconstruida, fase B (formales con tres semillas), niveles de evidencia (a) y (b) reconstruidos, **contraste oficial de las semillas 43 y 44** (`T-G4-2`), multiplicidad, punto de operación y veto, regla de adopción, precisión de los IC (potencia), fases no ejecutadas (fase C y agente) |
| 03 | `03_ensamble_umbral_y_categorias.ipynb` | Ensamble OOF de tres modelos y las **siete agregaciones** de `m_agregaciones.csv`; contrastes de `delta_ensamble`; umbral S\* = 0.90 (ajuste, transferencia entre pliegues, incertidumbre, S\* descriptivos); limitación de transferir el umbral de tres a quince modelos; scores no calibrados; análisis por categoría original (R7.3, parcial) |
| 04 | `04_sistema_final_y_cierre.ipynb` | Manifiesto de los 15 miembros; **fidelidad verificada miembro por miembro**; proximidad de los scores al umbral (descriptiva); estado de los indicadores R7.1 a R7.3 en tres planos (cumplimiento experimental, limitaciones, conformidad académica) |

Cada notebook declara en una celda las **cifras documentadas** que se contrastan con los archivos (`REGISTRO`) y se detiene si no coinciden (`REGISTRO_ESTRICTO`, `LECTURA_ESTRICTA`).

## Resultados reportados y confirmados por la autora [R] (los vuelve a comprobar cada notebook)

- **Base:** 15 corridas de G2 completadas. **G4:** 50 corridas completas (30 de la fase A y 20 de la fase B) y 51 intentos consumidos de 75 (el 51.º es el humo); entornos de G2 y G4 coincidentes en GPU, PyTorch, CUDA, cuDNN, determinismo y AMP.
- **Fase B:** S1 (α = 0.5): ΔAP medio −0.002215, IC95 estratificado [−0.066588; 0.061364]; S2 (γ = 1): +0.022380 [−0.039307; 0.085712]. Contraste oficial de las semillas 43 y 44 (`T-G4-2`): S1 −0.024373 [−0.104604; 0.055480]; S2 +0.022869 [−0.049500; 0.097327]. **Ninguna estrategia supera la regla formal de adopción; se conserva DenseNet121-A.** La ausencia de mejora respaldada **no es equivalencia ni ausencia de efecto** (IC95 de semiancho ≈ 0.06–0.08; 38 casos malignos).
- **Ensamble:** AP del ensamble de las tres semillas 0.736658; el de las semillas 42 y 43, 0.738509 (ligeramente superior); el de las semillas 43 y 44 tiene mayor especificidad de transferencia que el de tres; **no existe criterio numérico de selección del número de miembros**. El beneficio frente a la semilla 43 individual no está respaldado estadísticamente; el incremento de 0.124680 respecto del AP medio individual es descriptivo; el OOF de tres modelos no demuestra el rendimiento del ensamble de quince.
- **Umbral:** S\* = 0.90 (objetivo exploratorio); `t̂ = 0.08456226376195748`; ajuste en desarrollo 35/38; transferencia entre pliegues 34/38; intervalo percentil bootstrap del umbral [0.022557; 0.201315]; no está validado para el ensamble de quince y los scores no son probabilidades calibradas.
- **Categorías (R7.3, parcial):** categoría 6: 8/71 falsos positivos; resto de no malignas: 48/711; diferencia de 4.52 puntos porcentuales (descriptiva).
- **Fidelidad:** el notebook 04 calcula la diferencia máxima **de los artefactos individuales** (no se asume cero por el estado del resumen). **Proximidad al umbral:** 3 de 820 imágenes a una distancia absoluta ≤ 0.00105, una de ellas positiva (descriptivo; no estima cambios de clasificación del ensamble final).

## Estado de los indicadores oficiales

Formulación resumida; **[VERIFICAR REDACCIÓN OFICIAL DEL IOV contra el documento de la tesis]**.

| Indicador | Cumplimiento experimental | Limitaciones y estado | Conformidad académica |
|---|---|---|---|
| R7.1 · las configuraciones formales se evalúan utilizando tres semillas | Base y las dos promovidas con las semillas 42, 43 y 44 | Cumplido para las formales; cuatro estrategias son exploratorias de una semilla | PENDIENTE |
| R7.2 · se cuantifica el efecto de cada estrategia sobre AP con IC95 % y las métricas complementarias | ΔAP con IC95 % para las seis estrategias (semilla 42) y las dos formales (tres semillas); ΔROC-AUC y punto de operación | Cumplido con evidencia exploratoria y baja potencia; sesgo de búsqueda adaptativa no corregido | PENDIENTE |
| R7.3 · análisis de sensibilidad al mapeo de categorías | Solo análisis descriptivo por categoría | **PARCIAL** (discrepancia de alcance: el indicador se definió para el mapeo anterior; no se reevalúa la categoría 6 como positiva, D-048) | PENDIENTE |

El ensamble, el umbral y el sistema final provisional son análisis **adicionales a los indicadores originales**.

## Fuentes que consume cada notebook

Rutas relativas a la raíz del repositorio; los resultados residen en Falcon y no se versionan. Todo bajo `results/r7_v2/phash_le8_v1/` salvo indicación.

| Notebook | Archivos |
|---|---|
| 01 | `configs/r7_v2/*.yaml`, `configs/r4_v2/g2_baseline_v1.yaml`, protocolos de `src/r7_v2/`; `seleccion_r6/seleccion_r6.json`; `g4_optimizacion_v1/{presupuesto_ledger.jsonl, promocion.json, reporte_fase_a/, reporte_fase_b/}`; `g4_optimizacion_v1/<estrategia>/completa/<arq>__s<semilla>__f<pliegue>/intento_NN/run_config.json`; las 15 corridas de `results/r4_v2/phash_le8_v1/g2_baseline_v1/completa/`; opcional: `seleccion_r6_ampliada_v1/` |
| 02 | `g4_optimizacion_v1/reporte_fase_a/` y `reporte_fase_b/` (`T-G4-1` a `T-G4-7`, `resultados_g4.json`, `evidencia_fase_b.json`, `reporte_metadatos.json`), `promocion.json`, `presupuesto_ledger.jsonl` |
| 03 | `umbral_sistema_v1/` (`q_barra_oof.csv`, `trazabilidad.json`, `agregaciones_ap_auc.csv`, `m_agregaciones.csv`, `umbral_primario.csv`, `tabla_vs_0_5.csv`, `transferencia.csv`, `sensibilidad_S_star.csv`, `resumen_umbral.json`), `delta_ensamble_v1/` (`delta_ap.csv`, `resumen_delta_ensamble.json`), `analisis_categorias_v1/` (`categorias.csv`, `auc_vs_7.csv`, `foco_categoria_6.json`, `resumen_categorias.json`) y los protocolos de `src/r7_v2/` |
| 04 | `sistema_final_v1/manifiesto/{manifiesto_miembros.csv, manifiesto_miembros.json}`, `sistema_final_v1/fidelidad/{fidelidad_por_miembro.csv, resumen_fidelidad.json}`, `umbral_sistema_v1/{q_barra_oof.csv, trazabilidad.json}`, `run_config.json` y `predicciones_oof.csv` de las 15 corridas de R4, y las tablas `T-G4-*` de las fases A y B |

Los checkpoints `*.pth` y los artefactos de R8 **no se utilizan**.

## Reejecución y verificación (Falcon)

Los notebooks ya fueron ejecutados y validados; este bloque solo sirve para **reejecutarlos** (por ejemplo, tras sincronizar nuevos artefactos). Desde la raíz del repositorio, con `ovarian_cnn_env`. Las salidas de una reejecución se guardan **fuera** del repositorio y no sobrescriben los notebooks versionados.

```bash
git rev-parse HEAD && git status --short
mkdir -p "$HOME/r7_notebooks_ejecutados"
for nb in notebooks/vigente/R7_optimizacion/0*.ipynb; do
  python -B -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=900 --output-dir "$HOME/r7_notebooks_ejecutados" "$nb"
done
git status --short   # debe seguir igual que al inicio
```

Convención de salidas del repositorio (ver `notebooks/README.md`): los notebooks se entregan sin salidas y, tras ejecutarse y revisarse en Falcon, se versionan con ellas (estado actual de esta carpeta).

## Relación con los notebooks históricos

Los once notebooks de `notebooks/R7_optimizacion/` (carpeta **distinta** de esta, `vigente/R7_optimizacion/`) documentan el estudio histórico de R7 (mapeo anterior, ConvNeXt-Tiny, configuraciones B0 a B3, 22 casos positivos operacionales en validación y agente histórico). Pertenecen a otro protocolo: **permanecen en su ubicación, no se editan, no se ejecutan y no se archivan todavía**; sus cifras (incluida la ventaja histórica de B2 sobre B0) no se reutilizan ni se mezclan con la optimización vigente de DenseNet121-A.

## Limitaciones declaradas

- **Potencia baja y búsqueda acotada:** 38 casos malignos; solo dos factores de pérdida; la receta restante no se exploró; el resultado nulo no es concluyente. La búsqueda secuencial adaptativa no se corrige por multiplicidad.
- **Optimismo del desarrollo:** el mismo pliegue elige el checkpoint, decide la parada y se evalúa; el umbral se calibra sobre esas predicciones; el agrupamiento pHash ≤ 8 es exploratorio y deja riesgo residual de similitudes entre pliegues.
- **Ensamble de tres frente a quince** y transferencia entre pliegues no independiente: `t̂` es un valor candidato no validado para el sistema final; los scores no están calibrados.
- **Fidelidad:** verificada con la disposición de lotes y el entorno de G2; otra disposición de lotes puede diferir en el orden de 10⁻³ (registro D-072 a D-076); no se evalúa aquí.
- **Partición provisional** (pHash ≤ 8; exploratoria; *post hoc*; sin validación humana; no equivale a separación por paciente); la clase maligna es de un solo subtipo del conjunto de datos; sin validación externa; no se establece utilidad diagnóstica.
- La conformidad académica del asesor sigue **pendiente** y no se otorga en estos notebooks.
