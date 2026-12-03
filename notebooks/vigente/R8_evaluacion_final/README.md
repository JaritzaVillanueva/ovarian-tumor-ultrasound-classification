# R8 - Evaluación final única del sistema congelado: notebooks vigentes

**Estado: tres notebooks ejecutados en Falcon por la autora y validados; las versiones con salidas están versionadas (commit `ed8fc41`; implementación inicial sin salidas en `6853d50`).** En las salidas versionadas todos los contrastes con las cifras documentadas coinciden (nb 01: 109 de 109; nb 02: 79 de 79; nb 03: 18 de 18), todas las lecturas figuran como respaldadas y no hay errores. Cada notebook se detiene si un artefacto o una cifra documentada no coincide con los archivos (`REGISTRO_ESTRICTO`, `LECTURA_ESTRICTA`). La conformidad académica del asesor sigue **PENDIENTE** y estos notebooks no la otorgan.

Esta carpeta documenta y verifica la evaluación final **ya ejecutada una sola vez** (mapeo v2; partición provisional `phash_le8_v1`) del sistema congelado `sistema_congelado_v1` (DenseNet121-A; 15 checkpoints = 3 semillas × 5 pliegues; promedio simple; regla `p >= t̂`, `t̂ = 0.08456226376195748`) sobre la partición oficial de prueba: 382 imágenes elegibles (367 no malignas y 15 malignas) y 87 normales excluidas.

## Qué NO hacen

Los notebooks **no** acceden a imágenes, máscaras, etiquetas individuales ni puntuaciones por imagen del conjunto de prueba (la guarda de rutas `ruta()` rechaza `predicciones_por_miembro.csv`, `predicciones_ensamble.csv`, `evaluacion_por_imagen.csv`, componentes `test`, checkpoints, `results/classification/` y cualquier ruta fuera de la lista explícita de autorizadas); **no** realizan inferencia, entrenamiento, recalibración ni bootstrap nuevo; **no** modifican el umbral ni el sistema congelado; **no** levantan el bloqueo de ejecución única; **no** escriben en el repositorio; **no** analizan miembros por separado; **no** incorporan contrastes inferenciales ilustrativos (por ejemplo, de Fisher) y **no** avanzan a R9. Los resultados históricos (`results/classification/r8_evaluacion_final/`, mapeo anterior) no se leen ni se mezclan.

## Secuencia

| # | Notebook | Qué documenta y verifica |
|---|---|---|
| 01 | `01_congelamiento_protocolo_y_cronologia.ipynb` | Documentos congelados y su SHA-256 (protocolo, declaración, configuración, manifiesto de miembros y siete archivos de código de inferencia) contrastados con lo que recibió el ejecutor; ausencia de cambios en las rutas congeladas desde el commit de la ejecución (`git diff` de solo lectura); agregados de ejecución (bloqueo, registro de inferencia, estado final); **cronología por commits** (selección R6, sistema final R7, congelamiento, declaración, protocolo y ejecutor, Enmienda 1, ejecución); correspondencia con el manifiesto y el umbral de R7; **distinción entre el congelamiento previo a la evaluación y la ratificación retrospectiva de R6** (D-079, D-081, D-082, posteriores a la evaluación y sin efecto sobre el sistema congelado) |
| 02 | `02_resultados_finales_y_cierre_de_indicadores.ipynb` | Resultados finales con verificación de hashes y esquemas, igualdad CSV = JSON y coherencia interna (intervalos de Clopper-Pearson recalculados en forma cerrada); tablas de resultados y matrices de confusión; **efecto del punto de operación** (mismo sistema a 0.5 y a `t̂`) con figura de defensa; AP y ROC-AUC frente a la referencia teórica de prevalencia; insuficiencia de la exactitud; mejora de desarrollo de R7 (intervalos ordinarios y ajustados por multiplicidad); S\* = 0.90 como objetivo exploratorio (no alcanzado) y lecturas contrastadas; estado de R8.1 a R8.4 |
| 03 | `03_limitaciones_alertas_e_indicadores.ipynb` | Limitaciones verificadas contra el protocolo, la declaración y los resultados; matriz de alertas A1-A9; verificación literal de la redacción oficial R8.1-R8.4 y estado en tres planos (cumplimiento experimental, limitaciones, conformidad académica); correspondencia informe ↔ fuentes; cambios propuestos al informe [P]; preguntas probables del jurado; trabajo futuro |

## Resultados reportados por la autora [R] y contrastados con los agregados por el notebook 02 ejecutado

- **Integridad:** ejecución completada y reporte aceptado; sin invalidación de integridad ni diferencias entre inicio y fin; bloqueo de segunda ejecución presente; 15 miembros; solapamiento de identificadores con desarrollo = 0.
- **Discriminación:** AP 0.598350 [0.369476; 0.829218]; ROC-AUC 0.882470 [0.784918; 0.964396] (bootstrap percentil estratificado por imagen, B = 10000, semilla 20261123). La **prevalencia de 3.93 %** es la referencia teórica de AP de un clasificador no discriminativo (no es un modelo competidor).
- **Punto de operación `t̂` (primario):** sensibilidad 0.600000 [0.322870; 0.836635] (9/15); especificidad 0.920981 [0.888486; 0.946443] (338/367); VPP 0.236842 (sin IC aprobado).
- **Mismo sistema a 0.5 (descriptivo) frente a `t̂`:** VP 4 → 9, FN 11 → 6, FP 0 → 29, VN 367 → 338; sensibilidad 26.67 % → 60.00 % (+33.33 pp; ×2.25; −45.45 % de falsos negativos; +5 malignas detectadas a cambio de +29 falsos positivos, ≈ 5.8 por detección adicional; −7.90 pp de especificidad). **No se atribuye la mejora al ensamble:** es el mismo sistema con dos umbrales.
- **Desarrollo (R7):** AP individual medio 0.611978; AP del ensamble OOF de tres modelos 0.736658 (+0.124680; +20.37 %), con las precisiones estadísticas de R7; no se extrapola al ensamble de quince.
- **S\* = 0.90:** objetivo exploratorio (no un requisito clínico universal); el sistema **no alcanza** la sensibilidad objetivo en prueba y los scores **no son probabilidades calibradas**. No se establece utilidad clínica.

Se distinguen tres planos: **discriminación** (AP, ROC-AUC), **desempeño en el punto de operación** (sensibilidad, especificidad, VPP) e **idoneidad clínica** (no evaluada).

## Estado de los indicadores oficiales

Redacción oficial leída y coincidente en el protocolo (`iov_originales`), la vista previa de la versión v10 del informe (Tabla 58) y el documento oficial del 28/10/2026; el notebook 03 la contrasta con el protocolo.

| Indicador | Cumplimiento experimental | Limitaciones y estado | Conformidad académica |
|---|---|---|---|
| R8.1 · «Las decisiones de selección y optimización se encuentran cerradas antes de realizar la evaluación final.» | Congelamiento documentado y cronología verificable (notebook 01) | Informe v10: «Parcialmente demostrado». La ratificación de R6 con tres semillas (D-079, D-081, D-082) es **posterior** a R8 y no es un congelamiento previo | PENDIENTE |
| R8.2 · «Se reportan AP, AUC-ROC, sensibilidad y especificidad como métricas de evaluación final.» | Las cuatro métricas reportadas y contrastadas con los archivos (notebook 02) | Informe v10: «Cumplido; el contraste de resultados con las cifras reportadas queda pendiente de la sincronización local» (resuelto por el notebook 02 ejecutado: cifras, hashes y esquemas coinciden). VPP sin IC | PENDIENTE |
| R8.3 · «Las métricas se acompañan de intervalos de confianza del 95 % según el procedimiento estadístico establecido.» | Bootstrap percentil estratificado (AP, ROC-AUC) y Clopper-Pearson (sensibilidad, especificidad) | Informe v10: «Cumplido, con intervalos muy amplios por las 15 imágenes malignas». IC por imagen, sin identificadores de paciente | PENDIENTE |
| R8.4 · «Se declara el uso previo del conjunto de prueba en las pruebas preliminares y se reportan las métricas finales una sola vez con la configuración congelada.» | Declaración de usos previos y ejecución única con bloqueo | Informe v10: «Cumplido». No es una confirmación independiente en sentido estricto | PENDIENTE |

El estado de cada indicador en el informe lo decide la autora; estos notebooks solo aportan la evidencia.

## Fuentes que consume cada notebook

Rutas relativas a la raíz del repositorio. Los reportes agregados de R8 residen en Falcon (`results/r8_v2/phash_le8_v1/evaluacion_final_v1/`) y no se versionan; deben sincronizarse localmente para ejecutar en local.

| Notebook | Archivos |
|---|---|
| 01 | `configs/r8_v2/{protocolo_r8_v2.json, declaracion_congelamiento_v1.json, sistema_congelado_v1.yaml, manifiesto_miembros_v1.csv}`, `src/r8_v2/protocolo_sistema_congelado_v1.md`, los siete archivos de código de inferencia fijados por la declaración, `configs/r7_v2/sistema_final_v1.yaml`, `results/r7_v2/phash_le8_v1/sistema_final_v1/manifiesto/manifiesto_miembros.csv`, `umbral_sistema_v1/umbral_primario.csv`, y de R8 `ejecucion.lock.json`, `registro_inferencia.json`, `estado_final.json`, `resultados_r8.json`; historial de Git (solo lectura) |
| 02 | `resultados_r8.json`, `metricas_primarias.csv`, `estado_final.json`, `ejecucion.lock.json`, `registro_inferencia.json`; de R7 `umbral_sistema_v1/{umbral_primario.csv, transferencia.csv, sensibilidad_S_star.csv, agregaciones_ap_auc.csv}` y `delta_ensamble_v1/delta_ap.csv`; configuración y protocolo de R8 |
| 03 | Protocolo, declaración y `resultados_r8.json` (limitaciones e IOV literal) |

Los checkpoints `*.pth`, las puntuaciones por imagen y el conjunto de prueba **no se utilizan**.

## Reejecución y verificación (Falcon)

Los notebooks ya fueron ejecutados y validados; este bloque solo sirve para **reejecutarlos**. Desde la raíz del repositorio, con `ovarian_cnn_env`, tras sincronizar el código y los cinco reportes agregados de R8. Las salidas de una reejecución se guardan **fuera** del repositorio y no sobrescriben los notebooks versionados.

```bash
git rev-parse HEAD && git status --short
ls -l results/r8_v2/phash_le8_v1/evaluacion_final_v1/{resultados_r8.json,metricas_primarias.csv,estado_final.json,ejecucion.lock.json,registro_inferencia.json}
mkdir -p "$HOME/r8_notebooks_ejecutados"
for nb in notebooks/vigente/R8_evaluacion_final/0*.ipynb; do
  python -B -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=900 --output-dir "$HOME/r8_notebooks_ejecutados" "$nb"
done
git status --short   # debe seguir igual que al inicio
```

**Figuras para la sustentación (opcional).** Cambiar `EXPORTAR_FIGURAS = True` en la celda de configuración de `02_...` y fijar `DIR_FIGURAS` **fuera del repositorio**; se guardan PNG (300 dpi) y PDF, entre ellas `r8_fig1_efecto_del_punto_de_operacion`. El notebook no imprime rutas.

**Nota.** Las verificaciones de hashes y cronología del notebook 01 requieren que el clon de Falcon contenga el historial de Git (commits `009f1bb` a `cc4dbe9`). Convención de salidas del repositorio (ver `notebooks/README.md`): los notebooks se entregan sin salidas y, tras ejecutarse y revisarse en Falcon, se versionan con ellas (estado actual de esta carpeta).

## Limitaciones declaradas

- **Pocas imágenes malignas:** 38 en desarrollo y 15 en prueba; los intervalos de sensibilidad y AP son muy amplios (p. ej., sensibilidad [0.323; 0.837]).
- **Un único subtipo maligno** en el conjunto de datos: no demuestra generalización a todos los cánceres ováricos.
- **Sin identificadores de paciente;** la partición `phash_le8_v1` es exploratoria y no equivale a separación por paciente.
- **Riesgo de optimismo en desarrollo** (el mismo pliegue elige el checkpoint y se evalúa; el umbral se calibra sobre esas predicciones).
- **Transferencia del umbral de tres a quince modelos:** `t̂` se calibró con el OOF del ensamble de tres modelos y no está validado para el de quince.
- **Uso exploratorio previo del conjunto de prueba** (accesos históricos documentados; el bloqueo no los borra).
- **Incertidumbre de las métricas** y **ausencia de validación clínica externa;** no se establece idoneidad clínica.
- **No se atribuye causalmente** la sensibilidad observada a ninguna de estas limitaciones: son límites de interpretación, no explicaciones demostradas.

## Trabajo futuro (propuesto, no ejecutado)

Más datos malignos y de otros subtipos; calibración del punto de operación en un conjunto independiente **directamente con el ensamble final**; arquitecturas de doble rama (global y local); validación externa y particiones por paciente.
