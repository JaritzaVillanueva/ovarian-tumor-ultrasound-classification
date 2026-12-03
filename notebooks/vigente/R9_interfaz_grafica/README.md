# R9 - Interfaz gráfica del sistema congelado: notebooks vigentes

**Estado: dos notebooks ejecutados con las evidencias reales (el 01 en Falcon y el 02 en Windows) y validados por la autora; las versiones con salidas están versionadas (01: commit `5e4af5b`; 02: commit `b11cf63`; implementación inicial sin salidas en `daab95e`).** En las salidas versionadas todos los contrastes con las cifras documentadas coinciden (notebook 01: 53 de 53; notebook 02: 50 de 50; **103 de 103**), todas las lecturas figuran como respaldadas y no hay errores. Entre la implementación y la ejecución solo se corrigieron dos rótulos del notebook 01 (la etiqueta de la Figura 2, que ahora dice «2 imágenes por pliegue», y «12 comparaciones modelo-imagen» en lugar de «12 imágenes» en la tabla de cinco niveles); el notebook 02 no cambió. Cada notebook se detiene si un artefacto o una cifra documentada no coincide con los archivos (`REGISTRO_ESTRICTO`, `LECTURA_ESTRICTA`). La conformidad académica del asesor sigue **PENDIENTE** y estos notebooks no la otorgan. **D-080 (cierre factual de la interfaz) no se declara completada** (ver «Cierre»).

Esta carpeta documenta y verifica la **interfaz gráfica** (`src/gui/`, Tkinter, presentaciones v1 y v2) que integra el **sistema congelado** (declaración D-060: DenseNet121-A, 15 checkpoints, preprocesamiento de G2, promedio aritmético simple y regla `puntuación >= 0.08456226376195748`).

**Contribución.** Se logró una interfaz gráfica funcional que ejecuta el flujo completo sobre una imagen ecográfica: cargar y validar, visualizar, clasificar con los 15 modelos mostrando clase y puntuación con avisos permanentes, gestionar errores sin dejar resultados residuales y, si la identidad del sistema no se verifica, entrar en **modo demostración sin resultados simulados**.

**Lo que NO es.** No es un dispositivo médico validado, no tiene validez diagnóstica ni uso clínico, su puntuación **no** es una probabilidad calibrada, las dos imágenes de desarrollo de la demostración **no** son evidencia de exactitud (una por clase, vistas en entrenamiento por 12 de los 15 modelos, lejos del umbral) y **no hay equivalencia numérica completa con R8** (la interfaz procesa una imagen por vez; R8 usó lote 32).

## Qué no hacen los notebooks

No realizan inferencia, no cargan checkpoints, no entrenan, no repiten las pruebas funcionales ni las comprobaciones numéricas (D-072, D-074, D-075), no acceden al conjunto de prueba (la guarda de rutas rechaza componentes `test`, `*.pth`, `results/r8_v2/`, `results/classification/`, puntuaciones por imagen y cualquier ruta fuera de la lista explícita), no modifican la interfaz, el umbral, las tolerancias ni el sistema congelado, y no escriben en el repositorio.

## Secuencia

| # | Notebook | Entorno | Qué documenta y verifica |
|---|---|---|---|
| 01 | `01_integracion_y_fidelidad_del_sistema.ipynb` | **Falcon** | Identidad del sistema (declaración, umbral y manifiesto de los 15 miembros); equivalencia de código entre la interfaz y R8 (verificación estática; **diferencia deliberada: lote 1 frente a lote 32**); fidelidad de R7 (diferencia 0.0 con el lote de G2); **D-072 (resultado negativo conservado)** con su SHA-256 contrastado con la referencia histórica; diagnósticos D-074 (A-B) y D-075 (C1) recalculados desde sus datos por imagen; tabla de los **cinco niveles** de fidelidad; tabla de tolerancias; Figura 1 (diferencias por miembro frente a la tolerancia) y Figura 2 (diferencia según la condición de lote) |
| 02 | `02_validacion_funcional_y_cierre.ipynb` | **Windows** | Los **20 casos funcionales** (ID, funcionalidad, tipo, esperado, observado, estado, evidencia); criterios CF-1 a CF-8 recalculados (promedio y regla recomputados con las 15 probabilidades); **contraste v1 / v2** (clase, puntuación y 15 probabilidades idénticas); integridad de las capturas; procedencia por Git (código sin cambios desde la ejecución); avisos y **limitación de entradas fuera del dominio**; indicadores R9.1 a R9.3 en tres planos; requisitos de cierre de D-080 y datos reales para el §8 del protocolo; Figura 3 (flujo de la interfaz) y Figura 4 opcional (capturas) |

## Resultados confirmados por la autora [R] y contrastados por el notebook 01 ejecutado

- **D-072:** diferencia máxima global 0.0010489821434020996 frente a la tolerancia predefinida 0.0001; 10 de 15 miembros dentro y **5 de 15 fuera** (`densenet121__s42__f4`, `s43__f0`, `s43__f4`, `s44__f1`, `s44__f4`); resultado oficial `ok = false`; no se evaluó el ensamble. **Se conserva sin cambios.**
- **D-074 (A-B):** inferencia con lote 1 repetible bit a bit en la muestra; preprocesamiento de G2 e interfaz idénticos en la muestra; diferencia máxima entre ambas rutas con lote 1: 0.0; la ruta original de G2 con lote 1 reproduce la discrepancia de D-072.
- **D-075 (C1):** C1a, C1b y C1b frente a C1a: diferencia máxima global 0.0. No se ejecutaron C2 ni TF32.
- **Lectura permitida:** hay **evidencia experimental de dependencia respecto a la disposición de lotes en la muestra investigada**; **no se identificó el mecanismo numérico** específico **ni su efecto sobre las decisiones del ensamble de quince miembros**.
- **Fidelidad de R7 (D-056):** diferencia 0.0 en los 15 miembros con el lote de G2 (tolerancia de recarga 0.01).
- **Interfaz v2 (capturas revisadas por la autora):** carga y visualización; estado sin clasificar tras cargar; `1.JPG` BENIGNO (0.009400); `1417.JPG` MALIGNO (0.922786); umbral exacto; 15/15 checkpoints verificados; avisos de entorno distinto y de ausencia de validez clínica; acceso a la información metodológica. **La presentación v2 es la propuesta definitiva** (decisión de la autora; su registro formal forma parte de D-080).

**Contraste ejecutado (hashes y cifras).** Notebook 01 (Falcon): el SHA-256 de `resumen_integracion.json` (D-072) coincide con la referencia histórica de D-074; coinciden también los resúmenes D-074 A–B y D-075 C1, `fidelidad_por_miembro.csv` y `resumen_fidelidad.json`; D-072 sigue en `ok = False` con 5 miembros fuera y 10 dentro; D-074 y D-075 se recalculan desde los datos por imagen. Notebook 02 (Windows): los registros JSON v1 y v2 coinciden con los SHA-256 confirmados en Windows; los 20 casos están superados en ambas presentaciones; v1 y v2 son idénticas en clase, puntuación y 15 probabilidades por caso (los JSON difieren solo en `autorizacion`, `fecha` y `presentacion`); procedencia por Git (código `5cb35ff`, sin cambios en `src/gui` ni `tests/gui` desde entonces salvo el texto del protocolo, versionado en `9df9bf9`).

## Los cinco niveles de fidelidad

| Nivel | Estado |
|---|---|
| 1. Integridad de los modelos | Verificado (15 SHA-256 = manifiesto; declaración D-060) |
| 2. Equivalencia del procedimiento de inferencia | Verificada **en muestra** (6 miembros × 2 imágenes); la interfaz usa lote 1 y R8, lote 32 |
| 3. Fidelidad numérica | Exacta con el lote de G2; **no cumplida con lote 1** (D-072 negativa, conservada); mecanismo no identificado |
| 4. Equivalencia de las decisiones binarias | **No evaluada** |
| 5. Funcionamiento de la interfaz | Verificado (20 de 20 casos; sin evidencia de desempeño) |

## Estado de los indicadores oficiales

Redacción oficial leída en el documento del 28/10/2026 y en la Tabla 60 del informe v10 (no verificable desde el repositorio; el §9 del protocolo de validación funcional la parafrasea y **no se modifica**). Ojo: en el informe, «R9.1–R9.4» también designa tareas del cronograma.

| Indicador | Evidencia | Estado propuesto [P] | Conformidad académica |
|---|---|---|---|
| R9.1 · «La interfaz permite cargar imágenes ecográficas y mostrar la salida del modelo (clase: benigno/maligno).» | F1-F3 con 15 checkpoints reales; 20/20 | Cumplido funcionalmente, condicionado al cierre documental. Informe v10: «Parcialmente demostrado» | PENDIENTE |
| R9.2 · «Las funcionalidades básicas definidas para el prototipo son verificadas mediante pruebas funcionales documentadas.» | Protocolo CF-1 a CF-8, registros JSON/.md y capturas | Cumplido funcionalmente, condicionado al cierre documental. Informe v10: «Parcialmente demostrado» | PENDIENTE |
| R9.3 · «El modelo final se presenta como prototipo básico de sistema de apoyo diagnóstico.» | Presentación real: prototipo académico demostrativo con avisos permanentes | Refleja la presentación real y su alcance académico. Informe v10: «Pendiente de revisión de la presentación final» | PENDIENTE |

La comprobación de integración de D-072 **no forma parte** de R9.1-R9.3; afecta a lo que puede afirmarse (no «integración numéricamente fiel» ni «equivalente a R8»).

## Fuentes que consume cada notebook

Rutas relativas a la raíz del repositorio.

| Notebook | Archivos |
|---|---|
| 01 | `configs/r8_v2/{declaracion_congelamiento_v1.json, sistema_congelado_v1.yaml, manifiesto_miembros_v1.csv}`, `configs/r4_v2/g2_baseline_v1.yaml`, código `src/gui/{sistema,textos,cli,diagnostico_numerico}.py`, `src/r7_v2/sistema_final.py`, `src/r8_v2/evaluacion_final.py`, `src/classification/evaluate.py`; en Falcon (no versionados): `results/r7_v2/phash_le8_v1/sistema_final_v1/fidelidad/{fidelidad_por_miembro.csv, resumen_fidelidad.json}`, `results/r9_gui/integracion_desarrollo/D-072/resumen_integracion.json`, `results/r9_gui/diagnostico_d074/D-074_ab/resumen_diagnostico.json`, `results/r9_gui/diagnostico_d074/D-075_c1/resumen_diagnostico.json` |
| 02 | `results/r9_gui/evidencia_funcional/{D-076_ab, D-078}/` (registro JSON y .md; 16 capturas por carpeta, las 4 `dev_*` sin versionar), `src/gui/{textos,app_tk,app_tk_v2}.py`, `src/gui/protocolo_validacion_funcional_r9_v1.md`, `tests/gui/*.py` (conteo estático), `configs/r8_v2/declaracion_congelamiento_v1.json` e historial de Git (solo lectura) |

## Reejecución y verificación

Los notebooks ya fueron ejecutados y validados; este bloque solo sirve para **reejecutarlos** (por ejemplo, tras sincronizar nuevos artefactos). Desde la raíz del repositorio. Las salidas de una reejecución se guardan **fuera** del repositorio y no sobrescriben los notebooks versionados. Opcional: `EXPORTAR_FIGURAS = True` y `DIR_FIGURAS` fuera del repositorio para guardar las figuras (PNG 300 dpi y PDF); `MOSTRAR_CAPTURAS = True` (notebook 02) muestra las cuatro capturas de la v2 (contienen ecografías de desarrollo: revisar antes de versionar salidas).

**Falcon (notebook 01; entorno `ovarian_cnn_env`):**

```bash
git rev-parse HEAD && git status --short
ls -l results/r9_gui/integracion_desarrollo/D-072/resumen_integracion.json results/r9_gui/diagnostico_d074/D-074_ab/resumen_diagnostico.json results/r9_gui/diagnostico_d074/D-075_c1/resumen_diagnostico.json
sha256sum results/r9_gui/integracion_desarrollo/D-072/resumen_integracion.json   # referencia histórica (D-074): bb110574828c5f13cf0bca62cfbbba26446c63a6753ccdecff28015f2834843c
mkdir -p "$HOME/r9_notebooks_ejecutados"
python -B -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=900 --output-dir "$HOME/r9_notebooks_ejecutados" notebooks/vigente/R9_interfaz_grafica/01_integracion_y_fidelidad_del_sistema.ipynb
git status --short   # debe seguir igual que al inicio
```

**Windows (notebook 02; PowerShell, con un entorno que tenga Jupyter, pandas, matplotlib y Pillow):**

```powershell
git rev-parse HEAD; git status --short
New-Item -ItemType Directory -Force "$HOME\r9_notebooks_ejecutados" | Out-Null
py -3.13 -B -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=900 --output-dir "$HOME\r9_notebooks_ejecutados" notebooks\vigente\R9_interfaz_grafica\02_validacion_funcional_y_cierre.ipynb
git status --short   # debe seguir igual que al inicio
```

El notebook 02 necesita el historial de Git completo (commits `1534987`, `5cb35ff` y `9df9bf9`) y las capturas `dev_*` locales (`CAPTURAS_DEV_OBLIGATORIAS = False` solo en un clon sin ellas). Convención de salidas (ver `notebooks/README.md`): los notebooks se entregan sin salidas y, tras ejecutarse y revisarse, se versionan con ellas (estado actual de esta carpeta).

## Cierre (D-080) y trazabilidad

El notebook 02 lista los requisitos de cierre y su estado real. **Quedan pendientes de la autora:** revisión visual completa de las capturas (lista R3 de la enmienda 1; revisadas 4 [R]), aprobación y registro formal de la presentación v2 como interfaz definitiva, actualización del informe v10 [P] (112 → 146 pruebas; ejecución formal realizada; estados de R9.1-R9.3) y la conformidad académica. Los borradores de D-080 y de la adenda al §8 se mantienen fuera del repositorio, sin registrar. Cuando la autora confirme la revisión visual completa y apruebe, se registra D-080. El §8 del protocolo versionado permanece **«No disponible»** y se preserva con su historial; sus valores reales figuran en el notebook 02 y en la propuesta de adenda (fuera del repositorio, `Reportes/trazabilidad/`).

## Relación con los notebooks y resultados históricos

No se mueve ni se edita ningún notebook histórico. Los resultados de R9 anteriores a estos notebooks (`results/r9_gui/`) y las decisiones D-071 a D-078 se conservan sin cambios; el resultado negativo de D-072 no se sustituye.

## Limitaciones declaradas

- **Entorno:** la evidencia funcional se obtuvo en Windows con CPU y versiones distintas de las verificadas en Falcon; no se comparó numéricamente con Falcon.
- **Fidelidad numérica con lote 1:** muestra pequeña (2 imágenes por pliegue; 6 miembros × 2 imágenes); mecanismo no identificado; efecto sobre el ensamble y sobre la clase **no evaluado**; tolerancia 1e-4 sin respaldo empírico (conservada).
- **Entradas fuera del dominio:** la interfaz valida formato, tamaño e integridad, no el contenido; asigna una clase a cualquier imagen válida (la imagen sintética de la validación salió MALIGNO con 0.285).
- **Umbral calibrado con tres modelos** y no validado para quince; puntuación no calibrada; un único subtipo maligno; sensibilidad de R8 0.60 [0.32, 0.84] con 15 positivas; sin validación clínica.
- **Textos de la interfaz:** conservan «lesiones ováricas»; su actualización exige autorización y no se realizó.
- **Procedencia:** los registros `.md` de v1 y v2 son idénticos y los JSON no guardan el commit; la procedencia se reconstruye con Git.
- La conformidad académica del asesor sigue **pendiente**.
