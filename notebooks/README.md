# Notebooks

Los notebooks documentan el estudio sobre la clasificación de **tumores ováricos benignos y malignos** en imágenes ecográficas 2D mediante redes neuronales convolucionales. Orquestan, verifican y presentan análisis; la lógica reutilizable vive en `src/`.

## Organización

```text
notebooks/
├── README.md
├── historico/                           # experimentos del protocolo anterior (mapeo histórico, partición 800/200/469)
│   ├── R2_dataset_mapeo_v1/             # notebooks 02 a 05 de R2 del mapeo anterior
│   ├── R4_benchmark_mapeo_v1/           # análisis del benchmark preliminar de R4 (9 corridas, partición 800/200)
│   ├── R5_representaciones_mapeo_v1/    # notebooks 03 a 05 y prueba de humo de R5 del mapeo anterior
│   ├── baselines_preliminares/
│   ├── 00_seleccion_modelo.ipynb
│   └── 04_analisis_resultados_formales_R5_R6.ipynb
├── R4_v2/                               # orquestador de la ejecución original de R4 (protegido; ver abajo)
├── R5_input_representation/             # notebooks 00 a 02 del estudio preliminar de R5 (citados por registros; permanecen en su ruta)
├── R6_model_selection/                  # notebook histórico de R6 (mapeo anterior; permanece en su ruta; no se ejecuta)
└── vigente/                             # experimentos del protocolo definitivo, organizados por resultado esperado
    ├── R2_dataset/                      (disponible; cerrado)
    ├── R4_comparacion_arquitecturas/    (disponible; cerrado)
    ├── R5_representaciones_entrada/     (disponible; cerrado; 01–06 originales + 07 complementario)
    ├── R6_seleccion_configuracion/      (01 original + 02 complementario; ejecutados en Falcon y validados)
    ├── R7_optimizacion/                 (disponible: 4 notebooks ejecutados en Falcon y validados; versionados con sus salidas)
    ├── R8_evaluacion_final/             (disponible: 3 notebooks ejecutados en Falcon y validados; versionados con sus salidas)
    └── R9_interfaz_grafica/             (2 notebooks ejecutados con las evidencias reales y validados: 01 en Falcon, 02 en Windows)
```

R1 y R3 se documentan con sus evidencias metodológicas y bibliográficas (informe), sin notebooks.

**Estado de la reorganización.** R2, R4 y R5 están reorganizados y sus notebooks vigentes se ejecutaron y revisaron en Falcon con las evidencias reales (ver el `README.md` de cada carpeta). Los notebooks de R6 (original 01 y complementario 02) fueron ejecutados en Falcon y validados (versionados con sus salidas en `98ef2f0`). Los tres notebooks vigentes de R8 fueron ejecutados en Falcon y validados (versionados con sus salidas en `ed8fc41`). Los dos notebooks vigentes de R9 fueron ejecutados con las evidencias reales (01 en Falcon, 02 en Windows) y validados (versionados con sus salidas en `5e4af5b` y `b11cf63`; 103 de 103 contrastes coinciden). Los demás notebooks siguen en su ubicación original hasta que se revise y apruebe cada etapa. Los notebooks históricos no se eliminan ni se editan; mientras un registro de ejecución cite su ruta, permanecen donde están (por ejemplo, `R2_dataset/01_inspeccion_dataset.ipynb` y `R2_dataset/06_generacion_split_experimental.ipynb`, citados por registros de trazabilidad y de evaluación).

**R5.** Los seis notebooks de `vigente/R5_representaciones_entrada/` documentan la segmentación U-Net fuera de pliegue, los recortes de ROI y la comparación de las representaciones A, B-híbrida y C con la semilla 42. Los notebooks `00_verificacion_entrada_segmentacion`, `01_unet_baseline` y `02_evaluacion_unet_baseline` de `R5_input_representation/` **permanecen en su ubicación original** porque registros y configuraciones protegidas citan su ruta (el `01` es el origen de la receta del U-Net; el `00` y el `02` incluyeron el conjunto de prueba en el estudio preliminar y no se reejecutan). Los notebooks `03`, `04`, `05` y la prueba de humo del estudio preliminar se archivaron en `historico/R5_representaciones_mapeo_v1/`.

**R6.** `vigente/R6_seleccion_configuracion/01_seleccion_configuracion.ipynb` sintetiza R4 y R5 y contrasta la regla de selección con el resultado registrado; el notebook histórico `R6_model_selection/01_seleccion_modelo_IOV_AP.ipynb` permanece en su ubicación original y no se ejecuta (su reejecución puede sobrescribir resultados del mapeo anterior).

**Notebooks originales y complementarios (R5 y R6).** Los notebooks `R5/01–06` y `R6/01` son los **originales** y se conservan intactos. `R5/07_comparacion_abc_ampliada.ipynb` y `R6/02_seleccion_configuracion_ampliada.ipynb` son **complementarios**: documentan las ampliaciones D-079 (B-híbrida) y D-081 (C) a las semillas 43 y 44, completando el diseño con tres semillas por condición. Son **retrospectivas** (decididas el 2 de diciembre de 2026, después de R6, R7 y de la evaluación final de R8): ratifican la selección de DenseNet121-A sin modificar R6, R7, R8, R9 ni el sistema congelado. Sus corridas y reportes están en raíces propias (`g3b_condiciones_b3sem_v1/`, `g3b_condiciones_c3sem_v1/`, `seleccion_r6_ampliada_v1/`), sin alterar la evidencia original.

**R7.** Los cuatro notebooks de `vigente/R7_optimizacion/` documentan la optimización vigente de DenseNet121-A (estrategias S1 y S2), el ensamble, el umbral y el sistema final provisional, con una auditoría de la equivalencia experimental. Fueron ejecutados en Falcon por la autora y validados (versiones con salidas versionadas en `33d3c71`; las verificaciones internas no detectaron discrepancias con las cifras documentadas). La carpeta histórica `notebooks/R7_optimizacion/` (mapeo anterior, ConvNeXt-Tiny, B0 a B3 y agente histórico) es **otra carpeta, de otro protocolo**: permanece donde está, sin editarse, ejecutarse ni archivarse todavía, y sus cifras no se mezclan con las vigentes. Los notebooks de R7 no leen artefactos de R8.

**R8.** Los tres notebooks de `vigente/R8_evaluacion_final/` documentan y verifican la evaluación final única del sistema congelado `sistema_congelado_v1`: (01) congelamiento, protocolo y cronología, con la distinción entre el congelamiento previo a la evaluación y la ratificación retrospectiva de R6 (D-079, D-081, D-082); (02) resultados finales, efecto del punto de operación y estado de los indicadores R8.1 a R8.4; (03) limitaciones, alertas y trabajo futuro. Leen **solo reportes agregados autorizados** y configuraciones y protocolos versionados: no acceden al conjunto de prueba (imágenes, máscaras ni puntuaciones individuales), no realizan inferencia, entrenamiento ni bootstrap nuevo, no modifican el umbral ni el sistema congelado, no levantan el bloqueo de ejecución única y no leen los resultados históricos de `results/classification/r8_evaluacion_final/`. Fueron ejecutados en Falcon por la autora y validados (versiones con salidas versionadas en `ed8fc41`; las verificaciones internas no detectaron discrepancias con las cifras documentadas). La conformidad académica del asesor sigue PENDIENTE.

**R9.** Los dos notebooks de `vigente/R9_interfaz_grafica/` documentan y verifican la interfaz gráfica del sistema congelado: (01, Falcon) integración y fidelidad numérica en cinco niveles, con el resultado negativo de D-072 conservado y los diagnósticos D-074 y D-075; (02, Windows) validación funcional de 20 casos, contraste de las presentaciones v1 y v2, indicadores R9.1 a R9.3 y requisitos de cierre de D-080. Leen **solo evidencias ya generadas** (registros, resúmenes agregados, código y configuraciones versionados): no realizan inferencia, no cargan checkpoints, no repiten pruebas, no acceden al conjunto de prueba ni modifican la interfaz, el umbral o el sistema congelado. La interfaz es un prototipo académico demostrativo, no un dispositivo médico validado, y no hay equivalencia numérica completa con R8. La presentación v2 es la propuesta definitiva de la autora; D-080 no se declara completada (faltan la revisión visual completa y la aprobación de la autora) y la conformidad académica del asesor sigue PENDIENTE.

**Orquestador de R4.** `notebooks/R4_v2/01_g2_baseline_v1.ipynb` lanzó la ejecución original de las 45 corridas de R4. Su ruta y su contenido están vinculados por hash a los registros de trazabilidad y a la verificación de integridad del ejecutor, por lo que **permanece en su ubicación original y no se modifica ni se mueve**. Los notebooks de `vigente/R4_comparacion_arquitecturas/` documentan, analizan e interpretan sus resultados.

## Entornos

- **Windows:** edición del código y de los notebooks.
- **GitHub:** control de versiones (ver «Salidas de los notebooks»).
- **Falcon:** datos y resultados experimentales; ejecución y visualización de los notebooks. Los resultados no necesitan descargarse a Windows ni incorporarse al repositorio.

## Convenciones

- Título `# Rn-NN: <tema>`, con objetivo, alcance, fuente del protocolo, método, verificación, limitaciones e interpretación o conclusiones parciales.
- Rutas relativas a la raíz del repositorio; cuando un archivo no está disponible, la celda indica «verificar en Falcon» y no sustituye datos.
- Los análisis consumen evidencias ya generadas: no entrenan, no hacen inferencia, no cargan checkpoints y no sobrescriben resultados. `RUN_TRAINING = False` en todos.
- Las interpretaciones se escriben solo con resultados realmente obtenidos, identificando mapeo, partición y protocolo.
- Resultados históricos y vigentes no se mezclan.
- Ningún notebook abre el conjunto de prueba para seleccionar, optimizar ni analizar de forma exploratoria.
- Las imágenes que un notebook muestre deben pertenecer al manifiesto vigente de desarrollo, y esa pertenencia se verifica antes de abrirlas.
- Estilo gráfico uniforme: títulos, ejes y leyendas; azul para la clase no maligna y rojo para la maligna.

### Salidas de los notebooks

- Los notebooks **nuevos se crean sin salidas almacenadas**.
- Las **versiones ejecutadas y revisadas en Falcon** (con las evidencias reales) **se versionan con sus resultados**, y esas versiones son las que documentan el cierre de cada resultado. Las salidas se incorporan solo después de la revisión del autor y no se mezclan con datos de pruebas sintéticas.
- Para reejecutar un notebook ya versionado se guarda la nueva salida **fuera del repositorio** y se compara; la versión revisada no se sobrescribe.

Los identificadores internos G1 a G4 pueden aparecer en rutas y protocolos originales para conservar la trazabilidad; los nombres de carpetas y notebooks nuevos usan los resultados R1 a R9.
