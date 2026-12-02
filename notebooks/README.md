# Notebooks

Los notebooks documentan el estudio sobre la clasificación de **tumores ováricos benignos y malignos** en imágenes ecográficas 2D mediante redes neuronales convolucionales. Orquestan, verifican y presentan análisis; la lógica reutilizable vive en `src/`.

## Organización

```text
notebooks/
├── README.md
├── historico/        # experimentos del protocolo anterior (mapeo histórico, partición 800/200/469)
└── vigente/          # experimentos del protocolo definitivo, organizados por resultado esperado
    ├── R2_dataset/                      (disponible)
    ├── R4_comparacion_arquitecturas/    (pendiente)
    ├── R5_representaciones_entrada/     (pendiente)
    ├── R6_seleccion_configuracion/      (pendiente)
    ├── R7_optimizacion/                 (pendiente)
    ├── R8_evaluacion_final/             (pendiente)
    └── R9_interfaz_grafica/             (pendiente)
```

R1 y R3 se documentan con sus evidencias metodológicas y bibliográficas (informe), sin notebooks.

**Estado de la reorganización.** Solo R2 está reorganizado. Los demás notebooks siguen en su ubicación original hasta que se revise y apruebe cada etapa. Los notebooks históricos no se eliminan ni se editan; mientras un registro de ejecución cite su ruta, permanecen donde están.

## Entornos

- **Windows:** edición del código y de los notebooks.
- **GitHub:** control de versiones. Los notebooks se versionan **sin salidas**.
- **Falcon:** datos y resultados experimentales; ejecución y visualización de los notebooks. Los resultados no necesitan descargarse a Windows ni incorporarse al repositorio.

## Convenciones

- Título `# Rn-... - <tema>`, con objetivo, alcance, fuente del protocolo, método, verificación, conclusiones parciales y limitaciones.
- Rutas relativas a la raíz del repositorio; cuando un archivo no está disponible, la celda indica «verificar en Falcon» y no sustituye datos.
- Los análisis consumen evidencias ya generadas: no entrenan, no hacen inferencia y no sobrescriben resultados. `RUN_TRAINING = False` en todos.
- Las interpretaciones se escriben solo con resultados realmente obtenidos, identificando mapeo, partición y protocolo.
- Resultados históricos y vigentes no se mezclan.
- Ningún notebook abre el conjunto de prueba para seleccionar, optimizar ni analizar de forma exploratoria.
- Estilo gráfico uniforme: títulos, ejes y leyendas; azul para la clase no maligna y rojo para la maligna.

Los identificadores internos G1 a G4 pueden aparecer en rutas y protocolos originales para conservar la trazabilidad; los nombres de carpetas y notebooks nuevos usan los resultados R1 a R9.
