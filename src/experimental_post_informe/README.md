# experimental_post_informe

Análisis N1–N4 exploratorios, solo lectura, sobre artefactos de desarrollo de G2. Ver `configs/experimental_post_informe/protocolo_n1_n4_v1.md`.
Módulos: `comun.py` (partición, carga y N1), `n2_ensambles.py`, `n3_complementariedad.py`, `n4_trayectorias.py`, `ejecutar.py` (CLI).
En `n3` las filas de tipo `par` y `union_tres` usan `tp`, `fp` y `sensibilidad` de la **unión** (OR) de detecciones.
Pruebas: `python -B -m pytest tests/experimental_post_informe -q` (sintéticas, sin torch ni datos reales).
