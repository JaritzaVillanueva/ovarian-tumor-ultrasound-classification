"""Fase de entrenamiento exploratoria posterior al informe (`post_informe_e0_e2_v1`): E0, E1 y E2 con DenseNet121.

Importa funciones de `src.classification` y `src.r4_v2` sin modificarlas. Los módulos puros (receta, muestreador, partición
interna, libro mayor, integridad, análisis) no requieren torch; `entrenador.BackendTorch` lo importa de forma diferida.
No abre el test ni las 180 normales. Resultado exploratorio, no confirmatorio; no modifica D-060.
"""
