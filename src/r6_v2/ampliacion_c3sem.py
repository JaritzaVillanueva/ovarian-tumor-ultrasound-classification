"""Constantes y utilidades de la ampliación de la condición C (D-081): semillas 43 y 44, tres arquitecturas, cinco pliegues (30 corridas).

Mismo patrón que D-079 (`ampliacion_b3sem.py`, que NO se edita): las corridas nuevas se escriben en una raíz PROPIA, de modo que ni la carpeta original
`g3b_condiciones_v1/C/completa/` (solo semilla 42) ni las corridas de D-079 se alteran, y los notebooks vigentes de R5, cuya guarda exige solo la
semilla 42 en esas carpetas, siguen siendo reproducibles. Solo se sustituye en memoria `diseno.raiz_resultados`; receta, ROI, recortes `gt`, fuentes,
pines de G2/G3a y huella de configuración efectiva son los originales.

C es la condición experimental de REFERENCIA (usa la máscara de referencia al evaluar; no desplegable): no participa en la selección de R6.
La ampliación es RETROSPECTIVA: se decide el 2026-12-02, después de R6, R7, R8 y D-079.
"""

from __future__ import annotations

import copy

from src.r4_v2.common import GuardError

from . import ampliacion_b3sem as A

DECISION = "D-081"
AUTORIZACION = f"CONFIRMADO:{DECISION}"
CONDICION = "C"
SEMILLAS_ORIGINALES = A.SEMILLAS_ORIGINALES
SEMILLAS_NUEVAS = A.SEMILLAS_NUEVAS
SEMILLAS_TODAS = A.SEMILLAS_TODAS
RAIZ_C = "results/r5_v2/phash_le8_v1/g3b_condiciones_c3sem_v1/"
REPORTE_ABC_REL = RAIZ_C + "reporte_condiciones_abc3sem_v1"
LEYENDA = ("ampliación complementaria RETROSPECTIVA D-081 (A, B-híbrida y C con semillas 42, 43 y 44); C es condición de referencia, no desplegable y no candidata de R6; "
           "partición provisional (phash_le8_v1, exploratoria, post hoc); conformidad académica pendiente")


def config_ampliada_c(config: dict) -> dict:
    """Copia de la configuración de G3b con SOLO `diseno.raiz_resultados` sustituido por la raíz de la ampliación de C (en memoria; el YAML no cambia)."""
    c = copy.deepcopy(config)
    original = c["diseno"]["raiz_resultados"].strip("/")
    if original in (RAIZ_C.strip("/"), A.RAIZ_AMPLIACION.strip("/")):
        raise GuardError("la configuración ya apunta a una raíz de ampliación: se esperaba la configuración original de G3b")
    spec = c["condiciones"].get(CONDICION)
    if not spec or not spec["habilitada"] or spec["fuente_roi_entrenamiento"] != "gt" or spec["fuente_roi_validacion"] != "gt":
        raise GuardError("C debe estar habilitada con entrenamiento y validación 'gt' (semántica fija de G3b)")
    c["diseno"]["raiz_resultados"] = RAIZ_C
    return c


def exigir_autorizacion(valor) -> str:
    if valor != AUTORIZACION:
        raise GuardError(f"la ampliación de C exige exactamente --autorizacion {AUTORIZACION} (recibido {valor!r}); no se otorga ni se infiere")
    return valor
