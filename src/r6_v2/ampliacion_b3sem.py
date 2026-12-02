"""Constantes y utilidades comunes de la ampliación de B-híbrida (D-079).

Las corridas NUEVAS (semillas 43 y 44) se escriben en una raíz propia (`RAIZ_AMPLIACION`), no en `g3b_condiciones_v1/B_hibrida/completa/`:
así la carpeta de evidencia original queda intacta y los notebooks vigentes de R5, cuya guarda exige solo la semilla 42 en esa carpeta, siguen
siendo reproducibles. La configuración efectiva (ROI, fuentes, folds, pines de G2/G3a, segmentador, id de corrida) NO cambia: solo se
sustituye en memoria `diseno.raiz_resultados` (la huella de configuración efectiva excluye ese campo y es idéntica a la de las corridas originales).
"""

from __future__ import annotations

import copy
from pathlib import Path

from src.r4_v2.common import GuardError

DECISION = "D-079"
AUTORIZACION = f"CONFIRMADO:{DECISION}"
CONDICION = "B_hibrida"
SEMILLAS_ORIGINALES = (42,)
SEMILLAS_NUEVAS = (43, 44)
SEMILLAS_TODAS = SEMILLAS_ORIGINALES + SEMILLAS_NUEVAS
RAIZ_AMPLIACION = "results/r5_v2/phash_le8_v1/g3b_condiciones_b3sem_v1/"
REPORTE_REL = RAIZ_AMPLIACION + "reporte_condiciones_b3sem_v1"
SELECCION_AMPLIADA_REL = "results/r7_v2/phash_le8_v1/seleccion_r6_ampliada_v1"
LEYENDA = ("ampliación complementaria D-079 (B-híbrida con semillas 42, 43 y 44); partición provisional (phash_le8_v1, exploratoria, post hoc); "
           "conformidad académica pendiente")


def config_ampliada(config: dict) -> dict:
    """Copia de la configuración de G3b con SOLO `diseno.raiz_resultados` sustituido (en memoria; el YAML no se modifica)."""
    c = copy.deepcopy(config)
    original = c["diseno"]["raiz_resultados"]
    if original.strip("/") == RAIZ_AMPLIACION.strip("/"):
        raise GuardError("la configuración ya apunta a la raíz de la ampliación: se esperaba la configuración original de G3b")
    spec = c["condiciones"].get(CONDICION)
    if not spec or not spec["habilitada"] or spec["fuente_roi_entrenamiento"] != "gt" or spec["fuente_roi_validacion"] != "oof_pred":
        raise GuardError("B_hibrida debe estar habilitada con entrenamiento 'gt' y validación 'oof_pred' (semántica fija de G3b)")
    c["diseno"]["raiz_resultados"] = RAIZ_AMPLIACION
    return c


def exigir_autorizacion(valor) -> str:
    if valor != AUTORIZACION:
        raise GuardError(f"la ampliación exige exactamente --autorizacion {AUTORIZACION} (recibido {valor!r}); no se otorga ni se infiere")
    return valor


def sin_test(rel) -> None:
    from src.r4_v2.common import exigir_ruta_no_prohibida
    exigir_ruta_no_prohibida(str(Path(rel)))
