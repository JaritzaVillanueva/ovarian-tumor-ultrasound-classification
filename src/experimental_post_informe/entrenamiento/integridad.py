"""Guardas de integridad previas a cualquier corrida: congelamiento verificable por SHA-256, árbol Git limpio y partición correcta."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from src.r4_v2.common import GuardError, ruta_menciona_test

PROTOCOLO_REL = "configs/experimental_post_informe/protocolo_e0_e2_v1.md"
CONFIG_REL = "configs/experimental_post_informe/e0_e2_v1.json"
DECLARACION_REL = "configs/experimental_post_informe/congelamiento_e0_e2_v1.json"
CODIGO_REL = ("src/experimental_post_informe/comun.py",
              "src/experimental_post_informe/entrenamiento/__init__.py", "src/experimental_post_informe/entrenamiento/receta.py",
              "src/experimental_post_informe/entrenamiento/muestreador.py", "src/experimental_post_informe/entrenamiento/particion_interna.py",
              "src/experimental_post_informe/entrenamiento/libro_mayor.py", "src/experimental_post_informe/entrenamiento/integridad.py",
              "src/experimental_post_informe/entrenamiento/entrenador.py", "src/experimental_post_informe/entrenamiento/analisis_e.py",
              "src/experimental_post_informe/entrenamiento/ejecutar_e.py",
              "src/classification/train.py", "src/classification/transforms.py", "src/classification/dataloader.py",
              "src/classification/models.py", "src/classification/evaluate.py", "src/r4_v2/dataset_lesiones.py", "src/r4_v2/pesos.py",
              "src/r4_v2/metricas.py", "src/r4_v2/bootstrap.py", "configs/r4_v2/referencia_pesos_preentrenados_v1.json")
AUTORIZACION_RE = re.compile(r"^CONFIRMADO:D-\d{3}$")


def sha256_archivo(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def exigir_autorizacion(valor: str) -> str:
    if not valor or not AUTORIZACION_RE.match(valor):
        raise GuardError("falta la autorización explícita de la autora (formato CONFIRMADO:D-NNN)")
    return valor


def declarar(root) -> dict:
    """Contenido de la declaración de congelamiento (la autora la versiona; no contiene su propio hash)."""
    root = Path(root)
    head = _git(root, "rev-parse", "HEAD").stdout.strip()
    archivos = {r: sha256_archivo(root / r) for r in (PROTOCOLO_REL, CONFIG_REL) + CODIGO_REL if (root / r).is_file()}
    faltan = [r for r in (PROTOCOLO_REL, CONFIG_REL) + CODIGO_REL if not (root / r).is_file()]
    if faltan:
        raise GuardError(f"faltan archivos vinculados: {faltan}")
    return {"esquema": "congelamiento_e0_e2_v1/1", "protocolo": "post_informe_e0_e2_v1", "git_head_al_declarar": head,
            "sha256_bytes_archivo": archivos,
            "nota": "declaración de la autora; el protocolo se considera congelado cuando este archivo está versionado y verificado"}


def verificar_congelamiento(root, *, exigir_arbol_limpio=True) -> dict:
    root = Path(root)
    ruta = root / DECLARACION_REL
    if not ruta.is_file():
        raise GuardError(f"el protocolo no está congelado: falta {DECLARACION_REL}")
    dec = json.loads(ruta.read_text(encoding="utf-8"))
    dif = [r for r, h in dec["sha256_bytes_archivo"].items() if not (root / r).is_file() or sha256_archivo(root / r) != h]
    if dif:
        raise GuardError(f"archivos vinculados modificados respecto de la declaración: {dif}")
    if _git(root, "ls-files", "--error-unmatch", "--", DECLARACION_REL).returncode != 0:
        raise GuardError("la declaración de congelamiento no está versionada")
    estado = _git(root, "status", "--porcelain", "--untracked-files=no").stdout.strip()
    if exigir_arbol_limpio and estado:
        raise GuardError(f"el árbol Git rastreado no está limpio:\n{estado[:400]}")
    return {"git_head": _git(root, "rev-parse", "HEAD").stdout.strip(), "rama": _git(root, "branch", "--show-current").stdout.strip(),
            "sha256_declaracion": sha256_archivo(ruta), "archivos_verificados": len(dec["sha256_bytes_archivo"])}


def exigir_ruta_sin_test(*rutas) -> None:
    for r in rutas:
        if ruta_menciona_test(r):
            raise GuardError(f"ruta con componente 'test' rechazada: {r}")
