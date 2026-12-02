"""Verificación de solo lectura de las 135 ejecuciones válidas (A, B-híbrida y C, tres semillas × tres arquitecturas × cinco pliegues cada una).

Reutiliza `verificar_corridas` (D-079: 45 de A y 45 de B-híbrida, con la carpeta original de B solo con la semilla 42 y la de D-079 solo con 43 y 44) y añade
las 45 de C con la misma regla: UN ÚNICO intento válido (completada, modo completa, sin invalidez de integridad) por corrida; misma clave de comparabilidad que A
(partición, receta numérica, referencia de pesos, épocas máximas); procedencia coherente (misma configuración efectiva de C y mismo manifiesto de recortes que B);
sello de G3b; comparabilidad con A «ok»; y carpetas con exactamente lo esperado (la original de C solo la semilla 42; la nueva solo 43 y 44).
No escribe nada ni abre el conjunto de prueba.

CLI: python -B -X pycache_prefix=<dir> -m src.r6_v2.verificar_corridas_abc
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.r4_v2.common import RAIZ_REPO, GuardError
from src.r4_v2.common import cargar_config as cargar_config_g2
from src.r4_v2.particion import cargar_particion
from src.r5_v2 import g3b_comun as G

from . import ampliacion_c3sem as AC
from .verificar_corridas import _unico_valido, verificar_corridas


def verificar_c(root, config, config_g2, particion, sha_manifiesto_b) -> dict:
    root = Path(root).resolve()
    archs, folds = list(config["diseno"]["arquitecturas"]), list(config["diseno"]["folds"])
    raiz_a = root / config_g2["diseno"]["raiz_resultados"].strip("/") / "completa"
    raiz_orig = G.raiz_condicion(root, config, AC.CONDICION, "completa")
    raiz_nueva = G.raiz_condicion(root, AC.config_ampliada_c(config), AC.CONDICION, "completa")
    huella = G.huella_config_efectiva(config, AC.CONDICION)
    for nombre, raiz, sems in (("C original", raiz_orig, AC.SEMILLAS_ORIGINALES), ("C nueva", raiz_nueva, AC.SEMILLAS_NUEVAS)):
        ids = {f"{a}__s{s}__f{k}" for a in archs for s in sems for k in folds}
        presentes = {p.name for p in raiz.iterdir() if p.is_dir()} if raiz.is_dir() else set()
        if presentes != ids:
            raise GuardError(f"{nombre}: la carpeta {raiz.as_posix()} debe contener exactamente {len(ids)} corridas (faltan {sorted(ids - presentes)[:3]}; sobran {sorted(presentes - ids)[:3]})")
    _, rc_a, _ = _unico_valido(raiz_a, f"{archs[0]}__s42__f{folds[0]}")
    clave_a = G.clave_comparabilidad(rc_a)
    n, no_validos, commits, manifiestos, comparab = 0, 0, {}, set(), set()
    for raiz, sems in ((raiz_orig, AC.SEMILLAS_ORIGINALES), (raiz_nueva, AC.SEMILLAS_NUEVAS)):
        for s in sems:
            for a in archs:
                for k in folds:
                    rid = f"{a}__s{s}__f{k}"
                    d, rc, otros = _unico_valido(raiz, rid)
                    if rc["condicion"] != AC.CONDICION or rc["arquitectura"] != a or rc["semilla"] != s or rc["fold"] != k:
                        raise GuardError(f"{rid}: el run_config no corresponde a C/{a}/s{s}/f{k}")
                    if rc["sha256_bytes_archivo_particion"] != particion.sha256_bytes_archivo:
                        raise GuardError(f"{rid}: partición distinta de la vigente")
                    if G.clave_comparabilidad(rc) != clave_a:
                        raise GuardError(f"{rid}: no comparte con A la partición, la receta numérica, la referencia de pesos o las épocas máximas")
                    pr = json.loads((d / "procedencia_g3b.json").read_text(encoding="utf-8")) if (d / "procedencia_g3b.json").is_file() else None
                    sello = json.loads((d / "sello_g3b.json").read_text(encoding="utf-8")) if (d / "sello_g3b.json").is_file() else None
                    if pr is None or sello is None:
                        raise GuardError(f"{rid}: falta procedencia_g3b.json o sello_g3b.json")
                    if pr["condicion"] != AC.CONDICION or pr["huella_config_efectiva"] != huella or pr["fold"] != k:
                        raise GuardError(f"{rid}: la procedencia no corresponde a la configuración efectiva vigente de C")
                    if sello["sha256_bytes_run_config"] != G.sha256_archivo(d / "run_config.json"):
                        raise GuardError(f"{rid}: el sello de G3b no coincide con el run_config.json")
                    manifiestos.add(pr["sha256_bytes_manifiesto_recortes"])
                    comparab.add((sello.get("comparabilidad_con_A") or {}).get("estado"))
                    commits.setdefault(raiz.parent.name, set()).add(rc["git_commit_head"])
                    n += 1
                    no_validos += otros
    if len(manifiestos) != 1 or manifiestos != {sha_manifiesto_b}:
        raise GuardError("las 45 ejecuciones de C no usan el mismo manifiesto de recortes que las de B-híbrida")
    if comparab != {"ok"}:
        raise GuardError(f"comparabilidad con A registrada en los sellos de C: {sorted(map(str, comparab))} (se esperaba solo 'ok')")
    esperado = len(archs) * len(AC.SEMILLAS_TODAS) * len(folds)
    if n != esperado:
        raise GuardError(f"se esperaban {esperado} ejecuciones válidas de C y hay {n}")
    return {"validas_C": n, "intentos_no_validos_conservados_C": no_validos, "commits_C": {k: sorted(v) for k, v in sorted(commits.items())},
            "raices_C": {"original": raiz_orig.relative_to(root).as_posix(), "nueva": raiz_nueva.relative_to(root).as_posix()}}


def verificar_135(root, config, config_g2, particion) -> dict:
    ab = verificar_corridas(root, config, config_g2, particion)                        # 45 A + 45 B (D-079)
    c = verificar_c(root, config, config_g2, particion, ab["sha256_manifiesto_recortes"])
    validas = {**ab["validas"], "C": c["validas_C"]}
    esperado = len(config["diseno"]["arquitecturas"]) * len(AC.SEMILLAS_TODAS) * len(config["diseno"]["folds"])
    if validas != {"A": esperado, "B_hibrida": esperado, "C": esperado}:
        raise GuardError(f"recuentos inesperados de ejecuciones válidas: {validas}")
    return {"validas": validas, "total": sum(validas.values()), **{k: v for k, v in ab.items() if k not in ("validas", "total")}, **c}


def main(argv=None, *, root=None) -> int:
    root = Path(root or RAIZ_REPO).resolve()
    try:
        config = G.cargar_config_g3b(root / G.CONFIG_REL)
        config_g2 = cargar_config_g2(root / config["referencia_g2"]["config"])
        res = verificar_135(root, config, config_g2, cargar_particion(root, config_g2))
        print(json.dumps({"ok": True, **res}, ensure_ascii=False, indent=1))
        return 0
    except GuardError as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
