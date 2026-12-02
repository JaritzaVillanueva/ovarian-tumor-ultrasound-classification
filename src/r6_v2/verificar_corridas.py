"""Verificación de solo lectura de las 90 ejecuciones válidas de R6 ampliado: 45 de A (R4) y 45 de B-híbrida (15 originales con la semilla 42 + 30 de D-079).

Regla de validez (la del protocolo; nunca por número o fecha de intento): por (arquitectura, semilla, pliegue) existe UN ÚNICO intento con
estado = completada, modo = completa e invalida_integridad = False. Comprueba además: misma partición y receta numérica que A, procedencia de G3b
coherente (mismo manifiesto de recortes y misma configuración efectiva en las 45 de B), sello de G3b, comparabilidad con A y que las carpetas de
`completa/` contengan exactamente lo esperado (la original solo la semilla 42; la nueva solo 43 y 44). No escribe nada ni abre el conjunto de prueba.

CLI: python -B -X pycache_prefix=<dir> -m src.r6_v2.verificar_corridas
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.r4_v2.common import RAIZ_REPO, GuardError
from src.r4_v2.common import cargar_config as cargar_config_g2
from src.r4_v2.particion import cargar_particion
from src.r5_v2 import g3b_comun as G

from . import ampliacion_b3sem as A


def _rc(d) -> dict:
    return json.loads((Path(d) / "run_config.json").read_text(encoding="utf-8"))


def _unico_valido(raiz, rid) -> tuple:
    """(directorio del intento válido, run_config, nº de intentos no válidos). Falla si no hay exactamente un intento válido."""
    base = Path(raiz) / rid
    intentos = sorted(base.glob("intento_*")) if base.is_dir() else []
    validos, otros = [], 0
    for d in intentos:
        rcp = d / "run_config.json"
        rc = json.loads(rcp.read_text(encoding="utf-8")) if rcp.is_file() else None
        if rc and rc.get("estado") == "completada" and rc.get("modo") == "completa" and not rc.get("invalida_integridad"):
            validos.append((d, rc))
        else:
            otros += 1
    if len(validos) != 1:
        raise GuardError(f"{rid} ({Path(raiz).parent.name}): {len(validos)} intentos válidos (se esperaba 1) entre {len(intentos)}")
    return validos[0][0], validos[0][1], otros


def verificar_corridas(root, config, config_g2, particion) -> dict:
    root = Path(root).resolve()
    archs, folds = list(config["diseno"]["arquitecturas"]), list(config["diseno"]["folds"])
    raiz_a = root / config_g2["diseno"]["raiz_resultados"].strip("/") / "completa"
    raiz_orig = G.raiz_condicion(root, config, A.CONDICION, "completa")
    raiz_nueva = G.raiz_condicion(root, A.config_ampliada(config), A.CONDICION, "completa")
    huella = G.huella_config_efectiva(config, A.CONDICION)
    esperadas = {"B original": (raiz_orig, A.SEMILLAS_ORIGINALES), "B nueva": (raiz_nueva, A.SEMILLAS_NUEVAS)}
    for nombre, (raiz, sems) in esperadas.items():                                         # carpetas con exactamente lo esperado
        ids = {f"{a}__s{s}__f{k}" for a in archs for s in sems for k in folds}
        presentes = {p.name for p in raiz.iterdir() if p.is_dir()} if raiz.is_dir() else set()
        if presentes != ids:
            raise GuardError(f"{nombre}: la carpeta {raiz.as_posix()} debe contener exactamente {len(ids)} corridas (faltan {sorted(ids - presentes)[:3]}; sobran {sorted(presentes - ids)[:3]})")
    conteo, no_validos, claves, commits, manifiestos, comparab = {}, {}, set(), {}, set(), set()
    plan = [("A", raiz_a, s) for s in A.SEMILLAS_TODAS] + [("B_hibrida", raiz_orig, 42)] + [("B_hibrida", raiz_nueva, s) for s in A.SEMILLAS_NUEVAS]
    for cond, raiz, s in plan:
        for a in archs:
            for k in folds:
                rid = f"{a}__s{s}__f{k}"
                d, rc, otros = _unico_valido(raiz, rid)
                if rc["condicion"] != cond or rc["arquitectura"] != a or rc["semilla"] != s or rc["fold"] != k:
                    raise GuardError(f"{rid}: el run_config no corresponde a {cond}/{a}/s{s}/f{k}")
                if rc["sha256_bytes_archivo_particion"] != particion.sha256_bytes_archivo:
                    raise GuardError(f"{rid}: partición distinta de la vigente")
                claves.add(G.clave_comparabilidad(rc))
                conteo[cond] = conteo.get(cond, 0) + 1
                no_validos[cond] = no_validos.get(cond, 0) + otros
                commits.setdefault(f"{cond} {raiz.parent.parent.name if cond != 'A' else 'R4'}", set()).add(rc["git_commit_head"])
                if cond == "A":
                    continue
                pr = json.loads((d / "procedencia_g3b.json").read_text(encoding="utf-8")) if (d / "procedencia_g3b.json").is_file() else None
                sello = json.loads((d / "sello_g3b.json").read_text(encoding="utf-8")) if (d / "sello_g3b.json").is_file() else None
                if pr is None or sello is None:
                    raise GuardError(f"{rid}: falta procedencia_g3b.json o sello_g3b.json")
                if pr["condicion"] != cond or pr["huella_config_efectiva"] != huella or pr["fold"] != k:
                    raise GuardError(f"{rid}: la procedencia no corresponde a la configuración efectiva vigente de B-híbrida")
                if sello["sha256_bytes_run_config"] != G.sha256_archivo(d / "run_config.json"):
                    raise GuardError(f"{rid}: el sello de G3b no coincide con el run_config.json")
                manifiestos.add(pr["sha256_bytes_manifiesto_recortes"])
                comparab.add((sello.get("comparabilidad_con_A") or {}).get("estado"))
    if len(claves) != 1:
        raise GuardError("las 90 ejecuciones no comparten partición, receta numérica, referencia de pesos y épocas máximas (clave de comparabilidad)")
    if len(manifiestos) != 1:
        raise GuardError("las 45 ejecuciones de B-híbrida usan más de un manifiesto de recortes")
    if comparab != {"ok"}:
        raise GuardError(f"comparabilidad con A registrada en los sellos: {sorted(map(str, comparab))} (se esperaba solo 'ok')")
    n_esperado = len(archs) * len(A.SEMILLAS_TODAS) * len(folds)                              # 45 con las tres arquitecturas, tres semillas y cinco pliegues
    if conteo != {"A": n_esperado, "B_hibrida": n_esperado}:
        raise GuardError(f"recuentos inesperados de ejecuciones válidas: {conteo} (se esperaban {n_esperado} de A y {n_esperado} de B_hibrida)")
    return {"validas": conteo, "total": sum(conteo.values()), "intentos_no_validos_conservados": no_validos,
            "commits_por_grupo": {k: sorted(v) for k, v in sorted(commits.items())}, "sha256_manifiesto_recortes": next(iter(manifiestos)),
            "huella_config_efectiva_b": huella, "raices": {"A": raiz_a.relative_to(root).as_posix(), "B_original": raiz_orig.relative_to(root).as_posix(),
                                                         "B_nueva": raiz_nueva.relative_to(root).as_posix()}}


def main(argv=None, *, root=None) -> int:
    root = Path(root or RAIZ_REPO).resolve()
    try:
        config = G.cargar_config_g3b(root / G.CONFIG_REL)
        config_g2 = cargar_config_g2(root / config["referencia_g2"]["config"])
        res = verificar_corridas(root, config, config_g2, cargar_particion(root, config_g2))
        print(json.dumps({"ok": True, **res}, ensure_ascii=False, indent=1))
        return 0
    except GuardError as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
