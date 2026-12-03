"""Punto de entrada N1-N4 (solo lectura de desarrollo). Ejemplo (Falcon, raíz del repositorio):

    python -B -m src.experimental_post_informe.ejecutar --modo todo --id-ejecucion n1n4_v1 --autorizacion CONFIRMADO:POST-INFORME-N1-N4

Escribe únicamente bajo results/experimental_post_informe/<id>/ (directorios nuevos; nunca sobrescribe). No entrena, no hace
inferencia, no abre imágenes ni checkpoints ni el test.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.r4_v2.common import GuardError, escribir_csv_nuevo, escribir_json_nuevo, exigir_ruta_no_prohibida, sha256_archivo

from . import comun as C
from . import n2_ensambles, n3_complementariedad, n4_trayectorias

RAIZ = Path(__file__).resolve().parents[2]


def _fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else repr(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def escribir_tabla(path, filas):
    if not filas:
        escribir_csv_nuevo(path, [], ["vacio"])
        return
    cols = list(dict.fromkeys(k for f in filas for k in f))
    escribir_csv_nuevo(path, [{k: _fmt(f.get(k, "")) for k in cols} for f in filas], cols)


def _saneado(o):
    if isinstance(o, dict):
        return {str(k): _saneado(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_saneado(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _git(*args):
    try:
        return subprocess.run(["git", "-C", str(RAIZ), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:                                                            # noqa: BLE001
        return None


def ejecutar(raiz, cfg, *, modo, id_ejecucion, raiz_completa=None, particion=None, n_remuestreos=None, argv=None):
    raiz = Path(raiz)
    raiz_completa = Path(raiz_completa or raiz / cfg["raiz_completa"])
    particion = Path(particion or raiz / cfg["particion"]["ruta"])
    for p in (raiz_completa, particion):
        try:
            exigir_ruta_no_prohibida(p.relative_to(raiz))
        except ValueError:
            exigir_ruta_no_prohibida(p.name)
    nb = int(n_remuestreos or cfg["bootstrap"]["n_remuestreos"])
    sem = int(cfg["bootstrap"]["semilla"])
    base = raiz / C.PREFIJO_SALIDA / id_ejecucion
    part = C.cargar_particion(particion, sha256_esperado=cfg["particion"]["sha256_bytes_archivo"], esperado=cfg["particion"]["esperado"], raiz=raiz)
    datos = C.cargar_datos(raiz_completa, part)
    modos = ("n1", "n2", "n3", "n4") if modo == "todo" else (modo,)
    salidas = {}
    for m in modos:
        if m == "n1":
            d = C.preparar_salida(raiz, base / "n1_integridad")
            escribir_tabla(d / "verificaciones.csv", datos.filas_n1)
            fallos = [f for f in datos.filas_n1 if not f["ok"]]
            escribir_json_nuevo(d / "resumen_n1.json", {"ok": datos.ok, "n_verificaciones": len(datos.filas_n1), "fallos_bloqueantes": sum(1 for f in fallos if f["bloqueante"]),
                                                       "advertencias": sum(1 for f in fallos if not f["bloqueante"]), "corridas_cargadas": len(datos.corridas),
                                                       "sha256_particion": part.sha256, "leyenda": C.LEYENDA})
            salidas["n1"] = str(d)
            if not datos.ok and len(modos) > 1:
                raise GuardError("N1 bloqueante: no se ejecutan N2-N4 (ver verificaciones.csv)")
            continue
        C.exigir_datos(datos)
        y, ids, fold, group = part.y, part.ids, part.fold, part.group
        if m == "n2":
            r = n2_ensambles.ejecutar(datos.prob, y, fold, group, n_remuestreos=nb, semilla=sem, nivel=cfg["bootstrap"]["nivel"],
                                      familia_multiplicidad=cfg["n2"]["familia_multiplicidad"])
            d = C.preparar_salida(raiz, base / "n2_ensambles")
            for k in ("sistemas", "por_fold", "contrastes", "verificacion_r4_03"):
                escribir_tabla(d / f"{k}.csv", r[k])
            escribir_json_nuevo(d / "meta.json", _saneado(r["meta"]))
        elif m == "n3":
            r = n3_complementariedad.ejecutar(datos.prob, y, ids, fold)
            d = C.preparar_salida(raiz, base / "n3_complementariedad")
            for k, v in r.items():
                escribir_tabla(d / f"{k}.csv", v)
        else:
            r = n4_trayectorias.ejecutar(datos, n_remuestreos=nb, semilla=sem, nivel=cfg["bootstrap"]["nivel"])
            d = C.preparar_salida(raiz, base / "n4_trayectorias")
            for k, v in r.items():
                if k == "meta":
                    escribir_json_nuevo(d / "meta.json", _saneado(v))
                else:
                    escribir_tabla(d / f"{k}.csv", v)
        salidas[m] = str(d)
    # trazabilidad (archivo nuevo en la carpeta de la ejecución)
    entradas = {}
    for c in sorted(datos.corridas.values(), key=lambda c: c.clave):
        for n in ("run_config.json", "historial.json", "probabilidades_por_epoca.csv", "predicciones_oof.csv"):
            entradas[f"{c.dir.parent.name}/{c.dir.name}/{n}"] = sha256_archivo(c.dir / n)
    sufijo = "_".join(modos)
    escribir_json_nuevo(base / f"trazabilidad_{sufijo}.json", _saneado({
        "estudio": C.ESTUDIO_ID, "leyenda": C.LEYENDA, "fecha_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "modos": list(modos), "argumentos": argv, "git_head": _git("rev-parse", "HEAD"), "rama": _git("branch", "--show-current"),
        "git_estado_rastreado": _git("status", "--porcelain", "--untracked-files=no"),
        "entorno": {"python": sys.version.split()[0], "numpy": np.__version__, "plataforma": platform.platform()},
        "sha256_config": sha256_archivo(RAIZ / C.CONFIG_REL) if (RAIZ / C.CONFIG_REL).is_file() else None,
        "sha256_particion": part.sha256, "n_remuestreos": nb, "semilla_bootstrap": sem, "salidas": salidas, "sha256_entradas": entradas,
        "acceso_test": "ninguno", "entrenamiento_o_inferencia": "ninguno"}))
    return salidas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", choices=("n1", "n2", "n3", "n4", "todo"), required=True)
    ap.add_argument("--id-ejecucion", required=True, help="carpeta nueva bajo results/experimental_post_informe/")
    ap.add_argument("--autorizacion", required=True, help=f"debe ser {C.AUTORIZACION}")
    ap.add_argument("--config", default=str(RAIZ / C.CONFIG_REL))
    ap.add_argument("--raiz-completa")
    ap.add_argument("--particion")
    ap.add_argument("--n-remuestreos", type=int, help="solo para pruebas; por defecto el de la configuración (10000)")
    a = ap.parse_args(argv)
    if a.autorizacion != C.AUTORIZACION:
        print("Falta la autorización explícita de la autora.", file=sys.stderr)
        return 2
    try:
        s = ejecutar(RAIZ, C.cargar_config(a.config), modo=a.modo, id_ejecucion=a.id_ejecucion, raiz_completa=a.raiz_completa,
                     particion=a.particion, n_remuestreos=a.n_remuestreos, argv=sys.argv[1:] if argv is None else argv)
    except GuardError as e:
        print(f"DETENIDO: {e}", file=sys.stderr)
        return 3
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
