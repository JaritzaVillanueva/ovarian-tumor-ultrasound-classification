"""Punto de entrada de E0–E2. Modos: declarar | verificar | planificar | humo | completa | cerrar-interrumpida | analizar.

Lectura/escritura solo bajo results/experimental_post_informe/e0_e2_v1/. Sin test; sin reintentos automáticos; se detiene ante el primer fallo.
Los modos que entrenan exigen --autorizacion CONFIRMADO:D-NNN, congelamiento verificable (SHA-256 + árbol Git limpio) y libro mayor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.experimental_post_informe import comun as C
from src.experimental_post_informe.ejecutar import escribir_tabla, _saneado
from src.r4_v2.common import GuardError, directorio_nuevo, escribir_json_nuevo

from . import analisis_e as A
from . import entrenador as T
from . import integridad as I
from . import libro_mayor as L
from . import particion_interna as P
from . import receta as R
from .muestreador import MuestreadorBalanceado

RAIZ = Path(__file__).resolve().parents[3]
SALIDA_REL = "results/experimental_post_informe/e0_e2_v1"


def cargar_config(root):
    return json.loads((Path(root) / I.CONFIG_REL).read_text(encoding="utf-8"))


def cargar_particion(root, cfg):
    part = C.cargar_particion(Path(root) / cfg["particion"]["ruta"], sha256_esperado=cfg["particion"]["sha256_bytes_archivo"],
                              esperado={"n_filas": 820, "n_negativas": 782, "n_positivas": 38, "minimo_positivas_por_fold": 4}, raiz=root)
    if part.problemas:
        raise GuardError(f"partición inválida: {part.problemas}")
    return part


def contexto(root, cfg, part, *, nombre, semilla, fold, dir_c, humo=False, **extra):
    div = P.dividir(part.fold, part.y, part.group, fold)
    rc = cfg["receta_comun"]
    y_tr = part.y[div.train]
    pesos = tuple(cfg["E2"]["pesos_clase"][k] for k in ("w0", "w1")) if nombre == "E2" else R.pesos_e0(y_tr)
    filas = lambda idx: [part.filas[i] for i in idx]
    huellas = None
    if nombre == "E2":
        m = cfg["E2"]["muestreador"]
        mu = MuestreadorBalanceado([n for n, i in enumerate(div.train) if part.y[i] == 1], [n for n, i in enumerate(div.train) if part.y[i] == 0], semilla,
                                   m["positivas_por_lote"], m["negativas_por_lote"], m["lotes_por_epoca"])
        huellas = {str(e): mu.huella(e) for e in range(1, (2 if humo else rc["epocas_max"]) + 1)}
    return {"root": str(root), "config": cfg, "nombre": nombre, "semilla": semilla, "fold": fold, "fold_interno": div.j, "dir": str(dir_c),
            "id": L.ID_HUMO if humo else L.id_intento(nombre, semilla, fold), "epocas_max": 2 if humo else rc["epocas_max"], "pasos_por_epoca": rc["pasos_por_epoca"],
            "filas_train": filas(div.train), "filas_val": filas(div.val), "filas_ext": filas(div.ext), "ids_val": [part.ids[i] for i in div.val],
            "ids_ext": [part.ids[i] for i in div.ext], "y_ext": part.y[div.ext], "pesos": pesos, "n_train": len(div.train), "pos_train": int(y_tr.sum()),
            "huellas_muestreo": huellas, **extra}


class FaseDetenida(RuntimeError):
    pass


def ejecutar_fase(root, cfg, part, libro, *, fase, config_nombre, fabrica_backend, autorizacion):
    """Ejecuta los intentos pendientes de la fase en orden fijo; se detiene en el primer fallo (sin reintento)."""
    plan = [p for p in L.planificados() if p["fase"] == fase and (fase == "humo" or p["config"] == config_nombre)]
    est = libro.estado()
    if any(e == "iniciada" for e in est.values()):
        raise GuardError("hay un intento iniciado sin cierre; use cerrar-interrumpida (consume su intento) antes de continuar")
    if fase == "completa" and est[L.ID_HUMO] != "completada":
        raise GuardError("la prueba de humo debe completarse antes de las corridas completas")
    if any(est[p["id"]] == "fallida" for p in plan):
        raise GuardError("hay un intento fallido en esta fase: la reposición requiere decisión y entrada de la autora")
    base = Path(root) / SALIDA_REL / ("humo" if fase == "humo" else "completa")
    hechas = []
    for p in plan:
        if est[p["id"]] == "completada":
            continue
        dir_c = base / p["id"]
        libro.iniciar(p["id"], autorizacion=autorizacion)
        try:
            directorio_nuevo(dir_c)
            ctx = contexto(root, cfg, part, nombre=p["config"], semilla=p["semilla"], fold=p["fold"], dir_c=dir_c, humo=(fase == "humo"))
            res = T.ejecutar_corrida(ctx, fabrica_backend(ctx))
        except BaseException as exc:                                               # noqa: BLE001 (se registra y se detiene)
            libro.cerrar(p["id"], "fallida", motivo=f"{type(exc).__name__}: {exc}"[:500])
            raise FaseDetenida(f"{p['id']} falló y la fase se detiene: {type(exc).__name__}: {exc}") from exc
        libro.cerrar(p["id"], "completada", epoca_elegida=res["epoca_elegida"], segundos_entrenamiento=res["segundos_entrenamiento"],
                     sha256_predicciones_externas=res["sha256_predicciones_externas"])
        hechas.append(p["id"])
    return hechas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", required=True, choices=("declarar", "verificar", "planificar", "humo", "completa", "cerrar-interrumpida", "analizar"))
    ap.add_argument("--config", choices=("E0", "E1", "E2"))
    ap.add_argument("--id")
    ap.add_argument("--id-analisis", default="analisis_v1")
    ap.add_argument("--autorizacion")
    ap.add_argument("--salida", help="solo `declarar`: archivo nuevo (p. ej. configs/experimental_post_informe/congelamiento_e0_e2_v1.json)")
    a = ap.parse_args(argv)
    root = RAIZ
    try:
        cfg = cargar_config(root)
        if a.modo == "declarar":
            dec = I.declarar(root)
            if a.salida:
                destino = Path(root) / a.salida
                escribir_json_nuevo(destino, dec)
                print(f"declaración escrita en {destino}")
            else:
                print(json.dumps(dec, indent=2, sort_keys=True))
            return 0
        libro = L.LibroMayor(Path(root) / cfg["libro_mayor"])
        if a.modo == "verificar":
            cong = I.verificar_congelamiento(root)
            part = cargar_particion(root, cfg)
            from src.experimental_post_informe.entrenamiento import particion_interna as PI
            out = {"congelamiento": cong, "particion_sha256": part.sha256, "division": PI.resumen(part.fold, part.y, part.group),
                   "libro_mayor": libro.resumen() if libro.path.is_file() else "no creado"}
            print(json.dumps(out, indent=2))
            return 0
        aut = I.exigir_autorizacion(a.autorizacion)
        cong = I.verificar_congelamiento(root)
        part = cargar_particion(root, cfg)
        if a.modo == "planificar":
            libro.crear()
            print("libro mayor creado con 46 intentos planificados:", libro.resumen())
            return 0
        if a.modo == "cerrar-interrumpida":
            libro.cerrar(a.id, "fallida", motivo="interrumpida; cierre manual por la autora", autorizacion=aut)
            print("intento cerrado como fallido (consume su intento):", a.id)
            return 0
        if a.modo in ("humo", "completa"):
            if a.modo == "completa" and not a.config:
                raise GuardError("--config es obligatorio en el modo completa")
            hechas = ejecutar_fase(root, cfg, part, libro, fase=a.modo, config_nombre=a.config or "E2", fabrica_backend=lambda ctx: T.BackendTorch(ctx), autorizacion=aut)
            print(json.dumps({"fase": a.modo, "config": a.config, "completadas_ahora": hechas, "libro": libro.resumen()}, indent=2))
            return 0
        if a.modo == "analizar":
            est = libro.estado()
            pend = [i for i, e in est.items() if i != L.ID_HUMO and e != "completada"]
            if pend:
                raise GuardError(f"no se analiza: {len(pend)} intentos sin completar (p. ej. {pend[:3]})")
            base = Path(root) / SALIDA_REL / "completa"
            oof, costos = {}, []
            for c in A.CONFIGS:
                oof[c], cs = A.cargar_oof(base, part.ids, part.y, part.fold, c)
                costos += cs
            r = A.evaluar(oof, part.y, part.fold, part.group, costos, n_remuestreos=cfg["analisis"]["bootstrap"]["n_remuestreos"], semilla=cfg["analisis"]["bootstrap"]["semilla"])
            d = directorio_nuevo(Path(root) / SALIDA_REL / "analisis" / a.id_analisis)
            for k, v in r.items():
                if k == "meta":
                    escribir_json_nuevo(d / "meta.json", _saneado(v))
                else:
                    escribir_tabla(d / f"{k}.csv", v)
            escribir_json_nuevo(d / "trazabilidad.json", _saneado({"congelamiento": cong, "autorizacion": aut, "sha256_particion": part.sha256, "acceso_test": "ninguno"}))
            print(d)
            return 0
    except (GuardError, FaseDetenida) as e:
        print(f"DETENIDO: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
