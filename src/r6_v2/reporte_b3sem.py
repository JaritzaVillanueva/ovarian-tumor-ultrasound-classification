"""Reporte COMPLEMENTARIO de B-híbrida con las semillas 42, 43 y 44 frente a A (D-079). Salida nueva: `reporte_condiciones_b3sem_v1/`.

Reutiliza las funciones existentes de `src.r5_v2.g3b_reporte_condiciones` (carga de A, comparabilidad, bootstrap agrupado con los índices `b` de G2,
contrastes emparejados, tablas T-B1/T-B2, figura) y solo añade lo que el reporte oficial no hace: leer B-híbrida desde DOS raíces (la original,
semilla 42, y la de la ampliación, semillas 43 y 44) y etiquetar el origen en T-B4. El reporte oficial (`reporte_condiciones/`) NO se toca ni se regenera.
Solo se genera si no falta ninguna de las 45 corridas de B-híbrida (nunca métricas parciales). C no participa. Sin texto interpretativo.

CLI: python -B -X pycache_prefix=<dir> -m src.r6_v2.reporte_b3sem --autorizacion CONFIRMADO:D-079 [--sin-figuras]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.r4_v2 import agregacion as AG
from src.r4_v2 import bootstrap as BS
from src.r4_v2.common import RAIZ_REPO, GuardError, directorio_nuevo, escribir_json_nuevo, exigir_salida_segura
from src.r4_v2.common import cargar_config as cargar_config_g2
from src.r4_v2.particion import Particion, cargar_particion
from src.r5_v2 import g3b_comun as G
from src.r5_v2 import g3b_reporte_condiciones as RP
from src.r5_v2.comun import cargar_config_g3a, comparar_instantaneas

from . import ampliacion_b3sem as A

COLUMNAS_TB4 = RP.COLUMNAS_TB4 + ["origen"]


def cargar_b_dos_raices(root, config, config_g2, particion: Particion, archs):
    """Corridas de B-híbrida de las semillas 42 (raíz original) y 43-44 (raíz de la ampliación), con la misma validación que `cargar_condicion`."""
    cfg_amp = A.config_ampliada(config)
    huella = G.huella_config_efectiva(config, A.CONDICION)
    corridas, manifiestos = {}, set()
    for cfg_i, sems in ((config, A.SEMILLAS_ORIGINALES), (cfg_amp, A.SEMILLAS_NUEVAS)):
        g2d = G.config_g2_derivada(config_g2, config, A.CONDICION, archs, sems)
        raiz = G.raiz_condicion(root, cfg_i, A.CONDICION, "completa")
        plan = G.plan_de_corridas(g2d)
        faltan = [p["id"] for p in plan if G.corrida_completada(raiz / p["id"]) is None]
        if faltan:
            raise GuardError(f"faltan {len(faltan)} de {len(plan)} corridas de {A.CONDICION} en {raiz.as_posix()} (p. ej. {faltan[:3]}): no se generan métricas parciales")
        parciales = AG.cargar_corridas(raiz, g2d, particion)                                      # K7 + comparabilidad interna de cada raíz
        for (a, s, k), (d, rc) in parciales.items():
            pr_path = Path(d) / "procedencia_g3b.json"
            if rc.get("condicion") != A.CONDICION or not pr_path.is_file():
                raise GuardError(f"{rc.get('id_corrida')}: no es una corrida de {A.CONDICION} con procedencia_g3b.json")
            pr = json.loads(pr_path.read_text(encoding="utf-8"))
            if pr["condicion"] != A.CONDICION or pr["huella_config_efectiva"] != huella or pr["fold"] != k:
                raise GuardError(f"{rc['id_corrida']}: la procedencia no corresponde a la configuración efectiva vigente")
            manifiestos.add(pr["sha256_bytes_manifiesto_recortes"])
        corridas.update(parciales)
    if len(manifiestos) != 1:
        raise GuardError("las corridas de B-híbrida (semillas 42, 43 y 44) usan más de un manifiesto de recortes")
    g2d_todas = G.config_g2_derivada(config_g2, config, A.CONDICION, archs, list(A.SEMILLAS_TODAS))
    return AG.ensamblar_oof(corridas, particion, g2d_todas), corridas


def tabla_tb4_dos_raices(root, config) -> list:
    filas = []
    for etiqueta, cfg_i in (("original (semilla 42)", config), ("ampliación D-079 (semillas 43 y 44)", A.config_ampliada(config))):
        for f in RP.tabla_tb4(root, cfg_i, [A.CONDICION]):
            filas.append({**f, "origen": etiqueta})
    return filas


def generar_reporte(root, config, config_g2, config_g3a, particion: Particion, *, verificar, salida=None, n_remuestreos=None, con_figuras=True, autorizacion=None) -> dict:
    A.exigir_autorizacion(autorizacion)
    root = Path(root).resolve()
    inicio = G.exigir_integridad(verificar())
    salida = Path(salida) if salida else exigir_salida_segura(root, Path(root) / A.REPORTE_REL, A.RAIZ_AMPLIACION.strip("/"))
    if salida.exists():
        raise GuardError(f"K5: el directorio del reporte ya existe y no se sobrescribe: {salida}")
    archs = list(config["diseno"]["arquitecturas"])
    oof_b, corridas_b = cargar_b_dos_raices(root, config, config_g2, particion, archs)             # 1) que no falte ninguna corrida
    oof_a, corridas_a = RP.cargar_A(root, config_g2, particion)
    RP.exigir_comparables(corridas_a, corridas_b, A.CONDICION)
    oofs = {"A": oof_a, A.CONDICION: oof_b}
    semillas_c = {A.CONDICION: list(A.SEMILLAS_TODAS)}
    sg2 = config_g2["diseno"]["semillas"]
    if set(sg2) != set(A.SEMILLAS_TODAS):
        raise GuardError(f"las semillas de G2 {sg2} difieren de las de la ampliación {list(A.SEMILLAS_TODAS)}")
    gpi, clase, nombres = BS.indexar_grupos(oof_a.group_ids, oof_a.y)
    cfg_b = config_g2["bootstrap"]
    n_b = int(n_remuestreos or cfg_b["n_remuestreos"])
    conteos = {s: BS.generar_conteos(clase, n_b, s, estratificado=True) for s in (cfg_b["semilla"], cfg_b["semilla_de_comprobacion"])}
    indices = RP.verificar_indices_g2(root, config, config_g2, conteos, nombres) if n_remuestreos is None else \
        [{"estado": "no verificado: n_remuestreos reducido (solo pruebas)"}]
    res = RP.analizar_condiciones(oofs, semillas_c, archs, sg2, conteos[cfg_b["semilla"]], gpi, nivel=cfg_b["intervalo"]["nivel"])
    salida = directorio_nuevo(salida)                                                               # K5: solo tras validar y calcular
    RP.escribir_tabla(salida / "T-B1_ap_por_condicion_arquitectura.csv", RP.tabla_tb1(res, sg2, float(oof_a.y.mean())), RP.COLUMNAS_TB1)
    t1s = RP.tabla_tb1_por_semilla(oofs, semillas_c, archs, sg2)
    RP.escribir_tabla(salida / "T-B1_por_semilla.csv", t1s, list(t1s[0]))
    RP.escribir_tabla(salida / "T-B2_delta_ap.csv", RP.tabla_tb2(res, sg2), RP.COLUMNAS_TB2)
    RP.escribir_tabla(salida / "T-B4_trazabilidad.csv", tabla_tb4_dos_raices(root, config), COLUMNAS_TB4)
    for s, c in conteos.items():
        BS.guardar_indices(salida / f"indices_b_estratificado_s{s}.npz", c, semilla=s, estratificado=True, nombres_de_grupo=nombres)
    figura, nota_fig = None, None
    if con_figuras:
        try:
            figura = RP.figura_delta(salida, res, archs, sg2)
        except GuardError as exc:
            nota_fig = str(exc)
    fin = verificar()
    dif = comparar_instantaneas(inicio, fin)
    escribir_json_nuevo(salida / "bootstrap_resumen.json", json.loads(json.dumps({k: v for k, v in res.items()},
                        default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))))
    oficial = Path(root) / G.raiz_reporte(root, config).relative_to(Path(root)) / "reporte_condiciones_metadatos.json"
    meta = {"tipo": "reporte complementario (no reemplaza el reporte oficial de G3b)", "decision": A.DECISION, "leyenda": A.LEYENDA, "protocolo_base": G.PROTOCOLO_ID,
            "git_commit_head": inicio["git_commit_head"], "rama": inicio["rama"], "condiciones": [A.CONDICION], "arquitecturas": archs,
            "semillas": semillas_c, "n_remuestreos": n_b, "indices_b_verificacion": indices, "numpy_version": np.__version__,
            "raices": {"original_semilla_42": G.raiz_condicion(root, config, A.CONDICION, "completa").relative_to(Path(root)).as_posix(),
                       "ampliacion_semillas_43_44": G.raiz_condicion(root, A.config_ampliada(config), A.CONDICION, "completa").relative_to(Path(root)).as_posix()},
            "commits_corridas_b": sorted({rc["git_commit_head"] for _, rc in corridas_b.values()}),
            "commits_corridas_A": sorted({rc["git_commit_head"] for _, rc in corridas_a.values()}),
            "sha256_bytes_archivo_particion": particion.sha256_bytes_archivo,
            "reporte_oficial_conservado": {"ruta": oficial.relative_to(Path(root)).as_posix(), "existe": oficial.is_file(),
                                           "sha256_bytes_metadatos": G.sha256_archivo(oficial) if oficial.is_file() else None},
            "figura": figura, "nota_figura": nota_fig, "diferencias_inicio_fin": dif, "invalida_integridad": bool(dif) or bool(fin["bloqueos"]),
            "reporte_aceptado": not (bool(dif) or bool(fin["bloqueos"])),
            "sha256_bytes_archivo": {p.name: G.sha256_archivo(p) for p in sorted(salida.iterdir()) if p.suffix in (".csv", ".json", ".npz", ".png")}}
    escribir_json_nuevo(salida / "reporte_b3sem_metadatos.json", meta)
    return {**meta, "resultados": res}


def main(argv=None, *, root=None, verificar=None) -> int:
    ap = argparse.ArgumentParser(description="Reporte complementario de B-híbrida (semillas 42, 43, 44) frente a A (D-079; solo desarrollo)")
    ap.add_argument("--autorizacion", required=True, help=f"exactamente {A.AUTORIZACION}")
    ap.add_argument("--sin-figuras", action="store_true")
    args = ap.parse_args(argv)
    root = Path(root or RAIZ_REPO).resolve()
    try:
        config = G.cargar_config_g3b(root / G.CONFIG_REL)
        config_g2 = cargar_config_g2(root / config["referencia_g2"]["config"])
        config_g3a = cargar_config_g3a(root / config["referencia_g3a"]["config"])
        G.comprobar_coherencia(config, config_g2, config_g3a)
        verificar = verificar or (lambda: G.verificar_integridad_g3b(root, config))
        meta = generar_reporte(root, config, config_g2, config_g3a, cargar_particion(root, config_g2), verificar=verificar,
                               con_figuras=not args.sin_figuras, autorizacion=args.autorizacion)
        print(json.dumps({"reporte_aceptado": meta["reporte_aceptado"], "figura": meta["figura"], "nota_figura": meta["nota_figura"]}, ensure_ascii=False))
        if meta["invalida_integridad"]:
            print("REPORTE NO ACEPTADO: la integridad final difiere de la inicial o tiene bloqueos; no debe usarse.", file=sys.stderr)
            return 4
        return 0
    except GuardError as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
