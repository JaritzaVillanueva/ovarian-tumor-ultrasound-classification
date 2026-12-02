"""Reporte COMPLEMENTARIO A/B/C con tres semillas por condición (D-081; retrospectivo). Salida nueva: `reporte_condiciones_abc3sem_v1/`.

Mismo procedimiento que el reporte oficial de G3b y que `reporte_b3sem` (D-079), ahora con A, B-híbrida y C, las tres con las semillas 42, 43 y 44:
AP medio y por semilla, ROC-AUC, sensibilidad y especificidad descriptivas (0.5), ΔAP emparejado B−A, C−A y C−B con IC95 por bootstrap agrupado por `group_id`,
estratificado por clase, B = 10 000 y los índices `b` de G2 (verificados contra los `.npz` de G2 si existen), y la identidad C−A = (C−B) + (B−A) con su residuo.
Reutiliza `g3b_reporte_condiciones` sin editarlo; solo lee cada condición desde DOS raíces (original: semilla 42; ampliación: semillas 43 y 44).
Se genera únicamente con las 135 corridas válidas (nunca métricas parciales). C es condición de referencia, no desplegable y no candidata de R6.
No toca el reporte oficial, el de D-079, la selección registrada, la ampliada, R7, R8, R9 ni el sistema congelado. Sin texto interpretativo.

CLI: python -B -X pycache_prefix=<dir> -m src.r6_v2.reporte_abc3sem --autorizacion CONFIRMADO:D-081 [--sin-figuras]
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

from . import ampliacion_b3sem as AB
from . import ampliacion_c3sem as AC
from .verificar_corridas_abc import verificar_135

COLUMNAS_TB4 = RP.COLUMNAS_TB4 + ["origen"]
CONDICIONES = ("B_hibrida", "C")
TOLERANCIA_IDENTIDAD = 1e-12


def _cfg_nueva(config, cond):
    return AB.config_ampliada(config) if cond == "B_hibrida" else AC.config_ampliada_c(config)


def cargar_dos_raices(root, config, config_g2, particion: Particion, archs, cond):
    """Corridas de `cond` de la semilla 42 (raíz original) y de 43-44 (raíz de la ampliación), con la validación de `cargar_condicion`."""
    huella = G.huella_config_efectiva(config, cond)
    corridas, manifiestos = {}, set()
    for cfg_i, sems in ((config, AB.SEMILLAS_ORIGINALES), (_cfg_nueva(config, cond), AB.SEMILLAS_NUEVAS)):
        g2d = G.config_g2_derivada(config_g2, config, cond, archs, sems)
        raiz = G.raiz_condicion(root, cfg_i, cond, "completa")
        plan = G.plan_de_corridas(g2d)
        faltan = [p["id"] for p in plan if G.corrida_completada(raiz / p["id"]) is None]
        if faltan:
            raise GuardError(f"faltan {len(faltan)} de {len(plan)} corridas de {cond} en {raiz.as_posix()} (p. ej. {faltan[:3]}): no se generan métricas parciales")
        parciales = AG.cargar_corridas(raiz, g2d, particion)
        for (a, s, k), (d, rc) in parciales.items():
            pr_path = Path(d) / "procedencia_g3b.json"
            if rc.get("condicion") != cond or not pr_path.is_file():
                raise GuardError(f"{rc.get('id_corrida')}: no es una corrida de {cond} con procedencia_g3b.json")
            pr = json.loads(pr_path.read_text(encoding="utf-8"))
            if pr["condicion"] != cond or pr["huella_config_efectiva"] != huella or pr["fold"] != k:
                raise GuardError(f"{rc['id_corrida']}: la procedencia no corresponde a la configuración efectiva vigente de {cond}")
            manifiestos.add(pr["sha256_bytes_manifiesto_recortes"])
        corridas.update(parciales)
    if len(manifiestos) != 1:
        raise GuardError(f"las corridas de {cond} (semillas 42, 43 y 44) usan más de un manifiesto de recortes")
    g2d_todas = G.config_g2_derivada(config_g2, config, cond, archs, list(AB.SEMILLAS_TODAS))
    return AG.ensamblar_oof(corridas, particion, g2d_todas), corridas


def tabla_tb4_cuatro_raices(root, config) -> list:
    filas = []
    for cond in CONDICIONES:
        for etiqueta, cfg_i in (("original (semilla 42)", config),
                                ("ampliación D-079 (semillas 43 y 44)" if cond == "B_hibrida" else "ampliación D-081 (semillas 43 y 44)", _cfg_nueva(config, cond))):
            for f in RP.tabla_tb4(root, cfg_i, [cond]):
                filas.append({**f, "origen": etiqueta})
    return filas


def generar_reporte(root, config, config_g2, config_g3a, particion: Particion, *, verificar, salida=None, n_remuestreos=None, con_figuras=True,
                    autorizacion=None, verificar_135_corridas=True) -> dict:
    AC.exigir_autorizacion(autorizacion)
    root = Path(root).resolve()
    inicio = G.exigir_integridad(verificar())
    salida = Path(salida) if salida else exigir_salida_segura(root, root / AC.REPORTE_ABC_REL, AC.RAIZ_C.strip("/"))
    if salida.exists():
        raise GuardError(f"K5: el directorio del reporte ya existe y no se sobrescribe: {salida}")
    archs = list(config["diseno"]["arquitecturas"])
    corridas_validas = verificar_135(root, config, config_g2, particion) if verificar_135_corridas else None   # 0) las 135 válidas, o nada
    oofs, corridas = {}, {}
    for cond in CONDICIONES:                                                                                   # 1) que no falte ninguna corrida
        oofs[cond], corridas[cond] = cargar_dos_raices(root, config, config_g2, particion, archs, cond)
    oof_a, corridas_a = RP.cargar_A(root, config_g2, particion)
    for cond in CONDICIONES:
        RP.exigir_comparables(corridas_a, corridas[cond], cond)
    oofs = {"A": oof_a, **oofs}
    semillas_c = {cond: list(AB.SEMILLAS_TODAS) for cond in CONDICIONES}
    sg2 = config_g2["diseno"]["semillas"]
    if set(sg2) != set(AB.SEMILLAS_TODAS):
        raise GuardError(f"las semillas de G2 {sg2} difieren de las de la ampliación {list(AB.SEMILLAS_TODAS)}")
    gpi, clase, nombres = BS.indexar_grupos(oof_a.group_ids, oof_a.y)
    cfg_b = config_g2["bootstrap"]
    n_b = int(n_remuestreos or cfg_b["n_remuestreos"])
    conteos = {s: BS.generar_conteos(clase, n_b, s, estratificado=True) for s in (cfg_b["semilla"], cfg_b["semilla_de_comprobacion"])}
    indices = RP.verificar_indices_g2(root, config, config_g2, conteos, nombres) if n_remuestreos is None else \
        [{"estado": "no verificado: n_remuestreos reducido (solo pruebas)"}]
    res = RP.analizar_condiciones(oofs, semillas_c, archs, sg2, conteos[cfg_b["semilla"]], gpi, nivel=cfg_b["intervalo"]["nivel"])
    ident = RP.tabla_identidad(res)
    if len(ident) != len(archs) or any(float(r["residuo_maximo_por_remuestreo"]) > TOLERANCIA_IDENTIDAD or float(r["residuo_puntual"]) > TOLERANCIA_IDENTIDAD for r in ident):
        raise GuardError("la identidad C−A = (C−B) + (B−A) no se verifica con residuo ≤ 1e-12 en todas las arquitecturas: no se genera el reporte")
    if any(list(r["semillas"].split()) != list(map(str, AB.SEMILLAS_TODAS)) for r in ident):
        raise GuardError("la identidad debe calcularse con las tres semillas comunes de B-híbrida y C")
    salida = directorio_nuevo(salida)                                                                         # K5: solo tras validar y calcular
    RP.escribir_tabla(salida / "T-B1_ap_por_condicion_arquitectura.csv", RP.tabla_tb1(res, sg2, float(oof_a.y.mean())), RP.COLUMNAS_TB1)
    t1s = RP.tabla_tb1_por_semilla(oofs, semillas_c, archs, sg2)
    RP.escribir_tabla(salida / "T-B1_por_semilla.csv", t1s, list(t1s[0]))
    RP.escribir_tabla(salida / "T-B2_delta_ap.csv", RP.tabla_tb2(res, sg2), RP.COLUMNAS_TB2)
    RP.escribir_tabla(salida / "T-B2_identidad_C-A.csv", ident, list(ident[0]))
    RP.escribir_tabla(salida / "T-B4_trazabilidad.csv", tabla_tb4_cuatro_raices(root, config), COLUMNAS_TB4)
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

    def previo(rel):
        p = root / rel
        return {"ruta": rel, "existe": p.is_file(), "sha256_bytes": G.sha256_archivo(p) if p.is_file() else None}

    meta = {"tipo": "reporte complementario RETROSPECTIVO A/B/C con tres semillas (no reemplaza ni el reporte oficial de G3b ni el de D-079)", "decision": AC.DECISION,
            "leyenda": AC.LEYENDA, "protocolo_base": G.PROTOCOLO_ID, "git_commit_head": inicio["git_commit_head"], "rama": inicio["rama"],
            "condiciones": list(CONDICIONES), "arquitecturas": archs, "semillas": semillas_c, "n_remuestreos": n_b, "indices_b_verificacion": indices,
            "numpy_version": np.__version__,
            "c_es_condicion_de_referencia": "usa la máscara de referencia al evaluar: no desplegable y NO candidata de R6 (R6 la ignora)",
            "identidad_C_A_verificada": {"tolerancia": TOLERANCIA_IDENTIDAD, "por_arquitectura": ident},
            "corridas_validas_verificadas": corridas_validas,
            "raices": {"B_original": G.raiz_condicion(root, config, "B_hibrida", "completa").relative_to(root).as_posix(),
                       "B_d079": G.raiz_condicion(root, AB.config_ampliada(config), "B_hibrida", "completa").relative_to(root).as_posix(),
                       "C_original": G.raiz_condicion(root, config, "C", "completa").relative_to(root).as_posix(),
                       "C_d081": G.raiz_condicion(root, AC.config_ampliada_c(config), "C", "completa").relative_to(root).as_posix()},
            "commits_corridas": {c: sorted({rc["git_commit_head"] for _, rc in corridas[c].values()}) for c in CONDICIONES},
            "commits_corridas_A": sorted({rc["git_commit_head"] for _, rc in corridas_a.values()}),
            "sha256_bytes_archivo_particion": particion.sha256_bytes_archivo,
            "evidencias_conservadas": {"reporte_oficial_g3b": previo("results/r5_v2/phash_le8_v1/g3b_condiciones_v1/reporte_condiciones/reporte_condiciones_metadatos.json"),
                                       "reporte_d079": previo(AB.REPORTE_REL + "/reporte_b3sem_metadatos.json"),
                                       "seleccion_r6_original": previo("results/r7_v2/phash_le8_v1/seleccion_r6/seleccion_r6.json"),
                                       "seleccion_r6_ampliada": previo("results/r7_v2/phash_le8_v1/seleccion_r6_ampliada_v1/seleccion_r6_ampliada.json")},
            "figura": figura, "nota_figura": nota_fig, "diferencias_inicio_fin": dif, "invalida_integridad": bool(dif) or bool(fin["bloqueos"]),
            "reporte_aceptado": not (bool(dif) or bool(fin["bloqueos"])),
            "sha256_bytes_archivo": {p.name: G.sha256_archivo(p) for p in sorted(salida.iterdir()) if p.suffix in (".csv", ".json", ".npz", ".png")}}
    escribir_json_nuevo(salida / "reporte_abc3sem_metadatos.json", meta)
    return {**meta, "resultados": res}


def main(argv=None, *, root=None, verificar=None) -> int:
    ap = argparse.ArgumentParser(description="Reporte complementario A/B/C con tres semillas (D-081; retrospectivo; solo desarrollo)")
    ap.add_argument("--autorizacion", required=True, help=f"exactamente {AC.AUTORIZACION}")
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
        print(json.dumps({"reporte_aceptado": meta["reporte_aceptado"], "figura": meta["figura"], "nota_figura": meta["nota_figura"],
                          "corridas_validas": meta["corridas_validas_verificadas"]["validas"]}, ensure_ascii=False))
        if meta["invalida_integridad"]:
            print("REPORTE NO ACEPTADO: la integridad final difiere de la inicial o tiene bloqueos; no debe usarse.", file=sys.stderr)
            return 4
        return 0
    except GuardError as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
