"""Selección COMPLEMENTARIA de R6 (D-079): aplica `protocolo_r6_v1` SIN modificaciones a las seis combinaciones, ahora todas con tres semillas.

No es una selección nueva ni sustituye a `seleccion_r6.json`: es evidencia complementaria RETROSPECTIVA. Reutiliza por importación `leer_insumos` y
`aplicar_regla` de `src.r7_v2.seleccion_r6` (sin editarlas) y exige que el protocolo y el código de la regla coincidan con los registrados en la
selección original. Se acepta el resultado, sea cual sea la configuración elegida; no modifica R7, R8, R9 ni el sistema congelado.
Salida nueva (K5, nunca sobrescribe): `results/r7_v2/phash_le8_v1/seleccion_r6_ampliada_v1/{seleccion_r6_ampliada.json, tabla_r6_ampliada.csv}`.

CLI: python -B -X pycache_prefix=<dir> -m src.r6_v2.seleccion_ampliada --autorizacion CONFIRMADO:D-079
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from src.r4_v2.common import (RAIZ_REPO, GuardError, directorio_nuevo, escribir_json_nuevo, exigir_ruta_no_prohibida, exigir_salida_segura, git_ok,
                              git_texto, sha256_archivo)
from src.r4_v2.common import cargar_config as cargar_config_g2
from src.r4_v2.particion import cargar_particion
from src.r5_v2 import g3b_comun as G
from src.r7_v2 import seleccion_r6 as S

from . import ampliacion_b3sem as A
from .verificar_corridas import verificar_corridas

SIN_CAMBIOS = ("src/r7_v2", "src/r6_v2")
ORIGINAL_REL = S.SALIDA_REL + "/seleccion_r6.json"
TB1_REL = A.REPORTE_REL + "/T-B1_por_semilla.csv"
METADATOS_REL = A.REPORTE_REL + "/reporte_b3sem_metadatos.json"
CRONOLOGIA = [
    "La selección original de R6 (`seleccion_r6.json`) se aplicó con B-híbrida de una sola semilla (42); R6.2 quedó PARCIAL.",
    "R7 se desarrolló sobre DenseNet121 + A y R8 (evaluación final única) se ejecutó el 2026-11-23; el conjunto de prueba ya había sido evaluado una vez.",
    "El 2026-12-02 la autora decide ampliar B-híbrida a las semillas 43 y 44 (30 corridas) después de conocer los resultados originales de R6, R7 y R8 (D-079).",
    "La regla de selección no cambia (protocolo_r6_v1 ya preveía B con tres semillas) y se aceptan todos los resultados; el conjunto de prueba no se consulta.",
    "Los resultados originales (reporte_condiciones, seleccion_r6.json, corridas de la semilla 42) se conservan íntegramente.",
]
NOTA = ("Evidencia complementaria RETROSPECTIVA: se aplicó la regla original de R6 a las seis combinaciones con tres semillas cada una. No sustituye a la "
        "selección registrada ni modifica R7, R8, R9 ni el sistema congelado, que se desarrollaron sobre la configuración original. Si la configuración "
        "elegida difiere de la original, el resultado se documenta con sus implicaciones, sin modificación retroactiva. La selección no es inferencia.")


def _verificar_integridad(root) -> dict:
    head = git_texto(root, "rev-parse", "HEAD", obligatorio=True)
    estado = git_ok(root, "status", "--porcelain", "--untracked-files=all", "--", *SIN_CAMBIOS).decode("utf-8", "replace")
    status = [l for l in estado.splitlines() if l.strip()]
    if status:
        raise GuardError("integridad: árbol sucio en " + ", ".join(SIN_CAMBIOS) + ": " + "; ".join(status[:5]) + ". No se genera la selección")
    return {"git_commit_head": head, "rutas_sin_cambios": list(SIN_CAMBIOS), "status_porcelain": status,
            "tipo": "sencilla (HEAD + árbol limpio + SHA-256); no es K6"}


def _regla_sin_cambios(root, original) -> dict:
    """El protocolo y el código de la regla deben ser los mismos (SHA-256 del blob) que registró la selección original."""
    out = {}
    for rel in (S.PROTOCOLO_REL, S.CODIGO_REL):
        reg = original["integridad"]["archivos"][rel]["sha256_contenido_blob"]
        actual = S.huella(root, rel)["sha256_contenido_blob"]
        if actual != reg:
            raise GuardError(f"{rel} difiere del registrado en la selección original ({actual} != {reg}): la regla no puede haber cambiado")
        out[rel] = {"sha256_contenido_blob": actual, "coincide_con_la_seleccion_original": True}
    return out


def _reporte_aceptado(root) -> dict:
    exigir_ruta_no_prohibida(METADATOS_REL)
    p = Path(root) / METADATOS_REL
    if not p.is_file():
        raise GuardError(f"falta el reporte complementario ({METADATOS_REL}); genérelo antes con src.r6_v2.reporte_b3sem")
    meta = json.loads(p.read_text(encoding="utf-8"))
    if not meta.get("reporte_aceptado") or meta.get("invalida_integridad") or meta.get("decision") != A.DECISION:
        raise GuardError("el reporte complementario no figura como aceptado y vinculado a D-079")
    if meta.get("semillas") != {A.CONDICION: list(A.SEMILLAS_TODAS)} or meta.get("condiciones") != [A.CONDICION]:
        raise GuardError(f"el reporte complementario no corresponde a B-híbrida con las semillas {list(A.SEMILLAS_TODAS)}")
    malos = [n for n, h in meta["sha256_bytes_archivo"].items() if sha256_archivo(Path(root) / A.REPORTE_REL / n) != h]
    if malos:
        raise GuardError(f"archivos del reporte complementario alterados tras registrar su hash: {malos}")
    return meta


def _coherencia_con_original(res, original) -> dict:
    """A y la semilla 42 de B deben reproducir las cifras de la selección original (mismos insumos aceptados)."""
    previa = {(t["condicion"], t["arquitectura"]): t for t in original["tabla"]}
    nueva = {(t["condicion"], t["arquitectura"]): t for t in res["tabla"]}
    diffs = []
    for k, t in nueva.items():
        o = previa.get(k)
        if o is None:
            diffs.append(f"{k}: ausente en la selección original")
            continue
        if k[0] == "A" and abs(t["ap_media"] - o["ap_media"]) > 1e-9:
            diffs.append(f"A {k[1]}: AP medio {t['ap_media']} != {o['ap_media']}")
        if k[0] == "B_hibrida" and abs(t["ap_por_semilla"]["42"] - o["ap_por_semilla"]["42"]) > 5e-7:
            diffs.append(f"B_hibrida {k[1]} s42: {t['ap_por_semilla']['42']} != {o['ap_por_semilla']['42']}")
    if diffs:
        raise GuardError("las cifras reproducibles (A y B con la semilla 42) difieren de la selección original: " + "; ".join(diffs[:4]))
    return {"A_igual_a_la_original": True, "B_semilla_42_igual_a_la_original": True}


def ejecutar(root, autorizacion, *, verificar_corridas_reales=True) -> Path:
    A.exigir_autorizacion(autorizacion)
    root = Path(root).resolve()
    destino = exigir_salida_segura(root, root / A.SELECCION_AMPLIADA_REL, "results/r7_v2")
    if destino.exists():
        raise GuardError(f"K5: la salida ya existe y no se sobrescribe: {destino}")
    for rel in (S.T3_REL, TB1_REL, ORIGINAL_REL):
        exigir_ruta_no_prohibida(rel)
        if not (root / rel).is_file():
            raise GuardError(f"insumo ausente: {rel}")
    integridad = _verificar_integridad(root)
    original = json.loads((root / ORIGINAL_REL).read_text(encoding="utf-8"))
    regla = _regla_sin_cambios(root, original)
    meta = _reporte_aceptado(root)
    corridas = None
    if verificar_corridas_reales:
        config = G.cargar_config_g3b(root / G.CONFIG_REL)
        config_g2 = cargar_config_g2(root / config["referencia_g2"]["config"])
        corridas = verificar_corridas(root, config, config_g2, cargar_particion(root, config_g2))
    filas, comp = S.leer_insumos(root / S.T3_REL, root / TB1_REL)
    res = S.aplicar_regla(filas)
    if not res["r6_2_media_entre_semillas_completa"] or sum(1 for t in res["tabla"] if t["elegible"]) != 6 or res["condiciones_ignoradas"]:
        raise GuardError("la ampliación exige las seis combinaciones elegibles (tres semillas cada una) y ninguna condición ignorada en el reporte complementario")
    coherencia = _coherencia_con_original(res, original)
    mismo = res["elegida"] == original["elegida"]
    salida = {"protocolo": S.PROTOCOLO_ID, "regla": "protocolo_r6_v1 aplicado SIN modificaciones", "tipo": "selección complementaria retrospectiva (no sustituye a seleccion_r6.json)",
              "decision": A.DECISION, "autorizacion": autorizacion, "leyenda": A.LEYENDA, "fecha_utc": S.ahora(), "cronologia": CRONOLOGIA, "integridad": integridad,
              "regla_sin_cambios": regla, "corridas_validas_verificadas": corridas,
              "insumos_sha256": {"T3_G2": {"ruta": S.T3_REL, "sha256_bytes_archivo": sha256_archivo(root / S.T3_REL)},
                                 "T-B1_por_semilla_ampliado": {"ruta": TB1_REL, "sha256_bytes_archivo": sha256_archivo(root / TB1_REL)},
                                 "reporte_b3sem_metadatos": {"ruta": METADATOS_REL, "sha256_bytes_archivo": sha256_archivo(root / METADATOS_REL)},
                                 "seleccion_original": {"ruta": ORIGINAL_REL, "sha256_bytes_archivo": sha256_archivo(root / ORIGINAL_REL)}},
              "comprobacion_A_t3_vs_tb1": comp, "coherencia_con_la_seleccion_original": coherencia,
              "comparacion_con_la_seleccion_original": {"elegida_original": original["elegida"], "ranking_original": original["ranking"], "elegida_ampliada": res["elegida"],
                                                        "ranking_ampliado": res["ranking"], "misma_configuracion_elegida": mismo, "mismo_ranking_entre_A": [
                                                            r for r in res["ranking"] if r.startswith("A|")] == original["ranking"]},
              "reporte_complementario_commit": meta["git_commit_head"], "nota": NOTA, **res}
    destino = directorio_nuevo(destino)                                                  # K5: solo tras validar y calcular
    escribir_json_nuevo(destino / "seleccion_r6_ampliada.json", salida)
    tabla_csv = [{**{c: t.get(c) for c in S.COLUMNAS}, "semillas": " ".join(map(str, t["semillas"])),
                  "ap_por_semilla": " ".join(f"{s}:{v:.6f}" for s, v in t["ap_por_semilla"].items()),
                  **{c: ("" if t[c] is None else f"{t[c]:.6f}") for c in ("ap_media", "roc_auc_media", "ap_rango", "ap_desv_est", "ap_semillas_comunes", *S.DESCRIPTIVAS)},
                  "elegida": str(t["elegida"]).lower(), "elegible": str(t["elegible"]).lower()} for t in res["tabla"]]
    with open(destino / "tabla_r6_ampliada.csv", "x", encoding="utf-8", newline="") as fh:
        fh.write(f"# mapeo v2 | phash_le8_v1 (provisional) | {S.PROTOCOLO_ID} sin modificaciones | {A.DECISION} | sin uso de test | {A.LEYENDA}\n")
        w = csv.DictWriter(fh, fieldnames=S.COLUMNAS, lineterminator="\n")
        w.writeheader()
        w.writerows(tabla_csv)
    return destino


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Selección complementaria de R6 con las seis combinaciones y tres semillas (D-079; solo desarrollo)")
    ap.add_argument("--autorizacion", required=True, help=f"exactamente {A.AUTORIZACION}")
    a = ap.parse_args(argv)
    try:
        destino = ejecutar(RAIZ_REPO, a.autorizacion)
    except GuardError as exc:
        print(f"BLOQUEADO: {exc}", file=sys.stderr)
        return 3
    d = json.loads((destino / "seleccion_r6_ampliada.json").read_text(encoding="utf-8"))
    print(f"{A.LEYENDA}\nselección complementaria escrita en {destino}\nelegida: {d['elegida']} | original: {d['comparacion_con_la_seleccion_original']['elegida_original']} | "
          f"misma configuración: {d['comparacion_con_la_seleccion_original']['misma_configuracion_elegida']} | desempate: {d['desempate_usado']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
