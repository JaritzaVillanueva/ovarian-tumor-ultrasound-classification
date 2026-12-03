"""Agregación OOF y contrastes de E0–E2 (solo lectura de predicciones externas ya producidas; no decide nada durante la ejecución).

Contraste principal: ΔAP del ensamble OOF de 3 semillas frente a E0, pareado por grupo (mismos remuestreos), IC al 97.5 % (2 contrastes).
Se informan POR SEPARADO la evidencia de mejora predictiva (C1–C8, sobre 15 corridas completas) y la elegibilidad final (añade C9 costo).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.r4_v2 import bootstrap as B
from src.r4_v2 import metricas as M
from src.r4_v2.common import GuardError

CONFIGS = ("E0", "E1", "E2")
SEMILLAS = (42, 43, 44)
FOLDS = (0, 1, 2, 3, 4)
ESPECIFICIDADES_CRITERIO = (0.90, 0.95)       # criterio de sensibilidad
ESPECIFICIDADES_DESCRIPTIVAS = (0.90, 0.95)
TOLERANCIA_POSITIVAS = 2                       # como máximo 2 positivas menos (de 38) que E0 a cada especificidad nominal
UMBRALES = {"delta_ap_descriptivo": 0.03, "delta_roc_auc_minimo": -0.02, "costo_maximo_relativo": 1.5, "folds_min": 4, "semillas_min": 2}


def cargar_oof(raiz_runs, part_ids, part_y, part_fold, config_nombre):
    """{semilla: vector (n,)} desde las 15 corridas completadas de una configuración; verifica imagen, etiqueta y fold."""
    pos = {i: n for n, i in enumerate(part_ids)}
    out, costos = {}, []
    for s in SEMILLAS:
        v, visto = np.full(len(part_ids), np.nan), np.zeros(len(part_ids), dtype=int)
        for k in FOLDS:
            d = Path(raiz_runs) / f"{config_nombre}__s{s}__f{k}"
            rc = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
            if rc.get("estado") != "completada" or rc.get("acceso_test") != "ninguno":
                raise GuardError(f"{d.name}: corrida no completada")
            with open(d / "predicciones_externas.csv", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    i = pos[r["image_id"]]
                    if part_fold[i] != k or part_y[i] != int(r["y_true"]):
                        raise GuardError(f"{d.name}: la imagen {r['image_id']} no corresponde al fold externo o su etiqueta difiere")
                    v[i] = float(r["probability_malignant"]); visto[i] += 1
            rec = json.loads((d / "recursos.json").read_text(encoding="utf-8"))
            costos.append({"config": config_nombre, "semilla": s, "fold": k, "segundos_entrenamiento": rec["segundos_entrenamiento"],
                           "segundos_total_corrida": rec["segundos_total_corrida"], "epocas_ejecutadas": rec["epocas_ejecutadas"],
                           "pasos_optimizador": rec["pasos_optimizador"], "memoria_maxima_gpu_bytes": rec.get("memoria_maxima_asignada_bytes"),
                           "epoca_elegida": rc["epoca_elegida"], "lr_final": rc["lr_final"], "motivo_parada": rc["motivo_parada"]})
        if not (visto == 1).all():
            raise GuardError(f"{config_nombre} semilla {s}: no hay exactamente una predicción por imagen")
        out[s] = v
    return out, costos


def _tp(sens, n_pos):
    return int(round(sens * n_pos))


def evaluar(oof: dict, y, fold, group, costos: list, *, n_remuestreos=10000, semilla=20261121, n_corridas=None) -> dict:
    """oof: {config: {semilla: vector}}; costos: filas de `cargar_oof`. Devuelve tablas y veredictos (sin escribir)."""
    y, fold = np.asarray(y), np.asarray(fold)
    n_pos = int(y.sum())
    ens = {c: np.mean([oof[c][s] for s in SEMILLAS], axis=0) for c in CONFIGS}
    gpi, clase, _ = B.indexar_grupos(group, y)
    cnt = {"estratificado": B.generar_conteos(clase, n_remuestreos, semilla, True),
           "no_estratificado": B.generar_conteos(clase, n_remuestreos, semilla, False)}
    preps = {c: M.preparar(y, ens[c]) for c in CONFIGS}
    dist = {e: B.distribuciones(preps, c_, gpi) for e, c_ in cnt.items()}
    claves = ("ap", "roc_auc", "sensibilidad_esp_0.90", "sensibilidad_esp_0.95")
    met = {c: M.metricas(y, ens[c]) for c in CONFIGS}
    metricas = []
    for c in CONFIGS:
        inf, sup, _ = B.percentiles(dist["estratificado"][c]["ap"], 0.95)
        metricas.append({"config": c, "ap_ensamble": met[c]["ap"], "ap_ic95_inf": inf, "ap_ic95_sup": sup, "roc_auc": met[c]["roc_auc"],
                         **{f"sens_esp_{e:.2f}": met[c][f"sensibilidad_esp_{e:.2f}"] for e in ESPECIFICIDADES_DESCRIPTIVAS},
                         "ap_media_semillas": float(np.mean([M.ap(y, oof[c][s]) for s in SEMILLAS])),
                         "sens_05": met[c]["sensibilidad_05"], "esp_05": met[c]["especificidad_05"], "fp_05": met[c]["fp_05"], "fn_05": met[c]["fn_05"]})
    por_semilla = [{"config": c, "semilla": s, "ap": M.ap(y, oof[c][s]), "roc_auc": M.roc_auc(y, oof[c][s])} for c in CONFIGS for s in SEMILLAS]
    por_fold = [{"config": c, "fold": k, "n_positivas": int(y[fold == k].sum()), "ap_ensamble": M.ap(y[fold == k], ens[c][fold == k])} for c in CONFIGS for k in FOLDS]

    seg = {c: sum(r["segundos_entrenamiento"] for r in costos if r["config"] == c) for c in CONFIGS}
    pas = {c: sum(r["pasos_optimizador"] for r in costos if r["config"] == c) for c in CONFIGS}
    nc = {c: sum(1 for r in costos if r["config"] == c) for c in CONFIGS}
    contrastes, veredictos = [], []
    for x, ref, rol in (("E1", "E0", "principal"), ("E2", "E0", "principal"), ("E1", "E2", "descriptivo")):
        fila = {"contraste": f"{x} - {ref}", "rol": rol}
        d_ap = met[x]["ap"] - met[ref]["ap"]
        fila["delta_ap_ensamble"] = d_ap
        for etiqueta, e in (("estrat", "estratificado"), ("noestrat", "no_estratificado")):
            for nivel, tag in ((0.975, "ic975"), (0.95, "ic95")):
                a, b, _ = B.percentiles(dist[e][x]["ap"] - dist[e][ref]["ap"], nivel)
                fila[f"delta_ap_{etiqueta}_{tag}_inf"], fila[f"delta_ap_{etiqueta}_{tag}_sup"] = a, b
        fila["delta_roc_auc_ensamble"] = met[x]["roc_auc"] - met[ref]["roc_auc"]
        for e_ in ESPECIFICIDADES_CRITERIO:
            k_ = f"sensibilidad_esp_{e_:.2f}"
            fila[f"delta_tp_esp_{e_:.2f}"] = _tp(met[x][k_], n_pos) - _tp(met[ref][k_], n_pos)
        f_ap = [M.ap(y[fold == k], ens[x][fold == k]) - M.ap(y[fold == k], ens[ref][fold == k]) for k in FOLDS]
        s_ap = [M.ap(y, oof[x][s]) - M.ap(y, oof[ref][s]) for s in SEMILLAS]
        fila["folds_con_delta_ap_positivo"] = int(sum(v > 0 for v in f_ap)); fila["delta_ap_por_fold"] = ";".join(repr(float(v)) for v in f_ap)
        fila["semillas_con_delta_ap_positivo"] = int(sum(v > 0 for v in s_ap)); fila["delta_ap_por_semilla"] = ";".join(repr(float(v)) for v in s_ap)
        fila["costo_relativo_segundos"] = seg[x] / seg[ref] if seg[ref] else float("nan")
        fila["costo_relativo_pasos"] = pas[x] / pas[ref] if pas[ref] else float("nan")
        contrastes.append(fila)
        if rol != "principal":
            continue
        cond = {
            "C1_delta_ap_positivo": d_ap > 0,
            "C2_limite_inferior_ic975_estratificado_positivo": fila["delta_ap_estrat_ic975_inf"] > 0,
            "C3_limite_inferior_ic975_no_estratificado_positivo": fila["delta_ap_noestrat_ic975_inf"] > 0,
            "C4_folds_con_delta_ap_positivo_>=4": fila["folds_con_delta_ap_positivo"] >= UMBRALES["folds_min"],
            "C5_semillas_con_delta_ap_positivo_>=2": fila["semillas_con_delta_ap_positivo"] >= UMBRALES["semillas_min"],
            "C6_delta_roc_auc_>=-0.02": fila["delta_roc_auc_ensamble"] >= UMBRALES["delta_roc_auc_minimo"],
            "C7_tp_esp_0.90_no_inferior_en_mas_de_2_positivas": fila["delta_tp_esp_0.90"] >= -TOLERANCIA_POSITIVAS,
            "C8_tp_esp_0.95_no_inferior_en_mas_de_2_positivas": fila["delta_tp_esp_0.95"] >= -TOLERANCIA_POSITIVAS,
            "C9_costo_relativo_segundos_<=1.5": fila["costo_relativo_segundos"] <= UMBRALES["costo_maximo_relativo"],
            "C10_15_corridas_completas": nc[x] == (n_corridas or 15) and nc[ref] == (n_corridas or 15)}
        evidencia_ok = all(v for k, v in cond.items() if k.startswith(("C1_", "C2_", "C3_", "C4_", "C5_", "C6_", "C7_", "C8_", "C10_")))
        if evidencia_ok:
            nivel = "mejora_exploratoria_respaldada"
        elif d_ap >= UMBRALES["delta_ap_descriptivo"] and cond["C4_folds_con_delta_ap_positivo_>=4"] and cond["C5_semillas_con_delta_ap_positivo_>=2"] and cond["C10_15_corridas_completas"]:
            nivel = "mejora_descriptiva"
        elif fila["delta_ap_estrat_ic975_sup"] < 0 and fila["delta_ap_noestrat_ic975_sup"] < 0:
            nivel = "evidencia_exploratoria_de_empeoramiento"
        else:
            nivel = "ausencia_de_evidencia_suficiente"
        veredictos.append({"config": x, "referencia": ref, "evidencia_predictiva": nivel, "elegible_para_adopcion": bool(evidencia_ok and cond["C9_costo_relativo_segundos_<=1.5"]),
                           "condiciones_incumplidas": ";".join(k for k, v in cond.items() if not v) or "ninguna",
                           **{k: bool(v) for k, v in cond.items()}})
    costos_cfg = [{"config": c, "corridas": nc[c], "segundos_entrenamiento_total": seg[c], "pasos_optimizador_total": pas[c],
                   "epocas_totales": sum(r["epocas_ejecutadas"] for r in costos if r["config"] == c)} for c in CONFIGS]
    semiancho = [{"contraste": f["contraste"], "semiancho_ic975_estratificado": (f["delta_ap_estrat_ic975_sup"] - f["delta_ap_estrat_ic975_inf"]) / 2}
                 for f in contrastes if f["rol"] == "principal"]
    return {"metricas": metricas, "por_semilla": por_semilla, "por_fold": por_fold, "contrastes": contrastes, "veredictos": veredictos,
            "costos_configuracion": costos_cfg, "costos_por_corrida": costos, "semiancho_observado": semiancho,
            "meta": {"n_remuestreos": n_remuestreos, "semilla_bootstrap": semilla, "multiplicidad": 2, "nivel_ajustado": 0.975, "umbrales": UMBRALES,
                     "definicion_costo": "suma de duraciones de época (entrenamiento + validación interna, con sincronización CUDA); excluye carga del modelo, "
                                         "escritura del checkpoint y predicción externa",
                     "nota": "exploratorio; IC por grupo pHash<=8, condicionados a una sola partición; un IC con cero no se interpreta como equivalencia; "
                             "el semiancho observado es una referencia descriptiva, no un análisis de potencia"}}
