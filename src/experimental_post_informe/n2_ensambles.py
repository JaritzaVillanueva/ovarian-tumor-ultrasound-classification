"""N2 — Ensambles heterogéneos con promedio simple de igual peso por arquitectura (exploratorio, solo desarrollo).

Sistema S (subconjunto de arquitecturas): puntaje = media simple, entre las arquitecturas de S, de la media de sus 3 semillas
(las probabilidades son OOF por fold; es el OOF de un ensamble POR FOLD, no de un sistema final). Los 7 sistemas se reportan
SIEMPRE; ningún peso se optimiza. Contrastes pareados por grupo (mismo remuestreo b) con IC sin y con ajuste por multiplicidad.
"""

from __future__ import annotations

import itertools

import numpy as np

from src.r4_v2 import bootstrap as B
from src.r4_v2 import metricas as M

from .comun import ABREV, ARQUITECTURAS, FOLDS, SEMILLAS, f6

METRICAS = ("ap", "roc_auc", "sensibilidad_esp_0.90", "sensibilidad_esp_0.95")
# valores de referencia de R4-03 (salida guardada del notebook vigente, T5 «ap_ensamble_de_semillas»); solo verificación informativa
REFERENCIA_R4_03 = {"densenet121": 0.736658, "resnet50": 0.657595, "convnext_tiny": 0.553657}


def sistemas(orden=ARQUITECTURAS):
    """Los 7 sistemas en el orden de la autora: D, R, C, D+R, D+C, R+C, D+R+C."""
    out = []
    for n in (1, 2, 3):
        for comb in itertools.combinations(orden, n):
            out.append(comb)
    return out


def nombre(comb) -> str:
    return "+".join(ABREV[a] for a in comb)


def puntaje(prob: dict, comb, semillas=SEMILLAS, logit=False):
    def t(v):
        if not logit:
            return v
        v = np.clip(v, 1e-6, 1 - 1e-6)
        return np.log(v / (1 - v))
    q = [np.mean([t(prob[(a, s)]) for s in semillas], axis=0) for a in comb]
    z = np.mean(q, axis=0)
    return 1 / (1 + np.exp(-z)) if logit else z


def puntaje_semilla(prob: dict, comb, semilla):
    return np.mean([prob[(a, semilla)] for a in comb], axis=0)


def controles_tamano(prob: dict, y, comb, semillas=SEMILLAS):
    """Ensambles de 3 miembros (peso igual por miembro) con ≥ 1 miembro de cada arquitectura de `comb`: separa tamaño de diversidad."""
    miembros = [(a, s) for a in comb for s in semillas]
    ap, auc = [], []
    for trio in itertools.combinations(miembros, 3):
        if {a for a, _ in trio} != set(comb):
            continue
        sc = np.mean([prob[m] for m in trio], axis=0)
        r = M.metricas(y, sc)
        ap.append(r["ap"]); auc.append(r["roc_auc"])
    if not ap:
        return {"n_combinaciones": 0, "ap_media": float("nan"), "ap_min": float("nan"), "ap_max": float("nan"), "auc_media": float("nan")}
    return {"n_combinaciones": len(ap), "ap_media": float(np.mean(ap)), "ap_min": float(np.min(ap)), "ap_max": float(np.max(ap)),
            "auc_media": float(np.mean(auc))}


def _por_fold(y, fold, score):
    return {k: (M.ap(y[fold == k], score[fold == k]), int(y[fold == k].sum())) for k in FOLDS}


def contrastes_previstos():
    """(A, B, rol). Referencia B = DenseNet121 (arquitectura del sistema congelado). Primario 1; secundarios 2; exploratorios 3."""
    D, R, C = "densenet121", "resnet50", "convnext_tiny"
    return [((D, R, C), (D,), "primario"), ((D, R), (D,), "secundario"), ((D, C), (D,), "secundario"),
            ((R,), (D,), "exploratorio"), ((C,), (D,), "exploratorio"), ((R, C), (D,), "exploratorio")]


def ejecutar(prob: dict, y, fold, group, *, n_remuestreos=10000, semilla=20261121, nivel=0.95, familia_multiplicidad=3, controles=True):
    y = np.asarray(y)
    combos = sistemas()
    score = {c: puntaje(prob, c) for c in combos}
    gpi, clase, _ = B.indexar_grupos(group, y)
    conteos = {"estratificado": B.generar_conteos(clase, n_remuestreos, semilla, True),
               "no_estratificado": B.generar_conteos(clase, n_remuestreos, semilla, False)}
    preps = {c: M.preparar(y, score[c]) for c in combos}
    dist = {e: B.distribuciones(preps, cnt, gpi) for e, cnt in conteos.items()}
    nivel_aj = 1 - (1 - nivel) / familia_multiplicidad

    filas_sist, filas_fold = [], []
    for c in combos:
        pt = M.metricas(y, score[c])
        # referencia sin ensamble de semillas: media de las métricas de cada semilla (promedio entre arquitecturas, una semilla)
        por_sem = [M.metricas(y, puntaje_semilla(prob, c, s)) for s in SEMILLAS]
        f = {"sistema": nombre(c), "n_arquitecturas": len(c), "n_modelos_por_fold": len(c) * len(SEMILLAS)}
        for m in METRICAS:
            f[m] = pt[m]
            f[m + "_media_semillas_sin_ensamblar"] = float(np.mean([r[m] for r in por_sem]))
            inf, sup, n_ok = B.percentiles(dist["estratificado"][c][m], nivel)
            f[m + "_ic95_inf"], f[m + "_ic95_sup"] = inf, sup
        f["sens_05"] = pt["sensibilidad_05"]; f["esp_05"] = pt["especificidad_05"]; f["fp_05"] = pt["fp_05"]; f["fn_05"] = pt["fn_05"]
        f["remuestreos_sin_una_clase"] = int(np.isnan(dist["estratificado"][c]["ap"]).sum())
        if controles:
            ct = controles_tamano(prob, y, c)
            f.update({"control3_n": ct["n_combinaciones"], "control3_ap_media": ct["ap_media"], "control3_ap_min": ct["ap_min"],
                      "control3_ap_max": ct["ap_max"], "control3_auc_media": ct["auc_media"]})
        # sensibilidad: promedio en logits (una sola variante declarada)
        lg = M.metricas(y, puntaje(prob, c, logit=True))
        f["ap_logit"], f["roc_auc_logit"] = lg["ap"], lg["roc_auc"]
        filas_sist.append(f)
        for k, (a, npos) in _por_fold(y, np.asarray(fold), score[c]).items():
            filas_fold.append({"sistema": nombre(c), "fold": k, "ap": a, "n_positivas": npos})

    filas_con = []
    for a, b, rol in contrastes_previstos():
        r = {"contraste": f"{nombre(a)} - {nombre(b)}", "rol": rol, "referencia": nombre(b)}
        for m in METRICAS:
            est = M.metricas(y, score[a])[m] - M.metricas(y, score[b])[m]
            r[m + "_delta"] = est
            for etiqueta, nv in (("", nivel), ("_aj", nivel_aj)):
                for e, tag in (("estratificado", ""), ("no_estratificado", "_noestrat")):
                    d = dist[e][a][m] - dist[e][b][m]
                    inf, sup, _ = B.percentiles(d, nv)
                    r[f"{m}_delta{tag}_ic{etiqueta or '95'}_inf"], r[f"{m}_delta{tag}_ic{etiqueta or '95'}_sup"] = inf, sup
        af, bf = _por_fold(y, np.asarray(fold), score[a]), _por_fold(y, np.asarray(fold), score[b])
        dif_fold = [af[k][0] - bf[k][0] for k in FOLDS]
        r["folds_con_delta_ap_positivo"] = int(sum(d > 0 for d in dif_fold))
        r["delta_ap_por_fold"] = ";".join(f6(d) for d in dif_fold)
        dif_sem = [M.ap(y, puntaje_semilla(prob, a, s)) - M.ap(y, puntaje_semilla(prob, b, s)) for s in SEMILLAS]
        r["semillas_con_delta_ap_positivo"] = int(sum(d > 0 for d in dif_sem))
        r["delta_ap_por_semilla"] = ";".join(f6(d) for d in dif_sem)
        r["criterio_exploratorio_cumplido"] = bool(
            r["ap_delta"] > 0 and r["folds_con_delta_ap_positivo"] >= 4 and r["semillas_con_delta_ap_positivo"] >= 2
            and r["ap_delta_ic_aj_inf"] > 0 and r["ap_delta_noestrat_ic_aj_inf"] > 0 and r["roc_auc_delta"] >= -0.02)
        filas_con.append(r)
    ref = {a: M.ap(y, puntaje(prob, (a,))) for a in ARQUITECTURAS}
    verificacion = [{"arquitectura": a, "ap_ensamble_semillas": ref[a], "referencia_r4_03": REFERENCIA_R4_03[a],
                     "coincide_tol_5e-4": abs(ref[a] - REFERENCIA_R4_03[a]) < 5e-4} for a in ARQUITECTURAS]
    meta = {"n_remuestreos": n_remuestreos, "semilla_bootstrap": semilla, "nivel": nivel, "nivel_ajustado": nivel_aj,
            "familia_multiplicidad": familia_multiplicidad, "numpy": np.__version__,
            "nota": "IC bootstrap por grupo (pHash<=8, NO pacientes), condicionados a los modelos y a una sola partición; exploratorio"}
    return {"sistemas": filas_sist, "por_fold": filas_fold, "contrastes": filas_con, "verificacion_r4_03": verificacion,
            "meta": meta, "_score": score}
