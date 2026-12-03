"""N3 — Complementariedad entre arquitecturas: correlación de puntajes, errores comunes y detecciones exclusivas a especificidades
comparables (no solo 0.5). Los umbrales se fijan por especificidad sobre el propio OOF: son descriptivos, NO umbrales operativos."""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
from scipy.stats import rankdata

from src.r4_v2 import metricas as M

from .comun import ABREV, ARQUITECTURAS, SEMILLAS, f6
from .n2_ensambles import nombre, puntaje, sistemas

ESPECIFICIDADES = (0.90, 0.95, 0.99)


def umbral_por_especificidad(y, score, esp):
    """Umbral t tal que la predicción positiva es `score > t` y los falsos positivos son ≤ floor((1-esp)·N_neg). Devuelve (t, FP_permitidos)."""
    neg = np.sort(np.asarray(score)[np.asarray(y) == 0])[::-1]
    k = int(np.floor((1 - esp) * neg.size + 1e-9))
    return float(neg[k]), k


def pred_a_especificidad(y, score, esp):
    t, k = umbral_por_especificidad(y, score, esp)
    return np.asarray(score) > t, t, k


def p_binomial_exacto(a, b):
    """Prueba de signos exacta bilateral para discordantes (a, b); descriptiva, sin ajuste por multiplicidad."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return float(min(1.0, 2 * p))


def correlaciones(y, q: dict):
    out = []
    y = np.asarray(y)
    for a, b in itertools.combinations(q, 2):
        for sub, m in (("todas", np.ones(y.size, bool)), ("positivas", y == 1), ("negativas", y == 0)):
            x1, x2 = q[a][m], q[b][m]
            lx = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
            out.append({"par": f"{ABREV[a]}-{ABREV[b]}", "subconjunto": sub, "n": int(m.sum()),
                        "pearson": float(np.corrcoef(x1, x2)[0, 1]), "pearson_logit": float(np.corrcoef(lx(x1), lx(x2))[0, 1]),
                        "spearman": float(np.corrcoef(rankdata(x1), rankdata(x2))[0, 1])})
    return out


def complementariedad(y, q: dict, especificidades=ESPECIFICIDADES):
    """Por especificidad y por par: detecciones comunes/exclusivas de positivas, falsos positivos comunes y cota de unión."""
    y = np.asarray(y)
    filas, ninguna = [], []
    for esp in especificidades:
        pred, ths = {}, {}
        for a in q:
            pred[a], ths[a], _ = pred_a_especificidad(y, q[a], esp)
        for a in q:
            tp = int((pred[a] & (y == 1)).sum()); fp = int((pred[a] & (y == 0)).sum())
            filas.append({"especificidad_nominal": esp, "tipo": "individual", "grupo": ABREV[a], "umbral": ths[a], "tp": tp, "fp": fp,
                          "sensibilidad": tp / (y == 1).sum(), "detectadas_exclusivas": "", "p_signos_exacto": ""})
        for a, b in itertools.combinations(q, 2):
            pa, pb = pred[a] & (y == 1), pred[b] & (y == 1)
            both, sa, sb = int((pa & pb).sum()), int((pa & ~pb).sum()), int((pb & ~pa).sum())
            union = int((pa | pb).sum()); ninguna_ab = int(((y == 1) & ~pa & ~pb).sum())
            fa, fb = pred[a] & (y == 0), pred[b] & (y == 0)
            filas.append({"especificidad_nominal": esp, "tipo": "par", "grupo": f"{ABREV[a]}-{ABREV[b]}", "umbral": "", "tp": union,
                          "fp": int((fa | fb).sum()), "sensibilidad": union / (y == 1).sum(),
                          "detectadas_exclusivas": f"ambas={both};solo_{ABREV[a]}={sa};solo_{ABREV[b]}={sb};ninguna={ninguna_ab};"
                                                  f"FP_comunes={int((fa & fb).sum())};jaccard_TP={both / union if union else float('nan'):.4f}",
                          "p_signos_exacto": p_binomial_exacto(sa, sb)})
        todas = np.logical_or.reduce([pred[a] for a in q])
        ningun = (y == 1) & ~todas
        filas.append({"especificidad_nominal": esp, "tipo": "union_tres", "grupo": "D|R|C", "umbral": "", "tp": int((todas & (y == 1)).sum()),
                      "fp": int((todas & (y == 0)).sum()), "sensibilidad": float((todas & (y == 1)).sum() / (y == 1).sum()),
                      "detectadas_exclusivas": f"positivas_no_detectadas_por_ninguna={int(ningun.sum())}", "p_signos_exacto": ""})
        ninguna.append((esp, np.flatnonzero(ningun)))
    return filas, ninguna


def ganadas_perdidas(y, score_ref, score_sis, especificidades=ESPECIFICIDADES):
    """Positivas ganadas/perdidas por el sistema frente a la referencia a cada especificidad (umbrales por especificidad en cada uno)."""
    y = np.asarray(y)
    out = []
    for esp in especificidades:
        pr, _, _ = pred_a_especificidad(y, score_ref, esp)
        ps, _, _ = pred_a_especificidad(y, score_sis, esp)
        g, p = int((ps & ~pr & (y == 1)).sum()), int((pr & ~ps & (y == 1)).sum())
        out.append({"especificidad_nominal": esp, "ganadas": g, "perdidas": p, "neto": g - p,
                    "sens_ref": float((pr & (y == 1)).sum() / (y == 1).sum()), "sens_sistema": float((ps & (y == 1)).sum() / (y == 1).sum()),
                    "p_signos_exacto": p_binomial_exacto(g, p)})
    return out


def ejecutar(prob: dict, y, ids, fold):
    y = np.asarray(y)
    q = {a: puntaje(prob, (a,)) for a in ARQUITECTURAS}                 # ensamble de 3 semillas por arquitectura
    corr = correlaciones(y, q)
    comp, ninguna = complementariedad(y, q)
    # semillas dentro de una arquitectura (referencia de ruido): correlación media entre semillas
    intra = []
    for a in ARQUITECTURAS:
        for s1, s2 in itertools.combinations(SEMILLAS, 2):
            intra.append({"arquitectura": a, "par_semillas": f"{s1}-{s2}", "spearman": float(np.corrcoef(rankdata(prob[(a, s1)]), rankdata(prob[(a, s2)]))[0, 1])})
    gp = []
    for c in sistemas():
        if c == ("densenet121",):
            continue
        for r in ganadas_perdidas(y, q["densenet121"], puntaje(prob, c)):
            gp.append({"sistema": nombre(c), **r})
    persistentes = []
    for esp, idx in ninguna:
        for i in idx:
            persistentes.append({"especificidad_nominal": esp, "image_id": ids[i], "fold": int(fold[i]),
                                 "puntaje_D": q["densenet121"][i], "puntaje_R": q["resnet50"][i], "puntaje_C": q["convnext_tiny"][i]})
    # a 0.5 (continuidad con el informe)
    a05 = [{"arquitectura": a, **{k: v for k, v in M.metricas(y, q[a]).items() if k in ("sensibilidad_05", "especificidad_05", "tp_05", "fp_05", "fn_05")}} for a in ARQUITECTURAS]
    return {"correlaciones": corr, "complementariedad": comp, "correlacion_entre_semillas": intra, "ganadas_perdidas_vs_D": gp,
            "positivas_no_detectadas_por_ninguna": persistentes, "umbral_05": a05}
