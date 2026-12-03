"""N4 — Trayectorias de entrenamiento: épocas, curvas, sobreajuste/aprendizaje insuficiente y criterios alternativos de época.

Los criterios alternativos se REPRODUCEN sobre las probabilidades por época guardadas. Todos usan, directa o indirectamente,
las etiquetas del fold que luego se evalúa (columna `dependencia_del_fold`): son análisis de SENSIBILIDAD, nunca evidencia
independiente ni base para elegir la época de un sistema nuevo. Las trayectorias terminan en la parada anticipada, que depende
de la pérdida del fold: una época fija solo puede evaluarse limpiamente reentrenando con longitud fija.
"""

from __future__ import annotations

import numpy as np

from src.r4_v2 import bootstrap as B
from src.r4_v2 import metricas as M

from .comun import ARQUITECTURAS, FOLDS, SEMILLAS, f6

METRICAS = ("ap", "roc_auc", "sensibilidad_esp_0.90", "sensibilidad_esp_0.95")
DIRECTA, INDIRECTA = "directa (usa etiquetas del fold)", "indirecta (solo por la parada anticipada)"
EPOCAS_FIJAS = (4, 6, 8, 10)
PRIMARIO = "perdida_sin_ponderar_min"


def _primera_max(v):
    return int(np.argmax(np.asarray(v, dtype=float))) + 1


def pesos_de_clase_fold(part, fold):
    """Pesos de entrenamiento total/(2·n_c) calculados con el conjunto de entrenamiento del fold (como G2)."""
    m = part.fold != fold
    n, n1 = int(m.sum()), int(part.y[m].sum())
    return {0: n / (2 * (n - n1)), 1: n / (2 * n1)}


def trayectoria(corr, w):
    """Series por época del fold retenido recalculadas desde las probabilidades guardadas."""
    n = corr.n_epocas
    y = corr.y
    ap = [M.ap(y, corr.por_epoca[e]) for e in range(1, n + 1)]
    auc = [M.roc_auc(y, corr.por_epoca[e]) for e in range(1, n + 1)]
    pond = []
    for e in range(1, n + 1):
        p = np.clip(corr.por_epoca[e], 1e-12, 1 - 1e-12)
        ww = np.where(y == 1, w[1], w[0])
        nll = -np.where(y == 1, np.log(p), np.log(1 - p))
        pond.append(float(np.sum(ww * nll) / np.sum(ww)))
    return {"ap": ap, "auc": auc, "perdida_ponderada": pond}


def _vector(corr, epocas):
    return np.mean([corr.por_epoca[e] for e in epocas], axis=0)


def criterios(corr, tr):
    """{criterio: (epocas usadas, descripcion, dependencia)} para una corrida."""
    n, e0 = corr.n_epocas, corr.elegida
    vl = corr.historial["val_loss_unweighted"]
    top3 = sorted(range(1, n + 1), key=lambda e: (vl[e - 1], e))[:3]
    c = {
        PRIMARIO: ([e0], "mínimo estricto de la pérdida de validación sin ponderar (criterio de G2)", DIRECTA),
        "perdida_ponderada_min": ([_primera_min_lista(tr["perdida_ponderada"])], "mínimo de la pérdida ponderada con los pesos del fold", DIRECTA),
        "roc_auc_max": ([_primera_max(tr["auc"])], "máximo ROC-AUC del fold (ORÁCULO)", DIRECTA),
        "ap_max": ([_primera_max(tr["ap"])], "máximo AP del fold (ORÁCULO)", DIRECTA),
        "ultima_epoca": ([n], "última época entrenada", INDIRECTA),
        "ventana_pm1_elegida": ([e for e in (e0 - 1, e0, e0 + 1) if 1 <= e <= n], "promedio de probabilidades en épocas e*-1..e*+1", DIRECTA),
        "promedio_3_hasta_elegida": ([e for e in (e0 - 2, e0 - 1, e0) if e >= 1], "promedio de las 3 épocas hasta e* (incluida)", DIRECTA),
        "promedio_3_menor_perdida": (sorted(top3), "promedio de las 3 épocas de menor pérdida sin ponderar", DIRECTA),
    }
    for e in EPOCAS_FIJAS:
        c[f"epoca_fija_{e}"] = ([min(e, n)], f"época fija {e} (o la última si la corrida paró antes)", INDIRECTA)
    return c


def _primera_min_lista(v):
    return int(np.argmin(np.asarray(v, dtype=float))) + 1


def ejecutar(datos, *, n_remuestreos=10000, semilla=20261121, nivel=0.95):
    part, corridas = datos.part, datos.corridas
    y, fold = part.y, part.fold
    # ---- tablas por corrida
    filas_run, series = [], {}
    for (a, s, k), c in sorted(corridas.items()):
        tr = trayectoria(c, pesos_de_clase_fold(part, k))
        series[(a, s, k)] = tr
        n, e0, h = c.n_epocas, c.elegida, c.historial
        vl = h["val_loss_unweighted"]
        sens = c.config["seleccion"].get("sensibilidad_checkpoint", {})
        filas_run.append({
            "arquitectura": a, "semilla": s, "fold": k, "epocas_entrenadas": n, "epoca_elegida": e0, "epocas_tras_la_elegida": n - e0,
            "parada_anticipada": bool(c.config["seleccion"]["parada_anticipada"]),
            "val_loss_min": vl[e0 - 1], "val_loss_ultima": vl[-1], "empeora_tras_minimo": bool(vl[-1] > vl[e0 - 1] + 1e-12),
            "train_loss_en_elegida": h["train_loss"][e0 - 1], "train_loss_ultima": h["train_loss"][-1],
            "ap_elegida": tr["ap"][e0 - 1], "ap_max": max(tr["ap"]), "epoca_ap_max": _primera_max(tr["ap"]),
            "brecha_ap_vs_max": max(tr["ap"]) - tr["ap"][e0 - 1],
            "auc_elegida": tr["auc"][e0 - 1], "auc_max": max(tr["auc"]), "epoca_auc_max": _primera_max(tr["auc"]),
            "elegida_es_ultima_o_temprana(<=3)": bool(e0 == n or e0 <= 3), "ap_sube_despues_de_elegida": bool(_primera_max(tr["ap"]) > e0),
            "epoca_ponderada_min_recalculada": _primera_min_lista(tr["perdida_ponderada"]),
            "epoca_ponderada_min_run_config": sens.get("epoca_perdida_ponderada_minima", ""),
            "epoca_auc_max_run_config": sens.get("epoca_roc_auc_maximo", ""),
            "coincide_con_run_config": bool(sens and sens.get("epoca_perdida_ponderada_minima") == _primera_min_lista(tr["perdida_ponderada"])
                                            and sens.get("epoca_roc_auc_maximo") == _primera_max(tr["auc"]))})
    # ---- curvas por arquitectura (época absoluta y relativa a la elegida)
    curvas, rel = [], []
    metr = {"train_loss": lambda c, t, e: c.historial["train_loss"][e - 1], "val_loss_unweighted": lambda c, t, e: c.historial["val_loss_unweighted"][e - 1],
            "ap": lambda c, t, e: t["ap"][e - 1], "roc_auc": lambda c, t, e: t["auc"][e - 1]}
    for a in ARQUITECTURAS:
        cs = [(c, series[c.clave]) for c in corridas.values() if c.arq == a]
        for nombre_m, fn in metr.items():
            por_e, por_r = {}, {}
            for c, t in cs:
                for e in range(1, c.n_epocas + 1):
                    por_e.setdefault(e, []).append(fn(c, t, e))
                    por_r.setdefault(e - c.elegida, []).append(fn(c, t, e))
            for e, v in sorted(por_e.items()):
                curvas.append({"arquitectura": a, "metrica": nombre_m, "epoca": e, "n_corridas": len(v), "mediana": float(np.median(v)),
                               "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75))})
            for r, v in sorted(por_r.items()):
                if -8 <= r <= 5:
                    rel.append({"arquitectura": a, "metrica": nombre_m, "epoca_relativa": r, "n_corridas": len(v), "mediana": float(np.median(v)),
                                "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75))})
    # ---- resumen por arquitectura (hechos observados; sin interpretación)
    resumen = []
    for a in ARQUITECTURAS:
        f = [r for r in filas_run if r["arquitectura"] == a]
        g = lambda k: [r[k] for r in f]
        resumen.append({"arquitectura": a, "corridas": len(f), "epoca_elegida_mediana": float(np.median(g("epoca_elegida"))),
                        "epoca_elegida_min": min(g("epoca_elegida")), "epoca_elegida_max": max(g("epoca_elegida")),
                        "epocas_entrenadas_mediana": float(np.median(g("epocas_entrenadas"))), "paradas_anticipadas": sum(g("parada_anticipada")),
                        "empeoran_tras_minimo": sum(g("empeora_tras_minimo")), "elegida_ultima_o_temprana": sum(g("elegida_es_ultima_o_temprana(<=3)")),
                        "ap_sube_despues_de_elegida": sum(g("ap_sube_despues_de_elegida")), "brecha_ap_vs_max_media": float(np.mean(g("brecha_ap_vs_max"))),
                        "brecha_ap_vs_max_max": float(np.max(g("brecha_ap_vs_max"))),
                        "coinciden_con_run_config": sum(g("coincide_con_run_config"))})
    # ---- criterios alternativos: OOF por (criterio, arq, semilla)
    oof, desc, cambios = {}, {}, {}
    for (a, s, k), c in corridas.items():
        for nom, (eps, d, dep) in criterios(c, series[(a, s, k)]).items():
            v = oof.setdefault((nom, a, s), np.full(len(part.ids), np.nan))
            v[c.indices] = _vector(c, eps)
            desc[nom] = (d, dep)
            cambios[(nom, a)] = cambios.get((nom, a), 0) + int(eps != [c.elegida])
    for k, v in oof.items():
        if np.isnan(v).any():
            raise ValueError(f"OOF incompleto para {k}")
    gpi, clase, _ = B.indexar_grupos(part.group, y)
    cnt = B.generar_conteos(clase, n_remuestreos, semilla, True)
    preps = {k: M.preparar(y, v) for k, v in oof.items()}
    dist = B.distribuciones(preps, cnt, gpi)
    filas_crit, filas_fold = [], []
    for nom in desc:
        for a in ARQUITECTURAS:
            pt = {m: float(np.mean([M.metricas(y, oof[(nom, a, s)])[m] for s in SEMILLAS])) for m in METRICAS}
            ref = {m: float(np.mean([M.metricas(y, oof[(PRIMARIO, a, s)])[m] for s in SEMILLAS])) for m in METRICAS}
            dap = np.mean([dist[(nom, a, s)]["ap"] for s in SEMILLAS], axis=0) - np.mean([dist[(PRIMARIO, a, s)]["ap"] for s in SEMILLAS], axis=0)
            inf, sup, _ = B.percentiles(dap, nivel)
            fila = {"criterio": nom, "descripcion": desc[nom][0], "dependencia_del_fold": desc[nom][1], "arquitectura": a}
            fila.update({m: pt[m] for m in METRICAS})
            fila.update({"delta_ap_vs_primario": pt["ap"] - ref["ap"], "delta_ap_ic95_inf": inf, "delta_ap_ic95_sup": sup,
                         "corridas_con_epoca_distinta_al_primario": cambios[(nom, a)],
                         "nota": "sensibilidad; no es evidencia independiente; IC descriptivo sin ajuste por multiplicidad"})
            filas_crit.append(fila)
            for k in FOLDS:
                m_ = fold == k
                filas_fold.append({"criterio": nom, "arquitectura": a, "fold": k, "n_positivas": int(y[m_].sum()),
                                   "ap_media_semillas": float(np.mean([M.ap(y[m_], oof[(nom, a, s)][m_]) for s in SEMILLAS]))})
    return {"por_corrida": filas_run, "curvas": curvas, "curvas_relativas": rel, "resumen_arquitectura": resumen,
            "criterios": filas_crit, "criterios_por_fold": filas_fold,
            "meta": {"n_remuestreos": n_remuestreos, "semilla_bootstrap": semilla, "epocas_fijas": list(EPOCAS_FIJAS)}}
