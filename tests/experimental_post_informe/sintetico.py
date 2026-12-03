"""Generador SINTÉTICO de una partición y de 45 corridas tipo G2 (sin datos reales, sin test, sin torch)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ARQS = ("densenet121", "resnet50", "convnext_tiny")
SEMILLAS = (42, 43, 44)
FUERZA = {"densenet121": 1.6, "resnet50": 1.3, "convnext_tiny": 1.0}
CLASES_NEG, CLASE_POS = (0, 1, 2, 3, 4, 6), 7
RC_PAC, RC_DELTA = 5, 0.001
PERDIDA = [1.0, 0.8, 0.6, 0.62, 0.63, 0.64, 0.65, 0.66]      # mínimo en 3; paciencia 5 → para en la época 8


def crear_particion(raiz: Path, n=250, n_pos=25, seed=0) -> tuple[Path, dict]:
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[:n_pos] = 1
    fold = np.empty(n, dtype=int)
    fold[y == 1] = np.arange(n_pos) % 5
    fold[y == 0] = np.arange(n - n_pos) % 5
    orden = rng.permutation(n)
    y, fold = y[orden], fold[orden]
    ids = [str(1000 + i) for i in range(n)]
    group = ids.copy()
    # parejas de imágenes en un mismo grupo (misma clase y mismo fold)
    usados = set()
    for i in range(n):
        for j in range(i + 1, n):
            if i not in usados and j not in usados and y[i] == y[j] and fold[i] == fold[j] and rng.random() < 0.3:
                group[j] = group[i]; usados |= {i, j}
                break
    clase = [CLASE_POS if v else int(rng.choice(CLASES_NEG)) for v in y]
    d = Path(raiz) / "configs" / "splits" / "v2_auto"
    d.mkdir(parents=True, exist_ok=True)
    ruta = d / "cv_folds_phash_le8_v1.csv"
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "image_name", "original_class", "label_v2", "e1_split", "image_path", "group_id", "fold"])
        for i in range(n):
            w.writerow([ids[i], f"{ids[i]}.jpg", clase[i], y[i], "train", f"data/processed/x/train/images/{ids[i]}.jpg", group[i], fold[i]])
    sha = hashlib.sha256(ruta.read_bytes()).hexdigest()
    esperado = {"n_filas": n, "n_negativas": n - n_pos, "n_positivas": n_pos, "minimo_positivas_por_fold": 4}
    return ruta, {"sha": sha, "esperado": esperado, "ids": ids, "y": y, "fold": fold, "group": group}


def _ce(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(np.where(y == 1, np.log(p), np.log(1 - p))))


def crear_corridas(raiz: Path, info: dict, seed=1, perdida=PERDIDA, elegida=3):
    rng = np.random.default_rng(seed)
    ids, y, fold = info["ids"], info["y"], info["fold"]
    n = len(ids)
    latente = rng.normal(size=n)
    raiz_c = Path(raiz) / "results/r4_v2/phash_le8_v1/g2_baseline_v1/completa"
    for a in ARQS:
        for s in SEMILLAS:
            sesgo = rng.normal(scale=0.3, size=n)
            for k in range(5):
                idx = np.flatnonzero(fold == k)
                yk = y[idx]
                d = raiz_c / f"{a}__s{s}__f{k}" / "intento_01"
                d.mkdir(parents=True)
                n_ep = len(perdida)
                filas, probs = [], {}
                for e in range(1, n_ep + 1):
                    calidad = min(e, elegida) / elegida          # sube hasta la época elegida y luego se estanca
                    z = FUERZA[a] * calidad * (2 * yk - 1) * 0.9 + 0.7 * latente[idx] + sesgo[idx] - 2.2 + rng.normal(scale=0.6, size=idx.size)
                    p = (1 / (1 + np.exp(-z))).astype(np.float32)
                    probs[e] = p
                    for i, yy, pp in zip(idx, yk, p):
                        filas.append((e, ids[i], int(yy), repr(float(pp))))
                with open(d / "probabilidades_por_epoca.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f, lineterminator="\n"); w.writerow(["epoch", "image_id", "y_true", "probability_malignant"]); w.writerows(filas)
                with open(d / "predicciones_oof.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f, lineterminator="\n"); w.writerow(["image_id", "y_true", "probability_malignant", "epoca_elegida"])
                    for i, yy, pp in zip(idx, yk, probs[elegida]):
                        w.writerow([ids[i], int(yy), repr(float(pp)), elegida])
                # sensibilidad_checkpoint (cálculo independiente)
                ntr = n - idx.size; n1 = int(y.sum() - yk.sum())
                w0, w1 = ntr / (2 * (ntr - n1)), ntr / (2 * n1)
                pond = []
                for e in range(1, n_ep + 1):
                    pp = np.clip(probs[e].astype(np.float64), 1e-12, 1 - 1e-12)
                    ww = np.where(yk == 1, w1, w0)
                    pond.append(float(np.sum(ww * -np.where(yk == 1, np.log(pp), np.log(1 - pp))) / np.sum(ww)))
                from sklearn.metrics import roc_auc_score, average_precision_score
                aucs = [roc_auc_score(yk, probs[e]) for e in range(1, n_ep + 1)]
                ap = [average_precision_score(yk, probs[e]) for e in range(1, n_ep + 1)]
                hist = {"train_loss": [1.0 - 0.05 * e for e in range(n_ep)], "train_acc": [0.9] * n_ep, "val_loss_unweighted": list(perdida),
                        "val_acc": [0.95] * n_ep, "val_roc_auc": aucs, "val_average_precision": ap}
                (d / "historial.json").write_text(json.dumps(hist), encoding="utf-8")
                rc = {"estado": "completada", "modo": "completa", "invalida_integridad": False, "arquitectura": a, "semilla": s, "fold": k,
                      "id_corrida": f"{a}__s{s}__f{k}", "sha256_bytes_archivo_particion": info["sha"], "epocas_max": 30,
                      "receta": {"early_stopping": {"paciencia": RC_PAC, "min_delta": RC_DELTA}},
                      "seleccion": {"epoca_elegida": elegida, "epocas_entrenadas": n_ep, "parada_anticipada": True,
                                    "sensibilidad_checkpoint": {"epoca_perdida_ponderada_minima": int(np.argmin(pond)) + 1,
                                                                "epoca_roc_auc_maximo": int(np.argmax(aucs)) + 1}}}
                (d / "run_config.json").write_text(json.dumps(rc), encoding="utf-8")
    return raiz_c


def configuracion(info, n_remuestreos=200):
    return {"particion": {"ruta": "configs/splits/v2_auto/cv_folds_phash_le8_v1.csv", "sha256_bytes_archivo": info["sha"], "esperado": info["esperado"]},
            "raiz_completa": "results/r4_v2/phash_le8_v1/g2_baseline_v1/completa",
            "bootstrap": {"n_remuestreos": n_remuestreos, "semilla": 20261121, "nivel": 0.95},
            "n2": {"familia_multiplicidad": 3}}
