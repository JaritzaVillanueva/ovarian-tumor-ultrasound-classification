"""Particiones externa e interna: fold externo k (evaluación), fold interno (k+1) mod 5 (parada y checkpoint), resto = entrenamiento."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.r4_v2.common import GuardError

FOLDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Division:
    k: int
    j: int
    train: np.ndarray        # índices en la partición
    val: np.ndarray          # fold interno
    ext: np.ndarray          # fold externo (no se usa hasta terminar el entrenamiento)


def fold_interno(k: int) -> int:
    if k not in FOLDS:
        raise GuardError(f"fold externo inválido: {k}")
    return (k + 1) % 5


def dividir(fold: np.ndarray, y: np.ndarray, group, k: int) -> Division:
    fold, y = np.asarray(fold), np.asarray(y)
    j = fold_interno(k)
    train = np.flatnonzero((fold != k) & (fold != j))
    val, ext = np.flatnonzero(fold == j), np.flatnonzero(fold == k)
    if len(train) + len(val) + len(ext) != len(fold):
        raise GuardError("la división no cubre la partición")
    if set(train) & set(val) or set(train) & set(ext) or set(val) & set(ext):
        raise GuardError("solape entre entrenamiento, validación interna y fold externo")
    g = np.asarray(group)
    gt, gv, ge = set(g[train]), set(g[val]), set(g[ext])
    if gt & gv or gt & ge or gv & ge:
        raise GuardError("un grupo aparece en más de una división")
    for nombre, idx in (("entrenamiento", train), ("validación interna", val), ("fold externo", ext)):
        if y[idx].sum() == 0 or y[idx].sum() == len(idx):
            raise GuardError(f"{nombre} sin ambas clases")
    return Division(k, j, train, val, ext)


def resumen(fold, y, group) -> list:
    out = []
    for k in FOLDS:
        d = dividir(fold, y, group, k)
        y = np.asarray(y)
        out.append({"k": k, "j": d.j, "n_train": len(d.train), "pos_train": int(y[d.train].sum()), "n_val": len(d.val),
                    "pos_val": int(y[d.val].sum()), "n_ext": len(d.ext), "pos_ext": int(y[d.ext].sum())})
    return out
