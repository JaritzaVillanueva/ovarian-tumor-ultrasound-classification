"""Receta pura (sin torch): calendario de LR, pesos de clase, regla de checkpoint y parada."""

from __future__ import annotations

import math

from src.r4_v2.common import GuardError

PESOS_E2 = (4 / 7, 4.0)          # (w0, w1); razón 7; con 4 positivas + 28 negativas por lote la masa de pérdida es 16/16


def lr_en_paso(paso: int, *, lr_pico: float = 1e-4, lr_min: float = 1e-6, warmup: int = 16, total: int = 320) -> float:
    """Learning rate usado por la actualización número `paso` (1-based, paso global por iteración del bucle de entrenamiento).

    paso 1..warmup:          lr_pico * paso / warmup            (paso 1 = lr_pico/warmup; paso warmup = lr_pico)
    paso warmup+1..total:    lr_min + (lr_pico - lr_min) * 0.5 * (1 + cos(pi * q)),  q = (paso - warmup - 1) / (total - warmup - 1)
                             (paso warmup+1 = lr_pico exactamente; paso total = lr_min exactamente)
    El calendario avanza por iteración (también si GradScaler omite una actualización por gradientes no finitos). Es continuo
    y no creciente tras el calentamiento; los pasos warmup y warmup+1 comparten lr_pico.
    """
    if not (0 < lr_min < lr_pico) or warmup < 1 or total <= warmup + 1:
        raise ValueError("parámetros de calendario inválidos")
    if not 1 <= paso <= total:
        raise ValueError(f"paso {paso} fuera de 1..{total}")
    if paso <= warmup:
        return lr_pico * paso / warmup
    q = (paso - warmup - 1) / (total - warmup - 1)
    return lr_min + (lr_pico - lr_min) * 0.5 * (1.0 + math.cos(math.pi * q))


def multiplicador(paso0: int, **kw) -> float:
    """Multiplicador del LR pico para `train_one_epoch` (que numera los pasos desde 0): lr_en_paso(paso0 + 1) / lr_pico."""
    pico = kw.get("lr_pico", 1e-4)
    return lr_en_paso(paso0 + 1, **kw) / pico


def pesos_e0(y_train) -> tuple:
    """(w0, w1) = total / (2 n_c), como G2, con el conjunto de entrenamiento de la corrida."""
    y = [int(v) for v in y_train]
    n, n1 = len(y), sum(y)
    if n1 == 0 or n1 == n:
        raise GuardError("el entrenamiento debe contener ambas clases")
    return (n / (2 * (n - n1)), n / (2 * n1))


def masa_positiva(w, n_pos: int, n_neg: int) -> float:
    """Fracción de la masa de pérdida (reducción 'mean' ponderada de la CE de PyTorch) que aporta la clase positiva en un lote."""
    den = w[1] * n_pos + w[0] * n_neg
    return 0.0 if den == 0 else w[1] * n_pos / den


class Selector:
    """Regla exacta de checkpoint y parada sobre la pérdida de validación interna SIN ponderar.

    Checkpoint: mínimo estricto (`<`; un empate conserva la época más temprana; sin min_delta).
    Parada: referencia = última pérdida que mejoró la referencia en más de min_delta; contador de épocas sin tal mejora;
    se detiene cuando contador >= paciencia, o al completar epocas_max.
    """

    def __init__(self, paciencia: int = 5, min_delta: float = 0.001, epocas_max: int = 20):
        self.paciencia, self.min_delta, self.epocas_max = int(paciencia), float(min_delta), int(epocas_max)
        self.epoca = 0
        self.mejor = float("inf")
        self.elegida = None
        self.referencia = float("inf")
        self.contador = 0
        self.motivo = None

    def actualizar(self, val_loss: float):
        """Devuelve (guardar, detener)."""
        v = float(val_loss)
        if v != v or v in (float("inf"), float("-inf")):
            raise GuardError("pérdida de validación interna no finita")
        self.epoca += 1
        guardar = v < self.mejor
        if guardar:
            self.mejor, self.elegida = v, self.epoca
        if v < self.referencia - self.min_delta:
            self.referencia, self.contador = v, 0
        else:
            self.contador += 1
        detener = False
        if self.contador >= self.paciencia:
            detener, self.motivo = True, "paciencia"
        elif self.epoca >= self.epocas_max:
            detener, self.motivo = True, "epocas_max"
        return guardar, detener


def simular(val_losses, paciencia=5, min_delta=0.001, epocas_max=20):
    """(época elegida, épocas ejecutadas, motivo) que produciría `Selector` con esa serie."""
    s = Selector(paciencia, min_delta, epocas_max)
    for v in val_losses:
        _, det = s.actualizar(v)
        if det:
            break
    return s.elegida, s.epoca, s.motivo
