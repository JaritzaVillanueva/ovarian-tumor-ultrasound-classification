"""Muestreador de lotes balanceados de E2 (numpy; sin torch).

Lote = `pos_por_lote` positivas + `neg_por_lote` negativas; `lotes` lotes por época (sin lote parcial).
Negativas: permutación nueva por época, SIN reemplazo, se consumen `lotes * neg_por_lote`.
Positivas: flujo de ciclos completos (permutaciones) consecutivos; dentro de un ciclo no hay reemplazo; al cruzar el borde entre ciclos
se reordena el inicio del ciclo nuevo para que ninguna positiva se repita dentro del mismo lote (el ciclo conserva todos sus elementos).
Reproducible: `numpy.random.SeedSequence([semilla, época])`. Los índices repetidos son accesos independientes al conjunto de datos,
por lo que cada aparición recibe aumentaciones aleatorias independientes.
"""

from __future__ import annotations

import hashlib

import numpy as np

from src.r4_v2.common import GuardError


class MuestreadorBalanceado:
    def __init__(self, indices_pos, indices_neg, semilla: int, pos_por_lote: int = 4, neg_por_lote: int = 28, lotes: int = 16):
        self.pos = [int(i) for i in indices_pos]
        self.neg = [int(i) for i in indices_neg]
        self.semilla, self.k, self.m, self.lotes = int(semilla), int(pos_por_lote), int(neg_por_lote), int(lotes)
        if set(self.pos) & set(self.neg):
            raise GuardError("un índice no puede ser positivo y negativo")
        if len(self.pos) < 2 * self.k:
            raise GuardError("muy pocas positivas para formar lotes sin duplicados")
        if len(self.neg) < self.lotes * self.m:
            raise GuardError(f"negativas insuficientes: {len(self.neg)} < {self.lotes * self.m} (muestreo sin reemplazo por época)")
        self._epoca = 1

    def set_epoca(self, epoca: int) -> None:
        self._epoca = int(epoca)

    def __len__(self):
        return self.lotes

    def __iter__(self):
        yield from self.lotes_de_epoca(self._epoca)

    def lotes_de_epoca(self, epoca: int) -> list:
        rng = np.random.default_rng(np.random.SeedSequence([self.semilla, int(epoca)]))
        neg = [int(i) for i in rng.permutation(self.neg)[: self.lotes * self.m]]
        ciclo, ptr, lotes = None, 0, []
        for b in range(self.lotes):
            lote_pos = []
            while len(lote_pos) < self.k:
                if ciclo is None or ptr >= len(ciclo):
                    ciclo, ptr = [int(i) for i in rng.permutation(self.pos)], 0
                    necesarias = self.k - len(lote_pos)
                    for i in range(necesarias):                              # sin repetidos dentro del lote en el borde del ciclo
                        if ciclo[i] in lote_pos:
                            j = next(j for j in range(necesarias, len(ciclo)) if ciclo[j] not in lote_pos and ciclo[j] not in ciclo[:necesarias])
                            ciclo[i], ciclo[j] = ciclo[j], ciclo[i]
                lote_pos.append(ciclo[ptr])
                ptr += 1
            lote = lote_pos + neg[b * self.m:(b + 1) * self.m]
            lotes.append([int(i) for i in rng.permutation(lote)])
        return lotes

    def huella(self, epoca: int) -> str:
        """SHA-256 de la secuencia de índices de la época (para el registro de reproducibilidad)."""
        h = hashlib.sha256()
        for lote in self.lotes_de_epoca(epoca):
            h.update((",".join(map(str, lote)) + "\n").encode())
        return h.hexdigest()
