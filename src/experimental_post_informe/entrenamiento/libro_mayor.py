"""Libro mayor de intentos (JSONL append-only con encadenamiento SHA-256). Límite duro: solo los intentos planificados pueden iniciarse,
una sola vez cada uno. No hay reintentos ni ampliaciones automáticas."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.r4_v2.common import GuardError

CONFIGURACIONES = ("E0", "E1", "E2")
SEMILLAS = (42, 43, 44)
FOLDS = (0, 1, 2, 3, 4)
ID_HUMO = "humo__E2__s42__f0"


def id_intento(config: str, semilla: int, fold: int) -> str:
    return f"{config}__s{semilla}__f{fold}"


def planificados() -> list:
    """Los 46 intentos: 1 humo (E2, semilla 42, fold 0, ≤ 2 épocas) + 45 corridas completas."""
    lista = [{"id": ID_HUMO, "fase": "humo", "config": "E2", "semilla": 42, "fold": 0}]
    for c in CONFIGURACIONES:
        for s in SEMILLAS:
            for k in FOLDS:
                lista.append({"id": id_intento(c, s, k), "fase": "completa", "config": c, "semilla": s, "fold": k})
    assert len(lista) == 46
    return lista


def _ahora():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class LibroMayor:
    def __init__(self, path):
        self.path = Path(path)

    def _escribir(self, evento: dict, previo: str) -> None:
        evento = {**evento, "t": _ahora(), "sha256_previo": previo}
        linea = json.dumps(evento, sort_keys=True, ensure_ascii=False)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(linea + "\n")

    def leer(self) -> list:
        if not self.path.is_file():
            raise GuardError(f"no existe el libro mayor: {self.path}")
        previo, eventos = "", []
        for n, linea in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            ev = json.loads(linea)
            if ev["sha256_previo"] != previo:
                raise GuardError(f"libro mayor alterado: la cadena se rompe en la línea {n}")
            previo = hashlib.sha256(linea.encode("utf-8")).hexdigest()
            eventos.append(ev)
        self._ultimo = previo
        return eventos

    def crear(self) -> None:
        if self.path.exists():
            raise GuardError(f"el libro mayor ya existe y no se sobrescribe: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        previo = ""
        for p in planificados():
            self._escribir({"evento": "planificada", **p}, previo)
            previo = hashlib.sha256(self.path.read_text(encoding="utf-8").splitlines()[-1].encode("utf-8")).hexdigest()

    def estado(self) -> dict:
        """{id: 'planificada' | 'iniciada' | 'completada' | 'fallida'}; verifica la consistencia."""
        eventos = self.leer()
        est = {}
        for ev in eventos:
            i, e = ev["id"], ev["evento"]
            if e == "planificada":
                if i in est:
                    raise GuardError(f"intento planificado dos veces: {i}")
                est[i] = "planificada"
            elif e == "iniciada":
                if est.get(i) != "planificada":
                    raise GuardError(f"intento iniciado fuera de plan o repetido: {i}")
                est[i] = "iniciada"
            elif e in ("completada", "fallida"):
                if est.get(i) != "iniciada":
                    raise GuardError(f"cierre sin inicio: {i}")
                est[i] = e
            else:
                raise GuardError(f"evento desconocido: {e}")
        if len([i for i, e in est.items() if e != "planificada"]) > 46 or len(est) != 46:
            raise GuardError("el libro mayor excede el límite duro de 46 intentos")
        return est

    def _ultimo_hash(self):
        self.leer()
        return self._ultimo

    def iniciar(self, id_: str, **datos) -> None:
        est = self.estado()
        if id_ not in est:
            raise GuardError(f"intento no planificado (ampliación no autorizada): {id_}")
        if est[id_] != "planificada":
            raise GuardError(f"el intento {id_} ya está {est[id_]}: no se reintenta automáticamente")
        if any(e == "iniciada" for e in est.values()):
            raise GuardError("hay un intento iniciado sin cierre: registre su cierre antes de continuar")
        self._escribir({"evento": "iniciada", "id": id_, "datos": datos}, self._ultimo_hash())

    def cerrar(self, id_: str, estado: str, **datos) -> None:
        if estado not in ("completada", "fallida"):
            raise GuardError("estado de cierre inválido")
        if self.estado().get(id_) != "iniciada":
            raise GuardError(f"el intento {id_} no está iniciado")
        self._escribir({"evento": estado, "id": id_, "datos": datos}, self._ultimo_hash())

    def resumen(self) -> dict:
        est = self.estado()
        out = {}
        for e in est.values():
            out[e] = out.get(e, 0) + 1
        return out
