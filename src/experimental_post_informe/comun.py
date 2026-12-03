"""Constantes, carga de la partición y de las corridas de G2, con verificación N1 integrada (solo lectura)."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.r4_v2 import metricas as M
from src.r4_v2.common import (GuardError, directorio_nuevo, escribir_csv_nuevo, escribir_json_nuevo, exigir_ruta_no_prohibida,
                              ruta_menciona_test, sha256_bytes, sha256_archivo)

ESTUDIO_ID = "post_informe_n1_n4_v1"
LEYENDA = ("ampliación exploratoria posterior al informe entregado; mapeo v2; partición provisional phash_le8_v1; solo desarrollo; "
           "no confirmatoria; no modifica el sistema congelado D-060")
AUTORIZACION = "CONFIRMADO:POST-INFORME-N1-N4"
ARQUITECTURAS = ("densenet121", "resnet50", "convnext_tiny")
ABREV = {"densenet121": "D", "resnet50": "R", "convnext_tiny": "C"}
SEMILLAS = (42, 43, 44)
FOLDS = (0, 1, 2, 3, 4)
MAPEO = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 6: 0, 7: 1}
COLUMNAS_PARTICION = ("image_id", "image_name", "original_class", "label_v2", "e1_split", "image_path", "group_id", "fold")
PREFIJO_SALIDA = "results/experimental_post_informe"
CONFIG_REL = "configs/experimental_post_informe/n1_n4_v1.json"


def cargar_config(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def id_corrida(arq: str, semilla: int, fold: int) -> str:
    return f"{arq}__s{semilla}__f{fold}"


# ---------------------------------------------------------------- partición
@dataclass
class Particion:
    ids: list
    y: np.ndarray
    fold: np.ndarray
    group: list
    clase_original: np.ndarray
    sha256: str
    problemas: list = field(default_factory=list)       # hallazgos bloqueantes de N1 sobre la partición
    filas: list = field(default_factory=list)           # dicts con image_id, image_name, image_path, e1_split, label_v2, fold, group_id

    @property
    def pos(self):
        return {i: n for n, i in enumerate(self.ids)}


def cargar_particion(path, *, sha256_esperado=None, esperado=None, raiz=None) -> Particion:
    """Lee la partición de trabajo; las violaciones se acumulan en `problemas` (N1) salvo las que impiden el análisis."""
    path = Path(path)
    rel = path.relative_to(raiz) if raiz is not None and Path(raiz) in path.parents else path
    exigir_ruta_no_prohibida(rel)
    datos = path.read_bytes()
    sha = sha256_bytes(datos)
    prob = []
    if sha256_esperado and sha != sha256_esperado:
        prob.append(f"sha256 de la partición {sha} difiere del esperado {sha256_esperado}")
    lector = csv.DictReader(io.StringIO(datos.decode("utf-8"), newline=""))
    cols = list(lector.fieldnames or [])
    faltan = [c for c in COLUMNAS_PARTICION if c not in cols]
    if faltan:
        raise GuardError(f"faltan columnas de la partición: {faltan}")
    if "binary_label" in cols or "binary_class" in cols:
        raise GuardError("columnas del mapeo histórico presentes (binary_label/binary_class)")
    filas = list(lector)
    ids = [r["image_id"].strip() for r in filas]
    if len(set(ids)) != len(ids):
        raise GuardError("image_id duplicados en la partición")
    clase = np.array([int(r["original_class"]) for r in filas])
    y = np.array([int(r["label_v2"]) for r in filas], dtype=np.int64)
    fold = np.array([int(r["fold"]) for r in filas], dtype=np.int64)
    group = [r["group_id"].strip() for r in filas]
    if (clase == 5).any():
        prob.append("categoría 5 (ovario normal) presente")
    desconocidas = sorted(set(clase.tolist()) - set(MAPEO))
    if desconocidas:
        raise GuardError(f"categorías desconocidas en la partición: {desconocidas}")
    if not np.array_equal(y, np.array([MAPEO[c] for c in clase.tolist()])):
        prob.append("label_v2 no coincide con el mapeo v2 desde original_class")
    if any(r["e1_split"] not in ("train", "validation") for r in filas) or any(ruta_menciona_test(r["image_path"]) for r in filas):
        prob.append("e1_split fuera de train/validation o image_path con componente 'test'")
    if not set(fold.tolist()) <= set(FOLDS):
        prob.append(f"folds fuera de {FOLDS}")
    por_grupo = {}
    for g, yy, k in zip(group, y.tolist(), fold.tolist()):
        d = por_grupo.setdefault(g, (set(), set()))
        d[0].add(yy)
        d[1].add(k)
    mixtos = [g for g, (ys, ks) in por_grupo.items() if len(ys) > 1]
    cruzan = [g for g, (ys, ks) in por_grupo.items() if len(ks) > 1]
    if mixtos:
        prob.append(f"{len(mixtos)} grupos con más de una clase")
    if cruzan:
        prob.append(f"{len(cruzan)} grupos en más de un fold")
    if esperado:
        for nombre, real in (("n_filas", len(ids)), ("n_negativas", int((y == 0).sum())), ("n_positivas", int((y == 1).sum()))):
            if nombre in esperado and real != esperado[nombre]:
                prob.append(f"{nombre}: {real} != esperado {esperado[nombre]}")
        for k in FOLDS:
            if int(y[fold == k].sum()) < esperado.get("minimo_positivas_por_fold", 0):
                prob.append(f"fold {k} con menos de {esperado['minimo_positivas_por_fold']} positivas")
    filas_d = [{"image_id": i, "image_name": r["image_name"].strip(), "image_path": r["image_path"].strip(), "e1_split": r["e1_split"],
                "label_v2": int(yy), "fold": int(k), "group_id": g} for i, r, yy, k, g in zip(ids, filas, y.tolist(), fold.tolist(), group)]
    return Particion(ids, y, fold, group, clase, sha, prob, filas_d)


# ---------------------------------------------------------------- corridas
def leer_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@dataclass
class Corrida:
    arq: str
    semilla: int
    fold: int
    dir: Path
    config: dict
    indices: np.ndarray            # posición en la partición de las imágenes del fold, en el orden del archivo
    y: np.ndarray
    oof: np.ndarray                # float64 con valores float32 exactos
    por_epoca: dict                # {época: vector float64, mismo orden que `indices`}
    historial: dict

    @property
    def clave(self):
        return (self.arq, self.semilla, self.fold)

    @property
    def n_epocas(self):
        return len(self.por_epoca)

    @property
    def elegida(self):
        return int(self.config["seleccion"]["epoca_elegida"])


def _simular_parada(val_loss, paciencia, min_delta):
    ref, c = float("inf"), 0
    for i, v in enumerate(val_loss, start=1):
        if v < ref - min_delta:
            ref, c = v, 0
        else:
            c += 1
            if c >= paciencia:
                return i
    return None


def _primera_min(valores):
    mejor, e = float("inf"), None
    for i, v in enumerate(valores, start=1):
        if v < mejor:
            mejor, e = v, i
    return e


def cargar_corrida(raiz_completa, part: Particion, arq, semilla, fold, filas_n1: list):
    """Carga una corrida y anota en `filas_n1` cada verificación. Devuelve Corrida o None si no es utilizable."""
    rid = id_corrida(arq, semilla, fold)
    dir_c = Path(raiz_completa) / rid

    def anotar(chequeo, ok, detalle="", bloqueante=True):
        filas_n1.append({"id_corrida": rid, "chequeo": chequeo, "ok": bool(ok), "bloqueante": bloqueante, "detalle": str(detalle)})
        return ok

    intentos = sorted(dir_c.glob("intento_*")) if dir_c.is_dir() else []
    estados = {}
    for p in intentos:
        rc = p / "run_config.json"
        estados[p.name] = json.loads(rc.read_text(encoding="utf-8")).get("estado") if rc.is_file() else "fallo_tecnico"
    completados = [p for p in intentos if estados[p.name] == "completada"]
    if not anotar("un_solo_intento_completado", len(completados) == 1, f"intentos={estados}"):
        return None
    d = completados[0]
    rc = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    ok = (rc.get("modo") == "completa" and rc.get("invalida_integridad") is False and rc.get("arquitectura") == arq
          and rc.get("semilla") == semilla and rc.get("fold") == fold and rc.get("id_corrida") == rid)
    ok &= anotar("run_config_valido", ok, f"modo={rc.get('modo')} invalida={rc.get('invalida_integridad')} id={rc.get('id_corrida')}")
    ok &= anotar("misma_particion", rc.get("sha256_bytes_archivo_particion") == part.sha256, rc.get("sha256_bytes_archivo_particion"))
    archivos = {n: d / n for n in ("predicciones_oof.csv", "probabilidades_por_epoca.csv", "historial.json")}
    if not anotar("archivos_presentes", all(p.is_file() for p in archivos.values()), [n for n, p in archivos.items() if not p.is_file()]):
        return None
    if not ok:
        return None
    pos = part.pos
    esperados = [i for i, k in zip(part.ids, part.fold.tolist()) if k == fold]
    oof_f = leer_csv(archivos["predicciones_oof.csv"])
    ids_o = [r["image_id"] for r in oof_f]
    ok_ids = len(ids_o) == len(set(ids_o)) and set(ids_o) == set(esperados)
    if not anotar("oof_imagenes_del_fold_una_vez", ok_ids, f"{len(ids_o)} filas; esperadas {len(esperados)}"):
        return None
    idx = np.array([pos[i] for i in ids_o])
    y = np.array([int(r["y_true"]) for r in oof_f])
    p = np.array([float(r["probability_malignant"]) for r in oof_f], dtype=np.float32).astype(np.float64)
    anotar("oof_etiquetas_igual_label_v2", np.array_equal(y, part.y[idx]))
    anotar("oof_probabilidades_validas", np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
    elegida = int(rc["seleccion"]["epoca_elegida"])
    anotar("oof_epoca_elegida_coincide", {int(r["epoca_elegida"]) for r in oof_f} == {elegida}, elegida)
    # probabilidades por época
    por, bien = {}, True
    for r in leer_csv(archivos["probabilidades_por_epoca.csv"]):
        por.setdefault(int(r["epoch"]), {"id": [], "y": [], "p": []})
        e = por[int(r["epoch"])]
        e["id"].append(r["image_id"]); e["y"].append(int(r["y_true"])); e["p"].append(float(r["probability_malignant"]))
    n = int(rc["seleccion"]["epocas_entrenadas"])
    anotar("epocas_completas_1_a_n", sorted(por) == list(range(1, n + 1)), f"épocas={sorted(por)[:3]}..{max(por) if por else None}; n={n}")
    if sorted(por) != list(range(1, n + 1)):
        return None
    mapa_o = {i: k for k, i in enumerate(ids_o)}
    por_epoca = {}
    for e, d_e in por.items():
        if len(d_e["id"]) != len(ids_o) or set(d_e["id"]) != set(ids_o) or len(set(d_e["id"])) != len(d_e["id"]):
            bien = False
            break
        v = np.empty(len(ids_o))
        for i, pp in zip(d_e["id"], np.array(d_e["p"], dtype=np.float32).astype(np.float64)):
            v[mapa_o[i]] = pp
        if not np.array_equal(np.array([d_e["y"][d_e["id"].index(i)] for i in ids_o[:3]]), y[:3]):
            bien = False
            break
        por_epoca[e] = v
    anotar("epocas_mismas_imagenes_que_oof", bien)
    if not bien:
        return None
    anotar("oof_igual_probabilidad_de_la_epoca_elegida", np.array_equal(por_epoca[elegida], p), bloqueante=True)
    hist = json.loads(archivos["historial.json"].read_text(encoding="utf-8"))
    vl = hist["val_loss_unweighted"]
    anotar("historial_longitud", len(vl) == n and all(len(hist[k]) == n for k in ("val_average_precision", "val_roc_auc", "train_loss")))
    anotar("elegida_es_minimo_estricto_de_val_loss_unweighted", _primera_min(vl) == elegida, f"min en {_primera_min(vl)}; elegida {elegida}")
    rec = rc["receta"]["early_stopping"]
    parada = _simular_parada(vl, rec["paciencia"], rec["min_delta"])
    anotar("historial_sigue_regla_de_parada", (parada == n) if parada is not None else (n == int(rc["epocas_max"])), f"parada simulada={parada}; n={n}")
    # advertencia no bloqueante: AP del historial vs recalculado
    ap_dif = max((abs((hist["val_average_precision"][e - 1] or 0.0) - M.ap(y, por_epoca[e])) for e in range(1, n + 1)), default=0.0)
    anotar("advertencia_ap_historial_vs_recalculado", ap_dif < 1e-5, f"dif máx={ap_dif:.2e}", bloqueante=False)
    return Corrida(arq, semilla, fold, d, rc, idx, y, p, por_epoca, hist)


@dataclass
class Datos:
    part: Particion
    corridas: dict                 # {(arq, semilla, fold): Corrida}
    prob: dict                     # {(arq, semilla): vector (n,) OOF}
    filas_n1: list
    ok: bool


def cargar_datos(raiz_completa, part: Particion, arquitecturas=ARQUITECTURAS, semillas=SEMILLAS, folds=FOLDS) -> Datos:
    exigir_ruta_no_prohibida(Path(raiz_completa).as_posix().split("results/")[-1] if "results/" in Path(raiz_completa).as_posix() else raiz_completa)
    filas = []
    for pr in part.problemas:
        filas.append({"id_corrida": "particion", "chequeo": "particion", "ok": False, "bloqueante": True, "detalle": pr})
    if not part.problemas:
        filas.append({"id_corrida": "particion", "chequeo": "particion_verificada", "ok": True, "bloqueante": True, "detalle": part.sha256})
    corridas = {}
    for a in arquitecturas:
        for s in semillas:
            for k in folds:
                c = cargar_corrida(raiz_completa, part, a, s, k, filas)
                if c is not None:
                    corridas[c.clave] = c
    prob = {}
    for a in arquitecturas:
        for s in semillas:
            v, visto = np.full(len(part.ids), np.nan), np.zeros(len(part.ids), dtype=int)
            for k in folds:
                c = corridas.get((a, s, k))
                if c is not None:
                    v[c.indices] = c.oof
                    visto[c.indices] += 1
            ok = bool((visto == 1).all())
            filas.append({"id_corrida": f"{a}__s{s}", "chequeo": "oof_820_una_vez_por_imagen", "ok": ok, "bloqueante": True,
                          "detalle": f"imágenes cubiertas={int((visto == 1).sum())}/{len(part.ids)}"})
            if ok:
                prob[(a, s)] = v
    ok_total = all(f["ok"] for f in filas if f["bloqueante"])
    return Datos(part, corridas, prob, filas, ok_total)


def exigir_datos(datos: Datos) -> None:
    if not datos.ok:
        malas = [f for f in datos.filas_n1 if f["bloqueante"] and not f["ok"]][:5]
        raise GuardError(f"N1 bloqueante: {len(malas)}+ verificaciones fallidas, p. ej. {malas}")


# ---------------------------------------------------------------- utilidades de salida
def preparar_salida(raiz, destino) -> Path:
    raiz = Path(raiz).resolve()
    destino = Path(destino).resolve()
    permitido = (raiz / PREFIJO_SALIDA).resolve()
    if destino != permitido and permitido not in destino.parents:
        raise GuardError(f"la salida debe estar dentro de {PREFIJO_SALIDA}/")
    if ruta_menciona_test(destino.relative_to(raiz)):
        raise GuardError("la salida contiene un componente 'test'")
    return directorio_nuevo(destino)


def f6(x):
    """Texto exacto y legible de un float para CSV."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return repr(float(x))
