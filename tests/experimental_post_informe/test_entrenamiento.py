"""Pruebas sintéticas (sin datos reales, sin test, sin torch) del módulo E0–E2."""
import copy
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.experimental_post_informe import comun as C
from src.experimental_post_informe.entrenamiento import analisis_e as A
from src.experimental_post_informe.entrenamiento import ejecutar_e as X
from src.experimental_post_informe.entrenamiento import integridad as I
from src.experimental_post_informe.entrenamiento import libro_mayor as L
from src.experimental_post_informe.entrenamiento import particion_interna as P
from src.experimental_post_informe.entrenamiento import receta as R
from src.experimental_post_informe.entrenamiento.muestreador import MuestreadorBalanceado
from src.r4_v2.common import GuardError

from . import sintetico as S

RAIZ = Path(__file__).resolve().parents[2]
CFG = json.loads((RAIZ / I.CONFIG_REL).read_text(encoding="utf-8"))


# ---------- E1: calendario de LR ----------
def test_lr_extremos_y_continuidad():
    assert R.lr_en_paso(1) == pytest.approx(1e-4 / 16)           # primer LR 6.25e-6
    assert R.lr_en_paso(16) == pytest.approx(1e-4)
    assert R.lr_en_paso(17) == pytest.approx(1e-4)               # inicio del coseno = pico
    assert R.lr_en_paso(320) == pytest.approx(1e-6)              # último paso = mínimo
    lr = [R.lr_en_paso(s) for s in range(1, 321)]
    assert all(b > a for a, b in zip(lr[:15], lr[1:16]))          # warmup estrictamente creciente
    assert all(b <= a + 1e-18 for a, b in zip(lr[16:], lr[17:]))  # coseno no creciente
    assert max(abs(b - a) for a, b in zip(lr, lr[1:])) <= 1e-4 / 16 + 1e-12   # sin saltos mayores al incremento de warmup
    assert min(lr[:16]) == pytest.approx(6.25e-6) and lr[-1] == min(lr[16:])
    assert R.multiplicador(0) == pytest.approx(1 / 16) and R.multiplicador(319) == pytest.approx(0.01)


def test_lr_formula_punto_medio():
    q = (160 - 17) / 303
    assert R.lr_en_paso(160) == pytest.approx(1e-6 + 9.9e-5 * 0.5 * (1 + math.cos(math.pi * q)))


# ---------- Selector ----------
def g2_ref(losses, pac=5, md=0.001, cap=20):
    mejor, ref, c, el = math.inf, math.inf, 0, None
    for e, v in enumerate(losses[:cap], 1):
        if v < mejor:
            mejor, el = v, e
        if v < ref - md:
            ref, c = v, 0
        else:
            c += 1
        if c >= pac:
            return el, e
    return el, min(len(losses), cap)


def test_selector_contra_simulacion_independiente():
    rng = np.random.default_rng(0)
    casos = [[1, .9, .8, .8, .8, .8, .8, .8], [1.0, .9995, .999, .9985, .998, .9975, .997, .9965], [.5] * 30,
             list(np.linspace(1, 0.1, 40)), list(rng.uniform(.3, .6, 40))] + [list(rng.uniform(.2, 1, 25)) for _ in range(30)]
    for l in casos:
        s = R.Selector(5, 0.001, 20)
        det, e = False, 0
        for e, v in enumerate(l, 1):
            _, det = s.actualizar(v)
            if det:
                break
        el, fin = g2_ref(l)
        assert (s.elegida, s.epoca) == (el, fin), l[:5]


def test_selector_empate_conserva_primera():
    s = R.Selector(5, 0.001, 20)
    g = [s.actualizar(v)[0] for v in (0.5, 0.5, 0.4, 0.4)]
    assert g == [True, False, True, False] and s.elegida == 3


# ---------- pesos ----------
def test_pesos_y_masa():
    y = np.array([1] * 22 + [0] * 470)
    w0, w1 = R.pesos_e0(y)
    assert (w0, w1) == pytest.approx((492 / (2 * 470), 492 / (2 * 22)))
    assert R.PESOS_E2 == (4 / 7, 4.0)
    assert R.masa_positiva(R.PESOS_E2, 4, 28) == pytest.approx(0.5)


# ---------- E2: muestreador ----------
def _mu(semilla=42, npos=23, nneg=469):
    return MuestreadorBalanceado(list(range(npos)), list(range(1000, 1000 + nneg)), semilla)


def test_muestreador_composicion_reproducible_y_sin_duplicados():
    mu = _mu()
    for e in range(1, 61):
        lotes = mu.lotes_de_epoca(e)
        assert len(lotes) == 16 and all(len(b) == 32 for b in lotes)
        assert lotes == _mu().lotes_de_epoca(e)
        for b in lotes:
            pos = [i for i in b if i < 1000]
            assert len(pos) == 4 and len(set(pos)) == 4
            assert len([i for i in b if i >= 1000]) == 28
        neg = [i for b in lotes for i in b if i >= 1000]
        assert len(set(neg)) == 448                                    # sin reemplazo en la época
        usos = Counter(i for b in lotes for i in b if i < 1000)
        assert sum(usos.values()) == 64 and set(usos.values()) <= {2, 3} and len(usos) == 23
    assert mu.lotes_de_epoca(1) != mu.lotes_de_epoca(2) and mu.lotes_de_epoca(1) != _mu(43).lotes_de_epoca(1)


@pytest.mark.parametrize("npos", [22, 23, 24, 8])
def test_muestreador_bordes_de_ciclo(npos):
    mu = MuestreadorBalanceado(list(range(npos)), list(range(1000, 1500)), 7)
    for e in range(1, 100):
        for b in mu.lotes_de_epoca(e):
            pos = [i for i in b if i < 1000]
            assert len(set(pos)) == 4


def test_muestreador_rechaza_insuficientes():
    with pytest.raises(GuardError):
        MuestreadorBalanceado(list(range(5)), list(range(1000, 1100)), 1)


def test_pasos_iguales_en_las_tres_configuraciones():
    assert CFG["receta_comun"]["pasos_por_epoca"] == 16 and len(_mu()) == 16
    n_train = 492
    assert math.ceil(n_train / CFG["receta_comun"]["batch_size"]) == 16        # E0/E1: 15 lotes de 32 + 1 de 12


# ---------- particiones ----------
def test_particion_interna_y_externa(tmp_path):
    _, info = S.crear_particion(tmp_path, n=820, n_pos=38, seed=3)
    res = P.resumen(info["fold"], info["y"], info["group"])
    assert [r["j"] for r in res] == [1, 2, 3, 4, 0]
    assert all(r["n_train"] + r["n_val"] + r["n_ext"] == 820 and 155 <= r["n_val"] <= 165 for r in res)   # la partición sintética no es exactamente 164 por fold
    assert sum(r["pos_train"] + r["pos_val"] + r["pos_ext"] for r in res) == 38 * 5
    assert [r["pos_ext"] for r in res] == [8, 8, 8, 7, 7]
    with pytest.raises(GuardError):
        P.fold_interno(7)


# ---------- libro mayor ----------
def test_libro_mayor(tmp_path):
    assert len(L.planificados()) == 46 and len({p["id"] for p in L.planificados()}) == 46
    lm = L.LibroMayor(tmp_path / "l.jsonl")
    lm.crear()
    with pytest.raises(GuardError):
        lm.crear()
    with pytest.raises(GuardError):
        lm.iniciar("E0__s99__f0")                                     # no planificado
    lm.iniciar("E0__s42__f0")
    with pytest.raises(GuardError):
        lm.iniciar("E0__s42__f1")                                     # hay uno abierto
    lm.cerrar("E0__s42__f0", "fallida", motivo="x")
    with pytest.raises(GuardError):
        lm.iniciar("E0__s42__f0")                                     # sin reintento
    lm.iniciar("E0__s42__f1"); lm.cerrar("E0__s42__f1", "completada")
    assert lm.resumen() == {"planificada": 44, "fallida": 1, "completada": 1}
    txt = (tmp_path / "l.jsonl").read_text(encoding="utf-8").replace('"E0__s42__f1"', '"E0__s42__f2"', 1)
    (tmp_path / "l.jsonl").write_text(txt, encoding="utf-8")
    with pytest.raises(GuardError):
        lm.estado()


# ---------- guardas ----------
def test_autorizacion_y_rutas():
    assert I.exigir_autorizacion("CONFIRMADO:D-091")
    for malo in (None, "", "si", "CONFIRMADO:D-1"):
        with pytest.raises(GuardError):
            I.exigir_autorizacion(malo)
    with pytest.raises(GuardError):
        I.exigir_ruta_sin_test("data/processed/x/test/images/1.jpg")


# ---------- orquestación con backend falso ----------
class Falso:
    def __init__(self, ctx, falla=False, log=None):
        self.ctx, self.falla, self.log, self.e = ctx, falla, log if log is not None else [], 0

    def preparar(self): self.log.append("preparar")
    def fijar_epoca(self, e): self.e = e; self.log.append(f"epoca{e}")
    def entrenar_epoca(self, e):
        if self.falla and e == 2:
            raise RuntimeError("cuda out of memory")
        return 0.5, 0.8, 1e-4
    def validar_interna(self):
        n = len(self.ctx["ids_val"]); y = np.zeros(n, int); y[:5] = 1
        return [0.6, 0.5, 0.4, 0.45, 0.45, 0.45, 0.45, 0.45][self.e - 1], 0.8, y, np.full(n, .3)
    def guardar_checkpoint(self, p): Path(p).write_bytes(b"ck%d" % self.e); self.log.append("guardar")
    def cargar_checkpoint(self, p): self.log.append("cargar")
    def predecir_externo(self):
        self.log.append("EXTERNO")
        y = np.asarray(self.ctx["y_ext"]); return self.ctx["ids_ext"], y, np.where(y == 1, .7, .2)
    def recursos(self): return {"memoria_maxima_asignada_bytes": None}


@pytest.fixture()
def entorno(tmp_path):
    ruta, info = S.crear_particion(tmp_path, n=820, n_pos=38, seed=3)
    cfg = copy.deepcopy(CFG)
    cfg["particion"] = {"ruta": ruta.relative_to(tmp_path).as_posix(), "sha256_bytes_archivo": info["sha"]}
    part = C.cargar_particion(ruta, sha256_esperado=info["sha"], esperado=info["esperado"], raiz=tmp_path)
    assert not part.problemas
    lm = L.LibroMayor(tmp_path / "libro.jsonl"); lm.crear()
    return tmp_path, cfg, part, lm


def test_fase_humo_y_completa_con_backend_falso(entorno):
    root, cfg, part, lm = entorno
    log = []
    with pytest.raises(GuardError):                                    # completa exige humo previo
        X.ejecutar_fase(root, cfg, part, lm, fase="completa", config_nombre="E0", fabrica_backend=lambda c: Falso(c, log=log), autorizacion="CONFIRMADO:D-091")
    assert X.ejecutar_fase(root, cfg, part, lm, fase="humo", config_nombre="E2", fabrica_backend=lambda c: Falso(c, log=log), autorizacion="CONFIRMADO:D-091") == [L.ID_HUMO]
    assert log.count("EXTERNO") == 1 and log.index("EXTERNO") > log.index("cargar") > max(i for i, v in enumerate(log) if v == "guardar")
    assert "epoca3" not in log                                          # humo = 2 épocas
    hechas = X.ejecutar_fase(root, cfg, part, lm, fase="completa", config_nombre="E0", fabrica_backend=lambda c: Falso(c), autorizacion="CONFIRMADO:D-092")
    assert len(hechas) == 15
    d = root / X.SALIDA_REL / "completa" / "E0__s42__f0"
    rc = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    assert rc["epoca_elegida"] == 3 and rc["motivo_parada"] and rc["acceso_test"] == "ninguno" and rc["n_train"] + rc["n_val_interna"] + rc["n_ext"] == 820
    assert rc["fold_interno"] == 1
    assert X.ejecutar_fase(root, cfg, part, lm, fase="completa", config_nombre="E0", fabrica_backend=lambda c: Falso(c), autorizacion="CONFIRMADO:D-092") == []   # idempotente
    assert lm.resumen()["completada"] == 16


def test_fallo_detiene_sin_reintento(entorno):
    root, cfg, part, lm = entorno
    X.ejecutar_fase(root, cfg, part, lm, fase="humo", config_nombre="E2", fabrica_backend=lambda c: Falso(c), autorizacion="CONFIRMADO:D-091")
    n = {"i": 0}
    def fab(c):
        n["i"] += 1
        return Falso(c, falla=(n["i"] == 3))
    with pytest.raises(X.FaseDetenida):
        X.ejecutar_fase(root, cfg, part, lm, fase="completa", config_nombre="E1", fabrica_backend=fab, autorizacion="CONFIRMADO:D-092")
    assert n["i"] == 3 and lm.resumen()["fallida"] == 1 and lm.resumen()["completada"] == 3
    with pytest.raises(GuardError):
        X.ejecutar_fase(root, cfg, part, lm, fase="completa", config_nombre="E1", fabrica_backend=fab, autorizacion="CONFIRMADO:D-092")


def test_interrumpida_abierta_bloquea(entorno):
    root, cfg, part, lm = entorno
    lm.iniciar(L.ID_HUMO)
    with pytest.raises(GuardError):
        X.ejecutar_fase(root, cfg, part, lm, fase="humo", config_nombre="E2", fabrica_backend=lambda c: Falso(c), autorizacion="CONFIRMADO:D-091")


# ---------- análisis ----------
def _oof_sintetico(n=820, n_pos=38, efecto=None, seed=5):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, int); y[:n_pos] = 1
    fold = np.arange(n) % 5
    group = np.array([f"g{i}" for i in range(n)])
    efecto = efecto or {"E0": 1.0, "E1": 1.0, "E2": 1.0}
    lat = rng.normal(size=n)
    oof = {c: {s: 1 / (1 + np.exp(-(efecto[c] * (2 * y - 1) * 1.2 + lat * .6 + rng.normal(0, .8, n) - 2))) for s in A.SEMILLAS} for c in A.CONFIGS}
    costos = [{"config": c, "semilla": s, "fold": k, "segundos_entrenamiento": 100.0 * (1.1 if c == "E1" else 1.0), "segundos_total_corrida": 110.0,
               "epocas_ejecutadas": 10, "pasos_optimizador": 160, "memoria_maxima_gpu_bytes": None, "epoca_elegida": 5, "lr_final": 1e-4, "motivo_parada": "x"}
              for c in A.CONFIGS for s in A.SEMILLAS for k in A.FOLDS]
    return oof, y, fold, group, costos


def test_analisis_sin_efecto_no_es_elegible_ni_equivalente():
    oof, y, fold, group, costos = _oof_sintetico(efecto={"E0": 1, "E1": 1, "E2": 1})
    oof["E1"], oof["E2"] = oof["E0"], oof["E0"]
    r = A.evaluar(oof, y, fold, group, costos, n_remuestreos=300)
    assert all(not v["elegible_para_adopcion"] for v in r["veredictos"])
    assert all(v["evidencia_predictiva"] == "ausencia_de_evidencia_suficiente" for v in r["veredictos"])
    assert "equivalencia" in r["meta"]["nota"] and len(r["contrastes"]) == 3 and r["contrastes"][0]["delta_ap_ensamble"] == 0


def test_analisis_con_mejora_clara_y_costo():
    oof, y, fold, group, costos = _oof_sintetico(efecto={"E0": .3, "E1": 3.0, "E2": .3})
    r = A.evaluar(oof, y, fold, group, costos, n_remuestreos=300)
    v = {x["config"]: x for x in r["veredictos"]}
    assert v["E1"]["evidencia_predictiva"] == "mejora_exploratoria_respaldada" and v["E1"]["elegible_para_adopcion"]
    assert v["E1"]["condiciones_incumplidas"] == "ninguna"
    costos2 = [dict(c, segundos_entrenamiento=c["segundos_entrenamiento"] * (2 if c["config"] == "E1" else 1)) for c in costos]
    r2 = A.evaluar(oof, y, fold, group, costos2, n_remuestreos=300)
    v2 = {x["config"]: x for x in r2["veredictos"]}
    assert v2["E1"]["evidencia_predictiva"] == "mejora_exploratoria_respaldada" and not v2["E1"]["elegible_para_adopcion"]
    assert "C9" in v2["E1"]["condiciones_incumplidas"]
