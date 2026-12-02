"""Pruebas sintéticas de la ampliación de R6 (D-079): `src/r6_v2/`. Sin torch, sin datos reales, sin test, sin GPU.

Reutiliza los bancos sintéticos de `tests/test_r5_v2_g3b.py` (entrenador sustituido). Comando:
    py -3.13 -B -m pytest tests/test_r6_v2_ampliacion.py -q -p no:cacheprovider
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("yaml")
pytest.importorskip("PIL")

from src.r4_v2 import entrenamiento as EN  # noqa: E402
from src.r4_v2.common import GuardError, escribir_json_nuevo, sha256_archivo  # noqa: E402
from src.r5_v2 import g3b_comun as G  # noqa: E402
from src.r5_v2 import g3b_ejecutar as E  # noqa: E402
from src.r6_v2 import ampliacion_b3sem as A  # noqa: E402
from src.r6_v2 import ejecutar_b3sem as X  # noqa: E402
from src.r6_v2 import reporte_b3sem as RB  # noqa: E402
from src.r6_v2 import seleccion_ampliada as SA  # noqa: E402
from src.r6_v2 import verificar_corridas as V  # noqa: E402
from src.r7_v2 import seleccion_r6 as S  # noqa: E402
from tests.test_r5_v2_g3b import (ARQS, AUT, REFERENCIA_FALSA, armar, bump_condicion, sintetico, verificar_falso)  # noqa: E402

AUT79 = A.AUTORIZACION
ORIG = "results/r5_v2/phash_le8_v1/g3b_condiciones_v1"
NUEVA = A.RAIZ_AMPLIACION.strip("/")


@pytest.fixture(autouse=True)
def _git_aislado(monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")


def _listado(raiz: Path) -> list:
    return sorted(p.relative_to(raiz).as_posix() for p in raiz.rglob("*")) if raiz.exists() else []


def _hashes(raiz: Path) -> dict:
    return {p.relative_to(raiz).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raiz.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def banco(tmp_path_factory):
    """A (2 arq × 3 semillas × 5 pliegues), B original (semilla 42) y la ampliación (43 y 44) en su raíz propia, todo sintético."""
    root = tmp_path_factory.mktemp("banco_b3sem")
    e = armar(root)
    g2 = e.config_g2
    g2["diseno"]["semillas"] = [42, 43, 44]
    raiz_a = root / g2["diseno"]["raiz_resultados"].strip("/") / "completa"
    for a in ARQS:
        for s in (42, 43, 44):
            for k in g2["diseno"]["folds"]:
                r = EN.ejecutar_corrida(root, g2, e.particion, modo="completa", arq=a, semilla=s, fold=k, raiz_modo=raiz_a, verificar=verificar_falso(),
                                        entrenar=sintetico(), referencia=REFERENCIA_FALSA, atestaciones={"autorizacion_ejecucion": "SINTETICA"})
                assert r["estado"] == "completada", r
    e.llamadas = []
    kw = dict(autorizacion=AUT, verificar=e.verificar, entrenar_base=sintetico(e.llamadas, bump_condicion), referencia=REFERENCIA_FALSA)
    assert E.ejecutar(root, e.config, g2, e.config_g3a, modo="humo", condicion="B_hibrida", **kw) == 0          # B original: humo + semilla 42
    assert E.ejecutar(root, e.config, g2, e.config_g3a, modo="completa", condicion="B_hibrida", semillas=[42], **kw) == 0
    e.original_antes = _hashes(root / ORIG)
    e.inyec = dict(verificar=e.verificar, entrenar_base=sintetico(e.llamadas, bump_condicion), referencia=REFERENCIA_FALSA, config_g2=g2,
                   config_g3a=e.config_g3a, precargar=lambda: None)
    e.root, e.raiz_orig, e.raiz_nueva = root, root / ORIG, root / NUEVA
    return e


def _wrapper(banco, *args, memoria=9000):
    return X.main(list(args), root=banco.root, config=banco.config, memoria_libre=lambda: memoria, **banco.inyec)


# ---------------------------------------------------------------- ejecutor de la ampliación
def test_sin_la_autorizacion_exacta_o_sin_gpu_libre_no_se_crea_nada(banco, capsys):
    antes = _listado(banco.root)
    assert _wrapper(banco, "--modo", "humo", "--autorizacion-ejecucion", "CONFIRMADO:D-078") == 3
    assert _wrapper(banco, "--modo", "humo", "--autorizacion-ejecucion", "SINTETICA") == 3
    assert _wrapper(banco, "--modo", "humo", "--autorizacion-ejecucion", AUT79, memoria=2000) == 3             # GPU compartida ocupada
    assert X.main(["--modo", "humo", "--autorizacion-ejecucion", AUT79], root=banco.root, config=banco.config, memoria_libre=lambda: None, **banco.inyec) == 3
    err = capsys.readouterr().err
    assert "exige exactamente" in err and "memoria GPU libre insuficiente" in err and "nvidia-smi" in err
    assert _listado(banco.root) == antes and not (banco.raiz_nueva).exists()


def test_completa_sin_humo_previo_en_la_raiz_nueva_se_detiene(banco, capsys):
    assert _wrapper(banco, "--modo", "completa", "--autorizacion-ejecucion", AUT79) == 3
    assert "exige un 'humo'" in capsys.readouterr().err and not (banco.raiz_nueva / "B_hibrida/completa").exists()


def test_humo_y_completa_escriben_solo_en_la_raiz_nueva_y_no_tocan_la_original(banco):
    assert _wrapper(banco, "--modo", "humo", "--autorizacion-ejecucion", AUT79) == 0
    assert (banco.raiz_nueva / "B_hibrida/humo/resnet50__s42__f0/intento_01/run_config.json").is_file()
    n0 = len(banco.llamadas)
    assert _wrapper(banco, "--modo", "completa", "--autorizacion-ejecucion", AUT79) == 0
    assert len(banco.llamadas) - n0 == len(ARQS) * 2 * 5                                                    # solo semillas 43 y 44; un solo proceso
    ids = sorted(p.name for p in (banco.raiz_nueva / "B_hibrida/completa").iterdir())
    assert ids == sorted(f"{a}__s{s}__f{k}" for a in ARQS for s in (43, 44) for k in range(5))
    assert _hashes(banco.raiz_orig) == banco.original_antes                                                 # carpeta de evidencia original: bytes idénticos
    assert sorted(p.name for p in (banco.raiz_orig / "B_hibrida/completa").iterdir()) == sorted(f"{a}__s42__f{k}" for a in ARQS for k in range(5))
    rc = json.loads((banco.raiz_nueva / "B_hibrida/completa/resnet50__s43__f1/intento_01/run_config.json").read_text(encoding="utf-8"))
    assert rc["receta"] == banco.config_g2["receta"] and rc["condicion"] == "B_hibrida" and rc["modo"] == "completa" and rc["estado"] == "completada"
    po = json.loads((banco.raiz_orig / "B_hibrida/completa/resnet50__s42__f1/intento_01/procedencia_g3b.json").read_text(encoding="utf-8"))
    pn = json.loads((banco.raiz_nueva / "B_hibrida/completa/resnet50__s43__f1/intento_01/procedencia_g3b.json").read_text(encoding="utf-8"))
    assert po["huella_config_efectiva"] == pn["huella_config_efectiva"] and po["sha256_bytes_manifiesto_recortes"] == pn["sha256_bytes_manifiesto_recortes"]


def test_reejecutar_omite_corridas_completadas_y_no_reentrena(banco):
    n0 = len(banco.llamadas)
    assert _wrapper(banco, "--modo", "completa", "--autorizacion-ejecucion", AUT79) == 0
    assert len(banco.llamadas) == n0 and not list((banco.raiz_nueva / "B_hibrida/completa").glob("*/intento_02"))


def test_el_yaml_de_g3b_no_cambia_y_la_configuracion_ampliada_solo_cambia_la_raiz(banco):
    orig = G.cargar_config_g3b(Path(__file__).resolve().parents[1] / G.CONFIG_REL)
    amp = A.config_ampliada(orig)
    assert amp["diseno"]["raiz_resultados"] == A.RAIZ_AMPLIACION and orig["diseno"]["raiz_resultados"] != A.RAIZ_AMPLIACION
    amp2, orig2 = copy.deepcopy(amp), copy.deepcopy(orig)
    amp2["diseno"]["raiz_resultados"] = orig2["diseno"]["raiz_resultados"] = ""
    assert amp2 == orig2                                                                                      # nada más cambia (receta, ROI, fuentes, pines)
    assert G.huella_config_efectiva(orig, "B_hibrida") == G.huella_config_efectiva(amp, "B_hibrida")
    assert orig["condiciones"]["B_hibrida"]["semillas"] == [42]
    with pytest.raises(GuardError, match="ya apunta"):
        A.config_ampliada(amp)


def test_el_ejecutor_exige_la_carpeta_original_solo_con_la_semilla_42(banco, capsys):
    extra = banco.raiz_orig / "B_hibrida/completa/resnet50__s43__f0"
    extra.mkdir()
    try:
        assert _wrapper(banco, "--modo", "completa", "--autorizacion-ejecucion", AUT79) == 3
        assert "exactamente" in capsys.readouterr().err
    finally:
        extra.rmdir()


# ---------------------------------------------------------------- verificación de las ejecuciones válidas
def _verif(banco):
    return V.verificar_corridas(banco.root, banco.config, banco.config_g2, banco.particion)


def test_verificar_corridas_cuenta_las_validas(banco):
    r = _verif(banco)
    n = len(ARQS) * 3 * 5
    assert r["validas"] == {"A": n, "B_hibrida": n} and r["total"] == 2 * n
    assert r["raices"]["B_original"] != r["raices"]["B_nueva"]


def test_verificar_rechaza_dos_intentos_validos_o_carpetas_sobrantes_o_sello_alterado(banco):
    d = banco.raiz_nueva / "B_hibrida/completa/resnet50__s43__f2"
    shutil.copytree(d / "intento_01", d / "intento_02")
    try:
        with pytest.raises(GuardError, match="2 intentos válidos"):
            _verif(banco)
    finally:
        shutil.rmtree(d / "intento_02")
    sobra = banco.raiz_nueva / "B_hibrida/completa/resnet50__s45__f0"
    sobra.mkdir()
    try:
        with pytest.raises(GuardError, match="exactamente"):
            _verif(banco)
    finally:
        sobra.rmdir()
    sello = d / "intento_01/sello_g3b.json"
    original = sello.read_text(encoding="utf-8")
    sello.write_text(original.replace('"sha256_bytes_run_config": "', '"sha256_bytes_run_config": "0'), encoding="utf-8")
    try:
        with pytest.raises(GuardError, match="sello"):
            _verif(banco)
    finally:
        sello.write_text(original, encoding="utf-8")
    assert _verif(banco)["total"] > 0


def test_verificar_ignora_intentos_fallidos_conservados(banco):
    d = banco.raiz_nueva / "B_hibrida/completa/densenet121__s44__f3"
    shutil.copytree(d / "intento_01", d / "intento_00_fallido")
    rc = json.loads((d / "intento_00_fallido/run_config.json").read_text(encoding="utf-8"))
    rc["estado"] = "fallo_tecnico"
    (d / "intento_00_fallido/run_config.json").write_text(json.dumps(rc), encoding="utf-8")
    try:
        assert _verif(banco)["intentos_no_validos_conservados"]["B_hibrida"] == 1
    finally:
        shutil.rmtree(d / "intento_00_fallido")


# ---------------------------------------------------------------- reporte complementario
def _reporte(banco, **kw):
    args = dict(verificar=banco.verificar, n_remuestreos=300, con_figuras=False, autorizacion=AUT79) | kw
    return RB.generar_reporte(banco.root, banco.config, banco.config_g2, banco.config_g3a, banco.particion, **args)


def test_reporte_exige_la_autorizacion_y_no_escribe_nada_si_falta_una_corrida(banco, tmp_path):
    with pytest.raises(GuardError, match="exactamente"):
        _reporte(banco, autorizacion="CONFIRMADO:D-078")
    d = banco.raiz_nueva / "B_hibrida/completa/densenet121__s44__f4"
    d.rename(d.with_name("oculta"))
    try:
        with pytest.raises(GuardError, match="faltan 1 de"):
            _reporte(banco)
    finally:
        d.with_name("oculta").rename(d)
    assert not (banco.root / A.REPORTE_REL).exists()


def test_reporte_complementario_tablas_y_conservacion_del_oficial(banco):
    meta = _reporte(banco)
    sal = banco.root / A.REPORTE_REL
    assert meta["reporte_aceptado"] and not meta["invalida_integridad"] and meta["semillas"] == {"B_hibrida": [42, 43, 44]} and meta["decision"] == "D-079"
    assert meta["condiciones"] == ["B_hibrida"] and "C" not in json.dumps(meta["semillas"])
    assert {"T-B1_ap_por_condicion_arquitectura.csv", "T-B1_por_semilla.csv", "T-B2_delta_ap.csv", "T-B4_trazabilidad.csv", "bootstrap_resumen.json",
            "reporte_b3sem_metadatos.json", "indices_b_estratificado_s20261121.npz"} <= {p.name for p in sal.iterdir()}
    leer = lambda n: list(csv.DictReader(open(sal / n, encoding="utf-8").readlines()[1:]))             # noqa: E731
    t1 = leer("T-B1_ap_por_condicion_arquitectura.csv")
    b = [r for r in t1 if r["condicion"] == "B_hibrida"]
    assert len(b) == len(ARQS) and {r["semillas"] for r in b} == {"42 43 44"} and {r["etiqueta_semillas"] for r in b} == {"media de las semillas [42, 43, 44]"}
    assert {r["etiqueta_semillas"] for r in t1 if r["condicion"] == "A"} == {"media de las semillas [42, 43, 44]"}
    t1s = leer("T-B1_por_semilla.csv")
    assert sorted({(r["condicion"], r["semilla"]) for r in t1s}) == sorted([("A", s) for s in ("42", "43", "44")] + [("B_hibrida", s) for s in ("42", "43", "44")])
    t2 = leer("T-B2_delta_ap.csv")
    assert {r["comparacion"] for r in t2} == {"B_hibrida-A"} and all(r["semillas"] == "42 43 44" and float(r["ic95_inf"]) <= float(r["ic95_sup"]) for r in t2)
    t4 = leer("T-B4_trazabilidad.csv")
    assert {r["origen"] for r in t4} == {"original (semilla 42)", "ampliación D-079 (semillas 43 y 44)"} and {r["comparabilidad_con_A"] for r in t4} == {"ok"}
    assert sum(1 for r in t4 if r["modo"] == "completa") == len(ARQS) * 3 * 5
    assert meta["reporte_oficial_conservado"]["existe"] is False                                           # el banco sintético no generó el oficial
    assert _hashes(banco.raiz_orig) == banco.original_antes                                                 # el original sigue intacto
    with pytest.raises(GuardError, match="ya existe"):
        _reporte(banco)


# ---------------------------------------------------------------- selección complementaria (seis combinaciones, tres semillas)
def _csv_comentado(path, columnas, filas):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("# sintético\n")
        w = csv.DictWriter(f, fieldnames=columnas, lineterminator="\n")
        w.writeheader()
        w.writerows(filas)


def _filas_ap(ap_a, ap_b):
    """`ap_a`/`ap_b`: {arq: [ap42, ap43, ap44]} -> (filas de T3, filas de T-B1 por semilla con A y B)."""
    t3, tb1 = [], []
    for a in S.ARQUITECTURAS:
        for s, v in zip((42, 43, 44), ap_a[a]):
            t3.append({"arquitectura": a, "semilla": s, "ap": f"{v:.6f}", "roc_auc": "0.900000", "sensibilidad_0.5": "0.4", "especificidad_0.5": "0.98", "fp": 1, "fn": 1})
            tb1.append({"condicion": "A", "arquitectura": a, "semilla": s, "ap": f"{v:.6f}", "roc_auc": "0.900000", "sensibilidad_0.5": "0.4", "especificidad_0.5": "0.98", "fp": 1, "fn": 1})
        for s, v in zip((42, 43, 44), ap_b[a]):
            tb1.append({"condicion": "B_hibrida", "arquitectura": a, "semilla": s, "ap": f"{v:.6f}", "roc_auc": "0.850000", "sensibilidad_0.5": "0.3", "especificidad_0.5": "0.97", "fp": 1, "fn": 1})
    return t3, tb1


CT3 = ["arquitectura", "semilla", "ap", "roc_auc", "sensibilidad_0.5", "especificidad_0.5", "fp", "fn"]
CTB = ["condicion", "arquitectura", "semilla", "ap", "roc_auc", "sensibilidad_0.5", "especificidad_0.5", "fp", "fn"]
AP_A = {"resnet50": [0.61, 0.51, 0.55], "densenet121": [0.60, 0.62, 0.62], "convnext_tiny": [0.43, 0.50, 0.51]}


def _armar_seleccion(tmp_path, ap_b, *, completa=True):
    """Repositorio mínimo: T3, T-B1 original (B solo con la semilla 42), selección original (regla real), reporte complementario aceptado."""
    root = tmp_path / "repo"
    t3, tb1 = _filas_ap(AP_A, {a: [v[0], v[1], v[2]] for a, v in ap_b.items()})
    _csv_comentado(root / S.T3_REL, CT3, t3)
    tb1_orig = [f for f in tb1 if f["condicion"] == "A" or f["semilla"] == 42]
    filas_orig, _ = S.leer_insumos(root / S.T3_REL, _escribir(root / S.TB1_REL, tb1_orig))
    original = {"protocolo": S.PROTOCOLO_ID, "tabla": S.aplicar_regla(filas_orig)["tabla"], **{k: v for k, v in S.aplicar_regla(filas_orig).items() if k != "tabla"},
                "integridad": {"archivos": {rel: {"sha256_contenido_blob": "x" * 64} for rel in (S.PROTOCOLO_REL, S.CODIGO_REL)}}}
    (root / SA.ORIGINAL_REL).parent.mkdir(parents=True, exist_ok=True)
    escribir_json_nuevo(root / SA.ORIGINAL_REL, original)
    rep = root / A.REPORTE_REL
    tb1_nuevo = tb1 if completa else tb1_orig
    _escribir(rep / "T-B1_por_semilla.csv", tb1_nuevo)
    meta = {"reporte_aceptado": True, "invalida_integridad": False, "decision": "D-079", "condiciones": ["B_hibrida"], "git_commit_head": "h" * 40,
            "semillas": {"B_hibrida": [42, 43, 44]}, "sha256_bytes_archivo": {"T-B1_por_semilla.csv": sha256_archivo(rep / "T-B1_por_semilla.csv")}}
    escribir_json_nuevo(rep / "reporte_b3sem_metadatos.json", meta)
    return root, original


def _escribir(path, tb1):
    _csv_comentado(path, CTB, tb1)
    return path


@pytest.fixture
def parcheada(monkeypatch):
    monkeypatch.setattr(SA, "_verificar_integridad", lambda root: {"git_commit_head": "h" * 40, "rutas_sin_cambios": list(SA.SIN_CAMBIOS), "status_porcelain": [], "tipo": "sintética"})
    monkeypatch.setattr(SA, "_regla_sin_cambios", lambda root, original: {"sintetica": True})


def test_seleccion_ampliada_permanece_densenet_a_y_conserva_la_original(tmp_path, parcheada):
    ap_b = {"resnet50": [0.42, 0.40, 0.41], "densenet121": [0.34, 0.36, 0.35], "convnext_tiny": [0.22, 0.25, 0.21]}
    root, original = _armar_seleccion(tmp_path, ap_b)
    antes = sha256_archivo(root / SA.ORIGINAL_REL)
    d = SA.ejecutar(root, AUT79, verificar_corridas_reales=False)
    j = json.loads((d / "seleccion_r6_ampliada.json").read_text(encoding="utf-8"))
    assert j["elegida"] == {"condicion": "A", "arquitectura": "densenet121"} and j["r6_2_media_entre_semillas_completa"] is True
    assert j["comparacion_con_la_seleccion_original"]["misma_configuracion_elegida"] and not j["desempate_usado"]
    assert sum(1 for t in j["tabla"] if t["elegible"]) == 6 and j["decision"] == "D-079" and len(j["cronologia"]) == 5
    assert j["coherencia_con_la_seleccion_original"] == {"A_igual_a_la_original": True, "B_semilla_42_igual_a_la_original": True}
    assert sha256_archivo(root / SA.ORIGINAL_REL) == antes and d.name == "seleccion_r6_ampliada_v1" and d.parent.name == "phash_le8_v1"
    assert (d / "tabla_r6_ampliada.csv").read_text(encoding="utf-8").splitlines()[0].startswith("# mapeo v2")
    with pytest.raises(GuardError, match="ya existe"):
        SA.ejecutar(root, AUT79, verificar_corridas_reales=False)


def test_seleccion_ampliada_acepta_un_resultado_distinto_sin_ocultarlo(tmp_path, parcheada):
    ap_b = {"resnet50": [0.80, 0.82, 0.81], "densenet121": [0.34, 0.36, 0.35], "convnext_tiny": [0.22, 0.25, 0.21]}      # B-ResNet50 supera a todas
    root, original = _armar_seleccion(tmp_path, ap_b)
    d = SA.ejecutar(root, AUT79, verificar_corridas_reales=False)
    j = json.loads((d / "seleccion_r6_ampliada.json").read_text(encoding="utf-8"))
    c = j["comparacion_con_la_seleccion_original"]
    assert j["elegida"] == {"condicion": "B_hibrida", "arquitectura": "resnet50"} and c["misma_configuracion_elegida"] is False
    assert c["elegida_original"] == {"condicion": "A", "arquitectura": "densenet121"} and "sin modificación retroactiva" in j["nota"]


def test_seleccion_ampliada_exige_autorizacion_reporte_completo_y_coherencia(tmp_path, parcheada):
    ap_b = {"resnet50": [0.42, 0.40, 0.41], "densenet121": [0.34, 0.36, 0.35], "convnext_tiny": [0.22, 0.25, 0.21]}
    root, original = _armar_seleccion(tmp_path, ap_b)
    with pytest.raises(GuardError, match="exactamente"):
        SA.ejecutar(root, "CONFIRMADO:D-040", verificar_corridas_reales=False)
    with pytest.raises(GuardError, match="exactamente"):
        SA.ejecutar(root, "", verificar_corridas_reales=False)
    assert not (root / A.SELECCION_AMPLIADA_REL).exists()
    tabla = root / A.REPORTE_REL / "T-B1_por_semilla.csv"                                                   # reporte alterado tras registrar su hash
    tabla.write_text(tabla.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(GuardError, match="alterados"):
        SA.ejecutar(root, AUT79, verificar_corridas_reales=False)
    assert not (root / A.SELECCION_AMPLIADA_REL).exists()


def test_seleccion_ampliada_rechaza_b_con_menos_de_tres_semillas_y_cifras_que_no_reproducen_la_original(tmp_path, parcheada):
    ap_b = {"resnet50": [0.42, 0.40, 0.41], "densenet121": [0.34, 0.36, 0.35], "convnext_tiny": [0.22, 0.25, 0.21]}
    root, _ = _armar_seleccion(tmp_path / "a", ap_b, completa=False)                                       # reporte con B solo de la semilla 42
    with pytest.raises(GuardError, match="seis combinaciones"):
        SA.ejecutar(root, AUT79, verificar_corridas_reales=False)
    root2, _ = _armar_seleccion(tmp_path / "b", ap_b)
    t = root2 / A.REPORTE_REL / "T-B1_por_semilla.csv"
    t.write_text(t.read_text(encoding="utf-8").replace("0.420000", "0.430000", 1), encoding="utf-8")        # cambia B-ResNet50 semilla 42 en el reporte nuevo
    meta = json.loads((root2 / SA.METADATOS_REL).read_text(encoding="utf-8"))
    meta["sha256_bytes_archivo"]["T-B1_por_semilla.csv"] = sha256_archivo(t)
    (root2 / SA.METADATOS_REL).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(GuardError, match="reproducibles"):
        SA.ejecutar(root2, AUT79, verificar_corridas_reales=False)


def test_la_regla_original_no_se_modifica_y_las_rutas_no_tocan_test():
    repo = Path(__file__).resolve().parents[1]
    for rel in (A.REPORTE_REL, A.SELECCION_AMPLIADA_REL, A.RAIZ_AMPLIACION, SA.ORIGINAL_REL):
        assert "test" not in [p.lower() for p in Path(rel).parts]
    assert A.REPORTE_REL.startswith(A.RAIZ_AMPLIACION.rstrip("/")) and A.SELECCION_AMPLIADA_REL != S.SALIDA_REL
    fuente = "".join((repo / "src/r6_v2" / n).read_text(encoding="utf-8") for n in ("ampliacion_b3sem.py", "ejecutar_b3sem.py", "reporte_b3sem.py", "seleccion_ampliada.py", "verificar_corridas.py"))
    for prohibido in ("mmotu_experimental_split", "/test/", "torch.load", "load_state_dict", "shutil.", ".unlink(", "rmtree"):
        assert prohibido not in fuente
