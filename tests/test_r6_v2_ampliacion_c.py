"""Pruebas sintéticas de la ampliación de C (D-081): `src/r6_v2/{ampliacion_c3sem,ejecutar_c3sem,verificar_corridas_abc,reporte_abc3sem}.py`.
Sin torch, sin datos reales, sin test, sin GPU. Reutilizan el banco sintético de `tests/test_r6_v2_ampliacion.py` (D-079). Comando:
    py -3.13 -B -m pytest tests/test_r6_v2_ampliacion_c.py -q -p no:cacheprovider
"""

from __future__ import annotations

import copy
import csv
import json
import shutil
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("yaml")
pytest.importorskip("PIL")

from src.r4_v2.common import GuardError  # noqa: E402
from src.r5_v2 import g3b_comun as G  # noqa: E402
from src.r5_v2 import g3b_ejecutar as E  # noqa: E402
from src.r6_v2 import ampliacion_b3sem as AB  # noqa: E402
from src.r6_v2 import ampliacion_c3sem as AC  # noqa: E402
from src.r6_v2 import ejecutar_c3sem as XC  # noqa: E402
from src.r6_v2 import reporte_abc3sem as RA  # noqa: E402
from src.r6_v2 import verificar_corridas_abc as VA  # noqa: E402
from tests.test_r5_v2_g3b import ARQS, AUT, REFERENCIA_FALSA, bump_condicion, sintetico  # noqa: E402
from tests.test_r6_v2_ampliacion import _git_aislado, _hashes, _listado, _wrapper, banco  # noqa: E402,F401  (fixtures reutilizadas)

AUT81 = AC.AUTORIZACION
ORIG = "results/r5_v2/phash_le8_v1/g3b_condiciones_v1"
RAIZ_B = AB.RAIZ_AMPLIACION.strip("/")
RAIZ_C = AC.RAIZ_C.strip("/")


@pytest.fixture(scope="module")
def abc(banco):
    """Sobre el banco de D-079: B ampliada (43-44) y C original (42) hechas; la ampliación de C (43-44) la hacen las pruebas."""
    e = banco
    assert _wrapper(e, "--modo", "humo", "--autorizacion-ejecucion", AB.AUTORIZACION) == 0
    assert _wrapper(e, "--modo", "completa", "--autorizacion-ejecucion", AB.AUTORIZACION) == 0
    kw = dict(autorizacion=AUT, verificar=e.verificar, entrenar_base=sintetico(e.llamadas, bump_condicion), referencia=REFERENCIA_FALSA)
    assert E.ejecutar(e.root, e.config, e.config_g2, e.config_g3a, modo="humo", condicion="C", **kw) == 0
    assert E.ejecutar(e.root, e.config, e.config_g2, e.config_g3a, modo="completa", condicion="C", semillas=[42], **kw) == 0
    e.raiz_c = e.root / RAIZ_C
    e.raiz_b = e.root / RAIZ_B
    e.antes_orig, e.antes_b = _hashes(e.root / ORIG), _hashes(e.raiz_b)
    return e


def _wc(abc, *args, memoria=9000):
    return XC.main(list(args), root=abc.root, config=abc.config, memoria_libre=lambda: memoria, **abc.inyec)


# ---------------------------------------------------------------- ejecutor
def test_sin_autorizacion_exacta_ni_gpu_libre_no_se_crea_nada(abc, capsys):
    antes = _listado(abc.root)
    for aut in ("CONFIRMADO:D-079", "CONFIRMADO:D-080", "SINTETICA", ""):
        assert _wc(abc, "--modo", "humo", "--autorizacion-ejecucion", aut) == 3
    assert _wc(abc, "--modo", "humo", "--autorizacion-ejecucion", AUT81, memoria=1000) == 3
    assert XC.main(["--modo", "humo", "--autorizacion-ejecucion", AUT81], root=abc.root, config=abc.config, memoria_libre=lambda: None, **abc.inyec) == 3
    err = capsys.readouterr().err
    assert "exige exactamente" in err and "memoria GPU libre insuficiente" in err and "nvidia-smi" in err
    assert _listado(abc.root) == antes and not abc.raiz_c.exists()


def test_completa_sin_humo_previo_de_c_en_la_raiz_nueva_se_detiene(abc, capsys):
    assert _wc(abc, "--modo", "completa", "--autorizacion-ejecucion", AUT81) == 3
    assert "exige un 'humo'" in capsys.readouterr().err and not (abc.raiz_c / "C/completa").exists()


def test_humo_y_completa_de_c_escriben_solo_en_su_raiz_y_no_tocan_lo_anterior(abc):
    assert _wc(abc, "--modo", "humo", "--autorizacion-ejecucion", AUT81) == 0
    n0 = len(abc.llamadas)
    assert _wc(abc, "--modo", "completa", "--autorizacion-ejecucion", AUT81) == 0
    assert len(abc.llamadas) - n0 == len(ARQS) * 2 * 5                                                   # solo semillas 43 y 44; un solo proceso
    assert sorted(p.name for p in (abc.raiz_c / "C/completa").iterdir()) == sorted(f"{a}__s{s}__f{k}" for a in ARQS for s in (43, 44) for k in range(5))
    assert _hashes(abc.root / ORIG) == abc.antes_orig and _hashes(abc.raiz_b) == abc.antes_b             # original y D-079: bytes idénticos
    assert sorted(p.name for p in (abc.root / ORIG / "C/completa").iterdir()) == sorted(f"{a}__s42__f{k}" for a in ARQS for k in range(5))
    rc = json.loads((abc.raiz_c / "C/completa/resnet50__s43__f1/intento_01/run_config.json").read_text(encoding="utf-8"))
    assert rc["receta"] == abc.config_g2["receta"] and rc["condicion"] == "C" and rc["modo"] == "completa" and rc["estado"] == "completada"
    po = json.loads((abc.root / ORIG / "C/completa/resnet50__s42__f1/intento_01/procedencia_g3b.json").read_text(encoding="utf-8"))
    pn = json.loads((abc.raiz_c / "C/completa/resnet50__s43__f1/intento_01/procedencia_g3b.json").read_text(encoding="utf-8"))
    assert po["huella_config_efectiva"] == pn["huella_config_efectiva"] and po["sha256_bytes_manifiesto_recortes"] == pn["sha256_bytes_manifiesto_recortes"]


def test_reejecutar_c_omite_las_completadas(abc):
    n0 = len(abc.llamadas)
    assert _wc(abc, "--modo", "completa", "--autorizacion-ejecucion", AUT81) == 0
    assert len(abc.llamadas) == n0 and not list((abc.raiz_c / "C/completa").glob("*/intento_02"))


def test_configuracion_de_c_solo_cambia_la_raiz_y_exige_semantica_gt_gt(abc):
    orig = G.cargar_config_g3b(Path(__file__).resolve().parents[1] / G.CONFIG_REL)
    amp = AC.config_ampliada_c(orig)
    assert amp["diseno"]["raiz_resultados"] == AC.RAIZ_C and AC.RAIZ_C != AB.RAIZ_AMPLIACION
    a2, o2 = copy.deepcopy(amp), copy.deepcopy(orig)
    a2["diseno"]["raiz_resultados"] = o2["diseno"]["raiz_resultados"] = ""
    assert a2 == o2 and G.huella_config_efectiva(orig, "C") == G.huella_config_efectiva(amp, "C")
    assert orig["condiciones"]["C"]["semillas"] == [42]
    for ya in (amp, AB.config_ampliada(orig)):
        with pytest.raises(GuardError, match="ya apunta"):
            AC.config_ampliada_c(ya)
    mala = copy.deepcopy(orig)
    mala["condiciones"]["C"]["fuente_roi_validacion"] = "oof_pred"
    with pytest.raises(GuardError, match="'gt'"):
        AC.config_ampliada_c(mala)
    assert AC.RAIZ_C != AB.RAIZ_AMPLIACION and "test" not in [p.lower() for p in Path(AC.REPORTE_ABC_REL).parts]


def test_el_ejecutor_exige_la_carpeta_original_de_c_solo_con_la_semilla_42(abc, capsys):
    extra = abc.root / ORIG / "C/completa/resnet50__s43__f0"
    extra.mkdir()
    try:
        assert _wc(abc, "--modo", "completa", "--autorizacion-ejecucion", AUT81) == 3
        assert "exactamente" in capsys.readouterr().err
    finally:
        extra.rmdir()


# ---------------------------------------------------------------- verificación de las 135 válidas
def _v135(abc):
    return VA.verificar_135(abc.root, abc.config, abc.config_g2, abc.particion)


def test_verificar_135_cuenta_las_validas_de_a_b_y_c(abc):
    r = _v135(abc)
    n = len(ARQS) * 3 * 5
    assert r["validas"] == {"A": n, "B_hibrida": n, "C": n} and r["total"] == 3 * n
    assert r["raices_C"]["original"] != r["raices_C"]["nueva"]


def test_verificar_135_rechaza_duplicados_sobrantes_sellos_y_manifiestos_distintos(abc):
    d = abc.raiz_c / "C/completa/resnet50__s43__f2"
    shutil.copytree(d / "intento_01", d / "intento_02")
    try:
        with pytest.raises(GuardError, match="2 intentos válidos"):
            _v135(abc)
    finally:
        shutil.rmtree(d / "intento_02")
    sobra = abc.raiz_c / "C/completa/resnet50__s45__f0"
    sobra.mkdir()
    try:
        with pytest.raises(GuardError, match="exactamente"):
            _v135(abc)
    finally:
        sobra.rmdir()
    sello = d / "intento_01/sello_g3b.json"
    original = sello.read_text(encoding="utf-8")
    sello.write_text(original.replace('"sha256_bytes_run_config": "', '"sha256_bytes_run_config": "0'), encoding="utf-8")
    try:
        with pytest.raises(GuardError, match="sello"):
            _v135(abc)
    finally:
        sello.write_text(original, encoding="utf-8")
    pr = d / "intento_01/procedencia_g3b.json"
    original = pr.read_text(encoding="utf-8")
    j = json.loads(original)
    j["sha256_bytes_manifiesto_recortes"] = "0" * 64
    pr.write_text(json.dumps(j), encoding="utf-8")
    try:
        with pytest.raises(GuardError, match="manifiesto"):
            _v135(abc)
    finally:
        pr.write_text(original, encoding="utf-8")
    assert _v135(abc)["total"] > 0


def test_verificar_135_exige_las_90_de_a_y_b_de_d079(abc):
    d = abc.raiz_b / "B_hibrida/completa/resnet50__s44__f0"
    d.rename(d.with_name("oculta"))
    try:
        with pytest.raises(GuardError, match="exactamente"):
            _v135(abc)
    finally:
        d.with_name("oculta").rename(d)


# ---------------------------------------------------------------- reporte A/B/C con tres semillas
def _reporte(abc, **kw):
    args = dict(verificar=abc.verificar, n_remuestreos=300, con_figuras=False, autorizacion=AUT81) | kw
    return RA.generar_reporte(abc.root, abc.config, abc.config_g2, abc.config_g3a, abc.particion, **args)


def test_reporte_exige_autorizacion_y_las_135_y_no_escribe_nada_si_falta_una(abc):
    for aut in ("CONFIRMADO:D-079", "CONFIRMADO:D-080"):
        with pytest.raises(GuardError, match="exactamente"):
            _reporte(abc, autorizacion=aut)
    d = abc.raiz_c / "C/completa/densenet121__s44__f4"
    d.rename(d.with_name("oculta"))
    try:
        with pytest.raises(GuardError, match="exactamente"):
            _reporte(abc)
    finally:
        d.with_name("oculta").rename(d)
    assert not (abc.root / AC.REPORTE_ABC_REL).exists()


def test_reporte_abc_tablas_contrastes_identidad_y_conservacion(abc):
    meta = _reporte(abc)
    sal = abc.root / AC.REPORTE_ABC_REL
    assert meta["reporte_aceptado"] and not meta["invalida_integridad"] and meta["decision"] == "D-081"
    assert meta["semillas"] == {"B_hibrida": [42, 43, 44], "C": [42, 43, 44]} and "RETROSPECTIVO" in meta["tipo"]
    assert "NO candidata de R6" in meta["c_es_condicion_de_referencia"]
    n = len(ARQS) * 3 * 5
    assert meta["corridas_validas_verificadas"]["validas"] == {"A": n, "B_hibrida": n, "C": n} and meta["corridas_validas_verificadas"]["total"] == 3 * n
    assert {"T-B1_ap_por_condicion_arquitectura.csv", "T-B1_por_semilla.csv", "T-B2_delta_ap.csv", "T-B2_identidad_C-A.csv", "T-B4_trazabilidad.csv",
            "bootstrap_resumen.json", "reporte_abc3sem_metadatos.json", "indices_b_estratificado_s20261121.npz"} <= {p.name for p in sal.iterdir()}
    for t in sal.glob("T-B*.csv"):
        assert t.read_text(encoding="utf-8").splitlines()[0].endswith(AC.LEYENDA.split("; ")[-1]) or "partición provisional" in t.read_text(encoding="utf-8").splitlines()[0]
    leer = lambda nombre: list(csv.DictReader(open(sal / nombre, encoding="utf-8").readlines()[1:]))      # noqa: E731
    t1 = leer("T-B1_ap_por_condicion_arquitectura.csv")
    assert len(t1) == 3 * len(ARQS) and {r["semillas"] for r in t1} == {"42 43 44"} and {r["etiqueta_semillas"] for r in t1} == {"media de las semillas [42, 43, 44]"}
    for col in ("ap", "roc_auc", "sensibilidad_0.5", "especificidad_0.5"):
        assert all(r[col] != "" and r[col + "_ic95_inf"] != "" if col != "ap" else r["ap_ic95_inf"] != "" for r in t1)
    t1s = leer("T-B1_por_semilla.csv")
    assert len(t1s) == 3 * len(ARQS) * 3 and {(r["condicion"], r["semilla"]) for r in t1s} == {(c, s) for c in ("A", "B_hibrida", "C") for s in ("42", "43", "44")}
    t2 = leer("T-B2_delta_ap.csv")
    por = {(r["comparacion"], r["arquitectura"]): r for r in t2}
    assert {c for c, _ in por} == {"B_hibrida-A", "C-A", "C-B_hibrida"} and len(t2) == 3 * len(ARQS)
    assert all(r["semillas"] == "42 43 44" and r["etiqueta_semillas"] == "media de las semillas [42, 43, 44]" and float(r["ic95_inf"]) <= float(r["ic95_sup"]) for r in t2)
    assert por[("C-B_hibrida", "resnet50")]["descriptivo"] == "True" and por[("C-A", "resnet50")]["descriptivo"] == "False"
    ident = leer("T-B2_identidad_C-A.csv")
    assert len(ident) == len(ARQS) and all(r["semillas"] == "42 43 44" and float(r["residuo_maximo_por_remuestreo"]) < 1e-12 and float(r["residuo_puntual"]) < 1e-12 for r in ident)
    for r in ident:
        assert float(r["C-A"]) == pytest.approx(float(r["C-B"]) + float(r["B-A"]), abs=2e-6)
    for r in ident:                                                                                         # coherente con T-B2
        assert float(por[("C-A", r["arquitectura"])]["delta_ap"]) == pytest.approx(float(r["C-A"]), abs=1e-6)
        assert float(por[("C-B_hibrida", r["arquitectura"])]["delta_ap"]) == pytest.approx(float(r["C-B"]), abs=1e-6)
        assert float(por[("B_hibrida-A", r["arquitectura"])]["delta_ap"]) == pytest.approx(float(r["B-A"]), abs=1e-6)
    t4 = leer("T-B4_trazabilidad.csv")
    assert {r["origen"] for r in t4} == {"original (semilla 42)", "ampliación D-079 (semillas 43 y 44)", "ampliación D-081 (semillas 43 y 44)"}
    assert sum(1 for r in t4 if r["modo"] == "completa") == 2 * len(ARQS) * 3 * 5 and {r["comparabilidad_con_A"] for r in t4} == {"ok"}
    assert meta["sha256_bytes_archivo"]["T-B2_delta_ap.csv"] == G.sha256_archivo(sal / "T-B2_delta_ap.csv")
    assert _hashes(abc.root / ORIG) == abc.antes_orig and _hashes(abc.raiz_b) == abc.antes_b               # nada anterior se tocó
    with pytest.raises(GuardError, match="ya existe"):
        _reporte(abc)


def test_el_codigo_nuevo_no_toca_modulos_protegidos_ni_el_test():
    repo = Path(__file__).resolve().parents[1]
    fuente = "".join((repo / "src/r6_v2" / n).read_text(encoding="utf-8") for n in ("ampliacion_c3sem.py", "ejecutar_c3sem.py", "verificar_corridas_abc.py", "reporte_abc3sem.py"))
    for prohibido in ("mmotu_experimental_split", "/test/", "torch.load", "load_state_dict", "shutil.", ".unlink(", "rmtree", "write_text"):
        assert prohibido not in fuente, prohibido
