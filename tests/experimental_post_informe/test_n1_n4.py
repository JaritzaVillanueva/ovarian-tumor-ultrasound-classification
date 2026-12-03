"""Pruebas SINTÉTICAS de N1-N4 (sin datos reales, sin test, sin torch, sin Git)."""

from __future__ import annotations

import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.experimental_post_informe import comun as C
from src.experimental_post_informe import ejecutar as EJ
from src.experimental_post_informe import n2_ensambles as N2
from src.experimental_post_informe import n3_complementariedad as N3
from src.experimental_post_informe import n4_trayectorias as N4
from src.r4_v2.common import GuardError

from . import sintetico as S


@pytest.fixture(scope="module")
def mundo(tmp_path_factory):
    raiz = tmp_path_factory.mktemp("repo")
    ruta, info = S.crear_particion(raiz)
    raiz_c = S.crear_corridas(raiz, info)
    return raiz, ruta, info, raiz_c


def _datos(mundo):
    raiz, ruta, info, raiz_c = mundo
    part = C.cargar_particion(ruta, sha256_esperado=info["sha"], esperado=info["esperado"], raiz=raiz)
    return C.cargar_datos(raiz_c, part)


@pytest.fixture(scope="module")
def datos(mundo):
    d = _datos(mundo)
    assert d.ok, [f for f in d.filas_n1 if not f["ok"] and f["bloqueante"]][:3]
    return d


# ---------------------------------------------------------------- N1
def test_n1_ok_y_cubre_las_45(datos):
    assert len(datos.corridas) == 45 and len(datos.prob) == 9
    for v in datos.prob.values():
        assert np.isfinite(v).all() and v.shape == (250,)


def _copia(mundo, tmp_path):
    raiz, ruta, info, raiz_c = mundo
    nueva = tmp_path / "repo"
    shutil.copytree(raiz, nueva)
    return nueva, nueva / "configs/splits/v2_auto/cv_folds_phash_le8_v1.csv", info, nueva / "results/r4_v2/phash_le8_v1/g2_baseline_v1/completa"


def _fallos(nueva, ruta, info, raiz_c, sha=None):
    part = C.cargar_particion(ruta, sha256_esperado=sha or info["sha"], esperado=info["esperado"], raiz=nueva)
    d = C.cargar_datos(raiz_c, part)
    return d, {f["chequeo"] for f in d.filas_n1 if not f["ok"] and f["bloqueante"]}


def test_n1_detecta_sha_de_particion_distinto(mundo, tmp_path):
    nueva, ruta, info, raiz_c = _copia(mundo, tmp_path)
    d, fallos = _fallos(nueva, ruta, info, raiz_c, sha="0" * 64)
    assert not d.ok and "particion" in fallos
    with pytest.raises(GuardError):
        C.exigir_datos(d)


def test_n1_detecta_etiqueta_alterada_en_oof(mundo, tmp_path):
    nueva, ruta, info, raiz_c = _copia(mundo, tmp_path)
    p = raiz_c / "resnet50__s43__f2/intento_01/predicciones_oof.csv"
    lineas = p.read_text().splitlines()
    campos = lineas[1].split(","); campos[1] = "1" if campos[1] == "0" else "0"; lineas[1] = ",".join(campos)
    p.write_text("\n".join(lineas) + "\n")
    d, fallos = _fallos(nueva, ruta, info, raiz_c)
    assert not d.ok and "oof_etiquetas_igual_label_v2" in fallos


def test_n1_detecta_imagen_duplicada_o_faltante(mundo, tmp_path):
    nueva, ruta, info, raiz_c = _copia(mundo, tmp_path)
    p = raiz_c / "densenet121__s42__f0/intento_01/predicciones_oof.csv"
    lineas = p.read_text().splitlines()
    p.write_text("\n".join(lineas[:-1] + [lineas[1]]) + "\n")
    d, fallos = _fallos(nueva, ruta, info, raiz_c)
    assert "oof_imagenes_del_fold_una_vez" in fallos and ("densenet121", 42) not in d.prob


def test_n1_detecta_epoca_faltante_y_dos_intentos_completados(mundo, tmp_path):
    nueva, ruta, info, raiz_c = _copia(mundo, tmp_path)
    p = raiz_c / "convnext_tiny__s44__f1/intento_01/probabilidades_por_epoca.csv"
    filas = [l for l in p.read_text().splitlines() if not l.startswith("5,")]
    p.write_text("\n".join(filas) + "\n")
    shutil.copytree(raiz_c / "resnet50__s42__f3/intento_01", raiz_c / "resnet50__s42__f3/intento_02")
    d, fallos = _fallos(nueva, ruta, info, raiz_c)
    assert {"epocas_completas_1_a_n", "un_solo_intento_completado"} <= fallos


def test_n1_detecta_oof_distinto_de_la_epoca_elegida_y_regla_de_parada(mundo, tmp_path):
    nueva, ruta, info, raiz_c = _copia(mundo, tmp_path)
    h = raiz_c / "densenet121__s43__f4/intento_01/historial.json"
    j = json.loads(h.read_text()); j["val_loss_unweighted"] = [1, .9, .8, .7, .6, .5, .4, .3]; h.write_text(json.dumps(j))
    d, fallos = _fallos(nueva, ruta, info, raiz_c)
    assert "elegida_es_minimo_estricto_de_val_loss_unweighted" in fallos


def test_particion_rechaza_test_categoria_5_y_ruta_con_test(mundo, tmp_path):
    raiz, ruta, info, _ = mundo
    txt = ruta.read_text()
    malo = tmp_path / "p_test.csv"
    malo.write_text(txt.replace("data/processed/x/train/images/1000", "data/processed/x/test/images/1000", 1))
    assert any("test" in p for p in C.cargar_particion(malo, raiz=tmp_path).problemas)
    lineas = txt.splitlines(); c = lineas[1].split(","); c[2] = "5"; lineas[1] = ",".join(c)
    m5 = tmp_path / "p5.csv"; m5.write_text(chr(10).join(lineas) + chr(10))
    with pytest.raises(GuardError):                      # la categoría 5 (ovario normal) detiene la carga
        C.cargar_particion(m5, raiz=tmp_path)
    (tmp_path / "test").mkdir()
    shutil.copy(ruta, tmp_path / "test" / "p.csv")
    with pytest.raises(GuardError):                      # una ruta con componente 'test' se rechaza antes de leer
        C.cargar_particion(tmp_path / "test" / "p.csv", raiz=tmp_path)


# ---------------------------------------------------------------- N2
def test_n2_sistemas_y_metricas(datos):
    assert [N2.nombre(c) for c in N2.sistemas()] == ["D", "R", "C", "D+R", "D+C", "R+C", "D+R+C"]
    y = datos.part.y
    sc = N2.puntaje(datos.prob, ("densenet121", "resnet50"))
    esperado = np.mean([np.mean([datos.prob[(a, s)] for s in S.SEMILLAS], axis=0) for a in ("densenet121", "resnet50")], axis=0)
    assert np.allclose(sc, esperado)
    r = N2.ejecutar(datos.prob, y, datos.part.fold, datos.part.group, n_remuestreos=300)
    fila = {f["sistema"]: f for f in r["sistemas"]}
    assert len(fila) == 7 and len(r["contrastes"]) == 6
    for nom, comb in zip(fila, N2.sistemas()):
        s = N2.puntaje(datos.prob, comb)
        assert fila[nom]["ap"] == pytest.approx(average_precision_score(y, s), abs=1e-9)
        assert fila[nom]["roc_auc"] == pytest.approx(roc_auc_score(y, s), abs=1e-9)
        assert fila[nom]["ap_ic95_inf"] <= fila[nom]["ap"] + 0.15 and fila[nom]["ap_ic95_inf"] <= fila[nom]["ap_ic95_sup"]
    # controles de tamaño: 1, 18 y 27 combinaciones
    assert [fila[n]["control3_n"] for n in ("D", "D+R", "D+R+C")] == [1, 18, 27]
    assert fila["D"]["control3_ap_media"] == pytest.approx(fila["D"]["ap"], abs=1e-9)
    con = {c["contraste"]: c for c in r["contrastes"]}
    assert con["D+R+C - D"]["rol"] == "primario" and con["D+R+C - D"]["ap_delta"] == pytest.approx(fila["D+R+C"]["ap"] - fila["D"]["ap"])
    assert con["D+R+C - D"]["ap_delta_ic_aj_inf"] <= con["D+R+C - D"]["ap_delta_ic95_inf"]  # el IC ajustado es más ancho
    assert r["meta"]["nivel_ajustado"] == pytest.approx(1 - 0.05 / 3)
    # determinista
    r2 = N2.ejecutar(datos.prob, y, datos.part.fold, datos.part.group, n_remuestreos=300)
    assert r["contrastes"] == r2["contrastes"]


def test_n2_sensibilidad_a_especificidad_fija_coincide_con_definicion(datos):
    y = datos.part.y
    r = N2.ejecutar(datos.prob, y, datos.part.fold, datos.part.group, n_remuestreos=50)
    s = N2.puntaje(datos.prob, ("densenet121",))
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(0.1 * neg.size + 1e-9))
    sens = ((s > neg[k]) & (y == 1)).sum() / y.sum()
    assert r["sistemas"][0]["sensibilidad_esp_0.90"] >= sens - 1e-12     # con empates puede ser mayor, nunca menor


# ---------------------------------------------------------------- N3
def test_n3_umbral_y_signos():
    y = np.array([0] * 100 + [1] * 10)
    sc = np.concatenate([np.linspace(0, 0.9, 100), np.linspace(0.5, 1.0, 10)])
    for esp in (0.90, 0.95, 0.99):
        pred, t, k = N3.pred_a_especificidad(y, sc, esp)
        assert (pred & (y == 0)).sum() <= k and (pred & (y == 0)).sum() / 100 <= 1 - esp + 1e-9
    assert N3.p_binomial_exacto(0, 5) == pytest.approx(2 / 32)
    assert N3.p_binomial_exacto(3, 3) == 1.0 and N3.p_binomial_exacto(0, 0) == 1.0


def test_n3_correlacion_identica_y_ganadas_perdidas_nulas():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300); sc = rng.random(300)
    c = N3.correlaciones(y, {"densenet121": sc, "resnet50": sc.copy()})
    assert all(f["pearson"] == pytest.approx(1.0) and f["spearman"] == pytest.approx(1.0) for f in c)
    assert all(g["ganadas"] == 0 and g["perdidas"] == 0 for g in N3.ganadas_perdidas(y, sc, sc))


def test_n3_ejecuta_y_estructura(datos):
    r = N3.ejecutar(datos.prob, datos.part.y, datos.part.ids, datos.part.fold)
    assert len(r["correlaciones"]) == 9 and len(r["correlacion_entre_semillas"]) == 9 and len(r["ganadas_perdidas_vs_D"]) == 18
    y = datos.part.y
    for f in r["positivas_no_detectadas_por_ninguna"]:
        assert y[datos.part.pos[f["image_id"]]] == 1
    assert {f["tipo"] for f in r["complementariedad"]} == {"individual", "par", "union_tres"}


# ---------------------------------------------------------------- N4
def test_n4_criterios_y_consistencia(datos):
    r = N4.ejecutar(datos, n_remuestreos=100)
    assert all(f["coincide_con_run_config"] for f in r["por_corrida"])          # pérdida ponderada y AUC-máx. coinciden con run_config
    assert all(f["brecha_ap_vs_max"] >= -1e-12 for f in r["por_corrida"])
    assert all(f["epoca_elegida"] == 3 and f["epocas_entrenadas"] == 8 and f["empeora_tras_minimo"] for f in r["por_corrida"])
    crit = {(f["criterio"], f["arquitectura"]): f for f in r["criterios"]}
    # el criterio primario reproduce el OOF de G2 y su delta es 0
    p = crit[(N4.PRIMARIO, "densenet121")]
    esperado_ap = np.mean([average_precision_score(datos.part.y, datos.prob[("densenet121", s)]) for s in S.SEMILLAS])
    assert p["ap"] == pytest.approx(esperado_ap, abs=1e-9) and p["delta_ap_vs_primario"] == 0
    assert len({f["criterio"] for f in r["criterios"]}) == 12
    assert crit[("ultima_epoca", "resnet50")]["dependencia_del_fold"].startswith("indirecta")
    assert crit[("ap_max", "resnet50")]["dependencia_del_fold"].startswith("directa")
    assert len(r["resumen_arquitectura"]) == 3 and len(r["curvas"]) > 0


def test_n4_epoca_fija_y_ventana_vs_calculo_manual(datos):
    c = datos.corridas[("densenet121", 42, 0)]
    tr = N4.trayectoria(c, N4.pesos_de_clase_fold(datos.part, 0))
    crit = N4.criterios(c, tr)
    assert crit["epoca_fija_10"][0] == [8] and crit["epoca_fija_4"][0] == [4]
    assert crit["ventana_pm1_elegida"][0] == [2, 3, 4] and crit["promedio_3_hasta_elegida"][0] == [1, 2, 3]
    assert crit["promedio_3_menor_perdida"][0] == [3, 4, 5]
    v = N4._vector(c, [2, 3, 4])
    assert np.allclose(v, (c.por_epoca[2] + c.por_epoca[3] + c.por_epoca[4]) / 3)


# ---------------------------------------------------------------- CLI de extremo a extremo
def test_ejecutar_todo_no_sobrescribe_y_exige_autorizacion(mundo, tmp_path):
    raiz, ruta, info, raiz_c = mundo
    nueva = tmp_path / "repo"
    shutil.copytree(raiz, nueva)
    cfg = S.configuracion(info)
    s = EJ.ejecutar(nueva, cfg, modo="todo", id_ejecucion="prueba", n_remuestreos=60, argv=["--modo", "todo"])
    base = nueva / "results/experimental_post_informe/prueba"
    for sub in ("n1_integridad/verificaciones.csv", "n2_ensambles/contrastes.csv", "n3_complementariedad/complementariedad.csv",
                "n4_trayectorias/criterios.csv", "trazabilidad_n1_n2_n3_n4.json"):
        assert (base / sub).is_file(), sub
    tz = json.loads((base / "trazabilidad_n1_n2_n3_n4.json").read_text())
    assert tz["acceso_test"] == "ninguno" and len(tz["sha256_entradas"]) == 45 * 4
    with pytest.raises(GuardError):
        EJ.ejecutar(nueva, cfg, modo="todo", id_ejecucion="prueba", n_remuestreos=60)      # no sobrescribe
    assert EJ.main(["--modo", "n1", "--id-ejecucion", "x", "--autorizacion", "no"]) == 2
    with pytest.raises(GuardError):
        C.preparar_salida(nueva, nueva / "results" / "otra_cosa" / "x")
    with pytest.raises(GuardError):
        C.preparar_salida(nueva, nueva / "results/experimental_post_informe/test/x")


def test_ejecutar_se_detiene_si_n1_falla(mundo, tmp_path):
    raiz, ruta, info, raiz_c = mundo
    nueva = tmp_path / "repo"
    shutil.copytree(raiz, nueva)
    shutil.rmtree(nueva / "results/r4_v2/phash_le8_v1/g2_baseline_v1/completa/resnet50__s42__f0")
    with pytest.raises(GuardError):
        EJ.ejecutar(nueva, S.configuracion(info), modo="todo", id_ejecucion="falla", n_remuestreos=20)
    assert (nueva / "results/experimental_post_informe/falla/n1_integridad/verificaciones.csv").is_file()
    assert not (nueva / "results/experimental_post_informe/falla/n2_ensambles").exists()
