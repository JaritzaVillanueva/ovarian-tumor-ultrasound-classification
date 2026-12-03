"""Pruebas con torch (CPU) sobre imágenes sintéticas diminutas; se omiten si torch no está instalado. Sin datos reales ni test."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from PIL import Image

from src.experimental_post_informe import comun as C
from src.experimental_post_informe.entrenamiento import ejecutar_e as X
from src.experimental_post_informe.entrenamiento import entrenador as T
from src.experimental_post_informe.entrenamiento import libro_mayor as L
from src.experimental_post_informe.entrenamiento import receta as R

from . import sintetico as S
from .test_entrenamiento import CFG


def test_cross_entropy_ponderada_normaliza_por_suma_de_pesos():
    logits = torch.tensor([[2.0, -1.0], [0.3, 0.9], [-0.5, 1.5]])
    y = torch.tensor([0, 1, 1])
    w = torch.tensor([4 / 7, 4.0])
    ce = torch.nn.CrossEntropyLoss(weight=w)(logits, y)
    por = torch.nn.functional.cross_entropy(logits, y, reduction="none")
    assert ce.item() == pytest.approx(float((por * w[y]).sum() / w[y].sum()))


def test_batch_sampler_dentro_de_dataloader_respeta_los_lotes():
    from torch.utils.data import DataLoader, Dataset
    from src.experimental_post_informe.entrenamiento.muestreador import MuestreadorBalanceado

    class D(Dataset):
        def __len__(self): return 60
        def __getitem__(self, i): return i, int(i < 15)
    mu = MuestreadorBalanceado(list(range(15)), list(range(15, 60)), 5, 5, 11, 4)
    dl = DataLoader(D(), batch_sampler=mu, num_workers=0)
    mu.set_epoca(3)
    vistos = [x.tolist() for x, _ in dl]
    assert vistos == mu.lotes_de_epoca(3)
    assert all(sum(1 for i in b if i < 15) == 5 for b in vistos)


@pytest.fixture()
def mini(tmp_path):
    ruta, info = S.crear_particion(tmp_path, n=100, n_pos=25, seed=2)
    img = tmp_path / "data/processed/x/train/images"
    img.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i, y in zip(info["ids"], info["y"]):
        base = 90 + 60 * int(y)
        Image.fromarray(np.clip(rng.normal(base, 40, (72, 72, 3)), 0, 255).astype("uint8")).save(img / f"{i}.jpg")
    cfg = copy.deepcopy(CFG)
    cfg["particion"] = {"ruta": ruta.relative_to(tmp_path).as_posix(), "sha256_bytes_archivo": info["sha"]}
    rc = cfg["receta_comun"]
    rc.update(image_size=64, batch_size=16, pasos_por_epoca=4, epocas_max=3, use_amp=False, pretrained=False)
    cfg["E1"]["scheduler"].update(warmup_pasos=2)
    cfg["E2"]["muestreador"].update(positivas_por_lote=5, negativas_por_lote=11, lotes_por_epoca=4)
    part = C.cargar_particion(ruta, sha256_esperado=info["sha"], esperado=info["esperado"], raiz=tmp_path)
    assert not part.problemas
    lm = L.LibroMayor(tmp_path / "libro.jsonl"); lm.crear()
    return tmp_path, cfg, part, lm


def fab(ctx):
    ctx.update(num_workers=0, pretrained=False, verificar_pesos=False)
    return T.BackendTorch(ctx)


@pytest.mark.parametrize("nombre", ["E0", "E1", "E2"])
def test_corrida_cpu_extremo_a_extremo(mini, nombre):
    root, cfg, part, lm = mini
    cfg["receta_comun"]["epocas_max"] = 3
    ctx = X.contexto(root, cfg, part, nombre=nombre, semilla=42, fold=0, dir_c=root / "salida" / nombre)
    ctx["epocas_max"] = 3
    Path(ctx["dir"]).mkdir(parents=True)
    res = T.ejecutar_corrida(ctx, fab(ctx))
    d = Path(ctx["dir"])
    rc = json.loads((d / "run_config.json").read_text(encoding="utf-8"))
    assert rc["estado"] == "completada" and rc["acceso_test"] == "ninguno" and 1 <= rc["epoca_elegida"] <= 3
    pe = (d / "predicciones_externas.csv").read_text(encoding="utf-8").splitlines()
    assert len(pe) - 1 == len(ctx["ids_ext"]) and (d / "checkpoint_mejor.pth").is_file()
    h = json.loads((d / "historial.json").read_text(encoding="utf-8"))
    if nombre == "E1":
        paso_final = rc["epocas_ejecutadas"] * 4
        assert h["lr_fin_epoca"][-1] == pytest.approx(1e-4 * R.multiplicador(paso_final - 1, lr_pico=1e-4, lr_min=1e-6, warmup=2, total=12))
    else:
        assert all(v == pytest.approx(1e-4) for v in h["lr_fin_epoca"])


def test_e0_y_e1_comparten_orden_de_lotes_y_e0_es_reproducible(mini):
    root, cfg, part, lm = mini
    def lotes(nombre):
        ctx = X.contexto(root, cfg, part, nombre=nombre, semilla=42, fold=0, dir_c=root / "x")
        b = fab(ctx); b.preparar(); b.fijar_epoca(1)
        return [y.tolist() for _, y in b.loader]
    assert lotes("E0") == lotes("E1") == lotes("E0")
