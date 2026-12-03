"""Orquestación de UNA corrida (independiente de torch, probada con un backend simulado) y backend de torch.

Orden garantizado: [preparar] → por época {entrenar, validar en el fold INTERNO, selector} → cargar el mejor checkpoint →
predecir el fold EXTERNO una sola vez. El fold externo no se toca durante el entrenamiento ni influye en ninguna decisión.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from src.r4_v2.common import GuardError, escribir_csv_nuevo, escribir_json_nuevo, sha256_archivo

from . import receta as R

HIST_CLAVES = ("train_loss", "train_acc", "val_loss_unweighted", "val_acc", "lr_fin_epoca", "segundos_epoca")


def ejecutar_corrida(ctx: dict, backend, *, reloj=time.perf_counter) -> dict:
    """ctx: config (dict del JSON), nombre, semilla, fold, ids_val (imágenes del fold interno), ids_ext, y_ext, dir (nuevo)."""
    cfg = ctx["config"]["receta_comun"]
    sel = R.Selector(cfg["seleccion"]["early_stopping"]["paciencia"], cfg["seleccion"]["early_stopping"]["min_delta"], ctx["epocas_max"])
    dir_c = Path(ctx["dir"])
    hist = {k: [] for k in HIST_CLAVES}
    filas_val = []
    backend.preparar()
    inicio = reloj()
    for e in range(1, ctx["epocas_max"] + 1):
        t0 = reloj()
        backend.fijar_epoca(e)
        tr_loss, tr_acc, lr_fin = backend.entrenar_epoca(e)
        val_loss, val_acc, y_val, p_val = backend.validar_interna()
        seg = reloj() - t0
        guardar, detener = sel.actualizar(val_loss)
        if guardar:
            backend.guardar_checkpoint(dir_c / "checkpoint_mejor.pth")
        for k, v in zip(HIST_CLAVES, (tr_loss, tr_acc, val_loss, val_acc, lr_fin, seg)):
            hist[k].append(float(v))
        if len(p_val) != len(ctx["ids_val"]):
            raise GuardError("la validación interna no devolvió una probabilidad por imagen")
        filas_val += [{"epoch": e, "image_id": i, "y_true": int(y), "probability_malignant": repr(float(p))}
                      for i, y, p in zip(ctx["ids_val"], y_val, p_val)]
        if detener:
            break
    seg_entrenamiento = float(sum(hist["segundos_epoca"]))
    epoca = sel.elegida
    backend.cargar_checkpoint(dir_c / "checkpoint_mejor.pth")
    ids_ext, y_ext, p_ext = backend.predecir_externo()          # ÚNICO acceso al fold externo
    if list(ids_ext) != list(ctx["ids_ext"]) or not np.array_equal(np.asarray(y_ext), np.asarray(ctx["y_ext"])):
        raise GuardError("la predicción externa no corresponde a las imágenes y etiquetas del fold externo")
    p_ext = np.asarray(p_ext, dtype=np.float32)
    if not np.isfinite(p_ext).all() or ((p_ext < 0) | (p_ext > 1)).any():
        raise GuardError("probabilidades externas no válidas")
    escribir_csv_nuevo(dir_c / "probabilidades_validacion_interna_por_epoca.csv", filas_val, ["epoch", "image_id", "y_true", "probability_malignant"])
    escribir_csv_nuevo(dir_c / "predicciones_externas.csv",
                       [{"image_id": i, "y_true": int(y), "probability_malignant": repr(float(p)), "epoca_elegida": epoca}
                        for i, y, p in zip(ids_ext, y_ext, p_ext)], ["image_id", "y_true", "probability_malignant", "epoca_elegida"])
    escribir_json_nuevo(dir_c / "historial.json", hist)
    recursos = backend.recursos()
    recursos.update({"segundos_entrenamiento": seg_entrenamiento, "segundos_total_corrida": float(reloj() - inicio),
                     "epocas_ejecutadas": sel.epoca, "pasos_optimizador": sel.epoca * ctx["pasos_por_epoca"]})
    escribir_json_nuevo(dir_c / "recursos.json", recursos)
    ckpt = dir_c / "checkpoint_mejor.pth"
    resumen = {"estado": "completada", "id": ctx["id"], "config": ctx["nombre"], "semilla": ctx["semilla"], "fold": ctx["fold"],
               "fold_interno": ctx["fold_interno"], "epoca_elegida": epoca, "epocas_ejecutadas": sel.epoca, "motivo_parada": sel.motivo,
               "val_loss_interna_elegida": sel.mejor, "lr_final": hist["lr_fin_epoca"][-1], "n_train": ctx["n_train"],
               "pos_train": ctx["pos_train"], "n_val_interna": len(ctx["ids_val"]), "n_ext": len(ids_ext),
               "pesos_clase": list(ctx["pesos"]), "segundos_entrenamiento": seg_entrenamiento,
               "sha256_checkpoint": sha256_archivo(ckpt) if ckpt.is_file() else None,
               "sha256_predicciones_externas": sha256_archivo(dir_c / "predicciones_externas.csv"),
               "sha256_probabilidades_validacion_interna": sha256_archivo(dir_c / "probabilidades_validacion_interna_por_epoca.csv"),
               "huellas_muestreo": ctx.get("huellas_muestreo"), "receta": cfg, "acceso_test": "ninguno"}
    escribir_json_nuevo(dir_c / "run_config.json", resumen)
    return resumen


# ---------------------------------------------------------------- backend de torch (Falcon; probado localmente solo si hay torch)
class BackendTorch:
    def __init__(self, ctx: dict):
        self.ctx = ctx
        self.pretrained = ctx.get("pretrained", True)
        self.verificar_pesos = ctx.get("verificar_pesos", True)

    def preparar(self):
        import torch
        import torch.nn as nn
        from torch.cuda.amp import GradScaler
        from torch.utils.data import DataLoader
        from src.classification import models as modelos
        from src.classification.dataloader import _worker_init_fn, create_dataloader
        from src.classification.train import set_seed
        from src.classification.transforms import get_train_transforms, get_val_transforms
        from src.r4_v2.dataset_lesiones import DatasetLesiones
        from .muestreador import MuestreadorBalanceado

        c, cfg = self.ctx, self.ctx["config"]["receta_comun"]
        nombre, semilla, size, nw = c["nombre"], c["semilla"], cfg["image_size"], c.get("num_workers", 4)
        self.torch, self.nn = torch, nn
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(semilla)
        ds_train = DatasetLesiones(c["root"], c["filas_train"], get_train_transforms(cfg["aumento"], size))
        self.ds_val = DatasetLesiones(c["root"], c["filas_val"], get_val_transforms(size))
        bs = cfg["batch_size"]
        self.sampler = None
        if nombre == "E2":
            m = c["config"]["E2"]["muestreador"]
            y_tr = [r["label_v2"] for r in c["filas_train"]]
            self.sampler = MuestreadorBalanceado([i for i, v in enumerate(y_tr) if v == 1], [i for i, v in enumerate(y_tr) if v == 0], semilla,
                                                 m["positivas_por_lote"], m["negativas_por_lote"], m["lotes_por_epoca"])
            self.loader = DataLoader(ds_train, batch_sampler=self.sampler, num_workers=nw, pin_memory=True, worker_init_fn=_worker_init_fn,
                                     generator=torch.Generator().manual_seed(semilla))
        else:
            self.loader = create_dataloader(ds_train, batch_size=bs, shuffle=True, num_workers=nw, seed=semilla)
        self.val_loader = create_dataloader(self.ds_val, batch_size=bs, shuffle=False, num_workers=nw, seed=semilla)
        self.pasos = len(self.loader)
        if self.pasos != c["pasos_por_epoca"]:
            raise GuardError(f"pasos por época {self.pasos} != {c['pasos_por_epoca']} (presupuesto de actualizaciones)")
        set_seed(semilla)
        self.model = modelos.create_densenet121_classifier(pretrained=self.pretrained, num_classes=2, freeze_backbone=False)
        self.procedencia = None
        if self.verificar_pesos:
            from src.r4_v2 import pesos as W
            ref = W.cargar_referencia(c["root"])
            proc = W.procedencia_tras_instanciar("densenet121", self.model, pretrained=True)
            self.procedencia = {**proc, **W.versiones_torch(), **W.comparar_con_referencia("densenet121", proc, ref, W.versiones_torch())}
        self.model = self.model.to(self.device)
        w = torch.tensor(c["pesos"], dtype=torch.float32)
        self.criterion = nn.CrossEntropyLoss(weight=w.to(self.device))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg["learning_rate_pico"], weight_decay=cfg["weight_decay"])
        for g in self.optimizer.param_groups:
            g["base_lr"] = cfg["learning_rate_pico"]
        self.scaler = GradScaler() if (cfg["use_amp"] and torch.cuda.is_available()) else None
        sch = c["config"][nombre].get("scheduler")
        self.lr_fn = None
        if sch:
            kw = dict(lr_pico=sch["lr_pico"], lr_min=sch["lr_min"], warmup=sch["warmup_pasos"], total=c["epocas_max"] * self.pasos)
            self.lr_fn = lambda paso0: R.multiplicador(paso0, **kw)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self._pico = cfg["learning_rate_pico"]

    def fijar_epoca(self, e):
        if self.sampler is not None:
            self.sampler.set_epoca(e)

    def entrenar_epoca(self, e):
        from src.classification.train import train_one_epoch
        loss, acc = train_one_epoch(self.model, self.loader, self.criterion, self.optimizer, self.device, scaler=self.scaler,
                                    lr_fn=self.lr_fn, step_offset=(e - 1) * self.pasos)
        self._sync()
        return loss, acc, self.optimizer.param_groups[0]["lr"]

    def validar_interna(self):
        from src.classification.train import validate_one_epoch
        _, ul, acc, y, p = validate_one_epoch(self.model, self.val_loader, self.nn.CrossEntropyLoss().to(self.device), self.device, return_predictions=True)
        self._sync()
        return float(ul), float(acc), y, p

    def _sync(self):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def guardar_checkpoint(self, path):
        self.torch.save(self.model.state_dict(), path)

    def cargar_checkpoint(self, path):
        self.model.load_state_dict(self.torch.load(path, map_location=self.device, weights_only=True))

    def predecir_externo(self):
        """Primer y único acceso al fold externo (tras seleccionar el checkpoint)."""
        from src.classification.dataloader import create_dataloader
        from src.classification.evaluate import predict
        from src.classification.transforms import get_val_transforms
        from src.r4_v2.dataset_lesiones import DatasetLesiones
        c = self.ctx
        ds = DatasetLesiones(c["root"], c["filas_ext"], get_val_transforms(c["config"]["receta_comun"]["image_size"]))
        loader = create_dataloader(ds, batch_size=c["config"]["receta_comun"]["batch_size"], shuffle=False, num_workers=c.get("num_workers", 4), seed=c["semilla"])
        y, _, p = predict(self.model, loader, self.device)
        return [r["image_id"] for r in c["filas_ext"]], y, p

    def recursos(self):
        t = self.torch
        cuda = t.cuda.is_available()
        import platform
        return {"dispositivo": str(self.device), "gpu": t.cuda.get_device_name(0) if cuda else None,
                "memoria_maxima_asignada_bytes": int(t.cuda.max_memory_allocated()) if cuda else None,
                "torch": t.__version__, "python": sys.version.split()[0], "plataforma": platform.platform(),
                "amp_efectivo": self.scaler is not None, "procedencia_pesos": self.procedencia,
                "huellas_muestreo": None}
