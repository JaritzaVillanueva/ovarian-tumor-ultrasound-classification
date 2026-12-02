"""Ejecutor de la ampliación de C (D-081): `humo` y `completa` de las semillas 43 y 44 (30 corridas) en un SOLO proceso, secuencial.

Igual que `ejecutar_b3sem` (D-079): delega en `src.r5_v2.g3b_ejecutar.main` con la configuración de G3b inyectada (solo cambia `diseno.raiz_resultados`);
la receta de G2, el ROI, los recortes `gt` existentes, la integridad, la comparabilidad con A, el humo previo y la regla de no repetir una corrida válida
son los de G3b. No entrena U-Net, no regenera recortes, no abre el conjunto de prueba y no modifica ninguna carpeta existente.

CLI (desde la raíz del repositorio; una sola ejecución a la vez):
    python -B -X pycache_prefix=<directorio nuevo y vacío fuera del repositorio> -m src.r6_v2.ejecutar_c3sem --modo humo     --autorizacion-ejecucion CONFIRMADO:D-081
    python -B -X pycache_prefix=<directorio nuevo y vacío fuera del repositorio> -m src.r6_v2.ejecutar_c3sem --modo completa --autorizacion-ejecucion CONFIRMADO:D-081
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.r4_v2.common import RAIZ_REPO, GuardError
from src.r5_v2 import g3b_comun as G
from src.r5_v2 import g3b_ejecutar as E

from . import ampliacion_b3sem as AB
from . import ampliacion_c3sem as AC
from .ejecutar_b3sem import MIN_MIB_LIBRES, memoria_gpu_libre_mib


def exigir_base_original(root, config) -> None:
    """La base (C con la semilla 42) debe estar completa e intacta en su carpeta ORIGINAL, que no debe contener otras semillas."""
    raiz = G.raiz_condicion(root, config, AC.CONDICION, "completa")
    esperadas = {f"{a}__s{s}__f{k}" for a in config["diseno"]["arquitecturas"] for s in AC.SEMILLAS_ORIGINALES for k in config["diseno"]["folds"]}
    presentes = {p.name for p in raiz.iterdir() if p.is_dir()} if raiz.is_dir() else set()
    if presentes != esperadas:
        raise GuardError(f"la carpeta original de C ({raiz.as_posix()}) debe contener exactamente las {len(esperadas)} corridas de la semilla 42 "
                         f"(faltan {sorted(esperadas - presentes)[:3]}; sobran {sorted(presentes - esperadas)[:3]})")
    faltan = [i for i in sorted(esperadas) if G.corrida_completada(raiz / i) is None]
    if faltan:
        raise GuardError(f"corridas originales de C sin intento completado: {faltan[:3]}")


def main(argv=None, *, root=None, config=None, memoria_libre=memoria_gpu_libre_mib, **inyecciones) -> int:
    ap = argparse.ArgumentParser(description="D-081: ampliación de C (semillas 43 y 44) con la receta y los recortes gt originales de G3b")
    ap.add_argument("--modo", required=True, choices=("humo", "completa"))
    ap.add_argument("--autorizacion-ejecucion", required=True, help=f"exactamente {AC.AUTORIZACION}")
    ap.add_argument("--min-mib-libres", type=int, default=MIN_MIB_LIBRES, help="memoria GPU libre mínima para lanzar (por defecto %(default)s MiB)")
    args = ap.parse_args(argv)
    root = Path(root or RAIZ_REPO).resolve()
    try:
        AC.exigir_autorizacion(args.autorizacion_ejecucion)
        original = config or G.cargar_config_g3b(root / G.CONFIG_REL)
        exigir_base_original(root, original)
        libre = memoria_libre()
        if libre is None:
            raise GuardError("no se pudo consultar la memoria de la GPU con nvidia-smi: la ampliación se ejecuta solo en la GPU de Falcon")
        if libre < args.min_mib_libres:
            raise GuardError(f"memoria GPU libre insuficiente ({libre} MiB < {args.min_mib_libres} MiB): GPU compartida ocupada; no se lanza")
        print(f"GPU: {libre} MiB libres | raíz de las corridas nuevas de C: {AC.RAIZ_C} | corridas originales de C (semilla 42) y de D-079 ({AB.RAIZ_AMPLIACION}): intactas")
        argv2 = ["--modo", args.modo, "--condicion", AC.CONDICION, "--autorizacion-ejecucion", args.autorizacion_ejecucion]
        if args.modo == "completa":
            argv2 += ["--semillas", *map(str, AC.SEMILLAS_NUEVAS)]
        return E.main(argv2, root=root, config=AC.config_ampliada_c(original), **inyecciones)
    except GuardError as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
