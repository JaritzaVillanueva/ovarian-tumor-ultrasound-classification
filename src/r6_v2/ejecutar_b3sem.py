"""Ejecutor de la ampliación de B-híbrida (D-079): `humo` y `completa` de las semillas 43 y 44 (30 corridas) en un SOLO proceso, secuencial.

No reimplementa nada: delega en `src.r5_v2.g3b_ejecutar.main` con la configuración de G3b inyectada (solo cambia `diseno.raiz_resultados`), de modo que
la receta de G2, el ROI, los recortes existentes, las guardas de integridad, la comparabilidad con A, el humo previo y la regla de no repetir una
corrida válida son EXACTAMENTE los de G3b. No entrena U-Net, no regenera recortes y no abre el conjunto de prueba.

CLI (desde la raíz del repositorio; una sola ejecución a la vez):
    python -B -X pycache_prefix=<directorio nuevo y vacío fuera del repositorio> -m src.r6_v2.ejecutar_b3sem --modo humo     --autorizacion-ejecucion CONFIRMADO:D-079
    python -B -X pycache_prefix=<directorio nuevo y vacío fuera del repositorio> -m src.r6_v2.ejecutar_b3sem --modo completa --autorizacion-ejecucion CONFIRMADO:D-079
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.r4_v2.common import RAIZ_REPO, GuardError
from src.r5_v2 import g3b_comun as G
from src.r5_v2 import g3b_ejecutar as E

from . import ampliacion_b3sem as A

MIN_MIB_LIBRES = 6000        # ConvNeXt-Tiny ya tuvo un OutOfMemoryError en R4 con la GPU ocupada: no se lanza con menos memoria libre


def memoria_gpu_libre_mib() -> int | None:
    """Memoria libre (MiB) de la GPU 0 según nvidia-smi; None si no se puede consultar."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return int(r.stdout.strip().splitlines()[0]) if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def exigir_base_original(root, config) -> None:
    """La base de la ampliación (B-híbrida con la semilla 42) debe estar completa e intacta en la carpeta ORIGINAL, y esa carpeta no debe contener otras semillas."""
    raiz = G.raiz_condicion(root, config, A.CONDICION, "completa")
    esperadas = {f"{a}__s{s}__f{k}" for a in config["diseno"]["arquitecturas"] for s in A.SEMILLAS_ORIGINALES for k in config["diseno"]["folds"]}
    presentes = {p.name for p in raiz.iterdir() if p.is_dir()} if raiz.is_dir() else set()
    if presentes != esperadas:
        raise GuardError(f"la carpeta original de B-híbrida ({raiz.as_posix()}) debe contener exactamente las {len(esperadas)} corridas de la semilla 42 "
                         f"(faltan {sorted(esperadas - presentes)[:3]}; sobran {sorted(presentes - esperadas)[:3]})")
    faltan = [i for i in sorted(esperadas) if G.corrida_completada(raiz / i) is None]
    if faltan:
        raise GuardError(f"corridas originales de B-híbrida sin intento completado: {faltan[:3]}")


def main(argv=None, *, root=None, config=None, memoria_libre=memoria_gpu_libre_mib, **inyecciones) -> int:
    ap = argparse.ArgumentParser(description="D-079: ampliación de B-híbrida (semillas 43 y 44) con la receta y los recortes originales de G3b")
    ap.add_argument("--modo", required=True, choices=("humo", "completa"))
    ap.add_argument("--autorizacion-ejecucion", required=True, help=f"exactamente {A.AUTORIZACION}")
    ap.add_argument("--min-mib-libres", type=int, default=MIN_MIB_LIBRES, help="memoria GPU libre mínima para lanzar (por defecto %(default)s MiB)")
    args = ap.parse_args(argv)
    root = Path(root or RAIZ_REPO).resolve()
    try:
        A.exigir_autorizacion(args.autorizacion_ejecucion)
        original = config or G.cargar_config_g3b(root / G.CONFIG_REL)
        exigir_base_original(root, original)
        libre = memoria_libre()
        if libre is None:
            raise GuardError("no se pudo consultar la memoria de la GPU con nvidia-smi: la ampliación se ejecuta solo en la GPU de Falcon")
        if libre < args.min_mib_libres:
            raise GuardError(f"memoria GPU libre insuficiente ({libre} MiB < {args.min_mib_libres} MiB): GPU compartida ocupada; no se lanza")
        print(f"GPU: {libre} MiB libres | raíz de las corridas nuevas: {A.RAIZ_AMPLIACION} | corridas originales de B-híbrida (semilla 42): intactas")
        argv2 = ["--modo", args.modo, "--condicion", A.CONDICION, "--autorizacion-ejecucion", args.autorizacion_ejecucion]
        if args.modo == "completa":
            argv2 += ["--semillas", *map(str, A.SEMILLAS_NUEVAS)]
        return E.main(argv2, root=root, config=A.config_ampliada(original), **inyecciones)
    except GuardError as exc:
        print(f"DETENIDO: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
