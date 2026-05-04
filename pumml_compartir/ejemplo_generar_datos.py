"""
================================================================================
PUMML — Validación y visualización de datos reales
Autores : Hugo A. Torres & Claude (Anthropic)
Fecha   : Mayo 2026
================================================================================

Este script valida un archivo .npz generado por el pipeline HEP con pileup
y genera una figura de ejemplo antes de lanzar el entrenamiento.

El .npz debe tener las claves:
  X : (N, 3, 36, 36)  float32  — imágenes de entrada
  Y : (N, 1, 36, 36)  float32  — imagen objetivo (neutras LV)

Ejecutar:
  python ejemplo_generar_datos.py --entrada ruta/a/jets_pumml.npz

Después de validar, entrenar con:
  python pumml_unet.py --data ruta/a/jets_pumml.npz --outdir resultados/
================================================================================
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt


def validar_dataset(ruta: str):
    """Carga y valida un .npz del pipeline HEP antes de entrenar.

    Comprueba dimensiones, tipos y rangos físicos esperados para
    detectar problemas de formato temprano.
    """
    print(f"Cargando: {ruta}")
    data = np.load(ruta)

    for clave in ["X", "Y"]:
        if clave not in data.files:
            raise KeyError(f"Falta la clave '{clave}' en el archivo .npz")

    X = data["X"]
    Y = data["Y"]

    print(f"  X (entrada) : {X.shape}  dtype={X.dtype}")
    print(f"  Y (objetivo): {Y.shape}  dtype={Y.dtype}")

    assert X.ndim == 4,              f"X debe ser 4D, tiene {X.ndim}D"
    assert X.shape[1] == 3,          f"X debe tener 3 canales, tiene {X.shape[1]}"
    assert Y.shape[1] == 1,          f"Y debe tener 1 canal, tiene {Y.shape[1]}"
    assert X.shape[0] == Y.shape[0], "X e Y tienen distinto número de muestras"
    assert X.min() >= 0.0,           "X contiene valores negativos (pT no puede ser negativo)"
    assert Y.min() >= 0.0,           "Y contiene valores negativos"

    print(f"\n  Jets totales    : {X.shape[0]}")
    print(f"  Resolución      : {X.shape[2]}×{X.shape[3]} píxeles")
    print(f"  pT máx en X     : {X.max():.3f} GeV/píxel")
    print(f"  pT máx en Y     : {Y.max():.3f} GeV/píxel")

    if "mu" in data.files:
        print(f"  μ (pileup)      : {data['mu'].mean():.1f} (media)")
    if "jet_pt" in data.files:
        print(f"  pT del jet      : {data['jet_pt'].mean():.1f} GeV (media)")
    if "pu_fraction" in data.files:
        print(f"  Fracción PU     : {data['pu_fraction'].mean():.3f} (media)")

    print("\n  Validación correcta — listo para entrenar.")
    return data


def visualizar_ejemplos(data: dict, n: int = 4, salida: str = "ejemplos_jets.png"):
    """Muestra los 3 canales de entrada y el objetivo para los primeros n jets."""
    X = data["X"]
    Y = data["Y"]
    n = min(n, X.shape[0])

    fig, axes = plt.subplots(n, 4, figsize=(14, 4 * n))
    if n == 1:
        axes = axes[None, :]

    titulos = [
        "canal 0: cargadas LV",
        "canal 1: cargadas PU",
        "canal 2: neutras total",
        "objetivo: neutras LV",
    ]

    for i in range(n):
        imgs = [X[i, 0], X[i, 1], X[i, 2], Y[i, 0]]
        for j, img in enumerate(imgs):
            ax   = axes[i, j]
            vmax = float(img.max()) if img.max() > 0 else 1.0
            im   = ax.imshow(img, origin="lower", interpolation="nearest",
                             vmin=0, vmax=vmax, cmap="viridis")
            ax.set_title(f"Jet {i} — {titulos[j]}", fontsize=9)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("PUMML — Hugo A. Torres & Claude (Anthropic)", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(salida, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figura guardada en: {salida}")


def main():
    parser = argparse.ArgumentParser(
        description="PUMML — Validación de datos reales del pipeline HEP"
    )
    parser.add_argument(
        "--entrada", type=str, required=True,
        help="Ruta al .npz generado por el pipeline (con claves X e Y)",
    )
    parser.add_argument(
        "--n-ejemplos", type=int, default=4,
        help="Número de jets a mostrar en la figura (default: 4)",
    )
    parser.add_argument(
        "--sin-figura", action="store_true",
        help="No generar la figura de ejemplos",
    )
    args = parser.parse_args()

    data = validar_dataset(args.entrada)

    if not args.sin_figura:
        salida_fig = args.entrada.replace(".npz", "_ejemplos.png")
        visualizar_ejemplos(data, n=args.n_ejemplos, salida=salida_fig)

    print(f"\nPara entrenar:")
    print(f"  python pumml_unet.py --data {args.entrada} --outdir resultados/")


if __name__ == "__main__":
    main()
