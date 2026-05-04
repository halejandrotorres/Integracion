"""
================================================================================
PUMML — Ejemplo de generación de datos
Autores : Hugo A. Torres & Claude (Anthropic)
Fecha   : Mayo 2026
================================================================================

Este script muestra cómo construir un dataset PUMML (.npz) listo para
entrenar la red U-Net definida en pumml_unet.py.

Hay dos casos de uso:

  CASO 1 — Datos sintéticos (sin necesidad de FastJet ni MadGraph)
    Genera constituyentes aleatorios con una clase PseudoJet mínima.
    Útil para verificar que la instalación funciona y entender el formato.

  CASO 2 — Datos reales desde un run del pipeline HEP
    Carga directamente el archivo _pumml.npz que genera workflow_core_pileup.py
    y lo valida antes de pasarlo al entrenamiento.

Ejecutar:
  python ejemplo_generar_datos.py --modo sintetico --n-jets 2000 --salida datos_prueba.npz
  python ejemplo_generar_datos.py --modo real      --entrada run_pruf1_.../antikt_R0.4/jets_...pumml.npz
================================================================================
"""

import argparse
import math
import numpy as np
import matplotlib.pyplot as plt

from pumml_unet import build_pumml_sample, stack_pumml_samples


# ==============================================================================
# CASO 1 — Generador de datos sintéticos
# ==============================================================================

class PseudoJetMinimo:
    """Réplica mínima de un PseudoJet de FastJet para pruebas.

    En producción estos objetos los entrega FastJet tras correr anti-kT.
    Aquí los simulamos con valores aleatorios para poder ejecutar el pipeline
    sin necesidad de tener MadGraph ni Pythia instalados.
    """

    def __init__(self, pt: float, eta: float, phi: float):
        self._pt  = float(pt)
        self._eta = float(eta)
        self._phi = float(phi)

    def pt(self)  -> float: return self._pt
    def eta(self) -> float: return self._eta
    def phi(self) -> float: return self._phi


def _generar_constituyentes(mu: int, rng: np.random.Generator) -> list:
    """Genera una lista de constituyentes sintéticos para un jet.

    Cada elemento de la lista es una tupla:
        (PseudoJet, pid, es_cargado, es_pileup, id_vertice)

    Distribuciones elegidas para imitar un jet de quark ligero con pileup:
      - Partículas cargadas LV : concentradas en el eje, pT exponencial
      - Partículas cargadas PU : distribuidas uniformemente en la ventana
      - Partículas neutras     : mezcla LV + PU con fracción proporcional a μ
    """
    constituyentes = []

    # --- Partículas cargadas del vértice primario (LV) ---
    n_ch_lv = rng.poisson(lam=12)
    for _ in range(n_ch_lv):
        pt   = rng.exponential(scale=4.0) + 0.6     # GeV, cola exponencial
        deta = rng.normal(loc=0.0, scale=0.15)       # concentradas en el eje
        dphi = rng.normal(loc=0.0, scale=0.15)
        cj   = PseudoJetMinimo(pt, deta, dphi)
        # tupla: (PseudoJet, PDG_id, es_cargado, es_pileup, id_vertice)
        constituyentes.append((cj, 211, True, False, 0))   # pion+ LV

    # --- Partículas cargadas de pileup (PU) ---
    # El número de cargadas PU crece con μ (más colisiones de fondo)
    n_ch_pu = rng.poisson(lam=max(1, mu // 10))
    for _ in range(n_ch_pu):
        pt   = rng.exponential(scale=1.5) + 0.6
        deta = rng.uniform(-0.42, 0.42)              # distribuidas por toda la ventana
        dphi = rng.uniform(-0.42, 0.42)
        cj   = PseudoJetMinimo(pt, deta, dphi)
        constituyentes.append((cj, 211, True, True, 1))    # pion+ PU

    # --- Partículas neutras (mezcla LV y PU) ---
    n_neu = rng.poisson(lam=18)
    fraccion_pu = min(0.9, mu / 200.0)   # a mayor pileup, más neutras son PU
    for _ in range(n_neu):
        pt      = rng.exponential(scale=2.5) + 0.1
        deta    = rng.normal(loc=0.0, scale=0.22)
        dphi    = rng.normal(loc=0.0, scale=0.22)
        es_pu   = rng.random() < fraccion_pu
        vertice = 1 if es_pu else 0
        cj      = PseudoJetMinimo(pt, deta, dphi)
        constituyentes.append((cj, 22, False, es_pu, vertice))   # fotón / neutro

    return constituyentes


def generar_dataset_sintetico(n_jets: int, mu: int, salida: str, semilla: int = 42):
    """Genera un dataset PUMML sintético y lo guarda en formato .npz.

    Parámetros
    ----------
    n_jets  : número de jets a generar
    mu      : número medio de interacciones de pileup por evento
    salida  : ruta del archivo .npz de salida
    semilla : semilla aleatoria para reproducibilidad
    """
    rng = np.random.default_rng(semilla)
    muestras = []

    print(f"Generando {n_jets} jets sintéticos con μ={mu} ...")

    for i in range(n_jets):
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n_jets} jets procesados")

        constituyentes = _generar_constituyentes(mu=mu, rng=rng)

        # Parámetros del jet (simulados)
        jet_pt  = float(rng.uniform(30.0, 300.0))   # GeV
        jet_eta = float(rng.uniform(-2.4, 2.4))
        jet_phi = float(rng.uniform(-math.pi, math.pi))
        jet_m   = float(rng.uniform(5.0, 60.0))      # GeV

        muestra = build_pumml_sample(
            const_info        = constituyentes,
            jet_pt            = jet_pt,
            jet_eta           = jet_eta,
            jet_phi           = jet_phi,
            jet_m             = jet_m,
            flavour           = 1,     # quark u (simplificado)
            mu                = mu,
            source_event_idx  = i,
            accepted_event_idx= i,
            R                 = 0.4,
        )
        muestras.append(muestra)

    dataset = stack_pumml_samples(muestras)
    np.savez(salida, **dataset)

    print(f"\nDataset guardado en: {salida}")
    print(f"  X (entrada) : {dataset['X'].shape}   → {dataset['X'].dtype}")
    print(f"  Y (objetivo): {dataset['Y'].shape}   → {dataset['Y'].dtype}")
    print(f"  μ medio     : {dataset['mu'].mean():.1f}")
    print(f"  pT medio    : {dataset['jet_pt'].mean():.1f} GeV")
    return dataset


# ==============================================================================
# CASO 2 — Validación de datos reales del pipeline HEP
# ==============================================================================

def validar_dataset_real(ruta: str):
    """Carga y valida un .npz generado por workflow_core_pileup.py.

    Comprueba las dimensiones, tipos y rangos físicos esperados antes de
    lanzar el entrenamiento, para detectar problemas temprano.
    """
    print(f"\nCargando dataset real: {ruta}")
    data = np.load(ruta)

    claves_requeridas = ["X", "Y"]
    for clave in claves_requeridas:
        if clave not in data.files:
            raise KeyError(f"Falta la clave '{clave}' en el archivo .npz")

    X = data["X"]
    Y = data["Y"]

    print(f"  X : {X.shape}  dtype={X.dtype}")
    print(f"  Y : {Y.shape}  dtype={Y.dtype}")

    # Comprobaciones de forma
    assert X.ndim == 4,          f"X debe ser 4D, tiene {X.ndim}D"
    assert X.shape[1] == 3,      f"X debe tener 3 canales, tiene {X.shape[1]}"
    assert Y.shape[1] == 1,      f"Y debe tener 1 canal, tiene {Y.shape[1]}"
    assert X.shape[0] == Y.shape[0], "X e Y tienen distinto número de muestras"
    assert X.shape[2] == X.shape[3], "Las imágenes deben ser cuadradas"

    # Comprobaciones físicas básicas
    assert X.min() >= 0.0, "X contiene valores negativos (pT no puede ser negativo)"
    assert Y.min() >= 0.0, "Y contiene valores negativos"

    n = X.shape[0]
    px = X.shape[2]
    print(f"\n  Jets totales    : {n}")
    print(f"  Resolución      : {px}×{px} píxeles")
    print(f"  pT máx en X     : {X.max():.3f} GeV/píxel")
    print(f"  pT máx en Y     : {Y.max():.3f} GeV/píxel")

    if "mu" in data.files:
        print(f"  μ (pileup)      : {data['mu'].mean():.1f} (media)")
    if "jet_pt" in data.files:
        print(f"  pT del jet      : {data['jet_pt'].mean():.1f} GeV (media)")
    if "pu_fraction" in data.files:
        print(f"  Fracción PU     : {data['pu_fraction'].mean():.3f} (media)")

    print("\n  Validación correcta — el archivo está listo para entrenar.")
    return data


# ==============================================================================
# Visualización rápida de ejemplos
# ==============================================================================

def visualizar_ejemplos(dataset: dict, n: int = 4, salida: str = "ejemplos_jets.png"):
    """Muestra los 3 canales de entrada y el objetivo para los primeros n jets."""
    X = dataset["X"]
    Y = dataset["Y"]
    n = min(n, X.shape[0])

    fig, axes = plt.subplots(n, 4, figsize=(14, 4 * n))
    if n == 1:
        axes = axes[None, :]

    titulos = ["canal 0: cargadas LV", "canal 1: cargadas PU",
               "canal 2: neutras total", "objetivo: neutras LV"]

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


# ==============================================================================
# Punto de entrada
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PUMML — Ejemplo de generación de datos"
    )
    parser.add_argument(
        "--modo", choices=["sintetico", "real"], default="sintetico",
        help="'sintetico': genera datos aleatorios | 'real': valida un .npz existente",
    )
    parser.add_argument(
        "--n-jets", type=int, default=2000,
        help="Número de jets a generar (solo en modo sintético)",
    )
    parser.add_argument(
        "--mu", type=int, default=50,
        help="Número medio de interacciones de pileup (solo en modo sintético)",
    )
    parser.add_argument(
        "--salida", type=str, default="pumml_ejemplo.npz",
        help="Archivo .npz de salida (modo sintético) o de visualización (modo real)",
    )
    parser.add_argument(
        "--entrada", type=str, default=None,
        help="Ruta al .npz real a validar (modo real)",
    )
    parser.add_argument(
        "--semilla", type=int, default=42,
        help="Semilla aleatoria para reproducibilidad",
    )
    parser.add_argument(
        "--sin-figura", action="store_true",
        help="No generar la figura de ejemplos",
    )
    args = parser.parse_args()

    if args.modo == "sintetico":
        dataset = generar_dataset_sintetico(
            n_jets  = args.n_jets,
            mu      = args.mu,
            salida  = args.salida,
            semilla = args.semilla,
        )
        if not args.sin_figura:
            visualizar_ejemplos(dataset, n=4,
                                salida=args.salida.replace(".npz", "_ejemplos.png"))

        print("\nPara entrenar la U-Net con estos datos:")
        print(f"  python pumml_unet.py --data {args.salida} --outdir resultados_pumml/")

    else:
        if args.entrada is None:
            parser.error("--modo real requiere --entrada <ruta_al_npz>")
        dataset = {k: v for k, v in np.load(args.entrada).items()}
        validar_dataset_real(args.entrada)
        if not args.sin_figura:
            visualizar_ejemplos(dataset, n=4,
                                salida=args.entrada.replace(".npz", "_ejemplos.png"))

        print("\nPara entrenar la U-Net con estos datos:")
        print(f"  python pumml_unet.py --data {args.entrada} --outdir resultados_pumml/")


if __name__ == "__main__":
    main()
