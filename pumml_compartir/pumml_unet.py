"""
================================================================================
PUMML — Pileup Mitigation with Machine Learning
Reconstrucción de partículas neutras de vértice primario en jets con U-Net

Autores : Hugo A. Torres & Claude (Anthropic)
Fecha   : Mayo 2026
================================================================================

Descripción general
-------------------
Este script implementa el pipeline completo de PUMML en dos etapas:

  1. GENERACIÓN DE IMÁGENES
     Convierte la lista de constituyentes de un jet en imágenes 2D de 4 canales
     (36×36 píxeles), siguiendo la convención del paper PUMML original.

     Canales de entrada  X  (3 canales):
       [0] Partículas cargadas del vértice primario (Leading Vertex, LV)
       [1] Partículas cargadas de pileup (PU)
       [2] Partículas neutras totales (LV + PU, upsampled desde malla 9×9)

     Canal objetivo  Y  (1 canal):
       [0] Partículas neutras del vértice primario (lo que queremos reconstruir)

  2. ENTRENAMIENTO DEL MODELO U-Net
     Red neuronal convolucional encoder-decoder con skip connections.
     Entrada: imágenes X de 3 canales → Salida predicha: imagen Y de 1 canal.
     Función de pérdida: SmoothL1 (Huber loss) con β=0.1.

Uso
---
  python pumml_unet.py --data ruta/a/jets.npz --outdir resultados/

El archivo .npz de entrada debe tener las claves:
  X : (N, 3, 36, 36)  float32
  Y : (N, 1, 36, 36)  float32
  mu, jet_pt, flavour : arrays opcionales de metadatos por jet
================================================================================
"""

from __future__ import annotations

import os
import math
import argparse
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset


# ==============================================================================
# SECCIÓN 1 — GENERACIÓN DE IMÁGENES (preprocesado físico)
# ==============================================================================
#
# Las funciones de esta sección transforman la información bruta de constituyentes
# de un jet (salida de FastJet + Pythia) en imágenes 2D listas para la red.
#
# Convención de coordenadas:
#   eta  = pseudorapidez  (dirección del haz)
#   phi  = ángulo azimutal
#   pT   = momento transverso en GeV
#   deta = eta - eta_centroide  (coordenada local del jet)
#   dphi = wrap_phi(phi - phi_centroide)
# ==============================================================================

# Parámetros globales de la imagen — coinciden con el paper PUMML
_HALF_WIDTH    = 0.45   # La ventana cubre ±0.45 rad → 0.9×0.9 en (η,φ)
_FINE_BINS     = 36     # Malla fina para partículas cargadas: 36×36 → 0.025 rad/píxel
_UPSAMPLE      = 4      # Factor de upsampling de la malla neutra
_COARSE_BINS   = _FINE_BINS // _UPSAMPLE   # Malla gruesa neutra: 9×9 → 0.1 rad/píxel
_CHARGED_PT_MIN = 0.5  # GeV — cargadas con pT < 0.5 GeV se tratan como neutras


def wrap_phi(phi: float) -> float:
    """Envuelve el ángulo phi al rango (-π, π].

    En HEP es esencial mantener phi en rango estándar para evitar saltos
    artificiales al calcular diferencias angulares cerca de ±π.
    """
    while phi > math.pi:
        phi -= 2.0 * math.pi
    while phi <= -math.pi:
        phi += 2.0 * math.pi
    return float(phi)


def _pixel_indices(deta: float, dphi: float, half_width: float, n_bins: int):
    """Convierte coordenadas locales (deta, dphi) a índices de píxel (iy, ix).

    Devuelve None si el constituyente cae fuera de la ventana del jet.
    La región válida es [-half_width, +half_width) en cada eje.
    """
    if deta < -half_width or deta >= half_width:
        return None
    if dphi < -half_width or dphi >= half_width:
        return None

    # Fracción de posición dentro de la ventana → índice entero de píxel
    frac_x = (deta + half_width) / (2.0 * half_width)
    frac_y = (dphi  + half_width) / (2.0 * half_width)

    ix = int(math.floor(frac_x * n_bins))
    iy = int(math.floor(frac_y * n_bins))

    if ix < 0 or ix >= n_bins or iy < 0 or iy >= n_bins:
        return None
    return iy, ix


def _upsample_neutral(img_coarse: np.ndarray, upsample: int = _UPSAMPLE) -> np.ndarray:
    """Expande la malla gruesa de neutros (9×9) a la malla fina (36×36).

    Se repite cada píxel upsample×upsample veces y luego se divide entre
    upsample² para conservar el pT total integrado del canal.
    """
    img_fine = np.repeat(np.repeat(img_coarse, upsample, axis=0), upsample, axis=1)
    img_fine = img_fine / float(upsample * upsample)
    return img_fine.astype(np.float32)


def _charged_lv_centroid(const_info, charged_pt_min: float,
                          fallback_eta: float, fallback_phi: float):
    """Calcula el centroide pT-weighted de las partículas cargadas LV.

    El centroide define el centro de la imagen del jet. Usar sólo las
    partículas cargadas del vértice primario (no pileup) hace el centroide
    más estable frente a la contaminación de pileup.

    Si no hay ninguna cargada LV que supere el corte de pT, se usa el eje
    del jet (fallback) para no perder el evento.

    const_info : lista de tuplas (PseudoJet, pid, is_charged, is_pu, vertex_id)
    """
    sum_pt = 0.0
    eta_num = 0.0
    cos_num = 0.0   # Promediamos en cos/sin para evitar discontinuidad en π
    sin_num = 0.0

    for cj, pid, is_charged, is_pu, vertex_id in const_info:
        pt = float(cj.pt())
        if (not is_charged) or is_pu or (pt <= charged_pt_min):
            continue
        eta = float(cj.eta())
        phi = float(cj.phi())
        sum_pt  += pt
        eta_num += pt * eta
        cos_num += pt * math.cos(phi)
        sin_num += pt * math.sin(phi)

    if sum_pt <= 0.0:
        return float(fallback_eta), wrap_phi(float(fallback_phi))

    eta_c = eta_num / sum_pt
    phi_c = math.atan2(sin_num, cos_num)
    return float(eta_c), wrap_phi(phi_c)


def build_pumml_sample(
    *,
    const_info,
    jet_pt: float,
    jet_eta: float,
    jet_phi: float,
    jet_m: float,
    flavour: int,
    mu: int,
    source_event_idx: int,
    accepted_event_idx: int,
    R: float,
    n_bins: int = _FINE_BINS,
    half_width: float = _HALF_WIDTH,
    charged_pt_min: float = _CHARGED_PT_MIN,
) -> dict:
    """Construye un sample PUMML completo para un jet individual.

    Itera sobre todos los constituyentes del jet y los deposita en la malla
    correcta según su tipo:
      - Cargados LV  → malla fina, canal 0
      - Cargados PU  → malla fina, canal 1
      - Neutros LV   → malla gruesa, target Y
      - Neutros tot  → malla gruesa, canal 2 (se upsamplea antes de devolver)

    Partículas cargadas con pT ≤ charged_pt_min se tratan como neutras
    porque no tienen suficiente resolución de trayectoria en el tracker.

    Devuelve un dict con arrays x (3,36,36), y (1,36,36) y metadatos del jet.
    """
    if n_bins % _UPSAMPLE != 0:
        raise ValueError(f"n_bins={n_bins} debe ser divisible por {_UPSAMPLE}.")

    coarse = n_bins // _UPSAMPLE

    # Inicializar las 4 imágenes en cero
    ch_lv   = np.zeros((n_bins, n_bins),   dtype=np.float32)  # cargadas LV
    ch_pu   = np.zeros((n_bins, n_bins),   dtype=np.float32)  # cargadas PU
    neu_tot = np.zeros((coarse, coarse), dtype=np.float32)   # neutras total
    neu_lv  = np.zeros((coarse, coarse), dtype=np.float32)   # neutras LV (target)

    # Centro de la imagen: centroide pT-weighted de cargadas LV
    c_eta, c_phi = _charged_lv_centroid(
        const_info=const_info,
        charged_pt_min=float(charged_pt_min),
        fallback_eta=float(jet_eta),
        fallback_phi=float(jet_phi),
    )

    total_pt = 0.0
    pu_pt    = 0.0

    for cj, pid, is_charged, is_pu, vertex_id in const_info:
        pt   = float(cj.pt())
        deta = float(cj.eta()) - c_eta
        dphi = wrap_phi(float(cj.phi()) - c_phi)

        total_pt += pt
        if is_pu:
            pu_pt += pt

        # ¿La partícula se reconstruye como cargada (con trayectoria en tracker)?
        reco_as_charged = bool(is_charged) and (pt > charged_pt_min)

        if reco_as_charged:
            ij = _pixel_indices(deta, dphi, float(half_width), n_bins)
            if ij is None:
                continue
            iy, ix = ij
            if is_pu:
                ch_pu[iy, ix] += pt
            else:
                ch_lv[iy, ix] += pt
        else:
            # Partícula neutra (o cargada demasiado blanda): va a malla gruesa
            ij = _pixel_indices(deta, dphi, float(half_width), coarse)
            if ij is None:
                continue
            iy, ix = ij
            neu_tot[iy, ix] += pt
            if not is_pu:
                neu_lv[iy, ix] += pt

    # Upsamplear neutras a malla fina conservando pT total
    neu_tot_fine = _upsample_neutral(neu_tot)
    neu_lv_fine  = _upsample_neutral(neu_lv)

    x = np.stack([ch_lv, ch_pu, neu_tot_fine], axis=0).astype(np.float32)
    y = neu_lv_fine[None, :, :].astype(np.float32)

    pu_fraction = float(pu_pt / total_pt) if total_pt > 0.0 else 0.0

    return {
        "x": x, "y": y,
        "mu": int(mu),
        "pu_fraction": pu_fraction,
        "jet_pt": float(jet_pt),
        "jet_eta": float(jet_eta),
        "jet_phi": wrap_phi(float(jet_phi)),
        "jet_m": float(jet_m),
        "flavour": int(flavour),
        "R": float(R),
        "image_half_width": float(half_width),
        "n_bins": int(n_bins),
        "charged_pt_min": float(charged_pt_min),
        "center_eta": float(c_eta),
        "center_phi": float(c_phi),
        "source_event_idx": int(source_event_idx),
        "accepted_event_idx": int(accepted_event_idx),
    }


def stack_pumml_samples(samples: list) -> dict:
    """Apila una lista de samples individuales en arrays NumPy para guardar.

    La salida es un dict listo para pasar a np.savez().
    Claves principales: X (N,3,36,36), Y (N,1,36,36) y metadatos por jet.
    """
    if not samples:
        return {
            "X":  np.empty((0, 3, 0, 0), dtype=np.float32),
            "Y":  np.empty((0, 1, 0, 0), dtype=np.float32),
            "mu": np.empty((0,),         dtype=np.int32),
        }

    return {
        "X":               np.stack([s["x"] for s in samples]).astype(np.float32),
        "Y":               np.stack([s["y"] for s in samples]).astype(np.float32),
        "mu":              np.asarray([s["mu"]          for s in samples], np.int32),
        "pu_fraction":     np.asarray([s["pu_fraction"] for s in samples], np.float32),
        "jet_pt":          np.asarray([s["jet_pt"]      for s in samples], np.float32),
        "jet_eta":         np.asarray([s["jet_eta"]     for s in samples], np.float32),
        "jet_phi":         np.asarray([s["jet_phi"]     for s in samples], np.float32),
        "jet_m":           np.asarray([s["jet_m"]       for s in samples], np.float32),
        "center_eta":      np.asarray([s["center_eta"]  for s in samples], np.float32),
        "center_phi":      np.asarray([s["center_phi"]  for s in samples], np.float32),
        "flavour":         np.asarray([s["flavour"]     for s in samples], np.int32),
        "R":               np.asarray([s["R"]           for s in samples], np.float32),
        "source_event_idx":   np.asarray([s["source_event_idx"]   for s in samples], np.int32),
        "accepted_event_idx": np.asarray([s["accepted_event_idx"] for s in samples], np.int32),
    }


# ==============================================================================
# SECCIÓN 2 — DATASET PYTORCH
# ==============================================================================

class PUMMLDataset(Dataset):
    """Dataset de PyTorch para imágenes PUMML.

    Lee un archivo .npz con las claves:
      X : (N, 3, 36, 36)  — imágenes de entrada (3 canales)
      Y : (N, 1, 36, 36)  — imagen objetivo (neutras LV)
      mu, jet_pt, flavour — metadatos opcionales (no usados en el entrenamiento)

    Cada __getitem__ devuelve la tupla (x_tensor, y_tensor) lista para el modelo.
    """

    def __init__(self, npz_path: str):
        data = np.load(npz_path)

        self.X = data["X"].astype(np.float32)   # (N, 3, 36, 36)
        self.Y = data["Y"].astype(np.float32)   # (N, 1, 36, 36)

        # Metadatos opcionales para análisis posterior
        self.mu      = data["mu"]      if "mu"      in data.files else None
        self.jet_pt  = data["jet_pt"]  if "jet_pt"  in data.files else None
        self.flavour = data["flavour"] if "flavour" in data.files else None

        if self.X.shape[0] != self.Y.shape[0]:
            raise ValueError("X e Y tienen distinto número de muestras.")
        if self.X.shape[1] != 3:
            raise ValueError(f"Se esperaban 3 canales en X, llegó {self.X.shape[1]}.")
        if self.Y.shape[1] != 1:
            raise ValueError(f"Se esperaba 1 canal en Y, llegó {self.Y.shape[1]}.")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.Y[idx])


def make_splits(dataset: Dataset, train_frac=0.8, val_frac=0.1, seed=42):
    """Divide aleatoriamente el dataset en train / val / test.

    La proporción de test es 1 - train_frac - val_frac (por defecto 10%).
    Se usa una semilla fija para que la división sea reproducible.
    """
    n = len(dataset)
    idx = np.arange(n)
    np.random.default_rng(seed).shuffle(idx)

    n_train = int(train_frac * n)
    n_val   = int(val_frac   * n)

    return (
        Subset(dataset, idx[:n_train]),
        Subset(dataset, idx[n_train:n_train + n_val]),
        Subset(dataset, idx[n_train + n_val:]),
    )


# ==============================================================================
# SECCIÓN 3 — MODELO U-Net
# ==============================================================================
#
# La arquitectura U-Net fue introducida por Ronneberger et al. (2015) para
# segmentación de imágenes biomédicas y es ideal aquí porque:
#   - El encoder extrae características de forma jerárquica (pT local → global).
#   - Las skip connections permiten recuperar la resolución espacial fina.
#   - La salida preserva la misma resolución que la entrada (36×36).
#
# Arquitectura (base=32 filtros):
#
#   Entrada (3,36,36)
#       │
#   enc1 (32)  ──────────────────────────────────────── skip1
#   pool       36→18
#   enc2 (64)  ──────────────────────────── skip2
#   pool       18→9
#   enc3 (128) ──────────────── skip3
#   pool       9→4
#   bottleneck (256)
#   up3 + cat(skip3) → dec3 (128)
#   up2 + cat(skip2) → dec2 (64)
#   up1 + cat(skip1) → dec1 (32)
#   conv 1×1  → Softplus → Salida (1,36,36)
#
# Softplus garantiza salida ≥ 0 (no puede haber pT negativo).
# ==============================================================================

class ConvBlock(nn.Module):
    """Bloque convolucional doble: Conv→BN→ReLU → Conv→BN→ReLU.

    Es el bloque básico del encoder y del decoder.
    El padding=1 mantiene las dimensiones espaciales constantes dentro del bloque.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    """U-Net pequeño para reconstrucción de neutras de vértice primario.

    Parámetros:
      in_ch  : número de canales de entrada (3 para PUMML).
      out_ch : número de canales de salida  (1 para PUMML).
      base   : número de filtros en el primer nivel (se duplica en cada nivel).
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 1, base: int = 32):
        super().__init__()

        # --- Encoder (bajada) ---
        self.enc1  = ConvBlock(in_ch,     base)       # 36×36
        self.pool1 = nn.MaxPool2d(2)                   # → 18×18
        self.enc2  = ConvBlock(base,      base * 2)    # 18×18
        self.pool2 = nn.MaxPool2d(2)                   # → 9×9
        self.enc3  = ConvBlock(base * 2,  base * 4)    # 9×9
        self.pool3 = nn.MaxPool2d(2)                   # → 4×4

        # --- Cuello de botella ---
        self.bottleneck = ConvBlock(base * 4, base * 8)  # 4×4

        # --- Decoder (subida con skip connections) ---
        self.up3  = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)     # concat → base*4 + base*4

        self.up2  = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)

        self.up1  = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)

        # --- Capa de salida ---
        self.out_conv = nn.Conv2d(base, out_ch, kernel_size=1)
        self.out_act  = nn.Softplus()   # garantiza salida ≥ 0 (pT no puede ser negativo)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Codificador
        e1 = self.enc1(x);   p1 = self.pool1(e1)
        e2 = self.enc2(p1);  p2 = self.pool2(e2)
        e3 = self.enc3(p2);  p3 = self.pool3(e3)

        # Cuello de botella
        b = self.bottleneck(p3)

        # Decoder — _pad_to_match corrige discrepancias de 1 px por redondeo del pool
        u3 = self._pad_to_match(self.up3(b),  e3);  d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = self._pad_to_match(self.up2(d3), e2);  d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self._pad_to_match(self.up1(d2), e1);  d1 = self.dec1(torch.cat([u1, e1], dim=1))

        return self.out_act(self.out_conv(d1))

    @staticmethod
    def _pad_to_match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Pad simétrico para igualar el tamaño espacial de x al de ref."""
        dy = ref.size(2) - x.size(2)
        dx = ref.size(3) - x.size(3)
        if dx == 0 and dy == 0:
            return x
        return nn.functional.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])


# ==============================================================================
# SECCIÓN 4 — BUCLE DE ENTRENAMIENTO
# ==============================================================================

def set_seed(seed: int = 42):
    """Fija todas las semillas aleatorias para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    """Un paso completo de entrenamiento sobre el dataset de train.

    Devuelve la pérdida media por muestra de esta época.
    """
    model.train()
    total_loss = 0.0
    n = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

    return total_loss / max(n, 1)


@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device) -> float:
    """Evaluación sin gradientes sobre un loader (val o test).

    Devuelve la pérdida media por muestra.
    """
    model.eval()
    total_loss = 0.0
    n = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = criterion(model(x), y)
        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs

    return total_loss / max(n, 1)


# ==============================================================================
# SECCIÓN 5 — VISUALIZACIÓN
# ==============================================================================

@torch.no_grad()
def save_example_predictions(model, loader, device, out_path: str, max_examples: int = 4):
    """Guarda una figura comparando entrada, target y predicción del modelo.

    Columnas por jet:
      1. Cargadas LV    2. Cargadas PU    3. Neutras total
      4. Target neutras LV               5. Predicción del modelo
    """
    model.eval()
    x, y = next(iter(loader))
    pred = model(x.to(device)).cpu().numpy()
    x, y = x.numpy(), y.numpy()

    n = min(max_examples, x.shape[0])
    fig, axes = plt.subplots(n, 5, figsize=(18, 4 * n))
    if n == 1:
        axes = axes[None, :]

    titles = ["cargadas LV", "cargadas PU", "neutras total",
              "objetivo neutras LV", "predicción neutras LV"]

    for i in range(n):
        imgs = [x[i, 0], x[i, 1], x[i, 2], y[i, 0], pred[i, 0]]
        for j, img in enumerate(imgs):
            ax = axes[i, j]
            vmax = float(img.max()) if img.max() > 0 else 1.0
            im = ax.imshow(img, origin="lower", interpolation="nearest",
                           vmin=0, vmax=vmax, cmap="viridis")
            ax.set_title(f"{titles[j]}\njet {i}")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("PUMML — Hugo A. Torres & Claude (Anthropic)", fontsize=11, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_loss_curve(train_losses: list, val_losses: list, out_path: str):
    """Guarda la curva de pérdida entrenamiento/validación en función de la época."""
    plt.figure(figsize=(7, 5))
    plt.plot(train_losses, label="entrenamiento")
    plt.plot(val_losses,   label="validación")
    plt.xlabel("Época")
    plt.ylabel("Pérdida SmoothL1")
    plt.title("Curva de entrenamiento PUMML U-Net")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


# ==============================================================================
# SECCIÓN 6 — PUNTO DE ENTRADA
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PUMML U-Net — Hugo A. Torres & Claude (Anthropic)"
    )
    parser.add_argument("--data",        type=str,   required=True,
                        help="Ruta al .npz con claves X (N,3,36,36) e Y (N,1,36,36)")
    parser.add_argument("--outdir",      type=str,   default="pumml_run",
                        help="Carpeta de salida para checkpoints y figuras")
    parser.add_argument("--epochs",      type=int,   default=40)
    parser.add_argument("--batch-size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--num-workers", type=int,   default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    # Selección automática de dispositivo: GPU CUDA > Apple MPS > CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Dispositivo: {device}")

    # --- Datos ---
    dataset = PUMMLDataset(args.data)
    train_set, val_set, test_set = make_splits(dataset, seed=args.seed)
    print(f"Dataset total : {len(dataset)}")
    print(f"  Train       : {len(train_set)}")
    print(f"  Val         : {len(val_set)}")
    print(f"  Test        : {len(test_set)}")

    pin = torch.cuda.is_available()
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=pin)
    train_loader = DataLoader(train_set, shuffle=True,  **kw)
    val_loader   = DataLoader(val_set,   shuffle=False, **kw)
    test_loader  = DataLoader(test_set,  shuffle=False, **kw)

    # --- Modelo ---
    model     = SmallUNet(in_ch=3, out_ch=1, base=32).to(device)
    criterion = nn.SmoothL1Loss(beta=0.1)   # Pérdida de Huber suavizada — robusta a valores atípicos
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_path    = os.path.join(args.outdir, "best_model.pt")
    best_val     = float("inf")
    train_losses = []
    val_losses   = []

    # --- Bucle de entrenamiento ---
    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device)
        vl = eval_one_epoch(model, val_loader,   criterion, device)
        train_losses.append(tr)
        val_losses.append(vl)
        print(f"época {epoch:03d} | train={tr:.6f} | val={vl:.6f}")

        if vl < best_val:
            best_val = vl
            torch.save({
                "epoch":              epoch,
                "model_state_dict":   model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss":      best_val,
                "args":               vars(args),
            }, ckpt_path)

    print(f"\nMejor val loss : {best_val:.6f}")

    # Cargar el mejor checkpoint para test final
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss = eval_one_epoch(model, test_loader, criterion, device)
    print(f"Test loss      : {test_loss:.6f}")

    # --- Figuras ---
    save_loss_curve(train_losses, val_losses,
                    os.path.join(args.outdir, "loss_curve.png"))
    save_example_predictions(model, val_loader, device,
                             os.path.join(args.outdir, "val_predictions.png"))

    print(f"\nResultados guardados en: {args.outdir}/")
    print("  best_model.pt")
    print("  loss_curve.png")
    print("  val_predictions.png")


if __name__ == "__main__":
    main()
