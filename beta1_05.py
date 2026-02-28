#!/usr/bin/env python3
# ↑ Indica que este script debe ejecutarse con Python 3 desde el entorno del sistema.

"""
Workflow HEP completo: MadGraph -> Pythia8 -> FastJet
Genera datasets de jets con 24 features (GEN + RECO proxies + config del jet).

Salida por configuración (algoritmo, R):
  - .npy              datos principales [N_jets, 24]
  - _metadata.json    metadatos y mapeo de columnas
  - _preview.txt      preview de los primeros 10 jets
  - figures/          histogramas y scatter eta-phi (color = pT)
  - event_figures/    scatter eta-phi por evento (muestra limitada)

Además:
  - feynman_diagrams/ copia de diagramas detectados en la carpeta de MG5 (si existen)
    y conversión automática de .ps/.eps a .pdf/.jpg (si están disponibles ps2pdf + magick)

Columnas (24):
  0  pt_gen
  1  eta_gen
  2  phi_gen
  3  m_gen
  4  flavour          (PDG ID con signo; antipartículas negativas)
  5  btag
  6  recoPt
  7  recoPhi
  8  recoEta
  9  muon_pT
 10  recoNConst
 11  nef
 12  nhf
 13  cef
 14  chf
 15  qgl
 16  jetId
 17  ncharged
 18  nneutral
 19  ctag
 20  nSV
 21  recoMass
 22  jetR             (R usado para ese jet)
 23  algoCode         (1=antikt, 2=kt, 3=cambridge)
"""
# ↑ Docstring general del script: describe el flujo, la salida y el significado de cada columna.

import os
# ↑ Para operaciones del sistema de archivos (rutas, cwd, verificar archivos/carpetas, etc.).

import glob
# ↑ Para buscar archivos por patrones (wildcards), útil para localizar el LHE y diagramas.

import gzip
# ↑ Para descomprimir archivos .lhe.gz (LHE comprimidos).

import json
# ↑ Para guardar metadatos en formato JSON.

import shutil
# ↑ Para copiar archivos (diagramas) y utilidades como copyfileobj / which.

import subprocess
# ↑ Para ejecutar programas externos (MG5, ps2pdf, ImageMagick, etc.).

from datetime import datetime
# ↑ Para generar timestamp del run (carpeta de salida con fecha/hora).

import numpy as np
# ↑ NumPy para arrays, cálculos numéricos, clipping, correlaciones, etc.

import matplotlib
# ↑ Matplotlib (módulo base) para configurar backend antes de importar pyplot.

matplotlib.use("Agg")  # backend sin GUI (útil en servidores)
# ↑ Se fuerza backend "Agg" para generar imágenes sin necesidad de interfaz gráfica (headless).

import matplotlib.pyplot as plt
# ↑ Interfaz de graficación de Matplotlib.

import pythia8
# ↑ Bindings de Pythia8 en Python (generación/shower/hadronización sobre LHE).

import fastjet as fj
# ↑ Bindings de FastJet para clustering de jets.


# ==========================
# Constantes físicas / PDG IDs
# ==========================
# ↑ Sección con nombres de columnas y conjuntos PDG usados como proxies físicos.

FEATURE_NAMES = [
    # ↑ Lista de nombres de features en el orden exacto en que se guardan en el .npy.
    "pt_gen", "eta_gen", "phi_gen", "m_gen", "flavour",
    # ↑ Variables "GEN-like" y el flavour del jet (matching a partón, PDG con signo).
    "btag", "recoPt", "recoPhi", "recoEta", "muon_pT",
    # ↑ Proxies de detector / b-tag / variables auxiliares.
    "recoNConst", "nef", "nhf", "cef", "chf",
    # ↑ Número de constituyentes reconstruidos y fracciones de energía.
    "qgl", "jetId", "ncharged", "nneutral", "ctag",
    # ↑ QGL proxy, calidad de jet, multiplicidades cargadas/neutras y c-tag proxy.
    "nSV", "recoMass", "jetR", "algoCode"
    # ↑ Número de vértices secundarios proxy, masa reco, R usado y código de algoritmo.
]

N_FEATURES = len(FEATURE_NAMES)
# ↑ Número total de features (debe ser 24). Se calcula automáticamente para evitar errores.

# Mapeo numérico de algoritmo (para guardar en columna algoCode)
# ↑ Diccionario para convertir nombre de algoritmo a código numérico compacto.
ALGO_NAME_TO_CODE = {
    "antikt": 1,
    # ↑ anti-kT se guarda como 1.
    "kt": 2,
    # ↑ kT se guarda como 2.
    "cambridge": 3,
    # ↑ Cambridge/Aachen se guarda como 3.
}

ALGO_CODE_TO_NAME = {v: k for k, v in ALGO_NAME_TO_CODE.items()}
# ↑ Diccionario inverso (código -> nombre) para metadatos y lectura humana.

# Hadrones con quark b (proxy b-tag)
# ↑ Conjunto de PDG IDs de hadrones B para inferir presencia de contenido b dentro del jet.
B_HADRON_IDS = {
    511, 521, 531, 541, 5122, 5132, 5232, 5332,
    # ↑ Mesones/bariones B (partículas).
    -511, -521, -531, -541, -5122, -5132, -5232, -5332
    # ↑ Antipartículas correspondientes (signo negativo en PDG).
}

# Hadrones con quark c (proxy c-tag)
# ↑ Conjunto de PDG IDs de hadrones C para inferir contenido charm dentro del jet.
C_HADRON_IDS = {
    411, 421, 431, 4122, 4132, 4232, 4332,
    # ↑ Mesones/bariones con quark c.
    -411, -421, -431, -4122, -4132, -4232, -4332
    # ↑ Antipartículas charm.
}

# Partículas de vida larga (proxy de vértices secundarios)
# ↑ IDs absolutos típicos de partículas de vida relativamente larga para proxy de nSV.
LONG_LIVED_IDS_ABS = {
    310, 130, 3122, 3112, 3222, 3312, 3334, 421, 411
    # ↑ Kaones neutros, hipérones, hadrones charm, etc. (valores absolutos).
}

# Partones candidatos para flavour matching
# ↑ IDs absolutos de quarks (1-6) y gluón (21) para asignar flavour al jet.
QUARK_GLUON_IDS_ABS = {1, 2, 3, 4, 5, 6, 21}

# Status relevantes de Pythia para partones "finales" antes de hadronización / resonancias
# ↑ Se usan status (en valor absoluto) como filtro de partones físicamente útiles para matching.
RELEVANT_STATUS_ABS = {23, 33, 43, 51, 52, 53, 59, 62}

# Invisibles típicos (no entran en jets visibles)
# ↑ Neutrinos se excluyen del clustering porque no depositan energía visible en detector.
NEUTRINO_IDS_ABS = {12, 14, 16}


# ==========================
# Helpers globales
# ==========================
# ↑ Funciones auxiliares reutilizables en varias partes del workflow.

def wrap_phi(phi: float) -> float:
    # ↑ Define una función para normalizar el ángulo azimutal phi a un rango estándar.
    """Envuelve ángulo phi al rango (-pi, pi]."""
    # ↑ Docstring corta: este convenio es muy común en HEP para evitar saltos 0↔2π.

    while phi > np.pi:
        # ↑ Si phi es mayor que +π, lo bajamos restando 2π hasta entrar al rango.
        phi -= 2.0 * np.pi

    while phi <= -np.pi:
        # ↑ Si phi es menor o igual a -π, lo subimos sumando 2π.
        phi += 2.0 * np.pi

    return float(phi)
    # ↑ Se retorna como float nativo (no NumPy scalar) por limpieza y compatibilidad.


def jet_quality_id(fracs: dict) -> int:
    # ↑ Calcula un JetID tipo CMS (proxy simplificado) usando fracciones y multiplicidades.
    """
    JetID estilo CMS loose/tight basado en fracciones de energía.
    Retorna: 0=fail, 1=loose, 3=tight
    """
    # ↑ Documenta la lógica de salida: 0 falla, 1 loose, 3 tight (estilo común de codificación).

    chf = fracs["chf"]
    # ↑ Fracción hadrónica cargada.
    nhf = fracs["nhf"]
    # ↑ Fracción hadrónica neutra.
    nef = fracs["nef"]
    # ↑ Fracción electromagnética neutra.
    nc = fracs["ncharged"]
    # ↑ Número de constituyentes cargados.

    loose = (nhf < 0.99) and (nef < 0.99) and (nc > 0)
    # ↑ Criterio loose: evita jets extremadamente neutros/sospechosos y exige algo cargado.

    tight = loose and (nhf < 0.90) and (nef < 0.90) and (chf > 0.0)
    # ↑ Criterio tight: además restringe más NHF/NEF y exige CHF positiva.

    if tight:
        # ↑ Si pasa tight, se devuelve primero porque es la categoría más estricta.
        return 3

    if loose:
        # ↑ Si no pasa tight pero sí loose, devuelve código 1.
        return 1

    return 0
    # ↑ Si no cumple loose, falla JetID.


def quark_gluon_likelihood(fracs: dict) -> float:
    # ↑ Construye un proxy simple de quark/gluon likelihood basado en topología del jet.
    """
    Proxy simple de QGL:
      - más constituyentes -> más gluon-like
      - más CHF -> más quark-like
    """
    # ↑ Idea física simplificada: jets de gluón tienden a ser más "anchos" y con más constituyentes.

    nc = min(fracs["n_const"], 60)
    # ↑ Recorta n_const a 60 para evitar que jets extremos dominen la escala.

    qgl = 1.0 - 0.5 * (nc / 60.0) + 0.5 * fracs["chf"]
    # ↑ Construcción lineal simple:
    #   - más constituyentes baja el score (más gluon-like),
    #   - más CHF lo sube (más quark-like).

    return float(np.clip(qgl, 0.0, 1.0))
    # ↑ Se recorta al rango [0,1] y se devuelve float estándar.


# ==========================
# Workflow principal
# ==========================
# ↑ Clase principal que encapsula toda la lógica del flujo HEP.

class HEPWorkflow:
    # ↑ Define la clase del workflow.

    def __init__(self):
        # ↑ Constructor: inicializa rutas, configuración por defecto y RNG.

        # Puedes sobrescribir la ruta con variable de entorno MG5_PATH si quieres
        # ↑ Permite personalizar la ruta de MG5 sin tocar el código, usando una env var.
        self.mg5_path = os.environ.get(
            "MG5_PATH",
            # ↑ Primero intenta leer MG5_PATH del entorno.
            os.path.expanduser("~/HEP/MG5_aMC_v3_7_0/bin/mg5_aMC")
            # ↑ Si no existe, usa esta ruta por defecto (ajústala a tu instalación).
        )

        self.work_dir = os.getcwd()
        # ↑ Directorio de trabajo actual; se usa como raíz para buscar/guardar archivos.

        self.lhe_file = None
        # ↑ Ruta al archivo LHE (se definirá luego de correr MG5 o al ingresarlo manualmente).

        self.output_dir = None
        # ↑ Directorio donde está el LHE; se completará cuando se localice el archivo.

        self.process_name = None
        # ↑ Nombre del proceso/directorio de salida de MG5 (ej. ttbar_had_4j).

        # Configuración por defecto EDITABLE: (R -> algoritmo)
        # ↑ Lista de configuraciones de jets que se procesarán por defecto.
        self.jet_configs = [
            {
                "R": 0.4,
                # ↑ Radio del jet.
                "algo_name": "antikt",
                # ↑ Nombre del algoritmo (legible).
                "algo_func": fj.antikt_algorithm,
                # ↑ Constante/función de FastJet para anti-kT.
                "algo_code": ALGO_NAME_TO_CODE["antikt"]
                # ↑ Código numérico que se guardará en la columna 23.
            },
            {
                "R": 0.8,
                # ↑ Segundo jet radius.
                "algo_name": "kt",
                # ↑ Algoritmo kT.
                "algo_func": fj.kt_algorithm,
                # ↑ Implementación FastJet de kT.
                "algo_code": ALGO_NAME_TO_CODE["kt"]
                # ↑ Código 2.
            },
            {
                "R": 1.0,
                # ↑ Tercer radio.
                "algo_name": "cambridge",
                # ↑ Cambridge/Aachen.
                "algo_func": fj.cambridge_algorithm,
                # ↑ Implementación FastJet de Cambridge.
                "algo_code": ALGO_NAME_TO_CODE["cambridge"]
                # ↑ Código 3.
            },
        ]

        self.n_events = 1000
        # ↑ Número de intentos de eventos Pythia a procesar por defecto.

        self.jet_pt_min = 15.0
        # ↑ Corte mínimo de pT para jets reconstruidos (en GeV).

        # Proxy de "dureza" del evento (NO es exactamente pTHatMin de Pythia-only)
        # ↑ Se aclara que este filtro es un proxy calculado por partones relevantes.
        self.min_hard_parton_pt = 0.0
        # ↑ Si es 0, el filtro de dureza está desactivado.

        # Figuras y outputs extra
        # ↑ Flags y límites de outputs visuales.
        self.save_feynman_diagrams = True
        # ↑ Si True, intentará copiar/convertir diagramas de MG5.
        self.save_jet_figures = True
        # ↑ Si True, guarda histogramas globales y figuras por evento.
        self.max_event_figures_per_cfg = 30
        # ↑ Límite de figuras por evento por configuración para no explotar disco.
        self.max_scatter_points_global = 20000
        # ↑ Límite de puntos en scatter global (muestreo si hay demasiados jets).

        # RNG reproducible
        # ↑ Generador aleatorio reproducible para smearing y proxies.
        self.rng = np.random.default_rng(42)
        # ↑ Semilla fija para NumPy Generator.
        self.pythia_seed = 42
        # ↑ Semilla fija para Pythia (importante para reproducibilidad total).

    # --------------------------
    # UI
    # --------------------------
    # ↑ Métodos de interacción por consola con el usuario.

    def print_header(self):
        # ↑ Imprime encabezado bonito del workflow en terminal.
        print("\n" + "=" * 80)
        # ↑ Línea decorativa.
        print("  WORKFLOW HEP: MadGraph -> Pythia8 -> FastJet (features físicas)")
        # ↑ Título principal.
        print("=" * 80)
        # ↑ Línea decorativa.
        print(f"  Directorio de trabajo: {self.work_dir}")
        # ↑ Muestra el directorio actual para evitar confusiones de rutas.
        print("=" * 80 + "\n")
        # ↑ Cierra el encabezado con espacio visual.

    def _parse_jet_configs_string(self, txt: str):
        # ↑ Parsea una cadena del tipo "0.4:antikt,0.8:kt,1.0:cambridge".
        """
        Formato esperado:
          0.4:antikt,0.8:kt,1.0:cambridge

        Algoritmos válidos:
          antikt, kt, cambridge
        """
        # ↑ Docstring con formato de entrada esperado.

        algo_map = {
            "antikt": fj.antikt_algorithm,
            # ↑ Alias directo para anti-kT.
            "kt": fj.kt_algorithm,
            # ↑ Alias directo para kT.
            "cambridge": fj.cambridge_algorithm,
            # ↑ Nombre completo Cambridge/Aachen.
            "ca": fj.cambridge_algorithm,
            # ↑ Alias corto "ca".
            "cam": fj.cambridge_algorithm,
            # ↑ Alias corto "cam".
        }

        out = []
        # ↑ Aquí se irán acumulando las configuraciones parseadas.

        for item in txt.split(","):
            # ↑ Se separa por comas cada bloque "R:algoritmo".
            item = item.strip()
            # ↑ Se limpian espacios alrededor.

            if not item:
                # ↑ Si quedó vacío (por coma extra), se ignora.
                continue

            if ":" not in item:
                # ↑ Valida que exista el separador R:algoritmo.
                raise ValueError(f"Falta ':' en '{item}'. Usa formato R:algoritmo")

            r_str, a_str = item.split(":", 1)
            # ↑ Se separa en dos partes: radio y nombre del algoritmo.

            R = float(r_str.strip())
            # ↑ Convierte el radio a float.
            if R <= 0:
                # ↑ Validación física/técnica: el radio debe ser positivo.
                raise ValueError(f"R inválido ({R}). Debe ser > 0.")

            algo_key = a_str.strip().lower()
            # ↑ Normaliza el nombre del algoritmo a minúsculas.

            if algo_key not in algo_map:
                # ↑ Valida que el algoritmo esté soportado.
                raise ValueError(
                    f"Algoritmo inválido '{algo_key}'. Usa antikt, kt o cambridge."
                )

            algo_name = "cambridge" if algo_key in {"ca", "cam"} else algo_key
            # ↑ Si usaron alias ca/cam, se normaliza al nombre oficial "cambridge".

            out.append({
                "R": float(R),
                # ↑ Guarda el radio del jet.
                "algo_name": algo_name,
                # ↑ Guarda el nombre normalizado del algoritmo.
                "algo_func": algo_map[algo_key],
                # ↑ Guarda la referencia al algoritmo FastJet.
                "algo_code": ALGO_NAME_TO_CODE[algo_name],
                # ↑ Guarda el código numérico para el dataset.
            })

        if not out:
            # ↑ Si no se pudo parsear ninguna configuración válida, aborta con error.
            raise ValueError("No se pudo parsear ninguna configuración de jets.")

        return out
        # ↑ Devuelve la lista de configuraciones ya lista para usar.

    def run_madgraph_interactive(self):
        # ↑ Abre MG5 en modo interactivo y luego intenta localizar el archivo LHE generado.
        print("[1/4] MADGRAPH INTERACTIVO")
        # ↑ Título de paso 1.
        print("-" * 50)
        # ↑ Separador visual.
        print("  • Genera tu proceso normalmente")
        # ↑ Instrucción para el usuario.
        print("  • Usa 'output NOMBRE' para el directorio de salida")
        # ↑ Recordatorio de cómo nombrar la carpeta.
        print("  • Al terminar escribe 'quit'\n")
        # ↑ Recordatorio de salida de MG5.

        if not os.path.isfile(self.mg5_path):
            # ↑ Verifica que la ruta al ejecutable mg5_aMC realmente exista.
            raise FileNotFoundError(
                f"No encuentro mg5_aMC en:\n  {self.mg5_path}\n"
                "Edita self.mg5_path o exporta MG5_PATH con la ruta correcta."
            )

        input("  Presiona ENTER para abrir MadGraph...")
        # ↑ Pausa para que el usuario esté listo antes de abrir MG5.

        subprocess.run([self.mg5_path], check=False)
        # ↑ Lanza el ejecutable de MG5. check=False para no romper si MG5 sale con código no-cero.

        raw_name = input("\nNombre del directorio de salida que usaste: ").strip().rstrip("/")
        # ↑ Pide al usuario el nombre de la carpeta 'output' de MG5 y limpia espacios/slash final.

        if not raw_name:
            # ↑ Si no ingresó nada, se levanta error (es necesario para buscar el LHE).
            raise ValueError("No ingresaste el nombre del directorio de salida de MadGraph.")

        self.process_name = os.path.basename(raw_name)
        # ↑ Se extrae el nombre base por si ingresó una ruta completa.

        patterns = [
            # ↑ Lista de patrones de búsqueda del LHE (casos comunes y recursivos).
            os.path.join(self.work_dir, self.process_name, "Events", "run_01", "unweighted_events.lhe.gz"),
            # ↑ Caso típico comprimido.
            os.path.join(self.work_dir, self.process_name, "Events", "run_01", "unweighted_events.lhe"),
            # ↑ Caso típico sin comprimir.
            os.path.join(self.work_dir, "**", self.process_name, "**", "unweighted_events.lhe.gz"),
            # ↑ Búsqueda recursiva comprimida si el layout no es el esperado.
            os.path.join(self.work_dir, "**", self.process_name, "**", "unweighted_events.lhe"),
            # ↑ Búsqueda recursiva sin comprimir.
        ]

        for pat in patterns:
            # ↑ Recorre cada patrón hasta encontrar coincidencias.
            hits = glob.glob(pat, recursive=True)
            # ↑ Busca archivos que cumplan ese patrón.
            if hits:
                # ↑ Si encontró alguno...
                hits = sorted(hits, key=os.path.getmtime, reverse=True)
                # ↑ Ordena por fecha de modificación (más reciente primero).
                self.lhe_file = hits[0]
                # ↑ Selecciona el más reciente (probablemente el correcto).
                break
                # ↑ Sale del loop al encontrar el primer patrón útil.

        if self.lhe_file:
            # ↑ Si se encontró automáticamente el LHE...
            print(f"  ✓ Archivo LHE encontrado: {self.lhe_file}")
            # ↑ Lo muestra para confirmación visual.
            self.output_dir = os.path.dirname(self.lhe_file)
            # ↑ Guarda carpeta del LHE.
        else:
            # ↑ Si no se encontró por patrones, se pide la ruta manual.
            self.lhe_file = input("  Ruta completa al .lhe o .lhe.gz: ").strip()
            # ↑ El usuario puede pegar una ruta absoluta/manual.
            if not self.lhe_file:
                # ↑ Valida que no quede vacío.
                raise ValueError("No se proporcionó ruta al archivo .lhe/.lhe.gz.")
            if not os.path.exists(self.lhe_file):
                # ↑ Valida que exista en disco.
                raise FileNotFoundError(f"No existe: {self.lhe_file}")
            self.output_dir = os.path.dirname(self.lhe_file)
            # ↑ Guarda la carpeta del LHE.

    def configure_analysis(self) -> bool:
        # ↑ Pide al usuario parámetros de análisis (n eventos, pT min, configs de jet, etc.).
        print("\n[2/4] CONFIGURACIÓN")
        # ↑ Título del paso 2.
        print("-" * 50)
        # ↑ Separador visual.

        n_in = input(f"  Eventos a procesar (intentos Pythia) (default {self.n_events}): ").strip()
        # ↑ Pide cantidad de intentos/eventos Pythia; si vacío se usa el default.
        if n_in:
            # ↑ Solo convierte si el usuario escribió algo.
            self.n_events = int(n_in)
            # ↑ Convierte a entero.
            if self.n_events <= 0:
                # ↑ Valida que sea positivo.
                raise ValueError("El número de eventos debe ser > 0.")

        pt_in = input(f"  pT mínimo de jets [GeV] (default {self.jet_pt_min}): ").strip()
        # ↑ Pide el corte de pT de jets.
        if pt_in:
            # ↑ Solo actualiza si se escribió algo.
            self.jet_pt_min = float(pt_in)
            # ↑ Convierte a float.
            if self.jet_pt_min < 0:
                # ↑ Debe ser no negativo.
                raise ValueError("El pT mínimo debe ser >= 0.")

        hard_in = input(
            f"  Corte proxy de dureza del evento (max pT partón) [GeV] (default {self.min_hard_parton_pt}, 0=off): "
        ).strip()
        # ↑ Pide el corte del proxy de dureza (max pT partón relevante).
        if hard_in:
            # ↑ Solo actualiza si hay valor.
            self.min_hard_parton_pt = float(hard_in)
            # ↑ Convierte a float.
            if self.min_hard_parton_pt < 0:
                # ↑ Debe ser no negativo.
                raise ValueError("El corte proxy de dureza debe ser >= 0.")

        print("\n  Configuración de jets por R (editable)")
        # ↑ Encabezado del bloque de configuración de algoritmos/R.
        print("    Formato: R:algoritmo,R:algoritmo,...")
        # ↑ Explica el formato de entrada.
        print("    Algoritmos válidos: antikt, kt, cambridge")
        # ↑ Enumera algoritmos aceptados.
        print("    Ejemplo: 0.4:antikt,0.8:kt,1.0:cambridge")
        # ↑ Muestra ejemplo concreto.

        default_cfg_str = ",".join(f'{cfg["R"]}:{cfg["algo_name"]}' for cfg in self.jet_configs)
        # ↑ Construye la representación textual de las configs actuales para mostrarla como default.

        cfg_in = input(f"  Configs jets (default {default_cfg_str}): ").strip()
        # ↑ Pide al usuario la cadena de configuraciones.
        if cfg_in:
            # ↑ Si el usuario escribe algo, se parsea y reemplaza la configuración.
            self.jet_configs = self._parse_jet_configs_string(cfg_in)

        figs_in = input("  ¿Guardar figuras de jets (globales + por evento)? (s/n, default s): ").strip().lower()
        # ↑ Pregunta si se quieren guardar figuras.
        if figs_in in {"n", "no"}:
            # ↑ Si responde no, desactiva la generación de figuras.
            self.save_jet_figures = False

        diag_in = input("  ¿Copiar/convertir diagramas de Feynman de MG5 si existen? (s/n, default s): ").strip().lower()
        # ↑ Pregunta si se quieren recopilar diagramas de MG5.
        if diag_in in {"n", "no"}:
            # ↑ Si responde no, se desactiva ese paso.
            self.save_feynman_diagrams = False

        if self.save_jet_figures:
            # ↑ Solo pregunta por límite de figuras/evento si se van a guardar figuras.
            nevfig_in = input(
                f"  Máx. figuras por evento por configuración (default {self.max_event_figures_per_cfg}): "
            ).strip()
            # ↑ Pide el máximo de figures per cfg.
            if nevfig_in:
                # ↑ Si el usuario especifica valor...
                self.max_event_figures_per_cfg = int(nevfig_in)
                # ↑ Se actualiza el límite.
                if self.max_event_figures_per_cfg < 0:
                    # ↑ Debe ser no negativo.
                    raise ValueError("max_event_figures_per_cfg debe ser >= 0.")

        print("\n  Resumen:")
        # ↑ Imprime resumen de configuración antes de correr.
        print(f"    Eventos (intentos) : {self.n_events}")
        # ↑ Número de intentos Pythia.
        print(f"    pT min jets        : {self.jet_pt_min} GeV")
        # ↑ Corte de pT.
        print(f"    Hardness proxy     : {self.min_hard_parton_pt} GeV (0=off)")
        # ↑ Proxy de dureza.
        print(f"    Figuras jets       : {self.save_jet_figures}")
        # ↑ Flag de figuras.
        print(f"    Diagramas MG5      : {self.save_feynman_diagrams}")
        # ↑ Flag de diagramas.
        print("    Jet configs        :")
        # ↑ Encabezado del listado de configuraciones.
        for cfg in self.jet_configs:
            # ↑ Recorre configs seleccionadas.
            print(f'      R={cfg["R"]}  ->  {cfg["algo_name"]} (code={cfg["algo_code"]})')
            # ↑ Muestra radio, algoritmo y código asociado.

        ans = input("\n  ¿Continuar? (s/n): ").strip().lower()
        # ↑ Confirmación final antes de ejecutar el procesamiento pesado.

        return ans in {"s", "si", "sí", "y", "yes"}
        # ↑ Devuelve True si la respuesta fue afirmativa en español o inglés.

    # --------------------------
    # Procesamiento
    # --------------------------
    # ↑ Métodos internos del procesamiento físico (LHE, Pythia, FastJet, features).

    def _decompress_lhe_if_needed(self):
        # ↑ Descomprime el LHE si viene en formato .gz y actualiza self.lhe_file al .lhe.
        if self.lhe_file.endswith(".gz"):
            # ↑ Solo actúa si el archivo actual termina en .gz.
            out_path = self.lhe_file[:-3]
            # ↑ Construye la ruta descomprimida quitando ".gz".
            if os.path.exists(out_path):
                # ↑ Si ya existe el .lhe descomprimido, no lo rehace.
                print(f"  LHE ya descomprimido, usando: {out_path}")
            else:
                # ↑ Si no existe, lo descomprime.
                print(f"  Descomprimiendo LHE -> {out_path}")
                with gzip.open(self.lhe_file, "rb") as fi, open(out_path, "wb") as fo:
                    # ↑ Abre comprimido en lectura binaria y salida .lhe en escritura binaria.
                    shutil.copyfileobj(fi, fo)
                    # ↑ Copia el contenido descomprimido de una sola vez.
            self.lhe_file = out_path
            # ↑ Actualiza la ruta para que Pythia lea el .lhe (no .gz).

    def _init_pythia(self):
        # ↑ Configura e inicializa una instancia de Pythia para leer el LHE.
        p = pythia8.Pythia()
        # ↑ Crea objeto Pythia.

        p.readString("Beams:frameType = 4")
        # ↑ frameType=4 indica que la entrada viene de archivo externo (LHEF).

        p.readString(f"Beams:LHEF = {self.lhe_file}")
        # ↑ Se le pasa la ruta del archivo LHE a Pythia.

        p.readString("PartonLevel:MPI = on")
        # ↑ Activa multi-parton interactions (si aplica en tu setup/physics tune).
        p.readString("PartonLevel:ISR = on")
        # ↑ Activa initial-state radiation.
        p.readString("PartonLevel:FSR = on")
        # ↑ Activa final-state radiation.
        p.readString("HadronLevel:Hadronize = on")
        # ↑ Activa hadronización para pasar de partones a hadrones.

        # Semilla reproducible de Pythia
        # ↑ Configuración explícita de semilla para reproducibilidad.
        p.readString("Random:setSeed = on")
        # ↑ Indica que Pythia use semilla definida por el usuario.
        p.readString(f"Random:seed = {self.pythia_seed}")
        # ↑ Asigna la semilla (42 por defecto).

        p.readString("Print:quiet = on")
        # ↑ Reduce verbosidad de Pythia para no inundar la terminal.

        if not p.init():
            # ↑ Inicializa Pythia; si falla, suele ser por LHE corrupto o config incompatible.
            raise RuntimeError("Pythia8 no pudo inicializarse con el archivo LHE dado.")

        return p
        # ↑ Devuelve el objeto Pythia inicializado.

    def _extract_partons_for_matching(self, pythia):
        # ↑ Extrae partones relevantes (quarks/gluón) para asignar flavour a jets.
        """
        Extrae partones relevantes (quarks/gluón) evitando duplicados en cadenas
        de shower/decaimiento (si tiene hija del mismo sabor, se omite).

        Devuelve tuplas: (pid, eta, phi, pt)
        """
        # ↑ La idea es evitar contar dos veces el "mismo" partón a través del shower chain.

        partons = []
        # ↑ Lista donde se guardarán los partones útiles para matching.

        for i in range(pythia.event.size()):
            # ↑ Recorre todas las partículas del evento Pythia (incluye intermedias/finales).
            p = pythia.event[i]
            # ↑ Accede al objeto partícula i.

            pid_abs = abs(p.id())
            # ↑ ID absoluto (ignorando signo) para comparar con conjuntos de IDs.
            if pid_abs not in QUARK_GLUON_IDS_ABS:
                # ↑ Si no es quark ni gluón, no sirve para flavour matching.
                continue

            stat_abs = abs(p.status())
            # ↑ Status absoluto (Pythia usa signos según contexto).
            if stat_abs not in RELEVANT_STATUS_ABS:
                # ↑ Si el status no es de los que queremos, lo ignoramos.
                continue

            d1, d2 = p.daughter1(), p.daughter2()
            # ↑ Índices de la primera y última hija en la tabla del evento.
            has_same_flavour_daughter = False
            # ↑ Flag para detectar si el partón "continúa" en una hija del mismo sabor.

            if d1 > 0 and d2 >= d1:
                # ↑ Solo entra si hay rango válido de hijas.
                for di in range(d1, d2 + 1):
                    # ↑ Recorre hijas del partón.
                    if 0 <= di < pythia.event.size():
                        # ↑ Protección por seguridad contra índices fuera de rango.
                        dau = pythia.event[di]
                        # ↑ Objeto hija.
                        if abs(dau.id()) == pid_abs and abs(dau.status()) in RELEVANT_STATUS_ABS:
                            # ↑ Si hay hija con mismo sabor y status relevante,
                            #   consideramos que este partón es un ancestro y lo omitimos.
                            has_same_flavour_daughter = True
                            break
                            # ↑ Sale del loop de hijas al encontrar continuidad de sabor.

            if not has_same_flavour_daughter:
                # ↑ Solo guardamos partones "terminales" en ese sentido (sin hija relevante del mismo sabor).
                partons.append((int(p.id()), float(p.eta()), float(p.phi()), float(p.pT())))
                # ↑ Guardamos PID con signo, eta, phi, pT para matching posterior.

        return partons
        # ↑ Devuelve la lista de partones útiles del evento.

    def _event_hardness_proxy_pt(self, partons):
        # ↑ Calcula un proxy de dureza del evento usando el máximo pT entre partones relevantes.
        """
        Proxy de dureza del evento usando partones relevantes.
        Retorna max pT entre partones de matching.
        NO es exactamente PhaseSpace:pTHatMin de Pythia-only.
        """
        # ↑ Aclara que es aproximado (muy útil para filtrar eventos suaves).

        if not partons:
            # ↑ Si no hay partones de matching, el proxy se define como 0.
            return 0.0

        max_pt = 0.0
        # ↑ Inicializa el máximo acumulado.
        for item in partons:
            # ↑ Recorre cada tupla (pid, eta, phi, pt).
            if len(item) >= 4:
                # ↑ Seguridad por si la estructura cambia (aunque aquí siempre debería ser 4).
                pt = float(item[3])
                # ↑ Extrae el pT.
                if pt > max_pt:
                    # ↑ Actualiza el máximo si corresponde.
                    max_pt = pt

        return max_pt
        # ↑ Devuelve el pT máximo encontrado.

    def _compute_fractions(self, const_info):
        # ↑ Calcula fracciones de energía y contadores a partir de constituyentes de un jet.
        """
        const_info: lista de (PseudoJet_constituent, pid, is_charged)
        """
        # ↑ Cada constituyente trae su cuatro-momento (PseudoJet), PDG ID y bandera de carga.

        E_total = sum(cj.e() for cj, _, _ in const_info)
        # ↑ Suma energía total de constituyentes del jet (denominador para fracciones).
        if E_total <= 0.0:
            # ↑ Protección numérica (en teoría no debería pasar, pero mejor evitar división por cero).
            E_total = 1e-9

        E_chf = 0.0  # hadrónico cargado
        # ↑ Energía hadrónica cargada (ej. piones cargados, protones, etc.).
        E_nef = 0.0  # EM neutro (fotones)
        # ↑ Energía electromagnética neutra (principalmente fotones).
        E_nhf = 0.0  # hadrónico neutro
        # ↑ Energía hadrónica neutra (ej. neutrones, K0L, etc.).
        E_cef = 0.0  # EM cargado (electrones)
        # ↑ Energía electromagnética cargada (electrones/positrones).

        n_ch = 0
        # ↑ Contador de constituyentes cargados.
        n_neu = 0
        # ↑ Contador de constituyentes neutros.
        has_b = False
        # ↑ Flag si se detecta un hadrón B en el jet.
        has_c = False
        # ↑ Flag si se detecta un hadrón C en el jet.
        n_sv = 0
        # ↑ Proxy del número de "secondary vertices" (partículas de vida larga).
        muon_pt = 0.0
        # ↑ pT máximo de muón encontrado dentro del jet (proxy útil).

        for cj, pid, is_charged in const_info:
            # ↑ Recorre cada constituyente del jet.
            e = cj.e()
            # ↑ Energía del constituyente.
            apid = abs(pid)
            # ↑ PDG absoluto para clasificar tipo de partícula.

            if is_charged:
                # ↑ Rama de constituyentes cargados.
                n_ch += 1
                # ↑ Incrementa contador cargado.
                if apid == 11:
                    # ↑ Si es electrón/positrón (EM cargado)...
                    E_cef += e
                    # ↑ ...suma a la fracción EM cargada.
                elif apid == 13:
                    # ↑ Si es muón...
                    muon_pt = max(muon_pt, cj.pt())
                    # ↑ ...guarda el pT máximo de muón del jet.
                else:
                    # ↑ Otros cargados (piones/protones/kaones cargados...) se cuentan hadrónicos.
                    E_chf += e
                    # ↑ Suma a energía hadrónica cargada.
            else:
                # ↑ Rama de constituyentes neutros.
                n_neu += 1
                # ↑ Incrementa contador neutro.
                if apid == 22:
                    # ↑ Fotón = componente EM neutra.
                    E_nef += e
                    # ↑ Suma a energía EM neutra.
                else:
                    # ↑ Otros neutros se consideran hadrónicos neutros.
                    E_nhf += e
                    # ↑ Suma a energía hadrónica neutra.

            if pid in B_HADRON_IDS:
                # ↑ Si el PDG con signo está en la lista de hadrones B...
                has_b = True
                # ↑ Marca presencia de B hadrón (proxy b-tag fuerte).

            if pid in C_HADRON_IDS:
                # ↑ Si el PDG con signo está en la lista de hadrones C...
                has_c = True
                # ↑ Marca presencia de C hadrón (proxy c-tag fuerte).

            if apid in LONG_LIVED_IDS_ABS:
                # ↑ Si es partícula de vida larga (valor absoluto)...
                n_sv += 1
                # ↑ Incrementa proxy de vértices secundarios.

        return {
            # ↑ Devuelve todas las fracciones y contadores en un diccionario.
            "nef": float(np.clip(E_nef / E_total, 0.0, 1.0)),
            # ↑ Fracción EM neutra, recortada a [0,1] por seguridad numérica.
            "nhf": float(np.clip(E_nhf / E_total, 0.0, 1.0)),
            # ↑ Fracción hadrónica neutra.
            "cef": float(np.clip(E_cef / E_total, 0.0, 1.0)),
            # ↑ Fracción EM cargada.
            "chf": float(np.clip(E_chf / E_total, 0.0, 1.0)),
            # ↑ Fracción hadrónica cargada.
            "ncharged": int(n_ch),
            # ↑ Conteo de cargados.
            "nneutral": int(n_neu),
            # ↑ Conteo de neutros.
            "n_const": int(len(const_info)),
            # ↑ Número total de constituyentes.
            "has_b": bool(has_b),
            # ↑ Presencia de hadrón B.
            "has_c": bool(has_c),
            # ↑ Presencia de hadrón C.
            "n_sv": int(n_sv),
            # ↑ Número de partículas de vida larga (proxy SV).
            "muon_pt": float(muon_pt),
            # ↑ pT del muón más energético dentro del jet.
        }

    def _match_flavour(self, jet_eta, jet_phi, partons, R):
        # ↑ Asigna flavour al jet por matching geométrico con partones relevantes.
        """
        Matching con prioridad física:
          b > c > t > light quarks > gluón
        en dos etapas:
          1) cono estricto max(0.2, 0.4*R)
          2) cono completo R

        Devuelve PDG ID CON SIGNO.
        """
        # ↑ Usa prioridad física para elegir el mejor partón si hay varios cercanos.

        priority = {5: 4, 4: 3, 6: 2, 1: 1, 2: 1, 3: 1, 21: 0}
        # ↑ Mapa de prioridad: b es mayor, luego c, luego top, luego quarks ligeros, luego gluón.

        def best_in_cone(dr_max):
            # ↑ Función interna que busca el mejor partón dentro de un cono dado ΔR < dr_max.
            best_pid = 0
            # ↑ PID 0 significa "no match".
            best_pri = -1
            # ↑ Prioridad inicial menor que cualquiera válida.
            best_dr = float("inf")
            # ↑ Distancia inicial infinita para desempate.

            for item in partons:
                # ↑ Recorre lista de partones (pid, eta, phi, pt).
                pid, p_eta, p_phi = item[0], item[1], item[2]
                # ↑ Extrae PID y coordenadas angulares del partón.
                dphi = abs(p_phi - jet_phi)
                # ↑ Diferencia absoluta en phi.
                if dphi > np.pi:
                    # ↑ Corrige periodicidad angular: usa la ruta corta en el círculo.
                    dphi = 2 * np.pi - dphi
                dr = np.sqrt((p_eta - jet_eta) ** 2 + dphi ** 2)
                # ↑ Calcula distancia ΔR = sqrt((Δη)^2 + (Δφ)^2).
                pri = priority.get(abs(pid), 0)
                # ↑ Prioridad según sabor del partón; default 0 si no está en el mapa.

                if dr < dr_max and (pri > best_pri or (pri == best_pri and dr < best_dr)):
                    # ↑ Se actualiza si:
                    #   1) está dentro del cono, y
                    #   2) tiene mejor prioridad, o misma prioridad pero menor ΔR.
                    best_pid = pid
                    # ↑ Guarda PID con signo.
                    best_pri = pri
                    # ↑ Guarda prioridad.
                    best_dr = dr
                    # ↑ Guarda distancia para desempate futuro.

            return int(best_pid)
            # ↑ Devuelve el PID del mejor match en ese cono (o 0 si ninguno).

        strict_cone = max(0.2, 0.4 * R)
        # ↑ Primer cono "estricto": no menor que 0.2, y escalable con R.

        pid_match = best_in_cone(strict_cone)
        # ↑ Intenta matching primero en cono estricto.
        if pid_match == 0:
            # ↑ Si no encontró nada...
            pid_match = best_in_cone(R)
            # ↑ ...relaja al cono completo del jet.

        return int(pid_match)
        # ↑ Devuelve PID con signo (antipartículas quedan negativas).

    def _apply_detector_smearing(self, pt_true, eta_true, phi_true, m_true):
        # ↑ Aplica smearing paramétrico para generar variables "reco-like" a partir de GEN.
        """
        Smearing paramétrico tipo CMS/ATLAS usando self.rng (reproducible).
        """
        # ↑ Modelo simplificado, útil para ML/prototipos sin simulación Geant detallada.

        a = 1.0
        # ↑ Término dominante ~1/sqrt(pt) en resolución de pT (parámetro toy).
        b = 0.05
        # ↑ Término constante de resolución (parámetro toy).

        sigma_pt = pt_true * np.sqrt((a / np.sqrt(max(pt_true, 1.0))) ** 2 + b ** 2)
        # ↑ Resolución de pT tipo cuadratura:
        #   sigma/pt = sqrt((a/sqrt(pt))^2 + b^2)

        reco_pt = max(0.0, self.rng.normal(pt_true, sigma_pt))
        # ↑ Muestra pT reconstruido de una normal; se recorta a >= 0.
        reco_eta = float(self.rng.normal(eta_true, 0.01))
        # ↑ Smearing gaussiano en eta con sigma fija.
        reco_phi = wrap_phi(self.rng.normal(phi_true, 0.01))
        # ↑ Smearing gaussiano en phi y luego se envuelve a (-pi, pi].
        reco_m = max(0.0, self.rng.normal(m_true, 0.05 * max(m_true, 0.1)))
        # ↑ Smearing en masa con sigma proporcional a la masa (evitando sigma cero si m~0).

        return float(reco_pt), reco_eta, reco_phi, float(reco_m)
        # ↑ Devuelve las cuatro variables reco-like.

    def _compute_btag(self, fracs, flavour):
        # ↑ Calcula un score proxy de b-tag a partir de hadrones B/C y flavour asignado.
        if fracs["has_b"] or abs(flavour) == 5:
            # ↑ Si hay evidencia fuerte de jet b (hadrones B o flavour=±5)...
            return float(np.clip(self.rng.normal(0.85, 0.10), 0.0, 1.0))
            # ↑ ...score alto, con dispersión realista toy.

        if fracs["has_c"] or abs(flavour) == 4:
            # ↑ Si parece jet c...
            return float(np.clip(self.rng.normal(0.25, 0.10), 0.0, 1.0))
            # ↑ ...score intermedio (mistag parcial).

        return float(np.clip(self.rng.exponential(0.05), 0.0, 0.30))
        # ↑ Jets light/gluon: score bajo, modelado con exponencial (cola pequeña).

    def _compute_ctag(self, fracs, flavour):
        # ↑ Calcula score proxy de c-tag (lógica análoga a btag pero con prioridades distintas).
        if fracs["has_c"] or abs(flavour) == 4:
            # ↑ Si el jet tiene señales de charm...
            return float(np.clip(self.rng.normal(0.80, 0.12), 0.0, 1.0))
            # ↑ ...score alto de c-tag.

        if fracs["has_b"] or abs(flavour) == 5:
            # ↑ Si es b-jet, puede haber algo de c-tag (mistag / cascadas).
            return float(np.clip(self.rng.normal(0.15, 0.08), 0.0, 1.0))
            # ↑ ...score bajo-moderado.

        return float(np.clip(self.rng.exponential(0.04), 0.0, 0.25))
        # ↑ Jets light/gluon: c-tag bajo.

    def _print_sanity(self, dataset, key):
        # ↑ Imprime chequeos rápidos de sanidad física del dataset de jets.
        """
        Chequeos rápidos de sanidad física.
        dataset debe tener shape [N, 24].
        """
        # ↑ Se asume dataset 2D con 24 columnas.

        if dataset.shape[0] == 0:
            # ↑ Si no hay jets, solo reporta y sale.
            print(f"    Sanity {key}: dataset vacío (0 jets).")
            return

        frac_sum = dataset[:, 11] + dataset[:, 12] + dataset[:, 13] + dataset[:, 14]
        # ↑ Suma NEF + NHF + CEF + CHF (idealmente ~1 si las fracciones están bien construidas).

        bad_frac = np.mean((frac_sum < 0.5) | (frac_sum > 1.5))
        # ↑ Fracción de jets con suma de fracciones sospechosa (muy lejos de 1).

        ratio = np.median(dataset[:, 6] / np.clip(dataset[:, 0], 1e-6, None))
        # ↑ Mediana de recoPt/genPt (debería estar cerca de 1 con smearing razonable).

        if dataset.shape[0] < 2 or np.std(dataset[:, 0]) == 0 or np.std(dataset[:, 6]) == 0:
            # ↑ Si hay muy pocos jets o pT sin varianza, la correlación no está definida.
            corr = np.nan
            # ↑ Se usa NaN para indicar que no aplica.
        else:
            corr = np.corrcoef(dataset[:, 0], dataset[:, 6])[0, 1]
            # ↑ Correlación lineal entre pT gen y reco; debería ser alta.

        print(f"    Sanity {key}:")
        # ↑ Encabezado de sanity checks.
        print(f"      pT corr gen/reco     : {corr:.4f}  (esperado > 0.95, si hay suficientes jets)")
        # ↑ Correlación alta indica que el smearing no rompió la estructura física.
        print(f"      pT ratio mediana     : {ratio:.3f}  (esperado ~1.0)")
        # ↑ ratio ~1 sugiere smearing centrado.
        print(f"      Jets con fracs raras : {100 * bad_frac:.1f}%  (esperado bajo)")
        # ↑ Un porcentaje alto aquí puede indicar bug en fracciones.
        print(f"      Fracs EM+HAD mediana : {np.median(frac_sum):.3f}  (esperado ~1.0)")
        # ↑ La mediana de la suma de fracciones debe rondar 1.

    # --------------------------
    # Figuras
    # --------------------------
    # ↑ Métodos para generar histogramas y scatter plots de jets.

    def _plot_event_jets_eta_phi_from_arrays(self, jets_eta_phi_pt, cfg_key, source_event_idx, accepted_event_idx, out_dir):
        # ↑ Grafica jets de un solo evento en el plano (eta, phi), coloreados por pT.
        """
        jets_eta_phi_pt: lista de tuplas (eta, phi, pt)
        """
        # ↑ Entrada mínima necesaria para graficar un evento sin depender del dataset completo.

        if not jets_eta_phi_pt:
            # ↑ Si la lista está vacía, no se genera figura.
            return

        etas = np.array([x[0] for x in jets_eta_phi_pt], dtype=float)
        # ↑ Extrae eta de cada jet y lo convierte a array NumPy.

        phis = np.array([wrap_phi(x[1]) for x in jets_eta_phi_pt], dtype=float)
        # ↑ CORRECCIÓN:
        #   Envuelve phi explícitamente a (-pi, pi] para consistencia visual y física.

        pts = np.array([x[2] for x in jets_eta_phi_pt], dtype=float)
        # ↑ Extrae pT de cada jet para usarlo como color y tamaño.

        plt.figure(figsize=(7, 5))
        # ↑ Crea figura de tamaño razonable para scatter.

        sc = plt.scatter(
            etas, phis,
            # ↑ Coordenadas X=eta, Y=phi.
            c=pts,
            # ↑ Color de cada punto codifica pT.
            s=40 + 2.5 * np.clip(pts, 0, 200),
            # ↑ Tamaño de marcador aumenta con pT, con saturación a 200 GeV.
            alpha=0.85
            # ↑ Transparencia para mejor visibilidad cuando hay puntos cercanos.
        )

        plt.xlabel(r"$\eta$")
        # ↑ Etiqueta del eje X.
        plt.ylabel(r"$\phi$")
        # ↑ Etiqueta del eje Y.

        plt.ylim(-np.pi, np.pi)
        # ↑ CORRECCIÓN:
        #   Fija el rango de phi en el eje Y a [-pi, pi] (evita visualizaciones 0..2pi).

        plt.title(f"{cfg_key} | srcEv={source_event_idx} | accEv={accepted_event_idx} | color=pT")
        # ↑ Título con configuración + índice del evento original y aceptado.

        plt.grid(True, alpha=0.25)
        # ↑ Rejilla suave para leer mejor la geometría.

        cbar = plt.colorbar(sc)
        # ↑ Agrega barra de color asociada al scatter.
        cbar.set_label(r"$p_T$ [GeV]")
        # ↑ Etiqueta de la barra de color.

        plt.tight_layout()
        # ↑ Ajusta márgenes para que no se recorten etiquetas/título.

        os.makedirs(out_dir, exist_ok=True)
        # ↑ Crea la carpeta de salida si no existe.

        out_path = os.path.join(out_dir, f"srcEv_{source_event_idx:06d}_accEv_{accepted_event_idx:06d}_eta_phi.png")
        # ↑ Nombre de archivo con índices formateados para orden correcto.

        plt.savefig(out_path, dpi=140)
        # ↑ Guarda la imagen en PNG con resolución moderada.
        plt.close()
        # ↑ Cierra la figura para liberar memoria (muy importante en loops grandes).

    def _plot_global_dataset_figures(self, dataset, cfg_key, out_dir):
        # ↑ Genera histogramas globales y scatter de todo el dataset de una configuración.
        """
        dataset shape [N,24]
        Usa columnas:
          0 pt_gen, 1 eta_gen, 2 phi_gen
        """
        # ↑ Se trabaja con las variables GEN almacenadas en las primeras columnas.

        if dataset.shape[0] == 0:
            # ↑ Si no hay jets, no hay nada que graficar.
            return

        os.makedirs(out_dir, exist_ok=True)
        # ↑ Crea carpeta de figuras globales si hace falta.

        pt = dataset[:, 0]
        # ↑ Extrae pT gen.
        eta = dataset[:, 1]
        # ↑ Extrae eta gen.

        phi = np.array([wrap_phi(x) for x in dataset[:, 2]], dtype=float)
        # ↑ CORRECCIÓN CLAVE:
        #   Se envuelve phi explícitamente a (-pi, pi] para asegurar histogramas/scatters consistentes.

        # Hist pT
        # ↑ Bloque para histograma de pT.
        plt.figure(figsize=(6, 4))
        # ↑ Nueva figura.
        plt.hist(pt, bins=60, alpha=0.85)
        # ↑ Histograma de pT con 60 bins.
        plt.xlabel(r"$p_T$ [GeV]")
        # ↑ Eje X: pT.
        plt.ylabel("Jets")
        # ↑ Eje Y: conteo de jets.
        plt.title(f"{cfg_key} | pT")
        # ↑ Título de la figura.
        plt.grid(True, alpha=0.25)
        # ↑ Rejilla.
        plt.tight_layout()
        # ↑ Ajuste de layout.
        plt.savefig(os.path.join(out_dir, "hist_pt.png"), dpi=140)
        # ↑ Guarda la imagen.
        plt.close()
        # ↑ Cierra figura.

        # Hist eta
        # ↑ Bloque para histograma de eta.
        plt.figure(figsize=(6, 4))
        # ↑ Nueva figura independiente.
        plt.hist(eta, bins=60, alpha=0.85)
        # ↑ Histograma de pseudorapidez.
        plt.xlabel(r"$\eta$")
        # ↑ Eje X: eta.
        plt.ylabel("Jets")
        # ↑ Eje Y: conteo.
        plt.title(f"{cfg_key} | eta")
        # ↑ Título.
        plt.grid(True, alpha=0.25)
        # ↑ Rejilla.
        plt.tight_layout()
        # ↑ Ajuste de layout.
        plt.savefig(os.path.join(out_dir, "hist_eta.png"), dpi=140)
        # ↑ Guarda imagen.
        plt.close()
        # ↑ Cierra figura.

        # Hist phi (forzado a [-pi, pi])
        # ↑ Bloque corregido para histograma de phi con rango físico estándar.
        plt.figure(figsize=(6, 4))
        # ↑ Nueva figura para phi.
        plt.hist(
            phi,
            # ↑ Datos de phi ya envueltos.
            bins=60,
            # ↑ Número de bins.
            range=(-np.pi, np.pi),
            # ↑ CORRECCIÓN:
            #   Fuerza el rango del histograma a [-pi, pi] (no 0..2pi).
            alpha=0.85
            # ↑ Transparencia.
        )
        plt.xlim(-np.pi, np.pi)
        # ↑ Refuerza visualmente el eje X al mismo rango exacto.
        plt.xlabel(r"$\phi$")
        # ↑ Eje X: phi.
        plt.ylabel("Jets")
        # ↑ Eje Y: conteo.
        plt.title(f"{cfg_key} | phi")
        # ↑ Título.
        plt.grid(True, alpha=0.25)
        # ↑ Rejilla.
        plt.tight_layout()
        # ↑ Ajuste de layout.
        plt.savefig(os.path.join(out_dir, "hist_phi.png"), dpi=140)
        # ↑ Guarda histograma corregido.
        plt.close()
        # ↑ Cierra figura.

        # Scatter eta-phi con color pT (sampleado si hay demasiados puntos)
        # ↑ Scatter global del dataset en plano η-φ, con color = pT.
        if dataset.shape[0] > self.max_scatter_points_global:
            # ↑ Si hay demasiados jets, se muestrea para no saturar RAM/imagen.
            idx = self.rng.choice(dataset.shape[0], size=self.max_scatter_points_global, replace=False)
            # ↑ Elige índices aleatorios sin reemplazo.
            eta_s, phi_s, pt_s = eta[idx], phi[idx], pt[idx]
            # ↑ Toma submuestra de variables.
        else:
            # ↑ Si hay pocos puntos, usa el dataset completo.
            eta_s, phi_s, pt_s = eta, phi, pt
            # ↑ No se muestrea.

        plt.figure(figsize=(7, 5))
        # ↑ Figura ligeramente más grande para scatter.
        sc = plt.scatter(eta_s, phi_s, c=pt_s, s=8, alpha=0.65)
        # ↑ Scatter: X=eta, Y=phi, color por pT, tamaño fijo pequeño, algo transparente.
        plt.xlabel(r"$\eta$")
        # ↑ Etiqueta X.
        plt.ylabel(r"$\phi$")
        # ↑ Etiqueta Y.

        plt.ylim(-np.pi, np.pi)
        # ↑ CORRECCIÓN:
        #   Fija el rango de phi (eje Y) a [-pi, pi].

        plt.title(f"{cfg_key} | eta vs phi (color = pT)")
        # ↑ Título del scatter.
        plt.grid(True, alpha=0.25)
        # ↑ Rejilla tenue.
        cbar = plt.colorbar(sc)
        # ↑ Barra de color.
        cbar.set_label(r"$p_T$ [GeV]")
        # ↑ Etiqueta de la barra de color.
        plt.tight_layout()
        # ↑ Ajuste de layout.
        plt.savefig(os.path.join(out_dir, "scatter_eta_phi_ptcolor.png"), dpi=140)
        # ↑ Guarda scatter global.
        plt.close()
        # ↑ Cierra figura.

    # --------------------------
    # Diagramas de Feynman
    # --------------------------
    # ↑ Métodos para recopilar y convertir diagramas producidos por MG5.

    def _convert_ps_eps_to_pdf_jpg(self, src_path, out_dir):
        # ↑ Convierte un archivo .ps/.eps a .pdf y .jpg si hay herramientas disponibles.
        """
        Convierte .ps/.eps a .pdf y .jpg si hay herramientas disponibles.
        Requiere:
          - ps2pdf (Ghostscript)
          - magick (ImageMagick) o convert
        """
        # ↑ Estas conversiones son útiles porque MG5 a veces guarda diagramas en .ps/.eps.

        ext = os.path.splitext(src_path)[1].lower()
        # ↑ Extrae extensión del archivo y la normaliza a minúsculas.
        if ext not in {".ps", ".eps"}:
            # ↑ Si no es PS/EPS, no hay nada que convertir.
            return []

        created = []
        # ↑ Lista de archivos creados (PDF/JPG) para reportar resultados.
        base_name = os.path.splitext(os.path.basename(src_path))[0]
        # ↑ Nombre base del archivo sin extensión.

        ps2pdf_bin = shutil.which("ps2pdf")
        # ↑ Busca el ejecutable ps2pdf en el PATH.
        magick_bin = shutil.which("magick")
        # ↑ Busca "magick" (ImageMagick moderno).
        convert_bin = shutil.which("convert")
        # ↑ Fallback a "convert" (ImageMagick clásico).

        # 1) PS/EPS -> PDF
        # ↑ Primera conversión: generar PDF.
        pdf_path = os.path.join(out_dir, f"{base_name}.pdf")
        # ↑ Ruta destino del PDF.
        if ps2pdf_bin:
            # ↑ Solo intenta si ps2pdf está instalado.
            try:
                subprocess.run([ps2pdf_bin, src_path, pdf_path], check=True)
                # ↑ Ejecuta conversión PS/EPS -> PDF.
                if os.path.exists(pdf_path):
                    # ↑ Verifica que realmente se creó el archivo.
                    created.append(pdf_path)
                    # ↑ Registra el PDF generado.
            except Exception as e:
                # ↑ Captura errores de conversión para no detener todo el workflow.
                print(f"  [diag] Error convirtiendo a PDF ({src_path}): {e}")
        else:
            # ↑ Si no hay ps2pdf, se informa pero no se falla.
            print("  [diag] 'ps2pdf' no está instalado; no se pudo generar PDF.")

        # 2) PS/EPS -> JPG (vía ImageMagick)
        # ↑ Segunda conversión: generar JPG para visualización rápida.
        jpg_path = os.path.join(out_dir, f"{base_name}.jpg")
        # ↑ Ruta destino del JPG.
        if magick_bin or convert_bin:
            # ↑ Solo entra si existe alguna variante de ImageMagick.
            if magick_bin:
                # ↑ Si existe "magick", se usa ese comando (recomendado).
                cmd = [magick_bin, "-density", "300", src_path, "-quality", "95", jpg_path]
                # ↑ -density mejora resolución de rasterización; -quality para compresión JPG.
            else:
                # ↑ Si no existe "magick", intenta con "convert".
                cmd = [convert_bin, "-density", "300", src_path, "-quality", "95", jpg_path]

            try:
                subprocess.run(cmd, check=True)
                # ↑ Ejecuta la conversión a JPG.
                if os.path.exists(jpg_path):
                    # ↑ Verifica creación.
                    created.append(jpg_path)
                    # ↑ Registra el JPG.
            except Exception as e:
                # ↑ Manejo de errores común (muy típico: policy.xml bloquea PS/EPS).
                print(f"  [diag] Error convirtiendo a JPG ({src_path}): {e}")
                print("  [diag] Si ves 'not authorized', hay que habilitar PS/EPS en policy.xml de ImageMagick.")
        else:
            # ↑ Si no hay ImageMagick, se informa.
            print("  [diag] 'magick'/'convert' no está instalado; no se pudo generar JPG.")

        return created
        # ↑ Devuelve lista de rutas creadas (puede estar vacía).

    def _collect_feynman_diagrams(self, run_dir):
        # ↑ Busca diagramas en la carpeta del proceso MG5, los copia al run y convierte PS/EPS.
        """
        Busca diagramas de MG5 y los copia a run_dir/feynman_diagrams.
        Además convierte .ps/.eps a .pdf/.jpg si es posible.
        """
        # ↑ Esto ayuda a dejar todo el material de un run en una sola carpeta.

        if not self.process_name:
            # ↑ Si no hay nombre de proceso, no se puede ubicar la carpeta MG5.
            return

        proc_candidates = [
            os.path.join(self.work_dir, self.process_name),
            # ↑ Candidato típico: ./<process_name>
            os.path.join(self.work_dir, os.path.basename(self.process_name)),
            # ↑ Candidato redundante/seguro por si process_name vino como ruta.
        ]

        proc_dir = None
        # ↑ Aquí se guardará la ruta real al directorio del proceso MG5.
        for c in proc_candidates:
            # ↑ Revisa candidatos.
            if os.path.isdir(c):
                # ↑ Si existe y es carpeta...
                proc_dir = c
                # ↑ ...esa es la carpeta del proceso.
                break
                # ↑ Sale del loop al encontrar la primera válida.

        if proc_dir is None:
            # ↑ Si no se localizó la carpeta del proceso, avisa y termina.
            print("  [diag] No se encontró carpeta del proceso MG5 para recopilar diagramas.")
            return

        out_dir = os.path.join(run_dir, "feynman_diagrams")
        # ↑ Carpeta dentro del run donde se guardarán los diagramas.
        os.makedirs(out_dir, exist_ok=True)
        # ↑ La crea si no existe.

        patterns = [
            # ↑ Patrones de búsqueda en subcarpetas comunes de MG5.
            os.path.join(proc_dir, "SubProcesses", "**", "*.pdf"),
            os.path.join(proc_dir, "SubProcesses", "**", "*.png"),
            os.path.join(proc_dir, "SubProcesses", "**", "*.jpg"),
            os.path.join(proc_dir, "SubProcesses", "**", "*.jpeg"),
            os.path.join(proc_dir, "SubProcesses", "**", "*.eps"),
            os.path.join(proc_dir, "SubProcesses", "**", "*.ps"),
            os.path.join(proc_dir, "HTML", "**", "*.pdf"),
            os.path.join(proc_dir, "HTML", "**", "*.png"),
            os.path.join(proc_dir, "HTML", "**", "*.jpg"),
            os.path.join(proc_dir, "HTML", "**", "*.jpeg"),
            os.path.join(proc_dir, "HTML", "**", "*.eps"),
            os.path.join(proc_dir, "HTML", "**", "*.ps"),
        ]
        # ↑ Se buscan varios formatos en SubProcesses y HTML porque MG5 los puede dejar en ambos.

        found = []
        # ↑ Acumulador de archivos encontrados.
        for pat in patterns:
            # ↑ Recorre cada patrón.
            found.extend(glob.glob(pat, recursive=True))
            # ↑ Agrega resultados de búsqueda recursiva.

        found = sorted(set(found))
        # ↑ Elimina duplicados y ordena para reproducibilidad.

        if not found:
            # ↑ Si no encontró ningún diagrama en formatos comunes, avisa y termina.
            print("  [diag] No se encontraron diagramas en formatos comunes.")
            return

        copied = 0
        # ↑ Contador de archivos copiados.
        converted = 0
        # ↑ Contador de archivos convertidos (PDF/JPG generados).

        for src in found:
            # ↑ Copia cada archivo encontrado.
            name = os.path.basename(src)
            # ↑ Nombre del archivo.
            dst = os.path.join(out_dir, name)
            # ↑ Ruta destino en la carpeta del run.

            if os.path.exists(dst):
                # ↑ Si ya existe un archivo con ese nombre, evita sobrescribirlo.
                base, ext = os.path.splitext(name)
                # ↑ Separa nombre base y extensión.
                k = 1
                # ↑ Sufijo incremental para nombre alterno.
                while True:
                    # ↑ Busca un nombre libre.
                    dst_try = os.path.join(out_dir, f"{base}_{k}{ext}")
                    # ↑ Propuesta de nombre con sufijo.
                    if not os.path.exists(dst_try):
                        # ↑ Si no existe, se usa ese.
                        dst = dst_try
                        break
                    k += 1
                    # ↑ Si existe, incrementa sufijo y prueba otra vez.

            try:
                shutil.copy2(src, dst)
                # ↑ Copia preservando metadatos (mtime, etc.).
                copied += 1
                # ↑ Incrementa contador de copiados.

                # Si es .ps o .eps, intentar convertir a PDF/JPG
                # ↑ Además de copiar, intenta conversión para formatos vectoriales clásicos.
                made = self._convert_ps_eps_to_pdf_jpg(dst, out_dir)
                # ↑ Devuelve lista de archivos creados.
                converted += len(made)
                # ↑ Suma cuántos nuevos archivos de conversión se generaron.

            except Exception as e:
                # ↑ Si falla la copia de un archivo, se reporta pero se sigue con los demás.
                print(f"  [diag] No pude copiar {src}: {e}")

        print(f"  [diag] Diagramas copiados a: {out_dir} ({copied} archivos, {converted} conversiones)")
        # ↑ Resumen final del paso de diagramas.

    # --------------------------
    # Procesamiento principal
    # --------------------------
    # ↑ Método central: lee LHE -> Pythia -> FastJet -> arma datasets por configuración.

    def process_with_pythia_fastjet(self):
        # ↑ Ejecuta el paso 3 del workflow y devuelve datasets + número de eventos aceptados.
        print("\n[3/4] PYTHIA + FASTJET")
        # ↑ Título del paso.
        print("-" * 50)
        # ↑ Separador visual.

        self._decompress_lhe_if_needed()
        # ↑ Se asegura de que el LHE esté descomprimido antes de inicializar Pythia.

        print("  Inicializando Pythia8...")
        # ↑ Mensaje de progreso.
        pythia = self._init_pythia()
        # ↑ Crea e inicializa Pythia con el LHE actual.

        print("  Leyendo eventos de Pythia...")
        # ↑ Mensaje de progreso.
        stored_events = []
        # ↑ Lista donde se almacenan eventos "aceptados" ya convertidos a estructuras útiles.

        # Cada entrada:
        # {
        #   "source_event_idx": int,
        #   "accepted_event_idx": int,
        #   "particles": [(PseudoJet, pid, is_charged), ...],
        #   "particle_map": {user_index: (pid, is_charged)},
        #   "partons": [(pid, eta, phi, pt), ...],
        #   "hard_proxy_pt": float
        # }
        # ↑ Estructura esperada por evento para poder reusar el mismo evento en varias configs de jets.

        accepted_counter = 0
        # ↑ Contador de eventos aceptados (puede ser menor que n_events si aplicas hardness proxy).

        for i_ev in range(self.n_events):
            # ↑ Loop principal sobre intentos de eventos Pythia.
            if not pythia.next():
                # ↑ Pide siguiente evento; si no hay más (EOF o fallo), termina.
                print(f"  ⚠ Pythia terminó en intento {i_ev}")
                break

            particles = []
            # ↑ Lista de partículas finales visibles del evento, en formato útil para FastJet.
            particle_map = {}
            # ↑ Mapa user_index -> (pid, is_charged) para recuperar info de constituyentes luego.

            for i in range(pythia.event.size()):
                # ↑ Recorre toda la tabla del evento Pythia.
                p = pythia.event[i]
                # ↑ Partícula i del evento.

                if not p.isFinal():
                    # ↑ Solo se clusterizan partículas finales (estado final).
                    continue

                # Excluir neutrinos (jets visibles/reco-like)
                # ↑ Neutrinos no deberían entrar en jets reconstruidos "visibles".
                if abs(p.id()) in NEUTRINO_IDS_ABS:
                    # ↑ Si es neutrino νe/νμ/ντ, se omite.
                    continue

                px, py, pz, e = p.px(), p.py(), p.pz(), p.e()
                # ↑ Extrae componentes del 4-momento en convención cartesianas + energía.

                if (
                    not np.isfinite(px) or not np.isfinite(py) or
                    not np.isfinite(pz) or not np.isfinite(e)
                ):
                    # ↑ Protección contra NaN/inf por cualquier rareza numérica.
                    continue

                if e <= 0.0:
                    # ↑ FastJet requiere energías físicas positivas.
                    continue

                pj = fj.PseudoJet(px, py, pz, e)
                # ↑ Construye PseudoJet de FastJet para esta partícula final.
                pj.set_user_index(i)
                # ↑ Guarda el índice de Pythia dentro del PseudoJet para mapear constituyentes luego.

                pid = int(p.id())
                # ↑ PDG ID con signo (importantísimo para flavour/hadrones B/C).
                is_charged = bool(p.isCharged())
                # ↑ Bandera de carga (la da Pythia).

                particles.append((pj, pid, is_charged))
                # ↑ Guarda la partícula visible en formato de trabajo.
                particle_map[i] = (pid, is_charged)
                # ↑ Mapa por user_index para recuperar PID/carga desde constituyentes de FastJet.

            partons = self._extract_partons_for_matching(pythia)
            # ↑ Extrae partones relevantes del mismo evento para flavour matching.
            hard_proxy_pt = self._event_hardness_proxy_pt(partons)
            # ↑ Calcula proxy de dureza (max pT partón relevante).

            # Filtro tipo "pTHat" proxy (solo si está activado)
            # ↑ Si el usuario activó min_hard_parton_pt, se filtran eventos "blandos".
            if self.min_hard_parton_pt > 0.0 and hard_proxy_pt < self.min_hard_parton_pt:
                # ↑ Si el evento no alcanza el umbral de dureza, se descarta.
                continue

            stored_events.append({
                "source_event_idx": int(i_ev),
                # ↑ Índice del intento de evento dentro del loop Pythia.
                "accepted_event_idx": int(accepted_counter),
                # ↑ Índice corrido solo de eventos aceptados.
                "particles": particles,
                # ↑ Lista de partículas finales visibles (PseudoJet + PID + carga).
                "particle_map": particle_map,
                # ↑ Mapa para reconstruir info de constituyentes.
                "partons": partons,
                # ↑ Partones relevantes para flavour matching.
                "hard_proxy_pt": float(hard_proxy_pt),
                # ↑ Proxy de dureza guardado para referencia/debug.
            })
            accepted_counter += 1
            # ↑ Incrementa contador de aceptados.

            if (i_ev + 1) % 200 == 0:
                # ↑ Imprime progreso cada 200 intentos (útil para runs grandes).
                print(f"    {i_ev + 1}/{self.n_events} intentos leídos...  aceptados: {accepted_counter}")

        n_events_real = len(stored_events)
        # ↑ Número real de eventos aceptados y almacenados.
        print(f"  ✓ {n_events_real} eventos aceptados y almacenados")
        # ↑ Confirmación.
        if self.min_hard_parton_pt > 0:
            # ↑ Solo imprime detalle del filtro si estaba activo.
            print(f"    (Con hardness proxy >= {self.min_hard_parton_pt} GeV)")

        all_datasets = {}
        # ↑ Diccionario con un dataset por configuración de jet.

        # all_datasets[key] = {
        #   "data": np.ndarray,
        #   "algo": str,
        #   "algo_code": int,
        #   "R": float,
        #   "event_figures": [...]
        # }
        # ↑ Estructura de salida por configuración.

        for cfg in self.jet_configs:
            # ↑ Recorre cada configuración de jet (algoritmo + R).
            algo_name = cfg["algo_name"]
            # ↑ Nombre del algoritmo.
            algo_func = cfg["algo_func"]
            # ↑ Función/enum de FastJet.
            algo_code = int(cfg["algo_code"])
            # ↑ Código numérico para guardar en feature 23.
            R = float(cfg["R"])
            # ↑ Radio del jet.

            key = f"{algo_name}_R{R:g}"
            # ↑ Clave legible para esta configuración (ej. "antikt_R0.4").
            print(f"\n  Procesando {key} (pT_min={self.jet_pt_min} GeV)...")
            # ↑ Log de progreso.

            jet_def = fj.JetDefinition(algo_func, R)
            # ↑ Define el algoritmo de clustering en FastJet con ese radio.
            dataset_rows = []
            # ↑ Lista de filas (features de jets) para esta configuración.
            event_figures = []
            # ↑ Lista de info mínima para generar figuras por evento después.

            for event_data in stored_events:
                # ↑ Reutiliza los eventos ya almacenados para cada config (eficiente).
                particles = event_data["particles"]
                # ↑ Partículas visibles del evento.
                particle_map = event_data["particle_map"]
                # ↑ Mapa user_index -> (pid, charge).
                partons = event_data["partons"]
                # ↑ Partones para flavour matching.

                pseudojets = [pj for pj, _, _ in particles]
                # ↑ Extrae solo los PseudoJet (FastJet) del evento.
                if not pseudojets:
                    # ↑ Si el evento quedó vacío tras filtros, se omite.
                    continue

                cs = fj.ClusterSequence(pseudojets, jet_def)
                # ↑ Ejecuta el clustering de FastJet con la definición actual.

                try:
                    jets_all = fj.sorted_by_pt(cs.inclusive_jets())
                    # ↑ Obtiene todos los jets inclusivos y los ordena por pT descendente.
                except Exception:
                    # ↑ Fallback si la función wrapper falla en alguna versión.
                    jets_all = sorted(cs.inclusive_jets(), key=lambda j: -j.pt())
                    # ↑ Ordena manualmente por pT descendente.

                jets = [j for j in jets_all if j.pt() >= self.jet_pt_min]
                # ↑ Aplica corte de pT mínimo a los jets.

                if not jets:
                    # ↑ Si ningún jet pasa el corte, sigue al próximo evento.
                    continue

                if self.save_jet_figures and len(event_figures) < self.max_event_figures_per_cfg:
                    # ↑ Guarda info de este evento para scatter por evento (limitado por cfg).
                    jets_eta_phi_pt = [(float(j.eta()), float(j.phi()), float(j.pt())) for j in jets]
                    # ↑ Extrae eta, phi, pt de cada jet (para plotting posterior).
                    event_figures.append({
                        "source_event_idx": int(event_data["source_event_idx"]),
                        # ↑ Índice del intento original.
                        "accepted_event_idx": int(event_data["accepted_event_idx"]),
                        # ↑ Índice del evento aceptado.
                        "jets_eta_phi_pt": jets_eta_phi_pt,
                        # ↑ Jets del evento en coordenadas angulares + pT.
                    })

                for jet in jets:
                    # ↑ Recorre cada jet del evento para calcular features.
                    const_info = []
                    # ↑ Lista de constituyentes del jet con su PID/carga.
                    for cj in jet.constituents():
                        # ↑ FastJet devuelve constituyentes como PseudoJets.
                        idx = cj.user_index()
                        # ↑ Recupera el índice original de Pythia (guardado antes).
                        info = particle_map.get(idx)
                        # ↑ Busca (pid, is_charged) en el mapa.
                        if info is None:
                            # ↑ Si no aparece (raro), se omite ese constituyente.
                            continue
                        pid, is_charged = info
                        # ↑ Desempaqueta PID y carga.
                        const_info.append((cj, pid, is_charged))
                        # ↑ Agrega constituyente enriquecido a la lista.

                    if not const_info:
                        # ↑ Si por alguna razón no quedó info de constituyentes, no se puede seguir.
                        continue

                    fracs = self._compute_fractions(const_info)
                    # ↑ Calcula fracciones de energía, ncharged, nneutral, has_b, has_c, etc.
                    flavour = self._match_flavour(jet.eta(), jet.phi(), partons, R)
                    # ↑ Asigna flavour (PDG con signo) por matching con partones.
                    rPt, rEta, rPhi, rM = self._apply_detector_smearing(
                        jet.pt(), jet.eta(), jet.phi(), jet.m()
                    )
                    # ↑ Genera variables reconstruidas (reco-like) por smearing.

                    jet_id = jet_quality_id(fracs)
                    # ↑ Calcula JetID proxy (0/1/3).
                    qgl = quark_gluon_likelihood(fracs)
                    # ↑ Calcula QGL proxy en [0,1].

                    btag = self._compute_btag(fracs, flavour)
                    # ↑ Score de b-tag proxy.
                    ctag = self._compute_ctag(fracs, flavour)
                    # ↑ Score de c-tag proxy.

                    feat = np.array([
                        jet.pt(),                   # 0  pt_gen
                        # ↑ pT "GEN-like" del jet clustered.
                        jet.eta(),                  # 1  eta_gen
                        # ↑ eta del jet.
                        wrap_phi(jet.phi()),        # 2  phi_gen
                        # ↑ CORRECCIÓN adicional:
                        #   Guardamos phi envuelto explícitamente en (-pi, pi] para consistencia global.
                        jet.m(),                    # 3  m_gen
                        # ↑ Masa del jet.
                        float(flavour),             # 4  flavour (PDG con signo)
                        # ↑ PDG ID con signo, guardado como float32 para compatibilidad con array homogéneo.
                        btag,                       # 5
                        # ↑ b-tag proxy.
                        rPt,                        # 6  recoPt
                        # ↑ pT reconstruido (smearing).
                        rPhi,                       # 7  recoPhi
                        # ↑ phi reconstruido (ya envuelto por _apply_detector_smearing).
                        rEta,                       # 8  recoEta
                        # ↑ eta reconstruido.
                        fracs["muon_pt"],           # 9
                        # ↑ pT máximo de muón dentro del jet (proxy).
                        float(fracs["n_const"]),    # 10
                        # ↑ Número de constituyentes (float para mantener dtype único).
                        fracs["nef"],               # 11
                        # ↑ Neutral EM fraction.
                        fracs["nhf"],               # 12
                        # ↑ Neutral hadronic fraction.
                        fracs["cef"],               # 13
                        # ↑ Charged EM fraction.
                        fracs["chf"],               # 14
                        # ↑ Charged hadronic fraction.
                        qgl,                        # 15
                        # ↑ QGL proxy.
                        float(jet_id),              # 16
                        # ↑ JetID proxy (0/1/3) como float.
                        float(fracs["ncharged"]),   # 17
                        # ↑ Número de constituyentes cargados.
                        float(fracs["nneutral"]),   # 18
                        # ↑ Número de constituyentes neutros.
                        ctag,                       # 19
                        # ↑ c-tag proxy.
                        float(fracs["n_sv"]),       # 20
                        # ↑ Proxy de secondary vertices.
                        rM,                         # 21 recoMass
                        # ↑ Masa reconstruida.
                        float(R),                   # 22 jetR
                        # ↑ Radio del jet usado para esa fila.
                        float(algo_code),           # 23 algoCode
                        # ↑ Código del algoritmo (1/2/3).
                    ], dtype=np.float32)
                    # ↑ Convierte toda la fila a float32 para compactar almacenamiento.

                    dataset_rows.append(feat)
                    # ↑ Agrega la fila del jet al dataset de esta configuración.

            if dataset_rows:
                # ↑ Si se recolectaron jets para esta config...
                dataset = np.asarray(dataset_rows, dtype=np.float32)
                # ↑ Convierte lista de filas a array 2D.
            else:
                # ↑ Si no hubo jets, crea array vacío con shape correcto.
                dataset = np.empty((0, N_FEATURES), dtype=np.float32)

            all_datasets[key] = {
                "data": dataset,
                # ↑ Dataset numérico [N_jets, 24].
                "algo": algo_name,
                # ↑ Nombre del algoritmo.
                "algo_code": algo_code,
                # ↑ Código del algoritmo.
                "R": R,
                # ↑ Radio usado.
                "event_figures": event_figures,
                # ↑ Info de eventos para plots por evento.
            }

            print(f"    -> {dataset.shape[0]} jets ({key})")
            # ↑ Reporta cuántos jets produjo esta configuración.
            self._print_sanity(dataset, key)
            # ↑ Imprime chequeos de sanidad para esta configuración.

        try:
            pythia.stat()
            # ↑ Muestra estadísticas internas de Pythia (cross sections, counters, etc.).
        except Exception:
            # ↑ Si el wrapper falla en alguna instalación, no rompe el flujo.
            pass

        return all_datasets, n_events_real
        # ↑ Devuelve datasets por configuración y número de eventos aceptados.

    # --------------------------
    # Guardado
    # --------------------------
    # ↑ Métodos para guardar .npy, metadata, preview, figuras y README.

    def save_datasets(self, all_datasets, n_events):
        # ↑ Guarda todos los datasets y artefactos del run en una carpeta timestamp.
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        # ↑ Timestamp para nombre único y ordenable cronológicamente.
        saved_npy_paths = []
        # ↑ Lista para reportar rutas de .npy al final.

        run_dir = os.path.join(self.work_dir, f"run_{self.process_name}_{ts}")
        # ↑ Carpeta principal del run (ej. run_ttbar_had_4j_20260225_123456).
        os.makedirs(run_dir, exist_ok=True)
        # ↑ Crea la carpeta si no existe.

        print("\n[4/4] GUARDANDO DATASETS")
        # ↑ Título del paso 4.
        print(f"  Carpeta: {run_dir}")
        # ↑ Muestra la ruta donde se guardará todo.
        print("-" * 50)
        # ↑ Separador visual.

        for cfg_key, payload in all_datasets.items():
            # ↑ Recorre cada configuración (antikt_R0.4, etc.).
            data = payload["data"]
            # ↑ Array [N,24] de esa configuración.
            algo = payload["algo"]
            # ↑ Nombre del algoritmo.
            algo_code = int(payload["algo_code"])
            # ↑ Código numérico del algoritmo.
            R = payload["R"]
            # ↑ Radio.
            event_figures = payload.get("event_figures", [])
            # ↑ Info mínima para figuras por evento (si existe).

            cfg_dir = os.path.join(run_dir, cfg_key)
            # ↑ Carpeta específica de la configuración.
            os.makedirs(cfg_dir, exist_ok=True)
            # ↑ La crea si no existe.

            base = os.path.join(cfg_dir, f"jets_{self.process_name}_{cfg_key}")
            # ↑ Prefijo base para archivos (npy, metadata, preview).

            # .npy principal
            # ↑ Archivo principal de datos para ML/análisis.
            npy_path = f"{base}.npy"
            # ↑ Ruta completa del .npy.
            np.save(npy_path, data)
            # ↑ Guarda el array NumPy en disco.
            print(f"  ✓ {cfg_key}/jets_...npy  ({data.shape[0]} jets)")
            # ↑ Log de guardado.
            saved_npy_paths.append(npy_path)
            # ↑ Acumula la ruta para resumen final.

            # metadata
            # ↑ Diccionario JSON con contexto, mapeos y notas de interpretación.
            meta = {
                "timestamp": ts,
                # ↑ Timestamp del run.
                "process": self.process_name,
                # ↑ Nombre del proceso MG5.
                "n_events_accepted": int(n_events),
                # ↑ Número de eventos aceptados (tras filtros).
                "n_jets": int(data.shape[0]),
                # ↑ Número de jets en este dataset.
                "algorithm": algo,
                # ↑ Nombre del algoritmo FastJet.
                "algorithm_code": algo_code,
                # ↑ Código numérico del algoritmo.
                "algorithm_code_map": {str(k): v for k, v in ALGO_CODE_TO_NAME.items()},
                # ↑ Mapa código->nombre serializable como JSON (claves string).
                "R": float(R),
                # ↑ Radio del jet.
                "jet_pt_min": float(self.jet_pt_min),
                # ↑ Corte de pT aplicado.
                "min_hard_parton_pt_proxy": float(self.min_hard_parton_pt),
                # ↑ Umbral del proxy de dureza.
                "n_features": int(N_FEATURES),
                # ↑ Número de columnas/features.
                "features": {str(i): name for i, name in enumerate(FEATURE_NAMES)},
                # ↑ Mapa índice->nombre de columna.
                "feature_notes": {
                    "flavour": "PDG ID CON SIGNO (antipartículas negativas) como float32",
                    # ↑ Aclara el formato de flavour.
                    "reco": "Smearing parametrico sobre variables GEN",
                    # ↑ Aclara que reco es toy smearing.
                    "btag_ctag": "Proxies usando hadrones B/C y flavour matching",
                    # ↑ Aclara lógica de taggers.
                    "fractions": "NEF/NHF/CEF/CHF desde constituyentes finales de Pythia8",
                    # ↑ Aclara origen de fracciones.
                    "jetR": "Columna 22 con el valor de R usado para ese jet",
                    # ↑ Aclara feature 22.
                    "algoCode": "Columna 23 con código del algoritmo (1=antikt,2=kt,3=cambridge)",
                    # ↑ Aclara feature 23.
                },
                "notes": {
                    "visible_jets": "Neutrinos excluidos del clustering",
                    # ↑ Nota física importante para interpretar jets.
                    "flavour_matching": "Matching jet-parton con status abs in {23,33,43,51,52,53,59,62} y cono adaptativo",
                    # ↑ Resume la estrategia de flavour matching.
                    "hardness_proxy": "NO equivale exactamente a PhaseSpace:pTHatMin de Pythia-only; es max pT de partón relevante",
                    # ↑ Aclara limitación del filtro de dureza.
                    "flowSim_hint": "Si FlowSim quiere enteros estrictos para flavour/algoCode, castear columnas 4 y 23 a int al cargar",
                    # ↑ Consejo práctico para tu pipeline de ML.
                },
            }

            with open(f"{base}_metadata.json", "w") as f:
                # ↑ Abre archivo metadata para escritura.
                json.dump(meta, f, indent=2)
                # ↑ Guarda JSON con indentación legible.

            # preview txt
            # ↑ Archivo de vista rápida para inspección humana sin cargar NumPy.
            with open(f"{base}_preview.txt", "w") as f:
                # ↑ Abre preview en texto plano.
                f.write(f"# {cfg_key} | {data.shape[0]} jets | {n_events} eventos aceptados\n")
                # ↑ Header con resumen del dataset.
                f.write(f"# jet_pt_min = {self.jet_pt_min} GeV\n")
                # ↑ Guarda corte de pT.
                f.write(f"# min_hard_parton_pt_proxy = {self.min_hard_parton_pt} GeV (0=off)\n")
                # ↑ Guarda filtro de dureza.
                f.write(f"# algoCode map: 1=antikt, 2=kt, 3=cambridge\n")
                # ↑ Guarda mapa de códigos.
                f.write("# " + "  ".join(f"{i}:{n}" for i, n in enumerate(FEATURE_NAMES)) + "\n")
                # ↑ Línea con mapeo de columnas para lectura rápida.

                if data.shape[0] > 0:
                    # ↑ Si hay jets, imprime primeras 10 filas.
                    np.savetxt(f, data[:10], fmt="%10.4f")
                    # ↑ Guarda primeras filas formateadas.
                else:
                    # ↑ Si dataset vacío, se deja aviso explícito.
                    f.write("# Dataset vacío\n")

            # Figuras globales + por evento
            # ↑ Se generan solo si el usuario dejó activado save_jet_figures.
            if self.save_jet_figures:
                fig_dir = os.path.join(cfg_dir, "figures")
                # ↑ Carpeta para histogramas/scatter globales.
                self._plot_global_dataset_figures(data, cfg_key, fig_dir)
                # ↑ Genera las figuras globales (incluyendo phi corregido a [-pi, pi]).

                ev_fig_dir = os.path.join(cfg_dir, "event_figures")
                # ↑ Carpeta para scatters por evento.
                for item in event_figures:
                    # ↑ Recorre eventos seleccionados para figuras.
                    self._plot_event_jets_eta_phi_from_arrays(
                        jets_eta_phi_pt=item["jets_eta_phi_pt"],
                        # ↑ Jets del evento (eta,phi,pt).
                        cfg_key=cfg_key,
                        # ↑ Nombre de config para título.
                        source_event_idx=item["source_event_idx"],
                        # ↑ Índice original de Pythia.
                        accepted_event_idx=item["accepted_event_idx"],
                        # ↑ Índice de aceptado.
                        out_dir=ev_fig_dir
                        # ↑ Carpeta de salida.
                    )

        # README general
        # ↑ Archivo resumen del run completo (todas las configs).
        readme_path = os.path.join(run_dir, "README.txt")
        # ↑ Ruta del README.
        with open(readme_path, "w") as f:
            # ↑ Abre README para escritura.
            f.write(f"Run: {self.process_name}\n")
            # ↑ Nombre del proceso.
            f.write(f"Fecha: {ts}\n")
            # ↑ Timestamp.
            f.write(f"Eventos aceptados: {n_events}\n")
            # ↑ Eventos aceptados.
            f.write(f"Jet pT mínimo: {self.jet_pt_min} GeV\n")
            # ↑ Corte pT.
            f.write(f"Hardness proxy (max pT partón): {self.min_hard_parton_pt} GeV (0=off)\n\n")
            # ↑ Filtro de dureza.

            f.write("Configuraciones generadas:\n")
            # ↑ Encabezado listado de configs.
            for cfg_key, payload in all_datasets.items():
                # ↑ Recorre cada config y resume jets y parámetros.
                f.write(
                    f"  {cfg_key:25s} -> {payload['data'].shape[0]} jets"
                    f"   (algo={payload['algo']}, code={payload['algo_code']}, R={payload['R']})\n"
                )
                # ↑ Una línea por config.

            f.write("\nEstructura:\n")
            # ↑ Sección que describe árbol de carpetas generado.
            f.write(f"  run_{self.process_name}_{ts}/\n")
            # ↑ Carpeta raíz del run.
            for cfg_key in all_datasets:
                # ↑ Por cada configuración...
                f.write(f"    {cfg_key}/\n")
                # ↑ Carpeta de config.
                f.write("      jets_...npy\n")
                # ↑ Archivo de datos.
                f.write("      jets_..._metadata.json\n")
                # ↑ Metadata.
                f.write("      jets_..._preview.txt\n")
                # ↑ Preview.
                if self.save_jet_figures:
                    # ↑ Solo describe figuras si se generaron.
                    f.write("      figures/\n")
                    # ↑ Carpeta de figuras globales.
                    f.write("        hist_pt.png\n")
                    # ↑ Histograma pT.
                    f.write("        hist_eta.png\n")
                    # ↑ Histograma eta.
                    f.write("        hist_phi.png\n")
                    # ↑ Histograma phi (en [-pi, pi]).
                    f.write("        scatter_eta_phi_ptcolor.png\n")
                    # ↑ Scatter global.
                    f.write("      event_figures/\n")
                    # ↑ Carpeta de figuras por evento.
                    f.write("        srcEv_..._accEv_..._eta_phi.png\n")
                    # ↑ Nombre patrón de figuras por evento.
            if self.save_feynman_diagrams:
                # ↑ Solo describe carpeta de diagramas si estaba activa la opción.
                f.write("    feynman_diagrams/\n")
                # ↑ Carpeta de diagramas.
                f.write("      (copias y conversiones de diagramas encontrados en MG5)\n")
                # ↑ Nota descriptiva.

            f.write("\nColumnas del .npy:\n")
            # ↑ Sección con mapeo de columnas.
            for i, name in enumerate(FEATURE_NAMES):
                # ↑ Recorre nombres de features.
                f.write(f"  [{i:2d}] {name}\n")
                # ↑ Una línea por columna.

            f.write("\nMapa de algoritmo (algoCode):\n")
            # ↑ Sección con mapa de códigos de algoritmo.
            for code, name in sorted(ALGO_CODE_TO_NAME.items()):
                # ↑ Ordena por código.
                f.write(f"  {code} -> {name}\n")
                # ↑ Escribe el mapeo.

            f.write("\nNota importante para FlowSim:\n")
            # ↑ Nota específica para tu workflow de ML.
            f.write("  La columna [4] 'flavour' guarda el PDG ID con signo (float32).\n")
            # ↑ Recuerda que flavour está en float32.
            f.write("  La columna [23] 'algoCode' también está en float32.\n")
            # ↑ Idem para algoCode.
            f.write("  Si tu pipeline espera enteros, convierte esas columnas a int al cargar.\n")
            # ↑ Recomendación práctica.

        # Diagramas de Feynman
        # ↑ Paso opcional al final para recopilar diagramas MG5.
        if self.save_feynman_diagrams:
            self._collect_feynman_diagrams(run_dir)
            # ↑ Busca/copia/convierte diagramas dentro del run.

        print(f"\n  README -> {readme_path}")
        # ↑ Muestra ruta al README generado.
        return run_dir, saved_npy_paths
        # ↑ Devuelve la carpeta del run y las rutas de los .npy guardados.

    # --------------------------
    # Diagnóstico opcional
    # --------------------------
    # ↑ Método de ayuda para debug si flavour sale muy frecuentemente en 0.

    def diagnose_parton_status(self, n_events_diag=5):
        # ↑ Inspecciona status de quarks/gluones en eventos Pythia para ajustar matching.
        """
        Útil si la columna flavour sale muy llena de ceros.
        """
        # ↑ Te ayuda a validar si RELEVANT_STATUS_ABS está bien para tu muestra/proceso.

        if not self.lhe_file:
            # ↑ Requiere que ya exista un LHE cargado.
            raise ValueError("Primero define self.lhe_file (o corre el workflow hasta cargar el LHE).")

        print("\nDIAGNÓSTICO DE STATUS DE PARTONES")
        # ↑ Encabezado del diagnóstico.
        print("-" * 50)
        # ↑ Separador.

        self._decompress_lhe_if_needed()
        # ↑ Se asegura de trabajar con .lhe descomprimido.

        pythia = pythia8.Pythia()
        # ↑ Crea nueva instancia separada de Pythia para el diagnóstico.
        pythia.readString("Beams:frameType = 4")
        # ↑ Entrada desde LHE.
        pythia.readString(f"Beams:LHEF = {self.lhe_file}")
        # ↑ Ruta al LHE.
        pythia.readString("HadronLevel:Hadronize = on")
        # ↑ Hadronización activada (para conservar flujo usual de evento).
        pythia.readString("Print:quiet = on")
        # ↑ Menos verbosidad.
        if not pythia.init():
            # ↑ Si falla init, no se puede hacer el diagnóstico.
            raise RuntimeError("No se pudo inicializar Pythia para diagnóstico.")

        status_counts = {}
        # ↑ Diccionario status -> conteo.

        for _ in range(n_events_diag):
            # ↑ Recorre unos pocos eventos (configurable) para inspección rápida.
            if not pythia.next():
                # ↑ Si se acaban/fallan los eventos, se corta.
                break
            for i in range(pythia.event.size()):
                # ↑ Recorre partículas del evento.
                p = pythia.event[i]
                # ↑ Accede a la partícula i.
                if abs(p.id()) in QUARK_GLUON_IDS_ABS:
                    # ↑ Solo interesa quarks y gluones.
                    s = int(p.status())
                    # ↑ Status con signo (aquí se reporta tal cual para ver todo).
                    status_counts[s] = status_counts.get(s, 0) + 1
                    # ↑ Acumula conteo por status.

        print("  Status encontrados (quarks/gluón):")
        # ↑ Encabezado de resultados.
        for s, c in sorted(status_counts.items()):
            # ↑ Muestra statuses ordenados numéricamente.
            bar = "█" * min(30, c)
            # ↑ Barrita visual simple (truncada) para intuir magnitud.
            print(f"    status {s:+4d}: {c:5d}  {bar}")
            # ↑ Imprime status, conteo y barra.

        print("\n  Recuerda: el matching usa abs(status) en:")
        # ↑ Recordatorio para interpretar la tabla (se usa valor absoluto).
        print(f"    {sorted(RELEVANT_STATUS_ABS)}")
        # ↑ Lista de statuses que actualmente considera el matching.

    # --------------------------
    # Flujo principal
    # --------------------------
    # ↑ Método de alto nivel que ejecuta todo el workflow en orden.

    def run(self):
        # ↑ Orquestador principal del script.
        self.print_header()
        # ↑ Paso visual: imprime cabecera.
        self.run_madgraph_interactive()
        # ↑ Paso 1: abre MG5 y localiza LHE.

        if not self.configure_analysis():
            # ↑ Paso 2: pide config; si el usuario cancela...
            print("Análisis cancelado.")
            # ↑ ...avisa y termina el flujo.
            return

        all_datasets, n_ev = self.process_with_pythia_fastjet()
        # ↑ Paso 3: corre Pythia+FastJet y arma datasets.
        run_dir, saved = self.save_datasets(all_datasets, n_ev)
        # ↑ Paso 4: guarda todo en disco.

        print("\n" + "=" * 80)
        # ↑ Línea decorativa de cierre.
        print("  WORKFLOW COMPLETADO")
        # ↑ Mensaje principal de éxito.
        print("=" * 80)
        # ↑ Línea decorativa.
        print(f"  Proceso   : {self.process_name}")
        # ↑ Nombre del proceso.
        print(f"  Eventos   : {n_ev} (aceptados)")
        # ↑ Número de eventos aceptados.
        print(f"  pT min    : {self.jet_pt_min} GeV")
        # ↑ Corte de pT usado.
        print(f"  Hard proxy: {self.min_hard_parton_pt} GeV (0=off)")
        # ↑ Umbral de dureza proxy usado.
        print(f"  Carpeta   : {run_dir}")
        # ↑ Carpeta final con todos los resultados.
        print()
        # ↑ Línea en blanco.

        for cfg_key, payload in all_datasets.items():
            # ↑ Resumen por configuración.
            arr = payload["data"]
            # ↑ Dataset de esa config.
            print(f"  {cfg_key:25s} -> {arr.shape[0]:6d} jets")
            # ↑ Muestra cantidad de jets.

        print("\n  Archivos .npy:")
        # ↑ Encabezado lista de arrays guardados.
        for path in saved:
            # ↑ Recorre rutas guardadas.
            print(f"    {path}")
            # ↑ Imprime ruta de cada .npy.

# Punto de entrada del script
# ↑ Este bloque se ejecuta solo si el archivo se corre directamente (no si se importa).
if __name__ == "__main__":
    # ↑ Condición estándar de Python para "main".
    workflow = HEPWorkflow()
    # ↑ Crea instancia del workflow con configuración por defecto.
    try:
        workflow.run()
        # ↑ Ejecuta todo el flujo.
    except KeyboardInterrupt:
        # ↑ Manejo limpio si el usuario presiona Ctrl+C.
        print("\n\nWorkflow interrumpido por el usuario.")
    except Exception as e:
        # ↑ Captura cualquier error no previsto para imprimir mensaje y traceback.
        print(f"\nError: {e}")
        import traceback
        # ↑ Import local de traceback solo si hace falta reportar error detallado.
        traceback.print_exc()
        # ↑ Imprime traceback completo para debug.