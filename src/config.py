"""Configuration commune du projet (chemins, protocole d'évaluation)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "tiny-genimage"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

HF_REPO = "TheKernel01/Tiny-GenImage"
SEED = 42

# Correspondance de la colonne `generator` (d'après la fiche du jeu de données).
# Elle est vérifiée automatiquement contre les métadonnées du fichier parquet.
GENERATOR_NAMES = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]

# --- Protocole de généralisation (à modifier ici, nulle part ailleurs) ---
# Générateurs vus à l'entraînement (SD14 est listé par la fiche du jeu mais n'a aucune image ; les 7 disponibles : ADM, BigGAN, GLIDE, Midjourney, SD15, VQDM, Wukong).
TRAIN_GENERATORS = ["SD15"]
# Part de validation prélevée dans la partie "train" du jeu (réglages, seuils).
VAL_FRACTION = 0.2
