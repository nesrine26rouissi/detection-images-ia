"""Fonctions utilitaires partagées."""
import json
from pathlib import Path

import pyarrow.parquet as pq

from config import GENERATOR_NAMES, RAW_DIR


def parquet_files(split: str):
    """Liste triée des fichiers parquet d'une partie ('train' ou 'validation')."""
    files = sorted((RAW_DIR / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise SystemExit(
            f"Aucun fichier '{split}-*.parquet' dans {RAW_DIR / 'data'}.\n"
            "Lancez d'abord : python src/download_data.py"
        )
    return files


def generator_names(parquet_path: Path):
    """Noms des générateurs : lus dans les métadonnées Hugging Face si présentes."""
    try:
        meta = pq.ParquetFile(parquet_path).schema_arrow.metadata or {}
        info = json.loads(meta[b"huggingface"].decode("utf-8"))
        names = info["info"]["features"]["generator"]["names"]
        if names:
            return list(names)
    except Exception:
        pass
    return list(GENERATOR_NAMES)
