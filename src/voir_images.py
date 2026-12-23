"""Sort quelques images d'un fichier parquet vers un dossier, pour les voir dans l'Explorateur.

Usage (depuis la racine du projet) :
    python src/voir_images.py                                   # 12 images du premier fichier train
    python src/voir_images.py train-00003-of-00014.parquet 30   # 30 images d'un fichier précis
Les images sont écrites dans voir_images/ ; le nom indique le générateur (Real_..., ADM_...).
"""
import io
import sys

import pyarrow.parquet as pq
from PIL import Image

from config import RAW_DIR, ROOT, GENERATOR_NAMES

fichier = sys.argv[1] if len(sys.argv) > 1 else "train-00000-of-00014.parquet"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
sortie = ROOT / "voir_images"
sortie.mkdir(exist_ok=True)

t = pq.read_table(RAW_DIR / "data" / fichier)
print(t.num_rows, "images dans", fichier, "- colonnes :", t.column_names)
labels = t.column("label").to_pylist()
gens = t.column("generator").to_pylist()
images = t.column("image").slice(0, n).to_pylist()
for i, rec in enumerate(images):
    nom = GENERATOR_NAMES[gens[i]] if isinstance(gens[i], int) and gens[i] < len(GENERATOR_NAMES) else str(gens[i])
    im = Image.open(io.BytesIO(rec["bytes"]))
    im.convert("RGB").save(sortie / f"{i:03d}_{nom}_label{labels[i]}_{im.size[0]}x{im.size[1]}.png")
print(n, "images écrites dans", sortie)
