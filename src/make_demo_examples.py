"""Exporte quelques images du jeu de TEST dans demo_examples/ pour la démo (nom = générateur).
Sans torch : seulement pandas, pyarrow, pillow.  Usage : python src/make_demo_examples.py
"""
import io
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from config import PROC_DIR, RAW_DIR, ROOT, SEED

N_PER_GEN = 2
OUT = ROOT / "demo_examples"
OUT.mkdir(exist_ok=True)
sp = pd.read_csv(PROC_DIR / "splits.csv")
te = sp[sp.role == "test"]
chosen = []
for g, d in te.groupby("generator_name"):
    n = 4 if g == "Real" else N_PER_GEN
    chosen.append(d.sample(n, random_state=SEED))
chosen = pd.concat(chosen).reset_index(drop=True)
count = {}
for fname, grp in chosen.groupby("file"):
    t = pq.read_table(RAW_DIR / "data" / fname, columns=["image"]).take(pa.array(grp["row"].tolist()))
    for (_, r), rec in zip(grp.iterrows(), t.column("image").to_pylist()):
        k = count[r.generator_name] = count.get(r.generator_name, 0) + 1
        Image.open(io.BytesIO(rec["bytes"])).convert("RGB").save(OUT / f"{r.generator_name}_{k}.png")
print(len(list(OUT.glob('*.png'))), "images écrites dans", OUT)
