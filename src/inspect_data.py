"""Décrit le jeu de données : effectifs, formats et tailles d'images, planche d'exemples.

Résultats : results/data_summary.csv, results/format_stats.csv, results/sample_grid.png
Le contrôle du format (JPEG ou PNG) sert à repérer un biais connu des jeux de ce type :
un détecteur peut apprendre le format du fichier plutôt que le contenu.
"""
import io
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from common import generator_names, parquet_files
from config import RESULTS_DIR, SEED

SAMPLES_PER_GENERATOR = 60  # images décodées par générateur pour les statistiques


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    rows, fmt_rows, examples = [], [], {}
    seen = defaultdict(int)
    for part in ("train", "validation"):
        files = parquet_files(part)
        names = generator_names(files[0])
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=256, columns=["image", "label", "generator"]):
                df = batch.to_pandas()
                df["gen_name"] = df["generator"].map(lambda i: names[i])
                df["part"] = part
                rows.append(df[["part", "label", "generator", "gen_name"]])
                for _, r in df.iterrows():
                    g = r["gen_name"]
                    if seen[(part, g)] >= SAMPLES_PER_GENERATOR:
                        continue
                    seen[(part, g)] += 1
                    data = r["image"]["bytes"]
                    im = Image.open(io.BytesIO(data))
                    fmt_rows.append({"part": part, "generator": g, "format": im.format,
                                     "width": im.width, "height": im.height, "bytes": len(data)})
                    examples.setdefault(g, im.convert("RGB").copy())

    meta = pd.concat(rows, ignore_index=True)
    summary = meta.groupby(["part", "gen_name", "label"]).size().rename("n_images").reset_index()
    summary.to_csv(RESULTS_DIR / "data_summary.csv", index=False)
    print("\n== Effectifs (partie, générateur, label 0=réel 1=fake) ==")
    print(summary.to_string(index=False))
    print("\nTotal :", len(meta), "images")

    fmt = pd.DataFrame(fmt_rows)
    stats = fmt.groupby("generator").agg(
        formats=("format", lambda s: ", ".join(sorted(set(s)))),
        largeur_mediane=("width", "median"),
        hauteur_mediane=("height", "median"),
        octets_medians=("bytes", "median"),
    ).reset_index()
    stats.to_csv(RESULTS_DIR / "format_stats.csv", index=False)
    print("\n== Format et taille des images (échantillon) ==")
    print(stats.to_string(index=False))

    gens = list(examples)
    cols = 5
    nrows = (len(gens) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3 * cols, 3 * nrows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, g in zip(axes.ravel(), gens):
        ax.imshow(examples[g])
        ax.set_title(g)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sample_grid.png", dpi=110)
    print("\nEnregistré dans results/ : data_summary.csv, format_stats.csv, sample_grid.png")


if __name__ == "__main__":
    main()
