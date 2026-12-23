"""Construit le protocole de généralisation et l'enregistre dans data/processed/splits_toutes_donnees.csv.

Règles (aucune image dans deux jeux, TOUTES les images du jeu sont utilisées) :
  - partie 'train' du jeu -> images réelles + générateurs de TRAIN_GENERATORS,
    séparées en 'train' et 'val' (VAL_FRACTION, 80 % / 20 %) ;
  - les images des autres générateurs de cette partie (jamais vus à l'entraînement ni
    aux réglages) vont dans 'test' ;
  - partie 'validation' du jeu -> 'test' : images réelles + TOUS les générateurs.
Le test contient donc, pour chaque générateur inconnu, ses images des deux parties du jeu.
Les classes ne sont plus équilibrées par suppression d'images : le déséquilibre est géré par
la pondération des classes et par l'accuracy équilibrée.
Chaque ligne indique le fichier parquet et la ligne où retrouver l'image.
"""
import pandas as pd
import pyarrow.parquet as pq

from common import generator_names, parquet_files
from config import PROC_DIR, SEED, TRAIN_GENERATORS, VAL_FRACTION


def index_part(part):
    out = []
    for f in parquet_files(part):
        names = generator_names(f)
        t = pq.read_table(f, columns=["label", "generator"]).to_pandas()
        t["generator_name"] = t["generator"].map(lambda i: names[i])
        t["hf_part"] = part
        t["file"] = f.name
        t["row"] = range(len(t))
        out.append(t)
    return pd.concat(out, ignore_index=True)


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    tr, va = index_part("train"), index_part("validation")

    allowed = ["Real"] + list(TRAIN_GENERATORS)
    unknown = set(allowed) - set(tr["generator_name"])
    if unknown:
        raise SystemExit(f"Générateur(s) inconnu(s) : {unknown}. Disponibles : {sorted(set(tr['generator_name']))}")

    tr["role"] = "test"   # générateurs inconnus de la partie train : réservés au test
    mask = tr["generator_name"].isin(allowed)
    sub = tr[mask].groupby("generator_name", group_keys=False).sample(frac=VAL_FRACTION, random_state=SEED)
    tr.loc[mask, "role"] = "train"
    tr.loc[sub.index, "role"] = "val"
    va["role"] = "test"

    splits = pd.concat([tr, va], ignore_index=True)
    splits["seen_generator"] = splits["generator_name"].isin(allowed)
    splits.to_csv(PROC_DIR / "splits_toutes_donnees.csv", index=False)

    print("Générateurs vus à l'entraînement :", TRAIN_GENERATORS)
    print(splits.groupby(["role", "generator_name"]).size().unstack(fill_value=0).T.to_string())
    print("\nEnregistré : data/processed/splits_toutes_donnees.csv")


if __name__ == "__main__":
    main()
