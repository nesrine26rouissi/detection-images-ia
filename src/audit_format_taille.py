"""Contrôle du format et de la taille des images (remarque du relecteur : le détecteur
pourrait apprendre le format ou la taille plutôt que le contenu).

Reproduit exactement les images du protocole version 1 (8 000 images, graine 42), puis mesure :
  1. par source : format, taille en pixels, poids du fichier, facteur de rééchantillonnage vers 224 ;
  2. un « test du raccourci » : un classifieur qui n'utilise QUE le format, la taille ou le poids
     du fichier (jamais le contenu), entraîné comme nos modèles sur SD15 contre réelles, puis évalué
     par générateur (500 contre 500) ; une AUC élevée = un indice exploitable sans regarder l'image.
     Trois indices : fichier d'origine (format) ; fichier d'origine (taille et poids) ;
     poids de l'image APRÈS notre prétraitement (recadrage, 224 x 224, JPEG 95).

Sorties : results/audit_format_resume.csv, results/audit_raccourci.csv, results/audit_format_images.csv
Lancement : python src/audit_format_taille.py   (données dans data/raw, durée : quelques minutes)
"""
import io
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageFile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import parquet_files
from config import PROC_DIR, RESULTS_DIR, SEED


def pick(df, n, seed=SEED):
    return df.sample(n=min(n, len(df)), random_state=seed)


def balanced(df):
    fake = df[df.generator_name != "Real"]
    real = pick(df[df.generator_name == "Real"], len(fake))
    return pd.concat([fake, real])


def protocole_v1():
    """Même sélection que le notebook 01 (cellule 6)."""
    s = pd.read_csv(PROC_DIR / "splits.csv")
    tr = balanced(s[s.role == "train"]).reset_index(drop=True)
    va = balanced(s[s.role == "val"]).reset_index(drop=True)
    te = s[s.role == "test"]
    te = pd.concat([pick(te[te.generator_name == "Real"], 500), te[te.generator_name != "Real"]]).reset_index(drop=True)
    tr["set"], va["set"], te["set"] = "train", "val", "test"
    return pd.concat([tr, va, te], ignore_index=True)


def apres_pretraitement(b):
    """Taille du fichier JPEG 95 en 224 x 224, comme dans le notebook (cellule 8).
    Renvoie 0 si l'image est illisible (5 PNG du jeu sont tronqués) : elle est alors exclue du contrôle."""
    for tolerant in (False, True):
        ImageFile.LOAD_TRUNCATED_IMAGES = tolerant
        try:
            im = Image.open(io.BytesIO(b)).convert("RGB")
            break
        except Exception:
            im = None
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    if im is None:
        return 0
    w, h = im.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    im = im.crop((l, t, l + s, t + s)).resize((224, 224), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return len(buf.getvalue())


def mesurer_poids(df, budget_s=140, cache=PROC_DIR / "audit_poids95_cache.csv"):
    """Poids JPEG 95 après prétraitement ; reprenable : les résultats sont gardés dans `cache`
    et le calcul s'arrête après `budget_s` secondes (relancer le script pour continuer)."""
    done = {}
    if cache.exists():
        c = pd.read_csv(cache)
        done = {(r.file, r.row): r.octets_95 for r in c.itertuples()}
    t0 = time.time()
    for fname in sorted(df.file.unique()):
        need = {int(r): None for r in df[df.file == fname].row if (fname, int(r)) not in done}
        if not need:
            continue
        if time.time() - t0 > budget_s:
            break
        part = "train" if fname.startswith("train") else "validation"
        path = next(p for p in parquet_files(part) if p.name == fname)
        row0 = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["image"]):
            col = batch.column("image").to_pylist()
            for k, rec in enumerate(col):
                if row0 + k in need:
                    done[(fname, row0 + k)] = apres_pretraitement(rec["bytes"])
            row0 += len(col)
        pd.DataFrame([(f, r, v) for (f, r), v in done.items()], columns=["file", "row", "octets_95"]).to_csv(cache, index=False)
        print(f"  {fname} ok ({time.time() - t0:.0f} s)", flush=True)
    keys = list(zip(df.file, df.row))
    manque = [k for k in keys if k not in done]
    if manque:
        print(f"Reste {len(manque)} images : relancer le script pour continuer.")
        sys.exit(0)
    return np.array([done[k] for k in keys], dtype=np.int64)


def auc_par_generateur(score_tr, y_tr, score_te, df_te):
    """Une seule famille d'indices -> régression logistique -> AUC par générateur (500 contre 500)."""
    sc = StandardScaler().fit(score_tr)
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(score_tr), y_tr)
    s = clf.decision_function(sc.transform(score_te))
    real = (df_te.generator_name == "Real").values
    res = {}
    for g in sorted(set(df_te.generator_name) - {"Real"}):
        m = real | (df_te.generator_name == g).values
        res[g] = roc_auc_score(df_te.label.values[m], s[m])
    return res


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    d = protocole_v1()
    meta = pd.read_csv(PROC_DIR / "audit_meta.csv")[["file", "row", "fmt", "w", "h", "nbytes"]]
    d = d.merge(meta, on=["file", "row"], how="left")
    print("Protocole v1 :", d.groupby("set").size().to_dict(), "| sans métadonnées :", int(d.fmt.isna().sum()))
    d["octets_95"] = mesurer_poids(d)
    illisibles = int((d.octets_95 == 0).sum())
    print("Images illisibles même en mode tolérant (exclues du contrôle) :", illisibles)
    d = d[d.octets_95 > 0].reset_index(drop=True)
    d["cote_min"] = d[["w", "h"]].min(axis=1)
    d["facteur_224"] = 224 / d.cote_min
    d.drop(columns=["md5"], errors="ignore").to_csv(RESULTS_DIR / "audit_format_images.csv", index=False)

    resume = d.groupby("generator_name").agg(
        n=("w", "size"), format=("fmt", lambda s: "/".join(sorted(set(s)))),
        largeur_med=("w", "median"), hauteur_med=("h", "median"),
        ko_fichier_med=("nbytes", lambda s: s.median() / 1024),
        facteur_224_med=("facteur_224", "median"),
        ko_apres_pretraitement_med=("octets_95", lambda s: s.median() / 1024),
    ).round(2).reset_index()
    resume.to_csv(RESULTS_DIR / "audit_format_resume.csv", index=False)
    print("\n", resume.to_string(index=False))

    tr, te = d[d.set == "train"].reset_index(drop=True), d[d.set == "test"].reset_index(drop=True)
    ytr = tr.label.values
    cues = {
        "format du fichier (JPEG ou PNG)": lambda x: (x.fmt == "JPEG").astype(float).values[:, None],
        "taille et poids du fichier d'origine": lambda x: np.c_[np.log(x.w), np.log(x.h), np.log(x.nbytes), np.log(x.nbytes / (x.w * x.h))],
        "poids après prétraitement (JPEG 95, 224 px)": lambda x: np.log(x.octets_95.values)[:, None],
    }
    rows = []
    for name, f in cues.items():
        res = auc_par_generateur(f(tr), ytr, f(te), te)
        rows.append({"indice": name, **res, "moyenne_inconnus": np.mean([v for g, v in res.items() if g != "SD15"])})
    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS_DIR / "audit_raccourci.csv", index=False)
    print("\nAUC d'un classifieur qui n'utilise que cet indice (0,5 = aucun indice exploitable)")
    print(out.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
