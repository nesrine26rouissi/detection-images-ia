"""Crée le ZIP de dépôt Moodle : code + rapport PDF + support PDF (sans les données).

Avant de lancer : placer le rapport dans report/ et le support dans slides/ (fichiers .pdf).
    python src/make_submission_zip.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "depot_final_AZOUZ_ROUISSI.zip"
EXCLUDE_DIRS = {".venv", "__pycache__", ".git", "raw", "processed", "features", "parts", "voir_images", "_to_delete",
                "archive_v1_8000_images", "archive_v2_35000_images"}
EXCLUDE_NAMES = {"guide_comprehension_projet.pdf", "02_matrice_generalisation_colab.ipynb", "matrice_auc.png"}   # notebook 02 retiré du livrable


def main():
    pdfs = list((ROOT / "report").glob("*.pdf")) + list((ROOT / "slides").glob("*.pdf"))
    if len(pdfs) < 2:
        print("Attention : il faut un PDF dans report/ et un PDF dans slides/.")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_dir() or p == OUT or EXCLUDE_DIRS & set(rel.parts) or p.suffix in {".zip", ".pt", ".tgz"} or p.name in EXCLUDE_NAMES:
                continue
            z.write(p, rel.as_posix())
    print(f"Créé : {OUT} ({OUT.stat().st_size / 1e6:.1f} Mo)")
    with zipfile.ZipFile(OUT) as z:
        for n in z.namelist():
            print("  ", n)


if __name__ == "__main__":
    main()
