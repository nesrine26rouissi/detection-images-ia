"""Télécharge le jeu Tiny-GenImage (Hugging Face) dans data/raw/tiny-genimage.

Usage :
    python src/download_data.py            # jeu complet (~8,4 Go)
    python src/download_data.py --quick    # un seul fichier par partie, pour tester
"""
import argparse
import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from config import HF_REPO, RAW_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="un seul fichier parquet par partie")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Dépôt : {HF_REPO}\nDestination : {RAW_DIR}")

    if args.quick:
        files = HfApi().list_repo_files(HF_REPO, repo_type="dataset")
        parquets = sorted(f for f in files if f.startswith("data/") and f.endswith(".parquet"))
        chosen = []
        for part in ("train", "validation"):
            first = next((f for f in parquets if f.split("/")[-1].startswith(part)), None)
            if first:
                chosen.append(first)
        for f in chosen:
            print("Téléchargement :", f)
            hf_hub_download(HF_REPO, f, repo_type="dataset", local_dir=RAW_DIR)
    else:
        snapshot_download(
            HF_REPO,
            repo_type="dataset",
            local_dir=RAW_DIR,
            allow_patterns=["README.md", "data/*"],
            max_workers=4,
        )

    n = list((RAW_DIR / "data").glob("*.parquet"))
    size = sum(p.stat().st_size for p in n) / 1e9
    print(f"\nTerminé : {len(n)} fichier(s) parquet, {size:.2f} Go.")
    print("Étape suivante : python src/inspect_data.py")


if __name__ == "__main__":
    main()
