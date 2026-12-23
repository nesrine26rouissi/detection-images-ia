"""Démo : détecteur d'images générées par IA (DINOv2 figé + tête linéaire) avec carte d'attention.

Lancement (depuis la racine du projet, environnement activé) :
    python src/demo_app.py                 # ouvre l'interface Gradio sur http://127.0.0.1:7860
    python src/demo_app.py --test img.jpg  # test en ligne de commande, sans interface

Prérequis : results/heads_dino_clip.joblib (créé par le notebook 01), pip install -r requirements.txt.
Le prétraitement est le même que pour l'entraînement : recadrage carré, 224x224, JPEG qualité 95.
Le premier lancement télécharge DINOv2 (environ 350 Mo) depuis Hugging Face, il faut donc internet une fois.
"""
import argparse
import io
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

ROOT = Path(__file__).resolve().parent.parent
HEADS = ROOT / "results" / "heads_dino_clip.joblib"
EXAMPLES = ROOT / "demo_examples"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
GRID = 16  # 224 / 14 patchs par côté

warnings.filterwarnings("ignore", category=UserWarning)  # avertissement de version scikit-learn possible
scaler, clf, thr = joblib.load(HEADS)["dino"]
# attn_implementation="eager" est nécessaire pour récupérer les cartes d'attention
# Dossier local facultatif (variable DINO_DIR) si vous avez téléchargé le modèle à la main
model = AutoModel.from_pretrained(os.environ.get("DINO_DIR", "facebook/dinov2-base"), attn_implementation="eager").eval()


def preprocess(im: Image.Image) -> Image.Image:
    """Même chaîne que l'entraînement : carré central, 224x224 bicubique, recompression JPEG 95."""
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    im = im.crop((l, t, l + s, t + s)).resize((224, 224), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


@torch.no_grad()
def analyse(im: Image.Image):
    """Retourne (score, marge au seuil, carte d'attention 16x16 normalisée entre 0 et 1, image prétraitée)."""
    im224 = preprocess(im)
    x = torch.from_numpy(np.array(im224)).permute(2, 0, 1).float().div(255).unsqueeze(0)
    out = model(pixel_values=(x - MEAN) / STD, output_attentions=True)
    h = out.last_hidden_state
    feat = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).numpy()  # CLS + moyenne des patchs : 1536 valeurs
    score = float(clf.decision_function(scaler.transform(feat))[0])
    # attention du jeton CLS vers les patchs, dernière couche, moyennée sur les têtes
    att = out.attentions[-1][0, :, 0, 1:].mean(0).reshape(GRID, GRID).numpy()
    att = (att - att.min()) / (att.max() - att.min() + 1e-9)
    return score, score - thr, att, im224


def overlay(im224: Image.Image, att: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Superpose la carte d'attention (bleu = peu regardé, rouge = très regardé) à l'image."""
    heat = Image.fromarray((att * 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC)
    a = np.asarray(heat, dtype=np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4 * a - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * a - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * a - 1), 0, 1)
    rgb = (np.stack([r, g, b], -1) * 255).astype(np.float32)
    base = np.asarray(im224, dtype=np.float32)
    mix = (1 - alpha) * base + alpha * rgb
    return Image.fromarray(mix.clip(0, 255).astype(np.uint8)).resize((448, 448), Image.BICUBIC)


def verdict(margin: float) -> str:
    sens = "GÉNÉRÉE PAR IA" if margin > 0 else "RÉELLE"
    force = abs(margin)
    niveau = "très nette" if force > 3 else "nette" if force > 1 else "incertaine (proche du seuil)"
    return f"{sens} (décision {niveau})"


def predict(im):
    if im is None:
        return "Déposez une image.", None
    score, margin, att, im224 = analyse(im)
    text = (f"{verdict(margin)}\n"
            f"Score = {score:+.2f} ; seuil = {thr:+.2f} ; marge = {margin:+.2f} (positif : générée).\n"
            "Rappel : modèle entraîné uniquement sur SD15 ; peu fiable sur ADM, BigGAN, VQDM (AUC 0,57 à 0,75).")
    return text, overlay(im224, att)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", metavar="IMAGE", help="analyse une image sans lancer l'interface")
    ap.add_argument("--share", action="store_true", help="lien public Gradio temporaire (évitez pour la soutenance)")
    args = ap.parse_args()
    if args.test:
        score, margin, att, _ = analyse(Image.open(args.test))
        print(verdict(margin), f"| score={score:+.2f} seuil={thr:+.2f} | attention max en patch",
              np.unravel_index(att.argmax(), att.shape))
        return
    import gradio as gr
    examples = sorted(str(p) for p in EXAMPLES.glob("*.png")) if EXAMPLES.exists() else None
    with gr.Blocks(title="Détection d'images générées par IA") as demo:
        gr.Markdown("# Image réelle ou générée par IA ?\n"
                    "DINOv2 figé + tête linéaire, entraînée sur SD15 seulement. "
                    "À droite : où le modèle a « regardé » (attention du jeton CLS, dernière couche). "
                    "L'attention montre où le modèle regarde, pas pourquoi il décide.")
        with gr.Row():
            inp = gr.Image(type="pil", label="Image à analyser")
            out_img = gr.Image(label="Carte d'attention (rouge = très regardé)")
        out_txt = gr.Textbox(label="Verdict", lines=4)
        btn = gr.Button("Analyser", variant="primary")
        btn.click(predict, inp, [out_txt, out_img])
        inp.change(predict, inp, [out_txt, out_img])
        if examples:
            gr.Examples(examples=examples, inputs=inp, label="Exemples du jeu de test (nom = générateur)")
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
