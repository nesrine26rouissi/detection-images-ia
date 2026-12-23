# Détection d'images générées par IA : généralisation et robustesse

Mini-projet Deep Learning Avancé (E5e-S09), ESEO 2026-2027.
Groupe : Ghada AZOUZ, Nesrine ROUISSI. Domaine : Vision.

**Question.** Un détecteur « image réelle / générée par IA » entraîné sur un générateur
fonctionne-t-il sur des générateurs jamais vus, et après compression JPEG ?

## Données

Jeu **Tiny-GenImage** (Hugging Face : `TheKernel01/Tiny-GenImage`), version réduite de GenImage.
- 35 000 images (28 000 en `train`, 7 000 en `validation`), environ 8,4 Go, format parquet.
- Colonnes : `image`, `label` (0 = réel, 1 = générée), `generator` (Real, ADM, BigGAN, GLIDE,
  Midjourney, SD15, VQDM, Wukong ; SD14 figure dans la fiche mais n'a aucune image).
- Licence CC-BY-NC-SA-4.0 (usage non commercial : correct pour un projet de cours, à citer dans le rapport).
- Attention : dans GenImage, les images réelles sont des JPEG et les générées souvent des PNG.
  `src/inspect_data.py` mesure ce biais ; il faudra uniformiser (même taille, même compression)
  avant l'entraînement.

## Installation et import des données (Windows)

Méthode simple : double-cliquer sur **`setup_et_telecharger.bat`**. Il crée l'environnement
`.venv`, installe les paquets, télécharge les données, les décrit et prépare les découpages.
Pour tester d'abord avec un seul fichier par partie : ouvrir un terminal dans ce dossier et lancer
`setup_et_telecharger.bat --quick`.

Méthode manuelle :
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-data.txt
python src/download_data.py          # ou --quick pour tester
python src/inspect_data.py           # effectifs, formats, planche d'exemples -> results/
python src/make_splits.py            # protocole -> data/processed/splits.csv
```
Pour les modèles et la démo : `pip install -r requirements.txt` (extraction de caractéristiques
plus rapide sur GPU, par exemple Google Colab).

## Protocole d'évaluation (aucune image dans deux jeux, les 35 000 images sont utilisées)

| Rôle | Contenu | Images |
|---|---|---|
| `train` | partie `train` du jeu : images réelles + SD15 (80 %) | 12 800 (11 200 réelles + 1 600 SD15) |
| `val` | mêmes sources (20 %), pour les réglages (coefficient C, seuil, époques) | 3 200 (2 800 + 400) |
| `test` | partie `validation` du jeu (tous les générateurs) **et** images des 6 autres générateurs de la partie `train` (jamais vus, jamais utilisés pour les réglages) | 19 000 (3 500 réelles, 500 SD15, 2 500 par générateur inconnu) |

Les classes ne sont pas équilibrées par suppression d'images : classes pondérées à l'entraînement,
AUC et accuracy équilibrée à l'évaluation. Le fichier de découpage est `data/processed/splits_toutes_donnees.csv`
(`python src/make_splits.py`). Il sert aux notebooks 01 et 03.
Les générateurs d'entraînement se changent dans `src/config.py` (`TRAIN_GENERATORS`).
Les réglages (seuils, hyperparamètres) se font sur `val`, jamais sur `test`.

## Arborescence

```
src/            code (config, téléchargement, inspection, découpages, démo)
data/raw/       données téléchargées (non versionnées)
data/processed/ splits.csv, caractéristiques extraites
notebooks/      notebooks d'expériences
results/        tableaux, figures et têtes entraînées (générés par les notebooks, non versionnés)
```

## Démonstration (Gradio)

```
.venv\Scripts\activate
pip install -r requirements.txt
python src/make_demo_examples.py      # une fois : 18 images du jeu de test -> demo_examples/
python src/demo_app.py                # interface sur http://127.0.0.1:7860
python src/demo_app.py --test demo_examples\ADM_1.png   # test sans interface
```
La démo charge `results/heads_dino_clip.joblib` (créé par le notebook 01) et DINOv2 (téléchargé au
premier lancement, internet nécessaire une fois). Elle affiche le verdict (réelle / générée), le score et une
carte d'attention (jeton CLS vers les patchs, dernière couche). Le détecteur n'est entraîné que sur SD15 :
les erreurs sur ADM, BigGAN et VQDM sont normales et font partie de la démonstration.
