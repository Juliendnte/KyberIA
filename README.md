# KyberIA

Fine-tuning de modèles de vision (YOLO, TrackNet) et pipelines de prétraitement vidéo/image.

## Installation

```bash
uv sync                                  # cœur léger (pipelines, configs)
uv sync --extra torch --extra yolo       # + PyTorch et Ultralytics pour entraîner / inférer
uv run pre-commit install                # hooks (ruff, notebooks, gros fichiers)
```

## Utilisation

```bash
uv run kyberia list                                                   # composants disponibles
uv run kyberia pipeline configs/pipelines/extract_frames.yaml \
    -s source.params.path=data/raw/match1.mp4                         # prétraitement
uv run kyberia train configs/experiments/yolo_players.yaml -s train.epochs=5
uv run kyberia train configs/experiments/tracknet_ball.yaml
uv run kyberia pipeline configs/pipelines/infer_video.yaml            # inférence
uv run pytest                                                         # tests
```

`-s cle.sous_cle=valeur` surcharge n'importe quelle valeur de la config sans modifier le fichier.

## Structure

```
configs/
  experiments/        une config YAML = une expérience d'entraînement (héritage via _base_)
  pipelines/          une config YAML = un pipeline (prétraitement ou inférence)
  datasets/           descriptions de datasets (format Ultralytics pour YOLO)
data/                 raw/ → interim/ → processed/   (hors git)
runs/                 sorties d'entraînement : runs/<expérience>/<date>/ + lien latest (hors git)
notebooks/            exploration uniquement, le code réutilisable va dans src/
scripts/              scripts ponctuels (conversion d'annotations, téléchargements…)
src/kyberia/
  core/               registre, types partagés (Frame, Prediction…), schémas de config
  pipelines/          moteur : Source → Step → Step → …
  preprocessing/      sources (vidéo, images), transformations, filtres, écriture disque
  inference/          étape `infer` (applique un modèle) + visualisation
  models/
    base.py           interface VisionModel (train / predict)
    yolo/             wrapper Ultralytics
    tracknet/         réseau, dataset, wrapper
  training/           lancement d'expérience + boucle PyTorch générique
  cli.py              commandes `kyberia ...`
tests/
```

Voir [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) pour les principes et
[CONTRIBUTING.md](CONTRIBUTING.md) pour le travail en équipe.
