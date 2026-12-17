# KyberIA

Analyse vidéo post-match de volley-ball : à partir d'une vidéo filmée derrière une équipe,
produire ses statistiques **par poste** (zones 1 à 6, complexes K0–K5), jamais par joueur.

```
vidéo ─► inférence (YOLO joueurs + suivi, TrackNet ballon, YOLO gestes) ─► predictions.csv
      ─► analyse (JEU / NON_JEU, trajectoire, contacts, actions, complexes) ─► stats par poste
```

## Installation

```bash
uv sync --all-extras                # tout : modèles (torch, yolo), Hugging Face, Garage
uv run pre-commit install           # hooks (ruff, notebooks, gros fichiers)
cp .env.example .env                # puis remplir (tokens HF, accès Garage)
```

Extras : `torch`, `yolo` (modèles), `hub` (Hugging Face), `storage` (Garage). Le cœur
(configs, pipelines, analyse) n'en a besoin d'aucun.

> **Piège** : `uv sync --extra torch` **désinstalle** les extras non cités (hub, storage…).
> Toujours lister tous ceux qu'on veut, ou utiliser `--all-extras`.

## Utilisation

```bash
# Un match de bout en bout (description : configs/matches/example.yaml)
uv run kyberia match data/matches/m1/match.yaml
uv run kyberia match data/matches/m1/match.yaml --skip-inference   # réanalyser seulement
uv run kyberia restats outputs/m1/analysis                         # après correction de actions.csv
uv run kyberia job run -- match s3://kyberia-matches/m1/match.yaml # sur GPU Hugging Face

# Briques séparées
uv run kyberia pipeline configs/pipelines/extract_frames.yaml -v video=data/raw/m1.mp4
uv run kyberia pipeline configs/pipelines/infer_video_preview.yaml -v video=data/raw/m1.mp4
uv run kyberia analyze outputs/m1/predictions.csv outputs/m1/analysis
uv run kyberia train configs/experiments/yolo_gestures.yaml -s train.epochs=5
uv run kyberia hub push-run runs/yolo_gestures/latest              # publier des poids
uv run kyberia datavolley match.dvw outputs/m1/datavolley          # référence DataVolley -> CSV
uv run kyberia eval-rallies outputs/m1/analysis match.dvw          # échanges détectés vs DataVolley
uv run kyberia storage put data/raw/m1.mp4 s3://kyberia-raw/m1.mp4 # envoyer sur Garage

uv run kyberia list                                                # composants disponibles
uv run pytest
```

- `-s cle.sous_cle=valeur` surcharge une valeur de config sans modifier le fichier.
- `-v nom=valeur` remplit une variable `${nom}` de la config.

## Structure

```
configs/
  experiments/        une config = une expérience d'entraînement (héritage via _base_)
  pipelines/          une config = un pipeline de frames (prétraitement ou inférence)
  analysis/           une config = une chaîne d'analyse de match (seuils commentés)
  datasets/           datasets au format Ultralytics
  matches/            modèle de description d'un match (les vraies vivent avec les données)
  hub.yaml            dépôts Hugging Face et réglages des jobs GPU
data/                 raw/ → interim/ → processed/, cache/   (hors git, source : Garage)
runs/                 sorties d'entraînement : runs/<expérience>/<date>/ + latest (hors git)
outputs/              sorties d'inférence et d'analyse (hors git)
deploy/               Garage (stockage S3 auto-hébergé) en docker compose
docs/                 état du projet, architecture, Hugging Face, stockage, app web
scripts/              scripts ponctuels : conversion d'annotations et de TrackNet Keras,
                      entraînement JEU / NON_JEU, vidéo de revue d'une analyse
src/kyberia/
  core/               registres, types partagés (Frame, Prediction…), schémas de config
  pipelines/          moteur de frames : Source → Step → Step → …
  preprocessing/      sources vidéo / images, transformations, filtres, export CSV
  inference/          étape `infer` (applique un modèle) + visualisation
  models/             interface VisionModel ; yolo/, tracknet/ (dont tracknet_keras)
  training/           lancement d'expérience + boucle PyTorch générique
  analysis/           analyse de match : terrain, phases de jeu, contacts, actions, stats
  evaluation/         métriques (F1 à tolérance, ballon, trajectoire), DataVolley, échanges
  hub/                poids sur le Hub (hf://…), publication, HF Jobs
  storage.py          fichiers locaux ou Garage (s3://…)
  workflows/          `kyberia match` : inférence + analyse + stockage
  cli.py              commandes `kyberia …`
tests/
```

## Documentation

- [docs/etat-du-projet.md](docs/etat-du-projet.md) : ce qui marche, ce qui bloque, la suite
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) : principes, flux de données, comment étendre
- [docs/huggingface.md](docs/huggingface.md) : poids, jobs GPU, coûts
- [docs/storage.md](docs/storage.md) : Garage, buckets, accès depuis les jobs
- [docs/web.md](docs/web.md) : app web (envoi de la vidéo, calibration, revue)
- [CONTRIBUTING.md](CONTRIBUTING.md) : travail en équipe
