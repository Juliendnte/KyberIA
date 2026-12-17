# Travailler à plusieurs

## Découpage

Chaque domaine vit dans son dossier, ce qui limite les conflits :

| Domaine | Dossiers |
|---|---|
| Prétraitement / données | `src/kyberia/preprocessing/`, `configs/pipelines/`, `scripts/` |
| YOLO | `src/kyberia/models/yolo/`, `configs/experiments/yolo_*.yaml` |
| TrackNet | `src/kyberia/models/tracknet/`, `configs/experiments/tracknet_*.yaml` |
| Inférence / sorties | `src/kyberia/inference/` |
| Analyse de match | `src/kyberia/analysis/`, `configs/analysis/` |
| Évaluation | `src/kyberia/evaluation/` |
| Hugging Face / Garage | `src/kyberia/hub/`, `src/kyberia/storage.py`, `deploy/`, `configs/hub.yaml` |
| Socle commun | `src/kyberia/core/`, `pipelines/base.py`, `models/base.py`, `analysis/base.py`, `analysis/match.py`, `training/` |

Le **socle commun** est le contrat entre tout le monde : toute modification de `core/types.py`,
des classes de base ou des schémas de config passe par une PR relue par au moins une autre
personne. (Optionnel : un fichier `.github/CODEOWNERS` pour l'imposer.)

## Workflow git

- `main` est toujours fonctionnel. On ne pousse pas directement dessus.
- `dev` intègre le travail en cours ; il est fusionné dans `main` par PR une fois relu.
- Une branche par sujet : `feat/tracknet-interpolation`, `fix/video-source-fps`, `exp/yolo11s-augm`.
- PR petites et ciblées ; `uv run pytest` et `pre-commit` doivent passer.
- Messages de commit à l'impératif : `Ajoute le filtre de flou`, `Corrige le padding TrackNet`.

## Expériences

- Une nouvelle expérience = un nouveau YAML dans `configs/experiments/` (hériter de `_base.yaml`),
  jamais une modification du code pour « tester une valeur ».
- Les essais rapides passent par `-s` : `kyberia train ... -s train.lr=3e-4`.
  La config résolue est sauvegardée dans le dossier du run.
- Committer avant un entraînement long : le run enregistre le commit (`-dirty` sinon).
- Partager les résultats en indiquant le chemin du run et la config.

## Données et poids

- **Jamais dans git** (`.gitignore` et pre-commit bloquent les gros fichiers).
- Données (vidéos, annotations, résultats) : Garage, voir [docs/storage.md](docs/storage.md).
  **Jamais sur Hugging Face.**
- Poids : Hugging Face, voir [docs/huggingface.md](docs/huggingface.md). Dans les configs,
  toujours `hf://<alias>/...` ; en production, toujours figé par tag (`@v1.0`).
- Secrets : `.env` (modèle : `.env.example`), jamais commité.
- Jobs GPU : les crédits sont partagés. Tester sur un extrait avant un match entier,
  et toujours garder un `--timeout`.

## Notebooks

Pour explorer et visualiser uniquement. Dès qu'une fonction sert deux fois, elle va dans `src/`.
Nommage : `NN_initiales_sujet.ipynb` (ex. `03_jd_analyse_heatmaps.ipynb`).

## État du projet

[docs/etat-du-projet.md](docs/etat-du-projet.md) dit ce qui marche, ce qui bloque et la suite.
Le mettre à jour dans la même PR que le changement qui le rend faux.

## Qualité

```bash
uv run ruff check --fix . && uv run ruff format .
uv run pytest
```
