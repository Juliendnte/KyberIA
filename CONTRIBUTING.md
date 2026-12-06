# Travailler à plusieurs

## Découpage

Chaque domaine vit dans son dossier, ce qui limite les conflits :

| Domaine | Dossiers |
|---|---|
| Prétraitement / données | `src/kyberia/preprocessing/`, `configs/pipelines/`, `scripts/` |
| YOLO | `src/kyberia/models/yolo/`, `configs/experiments/yolo_*.yaml` |
| TrackNet | `src/kyberia/models/tracknet/`, `configs/experiments/tracknet_*.yaml` |
| Inférence / sorties | `src/kyberia/inference/` |
| Socle commun | `src/kyberia/core/`, `pipelines/base.py`, `models/base.py`, `training/` |

Le **socle commun** est le contrat entre tout le monde : toute modification de `core/types.py`,
des classes de base ou des schémas de config passe par une PR relue par au moins une autre
personne. (Optionnel : un fichier `.github/CODEOWNERS` pour l'imposer.)

## Workflow git

- `main` est toujours fonctionnel. On ne pousse pas directement dessus.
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
- Recommandé : [DVC](https://dvc.org) avec un remote partagé (S3, GDrive, NAS) pour versionner
  `data/` et les poids de référence, ou un dossier partagé avec une convention de nommage claire.

## Notebooks

Pour explorer et visualiser uniquement. Dès qu'une fonction sert deux fois, elle va dans `src/`.
Nommage : `NN_initiales_sujet.ipynb` (ex. `03_jd_analyse_heatmaps.ipynb`).

## Qualité

```bash
uv run ruff check --fix . && uv run ruff format .
uv run pytest
```
