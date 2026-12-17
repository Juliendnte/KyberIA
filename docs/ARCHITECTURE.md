# Architecture

## Principes

1. **Tout est un composant enregistré.** Modèles, sources et étapes s'enregistrent dans un
   registre (`core/registry.py`) sous un nom. Les configs YAML les appellent par ce nom.
   → Ajouter une fonctionnalité = ajouter un fichier, sans modifier le code des autres.
2. **La config décrit, le code exécute.** Une expérience ou un pipeline, c'est un fichier
   YAML validé par pydantic (`core/config.py`). Une clé mal orthographiée fait échouer le chargement
   au lieu d'être ignorée.
3. **Des contrats communs.** `Frame` et `Prediction` (`core/types.py`) sont les seuls types
   qui circulent entre modules. Un modèle ne connaît pas les pipelines et inversement.
4. **Flux plutôt que listes.** Les pipelines enchaînent des générateurs, donc une vidéo longue
   n'est jamais chargée entièrement en mémoire.
5. **Dépendances lourdes optionnelles.** torch et ultralytics sont importés à l'intérieur
   des composants. Quelqu'un qui ne travaille que sur le prétraitement n'a pas à les installer.
6. **Chaque run est traçable.** `runs/<nom>/<date>/` contient la config résolue, le commit git
   (`-dirty` si du code n'était pas commité), les poids et les métriques.
7. **Deux moteurs, deux granularités.** Les *pipelines* traitent des frames en flux (détection).
   L'*analyse* travaille sur des tableaux du match entier (post-match : une règle peut regarder
   le futur). La frontière entre les deux est un fichier : `predictions.csv`.
8. **Données et poids séparés.** Les données (vidéos, annotations, résultats) vivent sur Garage
   (`s3://…`), les poids sur Hugging Face (`hf://…`). Rien de lourd dans git, rien de
   sensible sur HF.

## Flux de données

```
             ┌──────────── kyberia pipeline ─────────────┐
vidéo brute → Source → blur_filter → deduplicate → resize → save_frames → data/interim
                                                                       │
                                                         annotation (CVAT, Label Studio…)
                                                                       ↓
                                                               data/processed
                                                                       │
             ┌──────────── kyberia train ────────────────┐            ↓
             ExperimentConfig → build_model → model.train(data) → runs/<nom>/<date>/weights
                                                                       │
             ┌──────────── kyberia match (pipeline) ─────┐            ↓  (hf://…)
vidéo → Source → infer(players) → infer(ball) → infer(gestures) → export_predictions_csv
  (s3://…)                                                                 │
                                                         predictions.csv + .meta.json
                                                                           │
             ┌──────────── kyberia match (analyse) ──────────────────────┐ ↓
             court_projection → game_state_model → trajectory → contacts → assign_actions
                                                       → complexes → stats → analysis/*.csv
                                                                           │
                                     correction manuelle de actions.csv → kyberia restats
```

## Analyse d'un match

Les étapes (`src/kyberia/analysis/`, registre `ANALYZERS`) enrichissent un `MatchData` :
trois tableaux d'entrée (`ball` dense par frame, `players`, `gestures`) et des tableaux
produits (`rallies`, `contacts`, `actions`, `stats`, `summary`), tous sauvegardés en CSV.
Chaque étape déclare `requires` / `produces` : un ordre impossible échoue au chargement.

| Étape | Produit | Méthode actuelle |
|---|---|---|
| `court_projection` | `players.court_x/y, side, zone` | homographie depuis ≥ 4 repères du terrain cliqués (par position de caméra) |
| `game_state_model` | `ball.game_state`, `rallies` | classifieur (arbres de gradient) sur des caractéristiques du ballon, appris sur les échanges DataVolley (`scripts/train_game_state.py`) |
| `game_state` | idem | règles absence / immobile / confiance + échange ≥ 3 s : gardée comme référence, plus utilisée par défaut |
| `trajectory` | `ball.smooth_*, angle, traj_change` | Savitzky-Golay par segment, angle à ±k frames |
| `contacts_from_trajectory` | `contacts` | pics de changement de direction (baseline héritée) |
| `assign_actions` | `actions` | joueur le plus proche du ballon + geste qui le recouvre |
| `complexes` | `actions.complex` | règles sur l'ordre des possessions (K0–K3) + geste (K4, K5) |
| `stats` | `stats`, `summary` | comptages par (complexe, zone, geste), équipe filmée seule |

Repère terrain et zones : voir le schéma en tête de `analysis/court.py`. « near » = moitié
côté caméra = équipe filmée (protocole : la caméra est toujours derrière elle).

**Remplacer une méthode** (ex. un vrai détecteur de contacts) : nouvelle classe, nouveau nom
dans le registre, même tableau en sortie ; on la choisit dans `configs/analysis/*.yaml`.
On compare les deux avec `kyberia.evaluation` sur le même jeu de test ; la référence des
matchs JO 2024, ce sont les fichiers DataVolley (`kyberia datavolley`, `kyberia eval-rallies`
pour le découpage en échanges). `scripts/render_analysis.py` produit une vidéo de revue
(ballon, contacts, JEU / NON_JEU comparé à DataVolley, gestes).

```python
# src/kyberia/analysis/contacts_model.py   (puis l'importer dans analysis/__init__.py)
@ANALYZERS.register("contacts_from_model")
class ContactsFromModel(AnalysisStep):
    requires = ("ball",)
    produces = ("contacts",)

    def run(self, match):
        match.tables["contacts"] = ...  # mêmes colonnes que CONTACT_COLUMNS
```

## Exécution : local, Garage, Hugging Face

- Local : `kyberia match data/matches/m1/match.yaml`, chemins locaux.
- Données partagées : chemins `s3://bucket/cle` dans le `match.yaml` ; `storage.fetch`
  télécharge dans `data/cache/`, les sorties repartent sur Garage à la fin.
- GPU : `kyberia job run -- match s3://…/match.yaml`. Le job clone le dépôt **au commit
  courant** (qui doit être poussé), installe les extras et lance la même commande.

## App web

Voir `web.md` : fichier vidéo calibré dans le navigateur → envoi direct sur Garage → HF Job
→ résultats en base. La vidéo est supprimée après l'inférence.

## Ajouter une étape de pipeline

```python
# src/kyberia/preprocessing/color.py
import cv2
from kyberia.core.registry import STEPS
from kyberia.pipelines.base import FrameStep


@STEPS.register("grayscale")
class Grayscale(FrameStep):
    def process(self, frame):
        g = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        frame.image = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        return frame  # ou None pour supprimer la frame
```

Puis l'importer dans `preprocessing/__init__.py` et l'utiliser dans un YAML : `- name: grayscale`.
Pour une étape qui a besoin de plusieurs frames à la fois (fenêtres, interpolation de
trajectoire…), hériter de `Step` et implémenter `__call__(frames) -> Iterator[Frame]`.

## Ajouter un modèle

1. Créer `src/kyberia/models/<nom>/model.py` avec une classe qui hérite de `VisionModel`
   et implémente `train(data, train, run_dir) -> Path` et `predict(frames) -> list[Prediction]`.
2. La décorer avec `@MODELS.register("<nom>")`, importer le package dans `models/__init__.py`.
3. Importer torch & co **dans les méthodes** (ou via `cached_property`), pas en haut du module.
4. Modèle PyTorch « maison » : réutiliser `training/torch_trainer.TorchTrainer`
   (le dataset renvoie des tuples `(input, target)`), comme TrackNet.
5. Si le modèle a besoin d'un contexte temporel, surcharger `predict_stream`.
6. Ajouter `configs/experiments/<nom>.yaml` et un test de forme dans `tests/`.

## Conventions de données

- Images : convention OpenCV (BGR, uint8, HxWx3) partout dans les pipelines.
  Chaque modèle convertit lui-même vers son format d'entrée.
- Coordonnées des prédictions : pixels de l'image **d'origine** (celle de la `Frame`).
  Chaque modèle reconvertit depuis sa résolution d'entrée.
- Coordonnées terrain : mètres, repère de `analysis/court.py`. Seuls les points au sol
  (pieds des joueurs) se projettent ; le ballon en l'air, non.
- `data/raw` est immuable ; tout ce qui est dérivé est régénérable par un pipeline versionné.
- YOLO : format Ultralytics (`configs/datasets/*.yaml`). Découpage train / val / test
  **par match**, jamais par image.
- TrackNet : `<split>/<clip>/labels.csv` (`frame,visible,x,y`) + images (voir `models/tracknet/dataset.py`).
  Le modèle utilisé à l'inférence est pour l'instant `tracknet_keras` (TrackNet de l'ancienne
  équipe converti par `scripts/convert_tracknet_keras.py`), poids dans `data/weights/`.
