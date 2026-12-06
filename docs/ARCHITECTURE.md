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
             ┌──────────── kyberia pipeline ─────────────┐            ↓
vidéo → Source → infer(yolo) → infer(tracknet) → export_predictions_csv → draw → write_video
```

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
- Coordonnées des prédictions : pixels de l'image **reçue par le modèle**.
- `data/raw` est immuable ; tout ce qui est dérivé est régénérable par un pipeline versionné.
- YOLO : format Ultralytics (`configs/datasets/*.yaml`).
- TrackNet : `<split>/<clip>/labels.csv` (`frame,visible,x,y`) + images (voir `models/tracknet/dataset.py`).
