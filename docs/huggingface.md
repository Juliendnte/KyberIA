# Hugging Face : poids des modèles et jobs GPU

Hugging Face sert à deux choses, et **uniquement** à ces deux choses :

1. héberger les **poids** des modèles (dépôts modèle) ;
2. louer un **GPU à la seconde** (HF Jobs) pour l'inférence ou l'entraînement.

Les données (vidéos, annotations, résultats) n'y vont pas : elles restent sur Garage
(voir [storage.md](storage.md)). Budget : 150 $ de crédits Ynov partagés entre plusieurs
groupes, donc quelques centimes par test.

## Ce qui coûte

| Action | Coût |
|---|---|
| Héberger / télécharger des poids, même en privé | gratuit |
| HF Job | facturé à la seconde, pendant l'exécution seulement |
| Space GPU, Inference Endpoint | à l'heure tant que c'est allumé : **non utilisé** |

Prix relevés en octobre 2026 (`HfApi().list_jobs_hardware()`) :

| Matériel | $/h |
|---|---|
| `cpu-basic` | 0,01 |
| `t4-small` (par défaut) | 0,40 |
| `l4x1` | 0,80 |
| `a10g-small` | 1,00 |

Mesure de l'ancienne équipe (YOLO gestes, 20 s de vidéo 640×360) : 68 s facturées sur T4,
**~0,008 $**, dont ~55 s d'installation de torch (coût fixe, amorti sur un match entier).

## Configuration

`configs/hub.yaml` : organisation, alias des dépôts, réglages des jobs. **Seul endroit** où
apparaissent les noms de dépôts.

| Alias | Dépôt | Contenu |
|---|---|---|
| `dev` | `ynov/kyberia-models-dev` | tous les essais ; `yolo/best_lionel.pt`, `tracknet_keras/*.pt` (hérités), `game_state/game_state_ball.joblib` |
| `prod` | `ynov/kyberia-models` | poids validés, référencés par tag uniquement |

`.env` (modèle : `.env.example`) :

| Variable | Rôle |
|---|---|
| `HF_TOKEN` | **lecture seule** : télécharger les poids. Envoyé aux jobs. |
| `HF_TOKEN_WRITE` | écriture : publier, lancer des jobs. Ne quitte jamais ta machine. |
| `HF_RESOURCE_GROUP` | identifiant (24 hexa) du resource group : c'est lui qui est facturé |

Deux tokens : si celui des jobs fuit, personne ne peut écraser les modèles.

## Utiliser des poids

Dans une config, `weights: hf://<alias>/<chemin>[@<révision>]` :

```yaml
weights: hf://dev/yolo/best_lionel.pt        # dernière version (essais)
weights: hf://prod/yolo_gestures/best.pt@v1.0 # figé (production)
```

Téléchargés une fois, mis en cache dans `~/.cache/huggingface`.
`uv run kyberia hub pull hf://dev/yolo/best_lionel.pt` affiche le chemin local.

## Publier des poids

```bash
uv run kyberia hub push-run runs/yolo_gestures/latest              # -> dev/yolo_gestures/<date>/
uv run kyberia hub push-run runs/yolo_gestures/latest --repo prod --tag v1.0
uv run kyberia hub push-file ancien.pt legacy/ancien.pt            # fichier isolé
```

Un run part avec sa config résolue, son commit git et ses métriques : on sait toujours d'où
vient un poids. **Commiter avant d'entraîner** (sinon le commit est marqué `-dirty`).

## Lancer sur GPU

```bash
git push                                                   # le job clone le commit courant
uv run kyberia job run -- match s3://kyberia-matches/m1/match.yaml
uv run kyberia job run --timeout 90m -- match s3://kyberia-matches/m1/match.yaml
uv run kyberia job run --flavor l4x1 -- train configs/experiments/yolo_gestures.yaml
```

Le job : installe libGL, clone le dépôt, `git checkout <commit>`, `uv sync` avec les extras
de `hub.yaml`, puis lance `kyberia <commande>`. Logs en direct, puis durée et coût estimé.

- Refusé si des modifications ne sont pas commitées ou si le commit n'est pas poussé :
  le job tournerait sur un autre code que le tien.
- Les entrées et sorties passent par Garage (`s3://`) : il doit être joignable depuis
  Internet (voir [storage.md](storage.md)).
- `--timeout` est le plafond de coût : un job bloqué est tué. Match entier : `90m` (~0,60 $ max sur T4).
- Tester sur un extrait (`infer_video_preview.yaml`) avant un match entier.

## Pièges connus (hérités de l'ancienne équipe)

- **RTX 50xx en local** : il faut torch ≥ 2.7 (Blackwell). Le projet l'impose déjà.
- **`libGL.so.1` manquant dans le job** : `opencv-python` (tiré par ultralytics) en a besoin.
  Installé via `job.apt_packages`.
- **Resource group** : `HF_RESOURCE_GROUP` attend l'identifiant de 24 caractères, pas le nom
  de l'organisation (`expected string to have exactly 24 characters`).
- **Noms de classes** : `best_lionel.pt` a 13 classes nommées autrement que les 11 de
  `configs/datasets/gestures.yaml` (lues le 2026-12-06) :

  | id | classe | | id | classe |
  |---|---|---|---|---|
  | 0 | `ball` | | 7 | `player.defense.free_ball` |
  | 1 | `net` | | 8 | `player.attack.4` |
  | 2 | `player.serve` | | 9 | `player.attack.2-1` |
  | 3 | `player.block` | | 10 | `player.attack.3-6` |
  | 4 | `player.defense` | | 11 | `player.defense.assist` |
  | 5 | `player.reception` | | 12 | `player.defense.dive` |
  | 6 | `player.set` | | | |

  La correspondance vers nos 11 gestes est dans `gesture_labels`
  (`configs/analysis/default.yaml`). `ball` et `net` sont exclus à l'inférence
  (`classes: [2..12]`). La classe `ball` pourrait servir de détecteur de ballon de secours
  (piste de la réunion : « tester YOLO pour la balle »), à évaluer contre TrackNet.
- **`huggingface_hub` 2.x** : version 2.6 installée, l'API utilisée (`run_job`,
  `fetch_job_logs`, `inspect_job`, `create_repo(resource_group_id=…)`…) est inchangée.
- **Poids absents** : `kyberia hub pull` renvoie un `FileNotFoundError` explicite
  (cas actuel de `hf://dev/tracknet/best.pt`).

## État (2026-12-17)

| Fonction | Vérifié pour de vrai |
|---|---|
| `kyberia hub pull` (téléchargement `hf://`) | ✅ sur `hf://dev/yolo/best_lionel.pt` |
| `kyberia hub push-file` | ✅ 2026-12-17 : `tracknet_keras/tracknet_keras.pt`, `tracknet_keras/tracknet_keras_occlusion.pt`, `game_state/game_state_ball.{joblib,json,test.json}` ; relus en `hf://` avec le token lecture, identiques octet par octet |
| `kyberia hub push-run` | ❌ jamais lancé |
| `kyberia job run` | ❌ jamais lancé (bloqué : Garage pas joignable depuis Internet) |

## À faire

1. Créer `ynov/kyberia-models` (prod) et y publier une `v1.0` après validation.
2. Réentraîner le classifieur JEU / NON_JEU ou changer de détecteur de ballon : republier
   (`hub push-file data/weights/game_state_ball.joblib game_state/game_state_ball.joblib`),
   les configs suivent la dernière version du dépôt `dev`.
3. Décider du propriétaire final des dépôts (org `ynov` ou org de Lionel) : changer
   `configs/hub.yaml` suffit, les configs utilisent des alias.
