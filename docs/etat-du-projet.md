# État du projet

> Dernière mise à jour : **16 décembre 2026**. À tenir à jour à chaque étape importante
> (c'est aussi la base de la documentation de passation pour la prochaine équipe).

## En une phrase

L'architecture est complète et testée de bout en bout sur des données synthétiques. La
détection des joueurs avec suivi et le stockage Garage marchent pour de vrai. Il n'y a pas
encore eu d'analyse d'un vrai match : les **vidéos des 5 matchs JO 2024 sont reçues**
(2026-12-16, ~200 Go en local), il manque surtout des **poids TrackNet** en PyTorch.

## Dépôt

- `github.com/Juliendnte/KyberIA`. Le travail est sur **`dev`**. `main` est resté au commit
  initial : à mettre à jour par une PR depuis `dev` une fois cette base relue.
- 39 tests, tous verts (`uv run pytest`) ; ruff propre.
- L'ancien dépôt (`KYBERIA`, équipe précédente) sert d'archive : n'y reprendre que de la
  logique, jamais le README (il décrit un système qui n'existe pas).

## Ce qui marche (vérifié pour de vrai)

| Brique | Vérification |
|---|---|
| Configs, registres, variables `${…}`, validation stricte | tests |
| Pipeline de frames + **YOLO joueurs + suivi ByteTrack** | vidéo de test : 4 personnes, même `track_id` sur 12 frames |
| Export `predictions.csv` + `predictions.meta.json` | idem |
| Analyse complète : phases de jeu, trajectoire, contacts, actions, complexes, stats | tests + `kyberia analyze` sur un match synthétique |
| `kyberia match` avec calibration du terrain → zone + côté du joueur | `--skip-inference` sur données synthétiques |
| Correction manuelle de `actions.csv` puis `kyberia restats` | tests |
| Métriques : F1 à tolérance, F1 par geste, ballon, cosinus de trajectoire | tests |
| **Garage** : démarrage, clé, 4 buckets, `storage put / ls / get` | conteneur jetable, Garage v1.0.1 |
| **Hugging Face, lecture** : `hub pull hf://dev/yolo/best_lionel.pt` | téléchargé, 13 classes lues |
| Compatibilité `huggingface_hub` 2.6 (fonctions et paramètres utilisés) | introspection, sans appel facturé |

## En place mais jamais lancé

- **TrackNet en inférence** : pas de poids (`hf://dev/tracknet/best.pt` n'existe pas).
- **Modèle de gestes dans le pipeline** : poids téléchargeables, jamais passés sur une vraie
  vidéo de volley.
- **Publication sur le Hub** (`hub push-run`, `push-file`) et **jobs GPU** (`job run`).
- **Conversion des annotations de gestes** (`scripts/convert_gesture_annotations.py`) : vidéos
  reçues, conversion pas encore lancée.
- Entraînements (`kyberia train`) : pas de données.

## Bloquants

| # | Bloquant | Conséquence | Qui |
|---|---|---|---|
| ~~1~~ | ~~Vidéos des 5 matchs JO 2024 pas reçues~~ : **reçues le 2026-12-16** (~200 Go, en local chez un membre en attendant l'espace S3 de l'école) | | |
| 2 | Poids TrackNet en Keras (`.h5`), notre réseau est en PyTorch | pas de ballon → pas de contacts → pas de stats | équipe : convertir ou réentraîner |
| 3 | Garage seulement en local | les jobs GPU HF ne peuvent pas lire les vidéos | équipe : choisir un hébergement (`storage.md`) |
| 4 | Autorisation FFVB pas écrite | entraînement et stockage juridiquement fragiles | Lionel / FFVB |

## Méthodes : premières versions à remplacer

| Sujet | Aujourd'hui | Limite connue |
|---|---|---|
| Contacts | changement de direction du ballon > 60° | rebonds, filet et antennes donnent des faux positifs |
| Complexes K0–K5 | ordre des possessions + geste pour K4 / K5 | règles à valider avec Lionel ; l'adversaire (loin) est mal détecté |
| Gestes | `best_lionel.pt` (ancienne équipe), correspondance des 11 gestes remplie | jamais évalué sur un jeu de test séparé par match |
| Gagné / perdu | colonne `outcome` remplie à la main | score non détecté |
| Zones | calibration à la main (≥ 4 repères par position de caméra) | détection automatique des lignes : pas commencée |

## Décisions en attente

- Hébergement de Garage joignable depuis Internet : l'app web pousse vers une VM en France
  (navigateurs et HF Jobs doivent y accéder, voir `web.md`). À confirmer.
- Propriétaire des dépôts (org `ynov` ou Lionel). Il suffit de changer `configs/hub.yaml`.
- Licence (MIT évoquée), dépôts de poids publics ou privés.
- Veilles demandées par le prof : modèle du ballon (TrackNet / successeurs / YOLO) et modèle
  des gestes (comparaison sur le F1), avec un document comparatif.

## Décisions prises

- 2026-12-16 : en production, les vidéos des utilisateurs ne sont pas conservées ; seuls les
  résultats sont gardés (voir `storage.md`). Fait : `KYBERIA_ENV=prod` télécharge la vidéo
  dans un dossier temporaire supprimé après l'inférence (cache gardé en dev).
- 2026-12-16 : le produit sera utilisé via une app web, à développer dans ce dépôt.
  L'utilisateur **envoie son fichier vidéo**, qui est supprimé après l'inférence ; la
  calibration et la revue des actions se font dans le navigateur sur le fichier local.
  Architecture : `web.md`. Le lien YouTube a été écarté : yt-dlp est bloqué depuis les HF
  Jobs (« Sign in to confirm you're not a bot »), et c'est contraire aux conditions de YouTube.
- 2026-12-16 : front de l'app web en **React**.
- 2026-12-16 : l'école fournira un **espace partagé compatible S3 pour les vidéos pendant le
  dev** (pas encore disponible ; ~200 Go de matchs en local en attendant).
- 2026-12-16 : une vidéo envoyée est supprimée à la fin de l'inférence **même si elle plante**
  (l'utilisateur renvoie alors la vidéo).
- 2026-12-16 : le geste `freeball` (id 11, ~560 boîtes) est écarté à la conversion
  (`ignored_labels` dans `configs/datasets/gestures.yaml`) : rare, pas prioritaire.
  `defense_freeball` (K5) est gardé.
- 2026-12-16 : la **référence d'évaluation** (vérité terrain) des actions et des stats, ce
  sont les fichiers **DataVolley** (`.dvw`) de la FFVB des 6 matchs JO 2024 (dans
  `../KYBERIA/data/data_raw/match_data/`). Ils sont calés sur nos vidéos : `[3VIDEO]` pointe
  vers le même fichier, et chaque action porte son instant vidéo en secondes (13e champ).
  Vérifié sur FRA-GER : 1er service à 415-417 s, 1re boîte annotée à la frame 12539 (418 s).
  Notre granularité sera plus fine que la leur (la frame plutôt que la seconde) : on compare
  donc nos résultats à DataVolley **à sa résolution** (tolérance d'au moins une seconde). La
  précision supplémentaire se valide sur nos propres annotations, au niveau de la frame.

## Points d'attention

- **`uv sync --extra X` désinstalle les autres extras** : utiliser `uv sync --all-extras`.
- **`.env`** : `S3_ACCESS_KEY_ID` doit être `GK` + 24 hexa, `GARAGE_ADMIN_TOKEN` est
  obligatoire. Le conteneur refuse de démarrer sinon (voir `.env.example`).
- `best_lionel.pt` détecte aussi `ball` et `net` : exclus du pipeline de gestes
  (`classes: [2..12]`), mais la classe `ball` est une piste de détecteur de ballon.
- Crédits HF partagés (150 $) : tester sur un extrait avant un match, toujours un `--timeout`.

## Prochaines étapes

1. Relire `dev`, puis le merger dans `main`.
2. Convertir les poids TrackNet `.h5` → PyTorch (vérifier l'ordre Conv / BN / ReLU et le
   format d'entrée), puis les publier en `hf://dev/tracknet/best.pt`.
3. Vidéos reçues : régénérer le dataset de gestes (annotations vérifiées le 2026-12-16 :
   noms, frames, classes ; 46 272 boîtes sur 5 matchs JO + 3 matchs de club), constituer un
   **jeu de test par match**.
4. Lire les fichiers DataVolley (reprendre la logique de `../KYBERIA/.../extracted.py`) pour
   évaluer actions, complexes et stats par poste contre la référence FFVB.
5. Évaluer la chaîne actuelle (ballon, contacts, gestes) : c'est la baseline à battre.
6. Héberger Garage et faire tourner un premier `kyberia job run` sur un extrait.
7. Les deux veilles (ballon, gestes) → choix des modèles.
