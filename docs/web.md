# App web : architecture

> Rédigé le 2026-12-16. Rien n'est encore codé : ce document fixe les choix avant de
> commencer. Les points marqués **[à décider]** sont à trancher en équipe.

## Ce que fait l'app

1. L'utilisateur choisit le **fichier vidéo** de son match et calibre le terrain en cliquant
   au moins 4 repères sur la vidéo. Celle-ci est lue **dans son navigateur**, depuis son
   disque, avant même l'envoi.
2. La vidéo est envoyée, analysée sur un GPU, puis **supprimée**. L'utilisateur suit
   l'avancement.
3. Il consulte les stats par poste (complexes K0-K5, zones 1-6, gestes). Il peut corriger
   une action, et les stats sont recalculées. Pour revoir une action, il rouvre son fichier
   local : le lecteur saute au bon moment, sans que la vidéo soit renvoyée.

## Principes

1. **La vidéo ne vit sur nos serveurs que le temps de l'analyse** (voir `storage.md`, RGPD) :
   elle est supprimée dès la fin de l'inférence, que celle-ci réussisse ou échoue. Une règle
   d'expiration sur le bucket sert de filet de sécurité. On ne garde aucune frame et aucune
   vidéo annotée.
2. **Tout ce qui demande de voir la vidéo se fait dans le navigateur**, sur le fichier
   local : calibration, revue des actions. Le serveur n'a besoin de la vidéo que pour
   l'inférence.
3. **Le moins de pièces possible.** L'ancienne stack (Redis, MongoDB, Celery, Streamlit)
   n'est pas reprise. Une base PostgreSQL sert à la fois de base de données et de file
   d'attente, et Garage sert de transit pour la vidéo.
4. **Le web appelle le paquet `kyberia`, il ne le réécrit pas.** L'API réutilise les modèles
   pydantic (`MatchConfig`, `CourtLandmark`, etc.) et `kyberia.analysis`. Le worker lance
   la même commande `kyberia match` qu'en local.
5. **Le GPU ne coûte que pendant une analyse** : on lance un HF Job par match (déjà codé
   dans `kyberia job`).

## Vue d'ensemble

```
 navigateur (SPA React)
   │ ① lit le fichier en local : contrôles, calibration (<video> + calque de clics)
   │ ② envoi direct en plusieurs morceaux, via des URL signées ─────────────┐
   ▼                                                                         ▼
 API (FastAPI, kyberia.web) ──── PostgreSQL                   Garage (VM, HTTPS)
   │  comptes, matchs, calibrations,  (données + file           bucket kyberia-uploads
   │  résultats, recalcul des stats    d'attente)               expiration automatique
   │                                                                ▲      │
   └── ③ lance un HF Job ──► worker GPU : kyberia match ────────────┘      │
                                │  copie temporaire (KYBERIA_ENV=prod)     │
                                │  ④ supprime l'objet après l'inférence ───┘
                                └── ⑤ POST des résultats ──► API
```

Hébergement de prod : une petite VM en France pour l'API, la base, le front et Garage.
Pendant le dev, les vidéos de test et d'entraînement sont sur l'espace partagé fourni par
l'école (accord obtenu le 2026-12-16). Les
navigateurs (pour l'envoi) et les HF Jobs (pour la lecture) doivent pouvoir joindre Garage :
cela **tranche** la décision en attente sur son hébergement (`storage.md`), en faveur de la VM.

## Parcours détaillé

### 1. Choix du fichier et contrôles (navigateur)

- `<input type="file">` puis `URL.createObjectURL(file)` dans un `<video>` : rien ne quitte
  la machine à cette étape.
- Le navigateur lit `duration`, `videoWidth` et `videoHeight`, et refuse tout de suite ce
  qui ne respecte pas le protocole : moins de 720p, durée ou taille au-delà du maximum
  [à décider], ou format que le navigateur ne sait pas lire (MP4 H.264 est le plus sûr ; le
  HEVC des iPhone n'est pas lu par tous les navigateurs).
- Le worker refait ces contrôles avec OpenCV : on ne fait jamais confiance au client.

### 2. Calibration (navigateur)

- L'utilisateur met en pause sur une image où le terrain est bien visible, puis clique les
  repères (`near_left`, `net_right`, etc. : voir `CourtLandmark`) sur un calque posé sur
  la vidéo.
- Les points sont stockés en **coordonnées normalisées** (0-1) avec l'**instant** en
  secondes. Le worker les convertit en pixels et en `from_frame` avec la résolution et les
  fps réels du fichier.
- Une calibration par position de caméra : l'utilisateur en ajoute une à chaque changement
  de côté.
- L'envoi peut commencer **en même temps** que la calibration : on gagne le temps de
  l'envoi, souvent plusieurs minutes pour un match de plusieurs Go.

### 3. Envoi

- La vidéo va **directement du navigateur à Garage**, sans passer par l'API. L'API
  autorise l'envoi en plusieurs morceaux (multipart S3) et donne une URL signée par
  morceau, valable peu de temps. Si un morceau échoue, il est renvoyé seul : c'est
  indispensable sur le wifi d'un gymnase.
- La clé de l'objet est un identifiant aléatoire (`kyberia-uploads/<uuid>.mp4`). Elle ne
  contient ni le nom du fichier, ni celui du club.
- Le bucket `kyberia-uploads` a une **règle d'expiration** (par exemple 48 h) et annule
  les envois inachevés. Même si un worker plante avant de supprimer la vidéo, elle
  disparaît. Le support de ces règles par Garage est à vérifier sur notre version.

### 4. Analyse

- `POST /matches/{id}/analyze` insère une ligne dans `jobs` (statut `queued`). Un lanceur,
  c'est-à-dire une boucle dans l'API, prend les jobs avec `SELECT … FOR UPDATE SKIP LOCKED`
  et démarre un HF Job avec `--timeout`.
- Le worker récupère le `match.yaml` généré par l'API (source vidéo = `s3://kyberia-uploads/…`,
  calibration). Il lit la vidéo par `storage.local_copy` (copie temporaire en prod), puis
  **supprime l'objet sur Garage dès la fin de l'inférence**, dans un `finally`. L'API le
  supprime aussi si l'utilisateur annule ou si le job échoue sans l'avoir fait.
- Il renvoie à l'API les tableaux (`predictions`, `actions`, `stats`, `summary`, `rallies`)
  avec un jeton propre au job, qui expire quand le job se termine.
- Il signale les étapes, que le front affiche : `uploaded → queued → inference → analysis →
  done | failed`. Le front interroge l'API toutes les quelques secondes ; pas de WebSocket
  au départ.

### 5. Résultats

- Tableaux de stats par complexe, zone et geste (équipe filmée seule), et liste des actions
  avec leur instant.
- **Revoir une action** : l'utilisateur rouvre son fichier local, et un clic sur une action
  fait sauter la vidéo au bon instant (`video.currentTime = t`). On vérifie que c'est bien
  le même fichier en comparant sa durée et sa taille à celles enregistrées à l'envoi.
- **Corriger une action** : l'API recalcule les stats avec `kyberia.analysis.stats` sur le
  CPU, sans GPU (c'est l'équivalent web de `kyberia restats`).
- **Recalibrer** : on garde `predictions` (des détections en pixels, pas d'image), donc une
  calibration corrigée relance seulement l'analyse sur le CPU (`--skip-inference`), sans
  renvoyer la vidéo.

## Données (PostgreSQL)

| Table | Contenu |
|---|---|
| `users` | compte [à décider : e-mail + mot de passe, ou connexion Google] |
| `matches` | `user_id`, nom, durée, taille, fps, résolution, clé d'envoi (vidée après suppression), statut |
| `calibrations` | `match_id`, `at_seconds`, points normalisés (JSON) |
| `jobs` | `match_id`, statut, étape, id du HF Job, erreur, horodatages, coût estimé |
| `predictions` | détections brutes du match, pour pouvoir recalibrer sans la vidéo |
| `actions` | une ligne par action (colonnes de `actions.csv`), modifiable |
| `stats`, `summary` | résultats recalculables à partir de `actions` |

Supprimer un compte supprime ses matchs et leurs résultats. Les vidéos ont déjà disparu.

## Dépôt

```
src/kyberia/web/        API FastAPI (extra `web` : fastapi, uvicorn, sqlalchemy, psycopg…)
  app.py  routes/  db/  launcher.py
web/front/              SPA React, son propre gestionnaire de paquets
deploy/docker-compose.yml   + services api, postgres, front, reverse proxy HTTPS (Garage déjà là)
```

L'API est un module du paquet `kyberia`, derrière un extra optionnel (principe 5 de
`ARCHITECTURE.md`). Elle ne charge jamais torch : l'inférence se fait seulement dans le worker.

Côté `kyberia` :
- fait : `storage.delete(uri)` ; `delete_video_after_inference: true` dans le `match.yaml`
  supprime la vidéo `s3://` à la fin de l'inférence, même si elle plante. C'est l'API qui
  pose ce champ, jamais une valeur par défaut, pour qu'un match de dev ne supprime pas une
  vidéo de l'espace partagé ;
- fait : calibration `normalized: true` + `from_seconds`, convertie en pixels et en frames
  avec la taille et les fps lus dans `predictions.meta.json` ;
- à faire avec l'API (étape 3, quand le contrat des routes sera fixé) : lire le `match.yaml`
  depuis une URL HTTP et envoyer les sorties à l'API.

## Risques

1. **Taille des fichiers** : un match en 1080p pèse plusieurs Go. Il faut un envoi en
   morceaux et repris en cas d'échec, une taille maximale, et assez de disque sur la VM et
   dans le dossier temporaire du worker.
2. **Formats** : HEVC, vidéos verticales, fps variables des téléphones. Le worker doit
   refuser proprement ce qu'il ne sait pas traiter, avec un message clair.
3. **Coût GPU** : la durée d'inférence d'un match entier n'a pas encore été mesurée (pas de
   vraie vidéo). Il faut des quotas par utilisateur et une durée maximale avant l'ouverture.
4. **Garage exposé sur Internet** : HTTPS obligatoire. Les clés d'accès restent côté
   serveur ; le navigateur n'a que des URL signées, valables peu de temps, pour un seul
   objet.

## Pistes écartées

- **Lien YouTube** (2026-12-16). YouTube bloque yt-dlp depuis les HF Jobs : un test sur
  `cpu-basic` a renvoyé `Sign in to confirm you're not a bot`. Les autres IP de datacenter
  sont probablement filtrées de la même façon. En plus, les conditions de YouTube
  interdisent ce téléchargement. L'API officielle Data Portability (export de ses propres
  vidéos avec son accord) marcherait, mais elle est réservée à l'EEE, impose une
  vérification de l'app par Google, exporte toute une catégorie de vidéos d'un coup et
  fonctionne en asynchrone : trop lourd pour le gain.

## Ordre de construction proposé

1. Côté `kyberia` : `storage.delete`, suppression de la vidéo après l'inférence, conversion
   de la calibration normalisée (fait). Les entrées et sorties HTTP passent à l'étape 3.
2. Garage sur la VM en HTTPS, bucket `kyberia-uploads` avec expiration, test d'un envoi
   multipart avec URL signées.
3. API + base : match, URL d'envoi, calibration, file d'attente, réception des résultats.
4. Front : fichier → contrôles → calibration (pendant l'envoi) → suivi → résultats et revue
   sur le fichier local.
5. Comptes, quotas, déploiement.
