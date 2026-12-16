# Stockage des données : Garage

[Garage](https://garagehq.deuxfleurs.fr) est un stockage objet compatible S3, léger et
auto-hébergeable (développé en France, ce qui simplifie la question RGPD). Il remplace le
MinIO + MongoDB de l'ancienne équipe. Les données du projet y vivent, **jamais sur HF**.

## Buckets

| Bucket | Contenu |
|---|---|
| `kyberia-raw` | vidéos brutes (immuables) |
| `kyberia-matches` | descriptions de match (`<nom>/match.yaml` : vidéo, calibration du terrain) |
| `kyberia-outputs` | sorties : `<nom>/predictions.csv`, `<nom>/analysis/*.csv` |
| `kyberia-datasets` | annotations et datasets d'entraînement |

## Démarrer Garage

```bash
cp .env.example .env    # remplir les secrets, commandes de génération en commentaire
docker compose -f deploy/docker-compose.yml --env-file .env up -d --build
docker compose -f deploy/docker-compose.yml logs garage | grep "Garage prêt"
```

Sous WSL2, démarrer Docker Desktop d'abord (`docker info` doit répondre).

Au premier démarrage, `deploy/garage/entrypoint.sh` configure le nœud, importe la clé
`S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` et crée les buckets. Les secrets ne sont plus
écrits en dur (ils l'étaient dans l'ancien `garage.toml`).

- API S3 : port 3900. API d'admin : 3903, limitée à `127.0.0.1`.
- Données dans le volume `garage_data` : à sauvegarder, il n'y a pas de réplication.
- Format de clé imposé par Garage : `GK` + 24 hexa
  (`python3 -c "import secrets; print('GK' + secrets.token_hex(12))"`). Le conteneur
  refuse de démarrer sinon, plutôt que d'échouer plus loin sur `key import`.
- `GARAGE_RPC_SECRET` et `GARAGE_ADMIN_TOKEN` sont obligatoires.

Vérifié le 2026-12-06 (Garage v1.0.1, conteneur jetable) : initialisation, import de la
clé, création des 4 buckets, puis `kyberia storage put` (fichier et dossier), `ls`, `get`.

## Utilisation

```bash
uv run kyberia storage put data/raw/m1.mp4 s3://kyberia-raw/m1.mp4
uv run kyberia storage put data/matches/m1/match.yaml s3://kyberia-matches/m1/match.yaml
uv run kyberia storage ls s3://kyberia-outputs/m1
uv run kyberia storage get s3://kyberia-outputs/m1/analysis/stats.csv
```

Partout où le projet attend un chemin (vidéo, `match.yaml`, sortie), une URI `s3://` marche.
Les fichiers téléchargés sont mis en cache dans `data/cache/` (`KYBERIA_CACHE` pour changer).

La vidéo d'un match passe par `storage.local_copy`, qui dépend de `KYBERIA_ENV` :
- `dev` (défaut) : copie gardée dans le cache, pour relancer sans retélécharger plusieurs Go ;
- `prod` : copie dans un dossier temporaire (`TMPDIR`), supprimé à la fin de l'inférence,
  même si elle plante.

## Depuis un job Hugging Face

Le job lit la vidéo et écrit ses sorties sur Garage avec les identifiants de `.env`
(transmis comme secrets). **Garage doit donc être joignable depuis Internet** :
`S3_ENDPOINT_URL=http://localhost:3900` ne marche qu'en local.

Options, de la plus simple à la plus propre :
1. tunnel temporaire (Cloudflare Tunnel, ngrok) le temps du job ;
2. Garage sur une petite VM (OVH, Scaleway) en France ;
3. hébergement fourni par l'école ou le club.

Dev : l'école fournira un espace partagé compatible S3 pour les vidéos (accord du
2026-12-16, pas encore disponible) : les chemins `s3://` marcheront tels quels. En attendant,
les vidéos de match (~200 Go) sont en local chez un membre de l'équipe. Prod : Garage sur une VM en France, joignable par les navigateurs et
les HF Jobs (voir `web.md`).

## RGPD

- **En production, les vidéos des utilisateurs ne sont pas conservées** (décidé le 2026-12-16) :
  la vidéo est lue le temps de l'analyse puis supprimée (cache compris). Seuls les résultats
  (stats par poste, événements) sont gardés. Garage ne stocke des vidéos que pour le
  développement (vidéos d'entraînement et de test fournies par Lionel).
- Fait côté pipeline : `KYBERIA_ENV=prod` (voir plus haut). Reste à faire côté app web :
  si la vidéo envoyée transite par un bucket, la supprimer après l'analyse (et règle
  d'expiration sur le bucket en filet de sécurité) ; ne jamais lancer `infer_video_preview`
  (vidéo annotée = vidéo de l'utilisateur) en prod.
- Les stats par poste restent indirectement nominatives (un poste à un instant = un joueur).
