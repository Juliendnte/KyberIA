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
```

Au premier démarrage, `deploy/garage/entrypoint.sh` configure le nœud, importe la clé
`S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` et crée les buckets. Les secrets ne sont plus
écrits en dur (ils l'étaient dans l'ancien `garage.toml`).

- API S3 : port 3900. API d'admin : 3903, limitée à `127.0.0.1`.
- Données dans le volume `garage_data` : à sauvegarder, il n'y a pas de réplication.
- Format de clé imposé par Garage : `GK` + 24 hexa (`echo GK$(openssl rand -hex 12)`).

## Utilisation

```bash
uv run kyberia storage put data/raw/m1.mp4 s3://kyberia-raw/m1.mp4
uv run kyberia storage put data/matches/m1/match.yaml s3://kyberia-matches/m1/match.yaml
uv run kyberia storage ls s3://kyberia-outputs/m1
uv run kyberia storage get s3://kyberia-outputs/m1/analysis/stats.csv
```

Partout où le projet attend un chemin (vidéo, `match.yaml`, sortie), une URI `s3://` marche.
Les fichiers téléchargés sont mis en cache dans `data/cache/` (`KYBERIA_CACHE` pour changer).

## Depuis un job Hugging Face

Le job lit la vidéo et écrit ses sorties sur Garage avec les identifiants de `.env`
(transmis comme secrets). **Garage doit donc être joignable depuis Internet** :
`S3_ENDPOINT_URL=http://localhost:3900` ne marche qu'en local.

Options, de la plus simple à la plus propre :
1. tunnel temporaire (Cloudflare Tunnel, ngrok) le temps du job ;
2. Garage sur une petite VM (OVH, Scaleway) en France ;
3. hébergement fourni par l'école ou le club.

À trancher en équipe. En attendant, tout ce qui lit des données tourne en local.

## RGPD (rappel, à décider)

- Durée de conservation des vidéos brutes après analyse.
- Les stats par poste restent indirectement nominatives (un poste à un instant = un joueur).
