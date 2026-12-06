#!/bin/sh
# Démarre Garage et, au premier lancement seulement : layout du nœud, import de la clé
# d'accès du projet, création des buckets. Idempotent grâce au marqueur.
set -eu

: "${GARAGE_RPC_SECRET:?manquant (openssl rand -hex 32)}"
: "${GARAGE_ADMIN_TOKEN:?manquant (openssl rand -base64 32)}"
: "${S3_ACCESS_KEY_ID:?manquant (format GK + 24 hexa : echo GK\$(openssl rand -hex 12))}"
: "${S3_SECRET_ACCESS_KEY:?manquant (openssl rand -hex 32)}"
export S3_REGION="${S3_REGION:-garage}"
CAPACITY="${GARAGE_CAPACITY:-100G}"
BUCKETS="${GARAGE_BUCKETS:-kyberia-raw kyberia-matches kyberia-outputs kyberia-datasets}"
MARKER=/var/lib/garage/meta/.kyberia-initialized

envsubst < /etc/garage.toml.template > /etc/garage.toml
g() { garage -c /etc/garage.toml "$@"; }

g server &
PID=$!
trap 'kill $PID; wait $PID' TERM INT

for _ in $(seq 1 60); do g status >/dev/null 2>&1 && break; sleep 1; done

if [ ! -f "$MARKER" ]; then
    echo "Initialisation de Garage..."
    NODE_ID=$(g node id -q | cut -d@ -f1)
    g layout assign -z dc1 -c "$CAPACITY" "$NODE_ID"
    g layout apply --version 1
    # Import (et non création) : la clé est fixée dans .env, partagée avec les clients.
    g key import --yes -n kyberia "$S3_ACCESS_KEY_ID" "$S3_SECRET_ACCESS_KEY"
    for b in $BUCKETS; do
        g bucket create "$b"
        g bucket allow --read --write --owner "$b" --key kyberia
    done
    touch "$MARKER"
    echo "Garage prêt : buckets $BUCKETS"
fi

wait $PID
