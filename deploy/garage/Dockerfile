# Garage (stockage objet compatible S3, auto-hébergeable, développé en France).
# L'image officielle est « scratch » (pas de shell) : on embarque le binaire dans Alpine
# pour pouvoir initialiser le nœud, la clé et les buckets au premier démarrage.
FROM alpine:3.20
ARG GARAGE_VERSION=v1.0.1
ARG TARGETARCH=amd64

RUN apk add --no-cache curl ca-certificates gettext && \
    GARCH=$([ "$TARGETARCH" = "arm64" ] && echo "aarch64" || echo "x86_64") && \
    curl -fsSL "https://garagehq.deuxfleurs.fr/_releases/${GARAGE_VERSION}/${GARCH}-unknown-linux-musl/garage" \
        -o /usr/local/bin/garage && \
    chmod +x /usr/local/bin/garage

COPY garage.toml.template /etc/garage.toml.template
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 3900 3903
ENTRYPOINT ["/entrypoint.sh"]
