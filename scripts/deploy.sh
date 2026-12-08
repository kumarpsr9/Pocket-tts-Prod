#!/usr/bin/env bash
# Deploy (or update) the whole stack: pocket-tts, indian-tts, redis, nginx.
#   scripts/deploy.sh            fetch missing models, build, start, wait until healthy
#   scripts/deploy.sh --pull     also run "git pull" first
# Safe to re-run: existing models and .env are kept.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

log() { echo "==> $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# 1. Requirements
command -v docker >/dev/null || die "docker is not installed"
docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is required (docker compose)"
docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon (is it running? are you in the docker group?)"

# 2. Optional code update
if [[ "${1:-}" == "--pull" ]]; then
  log "Updating code (git pull)"
  git pull --ff-only
fi

# 3. Settings
if [[ ! -f .env && -f .env.example ]]; then
  log "No .env found, creating it from .env.example (edit it and re-run to change settings)"
  cp .env.example .env
fi

# 4. Models (skips files already present)
log "Checking models"
scripts/fetch_models.sh
[[ -s models/tokenizer.model ]] || die "models are missing; see 'Model sources' in README.md"

# 5. Output folders (bind-mounted into the containers)
mkdir -p output voices

# 6. Build and start
log "Building and starting containers"
docker compose up -d --build --remove-orphans

# 7. Wait until the API answers through nginx
PORT=$(sed -n 's/^NGINX_HOST_PORT=//p' .env 2>/dev/null | tail -1 | tr -d "\"' ")
PORT=${PORT:-8086}
URL="http://localhost:$PORT/gen/health"
TIMEOUT=${DEPLOY_TIMEOUT:-300}
log "Waiting for $URL (up to ${TIMEOUT}s; workers take a while to load the model)"
for ((i = 0; i < TIMEOUT; i += 5)); do
  if curl -fsS "$URL" >/dev/null 2>&1; then
    log "Deployed. Voice Studio: http://localhost:$PORT/   API docs: http://localhost:$PORT/docs.html"
    docker compose ps
    exit 0
  fi
  sleep 5
done

docker compose ps
die "service not healthy after ${TIMEOUT}s; check: docker compose logs -f pocket-tts"
