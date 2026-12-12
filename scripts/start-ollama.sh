#!/usr/bin/env bash
# Ensure Ollama is reachable for Horizon.
# Supports: already-running server, Docker Compose / container, or native `ollama serve`.
# Safe to re-run.

set -euo pipefail

OLLAMA_HOST_URL="${OLLAMA_HOST_URL:-http://127.0.0.1:11434}"
OLLAMA_CONTAINER="${OLLAMA_CONTAINER:-ollama}"
# Default matches a common local compose project; override if yours lives elsewhere.
OLLAMA_COMPOSE_DIR="${OLLAMA_COMPOSE_DIR:-$HOME/ollama}"

export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}"

ollama_up() {
  curl -sf --max-time 2 "${OLLAMA_HOST_URL}/api/tags" >/dev/null 2>&1
}

wait_until_up() {
  local deadline=$((SECONDS + 60))
  local hint="${1:-}"
  until ollama_up; do
    if (( SECONDS >= deadline )); then
      echo "Timed out waiting for Ollama at ${OLLAMA_HOST_URL}.${hint:+ $hint}" >&2
      exit 1
    fi
    sleep 0.4
  done
}

if ollama_up; then
  echo "Ollama is already running on ${OLLAMA_HOST_URL}"
  exit 0
fi

have_docker() {
  command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1
}

start_via_docker() {
  if ! have_docker; then
    return 1
  fi

  # Prefer compose project (e.g. ~/ollama/docker-compose.yaml with service "ollama").
  if [[ -f "${OLLAMA_COMPOSE_DIR}/docker-compose.yaml" ]] || [[ -f "${OLLAMA_COMPOSE_DIR}/docker-compose.yml" ]]; then
    echo "Starting Ollama via Docker Compose in ${OLLAMA_COMPOSE_DIR}"
    echo "  (env vars for a new container belong in that compose file)"
    (cd "${OLLAMA_COMPOSE_DIR}" && docker compose up -d ollama)
    wait_until_up "Check: docker compose -f ${OLLAMA_COMPOSE_DIR}/docker-compose.yaml ps"
    echo "Ollama is ready at ${OLLAMA_HOST_URL} (Docker Compose)"
    return 0
  fi

  # Fall back to an existing container named ollama (running or stopped).
  if docker ps -a --format '{{.Names}}' | grep -qx "${OLLAMA_CONTAINER}"; then
    echo "Starting existing Docker container '${OLLAMA_CONTAINER}'"
    docker start "${OLLAMA_CONTAINER}" >/dev/null
    wait_until_up "Check: docker ps --filter name=${OLLAMA_CONTAINER}"
    echo "Ollama is ready at ${OLLAMA_HOST_URL} (Docker container ${OLLAMA_CONTAINER})"
    return 0
  fi

  # Last resort: run the official image with a named volume.
  echo "Creating Docker container '${OLLAMA_CONTAINER}' from ollama/ollama"
  docker run -d \
    --name "${OLLAMA_CONTAINER}" \
    -p 11434:11434 \
    -e OLLAMA_FLASH_ATTENTION \
    -e OLLAMA_KV_CACHE_TYPE \
    -e OLLAMA_NUM_PARALLEL \
    -e OLLAMA_KEEP_ALIVE \
    -e OLLAMA_HOST=0.0.0.0:11434 \
    -v ollama:/root/.ollama \
    --restart unless-stopped \
    ollama/ollama >/dev/null
  wait_until_up "Check: docker logs ${OLLAMA_CONTAINER}"
  echo "Ollama is ready at ${OLLAMA_HOST_URL} (new Docker container)"
  return 0
}

if start_via_docker; then
  exit 0
fi

if command -v ollama >/dev/null 2>&1; then
  echo "Starting native ollama serve with:"
  echo "  OLLAMA_FLASH_ATTENTION=${OLLAMA_FLASH_ATTENTION}"
  echo "  OLLAMA_KV_CACHE_TYPE=${OLLAMA_KV_CACHE_TYPE}"
  echo "  OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL}"
  echo "  OLLAMA_KEEP_ALIVE=${OLLAMA_KEEP_ALIVE}"
  nohup ollama serve >/tmp/horizon-ollama.log 2>&1 &
  disown || true
  wait_until_up "See /tmp/horizon-ollama.log"
  echo "Ollama is ready at ${OLLAMA_HOST_URL}"
  exit 0
fi

cat >&2 <<EOF
Ollama is not reachable at ${OLLAMA_HOST_URL}, and neither Docker nor a local
\`ollama\` binary could start it.

Options:
  1) Start your compose stack:  cd ~/ollama && docker compose up -d ollama
  2) Set OLLAMA_COMPOSE_DIR to your compose project directory and re-run
  3) Install Ollama from https://ollama.com
EOF
exit 1
