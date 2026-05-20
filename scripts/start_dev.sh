#!/bin/bash
set -e

echo "==> Starting AutoVision (development mode)"
docker compose up -d ollama
echo "Waiting for Ollama..."
until curl -sf http://localhost:11434/api/tags > /dev/null; do
  sleep 2
done
echo "Ollama ready."

# Pull model if not present
docker exec autovision_ollama ollama pull llama3.2:3b || true

echo "==> Starting API and Dashboard..."
docker compose up -d api dashboard

echo ""
echo "AutoVision running:"
echo "  Dashboard : http://localhost:8501"
echo "  API       : http://localhost:8000"
echo "  Jenkins   : http://localhost:8080"
echo "  Ollama    : http://localhost:11434"
