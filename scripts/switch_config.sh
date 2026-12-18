#!/usr/bin/env bash

set -euo pipefail

CONFIG_NAME="${1:-baseline}"
cd "$(dirname "$0")/.."

if [ ! -f .env ]; then
  cp .env.example .env
fi

python3 - "$CONFIG_NAME" <<'PY'
import sys
from pathlib import Path
name = sys.argv[1]
path = Path(".env")
lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
target = f"configs/{name}.yaml"
found = False
out = []
for line in lines:
    if line.startswith("AGENT_CONFIG="):
        out.append(f"AGENT_CONFIG={target}")
        found = True
    else:
        out.append(line)
if not found:
    out.append(f"AGENT_CONFIG={target}")
path.write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"AGENT_CONFIG={target}")
PY

docker compose up -d --force-recreate app

for i in $(seq 1 30); do
  if curl -fsS http://localhost:8000/health >/dev/null 2>&1; then
    echo "Приложение перезапущено с конфигурацией ${CONFIG_NAME}."
    exit 0
  fi
  sleep 1
done

echo "Приложение не ответило на /health за 30 секунд" >&2
exit 1
