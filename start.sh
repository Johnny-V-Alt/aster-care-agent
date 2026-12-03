#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
package_index="${ASTER_PIP_INDEX_URL:-https://pypi.org/simple}"
.venv/bin/python -m pip install --index-url "$package_index" -r requirements.txt
printf '\nAster Care: http://127.0.0.1:%s (Ctrl+C to stop)\n' "${PORT:-8765}"
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "${PORT:-8765}"
