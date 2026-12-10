#!/bin/bash
# macOS: double-click to open the RigBench desktop app from this folder. The first start sets up a private Python
# environment in ~/RigBench/venv with the window component (pywebview) and Keychain support (keyring).
cd "$(dirname "$0")" || exit 1
VENV="$HOME/RigBench/venv"
if [ ! -x "$VENV/bin/python" ]; then
  echo "First start: setting up RigBench (a minute)..."
  python3 -m venv "$VENV" && "$VENV/bin/python" -m pip install -q --upgrade pip && \
    "$VENV/bin/python" -m pip install -q pywebview keyring || { echo "Setup failed."; read -r; exit 1; }
fi
exec "$VENV/bin/python" -m rigbench app
