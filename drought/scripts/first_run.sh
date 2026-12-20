#!/usr/bin/env bash
set -euo pipefail
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[app,train]'
echo 'Setup complete. Stage Sentinel-2 inputs and independently supported masks under data/ before training.'

