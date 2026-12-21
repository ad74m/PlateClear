#!/usr/bin/env bash
# One-time setup (macOS / Linux): virtual environment + libraries.
cd "$(dirname "$0")"
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && pip install -r requirements.txt
echo "Setup finished. Use ./run_notebook.sh or ./run_gui.sh"
