#!/bin/bash
# Launches the desktop k-NN drawing demo (notebooks/gui_demo.py).
# Uses .venv-tk (Python 3.13 + Tk 9, see below) instead of .venv (Python 3.9)
# because .venv's bundled Tk 8.5 crashes on this machine's macOS version.
# DYLD_LIBRARY_PATH works around a Homebrew python@3.13 issue where its
# pyexpat is linked against a libexpat symbol newer than the system's copy,
# which otherwise breaks platform.mac_ver() and cascades into bogus
# "macOS version too old" errors from Tk and pip.
set -e
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DYLD_LIBRARY_PATH="/opt/homebrew/opt/expat/lib"
exec "$REPO_ROOT/.venv-tk/bin/python" "$REPO_ROOT/notebooks/gui_demo.py"
