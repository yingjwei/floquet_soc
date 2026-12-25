#!/bin/sh
# One-command installer for Linux / macOS.
# Usage: ./install.sh [wheel.whl] [--no-deps]
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$DIR/install.py" "$@"
