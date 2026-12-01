#!/bin/sh
set -eu
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$project_dir"
if [ ! -x .venv/bin/python ]; then
    printf 'Run sh scripts/setup_sim.sh first.\n' >&2
    exit 1
fi
sh scripts/cargo-local.sh build --offline --bin panda-controller
for arg in "$@"; do
    if [ "$arg" = '--headless' ]; then
        exec .venv/bin/python scripts/panda_sim.py "$@"
    fi
done
if [ "${1:-}" != '--native' ]; then
    exec .venv/bin/python scripts/panda_viewer.py "$@"
fi
shift
if [ "$(uname -s)" = Darwin ]; then
    exec .venv/bin/mjpython scripts/panda_sim.py "$@"
fi
exec .venv/bin/python scripts/panda_sim.py "$@"
