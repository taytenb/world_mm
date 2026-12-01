#!/bin/sh
set -eu
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$project_dir"
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-sim.txt
if [ ! -d vendor/mujoco_menagerie/.git ]; then
    git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git vendor/mujoco_menagerie
fi
git -C vendor/mujoco_menagerie fetch --depth 1 origin 79a68d43c43bf2a2b281495be4c0fe7759506db2
git -C vendor/mujoco_menagerie sparse-checkout set franka_emika_panda
git -C vendor/mujoco_menagerie checkout --detach 79a68d43c43bf2a2b281495be4c0fe7759506db2
printf 'Ready. Run: sh scripts/simulate.sh\n'
