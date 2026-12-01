#!/bin/sh
# Use the project-isolated toolchain without modifying shell startup files.
set -eu
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
export CARGO_HOME="$project_dir/.toolchain/cargo"
export RUSTUP_HOME="$project_dir/.toolchain/rustup"
export PATH="$CARGO_HOME/bin:$PATH"
exec "$CARGO_HOME/bin/cargo" "$@"
