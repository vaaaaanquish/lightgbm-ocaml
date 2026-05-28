#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LGBM_SRC="$SCRIPT_DIR/lightgbm"
BUILD_DIR="$SCRIPT_DIR/build"
INSTALL_DIR="$SCRIPT_DIR/install"

if [ ! -d "$LGBM_SRC/src" ]; then
  echo "Error: LightGBM source not found at $LGBM_SRC"
  echo "Run: git submodule update --init --recursive"
  exit 1
fi

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake "$LGBM_SRC" \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_OPENMP=OFF \
  -DBUILD_CLI=OFF

cmake --build . --config Release -j "$(sysctl -n hw.ncpu 2>/dev/null || nproc)"
cmake --install .

echo "LightGBM built successfully at $INSTALL_DIR"
