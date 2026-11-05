#!/usr/bin/env bash
# One-time setup. Run from inside the voxelforge/ folder: ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install it first:  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

if [ ! -d reference/ObjToSchematic ]; then
  mkdir -p reference
  git clone --depth 1 https://github.com/LucasDower/ObjToSchematic.git reference/ObjToSchematic
fi

# 2. Python env + deps (so the first session doesn't burn prompts on installs)
uv python install 3.12 >/dev/null 2>&1 || true
uv sync --group dev
mkdir -p out

if [ ! -d .git ]; then
  git init -q
  git add -A
  git commit -qm "voxelforge: starter (spec, reference assets, config)"
fi

# 4. Sanity
uv run pytest -q
echo
echo "Ready. Drop any STL you want as a second test model into samples/, then:"
