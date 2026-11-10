#!/usr/bin/env bash
# Development setup. Run from the repository root: ./setup.sh
#   ./setup.sh              Python environment + tests
#   ./setup.sh --reference  also clone ObjToSchematic v1 into reference/ (only needed to compare
#                           against the original TypeScript; not needed to use or test schemgen)
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install it first:  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

if [ "${1:-}" = "--reference" ] && [ ! -d reference/ObjToSchematic ]; then
  mkdir -p reference
  git clone --depth 1 https://github.com/LucasDower/ObjToSchematic.git reference/ObjToSchematic
fi

uv sync --group dev
uv run pytest -q

echo
echo "Ready. Try:"
echo "    uv run schemgen convert samples/skull.obj -o out/skull --render all --report"
echo "    uv run schemgen studio samples/skull.obj"
