#!/bin/sh
# Start Schem Gen without installing anything by hand.
#
# macOS: double-click "Start Schem Gen.command" (it runs this file). Linux: run this file.
# The first start fetches uv (https://docs.astral.sh/uv/), which in turn fetches Python and
# the libraries Schem Gen needs. Everything lands inside this folder (.tools/ and .venv/), so
# deleting the folder removes it all. Later starts take a second and work offline.
#
# Your builds go to "Documents/Schem Gen/out"; saved projects and palettes to ~/.schemgen.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)

echo "Schem Gen"
echo

# macOS marks every file of a downloaded folder as "from the internet"; clear that mark here so
# nothing in this folder is blocked later.
if [ "$(uname)" = "Darwin" ] && xattr -p com.apple.quarantine "$0" >/dev/null 2>&1; then
  xattr -dr com.apple.quarantine "$HERE" 2>/dev/null || true
fi

if command -v uv >/dev/null 2>&1; then
  UV=uv
elif [ -x "$HERE/.tools/uv/uv" ]; then
  UV="$HERE/.tools/uv/uv"
elif [ -x "$HOME/.local/bin/uv" ]; then
  UV="$HOME/.local/bin/uv"
else
  echo "First start: fetching uv, the tool that sets up Python for Schem Gen..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HERE/.tools/uv" sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$HERE/.tools/uv" sh
  else
    echo "Schem Gen needs curl or wget to set itself up. Install one of them and start again."
    exit 1
  fi
  UV="$HERE/.tools/uv/uv"
fi

if [ ! -d "$HERE/.venv" ]; then
  echo "Setting up. This downloads about 150 MB once and takes a minute or two..."
  echo
fi

if [ -n "$SCHEMGEN_LAUNCH_CHECK" ]; then  # used by the automated checks: set up, then just say hello
  exec "$UV" run --no-dev --project "$HERE" schemgen --version
fi

WORK=${SCHEMGEN_WORKDIR:-"$HOME/Documents/Schem Gen"}
mkdir -p "$WORK"
cd "$WORK"

# once: a shortcut on the Desktop, so the download folder does not have to be found again
# (set SCHEMGEN_NO_SHORTCUT=1 to skip it)
if [ -z "$SCHEMGEN_NO_SHORTCUT" ] && [ "$(uname)" = "Darwin" ] && [ -d "$HOME/Desktop" ] &&
  [ ! -e "$HERE/.tools/shortcut-made" ]; then
  mkdir -p "$HERE/.tools"
  if [ ! -e "$HOME/Desktop/Schem Gen.command" ]; then
    ln -s "$HERE/Start Schem Gen.command" "$HOME/Desktop/Schem Gen.command" 2>/dev/null &&
      echo "Added a shortcut to your Desktop: Schem Gen"
  fi
  : >"$HERE/.tools/shortcut-made"
fi

echo "Your builds are saved in: $WORK/out"
echo
exec "$UV" run --no-dev --project "$HERE" schemgen "$@"
