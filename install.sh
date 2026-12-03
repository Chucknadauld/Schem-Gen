#!/bin/sh
# Download Schem Gen and start it (macOS and Linux). Paste this one line into Terminal:
#
#   curl -fsSL https://raw.githubusercontent.com/Chucknadauld/Schem-Gen/main/install.sh | sh
#
# It puts the newest release of Schem Gen in ~/Schem-Gen (set SCHEMGEN_DIR for another place)
# and starts it. Run the same line again later to update: your projects, palettes and builds
# are kept.
set -e
DEST=${SCHEMGEN_DIR:-"$HOME/Schem-Gen"}
URL=https://github.com/Chucknadauld/Schem-Gen/releases/latest/download/Schem-Gen.tar.gz
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "Downloading Schem Gen..."
curl -fsSL "$URL" | tar -xz -C "$TMP"
mkdir -p "$DEST"
(cd "$TMP"/Schem-Gen* && tar -cf - .) | (cd "$DEST" && tar -xf -)
chmod +x "$DEST/start-schem-gen.sh" "$DEST/Start Schem Gen.command"
echo "Schem Gen is in $DEST"
echo
exec /bin/sh "$DEST/start-schem-gen.sh"
