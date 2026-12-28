#!/usr/bin/env bash
# Download only the four corn classes of PlantVillage (~60 MB), pinned to a fixed commit.
set -euo pipefail
COMMIT=7f7ecc7e1eaca78107e3affe7cb5abd9427e139a
DEST="${1:-data/plantvillage}"
if [ -d "$DEST/raw/color" ]; then echo "already present: $DEST"; exit 0; fi
git clone --filter=blob:none --no-checkout https://github.com/spMohanty/PlantVillage-Dataset "$DEST"
cd "$DEST"
git sparse-checkout init --no-cone
git sparse-checkout set '/raw/color/Corn_(maize)___*/'
git checkout "$COMMIT"
find raw/color -type f | wc -l
