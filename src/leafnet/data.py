"""Index the PlantVillage corn images and build a leakage-safe split.

PlantVillage stores several near-identical shots of the same leaf (file names such as
"RS_NLB 3931.JPG", "RS_NLB 3931 copy.JPG", "RS_NLB 3931 copy 2.JPG"). A plain random split
can put the same leaf in train and test and inflate accuracy, so images are grouped by their
source-leaf id and whole groups go to one split.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

CLASSES = {
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "gray_leaf_spot",
    "Corn_(maize)___Common_rust_": "common_rust",
    "Corn_(maize)___Northern_Leaf_Blight": "northern_leaf_blight",
    "Corn_(maize)___healthy": "healthy",
}
LABELS = ["common_rust", "gray_leaf_spot", "healthy", "northern_leaf_blight"]
_COPY = re.compile(r"(\s*copy(\s*\d+)?)?(\.[A-Za-z]+)$")


def leaf_group(filename: str) -> str:
    """'uuid___RS_NLB 3931 copy 2.JPG' -> 'RS_NLB 3931'."""
    base = filename.split("___", 1)[1] if "___" in filename else filename
    return _COPY.sub("", base).strip()


def index_images(root: str | Path) -> pd.DataFrame:
    rows = []
    for folder, label in CLASSES.items():
        for p in sorted((Path(root) / folder).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"path": str(p), "label": label, "group": f"{label}/{leaf_group(p.name)}"})
    if not rows:
        raise FileNotFoundError(f"No images under {root}; run scripts/download_data.py first")
    df = pd.DataFrame(rows)
    df["y"] = df["label"].map({c: i for i, c in enumerate(LABELS)})
    return df


def group_split(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """~70/15/15 train/val/test split with no leaf group crossing splits."""
    out = df.copy()
    sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    folds = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgk.split(df, df["y"], df["group"])):
        folds[idx] = k
    out["split"] = np.select([folds == 0, folds == 1], ["test", "val"], "train")
    return out


def random_split(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Naive image-level split, used only to measure the leakage effect."""
    out = df.copy()
    tr, te = train_test_split(out.index, test_size=1 / 7, stratify=out["y"], random_state=seed)
    tr, va = train_test_split(tr, test_size=1 / 6, stratify=out.loc[tr, "y"], random_state=seed)
    out.loc[tr, "split"], out.loc[va, "split"], out.loc[te, "split"] = "train", "val", "test"
    return out


def load_array(paths, size: int = 128) -> np.ndarray:
    """Load images as uint8 array (N, size, size, 3)."""
    return np.stack([np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR))
                     for p in paths])
