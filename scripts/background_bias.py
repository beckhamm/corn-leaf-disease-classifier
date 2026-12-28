"""How much of the label can be read from the image border alone?

PlantVillage photos were taken in a lab. If one class was shot on a different background, a model can
learn the background instead of the disease. This script measures that shortcut: it predicts the class
from only the mean colour of a 4-pixel frame around each image (no leaf pixels in the middle).
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leafnet.data import index_images, load_array  # noqa: E402


def border_features(x: np.ndarray, w: int = 4) -> np.ndarray:
    parts = [x[:, :w], x[:, -w:], x[:, :, :w], x[:, :, -w:]]
    return np.concatenate([p.reshape(len(x), -1, 3).mean(1) for p in parts], axis=1)


def main(data="data/plantvillage/raw/color", out="reports/background_bias.json"):
    df = index_images(data)
    x = load_array(df["path"], 64).astype(float)
    feats = border_features(x)
    df["dark_border"] = feats.mean(1) < 40
    acc = cross_val_score(DecisionTreeClassifier(max_depth=6, random_state=0), feats, df["y"], cv=5).mean()
    res = {"share_dark_background_by_class": df.groupby("label")["dark_border"].mean().round(3).to_dict(),
           "border_only_accuracy_5fold": round(float(acc), 3),
           "majority_class_accuracy": round(float(df["y"].value_counts(normalize=True).max()), 3)}
    Path(out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
