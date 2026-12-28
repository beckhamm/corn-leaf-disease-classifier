"""Classical baseline: colour + texture descriptors fed to an RBF SVM."""
from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import local_binary_pattern
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def image_features(img: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(img)
    hist = [np.histogram(hsv[..., c], bins=24, range=(0, 1), density=True)[0] for c in range(3)]
    moments = [f(hsv[..., c]) for c in range(3) for f in (np.mean, np.std)]
    gray = (rgb2gray(img) * 255).astype(np.uint8)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_h = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]
    lbp2 = local_binary_pattern(gray, P=16, R=2, method="uniform")
    lbp2_h = np.histogram(lbp2, bins=18, range=(0, 18), density=True)[0]
    return np.concatenate([*hist, moments, lbp_h, lbp2_h]).astype(np.float32)


def extract(images: np.ndarray) -> np.ndarray:
    return np.stack([image_features(im) for im in images])


def fit_svm(X_tr, y_tr, X_va, y_va, seed: int = 42):
    """Tune C/gamma on the validation split, then refit on train+val."""
    X = np.vstack([X_tr, X_va]); y = np.r_[y_tr, y_va]
    fold = np.r_[np.full(len(y_tr), -1), np.zeros(len(y_va))]
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", random_state=seed))
    grid = {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01, 0.001]}
    gs = GridSearchCV(pipe, grid, cv=PredefinedSplit(fold), scoring="f1_macro", refit=True, n_jobs=-1)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_
