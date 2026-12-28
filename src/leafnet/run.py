"""Run all experiments and write reports/.

    python -m leafnet.run --data data/plantvillage/raw/color --epochs 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import cnn, handcrafted
from .data import LABELS, group_split, index_images, load_array, random_split

SEED = 42


def scores(y, p) -> dict:
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/plantvillage/raw/color")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw figures from a saved model and metrics without retraining")
    a = ap.parse_args(argv)
    if a.figures_only:
        return redraw_figures(a.data, Path(a.out), a.size)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = group_split(index_images(a.data), seed=SEED)
    df.drop(columns="path").assign(file=df["path"].map(lambda s: Path(s).name)) \
        .to_csv(out / "split.csv", index=False)
    imgs = load_array(df["path"], a.size)
    y = df["y"].to_numpy()
    m = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
    print({s: int(v.sum()) for s, v in m.items()}, f"loaded in {time.time() - t0:.0f}s")

    results = {"dataset": {"images": int(len(df)), "leaf_groups": int(df["group"].nunique()),
                           "per_class": df["label"].value_counts().to_dict(),
                           "split_sizes": {s: int(v.sum()) for s, v in m.items()}, "image_size": a.size}}

    # 1) Handcrafted colour/texture features + SVM
    feats = handcrafted.extract(imgs)
    svm, params = handcrafted.fit_svm(feats[m["train"]], y[m["train"]], feats[m["val"]], y[m["val"]])
    p_hand = svm.predict(feats[m["test"]])
    results["handcrafted_svm"] = {**scores(y[m["test"]], p_hand), "best_params": params,
                                  "n_features": int(feats.shape[1])}
    print("handcrafted SVM", results["handcrafted_svm"])

    # Leakage check: the same model on a naive random image split
    rdf = random_split(df, seed=SEED)
    rm = {s: (rdf["split"] == s).to_numpy() for s in ("train", "val", "test")}
    rsvm, _ = handcrafted.fit_svm(feats[rm["train"]], y[rm["train"]], feats[rm["val"]], y[rm["val"]])
    results["handcrafted_svm_random_split"] = scores(y[rm["test"]], rsvm.predict(feats[rm["test"]]))

    # 2) CNN from scratch
    model, hist = cnn.train_cnn(imgs[m["train"]], y[m["train"]], imgs[m["val"]], y[m["val"]],
                                epochs=a.epochs, seed=SEED)
    prob = cnn.predict(model, imgs[m["test"]])
    p_cnn = prob.argmax(1)
    results["cnn"] = {**scores(y[m["test"]], p_cnn), "epochs": a.epochs,
                      "params": int(sum(p.numel() for p in model.parameters())),
                      "best_val_acc": max(h["val_acc"] for h in hist)}
    print("CNN", results["cnn"])
    torch.save(model.state_dict(), out / "leafnet.pt")

    # 3) Hybrid: CNN embeddings + SVM (the approach used in the author's published work)
    emb = cnn.embeddings(model, imgs)
    hyb = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, class_weight="balanced"))
    hyb.fit(emb[m["train"]], y[m["train"]])
    p_hyb = hyb.predict(emb[m["test"]])
    results["cnn_embeddings_svm"] = scores(y[m["test"]], p_hyb)
    print("CNN+SVM", results["cnn_embeddings_svm"])

    best_name = max(["handcrafted_svm", "cnn", "cnn_embeddings_svm"], key=lambda k: results[k]["macro_f1"])
    best_pred = {"handcrafted_svm": p_hand, "cnn": p_cnn, "cnn_embeddings_svm": p_hyb}[best_name]
    results["best_model"] = best_name
    results["per_class_best"] = classification_report(y[m["test"]], best_pred, target_names=LABELS,
                                                      output_dict=True)
    results["runtime_seconds"] = round(time.time() - t0)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    (out / "training_history.json").write_text(json.dumps(hist, indent=2))
    _figures(out / "figures", df, imgs, y, m, hist, best_pred, best_name, results, model, prob)
    return results


def redraw_figures(data: str, out: Path, size: int = 128) -> dict:
    res = json.loads((out / "metrics.json").read_text())
    hist = json.loads((out / "training_history.json").read_text())
    df = group_split(index_images(data), seed=SEED)
    imgs, y = load_array(df["path"], size), df["y"].to_numpy()
    m = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
    model = cnn.LeafNet()
    model.load_state_dict(torch.load(out / "leafnet.pt"))
    prob = cnn.predict(model, imgs[m["test"]])
    if res["best_model"] == "cnn_embeddings_svm":
        emb = cnn.embeddings(model, imgs)
        hyb = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, class_weight="balanced"))
        best_pred = hyb.fit(emb[m["train"]], y[m["train"]]).predict(emb[m["test"]])
    elif res["best_model"] == "cnn":
        best_pred = prob.argmax(1)
    else:
        raise SystemExit("figures-only supports CNN-based best models; rerun the full pipeline")
    _figures(out / "figures", df, imgs, y, m, hist, best_pred, res["best_model"], res, model, prob)
    return res


def _figures(d, df, imgs, y, m, hist, best_pred, best_name, res, model, prob):
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    nice = [s.replace("_", " ") for s in LABELS]

    fig, axes = plt.subplots(1, 4, figsize=(11, 3))
    rng = np.random.default_rng(0)
    for k, ax in enumerate(axes):
        i = rng.choice(np.where(y == k)[0]); ax.imshow(imgs[i]); ax.set_title(nice[k]); ax.axis("off")
    fig.tight_layout(); fig.savefig(d / "samples.png"); plt.close(fig)

    cm = confusion_matrix(y[m["test"]], best_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black")
    ax.set(xticks=range(4), yticks=range(4), xticklabels=nice, yticklabels=nice, xlabel="Predicted",
           ylabel="Actual", title=f"Confusion matrix (test), {best_name.replace('_', ' ')}")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right"); ax.spines[:].set_visible(False)
    fig.tight_layout(); fig.savefig(d / "confusion_matrix.png"); plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(6, 3.8))
    ep = [h["epoch"] for h in hist]
    ax1.plot(ep, [h["train_loss"] for h in hist], color="#e0662b", label="train loss")
    ax1.set(xlabel="Epoch", ylabel="Train loss", title="CNN training")
    ax2 = ax1.twinx(); ax2.plot(ep, [h["val_acc"] for h in hist], color="#2a6fdb", label="val accuracy")
    ax2.set_ylabel("Validation accuracy"); ax2.spines["top"].set_visible(False)
    fig.legend(loc="center right", frameon=False, bbox_to_anchor=(0.88, 0.5))
    fig.tight_layout(); fig.savefig(d / "training_curve.png"); plt.close(fig)

    names = ["handcrafted_svm", "cnn", "cnn_embeddings_svm"]
    labels = ["Colour + texture\nfeatures + SVM", "CNN\n(from scratch)", "CNN embeddings\n+ SVM"]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    vals = [res[n]["macro_f1"] for n in names]
    bars = ax.bar(labels, vals, color=["#9aa0a6", "#2a6fdb", "#e0662b"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center")
    ax.set(ylim=(min(vals) - 0.08, 1.0), ylabel="Macro F1 (test)", title="Model comparison (leaf-group split)")
    fig.tight_layout(); fig.savefig(d / "model_comparison.png"); plt.close(fig)

    test_idx = np.where(m["test"])[0]
    pick = [test_idx[np.argmax(prob[:, k] * (y[test_idx] == k))] for k in range(4)]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for c, i in enumerate(pick):
        cam = cnn.grad_cam(model, imgs[i], int(y[i]))
        axes[0, c].imshow(imgs[i]); axes[0, c].set_title(nice[y[i]]); axes[0, c].axis("off")
        axes[1, c].imshow(imgs[i]); axes[1, c].imshow(cam, cmap="jet", alpha=0.45); axes[1, c].axis("off")
    fig.suptitle("Grad-CAM: where the CNN looks (test images)")
    fig.tight_layout(); fig.savefig(d / "grad_cam.png"); plt.close(fig)


if __name__ == "__main__":
    main()
