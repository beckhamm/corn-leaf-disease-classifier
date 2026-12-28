# Corn Leaf Disease Classifier

![CI](https://github.com/beckhamm/corn-leaf-disease-classifier/actions/workflows/ci.yml/badge.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C)
![License](https://img.shields.io/badge/license-MIT-green)

A clean, reproducible take on my published research on corn disease classification
([IEEE ICMISI 2024](https://doi.org/10.1109/ICMISI61517.2024.10580486)). It compares three approaches on the
public PlantVillage corn images, uses a split that keeps photos of the same leaf together, and checks
whether the models learn the disease or the photo background.

<p align="center"><img src="reports/figures/samples.png" width="90%"></p>

**Classes:** common rust · gray leaf spot (Cercospora) · northern leaf blight · healthy
**Data:** 3,852 images from [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), pinned to a commit
**Hardware:** everything trains on 4 CPU cores (about 40 minutes for the full run); no pretrained weights, no GPU

## Results (held-out test set, 551 images from leaves never seen in training)

| Approach | Accuracy | Macro F1 |
|---|---|---|
| Colour + texture features (HSV histograms, LBP) + RBF SVM | 97.5% | 0.965 |
| **Compact CNN trained from scratch** (1.17M parameters, 25 epochs) | **98.4%** | **0.977** |
| CNN embeddings + RBF SVM (the hybrid used in my paper) | 98.0% | 0.972 |

<p align="center">
  <img src="reports/figures/confusion_matrix.png" width="45%">
  <img src="reports/figures/model_comparison.png" width="45%">
</p>

| Class (CNN) | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Common rust | 1.000 | 1.000 | 1.000 | 171 |
| Healthy | 1.000 | 1.000 | 1.000 | 166 |
| Northern leaf blight | 0.985 | 0.950 | 0.968 | 141 |
| Gray leaf spot | 0.910 | 0.973 | 0.940 | 73 |

All errors are between **gray leaf spot and northern leaf blight**, the two diseases that both produce long grey-tan
lesions; healthy leaves and rust are never confused with anything. Gray leaf spot is also the smallest class
(513 images), which is why class-weighted loss is used.

On this test set of 551 images, one image is about 0.2 percentage points, so the three approaches are close; the
CNN's lead over the hybrid is 2 images.

## Two things this project checks that a quick notebook usually doesn't

### 1. Photos of the same leaf stay in the same split

PlantVillage contains several shots of the same leaf (`RS_NLB 3931.JPG`, `RS_NLB 3931 copy.JPG`,
`RS_NLB 3931 copy 2.JPG`). The 3,852 images come from **3,111 distinct leaves**; in the healthy class, 1,162 images
come from only 590 leaves. A random image split can put the same leaf in training and test and overstate accuracy,
so the split is done with `StratifiedGroupKFold` on the leaf id (~70/15/15).

For the feature + SVM model the naive random split actually scored slightly *lower* (96.4% vs 97.5%), so on this
subset the duplicates did not inflate the result measurably. The group split is still the correct protocol, and the
test that proves no leaf crosses splits is in `tests/test_data.py`.

### 2. Does the model look at the leaf or at the background?

<p align="center"><img src="reports/figures/grad_cam.png" width="95%"></p>

Grad-CAM showed the CNN looking at the **black background** of a common-rust photo rather than the rust pustules.
Digging in (`scripts/background_bias.py`):

| | Common rust | Gray leaf spot | Healthy | Northern leaf blight |
|---|---|---|---|---|
| Photos on a black background | **46%** | 0% | 0% | 0% |

A small decision tree that sees **only a 4-pixel frame around each image**, no leaf at all, predicts the class
with **80.5%** accuracy (majority-class baseline: 31%). So part of what any model learns on PlantVillage is
"how the photo was taken". The disease-specific attention on gray leaf spot and northern leaf blight is real, but
a production model would need field photos with varied backgrounds, background-removal or segmentation, and a test
set from a different source before anyone trusts it outdoors.

## How it works

```mermaid
flowchart LR
    A[PlantVillage corn<br/>sparse git checkout] --> B[index + leaf id]
    B --> C[StratifiedGroupKFold<br/>train / val / test]
    C --> D[Resize 128px]
    D --> E[HSV + LBP features] --> F[RBF SVM<br/>C, gamma tuned on val]
    D --> G[LeafNet CNN<br/>augment, AdamW, OneCycle,<br/>class weights, label smoothing]
    G --> H[256-d embeddings] --> I[RBF SVM]
    F & G & I --> J[test metrics, confusion matrix, Grad-CAM]
```

**LeafNet:** four conv blocks (32-64-128-256 filters, two 3x3 convs + batch norm each), global average pooling,
dropout, linear head. Augmentation: flips, 90° rotations, brightness/contrast jitter. The best epoch by validation
accuracy is kept.

## Run it

```bash
git clone https://github.com/beckhamm/corn-leaf-disease-classifier.git
cd corn-leaf-disease-classifier
make install    # CPU PyTorch + requirements
make data       # downloads only the 4 corn folders (~60 MB)
make train      # all three approaches, writes reports/
make test       # 11 tests: leaf-id parsing, no split leakage, model shapes, Grad-CAM
python scripts/background_bias.py
```

## Project structure

```
src/leafnet/
  data.py         indexing, leaf-id grouping, group split, image loading
  handcrafted.py  colour + LBP texture features, SVM with validation tuning
  cnn.py          LeafNet, training loop, embeddings, Grad-CAM
  run.py          runs every experiment and writes metrics + figures
scripts/          data download, background-bias analysis
reports/          metrics.json, split.csv, training_history.json, figures/
```

## Related publications

- *Classification of Corn Diseases Using Convolutional Neural Networks and Support Vector Machine*,
  IEEE ICMISI 2024. [doi:10.1109/ICMISI61517.2024.10580486](https://doi.org/10.1109/ICMISI61517.2024.10580486)
- *Machine Learning-based Classification of Cotton Diseases Using MobileNet and Support Vector
  Machine*, IEEE ITC-Egypt 2024. [doi:10.1109/ITC-Egypt61547.2024.10620532](https://doi.org/10.1109/ITC-Egypt61547.2024.10620532)

The numbers here come from this repository's own protocol (leaf-group split, 128 px, no pretrained weights) and are
not meant to reproduce the papers' figures.

---
Built by [Abdelrahman Emad](https://github.com/beckhamm). PlantVillage images by Hughes & Salathé (2015); see the dataset repository for its license.
