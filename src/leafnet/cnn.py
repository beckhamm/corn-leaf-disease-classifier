"""A compact CNN trained from scratch, and its embeddings for the CNN+SVM hybrid."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
STD = torch.tensor([0.25, 0.25, 0.25]).view(3, 1, 1)


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class LeafNet(nn.Module):
    """4 conv blocks (32-64-128-256) -> global average pool -> dropout -> linear. ~1.2M params."""

    def __init__(self, n_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128),
                                      conv_block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, n_classes))

    def embed(self, x):
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool):
        self.x = torch.from_numpy(images).permute(0, 3, 1, 2)  # uint8 NCHW
        self.y = torch.from_numpy(np.array(labels, dtype=np.int64))
        self.train = train

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i].float() / 255.0
        if self.train:
            if torch.rand(1) < 0.5:
                x = x.flip(2)
            if torch.rand(1) < 0.5:
                x = x.flip(1)
            x = torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(1, 2))
            x = (x * (0.8 + 0.4 * torch.rand(1)) + 0.1 * (torch.rand(1) - 0.5)).clamp(0, 1)
        return (x - MEAN) / STD, self.y[i]


def train_cnn(X_tr, y_tr, X_va, y_va, epochs: int = 30, batch_size: int = 64, lr: float = 2e-3,
              seed: int = 42, log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    model = LeafNet(n_classes=int(max(y_tr.max(), y_va.max()) + 1))
    tl = DataLoader(ArrayDataset(X_tr, y_tr, True), batch_size=batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    counts = np.bincount(y_tr, minlength=model.head[1].out_features)
    weights = torch.tensor(len(y_tr) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tl))
    best, best_state, history = -1.0, None, []
    for ep in range(1, epochs + 1):
        model.train(); total = 0.0
        for xb, yb in tl:
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(yb)
        va_acc = float((predict(model, X_va).argmax(1) == y_va).mean())
        history.append({"epoch": ep, "train_loss": total / len(y_tr), "val_acc": va_acc})
        log(f"epoch {ep:2d}  loss {total / len(y_tr):.4f}  val_acc {va_acc:.4f}")
        if va_acc > best:
            best, best_state = va_acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, images: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    ds = ArrayDataset(images, np.zeros(len(images), dtype=np.int64), False)
    return torch.cat([torch.softmax(model(xb), 1) for xb, _ in DataLoader(ds, batch_size=batch_size)]).numpy()


@torch.no_grad()
def embeddings(model, images: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    ds = ArrayDataset(images, np.zeros(len(images), dtype=np.int64), False)
    return torch.cat([model.embed(xb) for xb, _ in DataLoader(ds, batch_size=batch_size)]).numpy()


def grad_cam(model, image: np.ndarray, target: int) -> np.ndarray:
    """Grad-CAM heat-map (H, W) in [0, 1] from the last conv block."""
    model.eval()
    acts, grads = {}, {}
    layer = model.features[-1][-2]  # last ReLU before pooling

    def keep(module, inputs, output):
        acts["a"] = output
        output.register_hook(lambda g: grads.setdefault("g", g))

    handle = layer.register_forward_hook(keep)
    x, _ = ArrayDataset(image[None], np.zeros(1, dtype=np.int64), False)[0]
    out = model(x[None]); model.zero_grad(); out[0, target].backward()
    handle.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * acts["a"]).sum(1))[0]
    cam = torch.nn.functional.interpolate(cam[None, None], size=image.shape[:2], mode="bilinear")[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().numpy()
