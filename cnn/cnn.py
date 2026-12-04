"""Small CNN for REAL/FAKE detection on CIFAKE.
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent      
DATA_PATH = ROOT.parent / "data" / "CIFAKE"
OUTPUT_PATH = ROOT / "results"
MODEL_PATH = OUTPUT_PATH / "cnn_rgb.pt"
LABELS = ("REAL", "FAKE")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
DEVICE = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")


# data

def class_of(path):
    """Get class of images."""
    m = re.search(r"\((\d+)\)", path.name)
    return (int(m.group(1)) if m else 1) - 1


def files_by_class(folder):
    """Sort images by Class."""
    per_class = {c: [] for c in range(len(CLASSES))}
    for f in sorted(Path(folder).glob("*.jpg")):
        per_class[class_of(f)].append(f)
    return per_class


def load_split(root, labels, n_per_group=None, rng=None):
    """Load Train/Test splits."""
    paths, y, cls = [], [], []
    for lab, label in enumerate(labels):
        for c, fs in files_by_class(root / label).items():
            if n_per_group is not None and len(fs) > n_per_group:
                keep = sorted(rng.choice(len(fs), size=n_per_group, replace=False))
                fs = [fs[i] for i in keep]
            paths += fs
            y += [lab] * len(fs)
            cls += [c] * len(fs)
    return paths, np.array(y), np.array(cls)


def load_images(paths):
    """N x 3 x 32 x 32 uint8 tensor."""
    arr = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def load_data(n_train_per_group=1000, val_frac=0.2, seed=1):
    """Train / val / test tensors.

    n_train_per_group = Num of train images per class x label
    """
    rng = np.random.default_rng(seed)
    tr_paths, y_tr, c_tr = load_split(DATA_PATH / "train", LABELS, n_train_per_group, rng)
    te_paths, y_te, c_te = load_split(DATA_PATH / "test", LABELS)
    X_tr, X_te = load_images(tr_paths), load_images(te_paths)

    perm = np.random.default_rng(seed + 100).permutation(len(y_tr))
    n_val = int(val_frac * len(perm))
    val, fit = perm[:n_val], perm[n_val:]
    return dict(
        fit=(X_tr[fit], torch.tensor(y_tr[fit]), c_tr[fit]),
        val=(X_tr[val], torch.tensor(y_tr[val]), c_tr[val]),
        test=(X_te, torch.tensor(y_te), c_te),
        test_paths=te_paths,
    )


# model

class Normalize(nn.Module):

    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm2d(3, affine=False)

    def forward(self, x):
        return self.norm(x.float() / 255.0)


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):

    def __init__(self, width=32, dropout=0.3):
        super().__init__()
        self.inp = Normalize()
        self.features = nn.Sequential(conv_block(3, width), conv_block(width, 2 * width),
                                      conv_block(2 * width, 4 * width))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * width, 1))

    def embed(self, x):
        """Get fetaures of input"""
        return self.features(self.inp(x)).mean(dim=(2, 3))

    def forward(self, x):
        """Run forward pass"""
        return self.head(self.embed(x)).squeeze(1)


def load_model(path=MODEL_PATH):
    model = SmallCNN().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.eval()


# training

def augment(x):
    """Apply random horizontal flip to train images."""
    flip = torch.rand(len(x), device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)

    return x


@torch.no_grad()
def predict(model, X, batch=1024):
    """Sigmoid scores (P(FAKE)) for uint8 images X."""
    model.eval()
    out = [torch.sigmoid(model(X[s:s + batch].to(DEVICE))).cpu() for s in range(0, len(X), batch)]
    return torch.cat(out).numpy()


@torch.no_grad()
def embeddings(model, X, batch=1024):
    model.eval()
    return torch.cat([model.embed(X[s:s + batch].to(DEVICE)).cpu()
                      for s in range(0, len(X), batch)]).numpy()


def train(data, epochs=20, batch=128, lr=2e-3, seed=0, verbose=True):
    """Train the CNN; keep the weights of the epoch with the best validation AUC."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    X, y, _ = data["fit"]
    Xv, yv, _ = data["val"]
    X, y = X.to(DEVICE), y.float().to(DEVICE)

    model = SmallCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    steps = epochs * ((len(X) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)

    best_auc, best_state, history = -1.0, None, []
    for ep in range(epochs):
        model.train()
        t0, total = time.perf_counter(), 0.0
        for idx in torch.randperm(len(X), device=DEVICE).split(batch):
            loss = F.binary_cross_entropy_with_logits(model(augment(X[idx])), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        val_auc = roc_auc_score(yv.numpy(), predict(model, Xv))
        history.append(dict(epoch=ep + 1, train_loss=total / len(X), val_AUC=val_auc))
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"  epoch {ep + 1:2d}  loss {total / len(X):.4f}  "
                  f"val AUC {val_auc:.4f}  ({time.perf_counter() - t0:.1f} s)", flush=True)
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def evaluate(model, data, n_train):
    Xt, yt, ct = data["test"]
    yt = yt.numpy()
    score = predict(model, Xt)
    pred = (score > 0.5).astype(int)
    metrics = dict(method="CNN", t=np.nan, use_class=False, n_train=n_train,
                   accuracy=accuracy_score(yt, pred),
                   balanced_accuracy=balanced_accuracy_score(yt, pred),
                   precision=precision_score(yt, pred, zero_division=0),
                   recall=recall_score(yt, pred, zero_division=0),
                   F1=f1_score(yt, pred, zero_division=0),
                   ROC_AUC=roc_auc_score(yt, score), coverage=1.0)
    return metrics, score, per_class_table(yt, pred, ct)


def per_class_table(y, pred, cls):
    """Metrics per CIFAR class, with FAKE as the positive class."""
    df = pd.DataFrame(dict(cls=np.array(CLASSES)[cls], y=y, pred=pred))
    rows = {}
    for name, g in df.groupby("cls"):
        tp = ((g.y == 1) & (g.pred == 1)).sum()
        fn = ((g.y == 1) & (g.pred == 0)).sum()
        fp = ((g.y == 0) & (g.pred == 1)).sum()
        tn = ((g.y == 0) & (g.pred == 0)).sum()
        fnr, fpr = fn / (fn + tp), fp / (fp + tn)
        tpr, tnr = tp / (tp + fn), tn / (tn + fp)
        rows[name] = dict(acc_REAL=1 - fpr, acc_FAKE=tpr,
                          balanced_accuracy=(tpr + (1 - fpr)) / 2, FNR=fnr, FPR=fpr)
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("cls").loc[CLASSES]


# plots

def plot_per_class(per_class, lsh_per_class, path):
    import matplotlib.pyplot as plt
    acc = pd.DataFrame({"CNN": per_class.balanced_accuracy})
    if lsh_per_class is not None:
        acc.insert(0, "LSH", lsh_per_class)
    acc = acc.loc[CLASSES]
    ax = acc.plot.bar(figsize=(10, 4))
    ax.axhline(0.5, color="k", linestyle="--", linewidth=1)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("balanced test accuracy")
    ax.set_title("REAL/FAKE test accuracy per CIFAR class")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()
    plt.close()
