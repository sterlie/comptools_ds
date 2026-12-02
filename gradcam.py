"""Grad-CAM for the CIFAKE CNN trained by cnn.py, computed with the pytorch-grad-cam
library (pip install grad-cam; https://github.com/jacobgil/pytorch-grad-cam).


Figures (in results/):
    gradcam_examples.png : per class, random REAL and FAKE test images + their CAM
    gradcam_mean.png     : per class and label, the CAM averaged over many test images
    gradcam_by_class.png : per class, mean CAM + one correct REAL and FAKE example with CAM

"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

from cnn import (CLASSES, DATA_PATH, DEVICE, LABELS, OUTPUT_PATH,
                 files_by_class, load_images, load_model, predict)


def target_layer(model):
    """Get the last ReLU of conv block 3."""
    return model.features[2][5]


def gradcam(model, X, layer=None, batch=256):
    """Grad-CAM maps build from pytorch_grad_cam.GradCAM."""
    model.eval()
    probs = predict(model, X)
    targets = [BinaryClassifierOutputTarget(int(p > 0.5)) for p in probs]
    cams = []
    with GradCAM(model=model, target_layers=[layer or target_layer(model)]) as cam:
        for s in range(0, len(X), batch):
            x = X[s:s + batch].float().to(DEVICE)   # the model divides by 255 itself
            cams.append(cam(input_tensor=x, targets=targets[s:s + batch]))
    return np.concatenate(cams), probs


def sample_test(n_per_group, seed=0):
    """Sample n_per_group imgaes per group."""
    rng = np.random.default_rng(seed)
    out = {}
    for lab, label in enumerate(LABELS):
        for c, fs in files_by_class(DATA_PATH / "test" / label).items():
            pick = sorted(rng.choice(len(fs), size=min(n_per_group, len(fs)), replace=False))
            out[(lab, c)] = load_images([fs[i] for i in pick])
    return out


def plot_examples(model, groups, path, n_show=2):
    """Plot examples from each class x label with Gradcam overlay."""
    n_cols = 2 * len(LABELS) * n_show
    fig, axes = plt.subplots(len(CLASSES), n_cols, figsize=(1.3 * n_cols, 1.45 * len(CLASSES)))
    for c, name in enumerate(CLASSES):
        col = 0
        for lab, label in enumerate(LABELS):
            X = groups[(lab, c)][:n_show]
            cams, p = gradcam(model, X)
            for x, cam, pf in zip(X, cams, p):
                img = x.permute(1, 2, 0).numpy()
                pred = int(pf > 0.5)
                ax_img, ax_cam = axes[c, col], axes[c, col + 1]
                ax_img.imshow(img)
                ax_cam.imshow(img)
                ax_cam.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
                ax_cam.set_title(f"P(FAKE)={pf:.2f}", fontsize=7,
                                 color="green" if pred == lab else "red")
                if c == 0:
                    ax_img.set_title(f"true {label}", fontsize=8, fontweight="bold")
                col += 2
        axes[c, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Grad-CAM: evidence for the predicted label (green = correct, red = wrong)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_mean(model, groups, path):
    """PLot the mean GradCAM per class (columns) and label (rows), plus the accuracy of that group."""
    fig, axes = plt.subplots(len(LABELS), len(CLASSES), figsize=(1.5 * len(CLASSES), 4.0))
    for lab, label in enumerate(LABELS):
        for c, name in enumerate(CLASSES):
            cams, p = gradcam(model, groups[(lab, c)])
            acc = ((p > 0.5).astype(int) == lab).mean()
            ax = axes[lab, c]
            ax.imshow(cams.mean(0), cmap="jet", vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlabel(f"acc {acc:.2f}", fontsize=7, labelpad=2)
            if lab == 0:
                ax.set_title(name, fontsize=9)
        axes[lab, 0].set_ylabel(label, fontsize=10)
    n = len(next(iter(groups.values())))
    fig.suptitle(f"Mean Grad-CAM over {n} test images per class and label", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)


def plot_class_rows(model, groups, path):
    """Plot mean GradCAM, and sample of each class x label and their GracCam overlays."""
    titles = ["mean Grad-CAM", "REAL (correct)", "Grad-CAM", "FAKE (correct)", "Grad-CAM"]
    fig, axes = plt.subplots(len(CLASSES), len(titles), figsize=(1.6 * len(titles), 1.5 * len(CLASSES)))
    for c, name in enumerate(CLASSES):
        all_cams = []
        for lab in range(len(LABELS)):
            X = groups[(lab, c)]
            cams, p = gradcam(model, X)
            all_cams.append(cams)
            correct = np.flatnonzero((p > 0.5).astype(int) == lab)
            ax_img, ax_cam = axes[c, 1 + 2 * lab], axes[c, 2 + 2 * lab]
            if len(correct) == 0:                      # no correct example in the sample
                ax_img.text(0.5, 0.5, "none correct", ha="center", va="center", fontsize=7)
                continue
            i = correct[0]
            img = X[i].permute(1, 2, 0).numpy()
            ax_img.imshow(img)
            ax_cam.imshow(img)
            ax_cam.imshow(cams[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax_cam.set_xlabel(f"P(FAKE)={p[i]:.2f}", fontsize=7, labelpad=2)
        im = axes[c, 0].imshow(np.concatenate(all_cams).mean(0), cmap="jet", vmin=0, vmax=1)
        axes[c, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
    for ax, t in zip(axes[0], titles):
        ax.set_title(t, fontsize=8, fontweight="bold")
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    n = len(next(iter(groups.values())))
    fig.suptitle(f"Grad-CAM per class (mean over {2 * n} test images per class)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    cax = fig.add_axes([0.93, 0.3, 0.015, 0.4])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=7)
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)


