"""Layer 3b (deep variant): small CNN on log-mel spectrograms + Grad-CAM (experiment E2).

Same patient-grouped CV as train_acoustic.py so the two are directly comparable.
Grad-CAM maps for one segment per severity class are saved to results/gradcam.png:
bright regions are the time/frequency areas that pushed the model toward that grade.

Usage:  python src/train_cnn.py [epochs]        (default 25 epochs; CPU is fine)
"""
import json
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from config import N_FOLDS, PROCESSED, RESULTS, SEED
from preprocess_audio import SEVERITY

warnings.filterwarnings("ignore")
torch.manual_seed(SEED); np.random.seed(SEED)


class LungCNN(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(64, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def standardise(m):
    return (m - m.mean(axis=(1, 2), keepdims=True)) / (m.std(axis=(1, 2), keepdims=True) + 1e-6)


def train(X, y, epochs, weights):
    model = LungCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    Xt, yt = torch.tensor(X[:, None]), torch.tensor(y)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt)).split(32):
            xb = Xt[idx]
            shift = np.random.randint(-8, 9)                     # small time-shift augmentation
            xb = torch.roll(xb, shifts=shift, dims=3)
            opt.zero_grad(); loss_fn(model(xb), yt[idx]).backward(); opt.step()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    return F.softmax(model(torch.tensor(X[:, None])), 1).numpy()


def gradcam(model, x, cls):
    model.eval()
    acts = {}
    h = model.features[-1].register_forward_hook(lambda m, i, o: acts.setdefault("a", o))
    x = torch.tensor(x[None, None], requires_grad=True)
    out = model(x)
    h.remove()
    a = acts["a"]
    g = torch.autograd.grad(out[0, cls], a)[0]
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-9)).detach().numpy()


def main(epochs=25):
    df = pd.read_csv(PROCESSED / "audio_features_respdb.csv", usecols=["patient", "label"])
    X = standardise(np.load(PROCESSED / "audio_mels_respdb.npz")["mels"])
    y = df["label"].map({c: i for i, c in enumerate(SEVERITY)}).values
    counts = np.bincount(y, minlength=5)
    weights = (len(y) / (5 * np.maximum(counts, 1))).tolist()
    folds = int(min(N_FOLDS, df.groupby("label").patient.nunique().min()))
    proba = np.zeros((len(y), 5))
    for k, (tr, va) in enumerate(StratifiedGroupKFold(folds, shuffle=True, random_state=SEED)
                                 .split(X, y, df["patient"])):
        model = train(X[tr], y[tr], epochs, weights)
        proba[va] = predict(model, X[va])
        print(f"  fold {k+1}/{folds} done")

    P = pd.DataFrame(proba, columns=SEVERITY).assign(patient=df["patient"].values)
    agg = P.groupby("patient").mean()
    t = df.groupby("patient")["label"].first().loc[agg.index].map(
        {c: i for i, c in enumerate(SEVERITY)}).values
    pred = agg.values.argmax(1)
    m = {"patients": int(len(agg)), "epochs": epochs, "accuracy": accuracy_score(t, pred),
         "f1_macro": f1_score(t, pred, average="macro"),
         "kappa_quadratic": cohen_kappa_score(t, pred, weights="quadratic"),
         "within_one_grade": float(np.mean(np.abs(t - pred) <= 1))}
    json.dump(m, open(RESULTS / "cnn_summary.json", "w"), indent=2, default=float)
    print("CNN severity (patient level):", {k: round(v, 3) if isinstance(v, float) else v
                                            for k, v in m.items()})

    # Grad-CAM from a model trained on all data, one example per class present
    model = train(X, y, epochs, weights)
    present = [c for c in range(5) if counts[c]]
    fig, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present), 3.2))
    for ax, c in zip(np.atleast_1d(axes), present):
        i = int(np.where(y == c)[0][0])
        ax.imshow(X[i], origin="lower", aspect="auto", cmap="gray")
        ax.imshow(gradcam(model, X[i], c), origin="lower", aspect="auto", cmap="jet", alpha=0.45)
        ax.set(title=SEVERITY[c], xlabel="time", ylabel="mel band" if c == present[0] else "")
    fig.suptitle("Grad-CAM: regions driving each severity grade")
    fig.tight_layout(); fig.savefig(RESULTS / "gradcam.png", dpi=150); plt.close(fig)
    torch.save(model.state_dict(), RESULTS / "cnn_severity.pt")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 25)
