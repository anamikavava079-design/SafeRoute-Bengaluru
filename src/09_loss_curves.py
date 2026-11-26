"""Step 9 - Learning curves of the two neural networks (MLP and 1D-CNN).

Trains both networks on fold 1 of the same 5-fold spatial GroupKFold used in step 3
('full' feature set) and plots, for every epoch:
  * training loss and validation loss (class-weighted cross-entropy)
  * validation accuracy
The dashed line marks the epoch with the lowest validation loss: early stopping keeps
the weights of that epoch (patience = 8 epochs).

Run:  python src/09_loss_curves.py      (about 1-2 minutes on a laptop CPU)
"""
import importlib

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from common import FIG, OUT
from models import TorchModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

train = importlib.import_module("03_train")      # reuse the same data loading and columns


def main():
    df = train.load()
    scols, sshape = train.seq_columns("full")
    Xd = df[train.dense_columns("full")].values.astype(float)
    Xs = df[scols].values.astype(float)
    y = df.y_clf.values
    tr, te = next(GroupKFold(n_splits=train.N_FOLDS).split(Xd, y, df.block.values))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    rows = []
    for ax, (name, kind) in zip(axes, [("MLP", "MLP"), ("1D-CNN", "CNN")]):
        m = TorchModel(kind, "clf", seq_shape=sshape).fit(Xd[tr], y[tr], Xs[tr])
        h = m.history
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax.plot(ep, h["train_loss"], label="training loss", color="#5B3FA0")
        ax.plot(ep, h["val_loss"], label="validation loss", color="#E07B00")
        ax.axvline(m.best_epoch, ls="--", color="grey", lw=1)
        ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss")
        ax2 = ax.twinx()
        ax2.plot(ep, h["val_acc"], label="validation accuracy", color="#1E8E3E", lw=1.2)
        ax2.set_ylabel("validation accuracy"); ax2.set_ylim(0.3, 0.8)
        lines = ax.get_lines()[:2] + ax2.get_lines()
        ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper right")
        ax.set_title(f"{name}: best epoch {m.best_epoch} of {len(ep)} (early stopping)")
        pred = m.predict(Xd[te], Xs[te])
        rows.append({"Model": name, "epochs run": len(ep), "best epoch": m.best_epoch,
                     "final train loss": h["train_loss"][-1],
                     "best val loss": min(h["val_loss"]),
                     "val acc at best epoch": h["val_acc"][m.best_epoch - 1],
                     "fold-1 test macro-F1": f1_score(y[te], pred, average="macro")})
    plt.tight_layout()
    plt.savefig(FIG / "loss_curves.png", dpi=150); plt.close()
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "loss_curves_summary.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
