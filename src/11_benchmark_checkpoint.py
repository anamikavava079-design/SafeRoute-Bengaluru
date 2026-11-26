"""Step 11 - Benchmark a saved checkpoint on the unseen test blocks.

Loads the checkpoint written by src/10_train_checkpoint.py (no retraining), predicts the
20 % of spatial blocks that were never used for training, and reports accuracy,
macro-F1, ROC-AUC (macro, one-vs-rest), Risky recall / precision and the confusion matrix.
Results are written to ../outputs/checkpoint_benchmark.csv.

Run (from the src folder):
  python 11_benchmark_checkpoint.py --model MLP
  python 11_benchmark_checkpoint.py --model XGB
  python 11_benchmark_checkpoint.py --model all          (every stored checkpoint)
"""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

from common import OUT
from models import TorchModel

ck = importlib.import_module("10_train_checkpoint")
train = importlib.import_module("03_train")


def load_and_predict(model, path, Xd, Xs):
    if model == "XGB":
        m = XGBClassifier()
        m.load_model(path)
        best = json.load(open(path + ".meta.json"))["best_iteration"]
        return m.predict_proba(np.c_[Xd, Xs], iteration_range=(0, best + 1)), f"best round {best + 1}"
    m = TorchModel.load(path)
    return m.predict_proba(Xd, Xs), f"best epoch {m.best_epoch}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["MLP", "1D-CNN", "XGB", "all"], default="all")
    ap.add_argument("--ckpt", default=None, help="checkpoint file (default outputs/checkpoints/best_<model>)")
    a = ap.parse_args()
    df = train.load()
    _, te = ck.holdout_split(df)
    Xd, Xs, y, _ = ck.arrays(df)
    print(f"unseen test set: {len(te):,} rows from {df.block.iloc[te].nunique()} spatial blocks never used in training")
    models = ["XGB", "MLP", "1D-CNN"] if a.model == "all" else [a.model]
    rows = []
    for name in models:
        path = a.ckpt if (a.ckpt and a.model != "all") else str(ck.default_path(name))
        if not Path(path).exists():
            print(f"  {name}: no checkpoint at {path} (run 10_train_checkpoint.py --model {name})")
            continue
        proba, info = load_and_predict(name, path, Xd[te], Xs[te])
        res = {"Model": name, "checkpoint": Path(path).name, "info": info, **train.clf_metrics(y[te], proba)}
        rows.append(res)
        print(f"\n{name} ({Path(path).name}, {info})")
        for k in ("Accuracy", "F1 (macro)", "ROC-AUC (macro OvR)", "Risky recall", "Risky precision"):
            print(f"  {k:20s} {res[k]:.3f}")
        cm = confusion_matrix(y[te], proba.argmax(1), normalize="true")
        print("  confusion matrix (rows = actual Safe / Moderate / Risky, normalised):")
        for lab, r in zip(train.CLASSES, cm):
            print(f"    {lab:9s} " + "  ".join(f"{v:.2f}" for v in r))
    if rows:
        out = OUT / "checkpoint_benchmark.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
