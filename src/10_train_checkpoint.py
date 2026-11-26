"""Step 10 - Live training with best-model checkpointing.

Splits Chicago into a TRAIN part and a fixed, never-seen TEST part:
  * test = 20 % of the 2 km x 2 km spatial blocks (random_state 42), so test cells are
    in areas the model has never seen; features come from 2023 and the target from 2024.
  * the test blocks are used ONLY by src/11_benchmark_checkpoint.py.

Trains one model on the train part ('full' feature set, the same as Table 2 of the report),
prints the training progress live, and saves the best checkpoint:
  * MLP / 1D-CNN: after every epoch the validation loss (10 % of the training rows) is
    checked; whenever it improves the weights are saved -> the file holds the best epoch.
    Early stopping (patience 8) ends training.
  * XGB: boosting rounds with an evaluation set; early stopping (30 rounds) keeps the best
    round; the model is saved as JSON.

Run (from the src folder):
  python 10_train_checkpoint.py --model MLP --epochs 5        (live demo, a few epochs)
  python 10_train_checkpoint.py --model 1D-CNN
  python 10_train_checkpoint.py --model XGB
Default checkpoint file: ../outputs/checkpoints/best_<model>.<pt|json>; --out sets another.
"""
import argparse
import importlib
import json
import time

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from common import OUT
from models import SEED, TorchModel

train = importlib.import_module("03_train")      # same data loading and feature columns
CKPT = OUT / "checkpoints"
TEST_FRAC = 0.20


def holdout_split(df):
    """Fixed split by spatial block: (train row indices, unseen test row indices)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=SEED)
    tr, te = next(gss.split(df, df.y_clf.values, df.block.values))
    return tr, te


def arrays(df, kind="full"):
    scols, sshape = train.seq_columns(kind)
    Xd = df[train.dense_columns(kind)].values.astype(float)
    Xs = df[scols].values.astype(float)
    return Xd, Xs, df.y_clf.values, sshape


def default_path(model):
    return CKPT / (f"best_{model}.json" if model == "XGB" else f"best_{model}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["MLP", "1D-CNN", "XGB"], default="MLP")
    ap.add_argument("--epochs", type=int, default=60, help="max epochs (MLP/1D-CNN) or 10x rounds (XGB)")
    ap.add_argument("--out", default=None, help="checkpoint file (default outputs/checkpoints/best_<model>)")
    a = ap.parse_args()
    CKPT.mkdir(parents=True, exist_ok=True)
    path = a.out or str(default_path(a.model))

    df = train.load()
    tr, te = holdout_split(df)
    Xd, Xs, y, sshape = arrays(df)
    print(f"rows: train {len(tr):,} | unseen test {len(te):,} (blocks never used for training)")
    print(f"training {a.model} on the 'full' feature set ...")
    t0 = time.time()

    if a.model in ("MLP", "1D-CNN"):
        m = TorchModel("MLP" if a.model == "MLP" else "CNN", "clf", seq_shape=sshape, epochs=a.epochs)
        m.fit(Xd[tr], y[tr], Xs[tr], checkpoint=path, verbose=True)
        print(f"best epoch {m.best_epoch} of {len(m.history['val_loss'])} "
              f"(val loss {min(m.history['val_loss']):.4f})")
    else:
        # inner validation set = 10 % of the training rows (same idea as the networks)
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(tr)
        va, fit_idx = idx[:len(idx) // 10], idx[len(idx) // 10:]
        X = np.c_[Xd, Xs]
        m = XGBClassifier(n_estimators=a.epochs * 10, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, n_jobs=-1, objective="multi:softprob", num_class=3,
                          eval_metric="mlogloss", early_stopping_rounds=30, random_state=SEED)
        m.fit(X[fit_idx], y[fit_idx], sample_weight=compute_sample_weight("balanced", y[fit_idx]),
              eval_set=[(X[va], y[va])], verbose=25)
        m.save_model(path)
        json.dump({"best_iteration": int(m.best_iteration)}, open(path + ".meta.json", "w"))
        print(f"best round {m.best_iteration + 1} (validation mlogloss {m.best_score:.4f})")
    print(f"checkpoint saved: {path}   ({time.time() - t0:.0f} s)")
    print("next: python 11_benchmark_checkpoint.py --model", a.model, "" if a.out is None else f"--ckpt {a.out}")


if __name__ == "__main__":
    main()
