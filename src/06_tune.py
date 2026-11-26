"""Step 6 - Hyper-parameter tuning (grid search inside spatial GroupKFold) and
decision-threshold tuning for the Risky class (mid-review experiments 1 and 2).

Feature set: 'full' (lat/lon + distances + ring counts + time + 2023 history).
Selection metric: out-of-fold macro F1.
Threshold rule: predict Risky when P(Risky) >= tau, otherwise the larger of Safe/Moderate.
We pick the tau with the best Risky precision while keeping Risky recall >= 0.75.

Run:  python src/06_tune.py
"""
import importlib
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import OUT
from models import SEED, TorchModel, fit_sklearn

train = importlib.import_module("03_train")

# Hyper-parameter grids; every setting is scored with the same spatial 5-fold CV as step 3
GRIDS = {
    "LR": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "RF": [{"max_depth": d, "min_samples_leaf": l} for d, l in
           itertools.product((None, 14), (1, 3, 10))],
    "XGB": [{"max_depth": d, "learning_rate": lr} for d, lr in
            itertools.product((4, 6, 8), (0.03, 0.1))],
    "MLP": [{"lr": lr} for lr in (3e-4, 1e-3, 3e-3)],
    "1D-CNN": [{"lr": lr} for lr in (3e-4, 1e-3, 3e-3)],
}


def build(name, p, shape):
    """Create one untrained model with hyper-parameters p (class-balanced, as in step 3)."""
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=p["C"], max_iter=3000, class_weight="balanced"))
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                                      random_state=SEED, **p)
    if name == "XGB":
        return XGBClassifier(n_estimators=400, subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                             objective="multi:softprob", num_class=3, random_state=SEED, **p)
    return TorchModel("MLP" if name == "MLP" else "CNN", "clf", seq_shape=shape, lr=p["lr"])


def oof_proba(name, p, df, shape, Xd, Xs, y):
    """Out-of-fold class probabilities: each row is predicted by a model that never saw its 2 km block."""
    out = np.zeros((len(y), 3))
    for tr, te in GroupKFold(5).split(Xd, y, df.block):
        m = build(name, p, shape)
        if isinstance(m, TorchModel):
            m.fit(Xd[tr], y[tr], Xs[tr]); out[te] = m.predict_proba(Xd[te], Xs[te])
        else:
            fit_sklearn(m, np.c_[Xd[tr], Xs[tr]], y[tr], "clf"); out[te] = m.predict_proba(np.c_[Xd[te], Xs[te]])
    return out


def apply_tau(proba, tau):
    """Predict Risky when P(Risky) >= tau; otherwise the more likely of Safe / Moderate."""
    pred = np.where(proba[:, 0] >= proba[:, 1], 0, 1)
    return np.where(proba[:, 2] >= tau, 2, pred)


def main():
    df = train.load()
    scols, shape = train.seq_columns("full")
    Xd = df[train.dense_columns("full")].values.astype(float)
    Xs = df[scols].values.astype(float)
    y = df.y_clf.values

    # experiment 1: grid search, keep the setting with the best macro-F1 per model
    rows, best = [], {}
    for name, grid in GRIDS.items():
        for p in grid:
            pr = oof_proba(name, p, df, shape, Xd, Xs, y)
            f1 = f1_score(y, pr.argmax(1), average="macro")
            rows.append({"Model": name, "params": json.dumps(p), "F1 (macro)": f1})
            print(f"  {name:6s} {p}  F1 {f1:.4f}")
            if name not in best or f1 > best[name][1]:
                best[name] = (p, f1, pr)
    pd.DataFrame(rows).to_csv(OUT / "tuning_grid.csv", index=False)

    tuned = pd.DataFrame([{"Model": n, "best params": json.dumps(p), **train.clf_metrics(y, pr)}
                          for n, (p, _, pr) in best.items()])
    tuned.to_csv(OUT / "tuned_results.csv", index=False)
    print(tuned.round(3).to_string(index=False))

    # experiment 2: threshold tau that keeps Risky recall >= 0.75
    # (among those, the tau with the highest Risky precision is chosen)
    thr = []
    for name, (_, _, pr) in best.items():
        cands = []
        for tau in np.arange(0.10, 0.90, 0.01):
            pred = apply_tau(pr, tau)
            rec = recall_score(y, pred, labels=[2], average="macro")
            prec = precision_score(y, pred, labels=[2], average="macro", zero_division=0)
            cands.append((tau, rec, prec, f1_score(y, pred, average="macro")))
        ok = [c for c in cands if c[1] >= 0.75] or [max(cands, key=lambda c: c[1])]
        tau, rec, prec, f1 = max(ok, key=lambda c: c[2])
        d = pr.argmax(1)
        thr.append({"Model": name, "tau": round(tau, 2),
                    "Risky recall (argmax)": recall_score(y, d, labels=[2], average="macro"),
                    "Risky precision (argmax)": precision_score(y, d, labels=[2], average="macro"),
                    "Risky recall (tau)": rec, "Risky precision (tau)": prec,
                    "F1 macro (tau)": f1})
    thr = pd.DataFrame(thr)
    thr.to_csv(OUT / "threshold_results.csv", index=False)
    print(thr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
