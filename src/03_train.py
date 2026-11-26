"""Step 3 - Train and compare LR, RF, XGBoost, MLP and 1D-CNN on Chicago.

Validation: 5-fold GroupKFold on 2 km x 2 km spatial blocks (test cells are never
next to training cells) and a temporal gap (features use 2023, target is 2024).

Feature sets (to answer the review):
  binary    - old style 0/1 "within 500 m" flags        + lat/lon + time + 2023 history
  distance  - nearest distance (km) to each place type   + lat/lon + time + 2023 history
  full      - distance + multi-scale ring counts         + lat/lon + time + 2023 history
  transfer  - distance + ring counts + time only (no lat/lon, no crime history) ->
              the version that can be applied to Bengaluru, which has no open
              incident-level crime data.

Run:  python src/03_train.py           (about 10-20 minutes on a laptop CPU)
"""
import pickle
import time

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GroupKFold

from common import (FIG, HISTORY_COLS, LATLON_COLS, OUT, POI_CATS, PROC, RINGS_M,
                    TIME_COLS)
from models import TorchModel, fit_sklearn, sklearn_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASSES = ["Safe", "Moderate", "Risky"]
MODELS = ["LR", "RF", "XGB", "MLP", "1D-CNN"]
# with crime history + lat/lon            |  without (place-only, transferable)
KINDS = ["binary", "distance", "full", "transfer_binary", "transfer_distance", "transfer"]
N_FOLDS = 5


def seq_columns(kind):
    """Columns ordered place-type-major so they reshape to (channels, length)."""
    if kind in ("binary", "transfer_binary"):
        return [f"bin_{c}" for c in POI_CATS], (len(POI_CATS), 1)
    if kind == "transfer_distance":
        return [f"dist_{c}_km" for c in POI_CATS], (len(POI_CATS), 1)
    if kind == "distance":
        return [f"dist_{c}_km" for c in POI_CATS], (len(POI_CATS), 1)
    cols = [col for c in POI_CATS for col in [f"dist_{c}_km"] + [f"n_{c}_{r}m" for r in RINGS_M]]
    return cols, (len(POI_CATS), 1 + len(RINGS_M))


def dense_columns(kind):
    if kind.startswith("transfer"):
        return TIME_COLS
    return TIME_COLS + LATLON_COLS + HISTORY_COLS


def load():
    df = pd.read_csv(PROC / "chicago_model_table.csv")
    for c in df.columns:  # counts and rates are heavily skewed
        if c.startswith("n_") or c in HISTORY_COLS:
            df[c] = np.log1p(df[c])
    df["y_clf"] = df.safety_label.map({k: i for i, k in enumerate(CLASSES)})
    df["y_reg"] = np.log1p(df.risk_rate_2024)
    return df


def make_model(name, task, seq_shape):
    if name in ("LR", "RF", "XGB"):
        return sklearn_model(name, task)
    return TorchModel("MLP" if name == "MLP" else "CNN", task, seq_shape=seq_shape)


def fit_predict(name, task, seq_shape, Xd_tr, Xs_tr, y_tr, Xd_te, Xs_te):
    m = make_model(name, task, seq_shape)
    if isinstance(m, TorchModel):
        m.fit(Xd_tr, y_tr, Xs_tr)
        pred = m.predict_proba(Xd_te, Xs_te) if task == "clf" else m.predict(Xd_te, Xs_te)
    else:
        fit_sklearn(m, np.c_[Xd_tr, Xs_tr], y_tr, task)
        X = np.c_[Xd_te, Xs_te]
        pred = m.predict_proba(X) if task == "clf" else m.predict(X)
    return m, pred


def run_cv(df, kind, task, models):
    scols, sshape = seq_columns(kind)
    dcols = dense_columns(kind)
    Xd, Xs = df[dcols].values.astype(float), df[scols].values.astype(float)
    y = df["y_clf" if task == "clf" else "y_reg"].values
    gkf = GroupKFold(n_splits=N_FOLDS)
    oof = {m: (np.zeros((len(df), 3)) if task == "clf" else np.zeros(len(df))) for m in models}
    for fold, (tr, te) in enumerate(gkf.split(Xd, y, df.block.values)):
        for name in models:
            t0 = time.time()
            _, p = fit_predict(name, task, sshape, Xd[tr], Xs[tr], y[tr], Xd[te], Xs[te])
            oof[name][te] = p
            print(f"    [{kind}/{task}] fold {fold + 1} {name:6s} {time.time() - t0:5.1f}s")
    return oof, y


def clf_metrics(y, proba):
    pred = proba.argmax(1)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Balanced acc": balanced_accuracy_score(y, pred),
        "Precision (macro)": precision_score(y, pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y, pred, average="macro"),
        "F1 (macro)": f1_score(y, pred, average="macro"),
        "ROC-AUC (macro OvR)": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
        "Risky recall": recall_score(y, pred, labels=[2], average="macro"),
        "Risky precision": precision_score(y, pred, labels=[2], average="macro", zero_division=0),
    }


def reg_metrics(y, p):
    return {"R2": r2_score(y, p), "MAE": mean_absolute_error(y, p),
            "RMSE": mean_squared_error(y, p) ** 0.5}


def main():
    df = load()
    print("rows", len(df), "| class counts", df.safety_label.value_counts().to_dict())
    rows, oofs = [], {}
    for kind in KINDS:
        print(f"\n=== feature set: {kind}")
        oof, y = run_cv(df, kind, "clf", MODELS)
        oofs[kind] = oof
        for m in MODELS:
            rows.append({"Feature set": kind, "Model": m, **clf_metrics(y, oof[m])})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "classification_results.csv", index=False)
    print("\n", res.round(3).to_string(index=False))

    print("\n=== regression (full feature set, target = log(1 + incident rate 2024))")
    oof_r, y_r = run_cv(df, "full", "reg", MODELS)
    reg = pd.DataFrame([{"Model": m, **reg_metrics(y_r, oof_r[m])} for m in MODELS])
    reg.to_csv(OUT / "regression_results.csv", index=False)
    print(reg.round(3).to_string(index=False))

    # ------------------------------------------------------------------ figures
    y = df.y_clf.values
    full = res[res["Feature set"] == "full"].set_index("Model")
    ax = full[["Accuracy", "F1 (macro)", "ROC-AUC (macro OvR)", "Risky recall"]].plot.bar(
        figsize=(9, 4.5), rot=0, width=0.8)
    ax.set_ylim(0, 1); ax.set_title("Chicago: model comparison (full features, spatial 5-fold CV)")
    ax.legend(loc="lower right", fontsize=8); plt.tight_layout()
    plt.savefig(FIG / "model_comparison.png", dpi=150); plt.close()

    piv = res.pivot(index="Model", columns="Feature set", values="ROC-AUC (macro OvR)")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, sets, title in [
            (axes[0], ["binary", "distance", "full"], "With lat/lon + 2023 crime history"),
            (axes[1], ["transfer_binary", "transfer_distance", "transfer"],
             "Place features only (transferable to Bengaluru)")]:
        p = piv[sets].loc[MODELS]
        p.columns = ["0/1 flags (500 m)", "Distances (km)", "Distances + ring counts"]
        p.plot.bar(ax=ax, rot=0, width=0.8, legend=ax is axes[1])
        ax.set_ylim(0.5, 0.9); ax.set_title(title); ax.set_ylabel("ROC-AUC (macro)")
    axes[1].legend(fontsize=8, loc="upper right")
    plt.suptitle("Review point 2: binary flags vs distance features")
    plt.tight_layout(); plt.savefig(FIG / "binary_vs_distance.png", dpi=150); plt.close()

    best = full["F1 (macro)"].idxmax()
    cm = confusion_matrix(y, oofs["full"][best].argmax(1), normalize="true")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix - {best}")
    plt.tight_layout(); plt.savefig(FIG / "confusion_best.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for m in MODELS:
        fpr, tpr, _ = roc_curve(y == 2, oofs["full"][m][:, 2])
        ax.plot(fpr, tpr, label=f"{m} (AUC {roc_auc_score(y == 2, oofs['full'][m][:, 2]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC - Risky vs rest"); ax.legend(fontsize=8); plt.tight_layout()
    plt.savefig(FIG / "roc_risky.png", dpi=150); plt.close()

    # ------------------------------------------------------- final transfer models
    scols, sshape = seq_columns("transfer")
    dcols = dense_columns("transfer")
    Xd, Xs = df[dcols].values.astype(float), df[scols].values.astype(float)
    trans = res[res["Feature set"] == "transfer"].set_index("Model")["F1 (macro)"]
    finals = {}
    for m in MODELS:
        finals[m], _ = fit_predict(m, "clf", sshape, Xd, Xs, y, Xd[:5], Xs[:5])
    with open(OUT / "transfer_models.pkl", "wb") as f:
        pickle.dump({"models": finals, "dense_cols": dcols, "seq_cols": scols,
                     "seq_shape": sshape, "classes": CLASSES,
                     "best": trans.idxmax(), "transfer_f1": trans.to_dict()}, f)

    xgb = finals["XGB"]
    imp = pd.Series(xgb.feature_importances_, index=dcols + scols).sort_values()[-20:]
    ax = imp.plot.barh(figsize=(7, 6)); ax.set_title("XGBoost feature importance (transfer set)")
    plt.tight_layout(); plt.savefig(FIG / "xgb_importance.png", dpi=150); plt.close()
    print("\nsaved results, figures and transfer models; best transfer model:", trans.idxmax())


if __name__ == "__main__":
    main()
