"""Step 4 - Review point 2 on OUR mid-review dataset (153 Bengaluru places, 1,530 rows).

Mid-review: the place type was 10 one-hot 0/1 columns (women_police_station, police_station,
govt_hospital, private_hospital, metro_station, mall, pharmacy_24x7, bank_atm,
fire_station, safety_island) and latitude/longitude were dropped.

Now: each place gets its distance (km) to the nearest police station, hospital, metro,
mall, pharmacy, bank/ATM, fire station, bus stop, 24x7 place, fuel station, bar,
school/college, park and main road (OpenStreetMap Bengaluru), plus ring counts and
lat/long. Same 5 models, same GroupKFold-by-place validation as the mid-review.

Run:  python src/04_midreview_distance.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from common import FIG, OUT, POI_CATS, PROC, RINGS_M, ROOT, distance_features, load_pois
from models import TorchModel, fit_sklearn, sklearn_model

import importlib
train = importlib.import_module("03_train")
clf_metrics, reg_metrics = train.clf_metrics, train.reg_metrics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASSES = ["Risky", "Moderate", "Safe"]
MODELS = ["LR", "RF", "XGB", "MLP", "1D-CNN"]
CONT = ["crowd_activity", "lighting_score", "cctv_density", "accessibility", "security_staff",
        "women_help_desk", "panic_button_500m", "authority", "police_dist_km",
        "area_crime_index", "past_incidents_500m", "area_est_women_crimes_2023", "area_tier",
        "is_open_now", "is_24x7", "hour_sin", "hour_cos", "weekend"]


def load():
    df = pd.read_csv(ROOT / "data" / "bengaluru_safe_places_midreview.csv")
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["weekend"] = (df.day_type == "Weekend").astype(int)
    onehot = pd.get_dummies(df.category, prefix="cat").astype(int)
    places = df.drop_duplicates("place_id")[["place_id", "latitude", "longitude"]]
    d = distance_features(places.latitude.values, places.longitude.values, load_pois("bengaluru"))
    d = pd.concat([places.reset_index(drop=True), d], axis=1)
    for c in d.columns:
        if c.startswith("n_"):
            d[c] = np.log1p(d[c])
    df = pd.concat([df, onehot], axis=1).merge(d.drop(columns=["latitude", "longitude"]),
                                               on="place_id")
    df["y_clf"] = df.safety_label.map({k: i for i, k in enumerate(CLASSES)})
    d.to_csv(PROC / "midreview_place_distances.csv", index=False)
    return df, list(onehot.columns)


def sets(onehot_cols):
    seq_full = [col for c in POI_CATS for col in [f"dist_{c}_km"] + [f"n_{c}_{r}m" for r in RINGS_M]]
    return {
        # name: (dense columns, sequence columns, sequence shape)
        "mid-review (one-hot 0/1)": (CONT, onehot_cols, (len(onehot_cols), 1)),
        "distances": (CONT, [f"dist_{c}_km" for c in POI_CATS], (len(POI_CATS), 1)),
        "distances + lat/long": (CONT + ["latitude", "longitude"],
                                 [f"dist_{c}_km" for c in POI_CATS], (len(POI_CATS), 1)),
        "distances + rings + lat/long": (CONT + ["latitude", "longitude"], seq_full,
                                         (len(POI_CATS), 1 + len(RINGS_M))),
    }


def run(df, dense, seq, shape, task):
    Xd, Xs = df[dense].values.astype(float), df[seq].values.astype(float)
    y = df["y_clf"].values if task == "clf" else df.safety_suitability_score.values.astype(float)
    oof = {m: np.zeros((len(df), 3)) if task == "clf" else np.zeros(len(df)) for m in MODELS}
    for tr, te in GroupKFold(5).split(Xd, y, df.place_id):
        for m in MODELS:
            if m in ("LR", "RF", "XGB"):
                mdl = fit_sklearn(sklearn_model(m, task), np.c_[Xd[tr], Xs[tr]], y[tr], task)
                X = np.c_[Xd[te], Xs[te]]
                oof[m][te] = mdl.predict_proba(X) if task == "clf" else mdl.predict(X)
            else:
                mdl = TorchModel("MLP" if m == "MLP" else "CNN", task, seq_shape=shape,
                                 epochs=150, patience=15, batch=128)
                mdl.fit(Xd[tr], y[tr], Xs[tr])
                oof[m][te] = (mdl.predict_proba(Xd[te], Xs[te]) if task == "clf"
                              else mdl.predict(Xd[te], Xs[te]))
    return oof, y


def main():
    df, onehot = load()
    print("rows", len(df), "| one-hot place columns:", len(onehot))
    crow, rrow = [], []
    for name, (dense, seq, shape) in sets(onehot).items():
        print("===", name)
        oof, y = run(df, dense, seq, shape, "clf")
        for m in MODELS:
            met = clf_metrics(y, oof[m])
            # in this dataset class 0 is Risky; recompute Risky recall/precision for label 0
            from sklearn.metrics import precision_score, recall_score
            pred = oof[m].argmax(1)
            met["Risky recall"] = recall_score(y, pred, labels=[0], average="macro")
            met["Risky precision"] = precision_score(y, pred, labels=[0], average="macro",
                                                     zero_division=0)
            crow.append({"Features": name, "Model": m, **met})
        oof_r, y_r = run(df, dense, seq, shape, "reg")
        for m in MODELS:
            rrow.append({"Features": name, "Model": m, **reg_metrics(y_r, oof_r[m])})
    c, r = pd.DataFrame(crow), pd.DataFrame(rrow)
    c.to_csv(OUT / "midreview_classification_results.csv", index=False)
    r.to_csv(OUT / "midreview_regression_results.csv", index=False)
    print(c.round(3).to_string(index=False)); print(r.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, tab, col, lim in [(axes[0], c, "F1 (macro)", (0.4, 0.8)), (axes[1], r, "R2", (0.3, 0.8))]:
        p = tab.pivot(index="Model", columns="Features", values=col).loc[MODELS][list(sets(onehot))]
        p.plot.bar(ax=ax, rot=0, width=0.8, legend=ax is axes[0]); ax.set_ylim(*lim)
        ax.set_title(f"Mid-review dataset - {col}")
    axes[0].legend(fontsize=7, loc="lower left")
    plt.tight_layout(); plt.savefig(FIG / "midreview_onehot_vs_distance.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
