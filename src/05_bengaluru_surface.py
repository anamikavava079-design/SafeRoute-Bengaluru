"""Step 5 - Bengaluru safety surface S(x, t) for every 500 m cell, time slot and day type.

Mid-review formula (slide 4):  S(x) = C * kernel(safe places) + (1 - C) * 0.6 * (100 - A)
Phase 2 formula            :  S(x) = C * kernel(safe places) + (1 - C) * ML*(x, t)

* ML(x, t)   - Chicago-trained transfer model (distances + ring counts + time) applied to
               Bengaluru OpenStreetMap -> 100 * (1 - E[risk]), with E = 0.5 P(Moderate) + P(Risky).
* ML*(x, t)  - ML anchored to Bengaluru: level(t) + SD * z, where z ranks the cell against all
               cells in the same slot, and level(t) / SD come from the 153 surveyed places.
               (Raw Chicago counts drop at night only because fewer people are out.)
* kernel     - Gaussian kernel (h = 0.6 km) average of the 153 places' mid-review safety
               score at that time slot (as in our mid-review).
* C          - coverage = 1 - exp(-sum of kernel weights): close to 1 next to safe places,
               close to 0 far from them, where the ML model takes over.

Run:  python src/05_bengaluru_surface.py
"""
import pickle

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (EARTH_R_KM, FIG, OUT, PROC, ROOT, SLOTS, distance_features, load_pois,
                    time_features)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

H_KM = 0.6
HOUR_TO_SLOT = {3: 0, 8: 2, 14: 3, 18: 4, 22: 5}
LAT = np.arange(12.85, 13.12, 0.0045)      # ~500 m
LON = np.arange(77.47, 77.76, 0.0046)


def ml_safety(base: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    t = base.merge(pd.DataFrame({"slot": range(len(SLOTS))}), how="cross")
    t = t.merge(pd.DataFrame({"weekend": [0, 1]}), how="cross")
    t = pd.concat([t.reset_index(drop=True),
                   time_features(t.slot.values, t.weekend.values).drop(columns="weekend")], axis=1)
    X = t.copy()
    for c in X.columns:
        if c.startswith("n_"):
            X[c] = np.log1p(X[c])
    Xd = X[bundle["dense_cols"]].values.astype(float)
    Xs = X[bundle["seq_cols"]].values.astype(float)
    m = bundle["models"][bundle["best"]]
    p = m.predict_proba(Xd, Xs) if bundle["best"] in ("MLP", "1D-CNN") else m.predict_proba(np.c_[Xd, Xs])
    t["p_safe"], t["p_moderate"], t["p_risky"] = p[:, 0], p[:, 1], p[:, 2]
    t["ml_safety"] = 100 * (1 - (0.5 * p[:, 1] + p[:, 2]))
    return t


def place_scores() -> pd.DataFrame:
    """Mid-review safety score per place x slot x day type (slot 04-08 interpolated)."""
    old = pd.read_csv(ROOT / "data" / "bengaluru_safe_places_midreview.csv")
    old["slot"] = old.hour.map(HOUR_TO_SLOT)
    old["weekend"] = (old.day_type == "Weekend").astype(int)
    s = old[["place_id", "latitude", "longitude", "slot", "weekend", "safety_suitability_score"]]
    early = (s[s.slot.isin([0, 2])].groupby(["place_id", "latitude", "longitude", "weekend"])
             .safety_suitability_score.mean().reset_index().assign(slot=1))
    return pd.concat([s, early], ignore_index=True)


def kernel_layer(lat, lon, places, slot, weekend, h=H_KM):
    p = places[(places.slot == slot) & (places.weekend == weekend)]
    la1, lo1 = np.radians(lat)[:, None], np.radians(lon)[:, None]
    la2, lo2 = np.radians(p.latitude.values)[None], np.radians(p.longitude.values)[None]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    d = 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))
    k = np.exp(-d ** 2 / (2 * h ** 2))
    ksum = k.sum(1)
    guard = (k * p.safety_suitability_score.values[None]).sum(1) / np.maximum(ksum, 1e-9)
    return guard, 1 - np.exp(-ksum)


def build_surface(cells, bundle, places, h=H_KM, ref=None):
    """ref: optional (slot, weekend) -> mean/std of ml_safety, so that street points are
    ranked against the same city-wide grid distribution as the map."""
    t = ml_safety(cells, bundle)
    t["guard"], t["coverage"] = np.nan, np.nan
    for s in range(len(SLOTS)):
        for w in (0, 1):
            idx = (t.slot == s) & (t.weekend == w)
            g, c = kernel_layer(t.loc[idx, "lat"].values, t.loc[idx, "lon"].values, places, s, w, h)
            t.loc[idx, "guard"], t.loc[idx, "coverage"] = g, c
    # Chicago incident counts are confounded by how many people are out (fewer at 3 AM), so
    # the ML layer is used only to RANK places within a time slot (z-score); the level and
    # spread at each slot come from our Bengaluru survey scores of the 153 places.
    if ref is None:
        ref = t.groupby(["slot", "weekend"]).ml_safety.agg(["mean", "std"])
    t = t.merge(ref.reset_index(), on=["slot", "weekend"], how="left")
    t["ml_z"] = (t.ml_safety - t["mean"]) / t["std"]
    t = t.drop(columns=["mean", "std"])
    lvl = places.groupby(["slot", "weekend"]).safety_suitability_score.mean().rename("level")
    t = t.merge(lvl.reset_index(), on=["slot", "weekend"], how="left")
    spread = places.safety_suitability_score.std()
    t["ml_anchored"] = np.clip(t.level + spread * t.ml_z, 0, 100)
    t["guard"] = t["guard"].fillna(t["ml_anchored"])
    t["safety"] = t.coverage * t.guard + (1 - t.coverage) * t.ml_anchored
    t["band"] = pd.cut(t.safety, [-1, 52, 72, 101], labels=["Risky", "Moderate", "Safe"])
    t["slot_name"] = t.slot.map(dict(enumerate(SLOTS)))
    return t


STREET_FILE = OUT / "bengaluru_street_safety.pkl"
STREET_ROUND = 0.001          # street points snapped to ~110 m


def street_points():
    """Unique (rounded) midpoints of every road segment of the Bengaluru graph."""
    import routing
    G = routing.load_graph()
    mid = np.array([[(G.nodes[u]["y"] + G.nodes[v]["y"]) / 2,
                     (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2] for u, v in G.edges()])
    return np.unique(np.round(mid / STREET_ROUND).astype(np.int64), axis=0)


def build_street_surface(bundle, places, pois, ref, h=H_KM, chunk=15000):
    """Safety for every street point x slot x day type -> arrays saved to STREET_FILE."""
    keys = street_points()
    lat, lon = keys[:, 0] * STREET_ROUND, keys[:, 1] * STREET_ROUND
    out = {c: np.zeros((len(keys), len(SLOTS) * 2), dtype=np.float32)
           for c in ("safety", "ml_anchored")}
    for i in range(0, len(keys), chunk):
        pts = pd.DataFrame({"lat": lat[i:i + chunk], "lon": lon[i:i + chunk]})
        pts = pd.concat([pts, distance_features(pts.lat.values, pts.lon.values, pois)], axis=1)
        s = build_surface(pts, bundle, places, h=h, ref=ref)
        for c in out:     # columns ordered (slot, weekend) -> index slot * 2 + weekend
            piv = s.pivot_table(index=["lat", "lon"], columns=["slot", "weekend"], values=c)
            piv = piv.reindex(pd.MultiIndex.from_arrays([pts.lat, pts.lon]))
            out[c][i:i + len(pts)] = piv.values
        print(f"  street points {i + len(pts):,}/{len(keys):,}")
    with open(STREET_FILE, "wb") as f:
        pickle.dump({"keys": keys, "round": STREET_ROUND, **out}, f)
    return out


def main():
    bundle = pickle.load(open(OUT / "transfer_models.pkl", "rb"))
    print("ML layer:", bundle["best"], "| Chicago CV macro-F1 (transfer set):",
          round(bundle["transfer_f1"][bundle["best"]], 3))
    pois = load_pois("bengaluru")
    places = place_scores()

    g = pd.DataFrame([(a, b) for a in LAT for b in LON], columns=["lat", "lon"])
    gd = distance_features(g.lat.values, g.lon.values, pois)
    keep = ((gd["dist_bus_stop_km"] < 1.0) | (gd["dist_main_road_km"] < 0.5)).values
    cells = pd.concat([g, gd], axis=1)[keep].reset_index(drop=True)
    surf = build_surface(cells, bundle, places)
    cols = ["lat", "lon", "slot", "slot_name", "weekend", "p_risky", "ml_safety", "ml_anchored", "guard",
            "coverage", "safety", "band"]
    surf[cols].to_csv(OUT / "bengaluru_safety_surface.csv", index=False)
    print("cells:", len(cells), "| surface rows:", len(surf))
    print(surf.groupby("slot_name")[["ml_safety", "ml_anchored", "safety"]].mean().round(1))
    print(surf[surf.weekend == 0].groupby("slot_name").band.value_counts(normalize=True)
          .unstack().round(3))

    # street-level surface for routing (each road segment scored at its own location)
    ref = surf.groupby(["slot", "weekend"]).ml_safety.agg(["mean", "std"])
    ref.to_csv(OUT / "ml_reference_stats.csv")
    st = build_street_surface(bundle, places, pois, ref)
    print("street points:", len(st["safety"]), "| street safety mean / sd:",
          round(float(st["safety"].mean()), 1), "/", round(float(st["safety"].std()), 1))

    # agreement of the ML layer alone with the mid-review score at the 153 places
    pts = places.drop_duplicates("place_id")[["place_id", "latitude", "longitude"]]
    pd_ = distance_features(pts.latitude.values, pts.longitude.values, pois)
    base = pd.concat([pts.reset_index(drop=True).rename(columns={"latitude": "lat",
                                                                  "longitude": "lon"}), pd_], axis=1)
    pm = ml_safety(base, bundle).merge(places, on=["place_id", "slot", "weekend"])
    rho_all = spearmanr(pm.ml_safety, pm.safety_suitability_score)[0]
    rho_place = spearmanr(*pm.groupby("place_id")[["ml_safety", "safety_suitability_score"]]
                          .mean().values.T)[0]
    pd.DataFrame([{"rho_all_rows": rho_all, "rho_place_mean": rho_place, "n": len(pm)}]).to_csv(
        OUT / "bengaluru_agreement.csv", index=False)
    print(f"ML layer vs mid-review score: rho {rho_all:.3f} (rows), {rho_place:.3f} (places)")

    fig, axes = plt.subplots(2, 2, figsize=(12, 11), sharex=True, sharey=True)
    for row, (col, lab) in enumerate([("ml_anchored", "ML layer only (Chicago model, anchored)"),
                                      ("safety", "Final S(x,t) = C*kernel + (1-C)*ML")]):
        for j, (slot, title) in enumerate([(3, "12-16"), (0, "00-04")]):
            ax = axes[row, j]
            s = surf[(surf.slot == slot) & (surf.weekend == 0)]
            im = ax.scatter(s.lon, s.lat, c=s[col], cmap="RdYlGn", vmin=30, vmax=90, s=14,
                            marker="s", linewidths=0)
            p = places[(places.slot == slot) & (places.weekend == 0)]
            ax.scatter(p.longitude, p.latitude, c="k", s=5)
            ax.set_title(f"{lab}\nweekday {title}", fontsize=10)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Safety (0-100)")
    plt.savefig(FIG / "bengaluru_safety_surface.png", dpi=140, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    main()
