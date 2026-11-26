"""Step 8 - Does the app meet the objective?

Objective (mid-review slide 7): recommend the route that minimises a woman's exposure to
risk for a SMALL extra distance.

For 30 random trips (3-12 km, central Bengaluru), afternoon and night, we run the app's
own route search with a +20 % detour limit and compare its green route with the shortest
route, under both ranking rules:
  * "safety"   : green = highest average safety per km
  * "exposure" : green = lowest total exposure, E = sum(length * r), r = 1 - S/100

Run:  python src/08_objective_experiment.py
"""
import importlib

import numpy as np
import pandas as pd

import routing
from common import OUT, SLOTS

exp7 = importlib.import_module("07_experiments")
MAX_EXTRA = 0.20


def main():
    G = routing.crop_graph()                      # central Bengaluru, for speed
    pairs = exp7.random_pairs(G, 30)              # same random trips generator as step 7
    rows = []
    for pid, (o, t) in enumerate(pairs):
        src = (G.nodes[o]["y"], G.nodes[o]["x"])
        dst = (G.nodes[t]["y"], G.nodes[t]["x"])
        for slot in (3, 0):                       # 12-16 h and 00-04 h
            for rank in ("safety", "exposure"):
                rs = routing.safe_routes(src, dst, slot, 0, mode="drive",
                                         max_extra=MAX_EXTRA, rank_by=rank)
                if not rs:
                    continue
                g = rs[0]                         # the green (recommended) route
                rows.append({"pair": pid, "slot": SLOTS[slot], "rank_by": rank,
                             "green_is_shortest": g["is_shortest"],
                             "extra_pct": g["extra_pct"],
                             "safety_gain": g["safety"] - next(r for r in rs if r["is_shortest"])["safety"],
                             "exposure_change_pct": g["exposure_change_pct"],
                             "n_routes": len(rs)})
        print(f"  trip {pid + 1}/30 done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "objective_trips.csv", index=False)
    # per slot and ranking rule: how often the green route is a detour, its cost and its gain
    summ = (df.assign(detour=~df.green_is_shortest)
            .groupby(["slot", "rank_by"])
            .agg(trips=("pair", "count"),
                 share_with_safer_detour=("detour", "mean"),
                 mean_extra_pct=("extra_pct", "mean"),
                 mean_safety_gain=("safety_gain", "mean"),
                 mean_exposure_change_pct=("exposure_change_pct", "mean"),
                 share_exposure_reduced=("exposure_change_pct", lambda s: (s < -0.5).mean()),
                 mean_routes_shown=("n_routes", "mean"))
            .round(3))
    summ.to_csv(OUT / "objective_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
