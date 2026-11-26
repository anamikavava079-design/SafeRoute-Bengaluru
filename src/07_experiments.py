"""Step 7 - Routing experiments on the real Bengaluru road graph.

1. Demo route: Majestic -> Koramangala at 2 PM and 3 AM (as in the mid-review demo).
2. Risk exposure vs extra distance over many random trips, for several beta values.
3. Sensitivity to the kernel bandwidth h (0.3 / 0.6 / 1.0 km).
4. ML-only surface vs final combined surface.

Run:  python src/07_experiments.py
"""
import importlib
import pickle

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd

import routing
from common import FIG, OUT, SLOTS, distance_features, load_pois

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

surface_mod = importlib.import_module("05_bengaluru_surface")
RNG = np.random.default_rng(7)
BETA_GRID = [0, 1, 2, 4, 8, 16, 32]
MAJESTIC, KORAMANGALA = (12.9767, 77.5713), (12.9352, 77.6245)


def demo():
    rows = []
    for slot, label in [(3, "2 PM (12-16)"), (0, "3 AM (00-04)")]:
        for r in routing.safe_routes(MAJESTIC, KORAMANGALA, slot):
            rows.append({"time": label, "colour": r["colour"], "beta": r["beta"],
                         "length_km": round(r["length_km"], 2), "safety": round(r["safety"], 1),
                         "band": r["band"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "demo_majestic_koramangala.csv", index=False)
    print(df.to_string(index=False))


def random_pairs(G, n, lo_km=3, hi_km=12):
    nodes = np.array(list(G.nodes))
    xy = np.array([[G.nodes[v]["y"], G.nodes[v]["x"]] for v in nodes])
    core = (np.abs(xy[:, 0] - 12.97) < 0.055) & (np.abs(xy[:, 1] - 77.60) < 0.055)
    nodes, xy = nodes[core], xy[core]
    pairs = []
    while len(pairs) < n:
        i, j = RNG.integers(len(nodes), size=2)
        d = np.hypot((xy[i, 0] - xy[j, 0]) * 111, (xy[i, 1] - xy[j, 1]) * 108.5)
        if lo_km <= d <= hi_km:
            pairs.append((nodes[i], nodes[j]))
    return pairs


def tradeoff(G, pairs, slot, column="safety", betas=BETA_GRID):
    """For each beta: route length and risk exposure, relative to beta = 0 (shortest)."""
    risk = routing.edge_risk(slot, 0, column)          # r = 1 - S/100, for reporting
    cost = routing.edge_cost_risk(slot, 0, column)     # relative risk, for the route cost
    for u, v, k, d in G.edges(keys=True, data=True):
        d["_r"] = risk.get((u, v, k), 0.5)
        d["_c"] = cost.get((u, v, k), 0.5)
    out = []
    for beta in betas:
        for u, v, k, d in G.edges(keys=True, data=True):
            d["_w"] = d["length"] * (1 + beta * d["_c"])
        for pid, (o, t) in enumerate(pairs):
            try:
                path = nx.shortest_path(G, o, t, weight="_w")
            except nx.NetworkXNoPath:
                continue
            L = R = 0.0
            for a, b in zip(path[:-1], path[1:]):
                d = min(G[a][b].values(), key=lambda x: x["_w"])
                L += d["length"]; R += d["length"] * d["_r"]
            out.append({"pair": pid, "beta": beta, "slot": SLOTS[slot], "length_km": L / 1000,
                        "exposure": R / 1000, "safety": 100 * (1 - R / L)})
    df = pd.DataFrame(out)
    base = df[df.beta == 0].set_index("pair")
    df["extra_dist_pct"] = 100 * (df.length_km / df.pair.map(base.length_km) - 1)
    df["exposure_cut_pct"] = 100 * (1 - df.exposure / df.pair.map(base.exposure))
    df["safety_gain"] = df.safety - df.pair.map(base.safety)
    return df


def main():
    G0 = routing.load_graph()
    print("road graph:", G0.number_of_nodes(), "nodes,", G0.number_of_edges(), "edges")
    print("\n== 1. Demo: Majestic -> Koramangala"); demo()

    print("\n== 2. Trade-off over random trips")
    G = routing.crop_graph()           # central Bengaluru, for the batch experiments
    print("experiment sub-graph:", G.number_of_nodes(), "nodes")
    pairs = random_pairs(G, 60)
    res = pd.concat([tradeoff(G, pairs, s) for s in (3, 0)])
    res.to_csv(OUT / "tradeoff_trips.csv", index=False)
    res["route_changed"] = (res.extra_dist_pct.abs() > 0.01) | (res.exposure_cut_pct.abs() > 0.01)
    summ = (res.groupby(["slot", "beta"])
            .agg(mean_length_km=("length_km", "mean"), mean_safety=("safety", "mean"),
                 mean_extra_dist_pct=("extra_dist_pct", "mean"),
                 mean_exposure_cut_pct=("exposure_cut_pct", "mean"),
                 mean_safety_gain=("safety_gain", "mean"),
                 share_trips_rerouted=("route_changed", "mean"))
            .round(2))
    summ.to_csv(OUT / "tradeoff_summary.csv"); print(summ.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for s, g in res.groupby("slot"):
        m = g.groupby("beta")[["extra_dist_pct", "exposure_cut_pct", "safety_gain"]].mean()
        ax[0].plot(m.extra_dist_pct, m.exposure_cut_pct, "o-", label=f"slot {s}")
        for b, row in m.iterrows():
            ax[0].annotate(f"β={b}", (row.extra_dist_pct, row.exposure_cut_pct), fontsize=7)
        ax[1].plot(m.index.astype(str), m.safety_gain, "o-", label=f"slot {s}")
    ax[0].set_xlabel("Extra distance vs shortest (%)"); ax[0].set_ylabel("Risk exposure cut (%)")
    ax[0].set_title("Mean over 60 trips"); ax[0].legend()
    ax[1].set_xlabel("β"); ax[1].set_ylabel("Safety gain (points)"); ax[1].set_title("Safety gain vs β")
    plt.tight_layout(); plt.savefig(FIG / "tradeoff.png", dpi=150); plt.close()

    print("\n== 3. Kernel bandwidth h sensitivity (beta = 4, 30 trips, 3 AM, street level)")
    places = surface_mod.place_scores()
    st = routing.load_street()
    lat, lon = st["keys"][:, 0] * st["round"], st["keys"][:, 1] * st["round"]
    original = st["safety"][:, 0].copy()          # column 0 = slot 00-04, weekday
    ml = st["ml_anchored"][:, 0]
    hrows = []
    for h in (0.3, 0.6, 1.0):
        g, c = surface_mod.kernel_layer(lat, lon, places, 0, 0, h)
        g = np.where(np.isnan(g), ml, g)
        st["safety"][:, 0] = c * g + (1 - c) * ml
        routing.edge_risk.cache_clear(); routing.edge_cost_risk.cache_clear()
        t = tradeoff(G, pairs[:30], 0, betas=[0, 4])
        t4 = t[t.beta == 4]
        hrows.append({"h_km": h, "mean_street_safety": st["safety"][:, 0].mean(),
                      "share_streets_covered(C>0.5)": (c > 0.5).mean(),
                      "mean_extra_dist_pct": t4.extra_dist_pct.mean(),
                      "mean_exposure_cut_pct": t4.exposure_cut_pct.mean(),
                      "mean_safety_gain": t4.safety_gain.mean()})
    st["safety"][:, 0] = original                 # restore h = 0.6
    routing.edge_risk.cache_clear(); routing.edge_cost_risk.cache_clear()
    hdf = pd.DataFrame(hrows).round(3); hdf.to_csv(OUT / "h_sensitivity.csv", index=False)
    print(hdf.to_string(index=False))

    print("\n== 4. ML-only surface vs combined surface (beta = 4, 30 trips, 3 AM)")
    comp = []
    for col in ("ml_anchored", "safety"):
        t = tradeoff(G, pairs[:30], 0, column=col, betas=[0, 4])
        t4 = t[t.beta == 4]
        comp.append({"surface": col, "mean_extra_dist_pct": t4.extra_dist_pct.mean(),
                     "mean_exposure_cut_pct": t4.exposure_cut_pct.mean(),
                     "mean_route_safety": t4.safety.mean(), "mean_safety_gain": t4.safety_gain.mean()})
    cdf = pd.DataFrame(comp).round(2); cdf.to_csv(OUT / "surface_comparison.csv", index=False)
    print(cdf.to_string(index=False))


if __name__ == "__main__":
    main()
