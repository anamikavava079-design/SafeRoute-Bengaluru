"""Extra figures for the final report and slides (all drawn from the project's own data).

Run from src:  python report_figures.py
"""
import matplotlib
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch

import routing
from common import FIG, OUT, RAW

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
BLUE, RED, GREY = "#1F4E79", "#B5132B", "#5a5a5a"


def pipeline():
    steps = [("Chicago Crimes\n2023-24\n(lat/long)", "#DCE8F5"),
             ("500 m grid x\n6 slots x\nweekday/weekend", "#DCE8F5"),
             ("14 distances +\nring counts\n(OpenStreetMap)", "#DCE8F5"),
             ("LR, RF, XGBoost,\nMLP, 1D-CNN\n(spatial CV)", "#DCE8F5"),
             ("Score 45,940\nBengaluru street\npoints", "#FCE4E8"),
             ("+ 153 surveyed\nplaces (kernel)\n-> safety S", "#FCE4E8"),
             ("Real-road routing\n(OSMnx + Dijkstra)\n3 routes", "#E3F4E6"),
             ("Streamlit app\ngreen / yellow /\nred", "#E3F4E6")]
    fig, ax = plt.subplots(figsize=(13, 2.2))
    ax.set_xlim(0, len(steps) * 1.6); ax.set_ylim(0.2, 1.6); ax.axis("off")
    for i, (t, c) in enumerate(steps):
        x = i * 1.6 + 0.1
        ax.add_patch(FancyBboxPatch((x, 0.25), 1.3, 1.1, boxstyle="round,pad=0.03,rounding_size=0.08",
                                    fc=c, ec=BLUE, lw=1.2))
        ax.text(x + 0.65, 0.8, t, ha="center", va="center", fontsize=9.2, color="#13263d")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.5, 0.8), xytext=(x + 1.33, 0.8),
                        arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6))
    ax.text(0.1, 1.48, "Chicago (training, common dataset)", color=BLUE, fontsize=9.5, weight="bold")
    ax.text(6.5, 1.48, "Bengaluru (application)", color=RED, fontsize=9.5, weight="bold")
    plt.tight_layout(); plt.savefig(FIG / "report_pipeline.png", dpi=170); plt.close()


def chicago_eda():
    cr = pd.read_csv(RAW / "chicago_crimes_2023_2024.csv", parse_dates=["date"])
    cr = cr[cr.latitude.between(41.6, 42.1) & cr.longitude.between(-88.0, -87.5)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    h = cr.date.dt.hour.value_counts().sort_index()
    ax[0].bar(h.index, h.values, color=BLUE)
    ax[0].set_xlabel("Hour of day"); ax[0].set_ylabel("Incidents (2023-24)")
    ax[0].set_title("Women-safety incidents by hour (non-domestic)"); ax[0].set_xticks(range(0, 24, 2))
    s = cr.sample(25000, random_state=0)
    sev = s.primary_type.isin(["CRIMINAL SEXUAL ASSAULT", "SEX OFFENSE", "STALKING", "KIDNAPPING"])
    ax[1].scatter(s.longitude[~sev], s.latitude[~sev], s=0.6, c="#9db6d3", label="assault / battery / robbery")
    ax[1].scatter(s.longitude[sev], s.latitude[sev], s=3, c=RED, label="sexual offence / stalking / kidnapping")
    ax[1].set_title("Incident locations (25,000 sample)"); ax[1].set_xlabel("Longitude"); ax[1].set_ylabel("Latitude")
    ax[1].legend(fontsize=7.5, markerscale=4, loc="lower left")
    ax[1].set_xticks([-87.9, -87.8, -87.7, -87.6])
    plt.tight_layout(); plt.savefig(FIG / "report_chicago_eda.png", dpi=160); plt.close()


def demo_routes():
    G = routing.load_graph()
    src, dst = (12.9767, 77.5713), (12.9352, 77.6245)
    st = routing.load_street()
    edges, idx = routing.edge_index()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6))
    lat0, lat1, lon0, lon1 = 12.915, 12.995, 77.555, 77.645
    sel = [i for i, (u, v, k) in enumerate(edges)
           if lat0 <= G.nodes[u]["y"] <= lat1 and lon0 <= G.nodes[u]["x"] <= lon1]
    segs = [[(G.nodes[edges[i][0]]["x"], G.nodes[edges[i][0]]["y"]),
             (G.nodes[edges[i][1]]["x"], G.nodes[edges[i][1]]["y"])] for i in sel]
    for ax, (hour, slot, title) in zip(axes, [(14, 3, "2 PM (12-16), weekday"), (3, 0, "3 AM (00-04), weekday")]):
        s = st["safety"][idx[sel], slot * 2]
        lc = LineCollection(segs, array=s, cmap="RdYlGn", norm=plt.Normalize(45, 80), linewidths=0.6)
        ax.add_collection(lc)
        rs = routing.safe_routes(src, dst, slot, 0, mode="walk", max_extra=0.50, rank_by="safety")
        width = {"red": 6.5, "gold": 4.5, "green": 2.6}
        for r in reversed(rs):
            pts = routing.route_coords(r["path"])
            ax.plot([p[1] for p in pts], [p[0] for p in pts], color=r["colour"], lw=width[r["colour"]],
                    solid_capstyle="round",
                    label=f"{r['colour'].replace('gold', 'yellow').title()}: {r['length_km']:.2f} km, "
                          f"safety {r['safety']:.1f}")
        ax.plot(src[1], src[0], "o", ms=9, mfc="#1d4ed8", mec="white"); ax.plot(dst[1], dst[0], "s", ms=9,
                                                                               mfc="black", mec="white")
        ax.set_xlim(lon0, lon1); ax.set_ylim(lat0, lat1); ax.set_aspect(1 / np.cos(np.radians(12.95)))
        ax.set_title(f"Majestic -> Koramangala, walk, {title}\n(detour limit 50 %)", fontsize=10.5)
        h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], fontsize=8.5, loc="lower right")
        ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(lc, ax=axes, shrink=0.75, pad=0.01); cb.set_label("Street safety S (0-100)")
    plt.savefig(FIG / "report_demo_routes.png", dpi=160, bbox_inches="tight"); plt.close()


def objective():
    o = pd.read_csv(OUT / "objective_summary.csv")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    labels = ["12-16\nsafety/km", "12-16\nexposure", "00-04\nsafety/km", "00-04\nexposure"]
    order = [("12-16", "safety"), ("12-16", "exposure"), ("00-04", "safety"), ("00-04", "exposure")]
    rows = [o[(o.slot == s) & (o.rank_by == r)].iloc[0] for s, r in order]
    cols = [BLUE, "#2E8B57", BLUE, "#2E8B57"]
    for a, key, t in zip(ax, ["mean_extra_pct", "mean_safety_gain", "mean_exposure_change_pct"],
                         ["Extra distance vs shortest (%)", "Safety gain (points)", "Total exposure change (%)"]):
        vals = [r[key] for r in rows]
        a.bar(labels, vals, color=cols); a.axhline(0, color="black", lw=0.8); a.set_title(t, fontsize=10)
        for i, v in enumerate(vals):
            a.text(i, v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}", ha="center",
                   va="bottom" if v >= 0 else "top", fontsize=8.5)
        a.tick_params(axis="x", labelsize=8)
        lo, hi = min(0, min(vals)), max(0, max(vals))
        a.set_ylim(lo - 0.18 * (hi - lo) - 0.01, hi + 0.18 * (hi - lo) + 0.01)
    fig.suptitle("30 random trips, detour limit +20 %: green route vs shortest, by ranking rule", fontsize=11)
    plt.tight_layout(); plt.savefig(FIG / "report_objective.png", dpi=160); plt.close()


if __name__ == "__main__":
    pipeline(); chicago_eda(); objective(); demo_routes()
    print("figures written to", FIG)
