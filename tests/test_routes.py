"""Systematic check of the route search used by the app.

Every place in the app's dropdown is used as a source and as a destination, while cycling
through travel mode, the 6 time slots, weekday/weekend, detour limits and ranking rule.
Each result is checked against the rules the app promises.

Run from the project folder:   .venv\\Scripts\\python tests\\test_routes.py
"""
import math
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import routing  # noqa: E402

EARTH_R = 6371.0


def km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(h))


def app_places():
    """Exactly the list the app shows (same rules as app.landmarks())."""
    df = pd.read_csv(ROOT / "data" / "bengaluru_safe_places_midreview.csv")
    loc = df.groupby("locality")[["latitude", "longitude"]].mean()
    exact = pd.DataFrame({"latitude": [12.9767, 12.9352, 12.9719],
                          "longitude": [77.5713, 77.6245, 77.6412]},
                         index=["Majestic (KBS)", "Koramangala (Forum)", "Indiranagar 100ft Rd"])
    loc = loc.drop(index=["Majestic", "Koramangala", "Indiranagar"], errors="ignore")
    lm = pd.concat([exact, loc]).sort_index()
    w, s, e, n = routing.BBOX
    return lm[lm.latitude.between(s, n) & lm.longitude.between(w, e)]


def check(routes, src, dst, max_extra, rank_by):
    errs = []
    if not routes:
        return ["no route returned"]
    if not 1 <= len(routes) <= 3:
        errs.append(f"{len(routes)} routes")
    cols = [r["colour"] for r in routes]
    if cols != ["green", "gold", "red"][:len(routes)]:
        errs.append(f"colours {cols}")
    shortest = [r for r in routes if r["is_shortest"]]
    if len(shortest) != 1:
        errs.append("shortest route missing or duplicated")
    else:
        s = shortest[0]
        if any(r["length_km"] < s["length_km"] - 1e-6 for r in routes):
            errs.append("a route is shorter than the 'shortest'")
        if max_extra is not None and any(r["length_km"] > s["length_km"] * (1 + max_extra) + 1e-6
                                         for r in routes):
            errs.append("detour limit violated")
    key = (lambda r: -r["safety"]) if rank_by == "safety" else (lambda r: r["exposure"])
    if [key(r) for r in routes] != sorted(key(r) for r in routes):
        errs.append("routes not ranked by the chosen rule")
    for r in routes:
        if not (0 <= r["safety"] <= 100) or any(math.isnan(r[k]) for k in
                                                ("safety", "length_km", "exposure", "extra_pct")):
            errs.append("bad number")
        pts = routing.route_coords(r["path"])
        if len(pts) < 2:
            errs.append("empty path")
        elif km(pts[0], src) > 1.5 or km(pts[-1], dst) > 1.5:
            errs.append("route does not start/end near the chosen places")
    for i, a in enumerate(routes):            # genuinely different routes
        for b in routes[i + 1:]:
            G = routing._undirected()
            if min(1 - routing._overlap(G, a["path"], b["path"]),
                   1 - routing._overlap(G, b["path"], a["path"])) < routing.MIN_NOVELTY - 1e-9:
                errs.append("two routes are nearly the same road")
    return errs


def main():
    lm = app_places()
    names = list(lm.index)
    print(f"{len(names)} places in the dropdown")
    routing.load_graph(); routing.edge_index(); routing._undirected()
    trips = [(names[i], names[(i + 1) % len(names)]) for i in range(len(names))]
    trips += [("Yelahanka", "Bellandur"), ("Yeshwanthpur", "Whitefield"),
              ("Bannerghatta Road", "KR Puram"), ("Majestic (KBS)", "Koramangala (Forum)")]
    modes, limits, ranks = ["walk", "drive"], [0.20, 0.0, 0.35, 0.60, None], ["safety", "exposure"]
    fails, times = [], []
    for i, (a, b) in enumerate(trips):
        src, dst = tuple(lm.loc[a]), tuple(lm.loc[b])
        mode, slot, wk = modes[i % 2], i % 6, (i // 6) % 2
        lim, rank = limits[i % len(limits)], ranks[(i // 2) % 2]
        t0 = time.time()
        try:
            rs = routing.safe_routes(src, dst, slot, wk, mode=mode, max_extra=lim, rank_by=rank)
            errs = check(rs, src, dst, lim, rank)
        except Exception as exc:
            rs, errs = [], [f"EXCEPTION {type(exc).__name__}: {exc}"]
        dt = time.time() - t0
        times.append(dt)
        tag = "OK  " if not errs else "FAIL"
        print(f"{tag} {a:>22} -> {b:<22} {mode:5} slot{slot} wk{wk} lim={lim} {rank:8} "
              f"routes={len(rs)} {dt:5.1f}s {'; '.join(errs)}", flush=True)
        if errs:
            fails.append((a, b, errs))
    print(f"\n{len(trips) - len(fails)}/{len(trips)} trips passed | "
          f"time per trip: mean {sum(times) / len(times):.1f}s, max {max(times):.1f}s")
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
