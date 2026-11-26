"""Safe routing on the real Bengaluru road graph (OSMnx + NetworkX).

Edge cost (mid-review slide 4):   w(e) = length(e) * (1 + beta * c(e))
   c(e) = relative risk of the street at that hour: 0 for the safest 10 % of streets,
          1 for the riskiest 10 % (S scored at the street's own location)
Route safety                  :   Safety(P) = 100 * (1 - sum(l * r) / sum(l)),  r = 1 - S/100
beta = 0 -> shortest route, larger beta -> safer but longer.  Three distinct routes are
returned and coloured green (safest) / yellow / red (least safe).
"""
import pickle
from functools import lru_cache

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from sklearn.neighbors import BallTree

from common import OUT, RAW, SLOTS

BBOX = (77.47, 12.85, 77.76, 13.12)            # west, south, east, north
GRAPH_FILE = RAW / "bengaluru_drive.graphml"
BETAS = [0, 4, 16]
EXTRA_BETAS = [1, 2, 8, 32, 64]                # tried if the first three routes coincide
RISKY_BELOW = 52                               # same bands as the mid-review
COLOURS = ["green", "gold", "red"]


GRAPH_PICKLE = RAW / "bengaluru_drive.pkl"


@lru_cache(maxsize=1)
def load_graph():
    if GRAPH_PICKLE.exists():                      # fast path (a few seconds)
        with open(GRAPH_PICKLE, "rb") as f:
            return pickle.load(f)
    if GRAPH_FILE.exists():
        G = ox.load_graphml(GRAPH_FILE)
    else:
        G = ox.graph_from_bbox(BBOX, network_type="drive", simplify=True)
        ox.save_graphml(G, GRAPH_FILE)
    with open(GRAPH_PICKLE, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    return G


def crop_graph(lat_c=12.97, lon_c=77.60, half_deg=0.08):
    """Central Bengaluru sub-graph (used by the batch experiments for speed)."""
    G = load_graph()
    keep = [n for n, d in G.nodes(data=True)
            if abs(d["y"] - lat_c) <= half_deg and abs(d["x"] - lon_c) <= half_deg]
    H = G.subgraph(keep).copy()
    big = max(nx.strongly_connected_components(H), key=len)
    return H.subgraph(big).copy()


@lru_cache(maxsize=1)
def load_surface():
    return pd.read_csv(OUT / "bengaluru_safety_surface.csv")


STREET_FILE = OUT / "bengaluru_street_safety.pkl"


@lru_cache(maxsize=1)
def load_street():
    with open(STREET_FILE, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def edge_index():
    """Edge list + the street-surface point of each edge (its own rounded midpoint)."""
    G = load_graph()
    st = load_street()
    lookup = {tuple(k): i for i, k in enumerate(st["keys"])}
    edges = [(u, v, k) for u, v, k in G.edges(keys=True)]
    mid = np.array([[(G.nodes[u]["y"] + G.nodes[v]["y"]) / 2,
                     (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2] for u, v, _ in edges])
    keys = np.round(mid / st["round"]).astype(np.int64)
    idx = np.array([lookup[tuple(k)] for k in keys])
    return edges, idx


@lru_cache(maxsize=24)
def edge_risk(slot: int, weekend: int, column: str = "safety") -> dict:
    """r(e) = 1 - S/100 for every edge, S scored at the edge's own location.
    Used to REPORT route safety on the 0-100 scale."""
    st = load_street()
    edges, idx = edge_index()
    r = 1 - st[column][idx, slot * 2 + weekend] / 100
    return dict(zip(edges, r.astype(float)))


@lru_cache(maxsize=24)
def edge_cost_risk(slot: int, weekend: int, column: str = "safety") -> dict:
    """Relative risk used in the routing COST: 0 for the safest 10 % of streets at this
    hour, 1 for the riskiest 10 %, linear in between. Without this every street has
    r >= 0.3, so detours never pay off and beta has almost no effect."""
    st = load_street()
    edges, idx = edge_index()
    s = st[column][:, slot * 2 + weekend]
    hi, lo = np.percentile(s, 90), np.percentile(s, 10)
    c = np.clip((hi - s[idx]) / (hi - lo), 0, 1)
    return dict(zip(edges, c.astype(float)))


MIN_NOVELTY = 0.20      # a middle route must differ from the others on >= 20 % of its length


def _trip_subgraph(G, src, dst, pad_deg=0.02):
    """Nodes inside the trip's bounding box, padded by 30 % of its size + ~2 km."""
    lat0, lat1 = sorted((src[0], dst[0]))
    lon0, lon1 = sorted((src[1], dst[1]))
    pl = 0.3 * (lat1 - lat0) + pad_deg
    pn = 0.3 * (lon1 - lon0) + pad_deg
    keep = [n for n, d in G.nodes(data=True)
            if lat0 - pl <= d["y"] <= lat1 + pl and lon0 - pn <= d["x"] <= lon1 + pn]
    return G.subgraph(keep)


def _overlap(G, a, b):
    """Share of path a's length that is also on path b."""
    eb = {frozenset(e) for e in zip(b[:-1], b[1:])}
    tot = same = 0.0
    for u, v in zip(a[:-1], a[1:]):
        L = min(d["length"] for d in G[u][v].values())
        tot += L
        if frozenset((u, v)) in eb:
            same += L
    return same / max(tot, 1e-9)


def _path_stats(G, path, risk):
    L = R = 0.0
    for u, v in zip(path[:-1], path[1:]):
        k, d = min(G[u][v].items(), key=lambda kv: kv[1]["length"])
        L += d["length"]
        R += d["length"] * risk[(u, v, k)]
    return L, R


def safe_routes(src, dst, slot: int, weekend: int = 0, mode: str = "drive",
                betas=BETAS, column: str = "safety", max_extra=0.20, rank_by="safety"):
    """Three genuinely different routes from src to dst (lat, lon).

    max_extra : longest allowed detour as a fraction of the shortest route (0.20 = +20 %);
                None = no limit. This is the "small extra distance" of the objective.
    rank_by   : "safety"   -> green = highest average safety per km
                "exposure" -> green = lowest total risk exposure  E = sum(length * r)
    """
    G = load_graph()
    if mode == "walk":
        G = _undirected()
    risk = edge_risk(slot, weekend, column)
    risk = {**{(v, u, k): r for (u, v, k), r in risk.items()}, **risk}   # both directions
    cost = edge_cost_risk(slot, weekend, column)
    cost = {**{(v, u, k): r for (u, v, k), r in cost.items()}, **cost}
    o = ox.distance.nearest_nodes(G, src[1], src[0])
    t = ox.distance.nearest_nodes(G, dst[1], dst[0])
    if o == t:                                    # both points snap to the same junction
        return []
    G = _trip_subgraph(G, src, dst)               # only the area around the trip: much faster

    def make(path, how):
        L, R = _path_stats(G, path, risk)
        return {"beta": how, "path": path, "length_km": L / 1000,
                "safety": 100 * (1 - R / max(L, 1e-9)), "exposure": R / 1000}

    # 1) candidates: a range of beta values ...
    cands, seen = [], set()
    for beta in sorted(set(betas) | set(EXTRA_BETAS)):
        def w(u, v, data, beta=beta):
            return min(d["length"] * (1 + beta * cost.get((u, v, k), 0.5))
                       for k, d in data.items())
        try:
            path = nx.shortest_path(G, o, t, weight=w)
        except nx.NetworkXNoPath:
            return []
        if tuple(path) not in seen:
            seen.add(tuple(path))
            cands.append(make(path, beta))
    # ... plus the route with the lowest TOTAL exposure, sum(length * r)
    def w_exp(u, v, data):
        return min(d["length"] * risk.get((u, v, k), 0.5) for k, d in data.items())
    path = nx.shortest_path(G, o, t, weight=w_exp)
    if tuple(path) not in seen:
        cands.append(make(path, "min-exposure"))

    shortest = min(cands, key=lambda r: r["length_km"])
    limit = None if max_extra is None else shortest["length_km"] * (1 + max_extra)

    def ok(c):
        return limit is None or c["length_km"] <= limit + 1e-9

    def better(c):   # sort key: best first under the chosen criterion
        return -c["safety"] if rank_by == "safety" else c["exposure"]

    def novelty(c, kept):
        # checked in BOTH directions: a short route lying almost entirely inside a longer
        # one would otherwise look like "the same road twice" on the map
        return min(min(1 - _overlap(G, c["path"], r["path"]), 1 - _overlap(G, r["path"], c["path"]))
                   for r in kept)

    # 2) shortest + the best routes within the distance limit that are genuinely different
    #    (>= 20 % of their length on roads the other routes do not use)
    routes = [shortest]
    for c in sorted(filter(ok, cands), key=better):
        if len(routes) < 3 and c is not shortest and novelty(c, routes) >= MIN_NOVELTY:
            routes.append(c)

    # 3) still fewer than 3? penalty method: roads already used cost more, which pushes the
    #    search onto a genuinely different path. Strong safety weight first, then weaker
    #    ones (shorter detours) so that an alternative within the distance limit is found.
    for beta, penalty in ((4, 1.5), (1, 1.5), (0, 1.5), (4, 2.5), (1, 2.5), (0, 2.5), (0, 4.0)):
        if len(routes) == 3:
            break
        used = {frozenset(e) for r in routes for e in zip(r["path"][:-1], r["path"][1:])}

        def w(u, v, data, b=beta, p=penalty):
            f = p if frozenset((u, v)) in used else 1.0
            return f * min(d["length"] * (1 + b * cost.get((u, v, k), 0.5))
                           for k, d in data.items())
        alt = make(nx.shortest_path(G, o, t, weight=w), f"{beta}+penalty{penalty}")
        if ok(alt) and novelty(alt, routes) >= MIN_NOVELTY:
            routes.append(alt)

    routes.sort(key=better)
    for r, c in zip(routes, COLOURS):
        r["colour"] = c
        r["band"] = ("Risky" if r["safety"] < RISKY_BELOW else
                     "Moderate" if r["safety"] < 72 else "Safe")
        r["extra_pct"] = 100 * (r["length_km"] / max(shortest["length_km"], 1e-9) - 1)
        r["exposure_change_pct"] = 100 * (r["exposure"] / max(shortest["exposure"], 1e-9) - 1)
        r["is_shortest"] = r is shortest
    return routes


@lru_cache(maxsize=1)
def _undirected():
    return load_graph().to_undirected()


def route_coords(path):
    G = load_graph()
    return [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in path]


def all_risky(routes):
    return bool(routes) and all(r["safety"] < RISKY_BELOW for r in routes)


SLOT_OF_HOUR = {h: h // 4 for h in range(24)}
SLOT_NAMES = dict(enumerate(SLOTS))
