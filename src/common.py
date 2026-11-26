"""Shared helpers: paths, POI loading and distance-feature computation.

The same functions build features for Chicago grid cells and for Bengaluru places,
so a model trained on the transferable features can score Bengaluru directly.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
for p in (PROC, OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)

EARTH_R_KM = 6371.0088

# Place types we measure distance to (OpenStreetMap, same tags in both cities).
# The first 7 replace the mid-review's 10 one-hot place categories:
#   women_police_station, police_station -> police
#   govt_hospital, private_hospital      -> hospital
#   metro_station -> transit_station, mall -> mall, pharmacy_24x7 -> pharmacy,
#   bank_atm -> bank_atm, fire_station -> fire_station
#   (safety_island has no OpenStreetMap equivalent in either city)
# The other 7 describe the surroundings (activity, isolation, risk sources).
CATEGORY_CATS = ["police", "hospital", "transit_station", "mall", "pharmacy", "bank_atm",
                 "fire_station"]
CONTEXT_CATS = ["bus_stop", "open_24x7", "fuel", "alcohol", "school_college", "park",
                "main_road"]
POI_CATS = CATEGORY_CATS + CONTEXT_CATS
POI_LABELS = {
    "police": "Police station", "hospital": "Hospital / clinic",
    "transit_station": "Metro / train station", "mall": "Mall", "pharmacy": "Pharmacy",
    "bank_atm": "Bank / ATM", "fire_station": "Fire station", "bus_stop": "Bus stop",
    "open_24x7": "24x7 place", "fuel": "Fuel station", "alcohol": "Bar / liquor shop",
    "school_college": "School / college", "park": "Park", "main_road": "Main road",
}
RINGS_M = [250, 500, 1000, 2000]          # radii for the multi-scale "ring" counts
BINARY_RADIUS_KM = 0.5                    # old-style 0/1 flag = "within 500 m"

# 6 four-hour time slots (the old project used 5 sample hours)
SLOTS = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]


def load_pois(city: str) -> dict:
    pois = {}
    for c in POI_CATS:
        pts = np.array(json.loads((RAW / f"osm_{city}_{c}.json").read_text()), dtype=float)
        pois[c] = pts.reshape(-1, 2)
    return pois


def distance_features(lat: np.ndarray, lon: np.ndarray, pois: dict) -> pd.DataFrame:
    """Nearest distance (km) and ring counts for every POI category."""
    q = np.radians(np.c_[lat, lon])
    feats = {}
    for c in POI_CATS:
        pts = pois[c]
        if len(pts) == 0:
            feats[f"dist_{c}_km"] = np.full(len(lat), 10.0)
            for r in RINGS_M:
                feats[f"n_{c}_{r}m"] = np.zeros(len(lat))
            continue
        tree = BallTree(np.radians(pts), metric="haversine")
        d, _ = tree.query(q, k=1)
        feats[f"dist_{c}_km"] = np.minimum(d[:, 0] * EARTH_R_KM, 10.0)  # cap at 10 km
        for r in RINGS_M:
            feats[f"n_{c}_{r}m"] = tree.query_radius(q, r=r / 1000 / EARTH_R_KM,
                                                     count_only=True).astype(float)
    df = pd.DataFrame(feats)
    for c in POI_CATS:   # old-style binary flags, kept only for the ablation study
        df[f"bin_{c}"] = (df[f"dist_{c}_km"] <= BINARY_RADIUS_KM).astype(int)
    return df


def time_features(slot_idx: np.ndarray, weekend: np.ndarray) -> pd.DataFrame:
    centre_hour = slot_idx * 4 + 2
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * centre_hour / 24),
        "hour_cos": np.cos(2 * np.pi * centre_hour / 24),
        "is_night": np.isin(slot_idx, [0, 5]).astype(int),
        "weekend": weekend.astype(int),
    })


def feature_columns(kind: str) -> list:
    """kind: 'distance' (new), 'binary' (old style), 'rings' (ring counts only)."""
    if kind == "distance":
        return [f"dist_{c}_km" for c in POI_CATS]
    if kind == "binary":
        return [f"bin_{c}" for c in POI_CATS]
    if kind == "rings":
        return [f"n_{c}_{r}m" for c in POI_CATS for r in RINGS_M]
    raise ValueError(kind)


TIME_COLS = ["hour_sin", "hour_cos", "is_night", "weekend"]
LATLON_COLS = ["lat", "lon"]
HISTORY_COLS = ["hist_rate_2023", "kde_2023"]
