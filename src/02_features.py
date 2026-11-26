"""Step 2 - Build the Chicago modelling table.

Unit of analysis: 500 m x 500 m grid cell  x  4-hour time slot  x  weekday/weekend.

Target (2024): severity-weighted rate of women-safety incidents in that cell/slot,
               per 100 days of that day type  ->  label Safe / Moderate / Risky.
Features     : lat/lon of the cell centre, distances to 11 place types (OSM),
               multi-scale ring counts, time-of-day, weekend, and the 2023 history
               of the cell (no leakage: history is from the year BEFORE the target).

Run:  python src/02_features.py
"""
import numpy as np
import pandas as pd

from common import PROC, RAW, SLOTS, distance_features, load_pois, time_features

CELL_M = 500
KDE_H_M = 600            # same bandwidth idea as the mid-review (Galbrun et al.)
SEVERITY = {             # weights: sexual / stalking / kidnapping count more
    "CRIMINAL SEXUAL ASSAULT": 3, "SEX OFFENSE": 3, "STALKING": 3, "KIDNAPPING": 3,
    "ROBBERY": 2, "ASSAULT": 1, "BATTERY": 1,
}
LAT0, LON0 = 41.84, -87.73                        # local projection origin
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(LAT0))


def to_xy(lat, lon):
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


def to_latlon(x, y):
    return y / M_PER_DEG_LAT + LAT0, x / M_PER_DEG_LON + LON0


def main():
    cr = pd.read_csv(RAW / "chicago_crimes_2023_2024.csv", parse_dates=["date"])
    cr = cr[cr.latitude.between(41.6, 42.1) & cr.longitude.between(-88.0, -87.5)]
    cr["year"] = cr.date.dt.year
    cr["slot"] = cr.date.dt.hour // 4
    cr["weekend"] = (cr.date.dt.day_of_week >= 5).astype(int)
    cr["w"] = cr.primary_type.map(SEVERITY).fillna(1)
    x, y = to_xy(cr.latitude.values, cr.longitude.values)
    cr["cx"], cr["cy"] = np.floor(x / CELL_M).astype(int), np.floor(y / CELL_M).astype(int)
    print("incidents per year:\n", cr.groupby(["year", "primary_type"]).size().unstack(0))

    # ---- universe of cells: every cell with at least one incident in 2023-24
    cells = cr[["cx", "cy"]].drop_duplicates().reset_index(drop=True)
    cx_m, cy_m = (cells.cx + 0.5) * CELL_M, (cells.cy + 0.5) * CELL_M
    cells["lat"], cells["lon"] = to_latlon(cx_m.values, cy_m.values)
    print("cells:", len(cells))

    # ---- 2023 KDE density at each cell centre (history feature)
    h23 = cr[cr.year == 2023]
    hx, hy = to_xy(h23.latitude.values, h23.longitude.values)
    from sklearn.neighbors import KernelDensity
    kde = KernelDensity(bandwidth=KDE_H_M).fit(np.c_[hx, hy], sample_weight=h23.w.values)
    cells["kde_2023"] = np.exp(kde.score_samples(np.c_[cx_m, cy_m])) * 1e6 * len(h23) / 1000

    # ---- distance + ring features (OpenStreetMap)
    pois = load_pois("chicago")
    dist = distance_features(cells.lat.values, cells.lon.values, pois)
    cells = pd.concat([cells, dist], axis=1)

    # ---- expand to cell x slot x day-type
    grid = cells.merge(pd.DataFrame({"slot": range(len(SLOTS))}), how="cross")
    grid = grid.merge(pd.DataFrame({"weekend": [0, 1]}), how="cross")

    days = {}  # number of weekday / weekend days per year
    for yr in (2023, 2024):
        d = pd.date_range(f"{yr}-01-01", f"{yr}-12-31")
        days[(yr, 0)], days[(yr, 1)] = int((d.day_of_week < 5).sum()), int((d.day_of_week >= 5).sum())

    for yr in (2023, 2024):
        agg = (cr[cr.year == yr].groupby(["cx", "cy", "slot", "weekend"]).w.sum()
               .rename(f"score_{yr}").reset_index())
        grid = grid.merge(agg, on=["cx", "cy", "slot", "weekend"], how="left")
        grid[f"score_{yr}"] = grid[f"score_{yr}"].fillna(0)
        ndays = np.where(grid.weekend == 1, days[(yr, 1)], days[(yr, 0)])
        grid[f"rate_{yr}"] = grid[f"score_{yr}"] / ndays * 100   # per 100 days

    grid["hist_rate_2023"] = grid["rate_2023"]
    grid = pd.concat([grid, time_features(grid.slot.values, grid.weekend.values).drop(columns="weekend")], axis=1)

    # ---- targets (2024)
    grid["risk_rate_2024"] = grid["rate_2024"]
    q40, q80 = grid.rate_2024.quantile([0.40, 0.80])
    grid["safety_label"] = np.select(
        [grid.rate_2024 <= q40, grid.rate_2024 <= q80], ["Safe", "Moderate"], "Risky")
    # spatial block (2 km x 2 km) for GroupKFold -> test cells are never neighbours of train cells
    grid["block"] = (grid.cx // 4).astype(str) + "_" + (grid.cy // 4).astype(str)
    grid["slot_name"] = grid.slot.map(dict(enumerate(SLOTS)))

    grid = grid.drop(columns=["score_2023", "score_2024", "rate_2023"])
    grid.to_csv(PROC / "chicago_model_table.csv", index=False)
    print(f"thresholds: Safe <= {q40:.2f} < Moderate <= {q80:.2f} < Risky (per 100 days)")
    print(grid.safety_label.value_counts())
    print("rows:", len(grid), "cols:", grid.shape[1], "blocks:", grid.block.nunique())


if __name__ == "__main__":
    main()
