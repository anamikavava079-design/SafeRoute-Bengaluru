"""Step 1 - Download raw data.

* Chicago Crimes 2001-Present (City of Chicago Data Portal, ijzp-q8t2): the common
  dataset used by Galbrun et al. (2016), Biswas et al. (2021) and Bose et al. (2026).
  We take the women-safety-relevant, non-domestic (public-space) incidents for 2023-2024
  that carry latitude/longitude.
* OpenStreetMap points of interest (Overpass API) for Chicago AND Bengaluru, so the
  distance features are built from the same source in both cities.

Run:  python src/01_download.py
"""
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "SafeRoute-student-ml-project/1.0"}

# ----------------------------------------------------------------------------- crimes
CRIME_TYPES = [
    "CRIMINAL SEXUAL ASSAULT", "SEX OFFENSE", "STALKING", "KIDNAPPING",
    "ASSAULT", "BATTERY", "ROBBERY",
]
SODA = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"


def download_crimes():
    out = RAW / "chicago_crimes_2023_2024.csv"
    if out.exists():
        print("crimes already downloaded:", out)
        return
    types = ",".join(f"'{t}'" for t in CRIME_TYPES)
    where = (f"primary_type in({types}) AND year between 2023 and 2024 "
             "AND domestic = false AND latitude IS NOT NULL")
    cols = "id,date,primary_type,description,location_description,arrest,latitude,longitude"
    chunks, offset, page = [], 0, 50000
    while True:
        params = {"$select": cols, "$where": where, "$order": "id",
                  "$limit": page, "$offset": offset}
        r = requests.get(SODA, params=params, headers=HEADERS, timeout=300)
        r.raise_for_status()
        lines = r.text.splitlines()
        body = lines[1:]
        if offset == 0:
            chunks.append(lines[0])
        chunks.extend(body)
        print(f"  crimes offset {offset}: {len(body)} rows")
        if len(body) < page:
            break
        offset += page
    out.write_text("\n".join(chunks) + "\n", encoding="utf-8")
    print("saved", out, len(chunks) - 1, "rows")


# ----------------------------------------------------------------------------- OSM
BBOX = {  # south, west, north, east
    "chicago": (41.64, -87.94, 42.03, -87.52),
    "bengaluru": (12.83, 77.45, 13.14, 77.78),
}

# category -> Overpass selectors (nodes + ways/relations reduced to their centre)
POI_QUERIES = {
    "police": ['nwr["amenity"="police"]'],
    "hospital": ['nwr["amenity"~"^(hospital|clinic)$"]'],
    "transit_station": ['nwr["railway"~"^(station|halt)$"]', 'nwr["public_transport"="station"]'],
    "bus_stop": ['node["highway"="bus_stop"]'],
    "open_24x7": ['nwr["opening_hours"="24/7"]'],
    "pharmacy": ['nwr["amenity"="pharmacy"]'],
    "fuel": ['nwr["amenity"="fuel"]'],
    "alcohol": ['nwr["amenity"~"^(bar|pub|nightclub)$"]', 'nwr["shop"="alcohol"]'],
    "school_college": ['nwr["amenity"~"^(school|college|university)$"]'],
    "park": ['nwr["leisure"="park"]'],
    "mall": ['nwr["shop"~"^(mall|department_store)$"]'],
    "bank_atm": ['nwr["amenity"~"^(bank|atm)$"]'],
    "fire_station": ['nwr["amenity"="fire_station"]'],
}
MAIN_ROAD = 'way["highway"~"^(trunk|primary|secondary)$"]'
OVERPASS = "https://overpass-api.de/api/interpreter"


def overpass(query: str) -> dict:
    for attempt in range(5):
        r = requests.post(OVERPASS, data={"data": query}, headers=HEADERS, timeout=600)
        if r.status_code == 200:
            return r.json()
        print(f"    overpass HTTP {r.status_code}, retry in {20 * (attempt + 1)} s")
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()


def download_osm(city: str):
    s, w, n, e = BBOX[city]
    bb = f"({s},{w},{n},{e})"
    for cat, sels in POI_QUERIES.items():
        out = RAW / f"osm_{city}_{cat}.json"
        if out.exists():
            continue
        body = "".join(f"{sel}{bb};" for sel in sels)
        q = f"[out:json][timeout:300];({body});out center;"
        data = overpass(q)
        pts = []
        for el in data["elements"]:
            lat = el.get("lat", el.get("center", {}).get("lat"))
            lon = el.get("lon", el.get("center", {}).get("lon"))
            if lat is not None:
                pts.append([lat, lon])
        out.write_text(json.dumps(pts))
        print(f"  {city} {cat}: {len(pts)} points")
        time.sleep(3)
    # main roads: keep every vertex so 'distance to main road' is accurate
    out = RAW / f"osm_{city}_main_road.json"
    if not out.exists():
        data = overpass(f"[out:json][timeout:300];{MAIN_ROAD}{bb};out geom;")
        pts = [[g["lat"], g["lon"]] for el in data["elements"] for g in el.get("geometry", [])]
        out.write_text(json.dumps(pts))
        print(f"  {city} main_road: {len(pts)} vertices")
        time.sleep(3)


if __name__ == "__main__":
    print("Downloading Chicago crimes ...")
    download_crimes()
    for c in BBOX:
        print("Downloading OSM POIs for", c, "...")
        download_osm(c)
    print("done")
