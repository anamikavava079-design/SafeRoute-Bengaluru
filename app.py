"""SafeRoute Bengaluru - demo app.

Run from this folder:
    .venv\\Scripts\\streamlit run app.py
"""
import sys
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, str(Path(__file__).parent / "src"))
import routing  # noqa: E402
from common import ROOT, SLOTS  # noqa: E402

st.set_page_config(page_title="SafeRoute Bengaluru", page_icon="🛡️", layout="wide")

# ----------------------------------------------------------------------------- look & feel
ROUTE_STYLE = {   # map colour -> (label, card accent, soft background)
    "green": ("Green", "#22C55E", "rgba(34,197,94,0.12)"),
    "gold": ("Yellow", "#FACC15", "rgba(250,204,21,0.12)"),
    "red": ("Red", "#EF4444", "rgba(239,68,68,0.12)"),
}
BAND_STYLE = {"Safe": "#22C55E", "Moderate": "#F59E0B", "Risky": "#EF4444"}
MODE_ICON = {"Walk": "🚶 Walk", "Two-wheeler": "🛵 Two-wheeler", "Car": "🚗 Car"}

st.markdown("""
<style>
/* page */
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px;}
h1, h2, h3 {letter-spacing: -0.01em;}
/* hero banner */
.hero {background: linear-gradient(120deg, #7C3AED 0%, #DB2777 45%, #F97316 100%);
       border-radius: 20px; padding: 26px 30px 22px; margin-bottom: 18px;
       box-shadow: 0 12px 34px rgba(219,39,119,0.28);}
.hero h1 {color: #fff; font-size: 2.35rem; font-weight: 800; margin: 0; padding: 0;}
.hero p {color: rgba(255,255,255,0.93); font-size: 1.02rem; margin: 6px 0 12px; max-width: 1050px;}
.chip {display: inline-block; background: rgba(255,255,255,0.18); color: #fff;
       border: 1px solid rgba(255,255,255,0.35); border-radius: 999px; padding: 4px 12px;
       margin: 3px 6px 3px 0; font-size: 0.82rem; font-weight: 600; backdrop-filter: blur(4px);}
/* trip strip */
.trip {background: #141B30; border: 1px solid #26304d; border-radius: 14px; padding: 10px 16px;
       margin-bottom: 14px; font-size: 0.98rem; color: #cfd6ea;}
.trip b {color: #fff;}
.trip .pill {display:inline-block; background:#1f2945; border-radius:999px; padding:2px 10px;
             margin-left:8px; font-size:0.85rem; color:#e6e9f2;}
/* route cards */
.card {border-radius: 16px; padding: 12px 14px 10px; margin-bottom: 10px;
       border: 1px solid #26304d; border-left: 6px solid var(--acc); background: var(--bg);}
.card .top {display:flex; justify-content:space-between; align-items:center;}
.card .name {font-weight: 800; font-size: 1.05rem; color: var(--acc);}
.card .score {font-size: 1.9rem; font-weight: 800; color: #fff; line-height: 1.1;}
.card .score small {font-size: 0.8rem; color: #9aa3bd; font-weight: 600;}
.card .meta {color: #c9d0e3; font-size: 0.86rem; margin-top: 4px;}
.band {border-radius: 999px; padding: 2px 10px; font-size: 0.78rem; font-weight: 700;
       color: #0B1020; background: var(--band);}
/* summary callout */
.callout {border-radius: 14px; padding: 12px 14px; margin: 8px 0 10px; font-size: 0.97rem;
          background: linear-gradient(120deg, rgba(34,197,94,0.16), rgba(56,189,248,0.12));
          border: 1px solid rgba(34,197,94,0.45); color: #e9fbe9;}
.callout.neutral {background: linear-gradient(120deg, rgba(124,58,237,0.18), rgba(56,189,248,0.10));
                  border-color: rgba(124,58,237,0.5); color: #ece6ff;}
/* notes */
.notes {background: #11172a; border: 1px dashed #2c3655; border-radius: 12px; padding: 10px 12px;
        color: #aab3cc; font-size: 0.83rem; line-height: 1.45;}
.notes p {margin: 0 0 6px;}
/* legend under the map */
.legend {display:flex; flex-wrap:wrap; gap:14px; margin-top:8px; font-size:0.86rem; color:#c9d0e3;}
.legend span.dot {display:inline-block; width:22px; height:6px; border-radius:4px;
                  margin-right:6px; vertical-align:middle;}
/* table */
[data-testid="stTable"] table {border-radius: 12px; overflow: hidden; border: 1px solid #26304d;}
[data-testid="stTable"] th {background: #1b2440 !important; color: #fff !important;}
/* map frame */
iframe[title="streamlit_folium.st_folium"] {border-radius: 18px;
       box-shadow: 0 10px 30px rgba(0,0,0,0.45); border: 1px solid #26304d;}
/* sidebar */
[data-testid="stSidebar"] {background: linear-gradient(180deg, #141B30 0%, #0E1426 100%);}
[data-testid="stSidebar"] h2 {font-size: 1.12rem; margin-top: 0.4rem; color: #F9A8D4;
       border-bottom: 2px solid rgba(244,114,182,0.35); padding-bottom: 4px;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def landmarks():
    df = pd.read_csv(ROOT / "data" / "bengaluru_safe_places_midreview.csv")
    loc = df.groupby("locality")[["latitude", "longitude"]].mean()
    # precise points for three localities (replace their averaged centre, no near-duplicates)
    exact = pd.DataFrame({"latitude": [12.9767, 12.9352, 12.9719],
                          "longitude": [77.5713, 77.6245, 77.6412]},
                         index=["Majestic (KBS)", "Koramangala (Forum)", "Indiranagar 100ft Rd"])
    loc = loc.drop(index=["Majestic", "Koramangala", "Indiranagar"], errors="ignore")
    lm = pd.concat([exact, loc]).sort_index()
    w, s, e, n = routing.BBOX          # only places inside the loaded road network
    inside = lm.latitude.between(s, n) & lm.longitude.between(w, e)
    return lm[inside], sorted(lm.index[~inside])


@st.cache_data
def safe_places():
    df = pd.read_csv(ROOT / "data" / "bengaluru_safe_places_midreview.csv")
    return df.drop_duplicates("place_id")[["place_name", "category", "latitude", "longitude"]]


@st.cache_resource
def warm():
    routing.load_graph(); routing.edge_index()
    return True


st.markdown("""
<div class="hero">
  <h1>🛡️ SafeRoute Bengaluru</h1>
  <p>Three alternative routes coloured by safety, which changes with the time of day. Risk model
  trained on the Chicago crime dataset (common dataset of the literature) and transferred to
  Bengaluru using distances to nearby places, plus kernel scores of 153 surveyed safe places.</p>
  <span class="chip">📊 Chicago Crimes · 99,661 incidents</span>
  <span class="chip">📍 14 distance features</span>
  <span class="chip">🤖 XGBoost · MLP · 1D-CNN · RF · LR</span>
  <span class="chip">🛣️ 449,352 Bengaluru road segments</span>
  <span class="chip">🕒 6 time slots · weekday / weekend</span>
</div>
""", unsafe_allow_html=True)

lm, outside = landmarks()
with st.sidebar:
    st.header("🧭 Trip")
    src_name = st.selectbox("Source", lm.index, index=list(lm.index).index("Majestic (KBS)"))
    dst_name = st.selectbox("Destination", lm.index,
                            index=list(lm.index).index("Koramangala (Forum)"))
    if outside:
        st.caption(f"Not listed (outside the mapped area): {', '.join(outside)}.")
    mode = st.radio("Travel mode", ["Walk", "Two-wheeler", "Car"], horizontal=True,
                    format_func=lambda m: MODE_ICON[m])
    hour = st.slider("Time of travel (hour)", 0, 23, 14)
    weekend = st.toggle("Weekend", value=False)
    st.header("⚙️ Route preference")
    max_extra = st.slider("Longest detour allowed (% longer than shortest)", 0, 60, 20, step=5,
                          help="The objective is a safer route for a SMALL extra distance. "
                               "Routes longer than this are not suggested.")
    rank_label = st.radio("Green route = the one with",
                          ["Highest safety per km", "Lowest total risk exposure"],
                          help="Safety per km = average safety of the roads used. Total exposure "
                               "= sum of (length × risk): a long detour on safe roads can still "
                               "add exposure because you spend longer on the road.")
    st.header("🗺️ Map layers")
    show_heat = st.checkbox("Show risk heat-map", value=False)
    show_places = st.checkbox("Show safe places", value=False)

slot = hour // 4
src = tuple(lm.loc[src_name, ["latitude", "longitude"]])
dst = tuple(lm.loc[dst_name, ["latitude", "longitude"]])

with st.spinner("Loading the Bengaluru road graph (first run only)..."):
    warm()

if src_name == dst_name:
    st.info("Choose two different places.")
    st.stop()

rank_by = "safety" if rank_label.startswith("Highest") else "exposure"
with st.spinner("Finding three different routes..."):
    try:
        routes = routing.safe_routes(src, dst, slot, int(weekend),
                                     mode="walk" if mode == "Walk" else "drive",
                                     max_extra=max_extra / 100, rank_by=rank_by)
    except Exception as exc:                     # never show a raw traceback in the demo
        st.error(f"Could not compute routes for this trip ({type(exc).__name__}). "
                 "Please choose another pair of places.")
        st.stop()
if not routes:
    st.warning("No route found: the two places are too close together or not connected by road. "
               "Please choose another pair.")
    st.stop()

if routing.all_risky(routes):
    st.error(f"Warning: all routes are in the Risky band at {hour:02d}:00. "
             "Consider travelling at another time or with company.")

speed = {"Walk": 4.5, "Two-wheeler": 22, "Car": 20}[mode]
table = pd.DataFrame([{
    "Route": r["colour"].replace("gold", "yellow").title(),
    "km": f"{r['length_km']:.2f}",
    "Minutes": f"{r['length_km'] / speed * 60:.0f}",
    "Extra": "shortest" if r["is_shortest"] else f"{r['extra_pct']:+.0f}%",
    "Safety /100": f"{r['safety']:.1f}",
    "Exposure": f"{r['exposure_change_pct']:+.0f}%",
    "Band": r["band"],
} for r in routes])

day = "weekend" if weekend else "weekday"
rank_txt = "highest safety per km" if rank_by == "safety" else "lowest total exposure"
st.markdown(f'<div class="trip">📍 <b>{src_name}</b> &nbsp;➜&nbsp; 🏁 <b>{dst_name}</b>'
            f'<span class="pill">{MODE_ICON[mode]}</span>'
            f'<span class="pill">🕒 {hour:02d}:00 · {day}</span>'
            f'<span class="pill">↔️ detour ≤ {max_extra}%</span>'
            f'<span class="pill">🏆 green = {rank_txt}</span></div>', unsafe_allow_html=True)

col_map, col_tab = st.columns([2.35, 1.65])
with col_tab:
    st.subheader(f"{SLOTS[slot]} h, {day}")
    # one coloured card per route (same numbers as the table below)
    for r in routes:
        label, acc, bg = ROUTE_STYLE[r["colour"]]
        extra = "shortest route" if r["is_shortest"] else f"{r['extra_pct']:+.0f}% longer"
        st.markdown(
            f'<div class="card" style="--acc:{acc}; --bg:{bg}; --band:{BAND_STYLE[r["band"]]}">'
            f'<div class="top"><span class="name">● {label} route</span>'
            f'<span class="band">{r["band"]}</span></div>'
            f'<div class="score">{r["safety"]:.1f} <small>/ 100 safety</small></div>'
            f'<div class="meta">🛣️ {r["length_km"]:.2f} km &nbsp;·&nbsp; ⏱️ '
            f'{r["length_km"] / speed * 60:.0f} min &nbsp;·&nbsp; ↔️ {extra} &nbsp;·&nbsp; '
            f'⚠️ exposure {r["exposure_change_pct"]:+.0f}%</div></div>',
            unsafe_allow_html=True)
    st.table(table.set_index("Route"))
    best = routes[0]
    shortest = next(r for r in routes if r["is_shortest"])
    if best is not shortest:
        st.markdown(f'<div class="callout">✅ <b>Green</b> is '
                    f'{best["length_km"] - shortest["length_km"]:+.1f} km '
                    f'({best["extra_pct"]:+.0f} %) vs the shortest route: '
                    f'<b>{best["safety"] - shortest["safety"]:+.1f}</b> safety points, '
                    f'total exposure <b>{best["exposure_change_pct"]:+.0f} %</b>.</div>',
                    unsafe_allow_html=True)
    else:
        crit = "safest" if rank_by == "safety" else "lowest-exposure"
        st.markdown(f'<div class="callout neutral">💡 <b>The shortest route is also the {crit}</b> '
                    f'within a {max_extra} % detour. The other routes are real alternatives but '
                    'score worse. Allow a longer detour to see if a safer one exists.</div>',
                    unsafe_allow_html=True)
    notes = ["<b>Extra</b> = % longer than the shortest route. <b>Exposure</b> = change in total "
             "risk exposure Σ(length × risk) vs the shortest route (negative = less exposure)."]
    if show_heat:
        notes.append("<b>Heat-map</b>: the riskiest 25 % of 500 m areas at this hour "
                     "(yellow → orange → red → dark red = more risky). Hover a square for its score.")
    if len(routes) < 3:
        notes.append(f"Only {len(routes)} genuinely different route(s) found within a "
                     f"{max_extra} % detour (each route must differ from the others on at least "
                     "20 % of its length).")
    notes.append("<b>Map</b>: red is drawn thickest underneath and green thinnest on top, so a road "
                 "shared by several routes shows several colours. "
                 "<b>Safety(P)</b> = 100·(1 − Σℓ·r / Σℓ), with r = 1 − S/100 on every road segment. "
                 "<b>Bands</b>: Risky &lt; 52 ≤ Moderate &lt; 72 ≤ Safe.")
    st.markdown('<div class="notes">' + "".join(f"<p>{n}</p>" for n in notes) + "</div>",
                unsafe_allow_html=True)

with col_map:
    m = folium.Map(location=[(src[0] + dst[0]) / 2, (src[1] + dst[1]) / 2], zoom_start=13,
                   tiles="OpenStreetMap")
    if show_heat:
        # Only the riskiest 25 % of 500 m areas at this hour, weighted by how risky they are,
        # so the map shows clear hot spots instead of an even wash over the whole city.
        s = routing.load_surface()
        s = s[(s.slot == slot) & (s.weekend == int(weekend))]
        cut, worst = s.safety.quantile(0.25), s.safety.quantile(0.02)
        hot = s[s.safety <= cut]
        w = ((cut - hot.safety) / max(cut - worst, 1e-9)).clip(0, 1.0)
        # one real 500 m x 500 m square per area, so it keeps its true size at every zoom
        layer = folium.FeatureGroup(name="risk")
        for la, lo, wi, sv in zip(hot.lat, hot.lon, w, hot.safety):
            colour = ("#7f1d1d" if wi > 0.75 else "#dc2626" if wi > 0.5 else
                      "#f97316" if wi > 0.25 else "#fbbf24")
            folium.Rectangle([[la - 0.00225, lo - 0.0023], [la + 0.00225, lo + 0.0023]],
                             color=None, weight=0, fill=True, fill_color=colour,
                             fill_opacity=0.45, tooltip=f"Area safety {sv:.0f}/100").add_to(layer)
        layer.add_to(m)
    if show_places:
        for _, p in safe_places().iterrows():
            folium.CircleMarker([p.latitude, p.longitude], radius=3, color="#1f4e99",
                                fill=True, tooltip=f"{p.place_name} ({p.category})").add_to(m)
    # red drawn first and thickest, green last and thinnest -> shared roads show all colours
    widths = {"red": 13, "gold": 8, "green": 4}
    all_pts = []
    for r in reversed(routes):
        pts = routing.route_coords(r["path"])
        all_pts += pts
        folium.PolyLine(pts, color=r["colour"], weight=widths[r["colour"]], opacity=0.9,
                        tooltip=f"{r['colour'].replace('gold', 'yellow').title()}: "
                                f"{r['length_km']:.1f} km · safety {r['safety']:.0f} ({r['band']})"
                        ).add_to(m)
    m.fit_bounds([[min(p[0] for p in all_pts), min(p[1] for p in all_pts)],
                  [max(p[0] for p in all_pts), max(p[1] for p in all_pts)]], padding=(30, 30))
    folium.Marker(src, tooltip=f"Start: {src_name}", icon=folium.Icon(color="blue")).add_to(m)
    folium.Marker(dst, tooltip=f"End: {dst_name}", icon=folium.Icon(color="black")).add_to(m)
    st_folium(m, height=640, use_container_width=True, returned_objects=[])
    legend = ('<div class="legend">'
              '<span><span class="dot" style="background:#22C55E"></span>Green = best</span>'
              '<span><span class="dot" style="background:#FACC15"></span>Yellow = second</span>'
              '<span><span class="dot" style="background:#EF4444"></span>Red = third</span>'
              '<span>🔵 start &nbsp; ⚫ end</span>')
    if show_places:
        legend += '<span>• blue dots = 153 surveyed safe places</span>'
    if show_heat:
        legend += '<span>🟥 squares = riskiest 25 % of areas</span>'
    st.markdown(legend + "</div>", unsafe_allow_html=True)
