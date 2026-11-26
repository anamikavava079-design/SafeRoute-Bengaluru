"""Export every dataset used in the project to one Excel workbook for viewing.

Run:  python src/export_excel.py   ->  SafeRoute_Datasets.xlsx
"""
import json

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from common import POI_CATS, POI_LABELS, PROC, RAW, ROOT

FONT = "Arial"
HEAD_FILL = PatternFill("solid", start_color="1F4E79")
HEAD_FONT = Font(name=FONT, bold=True, color="FFFFFF")
BODY_FONT = Font(name=FONT, size=10)
TITLE = Font(name=FONT, bold=True, size=14)
BOLD = Font(name=FONT, bold=True, size=10)
CRIME_TYPES = ["CRIMINAL SEXUAL ASSAULT", "SEX OFFENSE", "STALKING", "KIDNAPPING",
               "ROBBERY", "ASSAULT", "BATTERY"]


def write_table(ws, df, start_row=1, widths=None):
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(row=start_row, column=j, value=c)
        cell.font, cell.fill = HEAD_FONT, HEAD_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(df.itertuples(index=False), start_row + 1):
        for j, v in enumerate(row, 1):
            if isinstance(v, (np.floating, float)) and np.isnan(v):
                v = None
            elif isinstance(v, np.generic):
                v = v.item()
            ws.cell(row=i, column=j, value=v).font = BODY_FONT
    for j, c in enumerate(df.columns, 1):
        w = (widths or {}).get(c, min(max(len(str(c)), 10) + 2, 28))
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
    ws.auto_filter.ref = f"A{start_row}:{get_column_letter(len(df.columns))}{start_row + len(df)}"


def main():
    wb = Workbook()

    # ---------------------------------------------------------------- About
    ws = wb.active
    ws.title = "About"
    lines = [
        ("SafeRoute Bengaluru - datasets used in Phase 2", TITLE),
        ("DATA301 Machine Learning, Vidyashilp University - Keshav Sai Kudum, Chaithra M, "
         "Anamika Edathatta", BODY_FONT),
        ("", BODY_FONT),
        ("Sheet", BOLD),
        ("Summary - incident counts by crime type and year (formulas over Chicago_Crimes)", BODY_FONT),
        ("Chicago_Crimes - common dataset: City of Chicago 'Crimes - 2001 to Present' (ID ijzp-q8t2), "
         "women-safety crime types, non-domestic, 2023-2024, rows with latitude/longitude", BODY_FONT),
        ("Chicago_Model_Table - modelling table: 500 m grid cell x 4-hour slot x weekday/weekend, "
         "distance features (km), 2023 history, 2024 target and Safe/Moderate/Risky label", BODY_FONT),
        ("Bengaluru_MidReview - our team-compiled mid-review dataset (153 places x 5 times x 2 day types)",
         BODY_FONT),
        ("Bengaluru_Distances - the 153 places with distances (km) that replace the 10 one-hot 0/1 "
         "place-category columns", BODY_FONT),
        ("OSM_Places - number of OpenStreetMap places of each type downloaded per city", BODY_FONT),
        ("Data_Dictionary - meaning of every column", BODY_FONT),
        ("", BODY_FONT),
        ("Sources", BOLD),
        ("Chicago crimes: https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2 "
         "(downloaded 17 Nov 2026 via the SODA API)", BODY_FONT),
        ("Places: OpenStreetMap via the Overpass API (downloaded 17 Nov 2026), (c) OpenStreetMap "
         "contributors, ODbL", BODY_FONT),
        ("Papers using the Chicago dataset: Galbrun, Pelechrinis & Terzi (2016) Information Systems 57; "
         "Biswas, Hashem & Cheema (2021) arXiv:2107.14122; Bose, Raja & Bhatnagar (2026) "
         "Discover Artificial Intelligence, doi:10.1007/s44163-026-02388-5", BODY_FONT),
        ("Note: some sexual-offence records have no coordinates because the City of Chicago redacts "
         "them for victim privacy; those rows are excluded.", BODY_FONT),
    ]
    for i, (t, f) in enumerate(lines, 1):
        ws.cell(row=i, column=1, value=t).font = f
    ws.column_dimensions["A"].width = 150

    # ---------------------------------------------------------------- Chicago raw
    cr = pd.read_csv(RAW / "chicago_crimes_2023_2024.csv", parse_dates=["date"])
    cr = cr[cr.latitude.between(41.6, 42.1) & cr.longitude.between(-88.0, -87.5)]
    cr = cr.sort_values("date").reset_index(drop=True)
    cr.insert(2, "year", cr.date.dt.year)
    cr.insert(3, "hour", cr.date.dt.hour)
    cr["date"] = cr.date.dt.to_pydatetime()
    n = len(cr)

    # ---------------------------------------------------------------- Summary (formulas)
    ws = wb.create_sheet("Summary")
    ws["A1"] = "Chicago women-safety incidents by type and year"
    ws["A1"].font = TITLE
    ws["A2"] = ("Counts are COUNTIFS formulas over the Chicago_Crimes sheet "
                "(columns: E = primary_type, C = year).")
    ws["A2"].font = BODY_FONT
    head = ["Crime type", "2023", "2024", "Total", "Severity weight used"]
    for j, h in enumerate(head, 1):
        c = ws.cell(row=4, column=j, value=h); c.font, c.fill = HEAD_FONT, HEAD_FILL
    weights = {"CRIMINAL SEXUAL ASSAULT": 3, "SEX OFFENSE": 3, "STALKING": 3, "KIDNAPPING": 3,
               "ROBBERY": 2, "ASSAULT": 1, "BATTERY": 1}
    rng_t, rng_y = f"Chicago_Crimes!$E$2:$E${n + 1}", f"Chicago_Crimes!$C$2:$C${n + 1}"
    for i, t in enumerate(CRIME_TYPES, 5):
        ws.cell(row=i, column=1, value=t)
        ws.cell(row=i, column=2, value=f'=COUNTIFS({rng_t},$A{i},{rng_y},2023)')
        ws.cell(row=i, column=3, value=f'=COUNTIFS({rng_t},$A{i},{rng_y},2024)')
        ws.cell(row=i, column=4, value=f"=B{i}+C{i}")
        ws.cell(row=i, column=5, value=weights[t])
    last = 4 + len(CRIME_TYPES)
    tr = last + 1
    ws.cell(row=tr, column=1, value="Total").font = BOLD
    for col in "BCD":
        ws[f"{col}{tr}"] = f"=SUM({col}5:{col}{last})"
        ws[f"{col}{tr}"].font = BOLD
    for r in ws.iter_rows(min_row=5, max_row=tr, max_col=5):
        for c in r:
            if c.font != BOLD:
                c.font = BODY_FONT
            if c.column in (2, 3, 4):
                c.number_format = "#,##0"
    ws.cell(row=tr + 2, column=1, value="Severity weight: assumption used to build the target "
            "(sexual offences, stalking, kidnapping x3; robbery x2; assault, battery x1).").font = BODY_FONT
    ws.column_dimensions["A"].width = 30
    for col in "BCDE":
        ws.column_dimensions[col].width = 14

    ws = wb.create_sheet("Chicago_Crimes")
    write_table(ws, cr, widths={"date": 19, "description": 34, "location_description": 30,
                                "primary_type": 24})
    for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
        row[0].number_format = "yyyy-mm-dd hh:mm"

    # ---------------------------------------------------------------- model table
    mt = pd.read_csv(PROC / "chicago_model_table.csv")
    keep = (["lat", "lon", "slot_name", "weekend"] + [f"dist_{c}_km" for c in POI_CATS]
            + ["hist_rate_2023", "kde_2023", "risk_rate_2024", "safety_label", "block"])
    mt = mt[keep].round(4)
    write_table(wb.create_sheet("Chicago_Model_Table"), mt)

    # ---------------------------------------------------------------- Bengaluru
    mr = pd.read_csv(ROOT / "data" / "bengaluru_safe_places_midreview.csv")
    write_table(wb.create_sheet("Bengaluru_MidReview"), mr, widths={"place_name": 40})
    bd = pd.read_csv(PROC / "midreview_place_distances.csv")
    names = mr.drop_duplicates("place_id")[["place_id", "place_name", "category", "locality"]]
    bd = names.merge(bd, on="place_id")
    bd = bd[["place_id", "place_name", "category", "locality", "latitude", "longitude"]
            + [f"dist_{c}_km" for c in POI_CATS]].round(4)
    write_table(wb.create_sheet("Bengaluru_Distances"), bd, widths={"place_name": 40})

    # ---------------------------------------------------------------- OSM counts
    rows = []
    for c in POI_CATS:
        r = {"place_type": POI_LABELS[c], "key": c}
        for city in ("chicago", "bengaluru"):
            r[f"{city}_count"] = len(json.loads((RAW / f"osm_{city}_{c}.json").read_text()))
        rows.append(r)
    osm = pd.DataFrame(rows)
    osm.loc[osm.key == "main_road", "place_type"] = "Main road (road vertices)"
    write_table(wb.create_sheet("OSM_Places"), osm)

    # ---------------------------------------------------------------- dictionary
    dd = [
        ("Chicago_Crimes", "id / date / year / hour", "Incident id, date-time, year and hour of day"),
        ("Chicago_Crimes", "primary_type / description", "Crime category and sub-type (Chicago Police)"),
        ("Chicago_Crimes", "location_description", "Type of location (street, sidewalk, CTA, ...)"),
        ("Chicago_Crimes", "arrest", "Whether an arrest was made"),
        ("Chicago_Crimes", "latitude / longitude", "Incident location (block level)"),
        ("Chicago_Model_Table", "lat / lon", "Centre of the 500 m grid cell"),
        ("Chicago_Model_Table", "slot_name", "4-hour time slot (00-04 ... 20-24)"),
        ("Chicago_Model_Table", "weekend", "1 = Saturday/Sunday"),
        ("Chicago_Model_Table / Bengaluru_Distances", "dist_<place>_km",
         "Distance in km from the point to the nearest place of that type (capped at 10 km)"),
        ("Chicago_Model_Table", "hist_rate_2023",
         "Severity-weighted incidents in this cell/slot in 2023, per 100 days"),
        ("Chicago_Model_Table", "kde_2023", "Gaussian kernel density (h = 600 m) of 2023 incidents"),
        ("Chicago_Model_Table", "risk_rate_2024", "TARGET (regression): same rate for 2024"),
        ("Chicago_Model_Table", "safety_label",
         "TARGET (classification): Safe = 0 incidents, Moderate = up to 80th percentile, Risky = top 20%"),
        ("Chicago_Model_Table", "block", "2 km x 2 km spatial block used for GroupKFold"),
        ("Bengaluru_MidReview", "all columns", "As described in the mid-review report"),
    ]
    write_table(wb.create_sheet("Data_Dictionary"),
                pd.DataFrame(dd, columns=["Sheet", "Column", "Meaning"]),
                widths={"Sheet": 38, "Column": 28, "Meaning": 95})

    out = ROOT / "SafeRoute_Datasets.xlsx"
    wb.save(out)
    print("saved", out, "| Chicago rows:", n, "| model rows:", len(mt))


if __name__ == "__main__":
    main()
