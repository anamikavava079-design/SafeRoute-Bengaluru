"""Drives the real Streamlit app (app.py) like a user: change every control, re-run, and check
there is no exception and the page shows what it should.

Run from the project folder:   .venv\\Scripts\\python tests\\test_app.py
"""
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
results = []


def run_case(name, setup, expect):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    t0 = time.time()
    setup(at)
    at.run()
    dt = time.time() - t0
    problems = [f"exception: {e.message[:120]}" for e in at.exception]
    if not problems:
        problems += expect(at)
    results.append((name, problems, dt))
    print(f"{'OK  ' if not problems else 'FAIL'} {name:<55} {dt:5.1f}s {'; '.join(problems)}",
          flush=True)


def table_rows(at):
    return len(at.table[0].value) if at.table else 0


def has_table(n_min=1):
    def f(at):
        n = table_rows(at)
        return [] if n >= n_min else [f"table has {n} rows"]
    return f


def heading_contains(text, n_min=1):
    def f(at):
        hs = [h.value for h in at.subheader]
        p = has_table(n_min)(at)
        if not any(text in h for h in hs):
            p.append(f"heading {hs} lacks '{text}'")
        return p
    return f


def sb(at, kind, label):
    for w in getattr(at.sidebar, kind):
        if w.label.startswith(label):
            return w
    raise KeyError(label)


def main():
    run_case("default (Majestic -> Koramangala, walk, 14 h)", lambda at: None,
             heading_contains("12-16 h, weekday"))
    run_case("time 3 AM", lambda at: sb(at, "slider", "Time of travel").set_value(3),
             heading_contains("00-04 h"))
    run_case("time 23 h", lambda at: sb(at, "slider", "Time of travel").set_value(23),
             heading_contains("20-24 h"))
    run_case("time 0 h", lambda at: sb(at, "slider", "Time of travel").set_value(0),
             heading_contains("00-04 h"))
    run_case("weekend on", lambda at: sb(at, "toggle", "Weekend").set_value(True),
             heading_contains("weekend"))
    run_case("mode Car", lambda at: sb(at, "radio", "Travel mode").set_value("Car"), has_table())
    run_case("mode Two-wheeler", lambda at: sb(at, "radio", "Travel mode").set_value("Two-wheeler"),
             has_table())
    run_case("detour 0 %", lambda at: sb(at, "slider", "Longest detour").set_value(0), has_table())
    run_case("detour 60 %", lambda at: sb(at, "slider", "Longest detour").set_value(60),
             has_table(2))
    run_case("rank by total exposure",
             lambda at: sb(at, "radio", "Green route").set_value("Lowest total risk exposure"),
             has_table())
    run_case("heat-map on", lambda at: sb(at, "checkbox", "Show risk heat-map").check(),
             has_table())
    run_case("safe places on", lambda at: sb(at, "checkbox", "Show safe places").check(),
             has_table())

    def everything(at):
        sb(at, "selectbox", "Source").set_value("Yelahanka")
        sb(at, "selectbox", "Destination").set_value("Bellandur")
        sb(at, "radio", "Travel mode").set_value("Car")
        sb(at, "slider", "Time of travel").set_value(22)
        sb(at, "toggle", "Weekend").set_value(True)
        sb(at, "slider", "Longest detour").set_value(35)
        sb(at, "radio", "Green route").set_value("Lowest total risk exposure")
        sb(at, "checkbox", "Show risk heat-map").check()
        sb(at, "checkbox", "Show safe places").check()
    run_case("all controls changed at once (Yelahanka -> Bellandur)", everything,
             heading_contains("20-24 h, weekend"))

    def same(at):
        sb(at, "selectbox", "Source").set_value("Hebbal")
        sb(at, "selectbox", "Destination").set_value("Hebbal")
    run_case("same source and destination", same,
             lambda at: [] if any("different places" in i.value for i in at.info)
             else ["no 'choose two different places' message"])

    def swap(at):
        sb(at, "selectbox", "Source").set_value("Koramangala (Forum)")
        sb(at, "selectbox", "Destination").set_value("Majestic (KBS)")
    run_case("reverse direction", swap, has_table())

    def near(at):
        sb(at, "selectbox", "Source").set_value("KG Halli")
        sb(at, "selectbox", "Destination").set_value("DJ Halli")
    run_case("two very close places (KG Halli -> DJ Halli, ~1 km)", near,
             lambda at: [] if (at.table or at.warning) else ["neither routes nor a message"])

    n_fail = sum(1 for _, p, _ in results if p)
    print(f"\n{len(results) - n_fail}/{len(results)} app checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
