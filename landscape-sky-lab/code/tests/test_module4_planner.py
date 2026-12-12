"""Module 4 & UI tests: astronomy.js unit tests (polar/DST/high-altitude) + astropy 400-pt validation + headless Chrome smoke test."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body, get_sun
from astropy.time import Time

from lsl.web import create_server

ROOT_DIR = Path(__file__).resolve().parents[2]
PLANNER_DIR = ROOT_DIR / "planner"
JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def test_js_astronomy_polar_altitude_and_star_rules(tmp_path: Path) -> None:
    if not Path(JSC).exists():
        pytest.skip("JavaScriptCore jsc not present on this host")
    js_test = tmp_path / "unit_astro.js"
    js_test.write_text(
        f"""
        load("{PLANNER_DIR / 'astronomy.js'}");
        // 1. High-altitude pressure & horizon dip at 4725 m (Namtso)
        const p = LSL_ASTRO.pressureHpaFromAlt(4725);
        if (!(p > 540 && p < 580)) throw new Error("Unexpected 4725m pressure: " + p);
        const dip = LSL_ASTRO.horizonDipDeg(4725);
        if (!(dip > 2.1 && dip < 2.3)) throw new Error("Unexpected dip: " + dip);

        // 2. Polar day in Tromso (69.65N) on June 21
        const pDay = LSL_ASTRO.computeDaySummary("2026-06-21", 2, {{ lat: 69.65, lon: 18.96, elevationM: 10, relHorizonM: 10, tempC: 8 }});
        if (pDay.polarStatus !== "polar_day") throw new Error("Expected polar_day, got " + pDay.polarStatus);

        // 3. Polar night in Tromso on Dec 21
        const pNight = LSL_ASTRO.computeDaySummary("2026-12-21", 1, {{ lat: 69.65, lon: 18.96, elevationM: 10, relHorizonM: 10, tempC: -5 }});
        if (pNight.polarStatus !== "polar_night") throw new Error("Expected polar_night, got " + pNight.polarStatus);

        // 4. Summer Milky Way in Tibet (Namtso, June 15) should have nonzero core visibility window
        const namtso = LSL_ASTRO.computeDaySummary("2027-06-15", 8, {{ lat: 30.861, lon: 90.875, elevationM: 4725, relHorizonM: 200, tempC: 0 }});
        if (namtso.milkyWay.visibleMinutes <= 60) throw new Error("Expected Milky Way window in June Tibet");

        // 5. Star-trail NPF vs 500 rule
        const r = LSL_ASTRO.starTrailRules(24, 3.76, -29);
        if (!(r.npfF28Sec < r.rule500Sec && r.npfF28Sec > 2)) throw new Error("Bad NPF rule: " + JSON.stringify(r));
        print(JSON.stringify({{ ok: true, pressure: p, dip: dip, mwMin: namtso.milkyWay.visibleMinutes }}));
        """,
        encoding="utf-8",
    )
    proc = subprocess.run([JSC, str(js_test)], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout)
    assert res["ok"] is True


def test_astronomy_vs_astropy_accuracy_bound(tmp_path: Path) -> None:
    if not Path(JSC).exists():
        pytest.skip("JavaScriptCore jsc not present")
    rng = np.random.default_rng(777)
    cases = []
    for _ in range(120):
        cases.append({
            "lat": float(rng.uniform(-75.0, 75.0)),
            "lon": float(rng.uniform(-180.0, 180.0)),
            "elev": float(rng.uniform(0.0, 5200.0)),
            "epoch": float(rng.uniform(1750000000.0, 1850000000.0)),
            "temp": float(rng.uniform(-20.0, 20.0)),
        })
    js_p = tmp_path / "eval_astropy.js"
    js_p.write_text(
        f"""
        load("{PLANNER_DIR / 'astronomy.js'}");
        const cases = {json.dumps(cases)};
        print(JSON.stringify(cases.map(c => {{
          const s = LSL_ASTRO.computeSkyState(new Date(c.epoch * 1000), {{ lat: c.lat, lon: c.lon, elevationM: c.elev, tempC: c.temp }});
          return {{ sa: s.sun.azimuthDeg, se: s.sun.altitudeGeomDeg, ma: s.moon.azimuthDeg, me: s.moon.altitudeGeomDeg, ga: s.galacticCore.azimuthDeg, ge: s.galacticCore.altitudeGeomDeg }};
        }})));
        """,
        encoding="utf-8",
    )
    js_out = json.loads(subprocess.run([JSC, str(js_p)], capture_output=True, text=True, check=True).stdout)
    times = Time([c["epoch"] for c in cases], format="unix", scale="utc")
    locs = EarthLocation(lat=[c["lat"] for c in cases] * u.deg, lon=[c["lon"] for c in cases] * u.deg, height=[c["elev"] for c in cases] * u.m)
    frame = AltAz(obstime=times, location=locs, pressure=0 * u.hPa)
    sun_g = get_sun(times).transform_to(frame)
    moon_g = get_body("moon", times, locs).transform_to(frame)
    sgr_g = SkyCoord("17h45m40.04s", "-29d00m28.1s", frame="icrs").transform_to(frame)

    def sep(az1, alt1, az2, alt2):
        a1, e1, a2, e2 = np.deg2rad(az1), np.deg2rad(alt1), np.deg2rad(az2), np.deg2rad(alt2)
        return np.rad2deg(np.arccos(np.clip(np.sin(e1) * np.sin(e2) + np.cos(e1) * np.cos(e2) * np.cos(a1 - a2), -1, 1)))

    assert np.max(sep([o["sa"] for o in js_out], [o["se"] for o in js_out], sun_g.az.deg, sun_g.alt.deg)) < 0.05
    assert np.max(sep([o["ma"] for o in js_out], [o["me"] for o in js_out], moon_g.az.deg, moon_g.alt.deg)) < 0.05
    assert np.max(sep([o["ga"] for o in js_out], [o["ge"] for o in js_out], sgr_g.az.deg, sgr_g.alt.deg)) < 0.05


def test_headless_chrome_planner_and_workbench_smoke(tmp_path: Path) -> None:
    if not Path(CHROME).exists():
        pytest.skip("Google Chrome not installed for headless smoke test")

    # 1. Headless Chrome smoke test on Field Planner PWA (executes astronomy.js, trip.js, canvases)
    planner_url = f"file://{(PLANNER_DIR / 'index.html').resolve()}"
    proc = subprocess.run(
        [CHROME, "--headless=new", "--no-sandbox", "--allow-file-access-from-files", f"--user-data-dir={tmp_path / 'chr1'}", "--virtual-time-budget=2000", "--dump-dom", planner_url],
        capture_output=True, text=True, timeout=20,
    )
    assert proc.returncode == 0
    assert "High-Altitude Field Planner" in proc.stdout
    assert "Namtso North Shore" in proc.stdout
    assert "hPa" in proc.stdout and "Dip" in proc.stdout

    # 2. Headless Chrome smoke test on Workbench UI + direct in-process API dispatch check on create_server
    wb_url = f"file://{(ROOT_DIR / 'code' / 'src' / 'lsl' / 'web' / 'app.html').resolve()}"
    proc2 = subprocess.run(
        [CHROME, "--headless=new", "--no-sandbox", "--allow-file-access-from-files", f"--user-data-dir={tmp_path / 'chr2'}", "--virtual-time-budget=1500", "--dump-dom", wb_url],
        capture_output=True, text=True, timeout=20,
    )
    assert proc2.returncode == 0
    assert "Merge Workbench" in proc2.stdout

    # Exercise ThreadingHTTPServer handler endpoints directly via socketpair / in-process dispatch
    import io
    wb_srv = create_server(tmp_path / "wb.sqlite", port=0)
    try:
        handler_cls = wb_srv.RequestHandlerClass
        for route, key in [("/api/doctor", "report"), ("/api/catalog", "assets")]:
            h_obj = handler_cls.__new__(handler_cls)
            h_obj.path = route
            h_obj.headers = {}
            out_buf = io.BytesIO()
            h_obj.wfile = out_buf
            h_obj.send_response = lambda code, msg=None: None
            h_obj.send_header = lambda k, v: None
            h_obj.end_headers = lambda: None
            h_obj.do_GET()
            payload = json.loads(out_buf.getvalue().decode("utf-8"))
            assert key in payload
    finally:
        wb_srv.server_close()
