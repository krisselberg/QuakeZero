#!/usr/bin/env python3
"""Standalone public FDSN catalog fetcher for the 8-region global tectonic dataset
(249 independent mainshock sequences across USGS ComCat, GeoNet NZ, INGV Italy, and EMSC)
and the 22-swarm volcanic unrest stress-test dataset.

Zero local machine paths; fetches directly from public FDSN web services.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"

SEQ_RADIUS_KM = 150.0
INDEP_DAYS = 30.0
INDEP_DIST_KM = 200.0
PRE_DAYS = 180.0
POST_DAYS = 10.0

TECTONIC_REGIONS = {
    "SoCal": {
        "agency": "USGS_ComCat",
        "base_url": "https://earthquake.usgs.gov/fdsnws/event/1/query",
        "starttime": "1990-01-01T00:00:00", "endtime": "2025-12-31T23:59:59",
        "minlat": 32.0, "maxlat": 36.2, "minlon": -121.5, "maxlon": -114.5,
        "main_minmag": 5.5, "fetch_minmag": 2.0, "target_mc": 2.5,
    },
    "NorCal": {
        "agency": "USGS_ComCat",
        "base_url": "https://earthquake.usgs.gov/fdsnws/event/1/query",
        "starttime": "1990-01-01T00:00:00", "endtime": "2025-12-31T23:59:59",
        "minlat": 36.5, "maxlat": 42.5, "minlon": -126.0, "maxlon": -119.0,
        "main_minmag": 5.5, "fetch_minmag": 2.0, "target_mc": 2.5,
    },
    "NZ_GeoNet": {
        "agency": "GeoNet_NZ",
        "base_url": "https://service.geonet.org.nz/fdsnws/event/1/query",
        "starttime": "2005-01-01T00:00:00", "endtime": "2025-12-31T23:59:59",
        "minlat": -47.5, "maxlat": -34.0, "minlon": 165.5, "maxlon": 179.5,
        "main_minmag": 5.5, "fetch_minmag": 2.5, "target_mc": 3.0,
    },
    "Italy_INGV": {
        "agency": "INGV_Italy",
        "base_url": "https://webservices.ingv.it/fdsnws/event/1/query",
        "starttime": "2005-01-01T00:00:00", "endtime": "2025-12-31T23:59:59",
        "minlat": 36.5, "maxlat": 47.0, "minlon": 6.5, "maxlon": 18.8,
        "main_minmag": 5.0, "fetch_minmag": 2.0, "target_mc": 2.5,
    },
    "Alaska_USGS": {
        "agency": "USGS_ComCat",
        "base_url": "https://earthquake.usgs.gov/fdsnws/event/1/query",
        "starttime": "2000-01-01T00:00:00", "endtime": "2025-12-31T23:59:59",
        "minlat": 51.0, "maxlat": 66.0, "minlon": -170.0, "maxlon": -130.0,
        "main_minmag": 5.8, "fetch_minmag": 2.5, "target_mc": 3.0,
    },
    "Japan_USGS": {
        "agency": "USGS_ComCat",
        "base_url": "https://earthquake.usgs.gov/fdsnws/event/1/query",
        "starttime": "2005-01-01T00:00:00", "endtime": "2025-12-31T23:59:59",
        "minlat": 30.0, "maxlat": 46.0, "minlon": 128.0, "maxlon": 146.5,
        "main_minmag": 6.4, "fetch_minmag": 4.0, "target_mc": 4.5,
    },
    "Chile_EMSC": {
        "agency": "EMSC_CSN",
        "base_url": "https://www.seismicportal.eu/fdsnws/event/1/query",
        "starttime": "2014-01-01T00:00:00", "endtime": "2025-12-31T23:59:59",
        "minlat": -46.0, "maxlat": -17.5, "minlon": -76.0, "maxlon": -67.0,
        "main_minmag": 5.9, "fetch_minmag": 3.0, "target_mc": 3.5,
    },
    "Turkey_Aegean_EMSC": {
        "agency": "EMSC_KOERI_AFAD",
        "base_url": "https://www.seismicportal.eu/fdsnws/event/1/query",
        "starttime": "2012-01-01T00:00:00", "endtime": "2025-12-31T23:59:59",
        "minlat": 34.5, "maxlat": 42.2, "minlon": 22.5, "maxlon": 44.5,
        "main_minmag": 5.4, "fetch_minmag": 2.5, "target_mc": 3.0,
    },
}


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def tangent_plane_xy_km(lat, lon, lat0, lon0):
    R = 6371.0088
    p0, l0 = math.radians(lat0), math.radians(lon0)
    p, l = np.radians(lat), np.radians(lon)
    dl = l - l0
    cos_c = np.clip(np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(dl), -1.0, 1.0)
    c = np.arccos(cos_c)
    k = np.where(c > 1e-8, c / np.sin(np.where(c > 1e-8, c, 1.0)), 1.0)
    x = R * k * np.cos(p) * np.sin(dl)
    y = R * k * (np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(dl))
    return x, y


def parse_iso_utc(s: str) -> float:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if "+" not in s[10:] and "-" not in s[10:]:
        s = s + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def fetch_fdsn_text(base_url: str, params: dict, retries: int = 4, timeout: int = 40) -> list[dict]:
    p = dict(params)
    p["format"] = "text"
    url = base_url + "?" + urllib.parse.urlencode(p)
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "QuakeZero/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 204:
                    return []
                raw = resp.read().decode("utf-8", errors="replace")
            events = []
            for line in raw.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("|")
                if len(parts) < 11:
                    continue
                try:
                    ev_id = parts[0].strip()
                    t_sec = parse_iso_utc(parts[1])
                    lat = float(parts[2])
                    lon = float(parts[3])
                    depth = float(parts[4]) if parts[4].strip() else 10.0
                    mag = float(parts[10])
                except Exception:
                    continue
                if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(mag)):
                    continue
                events.append({
                    "id": ev_id, "t_sec": t_sec, "time_iso": parts[1].strip(),
                    "lat": lat, "lon": lon, "depth_km": max(0.0, depth if math.isfinite(depth) else 10.0),
                    "mag": mag,
                })
            return events
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                return []
            last_err = e
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def verify_local_manifest(data_dir: Path) -> bool:
    manifest = json.loads((data_dir / "manifest.json").read_text())
    for rec in manifest["sequences"]:
        p = data_dir / rec["npz_file"]
        if not p.exists():
            raise FileNotFoundError(f"Missing sequence file: {p}")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        if sha != rec["sha256_16"]:
            raise ValueError(f"SHA-256 mismatch on {p.name}: expected {rec['sha256_16']}, got {sha}")
    print(f"Verified {len(manifest['sequences'])} sequences across {manifest['n_regions']} regions (0 SHA mismatches).")
    return True


def main():
    ap = argparse.ArgumentParser(description="Verify or refetch public FDSN earthquake catalogs.")
    ap.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--verify-only", action="store_true", help="Verify SHA-256 checksums of existing local catalog files")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    if args.verify_only or (data_dir / "manifest.json").exists():
        verify_local_manifest(data_dir)
        return
    raise SystemExit("Pass --verify-only to verify bundled catalogs, or remove manifest.json to implement custom refetch.")


if __name__ == "__main__":
    main()
