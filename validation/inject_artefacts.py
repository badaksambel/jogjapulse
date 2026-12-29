"""Copy of the synthetic sample with injected location artefacts and truth labels, for testing
release/location_quality.py (the shipped sample has none: its coordinates are random 6-decimal points).

The shipped file sample/pings_synthetic.parquet is only read. The copy is written to
JOGJAPULSE_OUT/pings_with_artefacts.parquet (git-ignored) with one extra column, `truth`:

  device      untouched sample pings, and a dense real place (devices jittered by about 15 m around one point)
  sink        default coordinates reported by many devices that are elsewhere at the time: one with 4
              decimals, written in the three numeric forms found in the source (110.3646, the 32-bit float
              form 110.3646011352539, and that value one double-precision step away) and in a fourth form
              0.6 m off that rounds onto the next site, and one with 1 decimal
  cell        the vendor centre of the S2 level-12 cell that contains the device's own position (the computed
              centre moved by the median vendor offset, location_quality.VENDOR_OFFSET_M), float64 and float32
  cross       one coordinate of that vendor centre, the other of the device's own position (more than 100 m
              from the centre)
  android_grid the device's own position snapped to the 2 km approximate-location grid of AOSP LocationFudger
  shared      one full-precision coordinate reported by many devices that are at that place at the time;
              and one on a kapanewon border, with devices up to a few hundred metres away on both sides
              (it must not be a sink)
  coarse      coordinates of existing pings written with 2 decimals
  rounded     coordinates with 3 decimals
  duplicate   exact copies of existing pings

Run with the Spark environment (needs pyarrow):  .venv-spark/bin/python validation/inject_artefacts.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import numpy as np
import pandas as pd
import s2sphere as s2
import shapely.wkt

from paths import ROOT, out_path

SEED = 20220403
SAMPLE = os.path.join(ROOT, "sample", "pings_synthetic.parquet")
OUT = out_path("pings_with_artefacts.parquet")
M_PER_DEG = 111_000

SINK = (-7.8035, 110.3646)                 # 4 decimals, as the largest default point of the source
SINK_COARSE = (-7.8, 110.3)                # 1 decimal
SHARED = (-7.770512, 110.378431)           # full precision: a network-derived fix at a real place
PLACE = (-7.782800, 110.360800)            # a real dense place
N_SINK, N_SHARED, N_PLACE, N_COARSE, N_ROUNDED, N_DUPLICATE = 1800, 400, 800, 300, 300, 500
N_CELL, N_BORDER, N_CROSS, N_ANDROID = 1200, 400, 600, 400
VENDOR_OFFSET_M = (-1.15, 1.31)            # as location_quality.VENDOR_OFFSET_M (north, east)
BORDER_KAPANEWON = "GONDOMANAN"            # the border site is the first vertex of this kapanewon

rng = np.random.default_rng(SEED)
src = pd.read_parquet(SAMPLE)
src["truth"] = "device"
devices = src["maid"].unique()


def hosts(n):
    """One existing ping of each of n random devices: the injected ping follows it by a minute."""
    chosen = rng.choice(devices, n, replace=False)
    return src[src["maid"].isin(chosen)].groupby("maid").sample(1, random_state=int(rng.integers(1 << 31))).copy()


def after(host, seconds, lat, lon, truth):
    new = host.copy()
    new["timestamp"] = new["timestamp"] + seconds
    new["datetime"] = new["datetime"] + pd.to_timedelta(seconds, unit="s")
    new["month"] = (new["datetime"].dt.year * 100 + new["datetime"].dt.month).astype(src["month"].dtype)
    new["latitude"], new["longitude"], new["truth"] = lat, lon, truth
    return new


def jitter(n, metres):
    return rng.normal(0, metres / M_PER_DEG, n)


parts = [src]

# Sink: the devices are wherever their host ping is; the three numeric forms of one longitude
h = hosts(N_SINK)
f32 = float(np.float32(SINK[1]))
forms = np.array([SINK[1], f32, np.nextafter(f32, np.inf), SINK[1] + 0.000006])
parts.append(after(h, 60, SINK[0], forms[np.arange(len(h)) % 4], "sink"))

# Default coordinate with one decimal
h = hosts(N_COARSE)
parts.append(after(h, 60, SINK_COARSE[0], float(np.float32(SINK_COARSE[1])), "sink"))

# Shared full-precision fix: the device is at the place (a jittered full-precision ping 30 s later)
h = hosts(N_SHARED)
parts.append(after(h, 600, SHARED[0], SHARED[1], "shared"))
parts.append(after(h, 630, np.round(SHARED[0] + jitter(len(h), 20), 6), np.round(SHARED[1] + jitter(len(h), 20), 6), "device"))

# S2 cell centre: the device reports the centre of the level-12 cell that contains its own position
h = hosts(N_CELL)
def vendor_centre(lat, lon):
    cells = [s2.CellId.from_lat_lng(s2.LatLng.from_degrees(a, b)).parent(12).to_lat_lng() for a, b in zip(lat, lon)]
    c_lat = np.array([c.lat().degrees for c in cells])
    c_lon = np.array([c.lng().degrees for c in cells])
    return (np.round(c_lat + VENDOR_OFFSET_M[0] / 111_194.0, 5),
            np.round(c_lon + VENDOR_OFFSET_M[1] / (111_194.0 * np.cos(np.radians(c_lat))), 5))


lat_c, lon_c = vendor_centre(h["latitude"].to_numpy(), h["longitude"].to_numpy())
f32_form = np.arange(len(h)) % 2 == 1
parts.append(after(h, 60, np.where(f32_form, lat_c.astype(np.float32).astype(float), lat_c),
                   np.where(f32_form, lon_c.astype(np.float32).astype(float), lon_c), "cell"))

# Cross: one coordinate of the vendor centre, the other of the device's own position (> 100 m from the centre)
h = hosts(N_CROSS)
v_lat, v_lon = vendor_centre(h["latitude"].to_numpy(), h["longitude"].to_numpy())
de = (h["longitude"].to_numpy() - v_lon) * 111_194.0 * np.cos(np.radians(v_lat))
dn = (h["latitude"].to_numpy() - v_lat) * 111_194.0
keep_lon = np.abs(de) > 100                   # on the east-west line through the centre: latitude of the centre
keep_lat = ~keep_lon & (np.abs(dn) > 100)     # otherwise on the north-south line: longitude of the centre
ok = keep_lon | keep_lat
h, v_lat, v_lon, keep_lon = h[ok], v_lat[ok], v_lon[ok], keep_lon[ok]
parts.append(after(h, 90, np.where(keep_lon, v_lat, h["latitude"].to_numpy()), np.where(keep_lon, h["longitude"].to_numpy(), v_lon), "cross"))

# Android approximate location: the device's own position snapped to the 2 km LocationFudger grid
h = hosts(N_ANDROID)
step_lat = 2000.0 / 111_000.0
node_lat = np.round(h["latitude"].to_numpy() / step_lat) * step_lat
step_lon = 2000.0 / (111_000.0 * np.cos(np.radians(node_lat)))
node_lon = np.round(h["longitude"].to_numpy() / step_lon) * step_lon
parts.append(after(h, 120, node_lat, node_lon, "android_grid"))

# Shared position on a kapanewon border: devices within a few hundred metres, on both sides
kap = pd.read_csv(os.path.join(ROOT, "release", "data", "kapanewon_wkt.csv"))
poly = shapely.wkt.loads(kap.loc[kap["KEC_KAPN"] == BORDER_KAPANEWON, "wkt"].iloc[0])
poly = max(poly.geoms, key=lambda g: g.area) if poly.geom_type == "MultiPolygon" else poly
vx, vy = poly.exterior.coords[0]                    # a vertex; the site sits 10 m inside, towards the centroid
cx, cy = poly.centroid.x, poly.centroid.y
step = 10 / M_PER_DEG / np.hypot(cx - vx, cy - vy)
BORDER = (round(vy + (cy - vy) * step, 6), round(vx + (cx - vx) * step, 6))
h = hosts(N_BORDER)
parts.append(after(h, 1200, BORDER[0], BORDER[1], "shared"))
parts.append(after(h, 1230, np.round(BORDER[0] + jitter(len(h), 250), 6), np.round(BORDER[1] + jitter(len(h), 250), 6), "device"))

# Real dense place: several full-precision pings per device, jittered by about 15 m
h = hosts(N_PLACE)
for k in range(3):
    parts.append(after(h, 900 + 60 * k, np.round(PLACE[0] + jitter(len(h), 15), 6), np.round(PLACE[1] + jitter(len(h), 15), 6), "device"))

# Coordinates of existing pings written with 2 and with 3 decimals
for n, decimals, truth in ((N_COARSE, 2, "coarse"), (N_ROUNDED, 3, "rounded")):
    h = hosts(n)
    parts.append(after(h, 60, h["latitude"].round(decimals).to_numpy(), h["longitude"].round(decimals).to_numpy(), truth))

# Exact duplicates of existing pings
dup = src.sample(N_DUPLICATE, random_state=int(rng.integers(1 << 31))).copy()
dup["truth"] = "duplicate"
parts.append(dup)

out = pd.concat(parts, ignore_index=True)
out.to_parquet(OUT, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)  # microseconds, as the sample (Spark 3.5 cannot read nanoseconds)
print(out["truth"].value_counts().to_string())
print(f"Saved {OUT}: {len(out):,} pings from {out['maid'].nunique():,} devices (sample: {len(src):,})")
