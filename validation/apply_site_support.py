"""Apply the device-based support rule to the judged sites (local, pandas; no individual data).

Reads quality_points.csv (the judged sites of release/classify_locations.py) and review_site_support.csv
(validation/review_checks.py: pairs, devices among them, DIY pairs and devices, median distance and same-kapanewon
share per site, reference rule and time window), checks that the rule used (ref_ok, 30 minutes) reproduces the pairs,
median distance and kapanewon share of quality_points.csv, and rewrites quality_points.csv with pair_devices,
diy_pairs, diy_pair_devices, verified (supported: at least 20 pairs from at least five devices and DIY pairs from at
least five devices) and site_class sink, shared or unresolved, as release/location_quality.judge_sites now gives
them in step 4 of release/classify_locations.py.

Usage: python validation/apply_site_support.py <quality folder> [<copy of quality_points.csv to update as well>]
"""
import os
import sys

import numpy as np
import pandas as pd

MIN_PAIRS, MIN_PAIR_DEVICES, ZONE_MIN_SHARE, SINK_MIN_P50_M = 20, 5, 0.5, 1100  # release/location_quality.py
GRID_MAX_P50_M, COARSE_MAX_DECIMALS = 250, 2
SITE = ["lat_e5", "lon_e5"]


def judge(c):
    """site_class, verified, zone_ok and grid_ok, as location_quality.judge_sites."""
    c = c.copy()
    for k in ("pairs", "pair_devices", "diy_pair_devices", "diy_pairs"):
        c[k] = c[k].fillna(0).astype(int)
    c["verified"] = ((c["pairs"] >= MIN_PAIRS) & (c["pair_devices"] >= MIN_PAIR_DEVICES)
                     & (c["diy_pair_devices"] >= MIN_PAIR_DEVICES) & c["same_zone_share"].notna())
    c["zone_ok"] = ~c["verified"] | (c["same_zone_share"] >= ZONE_MIN_SHARE) | (c["p50_m"] <= SINK_MIN_P50_M)
    c["grid_ok"] = c["verified"] & c["zone_ok"] & (c["p50_m"] <= GRID_MAX_P50_M) & (c["decimals"] > COARSE_MAX_DECIMALS)
    c["site_class"] = np.select([~c["verified"], ~c["zone_ok"]], ["unresolved", "sink"], "shared")
    return c


def main(quality, extra=None):
    qp = pd.read_csv(os.path.join(quality, "quality_points.csv"))
    sup = pd.read_csv(os.path.join(quality, "review_site_support.csv"))
    base = sup[(sup["reference"] == "ref_ok") & (sup["window_s"] == 1800)].drop(columns=["reference", "window_s"])
    m = qp[SITE + ["pairs", "p50_m", "same_zone_share"]].merge(base, on=SITE, how="left", suffixes=("", "_new"))
    m["pairs_new"] = m["pairs_new"].fillna(0)
    assert (m["pairs"].fillna(0).astype(int) == m["pairs_new"].astype(int)).all(), "pairs not reproduced"
    assert np.allclose(m["p50_m"].fillna(-1), m["p50_m_new"].fillna(-1)), "median distance not reproduced"
    assert np.allclose(m["same_zone_share"].fillna(-1), m["same_zone_share_new"].fillna(-1)), "kapanewon share not reproduced"
    old = qp["site_class"].copy()
    keep = [c for c in qp.columns if c not in ("pair_devices", "diy_pairs", "diy_pair_devices")]
    out = judge(qp[keep].drop(columns=["p50_m", "same_zone_share", "pairs"])
                .merge(base[SITE + ["pairs", "pair_devices", "p50_m", "same_zone_share", "diy_pairs", "diy_pair_devices"]],
                       on=SITE, how="left"))
    cols = []
    for c in keep:  # the columns of quality_points.csv, with the device counts next to pairs and the kapanewon share
        cols.append(c)
        cols += {"pairs": ["pair_devices"], "same_zone_share": ["diy_pairs", "diy_pair_devices"]}.get(c, [])
    out = out[cols]
    print(pd.crosstab(old, out["site_class"]).to_string())
    for path in [os.path.join(quality, "quality_points.csv")] + ([extra] if extra else []):
        out.to_csv(path, index=False)
        print("written", path)


if __name__ == "__main__":
    main(*sys.argv[1:3])
