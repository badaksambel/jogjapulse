"""Measured uncertainty per location-quality class (table 2 of the article and figure 7b).

Reads JOGJAPULSE_OUT/quality/displacement_histogram.csv and displacement_coverage.csv
(displacement_profile.py). For each measure (class, or the device_baseline) and time window (pairs up to 1, up to
5 and up to 30 minutes apart; the histogram bands are cumulated) it gives the pairs, the median distance
(interpolated within its bin), the share within 250 m (half a grid cell) and the share in the same
kapanewon, each with a standard error from the 10 groups of devices (sd of the group estimates / sqrt 10),
overall and for the city (Kota Yogyakarta) and the kabupaten.

Writes JOGJAPULSE_OUT/quality/uncertainty_by_class.csv and prints the table.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import numpy as np
import pandas as pd

from paths import out_path
DIST_BINS_M = (0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1250, 1500, 1750,
               2000, 2500, 3000, 4000, 5000, 7500, 10000, 15000, 20000, 30000, 50000)  # = location_quality.DIST_BINS_M

WINDOWS = {"<=1 min": ["<=1 min"], "<=5 min": ["<=1 min", "1-5 min"], "<=30 min": ["<=1 min", "1-5 min", "5-30 min"]}
GRID_HALF_CELL_M = 250


def median_from_bins(edges, counts):
    """Median of a binned distance, linear within the bin (the last bin is open: its lower edge)."""
    counts = np.asarray(counts, dtype=float)
    if counts.sum() == 0:
        return np.nan
    cum = np.cumsum(counts) / counts.sum()
    i = int(np.searchsorted(cum, 0.5))
    lo = edges[i]
    hi = edges[i + 1] if i + 1 < len(edges) else lo
    before = cum[i - 1] if i else 0.0
    return lo + (hi - lo) * (0.5 - before) / (cum[i] - before)


def stats(h):
    by_bin = h.groupby("from_m")["pairs"].sum().reindex(list(DIST_BINS_M), fill_value=0)
    pairs = by_bin.sum()
    return {"pairs": int(pairs),
            "median_m": median_from_bins(list(by_bin.index), by_bin.to_numpy()),
            "within_250m_pct": by_bin[by_bin.index < GRID_HALF_CELL_M].sum() / pairs * 100 if pairs else np.nan,
            "same_kapanewon_pct": h.loc[h["same_zone"], "pairs"].sum() / pairs * 100 if pairs else np.nan}


hist = pd.read_csv(out_path("quality", "displacement_histogram.csv"))
hist["same_zone"] = hist["same_zone"].astype(str).str.lower() == "true"
for col, default in (("reference", "ref_ok"), ("period", "all")):  # histograms written before these columns
    if col not in hist:
        hist[col] = default
hist = pd.concat([hist, hist.assign(period="all")]) if (hist["period"] != "all").any() else hist
rows = []
for (reference, period, measure), g_m in hist.groupby(["reference", "period", "measure"]):
    for window, bands in WINDOWS.items():
        g_w = g_m[g_m["gap_band"].isin(bands)]
        for area, g in [("all", g_w), ("city", g_w[g_w["area"] == "city"]), ("kabupaten", g_w[g_w["area"] == "kabupaten"])]:
            row = {"reference": reference, "period": period, "measure": measure, "window": window, "area": area, **stats(g)}
            groups = pd.DataFrame([stats(gg) for _, gg in g.groupby("grp")])
            for k in ("median_m", "within_250m_pct", "same_kapanewon_pct"):
                row[f"{k}_se"] = groups[k].std(ddof=1) / np.sqrt(len(groups)) if len(groups) > 1 else np.nan
            rows.append(row)
out = pd.DataFrame(rows)

cov_path = out_path("quality", "displacement_coverage.csv")
if os.path.exists(cov_path):
    cov = pd.read_csv(cov_path)
    if "reference" not in cov:
        cov["reference"] = "ref_ok"
    cov = cov[["reference", "measure", "pings", "devices", "pair_share_pct", "devices_with_pair"]]
    out = out.merge(cov, on=["reference", "measure"], how="left")
# unrounded; rounded once, where published
out.to_csv(out_path("quality", "uncertainty_by_class.csv"), index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
show = ["reference", "period", "measure", "window", "area", "pairs", "median_m", "median_m_se", "within_250m_pct", "within_250m_pct_se",
        "same_kapanewon_pct", "same_kapanewon_pct_se"]
print(out.loc[(out["window"] == "<=1 min") & (out["period"].isin(["all", "-"])), show].to_string(index=False))
