"""Effective spatial resolution of each location class (from displacement_histogram.csv; pandas only).

For a square grid of side L with a random origin, a ping and the device's own position d metres apart (in a
random direction) fall into the same cell with probability E_theta[(1 - |d cos t|/L)+ (1 - |d sin t|/L)+].
Averaging over the measured distances of a class (pairs at most 1 minute apart) gives A(L), the share of
the class's pings that a grid of side L assigns to the right cell. Reported per class: A at 250 m, 500 m,
1, 2, 5 km; L50, L67 and L95 (smallest L with A >= 0.50, 0.67, 0.95); and the distances within which 67%
and 95% of pairs lie (horizontal accuracy at 67% / 95% confidence, as in 3GPP TS 23.032 terms). The
unflagged-to-unflagged baseline bounds what movement within 1 minute alone contributes.

Rows per reference rule and period when the histogram has them (displacement_profile.py), with period
"all" for all periods together. Writes JOGJAPULSE_OUT/quality/effective_resolution.csv.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import numpy as np
import pandas as pd

from paths import out_path
DIST_BINS_M = (0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1250, 1500, 1750,
               2000, 2500, 3000, 4000, 5000, 7500, 10000, 15000, 20000, 30000, 50000)  # = location_quality.DIST_BINS_M

L_GRID = np.unique(np.round(np.geomspace(20, 50_000, 400)))
THETA = np.linspace(0, np.pi / 2, 181)


def p_same(d, L):
    c, s = np.abs(np.cos(THETA)), np.abs(np.sin(THETA))
    return np.mean(np.clip(1 - d * c / L, 0, None) * np.clip(1 - d * s / L, 0, None))


def quantile_from_bins(edges, w, q):
    cum = np.cumsum(w) / w.sum()
    i = int(np.searchsorted(cum, q))
    lo = edges[i]
    hi = edges[i + 1] if i + 1 < len(edges) else lo * 1.5  # last bin is open: upper edge taken as 1.5 x its lower edge
    before = cum[i - 1] if i else 0.0
    return lo + (hi - lo) * (q - before) / (cum[i] - before) if cum[i] > before else lo


hist = pd.read_csv(out_path("quality", "displacement_histogram.csv"))
hist = hist[hist["gap_band"] == "<=1 min"]
for col, default in (("reference", "ref_ok"), ("period", "all")):  # histograms written before these columns
    if col not in hist:
        hist[col] = default
# every period, and all periods together
hist = pd.concat([hist, hist.assign(period="all")]) if (hist["period"] != "all").any() else hist
rows = []
for (reference, period, measure), g in hist.groupby(["reference", "period", "measure"]):
    b = g.groupby("from_m")["pairs"].sum().reindex(list(DIST_BINS_M), fill_value=0)
    edges = list(b.index)
    mids = np.array([(edges[i] + edges[i + 1]) / 2 if i + 1 < len(edges) else edges[i] * 1.25 for i in range(len(edges))])
    w = b.to_numpy(float)
    A = np.array([np.sum(w * np.array([p_same(d, L) for d in mids])) / w.sum() for L in L_GRID])
    row = {"reference": reference, "period": period, "measure": measure, "pairs": int(w.sum())}
    for L in (250, 500, 1000, 2000, 5000):
        row[f"A_{L}m_pct"] = float(np.sum(w * np.array([p_same(d, L) for d in mids])) / w.sum() * 100)  # unrounded
    for q in (0.50, 0.67, 0.95):
        ok = np.where(A >= q)[0]
        row[f"L{int(q * 100)}_m"] = float(L_GRID[ok[0]]) if len(ok) else np.nan
    row["accuracy_67_m"] = quantile_from_bins(edges, w, 0.67)  # unrounded; rounded once, where published
    row["accuracy_95_m"] = quantile_from_bins(edges, w, 0.95)
    rows.append(row)
out = pd.DataFrame(rows).sort_values(["reference", "period", "accuracy_67_m"])
out.to_csv(out_path("quality", "effective_resolution.csv"), index=False)
pd.set_option("display.width", 220)
print(out.to_string(index=False))
