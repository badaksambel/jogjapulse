#!/usr/bin/env python3
"""Every number quoted in the coordinate-signature parts of the article, computed from aggregate result files.

Usage: python validation/contribution_numbers.py <work folder> [<output folder of the unflagged-only run>]
The work folder holds the aggregate inputs listed below; the script writes <work>/analysis_v4/numbers.json, from
which the article texts are formatted, so that every number in the text has one source. Inputs (all aggregates):
  analysis_v4/quality/   class_mix_hourly.csv (all source pings), class_mix_hourly_retained.csv, class_mix_daily_wib_retained.csv,
                         separation_support.csv, binary_lattice.csv and displacement_histogram.csv (J30; the separation
                         tables via effective_resolution.py and uncertainty_table.py), home_transitions.csv (J18; its ND
                         rows are replaced by home_transitions_nested.csv of J28b), quality_points.csv (J12e with
                         validation/apply_site_support.py), review_*.csv (J29, J31), site_device_weights.csv (J32),
                         trust_summary.csv (J21), s2_radial_profile.csv (J17a), home_transitions_thin.csv (J24b) and
                         home_transitions_nolattice.csv (J34)
  analysis_v4/tables/    product_effects.csv (validation/product_effects.py)
  analysis_v4/behaviour_v11/, behaviour_uf/   behaviour_checks.csv (validation/behaviour_checks.py)
  release_v1.1/, release_v1.2_candidate/flags/
  cluster_runs/j28b_nested_nd, j24b_thinning_v11, j34_no_lattice and the unflagged-only run: od_origin_homes_monthly.csv
  cluster/logs/   driver logs of J1, J24b, J28b, J29, J34 and the unflagged-only run (ping counts, panel sizes)
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import sys
W = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("JOGJAPULSE_WORK", "."))
# products of the run on unflagged positions only (JOGJAPULSE_FILTER=device), second argument
UF_OUTPUT = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(W, "cluster_runs", "variant_V6_device_v3", "output"))
Q = os.path.join(W, "analysis_v4", "quality")
PERIODS = [("1-31 Dec", "2021-12-01", "2021-12-31"), ("1-18 Jan", "2022-01-01", "2022-01-18"),
           ("19 Jan-15 Feb", "2022-01-19", "2022-02-15"), ("16 Feb-30 Apr", "2022-02-16", "2022-04-30")]
N = {}
SITE = ["lat_e5", "lon_e5"]


def q(name, **kw):
    return pd.read_csv(os.path.join(Q, name), **kw)


def shares():
    for name, f in (("source", "class_mix_hourly.csv"), ("retained", "class_mix_hourly_retained.csv")):
        d = q(f, parse_dates=["date"])
        for lab, a, b in PERIODS + [("all", "2021-12-01", "2022-04-30")]:
            x = d[(d.date >= a) & (d.date <= b)].groupby("quality_class").pings.sum()
            N[f"share_{name}_{lab}"] = (x / x.sum() * 100).round(6).to_dict()  # rounded once, in the text
        tot = d.pings.sum()
        N[f"pings_{name}"] = int(tot)
        N[f"default_pings_{name}"] = int(d.loc[d.quality_class == "sink", "pings"].sum())
        n = d[d.hour <= 4]
        for lab, a, b in PERIODS + [("6 Mar-2 Apr", "2022-03-06", "2022-04-02")]:
            y = n[(n.date >= a) & (n.date <= b)].pivot_table(index="date", columns="quality_class", values="pings", aggfunc="sum").fillna(0)
            N[f"night_default_median_{name}_{lab}"] = float((y["sink"] / y.sum(axis=1) * 100).median())
    d = q("class_mix_hourly.csv", parse_dates=["date"])
    d["ts"] = d.date + pd.to_timedelta(d.hour, unit="h")
    w = d.pivot_table(index="ts", columns="quality_class", values="pings", aggfunc="sum").fillna(0)
    sh = w["android_grid"] / w.sum(axis=1) * 100
    hi = sh[sh > 5]
    win = w.loc[:hi.index.max()]
    N["android_hours"] = int(len(hi))
    N["android_share_in_window"] = float(win["android_grid"].sum() / win.sum().sum() * 100)
    N["android_class_in_window"] = float(win["android_grid"].sum() / w["android_grid"].sum() * 100)
    N["android_max_daily_share_after"] = float((w.loc[hi.index.max() + pd.Timedelta(hours=1):].resample("D").sum()
                                                .pipe(lambda x: x["android_grid"] / x.sum(axis=1) * 100)).max())


def removed_sites():
    qp = q("quality_points.csv")
    dp = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "default_points.csv"))
    keys = set(zip((dp.latitude * 1e5).round().astype(int), (dp.longitude * 1e5).round().astype(int)))
    sites = {}
    for lat, lon in keys:  # a removed pair belongs to the judged site at its key or a lattice neighbour
        near = qp[(abs(qp.lat_e5 - lat) <= 1) & (abs(qp.lon_e5 - lon) <= 1)]
        if len(near):
            r = near.iloc[0]
            sites[(r.lat_e5, r.lon_e5)] = r.site_class
    N["removed_pairs"] = len(dp)
    N["removed_sites"] = len(sites)  # every removed pair lies at a judged site or its lattice neighbour
    assert all(any(abs(a - s[0]) <= 1 and abs(b - s[1]) <= 1 for s in sites) for a, b in keys), "unmatched removed pair"
    N["removed_site_keys"] = sorted(f"{a}_{b}" for a, b in sites)
    N["removed_sites_judged"] = len(sites)
    N["removed_sites_default"] = sum(v == "sink" for v in sites.values())
    N["default_sites"] = int((qp.site_class == "sink").sum())
    N["shared_sites"] = int((qp.site_class == "shared").sum())
    N["shared_unverified"] = int(((qp.site_class == "shared") & ~qp.verified.astype(bool)).sum())


def homes_and_effects():
    t = q("home_transitions.csv")
    if os.path.exists(os.path.join(Q, "home_transitions_nested.csv")):  # without defaults, nested in v1.1 (J28b)
        t = pd.concat([t[t.variant != "ND"], q("home_transitions_nested.csv").assign(variant="ND")])
    if os.path.exists(os.path.join(Q, "home_transitions_thin.csv")):  # random-thinning control (J24b)
        t = pd.concat([t, q("home_transitions_thin.csv")])
    if os.path.exists(os.path.join(Q, "home_transitions_nolattice.csv")):  # without the lattice classes (J34)
        t = pd.concat([t, q("home_transitions_nolattice.csv")])
    for v, g in t.groupby("variant"):
        base = g.loc[g.outcome != "gained", "devices"].sum()
        N[f"homes_{v}"] = {o: float(g.loc[g.outcome == o, "devices"].sum() / base * 100) for o in ("kept", "changed", "lost")}
    p = os.path.join(W, "analysis_v4", "tables", "product_effects.csv")
    if os.path.exists(p):
        e = pd.read_csv(p)
        N["effects"] = {f"{r.statistic}|{r.variant}|{r.month}": [r.value, getattr(r, "lo", None), getattr(r, "hi", None)]
                        for r in e.itertuples()}


def behaviour():
    for name in ("v11", "uf"):
        f = os.path.join(W, "analysis_v4", f"behaviour_{name}", "behaviour_checks.csv")
        if os.path.exists(f):
            b = pd.read_csv(f)
            N[f"behaviour_{name}"] = {f"{r.check}|{r.statistic}": float(r.value) for r in b.itertuples()
                                      if r.check in ("predawn", "new_years_eve")}
        d = os.path.join(W, "analysis_v4", f"behaviour_{name}", "behaviour_predawn_daily.csv")
        if os.path.exists(d):  # without the mornings of 3-5 April, next to the change of the signature mix on 3 April
            sh = pd.read_csv(d, parse_dates=["morning"]).set_index("morning").predawn_share_pct
            before, late = sh["2022-03-05":"2022-04-01"], sh["2022-04-06":"2022-04-30"]
            N[f"predawn_without_3_5_april_{name}"] = {"before_pct": float(before.mean()), "ramadan_pct": float(late.mean()),
                                                      "ratio": float(late.mean() / before.mean()), "mornings": int(len(late))}
            # also without the morning of 20 April, which ends the 24 hours from 07:00 WIB on 19 April (few unflagged pings)
            late2 = late.drop(pd.Timestamp("2022-04-20"), errors="ignore")
            N[f"predawn_without_3_5_20_april_{name}"] = {"ratio": float(late2.mean() / before.mean()), "mornings": int(len(late2))}
            # only 17-30 April, after the 4-16 April regime of fewer unflagged pings and more defaults (Usage Notes)
            late3 = sh["2022-04-17":"2022-04-30"].drop(pd.Timestamp("2022-04-20"), errors="ignore")
            N[f"predawn_17_30_april_{name}"] = {"ratio": float(late3.mean() / before.mean()), "mornings": int(len(late3))}
    # share of the pre-dawn kapanewon-hours (03:00-04:59 WIB, 78 kapanewon, 28 mornings per window) published in v1.1
    bv = N.get("behaviour_v11", {})
    N["predawn_published_share"] = {w: float(bv.get(f"predawn|published_predawn_rows_{w}", 0) / (78 * 2 * 28) * 100)
                                    for w in ("before", "ramadan")}
    # New Year's Eve check: the evening share of the three kemantren on 1 December (first day of data), v1.1
    k = pd.read_csv(os.path.join(W, "release_v1.1", "presence_kapanewon_hourly.csv"))
    ev = k[(k.hour >= 20) & k.date.str.startswith("2021-12")]
    core = ev.kapanewon.str.upper().isin(["GONDOMANAN", "DANUREJAN", "GEDONGTENGEN"])
    share = ev[core].groupby("date").n_maids.sum() / ev.groupby("date").n_maids.sum() * 100
    base = share["2021-12-02":"2021-12-30"]
    with1 = share["2021-12-01":"2021-12-30"]
    N["nye_dec1_v11"] = {"dec1_pct": float(share["2021-12-01"]), "z": float((share["2021-12-01"] - base.mean()) / base.std()),
                         "z_31_with_dec1": float((share["2021-12-31"] - with1.mean()) / with1.std())}
    # distance from the three kemantren to the nearest computed S2 centre (UTM 49S)
    from pyproj import Transformer
    from shapely import wkt
    from shapely.geometry import Point
    from shapely.ops import transform
    tr = Transformer.from_crs("EPSG:4326", "EPSG:32749", always_xy=True)
    kp = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "kapanewon_wkt.csv"))
    cen = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_level12_centres.csv"))
    pts = [Point(x, y) for x, y in zip(*tr.transform(cen.s2_lon.values, cen.s2_lat.values))]
    dists = []
    for name in ("GONDOMANAN", "DANUREJAN", "GEDONGTENGEN"):
        row = kp[kp.apply(lambda r: name in " ".join(map(str, r.values)).upper(), axis=1)]
        g = transform(lambda x, y: tr.transform(x, y), wkt.loads(row.iloc[0].wkt))
        dists.append(min(g.distance(p) for p in pts))
    N["nye_kemantren_to_s2_m"] = [float(min(dists)), float(max(dists))]


def separation():
    p = os.path.join(Q, "effective_resolution.csv")
    if not os.path.exists(p):
        return
    e, u, c = q("effective_resolution.csv"), q("uncertainty_by_class.csv"), q("displacement_coverage.csv")
    for ref in sorted(e.reference.unique()):
        ee = e[(e.reference == ref) & (e.period == "all")].set_index("measure")
        uu = u[(u.reference == ref) & (u.period == "all") & (u.window == "<=1 min")].pivot_table(index="measure", columns="area", values="same_kapanewon_pct")
        cc = c[c.reference == ref].set_index("measure")
        N[f"separation_{ref}"] = {m: {"pairs": int(ee.loc[m, "pairs"]), "coverage_pct": float(cc.loc[m, "pair_share_pct"]),
                                      "p67_m": float(ee.loc[m, "accuracy_67_m"]), "p95_m": float(ee.loc[m, "accuracy_95_m"]),
                                      "cell500_pct": float(ee.loc[m, "A_500m_pct"]), "cell2k_pct": float(ee.loc[m, "A_2000m_pct"]),
                                      "kap_pct": float(uu.loc[m, "all"]), "kap_city_pct": float(uu.loc[m, "city"]),
                                      "kap_kab_pct": float(uu.loc[m, "kabupaten"])}  # unrounded; rounded once in the text
                                  for m in ee.index if m in uu.index and m in cc.index}


def radial_excess():
    p = os.path.join(Q, "s2_radial_profile.csv")
    fig = os.path.join(W, "analysis_v4", "figures", "location_quality_figure.csv")
    if not (os.path.exists(p) and os.path.exists(fig)):
        return
    prof, f = pd.read_csv(p), pd.read_csv(fig)
    b = f[f.panel == "c"].copy()
    b["x"] = b.x.astype(int)
    late = b[b.series == "16 Feb-30 Apr"].set_index("x").y
    mix = q("class_mix_hourly.csv", parse_dates=["date"])
    out = {}
    for lab, lo, hi in PERIODS:
        r = b[b.series == lab].set_index("x").y
        dev = prof[(prof.quality_class == "device") & (prof.regime == lab)].groupby("ring_from_m").pings.sum()
        rings = [k for k in r.index if 50 <= k < 1000]
        excess = sum(dev.get(k, 0) * max(0.0, 1 - late.loc[k] / r.loc[k]) for k in rings)
        unfl = mix[(mix.date >= lo) & (mix.date <= hi) & (mix.quality_class == "device")].pings.sum()
        excess60 = sum(dev.get(k, 0) * max(0.0, 1 - late.loc[k] / r.loc[k]) for k in rings if k >= 60)
        out[lab] = {"ratio_50_100": float(r.loc[50:99].mean()), "ratio_60_100": float(r.loc[60:99].mean()),
                    "excess_share_of_unflagged_pct": float(excess / unfl * 100),
                    "excess_from_60_pct": float(excess60 / unfl * 100)}
    N["radial"] = out


def grades():
    p = os.path.join(Q, "trust_summary.csv")
    if not os.path.exists(p):
        return
    sys.path.insert(0, os.path.join(W, "repo_full", "release"))
    from quality_flags import support_summary  # unrounded, from the grade files and the released rows
    s = support_summary(Q, os.path.join(W, "release_v1.1"))
    key = {"presence_cell500m_daily": "A_cell500m_daily", "presence_kapanewon_hourly": "B_kapanewon_hourly"}
    N["grades"] = {f"{key[r.product]}|{r.month}|{r.grade}": [float(r.rows_pct), float(r.presence_pct)] for r in s.itertuples()}
    flags = os.path.join(W, "release_v1.2_candidate", "flags")
    lat = os.path.join(flags, "cell500m_lattice.csv")
    gr = os.path.join(flags, "support_cell500m_daily.csv")  # the published grades
    if os.path.exists(lat) and os.path.exists(gr):
        g = pd.read_csv(os.path.join(W, "release_v1.1", "presence_cell500m_daily.csv"))
        g = g.merge(pd.read_csv(lat), on="cell_id").merge(pd.read_csv(gr), on=["cell_id", "date"])
        dec = g[g.date.str.startswith("2021-12")]
        s2 = dec[dec.holds_s2_centre]
        N["s2_cells"] = {"cells": int(pd.read_csv(lat).holds_s2_centre.sum()), "cells_total": len(pd.read_csv(lat)),
                         "dec_presence_pct": float(s2.n_maids.sum() / dec.n_maids.sum() * 100),
                         "dec_grade_c_pct": float(s2.loc[s2.grade == "C", "n_maids"].sum() / s2.n_maids.sum() * 100)}


def pairs_and_periods():
    """Pairs at most 1 min apart (strict reference) as a share of the class's source pings, per period; the
    unflagged agreement per period; defaults by night and by day in the retained pings; the December evenings."""
    e = q("effective_resolution.csv")
    e = e[e.reference == "ref_strict"]
    src = q("class_mix_hourly.csv", parse_dates=["date"])
    out = {}
    for lab, a, b in PERIODS + [("all", "2021-12-01", "2022-04-30")]:
        pings = src[(src.date >= a) & (src.date <= b)].groupby("quality_class").pings.sum()
        for r in e[e.period == lab].itertuples():
            cls = "device" if r.measure == "device_baseline" else r.measure
            out[f"{r.measure}|{lab}"] = {"pairs": int(r.pairs), "pct_of_pings": float(r.pairs / pings.get(cls, np.nan) * 100),
                                         "p67_m": r.accuracy_67_m, "p95_m": r.accuracy_95_m, "cell500_pct": r.A_500m_pct}
    N["pairs"] = out
    ret = q("class_mix_hourly_retained.csv", parse_dates=["date"])
    for lab, a, b in (("1-31 Dec", "2021-12-01", "2021-12-31"), ("5 Mar-1 Apr", "2022-03-05", "2022-04-01")):
        d = ret[(ret.date >= a) & (ret.date <= b)]
        for band, hrs in (("night", range(0, 5)), ("day", range(9, 17))):
            x = d[d.hour.isin(hrs)].pivot_table(index="date", columns="quality_class", values="pings", aggfunc="sum").fillna(0)
            N[f"default_{band}_retained_{lab}"] = float((x["sink"] / x.sum(axis=1) * 100).median())
    h = pd.read_csv(os.path.join(W, "release_v1.1", "presence_kapanewon_hourly.csv"), dtype={"kapanewon_code": str})
    ev = h[(h.hour >= 20) & h.date.str.startswith("2021-12")]
    core = ev.kapanewon.str.upper().isin(["GONDOMANAN", "DANUREJAN", "GEDONGTENGEN"])
    share = (ev[core].groupby("date").n_maids.sum() / ev.groupby("date").n_maids.sum() * 100).sort_values(ascending=False)
    N["nye_rank_all_31"] = int(list(share.index).index("2021-12-31") + 1)
    N["nye_top_evening"] = share.index[0]
    d1 = src[(src.date == "2021-12-01") & (src.hour >= 20)].groupby("quality_class").pings.sum()
    N["android_share_evening_1dec"] = float(d1.get("android_grid", 0) / d1.sum() * 100)


def far_reference_and_reconciliation():
    """Same-unit shares with the far reference (fit rule), the threshold range over which the fit decisions hold,
    and the split of the retained default pings."""
    u = q("uncertainty_by_class.csv")
    e = q("effective_resolution.csv")
    vals = {}
    for ref in ("ref_strict", "ref_far"):
        uu = u[(u.reference == ref) & (u.period == "all") & (u.window == "<=1 min")].pivot_table(index="measure", columns="area", values="same_kapanewon_pct")
        ee = e[(e.reference == ref) & (e.period == "all")].set_index("measure")
        for m in uu.index:
            vals[(ref, m)] = {"kab": float(uu.loc[m, "kabupaten"]), "city": float(uu.loc[m, "city"]), "cell500": float(ee.loc[m, "A_500m_pct"])}
    N["far"] = {m: vals[("ref_far", m)] for (r, m) in vals if r == "ref_far"}
    fit = {"device_baseline": ("cell500", "kab", "city"), "shared": ("kab",)}
    worst_fit = min(min(vals[(r, m)][k] for r in ("ref_strict", "ref_far")) for m, ks in fit.items() for k in ks)
    unfit = [("cross", "kab"), ("cross", "city"), ("cell", "kab"), ("cell", "city"), ("android_grid", "kab"), ("shared", "city"),
             ("cross", "cell500"), ("shared", "cell500"), ("cell", "cell500"), ("android_grid", "cell500")]
    mins = [min(vals[(r, m)][k] for r in ("ref_strict", "ref_far")) for m, k in unfit]
    best_unfit = max(v for v in mins if v == v)  # skip NaN (no city pairs)
    N["fit_threshold_range"] = [round(best_unfit), int(worst_fit)]
    sites = q("quality_points.csv")  # unbanded judged sites
    removed = (sites.lat_e5.astype(str) + "_" + sites.lon_e5.astype(str)).isin(N["removed_site_keys"])
    big = sites[removed]
    other = sites[(sites.site_class == "sink") & ~removed]
    N["retained_default_other_sites_pings"] = int(other.n_pings.sum())
    N["retained_default_other_sites"] = int(len(other))
    N["retained_default_forms_neighbours_pings"] = int(N["default_pings_retained"] - other.n_pings.sum())
    fm_ = q("default_points_forms.csv")
    loc = (fm_.lat_e5 == -790000) & (fm_.lon_e5 == 11013000)  # the removed pair judged local (7.90 S, 110.13 E)
    N["retained_default_forms_pings"] = int(fm_.loc[~fm_.listed.astype(bool) & ~loc, "n_pings"].sum()) if "listed" in fm_ else None
    N["removed_big_sites_pings"] = int(big.n_pings.sum())


M_PER_DEG = 111_194  # as in the classification code
# distance bins and interpolated quantile as in validation/effective_resolution.py (that module runs on import)
DIST_BINS_M = (0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1250, 1500, 1750,
               2000, 2500, 3000, 4000, 5000, 7500, 10000, 15000, 20000, 30000, 50000)


def quantile_from_bins(edges, w, q):
    cum = np.cumsum(w) / w.sum()
    i = int(np.searchsorted(cum, q))
    lo = edges[i]
    hi = edges[i + 1] if i + 1 < len(edges) else lo * 1.5
    before = cum[i - 1] if i else 0.0
    return lo + (hi - lo) * (q - before) / (cum[i] - before) if cum[i] > before else lo


def sites_and_areas():
    """Judged sites: the two dense areas (sites within 2 km of two points), shared sites far from their pairs,
    excess sites below 100 devices (not judged), the empirical-centre offset."""
    qp = q("quality_points.csv")
    lat, lon = qp.lat_e5 / 1e5, qp.lon_e5 / 1e5
    areas = {}
    for name, (clat, clon) in (("south", (-7.83, 110.39)), ("north", (-7.66, 110.32))):
        d = np.hypot((lat - clat) * M_PER_DEG, (lon - clon) * M_PER_DEG * np.cos(np.radians(clat)))
        s = qp[d <= 2000]
        areas[name] = {"sites": int(len(s)), "one_day_pct": float((s.n_days == 1).mean() * 100),
                       "pings_per_device": float(s.n_pings.sum() / s.n_devices.sum()),
                       "sites_on_one_longitude": int(s.lon_e5.value_counts().iloc[0])}
    N["dense_areas"] = areas
    N["judged_sites"] = int(len(qp))
    listed = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "location_quality_sites.csv"))
    N["listed_sites"] = int(len(listed))
    N["sites_not_listed_cells"] = int(len(qp) - qp.short_lived.astype(bool).sum() - len(listed))
    N["short_lived_sites"] = int(qp.short_lived.astype(bool).sum())
    sh = qp[qp.site_class == "shared"]
    far = sh.p50_m > 1100
    N["shared_far"] = {"all": int(far.sum()), "verified": int((far & sh.verified.astype(bool)).sum()),
                       "coarse": int((sh.decimals <= 2).sum()),
                       "verified_pings": int(sh.loc[far & sh.verified.astype(bool), "n_pings"].sum())}
    t = q("threshold_curve.csv").set_index("min_devices")
    N["excess_10_99"] = {"sites": int(t.loc[10, "sites"] - t.loc[100, "sites"]),
                         "pings": int(t.loc[10, "pings"] - t.loc[100, "pings"]),
                         "at_s2": int(t.loc[10, "sites_at_s2_centres"] - t.loc[100, "sites_at_s2_centres"])}
    N["excess_10_99"]["pings_pct"] = N["excess_10_99"]["pings"] / N["pings_source"] * 100
    e = q("s2_vendor_centres.csv").merge(pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_level12_centres.csv"),
                                                     usecols=["s2_id", "s2_lat", "s2_lon"]), on="s2_id")
    dy = (e.v_lat - e.s2_lat) * M_PER_DEG
    dx = (e.v_lon - e.s2_lon) * M_PER_DEG * np.cos(np.radians(e.s2_lat))
    dist = np.hypot(dx, dy)
    big = e.pings_at_centre >= 100
    # distance of the judged sites to the nearest computed S2 centre, against positions spread uniformly over the cells
    cen = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_level12_centres.csv"), usecols=["s2_lat", "s2_lon"])
    clat, clon = cen.s2_lat.to_numpy(), cen.s2_lon.to_numpy()
    dmin = np.array([np.min(np.hypot((la - clat) * M_PER_DEG, (lo - clon) * M_PER_DEG * np.cos(np.radians(la))))
                     for la, lo in zip(lat, lon)])
    sys.path.insert(0, os.path.join(W, "repo_full", "release"))
    from quality_flags import ring_area_share
    ra = ring_area_share()
    N["judged_near_s2"] = {"within_500m_pct": float((dmin < 500).mean() * 100),
                           "within_50_500m_pct": float(((dmin >= 50) & (dmin < 500)).mean() * 100),
                           "uniform_50_500m_pct": float(ra.loc[50:490].sum() / ra.sum() * 100),
                           "uniform_within_500m_pct": float(ra.loc[0:490].sum() / ra.sum() * 100),
                           "shared_within_500m_pct": float((dmin[qp.site_class.to_numpy() == "shared"] < 500).mean() * 100)}
    in_area = np.zeros(len(qp), dtype=bool)
    for clat_, clon_ in ((-7.83, 110.39), (-7.66, 110.32)):
        in_area |= np.hypot((lat - clat_) * M_PER_DEG, (lon - clon_) * M_PER_DEG * np.cos(np.radians(clat_))).to_numpy() <= 2000
    N["judged_near_s2"]["outside_areas_sites"] = int((~in_area).sum())
    N["judged_near_s2"]["outside_areas_50_500m_pct"] = float(((dmin >= 50) & (dmin < 500))[~in_area].mean() * 100)
    near = (dmin >= 50) & (dmin < 500)
    N["judged_near_s2"]["outside_areas_50_500m_by_class_pct"] = {
        c: float(near[~in_area & (qp.site_class.to_numpy() == c)].mean() * 100) for c in ("sink", "shared", "unresolved")}

    N["judged_near_s2"]["area_point_to_centre_m"] = [float(np.min(np.hypot((la - clat) * M_PER_DEG, (lo - clon) * M_PER_DEG * np.cos(np.radians(la)))))
                                                     for la, lo in ((-7.83, 110.39), (-7.66, 110.32))]
    N["empirical_centres"] = {"cells": int(len(e)), "mean_m": float(dist.mean()), "max_m": float(dist.max()),
                              "median_south_m": float(-dy.median()), "median_east_m": float(dx.median()),
                              "cells_100": int(big.sum()), "mean_m_100": float(dist[big].mean()), "max_m_100": float(dist[big].max()),
                              "cells_below_5_pings": int((e.pings_at_centre < 5).sum()),
                              "diy_cells_with_centre": int(e.s2_id.isin(pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_cells_diy.csv")).s2_id).sum())}
    # classes and the sensitivity of the default/shared rule to its thresholds (judged sites, quality_points.csv)
    cls = qp.site_class
    N["site_classes"] = {c: {"sites": int((cls == c).sum()), "pings": int(qp.loc[cls == c, "n_pings"].sum())}
                         for c in ("sink", "shared", "unresolved")}
    N["site_classes"]["listed"] = {c: int(((cls == c) & ~qp.short_lived.astype(bool)).sum()) for c in ("sink", "shared", "unresolved")}

    def rule(min_pairs=20, share=0.5, dist_m=1100, min_dev=5):  # location_quality.judge_sites with other thresholds
        sup = ((qp.pairs >= min_pairs) & (qp.pair_devices >= min_dev) & (qp.diy_pair_devices >= min_dev)
               & qp.same_zone_share.notna())
        return np.select([~sup, (qp.same_zone_share < share) & (qp.p50_m > dist_m)], ["unresolved", "sink"], "shared")
    old = (qp.pairs >= 20) & qp.same_zone_share.notna() & (qp.same_zone_share < 0.5) & (qp.p50_m > 1100)
    N["site_classes"]["unresolved_by_devices_only_default"] = {
        "sites": int((old & (cls == "unresolved")).sum()), "pings": int(qp.loc[old & (cls == "unresolved"), "n_pings"].sum())}
    base = rule()
    N["site_rule_reproduced"] = bool((base == cls).all())
    sens = {}
    for name, kw in (("pairs_10", {"min_pairs": 10}), ("pairs_50", {"min_pairs": 50}), ("share_0.4", {"share": 0.4}),
                     ("share_0.6", {"share": 0.6}), ("dist_500", {"dist_m": 500}), ("dist_2000", {"dist_m": 2000}),
                     ("devices_3", {"min_dev": 3}), ("devices_10", {"min_dev": 10})):
        alt = rule(**kw)
        ch = alt != base
        sens[name] = {"sites": int(ch.sum()), "pings": int(qp.loc[ch, "n_pings"].sum()),
                      "to_default": int(((alt == "sink") & ch).sum()), "to_shared": int(((alt == "shared") & ch).sum()),
                      "flips": int((((alt == "sink") & (base == "shared")) | ((alt == "shared") & (base == "sink"))).sum())}
    d200 = qp.n_devices < 200
    sens["devices_200"] = {"sites": int(d200.sum()), "pings": int(qp.loc[d200, "n_pings"].sum())}
    N["site_rule_sensitivity"] = sens
    for name in ("south", "north"):
        clat, clon = {"south": (-7.83, 110.39), "north": (-7.66, 110.32)}[name]
        dd = np.hypot((lat - clat) * M_PER_DEG, (lon - clon) * M_PER_DEG * np.cos(np.radians(clat)))
        s_ = qp[dd <= 2000]
        N["dense_areas"][name].update({"default": int((s_.site_class == "sink").sum()), "shared": int((s_.site_class == "shared").sum()),
                                       "listed": int((~s_.short_lived.astype(bool)).sum()), "pings": int(s_.n_pings.sum()),
                                       "devices_sum": int(s_.n_devices.sum())})


def chance_and_geometry():
    """Chance level of the cross against the placebo centres (cross_count.csv of validation/cross_count.py, per panel
    regime of batch days, as a share of all source pings of the regime); the distance from the centre of a position
    uniform in its S2 cell; the radial extent and the sensitivity of the excess to the reference band."""
    c = q("cross_count.csv")
    h = q("class_mix_hourly.csv", parse_dates=["date"])
    batch_day = h.date - pd.to_timedelta((h.hour < 7).astype(int), unit="D")  # batch days start at 07:00 WIB
    regime = pd.cut(batch_day, pd.to_datetime(["2021-12-01", "2022-01-01", "2022-02-16", "2022-05-01"]), right=False,
                    labels=["1 Dec-31 Dec", "1 Jan-15 Feb", "16 Feb-30 Apr"])
    tot = h.groupby(regime, observed=True).pings.sum()
    pl = c[c.centre != "true"].groupby(["regime", "centre"]).pings.sum().unstack().div(tot, axis=0) * 100
    N["cross_placebo_pct"] = [float(pl.min().min()), float(pl.max().max())]
    tr = c[c.centre == "true"].groupby("regime").pings.sum() / tot * 100
    N["cross_true_pct"] = {k: float(v) for k, v in tr.items()}
    sys.path.insert(0, os.path.join(W, "repo_full", "release"))
    from quality_flags import ring_area_share
    a = ring_area_share()
    cdf = a.cumsum() / a.sum()
    far_a = a[a.index >= 1000]  # the part of the cell more than 1 km from the centre
    fcdf = far_a.cumsum() / far_a.sum()
    N["uniform_beyond_1km_m"] = {"p67": float(fcdf[fcdf >= 0.67].index[0] + 10), "p95": float(fcdf[fcdf >= 0.95].index[0] + 10),
                                 "max": float(far_a[far_a > 0].index.max() + 10)}
    N["uniform_in_cell_m"] = {"p67": float(cdf[cdf >= 0.67].index[0] + 10), "p95": float(cdf[cdf >= 0.95].index[0] + 10),
                              "max": float(a[a > 0].index.max() + 10)}
    rings = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "figure7b_rings.csv"))
    dens = rings.assign(d=rings.unflagged_pings / rings.area_share).pivot(index="ring_from_m", columns="period", values="d")
    pings = rings.pivot(index="ring_from_m", columns="period", values="unflagged_pings")
    mix = q("class_mix_hourly.csv", parse_dates=["date"])
    ext, sens = {}, {}
    for lab, lo, hi in PERIODS:
        r = dens[lab] / dens[lab].loc[1200:1490].median()
        ext[lab] = float(r[(r.index >= 50) & (r <= 1)].index.min())
        unfl = mix[(mix.date >= lo) & (mix.date <= hi) & (mix.quality_class == "device")].pings.sum()
        vals = []
        for blo, bhi in ((1000, 1190), (1100, 1290), (1200, 1490), (1300, 1490)):
            rp = dens[lab] / dens[lab].loc[blo:bhi].median()
            rl = dens["16 Feb-30 Apr"] / dens["16 Feb-30 Apr"].loc[blo:bhi].median()
            ks = [k for k in dens.index if 50 <= k < 1000]
            vals.append(float(sum(pings.loc[k, lab] * max(0.0, 1 - rl.loc[k] / rp.loc[k]) for k in ks) / unfl * 100))
        sens[lab] = [min(vals), max(vals)]
    N["radial_extent_m"] = ext
    N["excess_band_range"] = sens
    # where r first falls to 1, for each reference band (until 15 February): the extent depends on the band
    exts = []
    for lab, lo, hi in PERIODS[:3]:
        for blo, bhi in ((1000, 1190), (1100, 1290), (1200, 1490), (1300, 1490)):
            rr = dens[lab] / dens[lab].loc[blo:bhi].median()
            exts.append(float(rr[(rr.index >= 50) & (rr <= 1)].index.min()))
    N["radial_extent_band_range_m"] = [min(exts), max(exts)]
    # where the excess lies (cumulative share of the excess by distance) and how far the published cells lie
    cum = {}
    for lab, lo, hi in PERIODS[:3]:
        r = dens[lab] / dens[lab].loc[1200:1490].median()
        rl = dens["16 Feb-30 Apr"] / dens["16 Feb-30 Apr"].loc[1200:1490].median()
        ex = pd.Series({k: pings.loc[k, lab] * max(0.0, 1 - rl.loc[k] / r.loc[k]) for k in dens.index if 50 <= k < 1000})
        cum[lab] = {"within_350m": float(ex.loc[:340].sum() / ex.sum() * 100), "within_500m": float(ex.loc[:490].sum() / ex.sum() * 100),
                    "within_280m": float(ex.loc[:270].sum() / ex.sum() * 100)}  # 282 m: radius of a disc of 0.25 km2
    N["excess_by_distance"] = cum
    # share of the excess inside the 500 m cell that holds the centre, if the excess were radially symmetric around
    # each of the 527 centres in DIY: deterministic polar sampling of each 10 m ring (5 radii x 360 angles)
    from pyproj import Transformer
    cen = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_level12_centres.csv"))
    cen = cen[cen.s2_id.isin(pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_cells_diy.csv")).s2_id)]
    cx, cy = Transformer.from_crs("EPSG:4326", "EPSG:32749", always_xy=True).transform(cen.s2_lon.values, cen.s2_lat.values)
    x0, y0 = np.floor(cx / 500) * 500, np.floor(cy / 500) * 500
    ang = np.radians(np.arange(360) + 0.5)
    frac = {}
    for k in range(50, 1000, 10):
        rad = np.sqrt(k ** 2 + (np.arange(5) + 0.5) / 5 * ((k + 10) ** 2 - k ** 2))
        px = cx[:, None, None] + rad[None, :, None] * np.cos(ang)[None, None, :]
        py = cy[:, None, None] + rad[None, :, None] * np.sin(ang)[None, None, :]
        ins = (px >= x0[:, None, None]) & (px < x0[:, None, None] + 500) & (py >= y0[:, None, None]) & (py < y0[:, None, None] + 500)
        frac[k] = float(ins.mean())
    incell, pooled = {}, {}
    area = rings.pivot(index="ring_from_m", columns="period", values="area_share")
    for lab, lo, hi in PERIODS:
        ref = dens[lab].loc[1200:1490].median()
        pooled[lab] = float(pings[lab].loc[60:90].sum() / area[lab].loc[60:90].sum() / ref)  # area-weighted, 60-100 m
        if lab == "16 Feb-30 Apr":
            continue
        r = dens[lab] / ref
        rl = dens["16 Feb-30 Apr"] / dens["16 Feb-30 Apr"].loc[1200:1490].median()
        ex = pd.Series({k: pings.loc[k, lab] * max(0.0, 1 - rl.loc[k] / r.loc[k]) for k in dens.index if 50 <= k < 1000})
        incell[lab] = float(sum(ex[k] * frac[k] for k in ex.index) / ex.sum() * 100)
    N["excess_in_holding_cell_pct"] = incell
    N["pooled_ratio_60_100"] = pooled
    lat_ = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "cell500m_lattice.csv"))
    N["cells_within_m"] = {str(m): float((lat_.distance_to_s2_centre_m <= m).mean() * 100) for m in (1000, 1300)}
    from shapely import wkt as _wkt
    from shapely.ops import transform as _tf
    cdiy = cen[cen.s2_id.isin(pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_cells_diy.csv")).s2_id)] if "wkt" in cen else None
    if cdiy is None:
        cdiy = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_level12_centres.csv"))
        cdiy = cdiy[cdiy.s2_id.isin(pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_cells_diy.csv")).s2_id)]
    trf = Transformer.from_crs("EPSG:4326", "EPSG:32749", always_xy=True)
    mean_area = float(np.mean([_tf(lambda x, y: trf.transform(x, y), _wkt.loads(w_)).area for w_ in cdiy.wkt]))
    N["cells_within_1km_chance_pct"] = float(np.pi * 1e6 / mean_area * 100)  # a disc of 1 km over the mean cell area
    N["unflagged_pings_by_period"] = {lab: int(mix[(mix.date >= lo) & (mix.date <= hi) & (mix.quality_class == "device")].pings.sum())
                                      for lab, lo, hi in PERIODS}


def changes_and_checks():
    """Hours of the changes (Usage Notes), New Year's Eve among the Friday and Saturday evenings, graded rows with
    10-49 devices, the pre-dawn check without suppression (presence_province_hourly_retained.csv, class_mix_kapanewon.py)."""
    h = q("class_mix_hourly.csv", parse_dates=["date"])
    h["ts"] = h.date + pd.to_timedelta(h.hour, unit="h")
    w = h.pivot_table(index="ts", columns="quality_class", values="pings", aggfunc="sum").fillna(0)
    s2 = w["cell"] / w.sum(axis=1) * 100
    d = s2.diff()
    ch = {}
    for name, a, b in (("19 Jan", "2022-01-18", "2022-01-20 23:00"), ("15 Feb", "2022-02-15", "2022-02-17 23:00")):
        x = d.loc[a:b].sort_values()
        ch[name] = {"hour": str(x.index[0]), "drop_pp": float(-x.iloc[0]),
                    "hour_2": str(x.index[1]), "drop_pp_2": float(-x.iloc[1])}  # the two largest hourly falls
    ch["1 Jan"] = {"share_0300": float(s2.loc["2022-01-01 03:00"]), "share_0900": float(s2.loc["2022-01-01 09:00"])}
    # sustained falls (mean of the next six hours minus that of the previous six): the step of 19 January at 01:00 is
    # sustained, the fall at 08:00 is a morning dip; the second fall is the decline in the evening of 19 January
    sustained = s2.rolling(6).mean().shift(-5) - s2.rolling(6).mean().shift(1)
    ch["19 Jan sustained"] = {"hour": str(sustained.loc["2022-01-18":"2022-01-20 23:00"].idxmin()),
                              "fall_pp": float(-sustained.loc["2022-01-18":"2022-01-20 23:00"].min())}
    ch["19 Jan evening"] = {"share_2100": float(s2.loc["2022-01-19 21:00"]), "share_0000": float(s2.loc["2022-01-20 00:00"])}
    N["changes"] = ch
    out = {}
    for name, folder in (("v11", os.path.join(W, "release_v1.1")),
                         ("uf", UF_OUTPUT)):
        k = pd.read_csv(os.path.join(folder, "presence_kapanewon_hourly.csv"), dtype={"kapanewon_code": str})
        ev = k[(k.hour >= 20) & k.date.str.startswith("2021-12")]
        core = ev.kapanewon.str.upper().isin(["GONDOMANAN", "DANUREJAN", "GEDONGTENGEN"])
        sh = ev[core].groupby("date").n_maids.sum() / ev.groupby("date").n_maids.sum() * 100
        dates = pd.to_datetime(sh.index)
        fs = sh[(dates.dayofweek >= 4) & (dates.dayofweek <= 5) & (dates.day >= 2)]
        out[name] = {"rank_fri_sat": int((fs >= sh["2021-12-31"]).sum()), "fri_sat_evenings": int(len(fs)),
                     "max_other_fri_sat_pct": float(fs.drop("2021-12-31").max())}
        if name == "uf":  # is 1 December still above 31 December on unflagged positions (Android grid on 1 December)?
            N["nye_dec1_uf"] = {"dec1_pct": float(sh["2021-12-01"]), "dec31_pct": float(sh["2021-12-31"])}
    N["nye_weekend"] = out
    graded, bounding = {}, {}
    for prod, f, keys in (("grid", "presence_cell500m_daily.csv", ["cell_id", "date"]),
                          ("kapanewon", "presence_kapanewon_hourly.csv", ["kapanewon_code", "date", "hour"])):
        p = pd.read_csv(os.path.join(W, "release_v1.1", f), dtype={"kapanewon_code": str})
        gfile = "support_cell500m_daily.csv" if prod == "grid" else "support_kapanewon_hourly.csv"  # published grades
        g = p.merge(pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", gfile), dtype={"kapanewon_code": str}), on=keys)
        gr = g[g.grade.isin(["A", "B", "AB", "C"])]
        graded[prod] = float(((gr.n_maids >= 11) & (gr.n_maids <= 49)).mean() * 100)
        # rows whose grade bounds a group below five (must be none): A below 50 devices, C at 10 or fewer
        bounding[prod] = float((((gr.grade == "A") & (gr.n_maids < 50)) | ((gr.grade == "C") & (gr.n_maids <= 10))).mean() * 100)
        lo = gr.grade.isin(["A", "AB"])  # flagged pings bounded by n_pings - ceil(q_min n)
        qmin = np.where(gr.grade == "A", 0.9, 0.5)
        N.setdefault("grade_flagged_pings_le4", {})[prod] = int(((gr.n_pings - np.ceil(qmin * gr.n_maids) <= 4) & lo).sum()) if "n_pings" in gr else 0
        N.setdefault("ungraded_below_11_pct", {})[prod] = float((g.grade == "-").mean() * 100)
    N["graded_rows_10_49_pct"] = graded
    N["graded_rows_bounding_pct"] = bounding
    # monthly home-located devices (origin file) kept in each variant, relative to v1.1
    homes = {}
    o11 = pd.read_csv(os.path.join(W, "release_v1.1", "od_origin_homes_monthly.csv")).groupby("month").n_homed_maids.sum()
    nd_run = "j28b_nested_nd"  # without defaults, nested in v1.1
    assert os.path.exists(os.path.join(W, "cluster_runs", nd_run, "output")), "missing run j28b_nested_nd"
    for name, folder in (("ND", os.path.join(W, "cluster_runs", nd_run, "output")), ("UF", UF_OUTPUT),
                         ("TH", os.path.join(W, "cluster_runs", "j24b_thinning_v11", "output")),
                         ("NL", os.path.join(W, "cluster_runs", "j34_no_lattice", "output"))):
        f = os.path.join(folder, "od_origin_homes_monthly.csv")
        if os.path.exists(f):
            ov = pd.read_csv(f).groupby("month").n_homed_maids.sum()
            homes[name] = {m: float(ov.get(m, 0) / o11[m] * 100) for m in o11.index}
    N["monthly_homes_kept_pct"] = homes
    # the same per origin and month: 10th-90th percentile over origins of the homes kept
    ob = pd.read_csv(os.path.join(W, "release_v1.1", "od_origin_homes_monthly.csv"), dtype={"origin_code": str}).set_index(["month", "origin_code"]).n_homed_maids
    hq = {}
    for name, folder in (("ND", os.path.join(W, "cluster_runs", nd_run, "output")),
                         ("NL", os.path.join(W, "cluster_runs", "j34_no_lattice", "output"))):
        f = os.path.join(folder, "od_origin_homes_monthly.csv")
        if os.path.exists(f):
            ov = pd.read_csv(f, dtype={"origin_code": str}).set_index(["month", "origin_code"]).n_homed_maids.reindex(ob.index).fillna(0)
            r = ov / ob * 100
            hq[name] = {m: {"p10": float(r.loc[m].quantile(0.1)), "p90": float(r.loc[m].quantile(0.9))}
                        for m in ob.index.get_level_values(0).unique()}
    N["origin_homes_kept_quantiles"] = hq
    # kapanewon-hour presence (sum of n_maids over the published rows) kept in each variant, by month, for the
    # province and as the 10th-90th percentile over kapanewon
    k11 = pd.read_csv(os.path.join(W, "release_v1.1", "presence_kapanewon_hourly.csv"), dtype={"kapanewon_code": str})
    k11["month"] = k11.date.str[:7]
    base = k11.groupby(["month", "kapanewon_code"]).n_maids.sum()
    kap = {}
    for name, folder in (("ND", os.path.join(W, "cluster_runs", nd_run, "output")), ("UF", UF_OUTPUT),
                         ("TH", os.path.join(W, "cluster_runs", "j24b_thinning_v11", "output")),
                         ("NL", os.path.join(W, "cluster_runs", "j34_no_lattice", "output"))):
        f = os.path.join(folder, "presence_kapanewon_hourly.csv")
        if os.path.exists(f):
            kv = pd.read_csv(f, dtype={"kapanewon_code": str})
            kv["month"] = kv.date.str[:7]
            run = kv.groupby(["month", "kapanewon_code"]).n_maids.sum().reindex(base.index).fillna(0)
            r = (run / base * 100)
            kap[name] = {m: {"province": float(run.loc[m].sum() / base.loc[m].sum() * 100),
                             "p10": float(r.loc[m].quantile(0.1)), "p90": float(r.loc[m].quantile(0.9))}
                         for m in base.index.get_level_values(0).unique()}
    N["kapanewon_presence_kept_pct"] = kap
    # daily shares around two changes (source and retained pings)
    for name, f in (("source", "class_mix_hourly.csv"), ("retained", "class_mix_hourly_retained.csv")):
        d = q(f).groupby(["date", "quality_class"]).pings.sum().unstack().fillna(0)
        sh = d.div(d.sum(axis=1), axis=0) * 100
        N[f"daily_shares_{name}"] = {day: {c: float(sh.loc[day, c]) for c in ("cell", "sink", "device")}
                                     for day in ("2021-12-31", "2022-01-01", "2022-01-02", "2022-01-03", "2022-04-02", "2022-04-03", "2022-04-04",
                                                 "2022-01-18", "2022-01-19", "2022-01-20", "2022-02-15", "2022-02-16", "2022-02-17")}
        s2 = sh["cell"]
        N[f"s2_share_{name}"] = {"dec": float(d.loc[:"2021-12-31", "cell"].sum() / d.loc[:"2021-12-31"].sum().sum() * 100),
                                 "jan_1_18": float(d.loc["2022-01-01":"2022-01-18", "cell"].sum() / d.loc["2022-01-01":"2022-01-18"].sum().sum() * 100)}
    e = q("effective_resolution.csv")
    far = e[(e.reference == "ref_far") & (e.period == "all")].set_index("measure")
    N["far_separation"] = {m: {"pairs": int(far.loc[m, "pairs"]), "p67": float(far.loc[m, "accuracy_67_m"]),
                               "p95": float(far.loc[m, "accuracy_95_m"])} for m in ("cell", "cross") if m in far.index}

    pp = os.path.join(Q, "presence_province_hourly_retained.csv")
    if os.path.exists(pp):
        pr = pd.read_csv(pp, parse_dates=["date"])
        # 24 hours from 07:00 WIB, labelled by the date of their 00:00-06:59 hours (as in behaviour_checks.py)
        pr["day"] = pr.date - pd.to_timedelta((pr.hour < 7).astype(int), unit="D") + pd.Timedelta(days=1)
        res = {}
        for st, col in [(a, c) for a in ("all", "unflagged") for c in ("presence", "presence_k5")]:
            g = pr[pr.pings_set == st]
            tot = g.groupby("day")[col].sum()
            pre = g[g.hour.isin([3, 4])].groupby("day")[col].sum()
            share = (pre / tot * 100)
            before = share["2022-03-05":"2022-04-01"]
            ram = share["2022-04-03":"2022-04-30"]
            ref_max = share["2022-02-18":"2022-04-01"].max()
            res[f"{st}|{col}"] = {"before_pct": float(before.mean()), "ramadan_pct": float(ram.mean()),
                                  "ratio": float(ram.mean() / before.mean()),
                                  "mornings_above_reference_max": int((ram > ref_max).sum()), "mornings": int(len(ram))}
        N["predawn_unsuppressed"] = res


def controls():
    """J23 controls: the radial profile around placebo points and with areas and pings from the same (DIY) cells;
    devices and published-grid agreement behind Table 2; separation by time between the two positions; the cross
    placebo in the periods of Table 2."""
    pr = os.path.join(Q, "s2_radial_placebo.csv")
    if os.path.exists(pr):
        sys.path.insert(0, os.path.join(W, "repo_full", "release"))
        from quality_flags import ring_area_share
        shifts = {"true": (0.0, 0.0), "placebo1": (0.37, 0.29), "placebo2": (0.61, 0.17), "placebo3": (0.23, 0.71)}
        d = pd.read_csv(pr)
        d = d[d.cell_in_diy.astype(str).str.lower() == "true"]
        mix = q("class_mix_hourly.csv", parse_dates=["date"])
        out = {}
        for c, sh in shifts.items():
            area = ring_area_share(shift=sh)
            pk = d[d.centre == c].pivot_table(index="ring_from_m", columns="period", values="pings", aggfunc="sum").fillna(0)
            dens = pk.div(area.reindex(pk.index), axis=0)
            late = dens["16 Feb-30 Apr"] / dens["16 Feb-30 Apr"].loc[1200:1490].median()
            res = {}
            for lab, lo, hi in PERIODS:
                r = dens[lab] / dens[lab].loc[1200:1490].median()
                ks = [k for k in pk.index if 50 <= k < 1000]
                ex = sum(pk.loc[k, lab] * max(0.0, 1 - late.loc[k] / r.loc[k]) for k in ks)
                unfl = mix[(mix.date >= lo) & (mix.date <= hi) & (mix.quality_class == "device")].pings.sum()
                res[lab] = {"ratio_50_100": float(r.loc[50:90].mean()), "excess_pct": float(ex / unfl * 100)}
            out[c] = res
        N["radial_controls"] = out
    sp = os.path.join(Q, "separation_support.csv")
    if os.path.exists(sp):
        t = q("separation_support.csv")
        t = t[t.reference == "ref_strict"]
        # devices behind the published statistics (flags/signature_separation.csv)
        sep = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "signature_separation.csv"))
        inv = {v: k for k, v in {"device_baseline": "unflagged", "sink": "default", "cell": "s2_centre", "cross": "cross",
                                 "shared": "local", "unresolved": "unresolved", "android_grid": "android_grid", "coarse": "coarse"}.items()}
        dv = t.set_index(["measure", "period", "area"]).devices
        stats_rows = sep[sep.separation_67_m.notna()]
        kap_rows = sep[sep.same_kapanewon_pct.notna()]
        sig = lambda rows: rows[rows.quality_class != "unflagged"]  # noqa: E731
        N["support_min_devices"] = {
            "table2": int(min(dv[(inv[r.quality_class], "all", a)] for r in sig(stats_rows[stats_rows.period == "all"]).itertuples()
                              for a in ("all", "city", "kabupaten"))),
            "quantiles": int(min(dv[(inv[r.quality_class], r.period, "all")] for r in stats_rows.itertuples())),
            "kapanewon_city": int(min(dv[(inv[r.quality_class], r.period, "city")] for r in kap_rows.itertuples())),
            "kapanewon_city_pairs": int(min(t.set_index(["measure", "period", "area"]).pairs[(inv[r.quality_class], r.period, "city")]
                                            for r in kap_rows.itertuples()))}
        N["support"] = {f"{r.measure}|{r.period}|{r.area}": {"pairs": int(r.pairs), "devices": int(r.devices),
                                                             "same_utm_pct": float(r.same_utm_cell_pairs / r.pairs * 100)}
                        for r in t.itertuples()}
    gh = os.path.join(Q, "separation_gap_histogram.csv")
    if os.path.exists(gh):
        g = q("separation_gap_histogram.csv")
        g = g[g.reference == "ref_strict"]
        res = {}
        for (per, m, band), x in g.groupby(["period", "measure", "gap_s_band"]):
            b = x.groupby("from_m").pairs.sum().reindex(list(DIST_BINS_M), fill_value=0)
            w = b.to_numpy(float)
            if w.sum() >= 400:
                res[f"{m}|{per}|{band}"] = {"pairs": int(w.sum()), "p67": float(quantile_from_bins(list(b.index), w, 0.67)),
                                            "p95": float(quantile_from_bins(list(b.index), w, 0.95))}
        N["separation_by_gap"] = res
    cs = os.path.join(Q, "cross_count_signature.csv")
    if os.path.exists(cs):
        c = q("cross_count_signature.csv")
        h = q("class_mix_hourly.csv", parse_dates=["date"])
        tot = {lab: h[(h.date >= lo) & (h.date <= hi)].pings.sum() for lab, lo, hi in PERIODS}
        pl = c.groupby(["regime", "centre"]).pings.sum().unstack()
        pct = pl.div(pd.Series(tot), axis=0) * 100
        N["cross_by_period_pct"] = {per: {cen: float(pct.loc[per, cen]) for cen in pct.columns} for per in pct.index}


def binary_lattice():
    """Positions on the binary lattice of 2^15 x 1e-7 degree (validation/binary_lattice.py, J30)."""
    f = os.path.join(Q, "binary_lattice.csv")
    if not os.path.exists(f):
        return
    b = q("binary_lattice.csv")
    x = b[b.lattice == "2^15"]
    sh = b[b.lattice == "2^15 shifted"]
    out = {"all_pct": float(x.pings_on.sum() / x.pings.sum() * 100), "pings_on": int(x.pings_on.sum()),
           "shifted_pct": float(sh.pings_on.sum() / sh.pings.sum() * 100)}
    per = x.groupby("period")[["pings", "pings_on"]].sum()
    out["by_period_pct"] = {k: float(v.pings_on / v.pings * 100) for k, v in per.iterrows()}
    cls = x.groupby("quality_class")[["pings", "pings_on"]].sum()
    out["by_class_pct"] = {k: float(v.pings_on / v.pings * 100) for k, v in cls.iterrows()}
    u = x[x.quality_class == "device"].groupby("period")[["pings", "pings_on"]].sum()
    out["unflagged_by_period_pct"] = {k: float(v.pings_on / v.pings * 100) for k, v in u.iterrows()}
    for k in (14, 16):
        y = b[b.lattice == f"2^{k}"]
        out[f"all_pct_2^{k}"] = float(y.pings_on.sum() / y.pings.sum() * 100)
    qp = q("quality_points.csv")
    st = 2 ** 15 * 1e-7
    on = lambda v: np.abs(v - np.round(v / st) * st) <= 1.0000001e-5  # noqa: E731
    out["judged_sites_on"] = int((on(qp.lat_e5 / 1e5) & on(qp.lon_e5 / 1e5)).sum())
    N["binary_lattice"] = out


def radial_robustness():
    """Robustness of the excess near the S2 centres across the 527 DIY cells (s2_radial_cells.csv, J26): per-cell
    density ratio near/far, the pooled excess without the 10% of cells with most pings, with equal cell weights, and
    a bootstrap over cells. Pooled estimates use the mean area shares, as the main estimate."""
    f = os.path.join(Q, "s2_radial_cells.csv")
    if not os.path.exists(f):
        return
    import shapely
    import shapely.wkt
    d = q("s2_radial_cells.csv")
    cells = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_level12_centres.csv")).set_index("s2_id")
    rng = np.random.default_rng(20221210)
    rings = np.arange(0, 1500, 10)
    area = {}  # per-cell share of the cell's area in each ring
    for sid in d.s2_id.unique():
        c = cells.loc[sid]
        poly = shapely.wkt.loads(c.wkt)
        x0, y0, x1, y1 = poly.bounds
        pts = np.column_stack([rng.uniform(x0, x1, 20000), rng.uniform(y0, y1, 20000)])
        pts = pts[shapely.contains_xy(poly, pts[:, 0], pts[:, 1])]
        dd = np.hypot((pts[:, 1] - c.s2_lat) * M_PER_DEG, (pts[:, 0] - c.s2_lon) * M_PER_DEG * np.cos(np.radians(c.s2_lat)))
        area[sid] = np.histogram(dd, bins=np.append(rings, 1500))[0] / len(dd)
    A = pd.DataFrame(area, index=rings).T  # cells x rings
    out = {}
    for lab, lo, hi in PERIODS:
        m = d[d.period == lab].pivot_table(index="s2_id", columns="ring_from_m", values="pings", aggfunc="sum").reindex(columns=rings, fill_value=0).fillna(0)
        a = A.reindex(m.index)
        near = m.loc[:, 50:490].sum(axis=1) / a.loc[:, 50:490].sum(axis=1)
        far = m.loc[:, 1200:1490].sum(axis=1) / a.loc[:, 1200:1490].sum(axis=1)
        ok = (m.sum(axis=1) >= 1000) & (far > 0)
        ratio = (near / far)[ok]
        out[lab] = {"cells": int(ok.sum()), "cells_ratio_above_1_pct": float((ratio > 1).mean() * 100),
                    "median_ratio": float(ratio.median())}
        out[lab + "|matrix"] = m
    late = out.pop("16 Feb-30 Apr|matrix")
    meanA = A.mean()

    def excess(m, l, weights=None):
        if weights is not None:
            m = m.div(m.sum(axis=1), axis=0).mul(weights, axis=0)
            l = l.div(l.sum(axis=1), axis=0).mul(weights.reindex(l.index).fillna(0), axis=0)
        pm, pl = m.sum(), l.sum()
        dp, dl = pm / meanA, pl / meanA
        rp, rl = dp / dp.loc[1200:1490].median(), dl / dl.loc[1200:1490].median()
        ks = [k for k in rings if 50 <= k < 1000]
        return float(sum(pm.loc[k] * max(0.0, 1 - rl.loc[k] / rp.loc[k]) for k in ks) / pm.sum())
    res = {}
    for lab in ("1-31 Dec", "1-18 Jan", "19 Jan-15 Feb"):
        m = out.pop(lab + "|matrix")
        common = m.index.intersection(late.index)
        m, l = m.loc[common], late.loc[common]
        top = m.sum(axis=1).sort_values(ascending=False).index[: int(round(len(common) * 0.1))]
        boots = []
        for _ in range(500):
            idx = rng.choice(len(common), len(common), replace=True)
            mb, lb = m.iloc[idx], l.iloc[idx]
            boots.append(excess(mb.reset_index(drop=True), lb.reset_index(drop=True)))
        res[lab] = {"pooled_in_cells_pct": excess(m, l) * 100,
                    "without_top10_pct": excess(m.drop(top), l.drop(top)) * 100,
                    "equal_weights_pct": excess(m, l, weights=pd.Series(1.0, index=common)) * 100,
                    "boot_lo_pct": float(np.quantile(boots, 0.025) * 100), "boot_hi_pct": float(np.quantile(boots, 0.975) * 100)}
    N["radial_cells"] = out
    N["radial_robustness"] = res


def small_excess_sites():
    """Unflagged pings at the sites in excess with 10-99 devices (not judged): validation/excess_small_sites.py, J27."""
    f = os.path.join(Q, "excess_small_sites.csv")
    if not os.path.exists(f):
        return
    x = q("excess_small_sites.csv")
    u = x[x.quality_class == "device"].set_index("period")
    N["small_excess_unflagged"] = {"pings": int(u.pings_at_small_excess_sites.sum()),
                                   "pct": float(u.pings_at_small_excess_sites.sum() / u.pings.sum() * 100),
                                   "by_period_pct": {k: float(v.pings_at_small_excess_sites / v.pings * 100) for k, v in u.iterrows()},
                                   "all_pings": int(x.pings_at_small_excess_sites.sum())}


def thinning_volumes():
    """Pings inside DIY of the unflagged-only run and of the thinning run (tier1_presence log lines in cluster/logs)."""
    import glob
    import re
    def inside(pattern):
        for f in sorted(glob.glob(os.path.join(W, "cluster", "logs", pattern))):
            for line in open(f, errors="replace"):
                m = re.search(r"pings: [\d,]+ raw, [\d,]+ after removing default points, ([\d,]+) inside DIY", line)
                if m:
                    return int(m.group(1).replace(",", ""))
        return None
    N["uf_pings_products"] = inside("variant_V6_device_v3.*.driver.log")
    N["thinning_pings"] = inside("j24b_thinning_v11.*.driver.log")
    N["nolattice_pings"] = inside("j34_no_lattice.*.driver.log")
    N["nd_pings"] = inside("j28b_nested_nd.*.driver.log")
    N["retained_inside_diy"] = inside("j1_baseline_v11.*.driver.log")
    cm = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "class_mix_daily.csv"))
    cm = cm[cm.date.isin(["2022-04-18", "2022-04-19", "2022-04-20"])]
    N["apr19_mix"] = {f"{r.date}|{r.quality_class}": [int(r.pings_pct), int(r.devices)] for r in cm.itertuples()}


def device_weights():
    """Device-weighted judging (validation/site_device_weights.py, J32): the kapanewon share and median distance with
    each device weighted once; sites that change between default and local, and the largest share of a default site's
    pairs from one device."""
    p = os.path.join(Q, "site_device_weights.csv")
    if not os.path.exists(p):
        return
    qp = q("quality_points.csv")
    w = qp.merge(pd.read_csv(p), on=SITE, how="left")
    sup = w.verified.astype(bool)
    dw = np.select([~sup, (w.dw_zone_share < 0.5) & (w.dw_median_m > 1100)], ["unresolved", "sink"], "shared")
    base = w.site_class.to_numpy()
    flips = ((base == "sink") & (dw == "shared")) | ((base == "shared") & (dw == "sink"))
    sk = w[w.site_class == "sink"]
    N["dominance"] = {c: int(((w.site_class == c) & (w.max_device_share > 0.5)).sum()) for c in ("sink", "shared")}
    N["device_weighted"] = {"flips": int(flips.sum()), "default_to_local": int(((base == "sink") & (dw == "shared")).sum()),
                            "local_to_default": int(((base == "shared") & (dw == "sink")).sum()),
                            "flip_pings": int(w.loc[flips, "n_pings"].sum()),
                            "default_max_device_share_median": float(sk.max_device_share.median()),
                            "defaults_one_device_majority": int((sk.max_device_share > 0.5).sum())}


def city_agreement():
    """Same-kemantren agreement of S2-centre pairs in Kota Yogyakarta by period (flags/signature_separation.csv)."""
    sep = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "signature_separation.csv"))
    x = sep[sep.quality_class == "s2_centre"].set_index("period")
    N["s2_city_agreement_pct"] = {p: float(v) for p, v in x.same_kapanewon_city_pct.items() if pd.notna(v)}
    N["separation_devices"] = {r.quality_class: int(r.devices) for r in sep[sep.period == "all"].itertuples() if pd.notna(r.devices)}


def dense_areas_and_boundaries():
    """Dates and kapanewon of the two dense areas, judged sites next to the
    cross lines, S2-cell agreement with references more than 1 km from the centre, and the class mix after 3 April."""
    from shapely import wkt
    from shapely.geometry import Point
    qp = q("quality_points.csv")
    kp = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "kapanewon_wkt.csv"))
    geoms = [(r.KEC_KAPN, wkt.loads(r.wkt)) for r in kp.itertuples()]
    total = q("class_mix_hourly.csv").pings.sum()
    areas = {}
    for name, (clat, clon) in {"south": (-7.83, 110.39), "north": (-7.66, 110.32)}.items():
        d = np.hypot((qp.latitude - clat) * M_PER_DEG, (qp.longitude - clon) * M_PER_DEG * np.cos(np.radians(clat)))
        s_ = qp[d <= 2000]
        one = s_[s_.n_days == 1]
        kaps = pd.Series([next((n for n, g in geoms if g.contains(Point(lo, la))), None) for la, lo in zip(s_.latitude, s_.longitude)])
        top = kaps.value_counts()
        kap = [str(k).title() for k in top.index if top[k] >= 0.1 * len(s_)]  # kapanewon with at least a tenth of the sites
        areas[name] = {"one_day_dates": int(one.first_day.nunique()), "max_sites_one_date": int(one.first_day.value_counts().max()),
                       "pings": int(s_.n_pings.sum()), "pings_pct": float(s_.n_pings.sum() / total * 100), "kapanewon": kap}
    N["dense_area_spread"] = areas
    cen = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_level12_centres.csv"))
    v = cen.merge(q("s2_vendor_centres.csv")[["s2_id", "v_lat", "v_lon"]], on="s2_id", how="left")
    v["v_lat"] = v.v_lat.fillna(v.s2_lat - 1.15 / 111194.0)
    v["v_lon"] = v.v_lon.fillna(v.s2_lon + 1.31 / (111194.0 * np.cos(np.radians(v.s2_lat))))
    near, near_p = 0, 0
    for r in qp.itertuples():
        dy = np.abs(r.latitude - v.v_lat.values) * M_PER_DEG
        dx = np.abs(r.longitude - v.v_lon.values) * M_PER_DEG * np.cos(np.radians(r.latitude))
        i = int(np.argmin(np.hypot(dx, dy)))
        if np.hypot(dx[i], dy[i]) > 50 and min(dx[i], dy[i]) <= 5:
            near, near_p = near + 1, near_p + int(r.n_pings)
    N["judged_near_cross"] = {"sites": near, "pings": near_p}
    sp = q("separation_support.csv")
    x = sp[(sp.reference == "ref_far") & (sp.area == "all") & (sp.period == "all")].set_index("measure")
    N["s2_same_cell_ref_far"] = {m: float(x.loc[m, "same_s2_cell_pairs"] / x.loc[m, "pairs"] * 100) for m in x.index}
    mx = q("class_mix_daily_wib_retained.csv").pivot(index="date", columns="quality_class", values="pings_pct")
    N["april_mix"] = {c: {"before": float(mx.loc["2022-03-05":"2022-04-01", c].mean()), "early": float(mx.loc["2022-04-05":"2022-04-16", c].mean()),
                          "late": float(mx.loc["2022-04-17":"2022-04-30", c].drop(["2022-04-19", "2022-04-20"], errors="ignore").mean())}
                     for c in ("sink", "cell")}


def coarse_blank_bound():
    """Upper bound of the blank coarse share after 16 February from the other published shares (each rounded to
    0.01): 100 minus their sum plus half a unit per share."""
    sh = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "signature_shares.csv"))
    out = []
    for (pk, per), g in sh.groupby(["pings", "period"]):
        if g.share_pct.isna().any():
            out.append(100 - g.share_pct.sum() + 0.005 * g.share_pct.notna().sum())
    N["coarse_blank_bound_pct"] = float(max(out)) if out else None


def mix_remainder():
    """What class_mix_daily.csv leaves out (shared, unresolved, Android grid, coarse): its share of the retained pings
    on 1 December, the same from the published whole percentages, and its largest daily share afterwards."""
    d = q("class_mix_daily_wib_retained.csv")
    main = ["cell", "cross", "sink", "device"]
    w = d.pivot_table(index="date", columns="quality_class", values="pings_pct", aggfunc="sum").fillna(0)
    rest = 100 - w[main].sum(axis=1)
    from decimal import ROUND_HALF_UP, Decimal
    rounded = w[main].apply(lambda col: col.map(lambda v: int(Decimal(repr(float(v))).quantize(Decimal(1), rounding=ROUND_HALF_UP))))
    N["mix_remainder"] = {"dec1_pct": float(rest["2021-12-01"]), "dec1_from_rounded_pct": int(100 - rounded.loc["2021-12-01"].sum()),
                          "max_after_pct": float(rest.drop("2021-12-01").max())}


def review_checks():
    """Support and stability of the site classes, devices behind Figure 7d and the pre-dawn share on a fixed panel
    (validation/review_checks.py), with the classes of quality_points.csv (validation/apply_site_support.py)."""
    p = os.path.join(Q, "review_site_support.csv")
    if not os.path.exists(p):
        return
    qp = q("quality_points.csv")
    sup = pd.read_csv(p)
    N["site_support"] = {c: {"sites": int((qp.site_class == c).sum()), "pings": int(qp.loc[qp.site_class == c, "n_pings"].sum())}
                         for c in ("sink", "shared", "unresolved")}
    un = qp[qp.site_class == "unresolved"]
    N["site_support"]["unresolved"].update({"lt20": int((un.pairs < 20).sum()),
                                             "few_devices": int(((un.pairs >= 20) & ((un.pair_devices < 5) | (un.diy_pair_devices < 5))).sum()),
                                             "no_diy": int(((un.pairs >= 20) & un.same_zone_share.isna()).sum())})
    sk = qp[qp.site_class == "sink"]
    N["site_support"]["min_pair_devices_default"] = int(sk.pair_devices.min())
    N["site_support"]["min_diy_devices_default"] = int(sk.diy_pair_devices.min())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from apply_site_support import judge  # the rule of release/location_quality.judge_sites, in pandas
    base = qp.set_index(SITE)["site_class"]
    pings = qp.set_index(SITE)["n_pings"]
    dpk = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "default_points.csv"))
    rk = {(int(round(la * 1e5)) + i, int(round(lo * 1e5)) + j_) for la, lo in zip(dpk.latitude, dpk.longitude)
          for i in (-1, 0, 1) for j_ in (-1, 0, 1)}
    removed = pd.Series([k in rk for k in base.index], index=base.index)
    # pings of the removed coordinate pairs at each site key (to give retained pings of a site)
    rp = {}
    for la, lo, n_ in zip(dpk.latitude, dpk.longitude, dpk.n_pings):
        k0 = (int(round(la * 1e5)), int(round(lo * 1e5)))
        rp[k0] = rp.get(k0, 0) + int(n_)
    removed_pings = pd.Series([rp.get(k, 0) for k in base.index], index=base.index)
    sens = {}
    for (ref, w), g in sup.groupby(["reference", "window_s"]):
        if (ref, w) == ("ref_ok", 1800):
            continue
        j = judge(qp[SITE + ["decimals"]].merge(g.drop(columns=["reference", "window_s"]), on=SITE, how="left")).set_index(SITE)["site_class"]
        ch = j != base
        sens[f"{ref}|{w}"] = {"sites": int(ch.sum()), "pings": int(pings[ch].sum()),
                              "from_default": int(((base == "sink") & (j != "sink")).sum()),
                              "to_default": int(((base != "sink") & (j == "sink")).sum()),
                              "default_to_unresolved": int(((base == "sink") & (j == "unresolved")).sum()),
                              "default_to_shared": int(((base == "sink") & (j == "shared")).sum()),
                              "flips": int((((base == "sink") & (j == "shared")) | ((base == "shared") & (j == "sink"))).sum()),
                              "to_unresolved": int(((base != "unresolved") & (j == "unresolved")).sum()),
                              "default_lost_pings": int(pings[(base == "sink") & (j != "sink")].sum()),
                              "from_unresolved": int(((base == "unresolved") & (j != "unresolved")).sum()),
                              "from_unresolved_to_default": int(((base == "unresolved") & (j == "sink")).sum()),
                              "local_to_unresolved": int(((base == "shared") & (j == "unresolved")).sum()),
                              "local_lost_pings": int(pings[(base == "shared") & (j == "unresolved")].sum()),
                              "default_lost_removed_sites": int(((base == "sink") & (j != "sink") & removed).sum()),
                              "default_lost_retained_pings": int(pings[(base == "sink") & (j != "sink")].sum()
                                                                 - removed_pings[(base == "sink") & (j != "sink")].sum())}
    N["site_sensitivity_refs"] = sens
    f7 = q("review_fig7c_bins.csv")
    ge5 = f7.devices_ge5.astype(str).str.lower().eq("true")
    N["fig7c_bins"] = {"bins_25": int((f7.pings >= 25).sum()), "masked": int(((f7.pings >= 25) & ~ge5).sum())}
    pp = q("review_predawn_panel.csv", parse_dates=["date"])
    pp["morning"] = pp.date + pd.to_timedelta((pp.hour >= 7).astype(int), unit="D")  # 24 h from 07:00, dated by the morning
    out = {}
    for col, name in (("device_hours_all", "all"), ("device_hours_panel1", "panel1"), ("device_hours_panel10", "panel10")):
        tot = pp.groupby("morning")[col].sum()
        early = pp[pp.hour.isin([3, 4])].groupby("morning")[col].sum()
        share = early / tot * 100
        before, ramadan = share["2022-03-05":"2022-04-01"], share["2022-04-03":"2022-04-30"]
        out[name] = {"before_pct": float(before.mean()), "ramadan_pct": float(ramadan.mean()),
                     "ratio": float(ramadan.mean() / before.mean()), "mornings": [len(before), len(ramadan)],
                     "ramadan_above_before_max": int((ramadan > before.max()).sum())}
    N["predawn_panel"] = out
    for line in open(sorted(glob.glob(os.path.join(W, "cluster", "logs", "j29_review_checks.*.driver.log")))[-1], errors="replace"):
        m = re.search(r"RVW panel devices: >=1 day in both windows (\d+), >=10 days (\d+)", line)
        if m:
            N["predawn_panel"]["panel1_devices"], N["predawn_panel"]["panel10_devices"] = int(m.group(1)), int(m.group(2))
    sep = os.path.join(Q, "separation_support.csv")
    if os.path.exists(sep):
        ss = pd.read_csv(sep)
        if "same_s2_cell_pairs" in ss:
            ss = ss[(ss.reference == "ref_strict") & (ss.area == "all")]
            N["s2_same_cell"] = {f"{r.measure}|{r.period}": float(r.same_s2_cell_pairs / r.pairs * 100) for r in ss.itertuples()}


def batch_days():
    """Retained pings per class in the 24 hours from 07:00 WIB (the source's batch days) around 3 and 19 April and the
    February change, and the classes of the judged sites inside and outside the two dense areas."""
    d = q("class_mix_hourly_retained.csv", parse_dates=["date"])
    d["batch"] = (d.date + pd.to_timedelta(d.hour - 7, unit="h")).dt.normalize().dt.strftime("%Y-%m-%d")
    b = d.groupby(["batch", "quality_class"]).pings.sum().unstack().fillna(0)
    days = ["2022-04-02", "2022-04-03", "2022-04-18", "2022-04-19", "2022-04-20"]
    out = {day: {c: int(b.loc[day, c]) for c in ("device", "sink", "cell")} for day in days}
    for lab, lo, hi in (("before", "2022-03-05", "2022-04-01"), ("early", "2022-04-04", "2022-04-16")):
        x = b.loc[lo:hi]
        out[lab] = {c: float(x[c].mean()) for c in ("device", "sink", "cell")}
    feb = d[(d.date >= "2022-02-12") & (d.date <= "2022-02-25")]
    fb = feb.groupby(["batch", "quality_class"]).pings.sum().unstack().fillna(0)
    out["feb"] = {day: {c: int(fb.loc[day, c]) for c in ("device", "cell", "cross")} for day in fb.index}
    N["batch_days"] = out
    pp = q("presence_province_hourly_retained.csv", parse_dates=["date"])
    pp = pp[pp.pings_set == "all"]
    pp["batch"] = (pp.date + pd.to_timedelta(pp.hour - 7, unit="h")).dt.normalize().dt.strftime("%Y-%m-%d")
    pb = pp.groupby("batch").presence_k5.sum()  # published rows only (after suppression)
    N["province_presence_feb"] = {k: int(v) for k, v in pb.loc["2022-02-12":"2022-02-25"].items()}  # batch days
    # one-day and two-day changes of the published daily mix (WIB dates)
    cm = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "class_mix_daily.csv"))
    days = ["2022-01-31", "2022-02-01", "2022-02-02", "2022-02-03"]
    N["feb1_mix"] = {f"{r.date}|{r.quality_class}": [int(r.pings_pct), int(r.devices)]
                     for r in cm[cm.date.isin(days)].itertuples()}
    # month starts: S2-centre devices on the first two days of January, February and March against the three days
    # before and days 3-5 (published daily mix, WIB dates)
    cm2 = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "class_mix_daily.csv"))
    s2d = cm2[cm2.quality_class == "s2_centre"].set_index("date").devices
    ms = {}
    for m0, m1 in (("2021-12", "2022-01"), ("2022-01", "2022-02"), ("2022-02", "2022-03")):
        last = s2d[s2d.index.str.startswith(m0)].iloc[-3:]
        first = s2d.loc[[f"{m1}-01", f"{m1}-02"]]
        later = s2d.loc[[f"{m1}-03", f"{m1}-04", f"{m1}-05"]]
        ms[m1] = float(first.mean() / pd.concat([last, later]).mean() * 100)
    N["month_start_s2_devices_pct"] = ms
    cm8 = cm2.pivot(index="date", columns="quality_class", values="devices")
    N["mar8_devices_pct"] = {c: float(cm8.loc["2022-03-08", c] / cm8.loc[["2022-03-07", "2022-03-09"], c].mean() * 100)
                             for c in cm8.columns}
    N["april_missing_unflagged_pct"] = [float((1 - out[d]["device"] / out[p]["device"]) * 100)
                                        for d, p in (("2022-04-03", "2022-04-02"), ("2022-04-19", "2022-04-18"))]
    # classes of the judged sites inside and outside the two dense areas, and pairs of supported sites < 5 m apart
    qp = q("quality_points.csv")
    lat, lon = (qp.lat_e5 / 1e5).to_numpy(), (qp.lon_e5 / 1e5).to_numpy()
    area = np.zeros(len(qp), dtype=bool)
    for a_lat, a_lon in ((-7.83, 110.39), (-7.66, 110.32)):
        area |= np.hypot((lat - a_lat) * M_PER_DEG, (lon - a_lon) * M_PER_DEG * np.cos(np.radians(a_lat))) <= 2000
    N["dense_area_classes"] = {"inside": qp[area].site_class.value_counts().to_dict(),
                               "outside": qp[~area].site_class.value_counts().to_dict()}
    from scipy.spatial import cKDTree
    sup = qp.site_class.isin(["sink", "shared"]).to_numpy()
    xy = np.c_[lon * M_PER_DEG * np.cos(np.radians(-7.8)), lat * M_PER_DEG]
    idx = np.where(sup)[0]
    pairs = cKDTree(xy[idx]).query_pairs(5.0, output_type="ndarray")
    cls = qp.site_class.to_numpy()[idx]
    ina = area[idx]
    mixed = cls[pairs[:, 0]] != cls[pairs[:, 1]]
    both_in = ina[pairs[:, 0]] & ina[pairs[:, 1]]
    N["dense_area_near_pairs"] = {"inside_pairs": int(both_in.sum()), "inside_mixed": int((mixed & both_in).sum()),
                                  "outside_pairs": int((~both_in).sum()), "outside_mixed": int((mixed & ~both_in).sum())}


def listed_default_cells():
    """500 m cells that hold a listed default site (flags/location_quality_sites.csv): their number and, per month,
    their share of the published grid rows and the grade-C share of their rows against the other cells; and the
    unflagged and S2-centre source pings per day before and after 19 January."""
    from pyproj import Transformer
    flags = os.path.join(W, "release_v1.2_candidate", "flags")
    st = pd.read_csv(os.path.join(flags, "location_quality_sites.csv"))
    d = st[st.site_class == "default"]
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32749", always_xy=True).transform(d.longitude.to_numpy(), d.latitude.to_numpy())
    cells = {f"E{int(a_ // 500)}_N{int(b_ // 500)}" for a_, b_ in zip(x, y)}
    g = pd.read_csv(os.path.join(flags, "support_cell500m_daily.csv"))
    g["month"] = g.date.str[:7]
    g["dc"] = g.cell_id.isin(cells)
    out = {"cells": len(cells & set(g.cell_id)),
           "cells_mar_apr": len(cells & set(g[g.month.isin(["2022-03", "2022-04"])].cell_id))}
    for m, gg in g.groupby("month"):
        out[m] = {"rows_pct": float(gg.dc.mean() * 100),
                  "grade_c_pct_in": float((gg[gg.dc].grade == "C").mean() * 100),
                  "grade_c_pct_out": float((gg[~gg.dc].grade == "C").mean() * 100)}
    pres = pd.read_csv(os.path.join(W, "release_v1.1", "presence_cell500m_daily.csv"))
    pres["month"] = pres.date.str[:7]
    for m, pp in pres.groupby("month"):
        out.setdefault(m, {})["presence_pct"] = float(pp.loc[pp.cell_id.isin(cells), "n_maids"].sum() / pp.n_maids.sum() * 100)
    qp = q("quality_points.csv")
    qp["site_id"] = qp.lat_e5.astype(str) + "_" + qp.lon_e5.astype(str)
    dq = qp[qp.site_class == "sink"]
    out["listed_source_pings_pct"] = float(dq.loc[dq.site_id.isin(set(d.site_id)), "n_pings"].sum() / dq.n_pings.sum() * 100)
    rp = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "default_points.csv"))
    rp["site_id"] = (rp.latitude * 1e5).round().astype(int).astype(str) + "_" + (rp.longitude * 1e5).round().astype(int).astype(str)
    dq = dq.assign(kept=dq.n_pings - dq.site_id.map(rp.groupby("site_id").n_pings.sum()).fillna(0))
    out["listed_retained_pings_pct"] = float(dq.loc[dq.site_id.isin(set(d.site_id)), "kept"].sum() / dq.kept.sum() * 100)
    out["removed_pairs_matched"] = int(rp.site_id.isin(set(dq.site_id)).sum())
    N["default_cells_listed"] = out
    ub = N.get("unflagged_pings_by_period", {})
    per_day = {}
    for per, days in (("1-18 Jan", 18), ("19 Jan-15 Feb", 28)):
        sh = N.get(f"share_source_{per}", {})
        tot = ub[per] / (sh["device"] / 100)
        per_day[per] = {"unflagged": float(ub[per] / days), "cell": float(tot * sh["cell"] / 100 / days)}
    N["per_day_jan19"] = per_day
    mixd = q("class_mix_hourly.csv", parse_dates=["date"]).groupby(["date", "quality_class"]).pings.sum().unstack().fillna(0)
    N["week_jan19"] = {lab: {c: float(mixd.loc[lo:hi, c].mean()) for c in ("cell", "device")}
                       for lab, lo, hi in (("before", "2022-01-12", "2022-01-18"), ("after", "2022-01-19", "2022-01-25"))}
    dd = q("class_mix_daily_wib_retained.csv", parse_dates=["date"])
    dev = dd.pivot_table(index="date", columns="quality_class", values="devices")
    for lab, lo, hi in (("before", "2022-01-12", "2022-01-18"), ("after", "2022-01-19", "2022-01-25")):
        N["week_jan19"][lab]["device_devices"] = float(dev.loc[lo:hi, "device"].mean())
    # March-April: lattice classes are few pings but many devices
    hr = q("class_mix_hourly_retained.csv", parse_dates=["date"])
    hr["m"] = hr.date.dt.strftime("%Y-%m")
    t = hr.groupby(["m", "quality_class"]).pings.sum().unstack().fillna(0)
    lat = t[["cell", "cross", "android_grid"]].sum(axis=1) / t.sum(axis=1) * 100
    dev["m"] = dev.index.strftime("%Y-%m")
    unf = t["device"] / t.sum(axis=1) * 100
    # default share of the retained pings at 00:00-04:59 WIB (the hours of this file are WIB), median night per month
    nt = hr[hr.hour.between(0, 4)]
    nn = nt.groupby(["date", "quality_class"]).pings.sum().unstack().fillna(0)
    ns = (nn["sink"] / nn.sum(axis=1) * 100)
    N["default_night_median_by_month"] = {m: float(v.median()) for m, v in ns.groupby(ns.index.strftime("%Y-%m"))}
    N["late_lattice"] = {m: {"lattice_pings_pct": float(lat[m]), "unflagged_pct": float(unf[m]),
                             "s2_devices_day": float(dev.loc[dev.m == m, "cell"].mean()),
                             "unflagged_devices_day": float(dev.loc[dev.m == m, "device"].mean())}
                         for m in ("2022-03", "2022-04")}


def s2_straddle():
    """Published 500 m cells whose four corners fall in different S2 level-12 cells, holding cells whose S2 centre lies
    within 50 m of an edge, and further published cells that meet the 50 m disc around a centre (UTM 49S)."""
    import s2sphere
    from pyproj import Transformer
    lat_ = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "cell500m_lattice.csv"))
    cells = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "s2_level12_cells.csv"))
    to_ll = Transformer.from_crs(32749, 4326, always_xy=True)
    to_utm = Transformer.from_crs(4326, 32749, always_xy=True)
    tok = lambda lon, la: s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(la, lon)).parent(12).to_token()  # noqa: E731
    straddle = 0
    for cid in lat_.cell_id:
        e, n = (int(v[1:]) * 500 for v in cid.split("_"))
        if len({tok(*to_ll.transform(x, y)) for x in (e, e + 500) for y in (n, n + 500)}) > 1:
            straddle += 1
    pub, hold = set(lat_.cell_id), set(lat_[lat_.holds_s2_centre].cell_id)
    xs, ys = to_utm.transform(cells.s2_lon.to_numpy(), cells.s2_lat.to_numpy())
    near, other = 0, set()
    for x, y in zip(xs, ys):
        ei, ni = int(x // 500), int(y // 500)
        if f"E{ei}_N{ni}" in hold and min(x - ei * 500, (ei + 1) * 500 - x, y - ni * 500, (ni + 1) * 500 - y) < 50:
            near += 1
        for de in (-1, 0, 1):
            for dn in (-1, 0, 1):
                c2 = f"E{ei + de}_N{ni + dn}"
                if (de or dn) and c2 in pub and c2 not in hold:
                    px = min(max(x, (ei + de) * 500), (ei + de + 1) * 500)
                    py = min(max(y, (ni + dn) * 500), (ni + dn + 1) * 500)
                    if np.hypot(px - x, py - y) < 50:
                        other.add(c2)
    N["s2_straddle"] = {"cells": straddle, "centre_near_edge": near, "other_cells_in_disc": len(other)}


def fixed_grade_set():
    """Kapanewon-hours graded A, B or AB on every date of both pre-dawn windows (5 March-1 April, 3-30 April)."""
    g = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "support_kapanewon_hourly.csv"),
                    dtype={"kapanewon_code": str})
    sets = []
    for lo, hi in (("2022-03-05", "2022-04-01"), ("2022-04-03", "2022-04-30")):
        w = g[(g.date >= lo) & (g.date <= hi)]
        n = w.date.nunique()
        k = w[w.grade.isin(["A", "B", "AB"])].groupby(["kapanewon_code", "hour"]).date.nunique()
        sets.append(set(k[k == n].index))
    both = sets[0] & sets[1]
    N["fixed_grade_set"] = {"all": len(both), "predawn": sum(1 for _, hr in both if hr in (3, 4))}


def s2_placebo(shifts=500):
    """Chance levels for clustered data: the S2 centre lattice moved by random offsets (uniform over one lattice
    spacing, 0.02057 x 0.02383 degree; seed 20221215). For each shift, the share of the judged sites 50-500 m from the
    nearest moved centre (all, outside the two dense areas, by class outside them) and the share of the published
    500 m cells within 1 km of one; reported as mean, standard deviation and the share of shifts at or above the
    observed value."""
    from scipy.spatial import cKDTree
    from pyproj import Transformer
    cen = pd.read_csv(os.path.join(W, "repo_full", "release", "data", "s2_level12_centres.csv"), usecols=["s2_lat", "s2_lon"])
    lat0 = -7.8
    kx = M_PER_DEG * np.cos(np.radians(lat0))
    qp = q("quality_points.csv")
    lat, lon = (qp.lat_e5 / 1e5).to_numpy(), (qp.lon_e5 / 1e5).to_numpy()
    cls = qp.site_class.to_numpy()
    area = np.zeros(len(qp), dtype=bool)
    for a_lat, a_lon in ((-7.83, 110.39), (-7.66, 110.32)):
        area |= np.hypot((lat - a_lat) * M_PER_DEG, (lon - a_lon) * M_PER_DEG * np.cos(np.radians(a_lat))) <= 2000
    lat_ = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "cell500m_lattice.csv"))
    en = lat_["cell_id"].str.extract(r"E(-?\d+)_N(-?\d+)").astype(int)
    clon, clat = Transformer.from_crs("EPSG:32749", "EPSG:4326", always_xy=True).transform(
        (en[0].to_numpy() + 0.5) * 500, (en[1].to_numpy() + 0.5) * 500)

    def stats(dlat, dlon):
        tree = cKDTree(np.c_[(cen.s2_lon.to_numpy() + dlon) * kx, (cen.s2_lat.to_numpy() + dlat) * M_PER_DEG])
        ds, _ = tree.query(np.c_[lon * kx, lat * M_PER_DEG])
        dc, _ = tree.query(np.c_[np.asarray(clon) * kx, np.asarray(clat) * M_PER_DEG])
        band = (ds >= 50) & (ds < 500)
        out = {"all": band.mean() * 100, "outside": band[~area].mean() * 100, "cells_1km": (dc <= 1000).mean() * 100}
        for c in ("sink", "shared", "unresolved"):
            out[c] = band[~area & (cls == c)].mean() * 100
        return out
    obs = stats(0.0, 0.0)
    rng = np.random.default_rng(20221215)
    sims = pd.DataFrame([stats(rng.uniform(0, 0.02057), rng.uniform(0, 0.02383)) for _ in range(shifts)])
    N["s2_placebo"] = {k: {"observed": float(obs[k]), "mean": float(sims[k].mean()), "sd": float(sims[k].std()),
                           "p_at_or_above": float((sims[k] >= obs[k]).mean())} for k in obs}
    N["s2_placebo"]["shifts"] = shifts


def unflagged_band():
    """Share of the unflagged pings of a period 50-500 m from the S2 centres (Figure 7c rings, all cells), to set
    against the judged sites in that band."""
    rings = pd.read_csv(os.path.join(W, "release_v1.2_candidate", "flags", "figure7b_rings.csv"))
    ub = N["unflagged_pings_by_period"]
    band = rings[(rings.ring_from_m >= 50) & (rings.ring_from_m < 500)].groupby("period").unflagged_pings.sum()
    out = {per: float(band[per] / ub[per] * 100) for per in band.index}
    out["all"] = float(band.sum() / sum(ub.values()) * 100)
    N["judged_near_s2"]["unflagged_50_500m_pct"] = out


for step in (shares, removed_sites, homes_and_effects, behaviour, separation, radial_excess, grades, pairs_and_periods,
             far_reference_and_reconciliation, sites_and_areas, chance_and_geometry, changes_and_checks, controls, binary_lattice, radial_robustness, small_excess_sites, thinning_volumes, review_checks, mix_remainder, coarse_blank_bound, device_weights, city_agreement, dense_areas_and_boundaries, unflagged_band, s2_placebo, batch_days, fixed_grade_set, listed_default_cells, s2_straddle):
    step()
out = os.path.join(W, "analysis_v4", "numbers.json")
json.dump(N, open(out, "w"), indent=1, default=str)
print("written", out, "| keys:", len(N))
