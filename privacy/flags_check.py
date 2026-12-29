#!/usr/bin/env python3
"""Disclosure checks of the published flag files.

Usage: python privacy/flags_check.py <folder with flags/> [<released v1.1 output folder>]

Checks (each prints one line; the script exits with status 1 if any check fails):
  1. class_mix_daily.csv: only the four main classes, every one with at least 81 devices on every date, shares in
     whole percent (so that small shares of the rare classes cannot be derived from the remainder; on 1 December the
     remainder, about 40%, is large);
  2. figure7_data.csv: panel (b) in whole percent (release/quality_flags.py also checks that a class with fewer than
     five devices on a date rounds to 0);
  3. signature_separation.csv: pairs and their share are blank together; statistics (quantiles, same-cell and all
     three same-kapanewon shares) only where the rounded pair count is at least 400 (the rule itself, at least 400
     pairs before rounding, and the 20 pairs and 5 on each side of a same-kapanewon share are applied in
     release/quality_flags.py from the unpublished counts);
  4. figure7b_rings.csv: every ring total of unflagged pings is at least 2,500;
  5. location_quality_sites.csv: devices, pings and reference pairs in bands only, no dates; with the released
     products, also that the published cell-day counts of each site's 500 m cell sum to at least the lower bound of
     its device band plus five;
  6. support files: grades only, no counts; with the released products, one grade for every published row and '-'
     exactly where the row has fewer than 11 devices, AB or C for 11-49 devices, A/B/C from 50;
  7. signature_shares.csv: only shares, to 0.01 (blanks are set in release/quality_flags.py from unpublished counts);
  9. signature_separation.csv: the three same-kapanewon shares together, periods only as 'all' for a class with a
     blank period, pairs rounded to 10 or 100, quantiles to two significant figures, shares in whole percent;
 10. with the released products: the site list's cells published on at least three days (removed sites exempt) and
     cell500m_lattice.csv covering exactly the published cells.
  8. no file outside the published list (in particular no kapanewon-month class mix and no empirical centres).
"""
import os
import sys

import pandas as pd

PUBLISHED = {"README.md", "support_cell500m_daily.csv", "support_kapanewon_hourly.csv", "support_summary.csv",
             "class_mix_daily.csv", "signature_shares.csv", "signature_separation.csv", "location_quality_sites.csv",
             "figure7_data.csv", "figure7b_rings.csv", "cell500m_lattice.csv", "s2_level12_cells.csv"}
MIX_CLASSES = {"s2_centre", "cross", "default", "unflagged"}
failures = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
    if not ok:
        failures.append(name)


def is_whole(s):
    v = pd.to_numeric(s, errors="coerce")
    return bool(v.notna().all() and (v == v.round()).all())


def main(target, released=None):
    f = target if os.path.basename(os.path.normpath(target)) == "flags" else os.path.join(target, "flags")
    files = set(os.listdir(f))
    check("only the published files", files == PUBLISHED, f"extra {sorted(files - PUBLISHED)}, missing {sorted(PUBLISHED - files)}")

    mix = pd.read_csv(os.path.join(f, "class_mix_daily.csv"))
    check("class_mix_daily.csv: four main classes, at least 81 devices, whole percent",
          set(mix["quality_class"]) == MIX_CLASSES and (mix["devices"] >= 81).all() and is_whole(mix["pings_pct"]),
          f"classes {sorted(set(mix['quality_class']))}, smallest count {int(mix['devices'].min())}")

    fig = pd.read_csv(os.path.join(f, "figure7_data.csv"), dtype={"value": str})
    a = fig[fig["panel"] == "b"]
    check("figure7_data.csv: panel b in whole percent", is_whole(a["value"]), f"{len(a)} values")

    s = pd.read_csv(os.path.join(f, "signature_separation.csv"))
    stats = ["separation_67_m", "separation_95_m", "same_s2_cell_pct", "same_cell_500m_pct", "same_cell_2km_pct",
             "same_kapanewon_pct", "same_kapanewon_city_pct", "same_kapanewon_kabupaten_pct"]
    stats = [c for c in stats if c in s.columns] + [c for c in s.columns if c.startswith("same_published")]
    assert "same_published_cell_500m_pct" in stats, "published-grid agreement column missing"
    pair_blank = int((s["pairs"].isna() != s["pairs_pct_of_pings"].isna()).sum()
                     + (s["pairs"].isna() != s["devices"].isna()).sum() + (s["devices"].dropna() < 5).sum())
    few = int((s[stats].notna().any(axis=1) & ~(s["pairs"] >= 400)).sum())
    check("signature_separation.csv: pairs and share blank together; statistics only with >= 400 pairs",
          pair_blank == 0 and few == 0, f"{pair_blank} rows with only one of the two, {few} rows with statistics below 400")
    kap = s[["same_kapanewon_pct", "same_kapanewon_city_pct", "same_kapanewon_kabupaten_pct"]].notna()
    together = bool((kap.all(axis=1) | ~kap.any(axis=1)).all())
    periods = s.groupby("quality_class")["period"].apply(set)
    full = {"all", "1-31 Dec", "1-18 Jan", "19 Jan-15 Feb", "16 Feb-30 Apr"}
    only_all = bool(all(p in (full, {"all"}) for p in periods)) and not len(
        s[(s["period"] != "all") & s["separation_67_m"].isna()])
    pr = s["pairs"].dropna()
    pairs_rounded = bool(((pr < 1000) & (pr % 10 == 0) | (pr >= 1000) & (pr % 100 == 0)).all())
    q = pd.concat([s["separation_67_m"], s["separation_95_m"]]).dropna()
    two_sig = bool(all(float(f"{v:.2g}") == v for v in q))
    whole = all(is_whole(s[c].dropna()) for c in stats if c.endswith("_pct"))
    check("signature_separation.csv: same-kapanewon shares together; blank periods only as 'all'; rounding",
          together and only_all and pairs_rounded and two_sig and whole,
          f"together {together}, only 'all' for blank periods {only_all}, pairs rounded {pairs_rounded}, "
          f"quantiles two figures {two_sig}, shares whole {whole}")

    r = pd.read_csv(os.path.join(f, "figure7b_rings.csv"))
    check("figure7b_rings.csv: ring totals >= 2,500", r["unflagged_pings"].min() >= 2500,
          f"smallest {int(r['unflagged_pings'].min()):,}")

    sites = pd.read_csv(os.path.join(f, "location_quality_sites.csv"), dtype=str)
    bands = {"devices": {"100-999", "1000-9999", ">=10000"},
             "pings": {"<10000", "10000-99999", "100000-999999", ">=1000000"}}
    unres = sites["site_class"] == "unresolved"
    banded = (all(sites[c].isin(v).all() for c, v in bands.items())
              and sites["site_class"].isin(["default", "local", "unresolved"]).all()
              and sites.loc[~unres, "reference_pairs"].isin({"20-99", "100-999", ">=1000"}).all()
              and sites.loc[unres, "reference_pairs"].isna().all()  # a band would bound the pair devices to 1-4
              and sites.loc[unres, "median_over_1_1km"].isna().all()
              and sites.loc[~unres, "median_over_1_1km"].isin({"True", "False"}).all()
              and sites["on_binary_lattice"].isin({"True", "False"}).all())
    no_exact = not {"n_devices", "n_pings", "n_days", "first_day", "last_day", "first_month", "last_month"} & set(sites.columns)
    check("location_quality_sites.csv: counts in bands, no dates", banded and no_exact,
          f"{len(sites)} sites; columns {', '.join(sites.columns)}")
    if released:
        import numpy as np
        from pyproj import Transformer
        cd = pd.read_csv(os.path.join(released, "presence_cell500m_daily.csv"))
        x, y = Transformer.from_crs("EPSG:4326", "EPSG:32749", always_xy=True).transform(
            sites["longitude"].astype(float).to_numpy(), sites["latitude"].astype(float).to_numpy())
        cell = [f"E{int(e)}_N{int(n)}" for e, n in zip(np.floor(x / 500), np.floor(y / 500))]
        total = pd.Series(cell).map(cd.groupby("cell_id")["n_maids"].sum()).fillna(0).to_numpy()
        days = pd.Series(cell).map(cd.groupby("cell_id")["date"].nunique()).fillna(0).to_numpy()
        lower = sites["devices"].map({"100-999": 100, "1000-9999": 1000, ">=10000": 10000}).to_numpy()
        # removed sites (release/data/default_points.csv): their pings are not in the products
        dp = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release", "data", "default_points.csv"))
        keys = {(int(round(a * 1e5)) + i, int(round(b * 1e5)) + j) for a, b in zip(dp["latitude"], dp["longitude"])
                for i in (-1, 0, 1) for j in (-1, 0, 1)}
        removed = np.array([tuple(int(v) for v in sid.split("_")) in keys for sid in sites["site_id"]])
        # a removed site is exempt only if its removed pairs alone reach the lower bounds of its bands, so that the
        # bands say nothing about the pings of other numeric forms of the key that remain in the products
        dkey = [(int(round(a * 1e5)), int(round(b * 1e5))) for a, b in zip(dp["latitude"], dp["longitude"])]
        plow = sites["pings"].map({"<10000": 0, "10000-99999": 10000, "100000-999999": 100000, ">=1000000": 1000000}).to_numpy()
        reached = []
        for sid, lo_d, lo_p, rm in zip(sites["site_id"], lower, plow, removed):
            if not rm:
                reached.append(True)
                continue
            la, lo = (int(v) for v in sid.split("_"))
            near = [k for k, (ka, kb) in enumerate(dkey) if abs(ka - la) <= 1 and abs(kb - lo) <= 1]
            reached.append(dp["n_devices"].iloc[near].max() >= lo_d and dp["n_pings"].iloc[near].sum() >= lo_p)
        check("location_quality_sites.csv: bands of removed sites reached by their removed pairs alone", all(reached),
              f"{int(removed.sum())} removed sites, {len(reached) - sum(reached)} not reached")
        bad = ~removed & ((days < 3) | (total < lower + 5))
        check("location_quality_sites.csv against the cell-day counts: cell published on >= 3 days and margin >= 5",
              int(bad.sum()) == 0, f"{int(bad.sum())} sites fail; {int(removed.sum())} removed sites exempt; smallest "
              f"margin {int((total - lower)[~removed].min())}, fewest published days {int(days[~removed].min())}")
        lat = pd.read_csv(os.path.join(f, "cell500m_lattice.csv"))
        check("cell500m_lattice.csv: exactly the published cells", set(lat["cell_id"]) == set(cd["cell_id"]),
              f"{len(lat)} cells")
        for name, prod, keys in (("support_cell500m_daily.csv", "presence_cell500m_daily.csv", ["cell_id", "date"]),
                                 ("support_kapanewon_hourly.csv", "presence_kapanewon_hourly.csv",
                                  ["kapanewon_code", "date", "hour"])):
            if not os.path.exists(os.path.join(f, name)):
                check(f"{name}: present", False, "missing")
                continue
            g = pd.read_csv(os.path.join(f, name), dtype=str)
            p = pd.read_csv(os.path.join(released, prod), dtype=str)
            m = g.merge(p, on=keys)
            same = len(g) == len(p) and len(m) == len(p)
            n = m["n_maids"].astype(int)
            dash = bool(((m["grade"] == "-") == (n < 11)).all())
            levels = bool((m.loc[(n >= 11) & (n <= 49), "grade"].isin(["AB", "C"])).all()
                          and m.loc[n >= 50, "grade"].isin(["A", "B", "C"]).all())
            check(f"{name}: one grade for every published row, '-' exactly below 11 devices, AB or C for 11-49, A/B/C from 50 "
                  "(no grade bounds a group below five)", same and dash and levels, f"{len(g)} grades, {len(p)} rows")

    sh = pd.read_csv(os.path.join(f, "signature_shares.csv"))
    sv = sh["share_pct"].dropna()
    check("signature_shares.csv: shares only, to 0.01", list(sh.columns) == ["pings", "period", "quality_class", "share_pct"]
          and bool(((sv * 100).round(6) == (sv * 100).round()).all()), f"{int(sh['share_pct'].isna().sum())} blank shares")

    for name in ("support_cell500m_daily.csv", "support_kapanewon_hourly.csv"):
        if not os.path.exists(os.path.join(f, name)):
            continue  # reported above
        t = pd.read_csv(os.path.join(f, name), dtype=str)
        check(f"{name}: grades only", set(t.columns) <= {"cell_id", "kapanewon_code", "date", "hour", "grade"}
              and t["grade"].isin(["A", "B", "AB", "C", "-"]).all(), ", ".join(t.columns))

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
