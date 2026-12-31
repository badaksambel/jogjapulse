"""Effect of removing flagged positions on the released products (Table 3; pandas only, aggregates only).

Compares the released products (v1.1) with the same pipeline run on
  ND  the released input without the default class, for every product (JOGJAPULSE_FILTER=sinks_v1.1), and
  UF  unflagged positions only (JOGJAPULSE_FILTER=device; also the 500 m grid),
  NL  the released input without the lattice classes S2-centre, cross and Android grid, defaults kept
      (JOGJAPULSE_FILTER=lattice_v1.1; optional),
and checks whether the support grades of the release recover the UF grid without re-filtered counts.

Usage: python validation/product_effects.py <v1.1 output> <ND output> <UF output> <home_transitions_table3.csv>
       [<support_cell500m_daily.csv> <target csv> [<thinning output> <home_transitions_thin.csv>
       [<NL output> <home_transitions_nolattice.csv>]]]
Every statistic is a share, a correlation or an overlap of sets; no count is written.
  homes          share of the v1.1 home-located devices whose home kapanewon is kept, changed or lost
  pop_r          Pearson r of log home-located devices against log BPS population (78 kapanewon) and its
                 change against v1.1, with a 95% bootstrap interval over kapanewon (5,000 draws)
  profile_r      per kapanewon and month, r between the 24-hour profiles (share of device-hours by hour);
                 median over kapanewon
  od_top20       share of the 20 largest inter-kapanewon flows of a month that stay among the 20 largest
  grid_presence  share of the month's v1.1 grid presence (device-days in published cells) that remains
  grid_top10     share of the month's top-k v1.1 cells (k = 10% of the month's v1.1 cells; device-days) that are
                 also among the top k of the run; with a
                 grade file, also for v1.1 ranked on its rows graded A, B or AB only
"""
import os
import sys

import numpy as np
import pandas as pd

MONTHS = ["2021-12", "2022-01", "2022-02", "2022-03", "2022-04"]


def pop_r(path):
    h = pd.read_csv(os.path.join(path, "home_maids_vs_population_kapanewon.csv"))
    return h.set_index(["KAB_KOTA", "KEC_KAPN"])[["n_users", "pop_actual"]]


def r_log(d, col="n_users"):
    return np.corrcoef(np.log(d[col].clip(lower=1)), np.log(d["pop_actual"]))[0, 1]


def profiles(path):
    h = pd.read_csv(os.path.join(path, "presence_kapanewon_hourly.csv"), dtype={"kapanewon_code": str})
    h["month"] = h["date"].str[:7]
    p = h.groupby(["kapanewon_code", "month", "hour"])["n_maids"].sum().unstack("hour").fillna(0)
    return p.div(p.sum(axis=1), axis=0)


def od(path):
    o = pd.read_csv(os.path.join(path, "od_home_visits_kapanewon_monthly.csv"), dtype={"origin_code": str, "dest_code": str})
    return o[o["origin_code"] != o["dest_code"]]


def grid(path):
    g = pd.read_csv(os.path.join(path, "presence_cell500m_daily.csv"))
    g["month"] = g["date"].str[:7]
    return g


def top(s, k):
    """The k largest values; ties by the index (cell_id, or origin and destination code), ascending."""
    return set(s.sort_index().sort_values(ascending=False, kind="mergesort").index[:k])


def main(v11, nd, uf, transitions, grades=None, target=None, th=None, th_transitions=None, nl=None, nl_transitions=None):
    """th, th_transitions: products and home transitions of the random-thinning control (JOGJAPULSE_FILTER=thin_v1.1)."""
    rows = []
    t = pd.read_csv(transitions)
    for extra in (th_transitions, nl_transitions):
        if extra:
            t = pd.concat([t, pd.read_csv(extra)])
    variants = [("ND", nd), ("UF", uf)] + ([("TH", th)] if th else []) + ([("NL", nl)] if nl else [])
    for variant, g in t.groupby("variant"):
        base = g.loc[g["outcome"] != "gained", "devices"].sum()
        for outcome in ("kept", "changed", "lost"):
            rows.append({"statistic": f"homes_{outcome}_pct", "variant": variant, "month": "all",
                         "value": g.loc[g["outcome"] == outcome, "devices"].sum() / base * 100})

    p0 = pop_r(v11)
    rng = np.random.default_rng(20221215)
    for variant, path in variants:
        m = p0.join(pop_r(path), rsuffix="_x")
        d = r_log(m, "n_users_x") - r_log(m)
        boots = []
        for _ in range(5000):
            s = m.iloc[rng.integers(0, len(m), len(m))]
            boots.append(r_log(s, "n_users_x") - r_log(s))
        rows += [{"statistic": "pop_r_loglog", "variant": variant, "month": "all", "value": r_log(m, "n_users_x")},
                 {"statistic": "pop_r_change", "variant": variant, "month": "all", "value": d,
                  "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975))}]
    rows.append({"statistic": "pop_r_loglog", "variant": "v1.1", "month": "all", "value": r_log(p0)})

    h0, o0, g0 = profiles(v11), od(v11), grid(v11)
    for variant, path in variants:
        hx, ox = profiles(path), od(path)
        idx = h0.index.intersection(hx.index)
        r = pd.Series([np.corrcoef(h0.loc[i].to_numpy(), hx.loc[i].to_numpy())[0, 1] for i in idx], index=idx)
        # mean absolute difference of the hourly shares (percentage points): less dominated by the daily cycle than r
        mad = pd.Series([np.abs(h0.loc[i].to_numpy() - hx.loc[i].to_numpy()).mean() * 100 for i in idx], index=idx)
        for mth in MONTHS:
            rm = r[r.index.get_level_values("month") == mth]
            rows.append({"statistic": "profile_r_median", "variant": variant, "month": mth, "value": rm.median(),
                         "lo": rm.quantile(0.1)})
            mm = mad[mad.index.get_level_values("month") == mth]
            rows.append({"statistic": "profile_mad_pp_median", "variant": variant, "month": mth, "value": mm.median()})
            x0 = o0[o0["month"] == mth].set_index(["origin_code", "dest_code"])["n_maids"]
            x1 = ox[ox["month"] == mth].set_index(["origin_code", "dest_code"])["n_maids"]
            rows.append({"statistic": "od_top20_kept_pct", "variant": variant, "month": mth,
                         "value": len(top(x0, 20) & top(x1, 20)) / 20 * 100})

    gv = {name: grid(path) for name, path in variants}
    gu = gv["UF"]
    gr = None
    if grades:
        gr = pd.read_csv(grades)
        g0 = g0.merge(gr, on=["cell_id", "date"], how="left")
    for mth in MONTHS:
        a = g0[g0["month"] == mth]
        sa = a.groupby("cell_id")["n_maids"].sum()
        su = gu[gu["month"] == mth].groupby("cell_id")["n_maids"].sum()
        k = max(1, (len(sa) + 5) // 10)  # 10% of the cells, half up
        for variant, gx in gv.items():
            sx = gx[gx["month"] == mth].groupby("cell_id")["n_maids"].sum()
            rows.append({"statistic": "grid_presence_kept_pct", "variant": variant, "month": mth, "value": sx.sum() / sa.sum() * 100})
            rows.append({"statistic": "grid_top10_kept_pct", "variant": variant, "month": mth,
                         "value": len(top(sa, k) & top(sx, k)) / k * 100})
        if gr is not None:
            for label, keep in (("AB", ["A", "B", "AB"]), ("AB_ungraded", ["A", "B", "AB", "-"])):
                sab = a[a["grade"].isin(keep)].groupby("cell_id")["n_maids"].sum()
                rows.append({"statistic": f"grid_top10_from_grades_{label}_pct", "variant": "v1.1 grades", "month": mth,
                             "value": len(top(sab, k) & top(su, k)) / k * 100})
    out = pd.DataFrame(rows)
    if target:
        out.to_csv(target, index=False)
    pd.set_option("display.width", 200)
    print(out.pivot_table(index=["statistic", "variant"], columns="month", values="value", aggfunc="first").to_string())
    ci = out[out["statistic"] == "pop_r_change"]
    print(ci[["variant", "value", "lo", "hi"]].to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:11])
