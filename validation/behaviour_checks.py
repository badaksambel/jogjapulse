"""Behavioural checks on the released hourly product: does it register known events on the expected dates?

Input: output/presence_kapanewon_hourly.csv (distinct devices per kapanewon and hour). Every measure is a
share, so the size of the device panel cancels; days are delivery-batch days (release/panel_calendar.py).

  1. Pre-dawn activity in Ramadan. Ramadan 1443 H began on 3 April 2022 (2 April for Muhammadiyah) and the
     pre-dawn meal ends before about 04:15 WIB. Share of a batch day's device-hours at 03:00-04:59 on the
     28 mornings from 3 April against the 28 mornings before, with placebo split dates that lie entirely
     before Ramadan, and the same comparison per kabupaten/kota and per kapanewon.
  2. Weekly geography. Sunday/weekday ratio of each kapanewon's share of daytime (09:00-16:59)
     device-hours, computed separately in the three panel regimes, and its agreement between regimes.
  3. New Year's Eve. Share of province device-hours at 20:00-23:59 in the three kemantren around Malioboro
     and Titik Nol (Gondomanan, Danurejan, Gedongtengen) on 31 December against the nights of 2-30 December.

Outputs under JOGJAPULSE_FIG: behaviour_checks.csv (one row per statistic), behaviour_predawn_daily.csv,
behaviour_sunday_ratio.csv and the figure behaviour_checks.png/.pdf. The script also runs on the synthetic
sample, where the statistics carry no meaning (the pings are random).
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, "../release")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
from scipy.stats import spearmanr

import plot_style as ps
from panel_calendar import COMPLETE_BATCH_DAYS, REGIME_STARTS, batch_day, regime
from paths import fig_path, out_path

ps.apply()

HOURLY_CSV = out_path("output", "presence_kapanewon_hourly.csv")
OUTPUT_STEM = "behaviour_checks"

PREDAWN_HOURS = [3, 4]                       # 03:00-04:59 WIB
RAMADAN = ("2022-04-03", "2022-04-30")       # mornings; first fasting day 3 April 2022 (government)
BEFORE = ("2022-03-05", "2022-04-01")        # the 28 mornings before any fasting day (Muhammadiyah: 2 April)
REFERENCE = ("2022-02-18", "2022-04-01")     # mornings before any fasting day, without the 2 days after the panel change
WINDOW = 28
DAYTIME_HOURS = range(9, 17)                 # 09:00-16:59 WIB
# Public holidays and collective leave in the period, and days with a disturbed panel (start of the
# series, the two regime changes, the half-volume day of 8 March): left out of the weekday comparison
HOLIDAYS = ["2021-12-25", "2022-01-01", "2022-02-01", "2022-02-28", "2022-03-03", "2022-04-15", "2022-04-29"]
DISTURBED = ["2021-12-01", "2021-12-02", "2021-12-03", "2022-01-01", "2022-02-16", "2022-03-08"]
NYE = "2021-12-31"
NYE_BASELINE = ("2021-12-02", "2021-12-30")  # 29 nights; the first day of data (1 December, Android grid) excluded
NYE_HOURS = range(20, 24)
CORE = ["GONDOMANAN", "DANUREJAN", "GEDONGTENGEN"]  # kemantren of Kota Yogyakarta

b = pd.read_csv(HOURLY_CSV, dtype={"kab_code": str, "kapanewon_code": str}, parse_dates=["date"])
b["batch_day"] = batch_day(b["date"], b["hour"])
b["morning"] = b["batch_day"] + pd.Timedelta(days=1)  # date of the 00:00-06:59 hours of the batch day
b = b[b["batch_day"].between(*COMPLETE_BATCH_DAYS)]
rows = []


def add(check, statistic, value, n=None, note=""):
    rows.append({"check": check, "statistic": statistic, "value": value, "n": n, "note": note})


def predawn_share(df, by=None):
    """Percent of device-hours at 03:00-04:59, per morning (and per group)."""
    keys = ["morning"] + ([by] if by else [])
    total = df.groupby(keys)["n_maids"].sum()
    early = df[df["hour"].isin(PREDAWN_HOURS)].groupby(keys)["n_maids"].sum()
    return (early.reindex(total.index, fill_value=0) / total * 100)


def pooled_share(df, window, by):
    """Percent of device-hours at 03:00-04:59 pooled over a window of mornings, per group."""
    w = df[df["morning"].between(*window)]
    total = w.groupby(by)["n_maids"].sum()
    early = w[w["hour"].isin(PREDAWN_HOURS)].groupby(by)["n_maids"].sum()
    return early.reindex(total.index, fill_value=0) / total * 100


# ============================================================
# 1. Pre-dawn share of device-hours, before and during Ramadan
# ============================================================
share = predawn_share(b)
before, ramadan, reference = share[BEFORE[0]:BEFORE[1]], share[RAMADAN[0]:RAMADAN[1]], share[REFERENCE[0]:REFERENCE[1]]
add("predawn", "share_before_pct", before.mean(), len(before), f"mornings {BEFORE[0]} to {BEFORE[1]}")
add("predawn", "share_ramadan_pct", ramadan.mean(), len(ramadan), f"mornings {RAMADAN[0]} to {RAMADAN[1]}")
add("predawn", "ratio_ramadan_to_before", ramadan.mean() / before.mean())
add("predawn", "ramadan_mornings_above_reference_max", int((ramadan > reference.max()).sum()), len(ramadan),
    f"reference maximum {reference.max():.2f}% over {len(reference)} mornings {REFERENCE[0]} to {REFERENCE[1]}")
earlier = share[:REFERENCE[1]]
if len(earlier):
    add("predawn", "ramadan_mornings_above_all_earlier_max", int((ramadan > earlier.max()).sum()), len(ramadan),
        f"maximum of all {len(earlier)} earlier mornings {earlier.max():.2f}% on {earlier.idxmax().date()}")
if "2022-04-02" in share.index:
    add("predawn", "share_2_april_pct", share["2022-04-02"], 1, "first fasting day for Muhammadiyah")

# Placebo: the same 28-versus-28 difference at every split date whose two windows end before 2 April
diff = pd.Series({share.index[i]: share.iloc[i:i + WINDOW].mean() - share.iloc[i - WINDOW:i].mean()
                  for i in range(WINDOW, len(share) - WINDOW + 1)})
placebo = diff[diff.index + pd.Timedelta(days=WINDOW - 1) < pd.Timestamp(BEFORE[1])]
if pd.Timestamp(RAMADAN[0]) in diff.index and len(placebo):
    add("predawn", "difference_at_ramadan_pp", diff[pd.Timestamp(RAMADAN[0])])
    add("predawn", "largest_placebo_difference_pp", placebo.abs().max(), len(placebo),
        "split dates with both 28-morning windows before 2 April")

for level, by in (("kabupaten", "kab_kota"), ("kapanewon", "kapanewon_code")):
    pair = pd.DataFrame({"before": pooled_share(b, BEFORE, by), "ramadan": pooled_share(b, RAMADAN, by)}).dropna()
    add("predawn", f"{level}_with_higher_share_in_ramadan", int((pair["ramadan"] > pair["before"]).sum()), len(pair),
        "units with published rows in both windows")
    if level == "kapanewon":  # stricter: pre-dawn rows published in both windows, so neither share is zero by suppression
        pair = pair[(pair["before"] > 0) & (pair["ramadan"] > 0)]
        add("predawn", "kapanewon_with_higher_share_in_ramadan_strict", int((pair["ramadan"] > pair["before"]).sum()),
            len(pair), "units with pre-dawn rows published in both windows")
published = b[b["hour"].isin(PREDAWN_HOURS)]
add("predawn", "published_predawn_rows_before", int(published["morning"].between(*BEFORE).sum()))
add("predawn", "published_predawn_rows_ramadan", int(published["morning"].between(*RAMADAN).sum()),
    note="suppression removes more pre-dawn rows before Ramadan and so raises the ratio (Technical Validation)")

# Hour-of-day profile (share of the batch day's device-hours), before and during Ramadan
by_hour = b.groupby(["morning", "hour"])["n_maids"].sum().unstack(fill_value=0).reindex(columns=range(24), fill_value=0)
profile = by_hour.div(by_hour.sum(axis=1), axis=0) * 100
profile_before, profile_ramadan = profile[BEFORE[0]:BEFORE[1]].mean(), profile[RAMADAN[0]:RAMADAN[1]].mean()

share.rename("predawn_share_pct").rename_axis("morning").to_csv(fig_path("behaviour_predawn_daily.csv"))

# ============================================================
# 2. Sunday/weekday geography, per panel regime
# ============================================================
day = b[b["hour"].isin(DAYTIME_HOURS) & ~b["date"].isin(pd.to_datetime(HOLIDAYS + DISTURBED))].copy()
day["regime"] = regime(day["batch_day"])
day["dow"] = day["date"].dt.dayofweek  # 0 = Monday


def place_share(df):
    s = df.groupby("kapanewon_code")["n_maids"].sum()
    return s / s.sum()


ratio = pd.DataFrame({r: place_share(g[g["dow"] == 6]) / place_share(g[g["dow"] < 5]) for r, g in day.groupby("regime")})
ratio = ratio.replace([np.inf, 0], np.nan)
names = b.drop_duplicates("kapanewon_code").set_index("kapanewon_code")[["kab_kota", "kapanewon"]]
ratio.columns = [f"regime_{r}" for r in ratio.columns]
names.join(ratio).to_csv(fig_path("behaviour_sunday_ratio.csv"))
regimes = list(ratio.columns)
for i, p in enumerate(regimes):
    for q in regimes[i + 1:]:
        both = ratio[[p, q]].dropna()
        add("weekly_geography", f"spearman_{p}_vs_{q}", spearmanr(both[p], both[q])[0], len(both),
            "Sunday/weekday ratio of the kapanewon share of daytime device-hours")
city = names.index[names["kab_kota"] == "YOGYAKARTA"]
for p in regimes:
    add("weekly_geography", f"median_ratio_kota_yogyakarta_{p}", ratio.loc[ratio.index.isin(city), p].median(),
        int(ratio.loc[ratio.index.isin(city), p].notna().sum()))

# ============================================================
# 3. New Year's Eve around Malioboro
# ============================================================
core_codes = names.index[(names["kab_kota"] == "YOGYAKARTA") & names["kapanewon"].isin(CORE)]
evening = b[b["hour"].isin(NYE_HOURS)]
core_share = (evening[evening["kapanewon_code"].isin(core_codes)].groupby("date")["n_maids"].sum()
              / evening.groupby("date")["n_maids"].sum() * 100).dropna()
base = core_share[NYE_BASELINE[0]:NYE_BASELINE[1]]
if pd.Timestamp(NYE) in core_share.index and len(base) > 2:
    nye = core_share[pd.Timestamp(NYE)]
    add("new_years_eve", "core_share_31_dec_pct", nye, note="20:00-23:59, Gondomanan + Danurejan + Gedongtengen")
    add("new_years_eve", "core_share_baseline_pct", base.mean(), len(base), f"nights {NYE_BASELINE[0]} to {NYE_BASELINE[1]}")
    add("new_years_eve", "ratio_to_baseline", nye / base.mean())
    add("new_years_eve", "z_score", (nye - base.mean()) / base.std())
    add("new_years_eve", "rank_among_december_nights", int((base > nye).sum()) + 1, len(base) + 1)

res = pd.DataFrame(rows)
res.to_csv(fig_path(f"{OUTPUT_STEM}.csv"), index=False)
print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ============================================================
# Figure: (a) daily pre-dawn share, (b) hour-of-day profile, (c) Sunday/weekday ratio in two regimes
# ============================================================
fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(ps.FULL_WIDTH, 2.5), gridspec_kw={"width_ratios": [1.45, 1.25, 1]},
                                       layout="constrained")

ax_a.plot(share.index, share.values, color="black", linewidth=1)
for start in REGIME_STARTS[1:]:
    ax_a.axvline(pd.Timestamp(start), color="gray", linestyle=":", linewidth=1)
ax_a.axvspan(pd.Timestamp(RAMADAN[0]), share.index.max(), color="royalblue", alpha=0.15, linewidth=0)
ax_a.set_ylabel("Share at 03:00-04:59 (%)")
ax_a.set_ylim(0, None)
ax_a.set_xticks(pd.to_datetime(["2021-12-01", "2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01"]))
ax_a.set_xticklabels(["Dec", "Jan", "Feb", "Mar", "Apr"])
ax_a.text(pd.Timestamp(RAMADAN[0]) - pd.Timedelta(days=2), ax_a.get_ylim()[1] * 0.97, "Ramadan", ha="right", va="top",
          fontsize=ps.SMALL_SIZE, color="royalblue")

ax_b.plot(range(24), profile_before.values, color="black", linewidth=1.2, marker="o", markersize=3, label="28 days before")
ax_b.plot(range(24), profile_ramadan.values, color="royalblue", linewidth=1.2, linestyle="--", marker="s", markersize=3,
          markerfacecolor="lightblue", label="Ramadan")
ax_b.set_xlabel("Hour of day (WIB)")
ax_b.set_ylabel("Share of device-hours (%)")
ax_b.set_xticks(range(0, 24, 6))
ax_b.set_ylim(0, None)
ax_b.legend(loc="lower right", facecolor="white", edgecolor="gray", framealpha=0.9)

if len(regimes) >= 2:
    p, q = regimes[0], regimes[-1]
    both = ratio[[p, q]].dropna()
    ax_c.scatter(both[p], both[q], **{**ps.POINT_KW, "s": 12})
    lim = (min(both.min().min() * 0.9, 0.5), max(both.max().max() * 1.1, 2))
    ax_c.plot(lim, lim, color="gray", linestyle=":", linewidth=1)
    ax_c.set_xscale("log"); ax_c.set_yscale("log")
    ax_c.set_xlim(lim); ax_c.set_ylim(lim)
    for axis in (ax_c.xaxis, ax_c.yaxis):  # plain tick labels on the log axes
        axis.set_major_locator(FixedLocator([0.5, 1, 2])); axis.set_major_formatter(FixedFormatter(["0.5", "1", "2"]))
        axis.set_minor_formatter(NullFormatter())
    ax_c.set_xlabel("Sunday/weekday, Dec")
    ax_c.set_ylabel("Sunday/weekday, 16 Feb-Apr")
    ps.stats_box(ax_c, 0.05, 0.96, f"n = {len(both)}\nSpearman $\\rho$ = {spearmanr(both[p], both[q])[0]:.2f}")

for ax, letter in zip((ax_a, ax_b, ax_c), "abc"):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ps.panel_letter(ax, letter)

ps.save(fig, OUTPUT_STEM)
