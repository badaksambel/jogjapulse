"""Panel regimes in the released files: when the device panel changes and which measures survive it.

Inputs: output/presence_kapanewon_hourly.csv and output/presence_cell500m_daily.csv.

  1. Batch boundary. For every large day-to-day change of the panel, the change is located within the
     day: device-hours at 07:00-23:59 change on the day itself, device-hours at 00:00-06:59 only on the
     next calendar day. Batches therefore start at 07:00 WIB (00:00 UTC), see release/panel_calendar.py.
  2. Discontinuities. Batch days whose device-hours differ from the previous batch day by more than
     STEP in log units (about 25%).
  3. Regimes. Per regime: batch days, device-hours per day, published grid cells per day and the share
     of device-hours by kabupaten/kota (the composition of the panel, which normalising by the daily
     total does not remove).
  4. Hour-of-day profile. Total-variation distance between the mean profiles of the 7 batch days before
     and after each regime change, against the same distance at all other dates.

Outputs under JOGJAPULSE_FIG: panel_days.csv (one row per batch day, with regime and discontinuity
flag), panel_regimes.csv (one row per regime), panel_checks.csv (one row per statistic) and the figure
panel_regimes.png/.pdf.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, "../release")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps
from panel_calendar import (BATCH_START_HOUR, COMPLETE_BATCH_DAYS, REGIME_LABELS, REGIME_STARTS, batch_day,
                            regime)
from paths import fig_path, out_path

ps.apply()

HOURLY_CSV = out_path("output", "presence_kapanewon_hourly.csv")
GRID_CSV = out_path("output", "presence_cell500m_daily.csv")
OUTPUT_STEM = "panel_regimes"
STEP = 0.25   # |log ratio| of device-hours between consecutive batch days that counts as a discontinuity
WINDOW = 7    # batch days on each side of a date for the hour-of-day profile comparison

b = pd.read_csv(HOURLY_CSV, dtype={"kab_code": str, "kapanewon_code": str}, parse_dates=["date"])
b["batch_day"] = batch_day(b["date"], b["hour"])
rows = []


def add(check, statistic, value, n=None, note=""):
    rows.append({"check": check, "statistic": statistic, "value": value, "n": n, "note": note})


# ============================================================
# Batch-day totals and discontinuities
# ============================================================
days = (b[b["batch_day"].between(*COMPLETE_BATCH_DAYS)].groupby("batch_day")
        .agg(device_hours=("n_maids", "sum"), pings=("n_pings", "sum"), published_rows=("n_maids", "size")))
days["regime"] = regime(days.index)
days["log_ratio_previous_day"] = np.log(days["device_hours"]).diff()
days["discontinuity"] = days["log_ratio_previous_day"].abs() > STEP
cells = pd.read_csv(GRID_CSV, usecols=["date", "n_maids"], parse_dates=["date"]).groupby("date").size()
days["published_cells"] = cells.reindex(days.index)  # calendar day of the grid product
days.to_csv(fig_path("panel_days.csv"))

steps = days[days["discontinuity"]]
ordinary = days.loc[~days["discontinuity"], "log_ratio_previous_day"].dropna()
add("discontinuities", "batch_days_with_step", len(steps), len(days), f"|log ratio| > {STEP}")
add("discontinuities", "sd_log_ratio_ordinary_days", ordinary.std(), len(ordinary))
print("Discontinuities (batch day, device-hours, ratio to the previous batch day):")
print(steps.assign(ratio=np.exp(steps["log_ratio_previous_day"]))[["device_hours", "ratio", "regime"]]
      .to_string(float_format=lambda v: f"{v:.2f}"))

# ============================================================
# 1. Where in the day does the panel change?
# ============================================================
# Reference: change of device-hours at 12:00-23:59 between consecutive calendar days. On days when it is
# large, the change at each single hour is regressed on it: a slope near 1 puts the hour in the same batch
# as the afternoon, a slope near 0 in the previous batch. No batch boundary is assumed here.
by_hour_date = b.groupby(["date", "hour"])["n_maids"].sum().unstack().reindex(columns=range(24))
change = np.log(by_hour_date).diff()
reference = np.log(by_hour_date[list(range(12, 24))].sum(axis=1)).diff()
big = reference.abs() > STEP
slopes = pd.Series({h: np.polyfit(reference[big & change[h].notna()], change.loc[big & change[h].notna(), h], 1)[0]
                    for h in range(24)}) if big.sum() > 2 else pd.Series(dtype=float)
if len(slopes):
    before, after = slopes[:BATCH_START_HOUR], slopes[BATCH_START_HOUR:12]
    add("batch_boundary", "days_with_large_afternoon_change", int(big.sum()), int(reference.notna().sum()), f"|log ratio| > {STEP}")
    add("batch_boundary", "slope_range_hours_00_06", before.min(), note=f"{before.min():.2f} to {before.max():.2f}")
    add("batch_boundary", "slope_range_hours_07_11", after.min(), note=f"{after.min():.2f} to {after.max():.2f}")
    add("batch_boundary", "first_hour_with_slope_above_half", int((slopes > 0.5).idxmax()))
    print("Slope of the hourly change on the afternoon change, hours 0-23:", slopes.round(2).tolist())

# ============================================================
# 3. Regime summary: size and composition of the panel
# ============================================================
c = b[b["batch_day"].between(*COMPLETE_BATCH_DAYS)].copy()
c["regime"] = regime(c["batch_day"])
kab = c.groupby(["regime", "kab_kota"])["n_maids"].sum().unstack()
kab_share = kab.div(kab.sum(axis=1), axis=0) * 100
summary = days.groupby("regime").agg(batch_days=("device_hours", "size"), device_hours_per_day=("device_hours", "median"),
                                     published_cells_per_day=("published_cells", "median"),
                                     discontinuities=("discontinuity", "sum"))
summary = summary.join(kab_share.add_prefix("share_pct_"))
summary.insert(0, "label", [REGIME_LABELS[r - 1] for r in summary.index])
summary.to_csv(fig_path("panel_regimes.csv"))
print(summary.to_string(float_format=lambda v: f"{v:.1f}"))

# ============================================================
# 4. Stability of the hour-of-day profile across the regime changes
# ============================================================
by_hour = c.groupby(["batch_day", "hour"])["n_maids"].sum().unstack(fill_value=0).reindex(columns=range(24), fill_value=0)
profile = by_hour.div(by_hour.sum(axis=1), axis=0)
tvd = pd.Series({profile.index[i]: 0.5 * (profile.iloc[i:i + WINDOW].mean() - profile.iloc[i - WINDOW:i].mean()).abs().sum()
                 for i in range(WINDOW, len(profile) - WINDOW + 1)})
breaks = pd.to_datetime(list(REGIME_STARTS[1:]))
away = tvd[[all(abs((d - k).days) >= WINDOW for k in breaks) for d in tvd.index]]
for k in breaks:
    if k in tvd.index:
        add("hour_profile", f"tvd_at_{k.date()}", tvd[k], note=f"{WINDOW} batch days before against {WINDOW} after")
        add("hour_profile", f"share_of_other_dates_below_{k.date()}", (away < tvd[k]).mean(), len(away))
add("hour_profile", "tvd_other_dates_median", away.median(), len(away))
add("hour_profile", "tvd_other_dates_max", away.max(), len(away), f"on {away.idxmax().date()}")

res = pd.DataFrame(rows)
res.to_csv(fig_path("panel_checks.csv"), index=False)
print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# ============================================================
# Figure: (a) device-hours per batch day with discontinuities, (b) composition of the panel by regime
# ============================================================
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(ps.FULL_WIDTH, 2.7), gridspec_kw={"width_ratios": [1.7, 1]}, layout="constrained")

ax_a.plot(days.index, days["device_hours"] / 1e3, color="black", linewidth=1)
ax_a.scatter(steps.index, steps["device_hours"] / 1e3, s=16, facecolor="white", edgecolor="royalblue", zorder=3,
             label=f"Step above {STEP:.0%}")
for start in REGIME_STARTS[1:]:
    ax_a.axvline(pd.Timestamp(start), color="gray", linestyle=":", linewidth=1)
ax_a.set_yscale("log")
ax_a.set_ylabel(r"Device-hours per batch day ($\times10^3$)")
ax_a.set_xticks(pd.to_datetime(["2021-12-01", "2022-01-01", "2022-02-01", "2022-03-01", "2022-04-01"]))
ax_a.set_xticklabels(["Dec", "Jan", "Feb", "Mar", "Apr"])
ax_a.legend(loc="lower left", facecolor="white", edgecolor="gray", framealpha=0.9)

order = kab_share.mean().sort_values(ascending=False).index
bottom = np.zeros(len(kab_share))
blues = plt.get_cmap("Blues")(np.linspace(0.9, 0.25, len(order)))
for name, colour in zip(order, blues):
    ax_b.bar(range(len(kab_share)), kab_share[name], bottom=bottom, color=colour, edgecolor="white", linewidth=0.5,
             label=name.title())
    bottom += kab_share[name].to_numpy()
ax_b.set_xticks(range(len(kab_share)))
ax_b.set_xticklabels([REGIME_LABELS[r - 1].replace("-", "-\n", 1) for r in kab_share.index], fontsize=ps.SMALL_SIZE)
ax_b.set_ylabel("Share of device-hours (%)")
ax_b.set_ylim(0, 100)
ax_b.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=ps.SMALL_SIZE)

for ax, letter in zip((ax_a, ax_b), "ab"):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ps.panel_letter(ax, letter)

ps.save(fig, OUTPUT_STEM)
