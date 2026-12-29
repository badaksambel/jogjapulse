"""Figure 7: coordinate signatures of the source pings.

(a) decision scheme of the classes in their order of precedence (no data);
(b) share of pings per class by WIB date, stacked, drawn from the values rounded to whole percent (as in
    flags/figure7_data.csv), with the panel changes of 1 January and 16 February and the change of 19 January;
(c) density of unflagged (class device) pings around the S2 level-12 cell centres, relative to the density
    1.2-1.5 km away, by period; (d) positions of the first panel regime around the empirical S2 centres: east and
    north offsets within +-240 m in 3 m bins, log colour scale from 25 pings per bin; bins with fewer than 25 pings
    or fewer than five devices (review_fig7c_bins.csv of validation/review_checks.py) are drawn like empty ones.

Reads JOGJAPULSE_OUT/quality/: class_mix_hourly.csv (validation/class_mix_source.py), offset_hist_fine.csv
(classify_locations.py), review_fig7c_bins.csv and s2_radial_profile.csv (s2_radial_profile.py with
JOGJAPULSE_PERIODS=signature). Writes location_quality.png/pdf and location_quality_figure.csv (the plotted values
of b, unrounded, and c) under JOGJAPULSE_FIG.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
import shapely.wkt

import plot_style as ps
from panel_calendar import REGIME_LABELS
from paths import ROOT, fig_path, out_path

# categorical slots 1-6 in stack order, so that only validated adjacent pairs touch (validate_palette.js)
STACK_ORDER = ["device", "cell", "cross", "shared", "unresolved", "sink", "android_grid"]
CLASS_COLOURS = dict(zip(STACK_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ee7fac", "#008a17"]))
BAND_LABELS = {}  # identity comes from the legend; the plotted values are in figure7_data.csv
CHANGES = [("2022-01-01", "1 Jan"), ("2022-01-19", "19 Jan"), ("2022-02-16", "16 Feb")]
CLASS_LABELS = {"device": "unflagged", "cell": "S2 centre", "sink": "default", "shared": "local",
                "unresolved": "unresolved", "cross": "cross", "android_grid": "Android grid"}
PERIOD_STYLE = {"1-31 Dec": ("#191919", "-"), "1-18 Jan": ("#4d4d4d", "--"), "19 Jan-15 Feb": ("#7a7a7a", "-."),
                "16 Feb-30 Apr": ("#9c9c9c", ":")}
PERIOD_TEXT = {"1-31 Dec": "1–31 Dec", "1-18 Jan": "1–18 Jan", "19 Jan-15 Feb": "19 Jan–15 Feb", "16 Feb-30 Apr": "16 Feb–30 Apr"}
RING_M, BACKGROUND_M, MAX_PLOT_M = 10, (1200, 1500), 1500
SEED = 20220403
rows = []


def ring_area_share(seed=SEED, points=30000):
    """Share of a DIY S2 level-12 cell's area in each 10 m ring around its centre (mean over the cells)."""
    rng = np.random.default_rng(seed)
    cells = pd.read_csv(os.path.join(ROOT, "release", "data", "s2_level12_centres.csv"))
    kap = pd.read_csv(os.path.join(ROOT, "release", "data", "kapanewon_wkt.csv"))
    diy = shapely.union_all([shapely.wkt.loads(w) for w in kap["wkt"]])
    share, n = np.zeros(int(2000 / RING_M)), 0
    for c in cells.itertuples():
        if not diy.contains(shapely.Point(c.s2_lon, c.s2_lat)):
            continue
        poly = shapely.wkt.loads(c.wkt)
        x0, y0, x1, y1 = poly.bounds
        p = np.column_stack([rng.uniform(x0, x1, points), rng.uniform(y0, y1, points)])
        p = p[shapely.contains_xy(poly, p[:, 0], p[:, 1])]
        d = np.hypot((p[:, 1] - c.s2_lat) * 111_194, (p[:, 0] - c.s2_lon) * 111_194 * np.cos(np.radians(c.s2_lat)))
        share += np.histogram(d, bins=np.arange(0, 2000 + RING_M, RING_M))[0] / len(d)
        n += 1
    return pd.Series(share / n, index=np.arange(0, 2000, RING_M))


ps.apply()
fig = plt.figure(figsize=(ps.FULL_WIDTH, 9.0))
grid = fig.add_gridspec(3, 2, height_ratios=[0.95, 1, 1.15], hspace=0.38, wspace=0.38)

# (a) decision scheme of the classes (no data)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
ax = fig.add_subplot(grid[0, :])
ax.set_xlim(0, 22)
ax.set_ylim(0.15, 8)
ax.axis("off")
FS = ps.SMALL_SIZE - 1


def box(x, y, w, h, text, fc="#ffffff", bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec="#191919", lw=0.6, zorder=2))
    ax.text(x, y, text, fontsize=FS, fontweight="bold" if bold else "normal", color="#191919", ha="center",
            va="center", linespacing=1.2, zorder=3)


def arrow(x0, y0, x1, y1, label=None, lx=0.0, ly=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.6, color="#191919",
                                 shrinkA=0, shrinkB=0, zorder=1))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, fontsize=FS - 0.5, color="#4d4d4d", ha="center",
                va="center", zorder=3)


QY, QW, QH = 6.5, 3.9, 1.6                               # questions
CY, CH = 4.35, 0.62                                       # first row of classes
xs = [2.15, 6.55, 10.95, 15.35, 19.75]
qs = ["Within 50 m of the\ncomputed S2 centre?", "On a line through the\nempirical centre, more\nthan 50 m away?",
      "Within 3 m of a\nnode of the 2 km\nAndroid grid?", "At a judged site\nor one of its\n8 neighbours?",
      "At most two\ndecimals?"]
ax.text(0.2, QY + 1.15, "Each source ping, in order:", fontsize=FS, color="#191919", ha="left", va="center")
for k, (x, q) in enumerate(zip(xs, qs)):
    box(x, QY, QW, QH, q)
    if k + 1 < len(xs):
        arrow(x + QW / 2, QY, xs[k + 1] - QW / 2, QY, "no", ly=0.3)
for x, c, name in ((xs[0], "cell", "S2 centre"), (xs[1], "cross", "cross"), (xs[2], "android_grid", "Android grid")):
    arrow(x, QY - QH / 2, x, CY + CH / 2, "yes", lx=0.32)
    box(x, CY, 2.7, CH, name, fc=CLASS_COLOURS[c], bold=True)
# judged sites
jx = xs[3]
arrow(jx, QY - QH / 2, jx, CY + 0.45, "yes", lx=0.32)
box(jx, CY, 3.7, 0.9, "Supported? (20 pairs\nfrom five devices)")
box(jx - 2.05, 2.35, 2.2, CH, "unresolved", fc=CLASS_COLOURS["unresolved"], bold=True)
arrow(jx - 0.9, CY - 0.45, jx - 1.85, 2.35 + CH / 2, "no", lx=-0.35)
box(jx + 1.55, 2.3, 3.9, 1.45, "Under half of its\npairs in its kapanewon,\nmedian above 1.1 km?")
arrow(jx + 0.9, CY - 0.45, jx + 1.25, 2.3 + 0.725, "yes", lx=0.35)
box(jx + 0.55, 0.55, 1.75, CH, "default", fc=CLASS_COLOURS["sink"], bold=True)
box(jx + 2.55, 0.55, 1.75, CH, "local", fc=CLASS_COLOURS["shared"], bold=True)
arrow(jx + 1.0, 2.3 - 0.725, jx + 0.65, 0.55 + CH / 2, "yes", lx=-0.32)
arrow(jx + 1.9, 2.3 - 0.725, jx + 2.4, 0.55 + CH / 2, "no", lx=0.32)
# coarse or unflagged
fx = xs[4]
box(fx - 1.05, CY, 1.75, CH, "coarse", bold=True)
box(fx + 1.05, CY, 2.0, CH, "unflagged", fc=CLASS_COLOURS["device"], bold=True)
arrow(fx - 0.5, QY - QH / 2, fx - 0.95, CY + CH / 2, "yes", lx=-0.32)
arrow(fx + 0.5, QY - QH / 2, fx + 0.95, CY + CH / 2, "no", lx=0.32)
ps.panel_letter(ax, "a")

# (b) daily class shares, stacked (WIB dates; all source pings)
ax = fig.add_subplot(grid[1, :])
hourly = pd.read_csv(out_path("quality", "class_mix_hourly.csv"), parse_dates=["date"])
w = hourly.pivot_table(index="date", columns="quality_class", values="pings", aggfunc="sum").fillna(0)
share = w.div(w.sum(axis=1), axis=0) * 100
order = [c for c in STACK_ORDER if c in share]
drawn = np.floor(share + 0.5)  # the rounded values of flags/figure7_data.csv (whole percent, half up)
ax.stackplot(share.index, [drawn[c] for c in order], colors=[CLASS_COLOURS[c] for c in order],
             labels=[CLASS_LABELS[c] for c in order], edgecolor="white", linewidth=0.4,
             rasterized=True)  # raster even in vector output
for c in order:
    rows += [{"panel": "b", "series": c, "x": d.date().isoformat(), "y": v} for d, v in share[c].items()]  # unrounded
cum = share[order].cumsum(axis=1)
for c, day in BAND_LABELS.items():  # labels inside the wide bands (identity not by colour alone)
    t = pd.Timestamp(day)
    lo = cum[c].loc[t] - share[c].loc[t]
    ax.text(t, lo + share[c].loc[t] / 2, CLASS_LABELS[c], fontsize=ps.SMALL_SIZE, ha="center", va="center", color="#191919")
for day, label in CHANGES:
    ax.axvline(pd.Timestamp(day), color="#191919", lw=0.8, ls="--", zorder=3)
    ax.text(pd.Timestamp(day) + pd.Timedelta(days=1), 102, label, fontsize=ps.SMALL_SIZE, color="#191919", va="bottom")
ax.set_ylabel("Share of source pings (%)")
ax.set_ylim(0, 102)  # rounded daily shares can add up to 98-102%
ax.set_xlim(share.index[0], share.index[-1])
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.spines[["top", "right"]].set_visible(False)
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=ps.SMALL_SIZE)
ps.panel_letter(ax, "b")

# (c) density of device-class pings around the S2 centres, by regime
ax = fig.add_subplot(grid[2, 0])
prof = pd.read_csv(out_path("quality", "s2_radial_profile.csv"))
area = ring_area_share()
for regime, (colour, style) in PERIOD_STYLE.items():
    g = prof[(prof["quality_class"] == "device") & (prof["regime"] == regime)].groupby("ring_from_m")["pings"].sum()
    dens = (g.reindex(area.index, fill_value=0) / area)
    ratio = dens / dens.loc[BACKGROUND_M[0]:BACKGROUND_M[1] - 1].median()
    r = ratio.loc[50:MAX_PLOT_M - 1]
    ax.plot(r.index + RING_M / 2, r.rolling(3, center=True, min_periods=1).mean(), color=colour, ls=style, lw=1.2,
            label=PERIOD_TEXT[regime])
    rows += [{"panel": "c", "series": regime, "x": int(k), "y": v} for k, v in r.items()]
ax.axhline(1, color="#9c9c9c", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("Distance to the computed S2 centre (m)")
ax.set_ylabel("Density relative to 1.2–1.5 km away")
ax.set_xlim(50, MAX_PLOT_M)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(title="Unflagged pings", title_fontsize=ps.SMALL_SIZE, fontsize=ps.SMALL_SIZE, frameon=False, loc="upper right")
ps.panel_letter(ax, "c")

# (d) positions around the empirical centres in December: the cross
ax = fig.add_subplot(grid[2, 1])
off = pd.read_csv(out_path("quality", "offset_hist_fine.csv"))
dec = off[off["regime"] == REGIME_LABELS[0]]
BIN_M, HALF_M = 3, 240                                   # display bins and extent (the cross is 1-2 m wide)
dec = dec[(dec["e_m"] >= -HALF_M) & (dec["e_m"] < HALF_M) & (dec["n_m"] >= -HALF_M) & (dec["n_m"] < HALF_M)]  # whole 3 m bins
k = 2 * HALF_M // BIN_M
img = np.zeros((k, k))
np.add.at(img, (((dec["n_m"] + HALF_M) // BIN_M).astype(int).to_numpy(), ((dec["e_m"] + HALF_M) // BIN_M).astype(int).to_numpy()),
          dec["pings"].to_numpy())
# bins with fewer than five devices are drawn like empty ones (devices_ge5 from validation/review_checks.py)
bins = pd.read_csv(out_path("quality", "review_fig7c_bins.csv"))
ok = bins[bins["devices_ge5"].astype(str).str.lower().eq("true")]
keep = np.zeros_like(img, dtype=bool)                  # fail closed: only bins known to have five devices are drawn
keep[ok["row"].to_numpy(), ok["col"].to_numpy()] = True
img[~keep] = 0
img = img / BIN_M ** 2                                   # pings per square metre
from matplotlib.colors import LogNorm  # noqa: E402
lo = 25 / BIN_M ** 2                                    # bins with fewer than 25 pings drawn like empty ones
shown = np.where(img >= lo, img, np.nan)                 # empty, masked and thin bins: the colour of the background
cmap = plt.get_cmap("Blues").copy()
cmap.set_bad(cmap(0.0))
im = ax.imshow(shown, origin="lower", extent=(-HALF_M, HALF_M, -HALF_M, HALF_M), cmap=cmap,
               norm=LogNorm(vmin=lo * 0.98, vmax=np.quantile(img[img > 0], 0.9995)), interpolation="nearest")
ax.set_xlabel("East of the empirical S2 centre (m)")
ax.set_ylabel("North of the empirical S2 centre (m)")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Pings per m², 1 Dec–1 Jan 06:59 WIB", fontsize=ps.SMALL_SIZE)
cb.ax.tick_params(labelsize=ps.SMALL_SIZE)
ps.panel_letter(ax, "d")

pd.DataFrame(rows).to_csv(fig_path("location_quality_figure.csv"), index=False)
ps.save(fig, "location_quality", bbox_inches="tight")
