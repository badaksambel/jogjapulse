"""Location-quality classes of the source pings and the tables that describe them (location_quality.py).

Reads all source pings (raw_pings). Only aggregates are written and printed; the per-ping table is never
written, and site tables list only sites with at least LIST_MIN_DEVICES devices. Steps:
  1. lattice      distance of every ping to the centre of its S2 level-12 cell: histogram by panel regime
  2. sites        devices, pings, days, first and last day per 1e-5 degree site, by precision; the numeric
                  forms of the v1.1 default points
  3. coincidence  test of every site with at least MIN_CANDIDATE_DEVICES devices against its neighbours
  4. judging      reference displacement of the sites to judge (not at an S2 centre, at least
                  LIST_MIN_DEVICES devices, in excess or coarse): sink, shared or unresolved, grid fitness
  5. classes      class of every ping; mix per batch day, WIB hour and panel regime; devices by profile

Outputs under JOGJAPULSE_OUT/quality/:
  s2_distance_histogram.csv    pings and devices by distance to the S2 centre (0-100 m) and regime
  s2_vendor_centres.csv        the empirical centre of each S2 cell (most reported position within 5 m of the
                               computed centre); copied to release/data/ for the other scripts
  offset_hist_fine.csv         pings by east/north offset from the empirical centre, 1 m bins within +-300 m, by regime
  site_levels.csv              occupied sites, pings and mean devices per site, by number of decimals
  site_count_distribution.csv  sites, pings and device-sites by devices-per-site bin and number of decimals
  default_points_forms.csv     pings and devices per numeric form of the coordinates at the sites of the
                               v1.1 default points (listed = the exact pair is in data/default_points.csv)
  threshold_curve.csv          excess sites and their pings at or above each device count; the rule of
                               dataset v1.1 is the row min_devices = 10,000
  sites_100.csv                every site with at least LIST_MIN_DEVICES devices: position, counts, days,
                               distance to the S2 centre, excess
  quality_points.csv           the judged sites: neighbourhood, test, displacement, site_class, zone_ok,
                               grid_ok, short_lived; read by source_data.load_pings when copied to release/data/
  class_mix_daily.csv          pings and devices per batch day (07:00-06:59 WIB) and class
  class_mix_hourly.csv         pings and devices per WIB date, hour and class (province)
  class_by_regime.csv          pings and devices per panel regime and class
  device_profile.csv           devices and pings by the classes a device has (device only, none, mixed)
  runtime.csv                  seconds per step
Printed lines carry the prefix QUAL.
"""
import os
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from panel_calendar import BATCH_START_HOUR, REGIME_LABELS, REGIME_STARTS
from source_data import get_spark, out_path, raw_pings

spark = get_spark("classify_locations")  # local, Connect or active session; time zone checked (source_data.py)

THRESHOLDS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]
BINS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 100000]
S2_HIST_EDGES = [i / 4 for i in range(40)] + list(range(10, 101))  # 0.25 m to 10 m, then 1 m to 100 m
MIN_FORM_DEVICES = 5
timings = []


def step(name, t0):
    timings.append({"step": name, "seconds": round(time.time() - t0, 1)})
    print(f"QUAL step={name} seconds={timings[-1]['seconds']}")
    return time.time()


def save(df, name):
    df.to_csv(out_path("quality", name), index=False)
    print(f"QUAL saved {name} ({len(df)} rows)")


def batch_day():
    return F.when(F.hour("datetime") < BATCH_START_HOUR, F.date_sub(F.to_date("datetime"), 1)).otherwise(F.to_date("datetime"))


def regime(day):
    r = F.lit(REGIME_LABELS[0])
    for start, label in zip(REGIME_STARTS[1:], REGIME_LABELS[1:]):
        r = F.when(day >= F.lit(start).cast("date"), F.lit(label)).otherwise(r)
    return r


t0 = time.time()
no_vendor = pd.DataFrame({"s2_id": pd.Series(dtype="int64"), "v_lat": pd.Series(dtype=float), "v_lon": pd.Series(dtype=float)})
vendor = lq.vendor_centres(lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark, vendor=no_vendor)))
save(vendor, "s2_vendor_centres.csv")
centres = lq.s2_centres(spark, vendor=vendor)
pings = (lq.with_s2(lq.with_site(raw_pings(spark)), centres)
         .withColumn("batch_day", batch_day()).withColumn("regime", regime(F.col("batch_day"))).cache())
n_pings, n_devices = pings.count(), pings.select("maid").distinct().count()
print(f"QUAL pings={n_pings} devices={n_devices} duplicates={lq.duplicate_pings(pings)}")

# ============================================================
# 1. Distance to the centre of the S2 level-12 cell
# ============================================================
d = F.col("s2_dist_m")
edge = F.lit(S2_HIST_EDGES[0])
for e in S2_HIST_EDGES[1:]:
    edge = F.when(d >= e, F.lit(e)).otherwise(edge)
hist = (pings.filter(d < 101).withColumn("from_m", edge).groupBy("regime", "from_m")
        .agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices")).orderBy("regime", "from_m").toPandas())
save(hist, "s2_distance_histogram.csv")
in_halo = pings.filter(d <= lq.S2_HALO_M)
print(f"QUAL s2 halo={lq.S2_HALO_M} m pings={in_halo.count()} devices={in_halo.select('maid').distinct().count()} "
      f"pings_no_cell={pings.filter(d.isNull()).count()} vendor_centres={len(vendor)}")
vc = centres.select("s2_id", "v_lat", "v_lon")
off = (pings.select("s2_id", "regime", "latitude", "longitude").join(F.broadcast(vc), "s2_id")
       .withColumn("e", (F.col("longitude") - F.col("v_lon")) * 111_194.0 * F.cos(F.radians(F.col("v_lat"))))
       .withColumn("n", (F.col("latitude") - F.col("v_lat")) * 111_194.0)
       .filter((F.abs("e") <= 300) & (F.abs("n") <= 300))
       .groupBy("regime", F.floor("e").cast("int").alias("e_m"), F.floor("n").cast("int").alias("n_m"))
       .agg(F.count("*").alias("pings")).orderBy("regime", "e_m", "n_m").toPandas())
save(off, "offset_hist_fine.csv")
t0 = step("lattice", t0)

# ============================================================
# 2. Sites and precision levels
# ============================================================
sites = lq.site_stats(pings).cache()
levels = lq.level_table(sites)
save(levels, "site_levels.csv")
bin_of = F.lit(BINS[0])
for b in BINS[1:]:
    bin_of = F.when(F.col("n_devices") >= b, F.lit(b)).otherwise(bin_of)
dist = (sites.withColumn("bin_from", bin_of).groupBy("decimals", "bin_from")
        .agg(F.count("*").alias("sites"), F.sum("n_pings").alias("pings"), F.sum("n_devices").alias("device_sites"))
        .orderBy("decimals", "bin_from").toPandas())
save(dist, "site_count_distribution.csv")

listed = pd.read_csv("data/default_points.csv")[["latitude", "longitude"]].assign(listed=True)
v11_sites = lq.with_site(spark.createDataFrame(listed[["latitude", "longitude"]])).select(*lq.SITE).distinct()
forms = (pings.join(F.broadcast(v11_sites), lq.SITE, "left_semi")
         .groupBy(*lq.SITE, "latitude", "longitude", "decimals")
         .agg(F.count("*").alias("n_pings"), F.countDistinct("maid").alias("n_devices")).toPandas()
         .merge(listed, on=["latitude", "longitude"], how="left").fillna({"listed": False}))
small = forms["n_devices"] < MIN_FORM_DEVICES
pooled = (forms[small].groupby(lq.SITE, as_index=False)
          .agg(n_pings=("n_pings", "sum"), forms=("n_pings", "size"), listed=("listed", "any"))
          .assign(latitude=None, longitude=None, decimals=None, n_devices=f"<{MIN_FORM_DEVICES} each"))
forms = pd.concat([forms[~small].assign(forms=1), pooled], ignore_index=True).sort_values(lq.SITE + ["n_pings"])
save(forms, "default_points_forms.csv")
t0 = step("sites", t0)

# ============================================================
# 3. Coincidence test of the candidate sites
# ============================================================
candidates = sites.filter(F.col("n_devices") >= lq.MIN_CANDIDATE_DEVICES)
cand = lq.with_s2(candidates.withColumn("latitude", F.col("lat_e5") / lq.SITE_SCALE)
                  .withColumn("longitude", F.col("lon_e5") / lq.SITE_SCALE), centres).drop("latitude", "longitude")
tested = lq.coincidence_test(cand.toPandas().merge(lq.neighbour_counts(sites, candidates), on=lq.SITE), levels)
tested["at_s2_centre"] = tested["s2_dist_m"] <= lq.S2_HALO_M
excess = tested[tested["excess"]]
print(f"QUAL candidates={len(tested)} excess={len(excess)} pings_at_excess_sites={int(excess['n_pings'].sum())} "
      f"excess_at_s2_centres={int(excess['at_s2_centre'].sum())} candidates_at_s2_centres={int(tested['at_s2_centre'].sum())}")
curve = pd.DataFrame([{"min_devices": t,
                       "sites": int((excess["n_devices"] >= t).sum()),
                       "pings": int(excess.loc[excess["n_devices"] >= t, "n_pings"].sum()),
                       "pings_pct": round(excess.loc[excess["n_devices"] >= t, "n_pings"].sum() / n_pings * 100, 2),
                       "sites_at_s2_centres": int(((excess["n_devices"] >= t) & excess["at_s2_centre"]).sum()),
                       "sites_3_to_4_decimals": int(((excess["n_devices"] >= t) & excess["decimals"].between(3, 4)).sum()),
                       "sites_5_decimals": int(((excess["n_devices"] >= t) & (excess["decimals"] == 5)).sum())}
                      for t in THRESHOLDS])
save(curve, "threshold_curve.csv")
cols100 = ["latitude", "longitude", "lat_e5", "lon_e5", "decimals", "n_devices", "n_pings", "n_days", "first_day",
           "last_day", "nb_median", "nb_sum", "excess", "s2_dist_m", "at_s2_centre", "on_cross", "android_grid_m"]
save(tested[tested["n_devices"] >= lq.LIST_MIN_DEVICES].sort_values(["n_devices", "lat_e5", "lon_e5"], ascending=[False, True, True])[cols100], "sites_100.csv")
t0 = step("coincidence", t0)

# ============================================================
# 4. Judging: reference displacement of the sites to judge
# ============================================================
kap = (spark.createDataFrame(pd.read_csv("data/kapanewon_wkt.csv", dtype={"KEC_CODE": str})[["KEC_CODE", "wkt"]])
       .withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt"))
to_judge = lq.sites_to_judge(tested)
schema = "lat_e5 long, lon_e5 long"
to_judge_sdf = spark.createDataFrame(to_judge[lq.SITE]) if len(to_judge) else spark.createDataFrame([], schema)
displaced = lq.reference_displacement(lq.classify_first_pass(pings, to_judge_sdf))
at_sites = lq.by_judged_site(displaced.filter(F.col("quality_class") == "judged")).cache()
per_site = (lq.displacement_summary(at_sites, lq.SITE).toPandas()
            .merge(lq.zone_agreement(at_sites, kap, lq.SITE).toPandas(), on=lq.SITE, how="left"))
judged = lq.judge_sites(to_judge.drop(columns=["at_s2_centre", "on_cross", "android_grid_m"]), per_site)
cols = ["latitude", "longitude", "lat_e5", "lon_e5", "decimals", "n_devices", "n_pings", "n_days", "first_day", "last_day",
        "nb_median", "nb_sum", "expected", "p_value", "excess", "s2_dist_m", "pairs", "pair_devices", "p50_m", "p90_m",
        "share_within_250m", "same_zone_share", "diy_pairs", "diy_pair_devices", "verified", "site_class", "zone_ok",
        "grid_ok", "short_lived"]
save(judged.sort_values(["n_devices", "lat_e5", "lon_e5"], ascending=[False, True, True])[cols], "quality_points.csv")
print("QUAL site classes:", judged.groupby(["site_class", "grid_ok"]).agg(sites=("n_devices", "size"), pings=("n_pings", "sum")).to_dict("index"))
at_sites.unpersist()
t0 = step("judging", t0)

# ============================================================
# 5. Final classes
# ============================================================
flagged = (spark.createDataFrame(judged[lq.SITE + ["site_class"]]) if len(judged)
           else spark.createDataFrame([], schema + ", site_class string"))
final = lq.classify(pings, flagged).select("maid", "datetime", "batch_day", "regime", "quality_class").cache()
mix = (final.groupBy("batch_day", "quality_class").agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"))
       .orderBy("batch_day", "quality_class").toPandas())
save(mix, "class_mix_daily.csv")
hourly = (final.groupBy(F.to_date("datetime").alias("date"), F.hour("datetime").alias("hour"), "quality_class")
          .agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"))
          .orderBy("date", "hour", "quality_class").toPandas())
save(hourly, "class_mix_hourly.csv")
by_regime = (final.groupBy("regime", "quality_class").agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"))
             .orderBy("regime", "quality_class").toPandas())
by_regime["pings_pct"] = (by_regime["pings"] / by_regime.groupby("regime")["pings"].transform("sum") * 100).round(2)
save(by_regime, "class_by_regime.csv")
total = final.groupBy("quality_class").agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices")).toPandas()
print("QUAL classes:", {r.quality_class: (int(r.pings), round(r.pings / n_pings * 100, 2)) for r in total.itertuples()})

per_device = final.groupBy("maid").agg(
    F.count("*").alias("pings"),
    F.sum((F.col("quality_class") == "device").cast("int")).alias("device_pings"),
    *[F.max((F.col("quality_class") == c).cast("int")).alias(f"has_{c}") for c in lq.CLASSES])
profile = (per_device.withColumn("profile", F.when(F.col("device_pings") == F.col("pings"), F.lit("device only"))
                                 .when(F.col("device_pings") == 0, F.lit("no device pings")).otherwise(F.lit("mixed")))
           .groupBy("profile", *[f"has_{c}" for c in lq.CLASSES if c != "device"])
           .agg(F.count("*").alias("devices"), F.sum("pings").alias("pings")).toPandas())
profile = profile.sort_values(["devices"] + [c for c in profile.columns if c != "devices"], ascending=[False] + [True] * (len(profile.columns) - 1))
profile = profile[profile["devices"] >= 5]
save(profile, "device_profile.csv")
t0 = step("classes", t0)

save(pd.DataFrame(timings), "runtime.csv")
final.unpersist()
pings.unpersist()
sites.unpersist()
