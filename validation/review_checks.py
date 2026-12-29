"""Checks asked for in review: support and stability of the site classes, S2-cell agreement of the separation
pairs, devices behind the bins of Figure 7c, and the pre-dawn share on a fixed panel (aggregates only).

Steps:
  1. sites       for the 1,587 judged sites (data/quality_points.csv), the reference pairs under five reference
                 rules and five time windows: pairs, distinct devices among them, pairs and devices with both
                 positions inside DIY, median distance and same-kapanewon share; the class each variant gives is
                 computed locally (location_quality.judge_sites). Reference rules: ref_ok (the rule used),
                 ref_strict (also more than 5 m from the cross lines and 10 m from an Android-grid node),
                 ref_far (also more than 1 km from the S2 centre), ref_nosmall (ref_ok, not within 5 lattice
                 steps of a site in excess with 10-99 devices), ref_strictest (ref_far and ref_nosmall).
  2. s2cell      for the pairs of Table 2 (ref_strict, at most 1 minute, both positions inside DIY): the pairs
                 whose reference lies in the same S2 level-12 cell as the ping, by period and class.
  3. fig7c       for the bins of Figure 7c (3 m, +-240 m around the empirical centres, first panel regime): pings
                 and whether at least five distinct devices are behind the bin.
  4. panel       kapanewon-hour presence (device-hours) per WIB date and hour on the v1.1 input, for all
                 devices and for devices present on at least 1 or at least 10 days both before and during
                 Ramadan (unsuppressed counts of many devices; the pre-dawn share is computed locally).

Outputs under JOGJAPULSE_OUT/quality/: review_site_support.csv, review_s2_same_cell.csv, review_fig7c_bins.csv,
review_predawn_panel.csv. Printed lines carry the prefix RVW.
"""
import os
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F

import location_quality as lq
from panel_calendar import BATCH_START_HOUR, REGIME_STARTS
from source_data import QUALITY_POINTS_CSV, get_spark, load_pings, out_path, raw_pings

spark = get_spark("review_checks")
t0 = time.time()
REFS = ["ref_ok", "ref_strict", "ref_far", "ref_nosmall", "ref_strictest"]
STEPS = os.environ.get("JOGJAPULSE_RVW_STEPS", "sites,s2cell,fig7c,panel").split(",")  # steps to run
WINDOWS_S = [60, 300, 600, 1800, 3600]
MAX_GAP_S = max(WINDOWS_S)


def step(name):
    global t0
    print(f"RVW step={name} seconds={time.time() - t0:.0f}")
    t0 = time.time()


kap_pd = pd.read_csv("../release/data/kapanewon_wkt.csv", dtype={"KAB_CODE": str, "KEC_CODE": str})
kap = spark.createDataFrame(kap_pd[["KEC_CODE", "wkt"]]).withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt")
qp = pd.read_csv(QUALITY_POINTS_CSV)
centres = lq.s2_centres(spark)
base = lq.with_s2(lq.with_site(raw_pings(spark)), centres).cache()
print(f"RVW pings={base.count()} judged sites={len(qp)}")

# ============================================================
# 1. Support and stability of the site classes
# ============================================================
if "sites" in STEPS:
    sites = lq.site_stats(base)
    levels = lq.level_table(sites)
    candidates = sites.filter(F.col("n_devices") >= lq.MIN_CANDIDATE_DEVICES)
    cand = lq.with_s2(candidates.withColumn("latitude", F.col("lat_e5") / lq.SITE_SCALE)
                      .withColumn("longitude", F.col("lon_e5") / lq.SITE_SCALE), centres).drop("latitude", "longitude")
    tested = lq.coincidence_test(cand.toPandas().merge(lq.neighbour_counts(sites, candidates), on=lq.SITE), levels)
    small = tested[tested["excess"] & (tested["n_devices"] < lq.LIST_MIN_DEVICES)][lq.SITE]
    print(f"RVW small excess sites={len(small)}")
    near_small = (lq.expand_sites(spark.createDataFrame(small).withColumn("site_class", F.lit("small")), lq.SITE_REF_HALO)
                  .select(*lq.SITE, F.lit(True).alias("near_small")))

    first = (lq.classify_first_pass(base, spark.createDataFrame(qp[lq.SITE]))
             .join(near_small, lq.SITE, "left").fillna({"near_small": False})
             .withColumn("ref_nosmall", F.col("ref_ok") & ~F.col("near_small"))
             .withColumn("ref_strictest", F.col("ref_far") & ~F.col("near_small")))
    t = F.col("timestamp").cast("double")
    w = Window.partitionBy("maid").orderBy(t, F.col("latitude"), F.col("longitude"))
    df = first.select("maid", "timestamp", "latitude", "longitude", "quality_class", *lq.JUDGED, *REFS)
    for r in REFS:  # one sort for all reference rules: nearest earlier and later reference of each kind
        ref = F.when(F.col(r), F.struct(t.alias("t"), F.col("latitude").alias("lat"), F.col("longitude").alias("lon")))
        df = (df.withColumn(f"p_{r}", F.last(ref, ignorenulls=True).over(w.rowsBetween(Window.unboundedPreceding, -1)))
                .withColumn(f"n_{r}", F.first(ref, ignorenulls=True).over(w.rowsBetween(1, Window.unboundedFollowing))))
    df = df.filter(F.col("quality_class") == "judged")
    long = None
    for r in REFS:
        p, n = F.col(f"p_{r}"), F.col(f"n_{r}")
        use_prev = n.isNull() | (p.isNotNull() & ((t - p["t"]) <= (n["t"] - t)))
        chosen = F.when(use_prev, p).otherwise(n)
        part = (df.select("maid", F.col(lq.JUDGED[0]).alias("lat_e5"), F.col(lq.JUDGED[1]).alias("lon_e5"), "latitude",
                          "longitude", t.alias("ts"), chosen.alias("ref"))
                  .withColumn("ref_gap_s", F.abs(F.col("ts") - F.col("ref.t")))
                  .filter(F.col("ref_gap_s") <= MAX_GAP_S)
                  .select("maid", "lat_e5", "lon_e5", "latitude", "longitude", "ref_gap_s",
                          F.col("ref.lat").alias("ref_latitude"), F.col("ref.lon").alias("ref_longitude"))
                  .withColumn("displacement_m", lq._distance_m(F.col("latitude"), F.col("longitude"),
                                                               F.col("ref_latitude"), F.col("ref_longitude")))
                  .withColumn("reference", F.lit(r)))
        long = part if long is None else long.unionByName(part)
    long = long.cache()
    print(f"RVW site pairs within {MAX_GAP_S} s: {long.count()}")
    diy = lq.with_zones(long, kap).withColumn("same", (F.col("zone_ping") == F.col("zone_ref")).cast("double"))
    out = []
    for wsec in WINDOWS_S:
        inw = F.col("ref_gap_s") <= wsec
        a = (long.filter(inw).groupBy("reference", *lq.SITE)
             .agg(F.count("*").alias("pairs"), F.countDistinct("maid").alias("pair_devices"),
                  F.expr("percentile(displacement_m, 0.5)").alias("p50_m")))
        b = (diy.filter(inw).groupBy("reference", *lq.SITE)
             .agg(F.count("*").alias("diy_pairs"), F.countDistinct("maid").alias("diy_pair_devices"),
                  F.mean("same").alias("same_zone_share")))
        out.append(a.join(b, ["reference", *lq.SITE], "left").withColumn("window_s", F.lit(wsec)).toPandas())
    res = pd.concat(out, ignore_index=True)
    res.to_csv(out_path("quality", "review_site_support.csv"), index=False)
    for (r, wsec), g in res.groupby(["reference", "window_s"]):
        j = lq.judge_sites(qp[lq.SITE + ["decimals", "n_devices", "n_pings"]], g.drop(columns=["reference", "window_s"]))
        sink_dev = g.merge(j[j.site_class == "sink"][lq.SITE]).pair_devices
        print(f"RVW {r} {wsec}s: sinks={int((j.site_class == 'sink').sum())} verified={int(j.verified.sum())} "
              f"min_pair_devices_of_sinks={sink_dev.min() if len(sink_dev) else None}")
    long.unpersist()
    step("sites")

# ============================================================
# 2. S2-cell agreement of the separation pairs of Table 2
# ============================================================
if "s2cell" in STEPS:
    classified = (lq.classify(base, spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
                  .withColumn("period", lq.signature_period()))
    cols = ["maid", "period", "measure", "s2_id", "latitude", "longitude", "ref_latitude", "ref_longitude", "ref_gap_s",
            "displacement_m"]
    subj = lq.reference_displacement(classified, ref_col="ref_strict").withColumn("measure", F.col("quality_class"))
    basel = lq.baseline_displacement(classified, ref_col="ref_strict").withColumn("measure", F.lit("device_baseline"))
    pairs = (subj.select(*cols).unionByName(basel.select(*cols))
             .filter(F.col("displacement_m").isNotNull() & (F.col("ref_gap_s") <= 60)))
    pairs = lq.with_zones(pairs, kap)
    pairs = pairs.withColumn("ref_s2", F.expr(f"ST_S2CellIDs(ST_Point(ref_longitude, ref_latitude), {lq.S2_LEVEL})")[0])
    pairs = pairs.unionByName(pairs.withColumn("period", F.lit("all")))
    s2c = (pairs.groupBy("period", "measure")
           .agg(F.count("*").alias("pairs"), F.countDistinct("maid").alias("devices"),
                F.sum((F.col("s2_id") == F.col("ref_s2")).cast("int")).alias("same_s2_cell_pairs"))
           .orderBy("period", "measure").toPandas())
    s2c.to_csv(out_path("quality", "review_s2_same_cell.csv"), index=False)
    for r in s2c[s2c["period"] == "all"].itertuples():
        print(f"RVW s2 same cell {r.measure}: {r.same_s2_cell_pairs} of {r.pairs} ({r.same_s2_cell_pairs / r.pairs * 100:.1f}%)")
    step("s2cell")

# ============================================================
# 3. Devices behind the bins of Figure 7c
# ============================================================
if "fig7c" in STEPS:
    bday = F.when(F.hour("datetime") < BATCH_START_HOUR, F.date_sub(F.to_date("datetime"), 1)).otherwise(F.to_date("datetime"))
    # the first panel regime as in classify_locations.py: every batch day before 1 January, including that of 30 November
    # (00:00-06:59 WIB on 1 December, the start of the data)
    first_regime = bday < F.lit(REGIME_STARTS[1]).cast("date")
    vc = centres.select("s2_id", "v_lat", "v_lon")
    off = (base.filter(first_regime).select("maid", "s2_id", "latitude", "longitude").join(F.broadcast(vc), "s2_id")
           .withColumn("e_m", F.floor((F.col("longitude") - F.col("v_lon")) * 111_194.0 * F.cos(F.radians(F.col("v_lat")))))
           .withColumn("n_m", F.floor((F.col("latitude") - F.col("v_lat")) * 111_194.0))
           .filter((F.col("e_m") >= -240) & (F.col("e_m") < 240) & (F.col("n_m") >= -240) & (F.col("n_m") < 240))
           .withColumn("row", F.floor((F.col("n_m") + 240) / 3).cast("int"))
           .withColumn("col", F.floor((F.col("e_m") + 240) / 3).cast("int")))
    bins = (off.groupBy("row", "col").agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"))
            .withColumn("devices_ge5", F.col("devices") >= 5).drop("devices").orderBy("row", "col").toPandas())
    bins.to_csv(out_path("quality", "review_fig7c_bins.csv"), index=False)
    print(f"RVW fig7c bins={len(bins)} with >=25 pings={int((bins.pings >= 25).sum())} "
          f"of which fewer than 5 devices={int(((bins.pings >= 25) & ~bins.devices_ge5).sum())}")
    step("fig7c")

# ============================================================
# 4. Pre-dawn share on a fixed panel
# ============================================================
if "panel" in STEPS:
    BEFORE = ("2022-03-05", "2022-04-01")   # mornings (as validation/behaviour_checks.py)
    RAMADAN = ("2022-04-03", "2022-04-30")
    v11 = load_pings(spark, "v1.1").select("maid", "datetime", "latitude", "longitude")
    v11 = (v11.join(F.broadcast(kap.select("KEC_CODE", "geom")), F.expr("ST_Contains(geom, ST_Point(longitude, latitude))"))
           .select("maid", "KEC_CODE", F.to_date("datetime").alias("date"), F.hour("datetime").alias("hour")).distinct())
    bd = F.when(F.col("hour") < BATCH_START_HOUR, F.date_sub("date", 1)).otherwise(F.col("date"))
    morning = F.date_add(bd, 1)
    days = (v11.withColumn("morning", morning).select("maid", "morning").distinct()
            .groupBy("maid").agg(F.sum(F.col("morning").between(*BEFORE).cast("int")).alias("d_before"),
                                 F.sum(F.col("morning").between(*RAMADAN).cast("int")).alias("d_ramadan")))
    v11 = v11.join(days, "maid")
    ph = (v11.groupBy("date", "hour")
          .agg(F.count("*").alias("device_hours_all"),
               F.sum(((F.col("d_before") >= 1) & (F.col("d_ramadan") >= 1)).cast("int")).alias("device_hours_panel1"),
               F.sum(((F.col("d_before") >= 10) & (F.col("d_ramadan") >= 10)).cast("int")).alias("device_hours_panel10"))
          .orderBy("date", "hour").toPandas())
    ph.to_csv(out_path("quality", "review_predawn_panel.csv"), index=False)
    npanel = days.agg(F.sum(((F.col("d_before") >= 1) & (F.col("d_ramadan") >= 1)).cast("int")).alias("p1"),
                      F.sum(((F.col("d_before") >= 10) & (F.col("d_ramadan") >= 10)).cast("int")).alias("p10")).collect()[0]
    print(f"RVW panel devices: >=1 day in both windows {npanel.p1}, >=10 days {npanel.p10}")
    step("panel")
base.unpersist()
