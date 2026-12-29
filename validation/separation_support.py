"""Support behind the separation statistics of Table 2 (aggregates only, not published as such).

For the pairs at most 1 minute apart with both positions inside DIY (as in displacement_profile.py), per
reference rule (JOGJAPULSE_REF_VARIANTS, default ref_strict), period (location_quality.SIGNATURE_PERIODS and
"all") and measure (class, or device_baseline):
  - the number of pairs and of distinct devices, overall and by area of the ping (city, kabupaten), so that a
    statistic can be required to rest on a minimum number of devices;
  - the number of pairs whose two positions fall in the same cell of the published 500 m UTM grid (EPSG:32749,
    cells of 500 m from the origin, as in tier1_presence.py), the agreement in the grid the data users receive,
    and in the same S2 level-12 cell;
and, per reference rule, period, measure and time between the two positions (<=10 s, 10-30 s, 30-60 s), the
pairs per distance bin, to show how much of a separation is movement within the minute.

Outputs under JOGJAPULSE_OUT/quality/:
  separation_support.csv        reference, period, measure, area (all, city, kabupaten), pairs, devices,
                                same_utm_cell_pairs, same_s2_cell_pairs
  separation_gap_histogram.csv  reference, period, measure, gap_s_band, from_m, pairs
Printed lines carry the prefix SUPP.
"""
import os
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, out_path, raw_pings

spark = get_spark("separation_support")
CITY_CODE = "34.71"  # Kota Yogyakarta
CELL_M = 500
t0 = time.time()

kap_pd = pd.read_csv("../release/data/kapanewon_wkt.csv", dtype={"KAB_CODE": str, "KEC_CODE": str})
city_codes = kap_pd.loc[kap_pd["KAB_CODE"] == CITY_CODE, "KEC_CODE"].tolist()
kap = spark.createDataFrame(kap_pd[["KEC_CODE", "wkt"]]).withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt")
qp = pd.read_csv(QUALITY_POINTS_CSV)
flagged = spark.createDataFrame(qp[lq.SITE + ["site_class"]])

REFS = [r for r in os.environ.get("JOGJAPULSE_REF_VARIANTS", "ref_strict").split(",") if r]
classified = lq.with_device_group(lq.classify(lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark)), flagged))
classified = (classified.withColumn("period", lq.signature_period())
              .select("maid", "grp", "timestamp", "period", "latitude", "longitude", "quality_class", *REFS).cache())
print(f"SUPP pings={classified.count()} references={REFS}")

cols = ["maid", "period", "measure", "latitude", "longitude", "ref_latitude", "ref_longitude", "ref_gap_s", "displacement_m"]
parts = []
for ref in REFS:
    subjects = lq.reference_displacement(classified, ref_col=ref).withColumn("measure", F.col("quality_class"))
    baseline = lq.baseline_displacement(classified, ref_col=ref).withColumn("measure", F.lit("device_baseline"))
    parts.append(subjects.select(*cols).unionByName(baseline.select(*cols)).withColumn("reference", F.lit(ref)))
measured = parts[0]
for p in parts[1:]:
    measured = measured.unionByName(p)

pairs = lq.with_gap_band(measured.filter(F.col("displacement_m").isNotNull())).filter(F.col("gap_band") == "<=1 min")
pairs = lq.with_zones(pairs, kap)  # both positions inside DIY (inner joins)
utm = lambda lon, lat: F.expr(f"ST_Transform(ST_Point({lon}, {lat}), 'EPSG:4326', 'EPSG:32749')")  # noqa: E731
pairs = (pairs.withColumn("u1", utm("longitude", "latitude")).withColumn("u2", utm("ref_longitude", "ref_latitude"))
         .withColumn("same_utm_cell", (F.floor(F.expr("ST_X(u1)") / CELL_M) == F.floor(F.expr("ST_X(u2)") / CELL_M))
                     & (F.floor(F.expr("ST_Y(u1)") / CELL_M) == F.floor(F.expr("ST_Y(u2)") / CELL_M)))
         .withColumn("area", F.when(F.col("zone_ping").isin(*city_codes), F.lit("city")).otherwise(F.lit("kabupaten")))
         .withColumn("same_s2_cell", F.expr(f"ST_S2CellIDs(ST_Point(longitude, latitude), {lq.S2_LEVEL})")[0]
                     == F.expr(f"ST_S2CellIDs(ST_Point(ref_longitude, ref_latitude), {lq.S2_LEVEL})")[0])
         .drop("u1", "u2"))
pairs = pairs.unionByName(pairs.withColumn("period", F.lit("all"))).cache()

support = []
for by_area in (False, True):
    keys = ["reference", "period", "measure"] + (["area"] if by_area else [])
    s = (pairs.groupBy(*keys).agg(F.count("*").alias("pairs"), F.countDistinct("maid").alias("devices"),
                                  F.sum(F.col("same_utm_cell").cast("int")).alias("same_utm_cell_pairs"),
                                  F.sum(F.col("same_s2_cell").cast("int")).alias("same_s2_cell_pairs")).toPandas())
    if not by_area:
        s["area"] = "all"
    support.append(s)
support = pd.concat(support)[["reference", "period", "measure", "area", "pairs", "devices", "same_utm_cell_pairs",
                               "same_s2_cell_pairs"]]
support = support.sort_values(["reference", "period", "measure", "area"])
support.to_csv(out_path("quality", "separation_support.csv"), index=False)
for r in support[support["area"] == "all"].itertuples():
    print(f"SUPP {r.reference} {r.period} {r.measure}: pairs {r.pairs} devices {r.devices} "
          f"same UTM cell {r.same_utm_cell_pairs / r.pairs * 100:.1f}%")

gap = F.col("ref_gap_s")
band = F.when(gap <= 10, F.lit("<=10 s")).when(gap <= 30, F.lit("10-30 s")).otherwise(F.lit("30-60 s"))
gh = (pairs.withColumn("gap_s_band", band).withColumn("from_m", lq.distance_bin())
      .groupBy("reference", "period", "measure", "gap_s_band", "from_m").agg(F.count("*").alias("pairs"))
      .orderBy("reference", "period", "measure", "gap_s_band", "from_m").toPandas())
gh.to_csv(out_path("quality", "separation_gap_histogram.csv"), index=False)
print(f"SUPP gap histogram rows={len(gh)} seconds={time.time() - t0:.0f}")
pairs.unpersist()
classified.unpersist()
