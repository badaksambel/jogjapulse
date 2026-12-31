"""Pings at the sites that are in excess but have only 10-99 devices (not judged), by period and class (aggregates).

Repeats the coincidence test of classify_locations.py (location_quality.site_stats, neighbour_counts,
coincidence_test) for every site with at least MIN_CANDIDATE_DEVICES devices, keeps the sites in excess with fewer
than 100 devices, and counts the source pings at their site keys by WIB-date period (SIGNATURE_PERIODS) and
signature class, so that the share of unflagged pings at such sites can be given.

Writes JOGJAPULSE_OUT/quality/excess_small_sites.csv: period, quality_class, pings, pings_at_small_excess_sites.
Printed lines carry the prefix EXS.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, out_path, raw_pings

spark = get_spark("excess_small_sites")
centres = lq.s2_centres(spark)
pings = lq.with_s2(lq.with_site(raw_pings(spark)), centres)
sites = lq.site_stats(pings).cache()
levels = lq.level_table(sites)
candidates = sites.filter(F.col("n_devices") >= lq.MIN_CANDIDATE_DEVICES)
cand = lq.with_s2(candidates.withColumn("latitude", F.col("lat_e5") / lq.SITE_SCALE)
                  .withColumn("longitude", F.col("lon_e5") / lq.SITE_SCALE), centres).drop("latitude", "longitude")
tested = lq.coincidence_test(cand.toPandas().merge(lq.neighbour_counts(sites, candidates), on=lq.SITE), levels)
small = tested[tested["excess"] & (tested["n_devices"] < 100)][lq.SITE]
print(f"EXS small excess sites={len(small)}")
qp = pd.read_csv(QUALITY_POINTS_CSV)
cls = (lq.classify(pings, spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
       .withColumn("period", lq.signature_period())
       .join(F.broadcast(spark.createDataFrame(small).withColumn("small_excess", F.lit(1))), lq.SITE, "left"))
out = (cls.groupBy("period", "quality_class")
       .agg(F.count("*").alias("pings"), F.sum(F.coalesce(F.col("small_excess"), F.lit(0))).alias("pings_at_small_excess_sites"))
       .orderBy("period", "quality_class").toPandas())
out.to_csv(out_path("quality", "excess_small_sites.csv"), index=False)
for r in out[out["quality_class"] == "device"].itertuples():
    print(f"EXS {r.period} unflagged: {r.pings_at_small_excess_sites} of {r.pings}")
