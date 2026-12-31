"""Measured uncertainty of each location-quality class, read against the movement of the devices.

For every ping that is not of class device, the distance to the same device's nearest-in-time
device-specific position (location_quality.reference_displacement); for every device ping, the same
distance to the device's previous or next device ping (the movement baseline). Both are split by the
time between the two pings (up to 1 minute, 1-5 minutes, 5-30 minutes), so that the excess of a class
over the baseline at short gaps is its positional uncertainty and not the movement of the device.

Uses the judged sites of classify_locations.py (JOGJAPULSE_QUALITY_POINTS, default
release/data/quality_points.csv) and the S2 cells of release/data/s2_level12_centres.csv.
Only pairs with both positions inside DIY are counted (the products cover DIY only).

Outputs under JOGJAPULSE_OUT/quality/ (aggregates only):
  displacement_histogram.csv  pairs per reference rule (JOGJAPULSE_REF_VARIANTS, default ref_ok), period
                              (location_quality.SIGNATURE_PERIODS), measure (class, or device_baseline), gap band, device group
                              (10 groups by a hash of the device id), area of the ping (Kota Yogyakarta or
                              the four kabupaten), same kapanewon (yes/no) and distance bin (lower edge, m)
  displacement_coverage.csv   per reference rule and measure: pings, devices, pings and devices with a pair within 30 minutes
Printed lines carry the prefix DISP.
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

spark = get_spark("displacement_profile")
CITY_CODE = "34.71"  # Kota Yogyakarta
t0 = time.time()

kap_pd = pd.read_csv("../release/data/kapanewon_wkt.csv", dtype={"KAB_CODE": str, "KEC_CODE": str})
city_codes = kap_pd.loc[kap_pd["KAB_CODE"] == CITY_CODE, "KEC_CODE"].tolist()
print(f"DISP city kapanewon (kemantren): {len(city_codes)}")
kap = spark.createDataFrame(kap_pd[["KEC_CODE", "wkt"]]).withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt")
qp = pd.read_csv(QUALITY_POINTS_CSV)
flagged = spark.createDataFrame(qp[lq.SITE + ["site_class"]])

classified = lq.with_device_group(lq.classify(lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark)), flagged))
REFS = [r for r in os.environ.get("JOGJAPULSE_REF_VARIANTS", "ref_ok").split(",") if r]  # ref_ok, ref_strict, ref_far
classified = (classified.withColumn("period", lq.signature_period())
              .select("maid", "grp", "timestamp", "period", "latitude", "longitude", "quality_class", *REFS).cache())
print(f"DISP pings={classified.count()} references={REFS}")

cols = ["maid", "grp", "period", "measure", "latitude", "longitude", "ref_latitude", "ref_longitude", "ref_gap_s", "displacement_m"]
parts = []
for ref in REFS:
    subjects = lq.reference_displacement(classified, ref_col=ref).withColumn("measure", F.col("quality_class"))
    baseline = lq.baseline_displacement(classified, ref_col=ref).withColumn("measure", F.lit("device_baseline"))
    parts.append(subjects.select(*cols).unionByName(baseline.select(*cols)).withColumn("reference", F.lit(ref)))
measured = parts[0]
for p in parts[1:]:
    measured = measured.unionByName(p)
measured = measured.cache()

coverage = (measured.groupBy("reference", "measure")
            .agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"),
                 F.count("displacement_m").alias("pings_with_pair"),
                 F.countDistinct(F.when(F.col("displacement_m").isNotNull(), F.col("maid"))).alias("devices_with_pair"))
            .toPandas())
coverage["pair_share_pct"] = (coverage["pings_with_pair"] / coverage["pings"] * 100).round(2)
coverage.to_csv(out_path("quality", "displacement_coverage.csv"), index=False)
for r in coverage.itertuples():
    print(f"DISP coverage {r.reference} {r.measure}: pings {r.pings} with pair {r.pings_with_pair} ({r.pair_share_pct}%), devices {r.devices} with pair {r.devices_with_pair}")

pairs = lq.with_gap_band(measured.filter(F.col("displacement_m").isNotNull()))
pairs = lq.with_zones(pairs, kap)
hist = (pairs.withColumn("area", F.when(F.col("zone_ping").isin(*city_codes), F.lit("city")).otherwise(F.lit("kabupaten")))
        .withColumn("same_zone", (F.col("zone_ping") == F.col("zone_ref")))
        .withColumn("from_m", lq.distance_bin())
        .groupBy("reference", "period", "measure", "gap_band", "grp", "area", "same_zone", "from_m").agg(F.count("*").alias("pairs"))
        .orderBy("reference", "period", "measure", "gap_band", "grp", "area", "same_zone", "from_m").toPandas())
hist.to_csv(out_path("quality", "displacement_histogram.csv"), index=False)  # written before the helper columns
hist["near"] = hist["pairs"].where(hist["from_m"] < lq.GRID_MAX_P50_M, 0)
hist["same"] = hist["pairs"].where(hist["same_zone"], 0)
summary = hist.groupby(["reference", "measure", "gap_band"])[["pairs", "near", "same"]].sum()
for (ref, m, b), r in summary.iterrows():
    print(f"DISP {ref} {m} {b}: pairs {int(r.pairs)} same kapanewon {r.same / r.pairs * 100:.1f}% within 250 m {r.near / r.pairs * 100:.1f}%")
print(f"DISP seconds={time.time() - t0:.0f}")
measured.unpersist()
classified.unpersist()
