"""Device-weighted statistics of the judged sites (aggregates only): does one device decide a site's class?

For the reference pairs of the rule used (ref_ok, at most 30 minutes; location_quality.reference_displacement on the
first-pass classes), per judged site:
  devices             distinct devices with a pair
  max_device_share    largest share of the site's pairs from one device
  dw_median_m         median over devices of each device's median pair distance
  dw_diy_devices      devices with a pair inside DIY
  dw_zone_share       mean over those devices of each device's share of DIY pairs in the site's kapanewon
The class with these device-weighted statistics is computed locally (contribution_numbers.py).

Writes JOGJAPULSE_OUT/quality/site_device_weights.csv. Printed lines carry the prefix DEVW.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, out_path, raw_pings

spark = get_spark("site_device_weights")
kap_pd = pd.read_csv("../release/data/kapanewon_wkt.csv", dtype={"KEC_CODE": str})
kap = spark.createDataFrame(kap_pd[["KEC_CODE", "wkt"]]).withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt")
qp = pd.read_csv(QUALITY_POINTS_CSV)
base = lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark))
first = lq.classify_first_pass(base, spark.createDataFrame(qp[lq.SITE]))
d = lq.reference_displacement(first, subjects=F.col("quality_class") == "judged", ref_col="ref_ok")
pairs = lq.by_judged_site(d).filter(F.col("displacement_m").isNotNull()).select(
    "maid", *lq.SITE, "latitude", "longitude", "ref_latitude", "ref_longitude", "displacement_m").cache()
per_dev = (pairs.groupBy(*lq.SITE, "maid")
           .agg(F.count("*").alias("n"), F.expr("percentile(displacement_m, 0.5)").alias("dev_median_m")))
site_n = pairs.groupBy(*lq.SITE).agg(F.count("*").alias("pairs"))
a = (per_dev.join(site_n, lq.SITE)
     .groupBy(*lq.SITE).agg(F.count("*").alias("devices"), F.max(F.col("n") / F.col("pairs")).alias("max_device_share"),
                            F.expr("percentile(dev_median_m, 0.5)").alias("dw_median_m")))
z = (lq.with_zones(pairs, kap).withColumn("same", (F.col("zone_ping") == F.col("zone_ref")).cast("double"))
     .groupBy(*lq.SITE, "maid").agg(F.mean("same").alias("dev_zone_share"))
     .groupBy(*lq.SITE).agg(F.count("*").alias("dw_diy_devices"), F.mean("dev_zone_share").alias("dw_zone_share")))
out = a.join(z, lq.SITE, "left").toPandas()
out.to_csv(out_path("quality", "site_device_weights.csv"), index=False)
print(f"DEVW sites={len(out)} max_device_share median={out['max_device_share'].median():.3f}")
pairs.unpersist()
