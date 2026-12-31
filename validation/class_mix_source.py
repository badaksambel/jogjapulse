"""Hourly class mix of all source pings and of the retained pings, from the judged sites of data/quality_points.csv.

The same tables as step 5 of release/classify_locations.py (class_mix_hourly.csv) and the end of
validation/home_transitions.py (class_mix_hourly_retained.csv), without judging the sites again: the classes
follow the site_class column of data/quality_points.csv (sink, shared or unresolved).

Outputs under JOGJAPULSE_OUT/quality/: class_mix_hourly.csv and class_mix_hourly_retained.csv (WIB date, hour,
quality_class, pings, devices). Printed lines carry the prefix MIXS.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, load_pings, out_path, raw_pings

spark = get_spark("class_mix_source")
qp = pd.read_csv(QUALITY_POINTS_CSV)
flagged = spark.createDataFrame(qp[lq.SITE + ["site_class"]])
centres = lq.s2_centres(spark)
for name, pings in (("class_mix_hourly.csv", raw_pings(spark)), ("class_mix_hourly_retained.csv", load_pings(spark, "v1.1"))):
    cls = lq.classify(lq.with_s2(lq.with_site(pings), centres), flagged)
    mix = (cls.withColumn("date", F.to_date("datetime")).withColumn("hour", F.hour("datetime"))
           .groupBy("date", "hour", "quality_class").agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"))
           .orderBy("date", "hour", "quality_class").toPandas())
    mix.to_csv(out_path("quality", name), index=False)
    share = mix.groupby("quality_class")["pings"].sum() / mix["pings"].sum() * 100
    print(f"MIXS {name}: " + ", ".join(f"{k} {v:.2f}" for k, v in share.items()))
