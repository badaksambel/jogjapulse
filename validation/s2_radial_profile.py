"""Radial profile of the source pings around the S2 level-12 cell centres (aggregates only).

Counts pings by their distance to the centre of the S2 level-12 cell that contains them, in RING_M rings
out to MAX_M, overall, per location-quality class and per panel regime. Divided by the share of a cell's
area in each ring (ring_area_share in release/quality_flags.py), the profile shows how far
the excess of positions around the centres reaches: a flat ratio means positions unrelated to the centre.

Uses the judged sites of JOGJAPULSE_QUALITY_POINTS (default release/data/quality_points.csv) for the
classes. Writes JOGJAPULSE_OUT/quality/s2_radial_profile.csv; printed lines carry the prefix RADIAL.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from panel_calendar import BATCH_START_HOUR, REGIME_LABELS, REGIME_STARTS
from source_data import QUALITY_POINTS_CSV, get_spark, out_path, raw_pings

spark = get_spark("s2_radial_profile")
RING_M = 10
MAX_M = 2000

qp = pd.read_csv(QUALITY_POINTS_CSV)
pings = lq.classify(lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark)), spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
day = F.when(F.hour("datetime") < BATCH_START_HOUR, F.date_sub(F.to_date("datetime"), 1)).otherwise(F.to_date("datetime"))
regime = F.lit(REGIME_LABELS[0])
for start, label in zip(REGIME_STARTS[1:], REGIME_LABELS[1:]):
    regime = F.when(day >= F.lit(start).cast("date"), F.lit(label)).otherwise(regime)
prof = (pings.filter(F.col("s2_dist_m") < MAX_M)
        .withColumn("ring_from_m", (F.floor(F.col("s2_dist_m") / RING_M) * RING_M).cast("int"))
        .withColumn("regime", regime if os.environ.get("JOGJAPULSE_PERIODS", "regimes") == "regimes" else lq.signature_period())
        .groupBy("regime", "quality_class", "ring_from_m").agg(F.count("*").alias("pings"))
        .orderBy("regime", "quality_class", "ring_from_m").toPandas())
prof.to_csv(out_path("quality", "s2_radial_profile.csv"), index=False)
tot = prof.groupby("ring_from_m")["pings"].sum()
print("RADIAL pings by ring (all classes):", {int(k): int(v) for k, v in tot.loc[:300].items()})
