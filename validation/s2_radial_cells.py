"""Radial profile of the unflagged pings per S2 level-12 cell (aggregates for the robustness of the excess estimate).

Counts the unflagged pings of each of the 527 cells whose computed centre lies in DIY (release/data/s2_cells_diy.csv)
in 10 m rings around the computed centre out to 1.5 km, by WIB-date period (location_quality.SIGNATURE_PERIODS).
Used only to check whether the excess near the centres holds across cells (validation/contribution_numbers.py);
not published, since a cell-ring can hold few pings.

Writes JOGJAPULSE_OUT/quality/s2_radial_cells.csv: s2_id, period, ring_from_m, pings. Prefix of printed lines: RADC.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, out_path, raw_pings

spark = get_spark("s2_radial_cells")
RING_M, MAX_M = 10, 1500
qp = pd.read_csv(QUALITY_POINTS_CSV)
diy = spark.createDataFrame(pd.read_csv("../release/data/s2_cells_diy.csv"))
prof = (lq.classify(lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark)), spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
        .filter((F.col("quality_class") == "device") & (F.col("s2_dist_m") < MAX_M))
        .join(F.broadcast(diy), "s2_id")
        .withColumn("period", lq.signature_period())
        .withColumn("ring_from_m", (F.floor(F.col("s2_dist_m") / RING_M) * RING_M).cast("int"))
        .groupBy("s2_id", "period", "ring_from_m").agg(F.count("*").alias("pings"))
        .orderBy("s2_id", "period", "ring_from_m").toPandas())
prof.to_csv(out_path("quality", "s2_radial_cells.csv"), index=False)
print(f"RADC rows={len(prof)} cells={prof['s2_id'].nunique()} pings={int(prof['pings'].sum())}")
