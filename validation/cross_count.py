"""Pings that share exactly one coordinate with the empirical centre of their S2 level-12 cell (aggregates only).

A ping is on the cross of its cell when it is more than MIN_R_M from the empirical centre and its latitude or
its longitude equals the centre's to within 1e-5 degrees. The same count for placebo centres (the empirical
centre shifted by fixed fractions of the lattice step) gives the chance level. The empirical
centre is the most reported site within 5 m of the computed centre.
Writes JOGJAPULSE_OUT/quality/cross_count.csv (regime x centre x arm: pings, devices). With
JOGJAPULSE_PERIODS=signature the periods are the four WIB-date periods of Table 2 (cross_count_signature.csv).
Printed lines carry the prefix CROSS.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

from pyspark.sql import Window
from pyspark.sql import functions as F

import location_quality as lq
from panel_calendar import BATCH_START_HOUR, REGIME_LABELS, REGIME_STARTS
from source_data import get_spark, out_path, raw_pings

spark = get_spark("cross_count")
M = 111_194.0
STEP_LAT, STEP_LON = 0.02057, 0.02383
PLACEBO = {"placebo1": (0.37, 0.29), "placebo2": (0.61, 0.17), "placebo3": (0.23, 0.71)}
MIN_R_M, AXIS_DEG = 50.0, 1e-5 + 1e-9

day = F.when(F.hour("datetime") < BATCH_START_HOUR, F.date_sub(F.to_date("datetime"), 1)).otherwise(F.to_date("datetime"))
regime = F.lit(REGIME_LABELS[0])
for start, label in zip(REGIME_STARTS[1:], REGIME_LABELS[1:]):
    regime = F.when(day >= F.lit(start).cast("date"), F.lit(label)).otherwise(regime)
PERIODS = os.environ.get("JOGJAPULSE_PERIODS", "regimes")  # "signature": the four WIB-date periods of Table 2
if PERIODS == "signature":
    regime = lq.signature_period()
pings = lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark)).withColumn("regime", regime).cache()
near = (pings.filter(F.col("s2_dist_m") <= 5).groupBy("s2_id", *lq.SITE).agg(F.count("*").alias("n"))
        .withColumn("rk", F.row_number().over(Window.partitionBy("s2_id").orderBy(F.desc("n"), *lq.SITE)))
        .filter("rk = 1").select("s2_id", (F.col("lat_e5") / lq.SITE_SCALE).alias("c_lat"), (F.col("lon_e5") / lq.SITE_SCALE).alias("c_lon")))
p = pings.join(F.broadcast(near), "s2_id")   # cells with an empirical centre only
rows = []
for name, fy, fx in [("true", 0.0, 0.0)] + [(k, a, b) for k, (a, b) in PLACEBO.items()]:
    clat, clon = F.col("c_lat") + F.lit(fy * STEP_LAT), F.col("c_lon") + F.lit(fx * STEP_LON)
    r = F.sqrt(((F.col("longitude") - clon) * M * F.cos(F.radians(clat))) ** 2 + ((F.col("latitude") - clat) * M) ** 2)
    on_lat, on_lon = F.abs(F.col("latitude") - clat) <= AXIS_DEG, F.abs(F.col("longitude") - clon) <= AXIS_DEG
    arm = (F.when(on_lat & on_lon, "both").when(on_lat, "east-west line (same latitude)")
           .when(on_lon, "north-south line (same longitude)"))
    rows.append(p.withColumn("r", r).filter(F.col("r") > MIN_R_M).withColumn("arm", arm).filter(F.col("arm").isNotNull())
                .withColumn("r_band", F.when(F.col("r") < 300, "50-300 m").when(F.col("r") < 1100, "300-1100 m").otherwise(">=1100 m"))
                .groupBy("regime", "arm", "r_band").agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"))
                .withColumn("centre", F.lit(name)).toPandas())
import pandas as pd  # noqa: E402

out = pd.concat(rows, ignore_index=True)
out.to_csv(out_path("quality", "cross_count.csv" if PERIODS == "regimes" else "cross_count_signature.csv"), index=False)
tot = pings.groupBy("regime").count().toPandas().set_index("regime")["count"]
for (reg, cen), g in out.groupby(["regime", "centre"]):
    n = g["pings"].sum()
    print(f"CROSS {reg} {cen}: pings on the lines {n} ({n / tot[reg] * 100:.2f}% of the period's pings), devices (sum over arms) {g['devices'].sum()}")
pings.unpersist()
