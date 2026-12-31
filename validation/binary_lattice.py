"""Positions on a binary lattice of 2^k x 1e-7 degree (aggregates only).

Some judged sites lie on the lattice of 2^15 x 1e-7 = 0.0032768 degree (about 360 m) in both coordinates, counted
from 0 degrees, as if the coordinates had been stored as integers of 1e-7 degree with the lowest 15 bits cleared.
This job counts, for every source ping, whether both coordinates lie within 1e-5 degree of a node of the lattices
2^14, 2^15 and 2^16 x 1e-7 degree, and of the 2^15 lattice moved by half a step (a control), by WIB-date period
(location_quality.SIGNATURE_PERIODS), signature class and distance band to the computed S2 centre.

Writes JOGJAPULSE_OUT/quality/binary_lattice.csv: period, quality_class, s2_band, lattice, pings, pings_on,
devices_on. Printed lines carry the prefix BLAT.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, out_path, raw_pings

spark = get_spark("binary_lattice")
TOL = 1e-5 + 1e-9
LATTICES = {"2^14": (2 ** 14 * 1e-7, 0.0), "2^15": (2 ** 15 * 1e-7, 0.0), "2^16": (2 ** 16 * 1e-7, 0.0),
            "2^15 shifted": (2 ** 15 * 1e-7, 0.5)}

qp = pd.read_csv(QUALITY_POINTS_CSV)
pings = (lq.classify(lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark)), spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
         .withColumn("period", lq.signature_period())
         .withColumn("s2_band", F.when(F.col("s2_dist_m") < 50, "<50 m").when(F.col("s2_dist_m") < 500, "50-500 m")
                     .when(F.col("s2_dist_m") < 1000, "500-1000 m").otherwise(">=1000 m"))
         .select("maid", "latitude", "longitude", "period", "quality_class", "s2_band").cache())


def on_lattice(col, step, shift):
    x = F.col(col) + F.lit(shift * step)
    return F.abs(x - F.round(x / F.lit(step)) * F.lit(step)) <= F.lit(TOL)


rows = []
for name, (step, shift) in LATTICES.items():
    on = on_lattice("latitude", step, shift) & on_lattice("longitude", step, shift)
    agg = (pings.withColumn("on", on)
           .groupBy("period", "quality_class", "s2_band")
           .agg(F.count("*").alias("pings"), F.sum(F.col("on").cast("int")).alias("pings_on"),
                F.countDistinct(F.when(F.col("on"), F.col("maid"))).alias("devices_on")).toPandas())
    rows.append(agg.assign(lattice=name))
    print(f"BLAT {name}: pings on the lattice {int(agg['pings_on'].sum())} of {int(agg['pings'].sum())}")
out = pd.concat(rows)[["period", "quality_class", "s2_band", "lattice", "pings", "pings_on", "devices_on"]]
out.sort_values(["lattice", "period", "quality_class", "s2_band"]).to_csv(out_path("quality", "binary_lattice.csv"), index=False)
pings.unpersist()
