"""Radial profile of the unflagged pings around the S2 level-12 cell centres and around placebo points (aggregates).

The excess estimate of Technical Validation compares the profile of unflagged pings around the computed centres
of their S2 cells in each period with the profile of 16 February-30 April. As a control, the same profile is
counted around three placebo points per cell, the computed centre moved by (0.37, 0.29), (0.61, 0.17) and
(0.23, 0.71) of the spacing of the S2 centres in latitude and longitude (as in cross_count.py), within the same
cell. Each ping is counted in its own cell, in 10 m rings out to 1.5 km, by WIB-date period
(location_quality.SIGNATURE_PERIODS) and by whether the cell's centre lies in DIY (release/data/s2_cells_diy.csv),
so that areas and pings can use the same cells. Area shares of the rings are computed locally
(release/quality_flags.py, ring_area_share).

Writes JOGJAPULSE_OUT/quality/s2_radial_placebo.csv: centre (true, placebo1-3), period, cell_in_diy, ring_from_m,
pings. Printed lines carry the prefix RADP.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, out_path, raw_pings

spark = get_spark("s2_radial_placebo")
RING_M, MAX_M = 10, 1500
STEP_LAT, STEP_LON = 0.02057, 0.02383
CENTRES = {"true": (0.0, 0.0), "placebo1": (0.37, 0.29), "placebo2": (0.61, 0.17), "placebo3": (0.23, 0.71)}

qp = pd.read_csv(QUALITY_POINTS_CSV)
diy = pd.read_csv("../release/data/s2_cells_diy.csv")
cells = (spark.createDataFrame(pd.read_csv("../release/data/s2_level12_centres.csv", usecols=["s2_id", "s2_lat", "s2_lon"])
                               .assign(cell_in_diy=lambda d: d["s2_id"].isin(diy["s2_id"]))))
pings = (lq.classify(lq.with_s2(lq.with_site(raw_pings(spark)), lq.s2_centres(spark)), spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
         .filter(F.col("quality_class") == "device").select("s2_id", "latitude", "longitude", "datetime")
         .join(F.broadcast(cells), "s2_id").withColumn("period", lq.signature_period()).cache())
rows = []
for name, (fy, fx) in CENTRES.items():
    d = lq._distance_m(F.col("latitude"), F.col("longitude"), F.col("s2_lat") + F.lit(fy * STEP_LAT), F.col("s2_lon") + F.lit(fx * STEP_LON))
    prof = (pings.withColumn("d", d).filter(F.col("d") < MAX_M)
            .withColumn("ring_from_m", (F.floor(F.col("d") / RING_M) * RING_M).cast("int"))
            .groupBy("period", "cell_in_diy", "ring_from_m").agg(F.count("*").alias("pings")).toPandas())
    rows.append(prof.assign(centre=name))
    print(f"RADP {name}: pings within {MAX_M} m {int(prof['pings'].sum())}")
out = pd.concat(rows)[["centre", "period", "cell_in_diy", "ring_from_m", "pings"]].sort_values(["centre", "period", "cell_in_diy", "ring_from_m"])
out.to_csv(out_path("quality", "s2_radial_placebo.csv"), index=False)
pings.unpersist()
