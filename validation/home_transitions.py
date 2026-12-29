"""Home kapanewon of each device under three pings filters, compared device by device (aggregates only).

The full-period home rule of release/home_location_full_period.py (kapanewon with the most distinct nights
22:00-05:59 WIB, ties by night pings then code; at least MIN_NIGHTS nights) is applied to the pings of
  V1  the released rule (JOGJAPULSE_FILTER v1.1: the 25 removed default coordinate pairs),
  ND  without any default site (filter "sinks", classes of release/data/quality_points.csv),
  UF  unflagged positions only (filter "device").
Each device's V1 home is compared with its ND and UF home: kept (same kapanewon), changed (another
kapanewon), lost (no home in the variant) or gained (a home only in the variant).

Also writes the class mix of the retained pings (the input of the released products), so that shares can
be given for the data users actually receive.

Outputs under JOGJAPULSE_OUT/quality/ (aggregates only):
  home_transitions.csv           variant, area of the V1 home (city = Kota Yogyakarta, kabupaten; for
                                 gained homes the area of the variant home), outcome, devices
  class_mix_hourly_retained.csv  WIB date, hour, quality_class, pings, devices of the retained (v1.1) pings
Printed lines carry the prefix HOMET.
"""
import os
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, load_pings, out_path

spark = get_spark("home_transitions")
MIN_NIGHTS, NIGHT_START, NIGHT_END = 2, 22, 6
PERIOD = ("2021-12-01", "2022-04-30")
CITY_CODE = "34.71"
t0 = time.time()

kap_pd = pd.read_csv("../release/data/kapanewon_wkt.csv", dtype={"KAB_CODE": str, "KEC_CODE": str})
city = set(kap_pd.loc[kap_pd["KAB_CODE"] == CITY_CODE, "KEC_CODE"])
kap = spark.createDataFrame(kap_pd[["KEC_CODE", "wkt"]]).withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt")


def homes(pings):
    night = (pings.withColumn("hour", F.hour("datetime"))
             .filter((F.col("hour") >= NIGHT_START) | (F.col("hour") < NIGHT_END))
             .withColumn("date", F.to_date("datetime"))
             .withColumn("night_date", F.when(F.col("hour") < NIGHT_END, F.date_sub("date", 1)).otherwise(F.col("date")))
             .filter(F.col("night_date").between(*PERIOD))
             .withColumn("pt", F.expr("ST_Point(longitude, latitude)"))
             .join(F.broadcast(kap), F.expr("ST_Contains(geom, pt)"))
             .select("maid", F.col("KEC_CODE").alias("kap"), "night_date"))
    w = Window.partitionBy("maid").orderBy(F.desc("n_nights"), F.desc("n_night_pings"), "kap")
    return (night.groupBy("maid", "kap").agg(F.countDistinct("night_date").alias("n_nights"), F.count("*").alias("n_night_pings"))
            .withColumn("rk", F.row_number().over(w)).filter((F.col("rk") == 1) & (F.col("n_nights") >= MIN_NIGHTS))
            .select("maid", "kap"))


v1 = homes(load_pings(spark, "v1.1")).withColumnRenamed("kap", "h_v1").cache()
print(f"HOMET V1 homes={v1.count()}")
rows = []
VARIANTS = [v.split(":") for v in os.environ.get("JOGJAPULSE_HOMET_VARIANTS", "ND:sinks,UF:device").split(",")]
for name, flt in VARIANTS:
    h = homes(load_pings(spark, flt)).withColumnRenamed("kap", "h_var")
    j = v1.join(h, "maid", "full_outer")
    outcome = (F.when(F.col("h_v1").isNull(), F.lit("gained")).when(F.col("h_var").isNull(), F.lit("lost"))
               .when(F.col("h_v1") == F.col("h_var"), F.lit("kept")).otherwise(F.lit("changed")))
    agg = (j.withColumn("outcome", outcome).withColumn("home_kap", F.coalesce("h_v1", "h_var"))
           .groupBy("home_kap", "outcome").agg(F.count("*").alias("devices")).toPandas())
    agg["area"] = agg["home_kap"].map(lambda k: "city" if k in city else "kabupaten")
    agg = agg.groupby(["area", "outcome"], as_index=False)["devices"].sum().assign(variant=name)
    rows.append(agg)
    tot = agg.groupby("outcome")["devices"].sum().to_dict()
    print(f"HOMET {name}: {tot}")
pd.concat(rows)[["variant", "area", "outcome", "devices"]].to_csv(
    out_path("quality", os.environ.get("JOGJAPULSE_HOMET_OUT", "home_transitions.csv")), index=False)
if os.environ.get("JOGJAPULSE_HOMET_MIX", "1") == "0":
    print(f"HOMET seconds={time.time() - t0:.0f}")
    sys.exit(0)

qp = pd.read_csv(QUALITY_POINTS_CSV)
retained = lq.classify(lq.with_s2(lq.with_site(load_pings(spark, "v1.1")), lq.s2_centres(spark)),
                       spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
mix = (retained.withColumn("date", F.to_date("datetime")).withColumn("hour", F.hour("datetime"))
       .groupBy("date", "hour", "quality_class").agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"))
       .orderBy("date", "hour", "quality_class").toPandas())
mix.to_csv(out_path("quality", "class_mix_hourly_retained.csv"), index=False)
share = mix.groupby("quality_class")["pings"].sum() / mix["pings"].sum() * 100
print("HOMET retained class shares %: " + ", ".join(f"{k} {v:.2f}" for k, v in share.items()))
print(f"HOMET seconds={time.time() - t0:.0f}")
