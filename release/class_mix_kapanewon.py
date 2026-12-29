"""Location-quality class mix per kapanewon and month (a flag file for the kapanewon-level products).

Classifies every source ping (location_quality.py; judged sites from JOGJAPULSE_QUALITY_POINTS, default
data/quality_points.csv), keeps the pings inside DIY and counts pings and distinct devices per kapanewon,
month (of the WIB date) and class, and per WIB date and class for the province. Rows with fewer than K
devices are left blank (pings, devices and share), with complementary blanking where a unit would otherwise
reveal a single blanked share. JOGJAPULSE_MIX_INPUT=retained uses the pings kept by the released rule (v1.1)
instead of all source pings; outputs then carry the suffix _retained.

Writes JOGJAPULSE_OUT/quality/class_mix_kapanewon_monthly[_retained].csv and class_mix_daily_wib_<input>.csv:
kapanewon_code, kab_kota, kapanewon, month,
quality_class, pings, devices, pings_pct (share of the kapanewon-month's pings). Prefix of printed lines:
KMIX.
"""
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, load_pings, out_path, raw_pings

spark = get_spark("class_mix_kapanewon")
K = 5

kap = (spark.createDataFrame(pd.read_csv("data/kapanewon_wkt.csv", dtype={"KEC_CODE": str}))
       .withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt"))
qp = pd.read_csv(QUALITY_POINTS_CSV)
INPUT = os.environ.get("JOGJAPULSE_MIX_INPUT", "source")  # source: all source pings; retained: the input of the products
src = raw_pings(spark) if INPUT == "source" else load_pings(spark, "v1.1").drop("grid_ok")
pings = lq.classify(lq.with_s2(lq.with_site(src), lq.s2_centres(spark)), spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
pings = pings.cache()


def suppress(mix, keys):
    """Blank pings, devices and pings_pct where fewer than K devices; where a unit has exactly one blanked class,
    also blank its smallest shown class, so that no blanked share follows from the others (complementary)."""
    small = mix["devices"] < K
    one = small.groupby([mix[k] for k in keys]).transform("sum") == 1
    shown = mix[~small & one]
    extra = shown.loc[shown.groupby(keys)["pings"].idxmin()].index if len(shown) else []
    hide = small.copy()
    hide.loc[extra] = True
    mix.loc[hide, ["pings", "devices", "pings_pct"]] = None
    return mix, int(hide.sum())


daily = (pings.withColumn("date", F.to_date("datetime")).groupBy("date", "quality_class")
         .agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices")).orderBy("date", "quality_class").toPandas())
daily["pings_pct"] = daily["pings"] / daily.groupby("date")["pings"].transform("sum") * 100  # unrounded; rounded once in quality_flags.py
daily, n_hidden = suppress(daily, ["date"])
daily.to_csv(out_path("quality", f"class_mix_daily_wib_{INPUT}.csv"), index=False)
print(f"KMIX daily ({INPUT}) rows={len(daily)} hidden={n_hidden}")
mix = (pings.withColumn("pt", F.expr("ST_Point(longitude, latitude)"))
       .join(F.broadcast(kap), F.expr("ST_Contains(geom, pt)"))
       .groupBy(F.col("KEC_CODE").alias("kapanewon_code"), F.col("KAB_KOTA").alias("kab_kota"), F.col("KEC_KAPN").alias("kapanewon"),
                F.date_format(F.to_date("datetime"), "yyyy-MM").alias("month"), "quality_class")
       .agg(F.count("*").alias("pings"), F.countDistinct("maid").alias("devices"))
       .orderBy("kapanewon_code", "month", "quality_class").toPandas())
mix["pings_pct"] = mix["pings"] / mix.groupby(["kapanewon_code", "month"])["pings"].transform("sum") * 100  # unrounded
mix, n_hidden = suppress(mix, ["kapanewon_code", "month"])
name = "class_mix_kapanewon_monthly.csv" if INPUT == "source" else f"class_mix_kapanewon_monthly_{INPUT}.csv"
mix.to_csv(out_path("quality", name), index=False)
print(f"KMIX {name} rows={len(mix)} kapanewon={mix['kapanewon_code'].nunique()} hidden={n_hidden}")

# Province-hour device presence as in the kapanewon-hour product (sum over kapanewon of distinct devices), with and
# without the k = 5 suppression, for all classes and for unflagged pings only: checks whether suppression changes the
# behavioural checks (validation/behaviour_checks.py). Province totals only.
kh = (pings.withColumn("pt", F.expr("ST_Point(longitude, latitude)"))
      .join(F.broadcast(kap), F.expr("ST_Contains(geom, pt)"))
      .withColumn("date", F.to_date("datetime")).withColumn("hour", F.hour("datetime"))
      .withColumn("unflagged", F.col("quality_class") == "device"))
rows = []
for label, df in (("all", kh), ("unflagged", kh.filter("unflagged"))):
    k = df.groupBy("KEC_CODE", "date", "hour").agg(F.countDistinct("maid").alias("n"))
    p = (k.groupBy("date", "hour").agg(F.sum("n").alias("presence"),
                                       F.sum(F.when(F.col("n") >= K, F.col("n")).otherwise(0)).alias("presence_k5"))
         .orderBy("date", "hour").toPandas())
    rows.append(p.assign(pings_set=label))
pres = pd.concat(rows)
pres.to_csv(out_path("quality", f"presence_province_hourly_{INPUT}.csv"), index=False)
print(f"KMIX presence_province_hourly_{INPUT}.csv rows={len(pres)}")
