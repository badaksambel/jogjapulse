"""Support grade of every published row of the presence products (a flag file; grades only, no counts).

Rows are those of the released products (pings of the v1.1 rule, inside DIY, WIB date and hour, 500 m UTM
cells; published when at least K devices). For each row, q = the share of its devices that have at least one
counted position in that row. The counted classes are set by JOGJAPULSE_FIT_GRID and JOGJAPULSE_FIT_KAP; the
published grades use the default, unflagged positions only, for both products. Grade A: q >= 0.9; B: 0.5 <= q < 0.9;
C: q < 0.5. Rows with fewer than JOGJAPULSE_GRADE_MIN (10) devices get "-". One counted position is enough, so q
rises with the activity of the devices. Unflagged positions still include positions displaced towards the S2 centres
that cannot be identified one by one, and positions of other classes may lie in the right unit, so the grades are
heuristic indicators of support, not bounds on accuracy.

Outputs under JOGJAPULSE_OUT/quality/:
  trust_cell500m_daily.csv       cell_id, date, grade
  trust_kapanewon_hourly.csv     kapanewon_code, date, hour, grade
  trust_summary.csv              per product and month: share of rows and of device-presence by grade
Prefix of printed lines: TRUST.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import pandas as pd
from pyspark.sql import functions as F

import location_quality as lq
from source_data import QUALITY_POINTS_CSV, get_spark, load_pings, out_path

spark = get_spark("trust_layer")
K, CELL_M = 5, 500
K_GRADE = int(os.environ.get("JOGJAPULSE_GRADE_MIN", "10"))  # rows with fewer devices are published without a grade
# classes counted for each product (default: unflagged only; formerly chosen by a same-unit share, see
# uncertainty_table.py, strict reference); "<class>_kabupaten" = that class outside Kota Yogyakarta only
FIT_GRID = os.environ.get("JOGJAPULSE_FIT_GRID", "device").split(",")
FIT_KAP = os.environ.get("JOGJAPULSE_FIT_KAP", "device").split(",")  # unflagged positions only, as for the grid
CITY_CODE = "34.71"
kap_pd = pd.read_csv("../release/data/kapanewon_wkt.csv", dtype={"KAB_CODE": str, "KEC_CODE": str})
city_codes = kap_pd.loc[kap_pd["KAB_CODE"] == CITY_CODE, "KEC_CODE"].tolist()


def fit_expr(classes):
    cls, in_city = F.col("quality_class"), F.col("KEC_CODE").isin(*city_codes)
    out = F.lit(False)
    for c in classes:
        if c.endswith("_kabupaten"):  # fit only outside Kota Yogyakarta, where its kapanewon are larger
            out = out | ((cls == c[: -len("_kabupaten")]) & ~in_city)
        else:
            out = out | (cls == c)
    return out


kap = (spark.createDataFrame(kap_pd[["KEC_CODE", "wkt"]])
       .withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt"))
qp = pd.read_csv(QUALITY_POINTS_CSV)
pings = (lq.classify(lq.with_s2(lq.with_site(load_pings(spark, "v1.1").drop("grid_ok")), lq.s2_centres(spark)),
                     spark.createDataFrame(qp[lq.SITE + ["site_class"]]))
         .withColumn("pt", F.expr("ST_Point(longitude, latitude)"))
         .join(F.broadcast(kap), F.expr("ST_Contains(geom, pt)"))
         .withColumn("utm", F.expr("ST_Transform(pt, 'EPSG:4326', 'EPSG:32749')"))
         .select("maid", F.col("KEC_CODE").alias("kapanewon_code"),
                 fit_expr(FIT_GRID).alias("fit_grid"),
                 fit_expr(FIT_KAP).alias("fit_kap"),
                 F.to_date("datetime").alias("date"), F.hour("datetime").alias("hour"),
                 F.floor(F.expr("ST_X(utm)") / CELL_M).cast("int").alias("cell_e"),
                 F.floor(F.expr("ST_Y(utm)") / CELL_M).cast("int").alias("cell_n")).cache())

grade = F.when(F.col("share") >= 0.9, "A").when(F.col("share") >= 0.5, "B").otherwise("C")


def rows(keys, fit):
    dev = pings.groupBy(*keys, "maid").agg(F.max(F.col(fit).cast("int")).alias("u"))
    return (dev.groupBy(*keys).agg(F.count("*").alias("n"), F.sum("u").alias("nu"))
            .filter(F.col("n") >= K).withColumn("share", F.col("nu") / F.col("n"))
            .withColumn("grade", F.when(F.col("n") >= K_GRADE, grade).otherwise(F.lit("-"))))


a = rows(["cell_e", "cell_n", "date"], "fit_grid").withColumn("cell_id", F.concat(F.lit("E"), F.col("cell_e"), F.lit("_N"), F.col("cell_n")))
a_pd = a.select("cell_id", "date", "grade", "n").orderBy("date", "cell_id").toPandas()
b = rows(["kapanewon_code", "date", "hour"], "fit_kap")
b_pd = b.select("kapanewon_code", "date", "hour", "grade", "n").orderBy("date", "hour", "kapanewon_code").toPandas()
a_pd.drop(columns="n").to_csv(out_path("quality", "trust_cell500m_daily.csv"), index=False)
b_pd.drop(columns="n").to_csv(out_path("quality", "trust_kapanewon_hourly.csv"), index=False)
summ = []
for name, d in (("A_cell500m_daily", a_pd), ("B_kapanewon_hourly", b_pd)):
    d = d.assign(month=pd.to_datetime(d["date"]).dt.strftime("%Y-%m"))
    for month, g in d.groupby("month"):
        for gr in ("A", "B", "C", "-"):
            sel = g["grade"] == gr
            summ.append({"product": name, "month": month, "grade": gr, "rows_pct": round(sel.mean() * 100, 1),
                         "presence_pct": round(g.loc[sel, "n"].sum() / g["n"].sum() * 100, 1)})
s = pd.DataFrame(summ)
s.to_csv(out_path("quality", "trust_summary.csv"), index=False)
for (prod, month), g in s.groupby(["product", "month"]):
    print(f"TRUST {prod} {month}: " + ", ".join(f"{r.grade} rows {r.rows_pct}% presence {r.presence_pct}%" for r in g.itertuples()))
print(f"TRUST rows: grid {len(a_pd)}, kapanewon-hour {len(b_pd)} (published rows of the release: 183,066 and 229,736)")
