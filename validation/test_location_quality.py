"""Test of release/location_quality.py on the synthetic sample with injected artefacts.

Reads JOGJAPULSE_OUT/pings_with_artefacts.parquet (validation/inject_artefacts.py) and the clean sample,
classifies both and compares the classes with the injected truth:
  - the default coordinate written in four numeric forms is one sink (the fourth form rounds onto the next
    site and is caught by the site halo); so is a 1-decimal one
  - S2 cell centres in float64 and float32 form are class cell, and their measured displacement matches
    the size of a level-12 cell (references are never taken near a centre)
  - a full-precision coordinate shared by devices that are at that place is kept as "shared"; so is one on
    a kapanewon border whose devices are a few hundred metres away on both sides
  - a dense real place (devices jittered around a point) is not flagged
  - positions sharing one coordinate with a vendor centre are class cross; positions on the Android 2 km
    approximate-location grid are class android_grid
  - 2-decimal coordinates are coarse; 3-decimal coordinates are not a class of their own (device)
  - the clean sample has no site to judge
Exits with an error when a check fails. Lines are printed with the prefix QTEST.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "release"))

import location_quality as lq  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from source_data import SYNTHETIC_SAMPLE, get_spark, out_path  # noqa: E402

spark = get_spark("test_location_quality")  # local, Connect or active session; time zone checked (release/source_data.py)

ARTEFACTS = out_path("pings_with_artefacts.parquet")
EMPTY = "lat_e5 long, lon_e5 long, site_class string"
failures = []


def check(name, ok, detail=""):
    print("QTEST", "ok  " if ok else "FAIL", name, detail)
    if not ok:
        failures.append(name)


def run(raw):
    """Vendor centres, sites, coincidence test, reference displacement and final classes for one set of pings
    (as release/classify_locations.py)."""
    no_vendor = pd.DataFrame({"s2_id": pd.Series(dtype="int64"), "v_lat": pd.Series(dtype=float), "v_lon": pd.Series(dtype=float)})
    vendor = lq.vendor_centres(lq.with_s2(lq.with_site(raw), lq.s2_centres(spark, vendor=no_vendor)))
    centres = lq.s2_centres(spark, vendor=vendor)
    pings = lq.with_s2(lq.with_site(raw), centres).cache()
    sites = lq.site_stats(pings).cache()
    candidates = sites.filter(F.col("n_devices") >= lq.MIN_CANDIDATE_DEVICES)
    cand = lq.with_s2(candidates.withColumn("latitude", F.col("lat_e5") / lq.SITE_SCALE)
                      .withColumn("longitude", F.col("lon_e5") / lq.SITE_SCALE), centres)
    tested = lq.coincidence_test(cand.toPandas().drop(columns=["latitude", "longitude"])
                                 .merge(lq.neighbour_counts(sites, candidates), on=lq.SITE), lq.level_table(sites))
    to_judge = lq.sites_to_judge(tested)
    if len(to_judge) == 0:
        return lq.classify(pings, spark.createDataFrame([], EMPTY)), tested, to_judge
    displaced = lq.reference_displacement(lq.classify_first_pass(pings, spark.createDataFrame(to_judge[lq.SITE])))
    keyed = lq.by_judged_site(displaced.filter(F.col("quality_class") == "judged")).cache()
    per_site = (lq.displacement_summary(keyed, lq.SITE).toPandas()
                .merge(lq.zone_agreement(keyed, kap, lq.SITE).toPandas(), on=lq.SITE, how="left"))
    judged = lq.judge_sites(to_judge.drop(columns=["on_cross", "android_grid_m"], errors="ignore"), per_site)
    return lq.classify(pings, spark.createDataFrame(judged[lq.SITE + ["site_class"]])), tested, judged


kap = (spark.createDataFrame(pd.read_csv("../release/data/kapanewon_wkt.csv", dtype={"KEC_CODE": str})[["KEC_CODE", "wkt"]])
       .withColumn("geom", F.expr("ST_GeomFromWKT(wkt)")).drop("wkt"))

# ============================================================
# Clean sample: nothing to flag
# ============================================================
clean, tested, judged = run(spark.read.parquet(SYNTHETIC_SAMPLE))
mix = {r["quality_class"]: r["count"] for r in clean.groupBy("quality_class").count().collect()}
total = sum(mix.values())
check("clean sample: no site to judge", len(judged) == 0, f"candidates {len(tested)}, to judge {len(judged)}")
# random positions fall within S2_HALO_M of a cell centre with probability pi R^2 / cell area (about 0.13%)
check("clean sample: at least 99.5% device, cell at chance level", mix.get("device", 0) / total >= 0.995
      and mix.get("cell", 0) / total <= 0.003, str(mix))

# ============================================================
# Sample with injected artefacts
# ============================================================
classified, tested, judged = run(spark.read.parquet(ARTEFACTS))
table = classified.groupBy("truth", "quality_class").count().toPandas().pivot(index="truth", columns="quality_class",
                                                                             values="count").fillna(0).astype(int)
print(table.to_string())
print(judged[["latitude", "longitude", "decimals", "n_devices", "nb_sum", "expected", "excess", "pairs", "p50_m", "p90_m",
              "same_zone_share", "site_class", "grid_ok"]].to_string(index=False))


def share(truth, cls):
    return table.loc[truth].get(cls, 0) / table.loc[truth].sum()


sinks = judged[judged["site_class"] == "sink"]
shared = judged[judged["site_class"] == "shared"]
check("four numeric forms of the default coordinate are one sink site", (sinks["decimals"] == 4).sum() == 1,
      f"{(sinks['decimals'] == 4).sum()} sink site(s) with 4 decimals")
check("the 1-decimal default coordinate is a sink", (sinks["decimals"] == 1).sum() == 1)
check("sink pings classified sink (all four forms)", share("sink", "sink") == 1.0, f"{share('sink', 'sink'):.4f}")
check("S2 cell centres (float64 and float32) classified cell", share("cell", "cell") == 1.0, f"{share('cell', 'cell'):.4f}")
cell = lq.reference_displacement(classified).filter((F.col("quality_class") == "cell") & (F.col("truth") == "cell"))
q = cell.agg(F.expr("percentile_approx(displacement_m, array(0.5, 0.95))").alias("q"), F.count("displacement_m").alias("n")).first()
check("cell displacement matches a level-12 cell (median 0.6-1.4 km, 95th percentile below 2.2 km)",
      q["n"] > 0 and 600 <= q["q"][0] <= 1400 and q["q"][1] <= 2200, f"n={q['n']} median {q['q'][0]:.0f} m, p95 {q['q'][1]:.0f} m")
check("shared full-precision fix kept as shared and fit for the grid",
      share("shared", "shared") == 1.0 and bool(shared.loc[shared["p50_m"] < 100, "grid_ok"].all()),
      f"{share('shared', 'shared'):.4f}, {len(shared)} shared site(s)")
border = shared[shared["p50_m"] >= 100]
check("border site is shared (verified), not a sink, and not fit for the grid",
      len(border) == 1 and bool(border["verified"].all()) and not bool(border["grid_ok"].any()),
      f"p50 {border['p50_m'].round(0).tolist()} m, same zone {border['same_zone_share'].round(2).tolist()}")
check("2-decimal coordinates classified coarse (or sink where they equal a sink coordinate)",
      share("coarse", "coarse") + share("coarse", "sink") == 1.0 and share("coarse", "coarse") >= 0.99,
      f"coarse {share('coarse', 'coarse'):.4f}, sink {share('coarse', 'sink'):.4f}")
check("3-decimal coordinates are device (or coarse where they round to 2 decimals)",
      share("rounded", "device") + share("rounded", "coarse") >= 0.99, f"device {share('rounded', 'device'):.3f}")
check("one coordinate of the vendor centre classified cross", share("cross", "cross") >= 0.99, f"{share('cross', 'cross'):.4f}")
check("Android 2 km grid nodes classified android_grid", share("android_grid", "android_grid") >= 0.98,
      f"{share('android_grid', 'android_grid'):.4f}")
check("untouched pings and the dense real place stay device (cell at chance level)", share("device", "device") >= 0.995,
      f"{share('device', 'device'):.5f}")
check("judged sites are exactly the four injected ones", len(judged) == 4, f"{len(judged)} judged sites")
n_dup = lq.duplicate_pings(spark.read.parquet(ARTEFACTS))
check("exact duplicates counted", n_dup == int(table.loc["duplicate"].sum()), f"{n_dup} duplicates")

if failures:
    sys.exit(f"QTEST {len(failures)} check(s) failed: {failures}")
print("QTEST all checks passed")
