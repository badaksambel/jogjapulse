"""Spark session, source pings and output paths shared by every script that reads the source data.

This copy of the JogjaPulse processing code is set up for the synthetic sample: by default it runs a
local Spark session on sample/pings_synthetic.parquet (make_synthetic_sample.py) and writes to
sample_run/. The processing itself is that of the article; only these defaults differ.

Environment variables (all optional):
  JOGJAPULSE_SPARK   "local" (default): a local Spark 3.5.7 session (local[*]) with Sedona 1.8 from
                     Maven Central; needs Java 17 and requirements-spark.txt.
                     "connect": Spark Connect at SPARK_REMOTE (default sc://localhost:15002), the setup
                     used for the article (Spark 3.5.7 with Sedona 1.8 on Kubernetes).
                     "active": the session the platform has already started (a batch job submitted
                     with spark-submit or to Ilum); Sedona must be on its classpath and in
                     spark.sql.extensions.
  JOGJAPULSE_SOURCE  Parquet path of the source pings (default: the synthetic sample).
  JOGJAPULSE_OUT     Root folder for everything the scripts write (default sample_run/, see paths.py).
  JOGJAPULSE_LEGACY_HOME  Parquet path of the legacy home table (default under JOGJAPULSE_OUT).
  JOGJAPULSE_FILTER  Which pings load_pings() removes (default "v1.1", the rule of the released dataset):
                     "v1.1"       the default coordinates listed in data/default_points.csv
                     "none"       nothing
                     "devices:N"  every site reported by at least N distinct devices (sensitivity runs)
                     Location-quality filters (location_quality.py: classes cell, cross, android_grid,
                     sink, shared, unresolved, coarse, device; judged sites from data/quality_points.csv,
                     empirical centres from data/s2_vendor_centres.csv):
                     "v1.1_sites"   the sites of data/default_points.csv in every numeric form
                     "sinks"        every sink
                     "sinks_v1.1"   every sink, on the pings kept by the "v1.1" rule (nested in the released
                                    input: the removed coordinate pairs stay removed)
                     "lattice_v1.1" the lattice classes (cell, cross, android_grid), on the pings kept by the
                                    "v1.1" rule (defaults stay)
                     "quality"      every sink; only device and grid-fit shared pings are grid_ok
                     "sinks_cells"  every sink and every lattice ping (cell, cross, android_grid); grid_ok
                                    as "quality"
                     "device"       everything but class device
                     "thin"         a random share of all source pings per WIB month, set by JOGJAPULSE_THIN
                                    ("YYYY-MM:p,..."; a control for the volume of "device")
                     "thin_v1.1"    the same on the pings kept by the "v1.1" rule (the control used in Table 3)
  JOGJAPULSE_QUALITY_POINTS  Path of the judged-sites table used by the location-quality filters.

Default coordinates: exact (latitude, longitude) pairs reported by >= DEFAULT_MIN_DEVICES distinct
devices over the whole period. Positions measured by different devices rarely coincide to the last decimal; the
25 such points in the source data all have coarse coordinates (1-4 decimals) and are likely fallback
locations (IP, cell or geocoded centroids), e.g. a point in the Yogyakarta city centre (Gondomanan)
reported by about 47,000 devices. They are listed in data/default_points.csv (find_default_points.py).
"""
import os
import sys
import time

import pandas as pd
from pyspark.sql import SparkSession, functions as F

from paths import OUT_ROOT, out_dir, out_path  # noqa: F401  (re-exported for the Spark scripts)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SYNTHETIC_SAMPLE = os.path.join(ROOT, "sample", "pings_synthetic.parquet")
SOURCE = os.environ.get("JOGJAPULSE_SOURCE", SYNTHETIC_SAMPLE)
# Dataset v1.0 home per device (20:00-07:59 mode of 4-decimal bins), written by home_location_legacy.py
LEGACY_HOME = os.environ.get("JOGJAPULSE_LEGACY_HOME", os.path.join(OUT_ROOT, "legacy_home.parquet"))
DEFAULT_MIN_DEVICES = 10_000
DEFAULT_POINTS_CSV = os.path.join(HERE, "data", "default_points.csv")
# Judged sites (classify_locations.py); JOGJAPULSE_QUALITY_POINTS overrides the copy in data/
QUALITY_POINTS_CSV = os.environ.get("JOGJAPULSE_QUALITY_POINTS", os.path.join(HERE, "data", "quality_points.csv"))
FILTER = os.environ.get("JOGJAPULSE_FILTER", "v1.1")

SPARK_VERSION = "3.5.7"
SEDONA_PACKAGES = ("org.apache.sedona:sedona-spark-shaded-3.5_2.12:1.8.0,"
                   "org.datasyslab:geotools-wrapper:1.8.0-33.1")


def get_spark(app="jogjapulse"):
    """Spark session (local, Connect or active, see module docstring); the time zone is checked before returning."""
    mode = os.environ.get("JOGJAPULSE_SPARK", "local")
    if mode == "local":
        # Classic PySpark converts collected timestamps to the Python process time zone, and the JVM
        # defaults to the machine's zone; run both in UTC, as the cluster does.
        os.environ["TZ"] = "UTC"
        time.tzset()
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)  # Python workers = this interpreter
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        spark = (SparkSession.builder.master("local[*]").appName(app)
                 .config("spark.driver.extraJavaOptions", "-Duser.timezone=UTC")
                 .config("spark.jars.packages", SEDONA_PACKAGES)
                 .config("spark.sql.extensions", "org.apache.sedona.sql.SedonaSqlExtensions")
                 .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
                 .config("spark.kryo.registrator", "org.apache.sedona.core.serde.SedonaKryoRegistrator")
                 .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
                 # A new local session would otherwise take the laptop's zone; the cluster session is UTC.
                 .config("spark.sql.session.timeZone", "UTC")
                 .getOrCreate())
        spark.sparkContext.setLogLevel("WARN")
    elif mode == "active":
        spark = SparkSession.builder.getOrCreate()
    else:
        spark = SparkSession.builder.remote(os.environ.get("SPARK_REMOTE", "sc://localhost:15002")).getOrCreate()
    check_session_time_zone(spark)
    assert spark.version.startswith(SPARK_VERSION), f"Spark {SPARK_VERSION} expected, got {spark.version}"
    return spark


def check_session_time_zone(spark):
    """datetime is WIB wall-clock time stored as a UTC timestamp; hour()/to_date() read it in the session
    time zone, so the session must be UTC (checked here, never changed on an existing session)."""
    assert spark.conf.get("spark.sql.session.timeZone") in ("UTC", "Etc/UTC", "GMT"), \
        "Spark session time zone must be UTC"


def raw_pings(spark):
    return spark.read.parquet(SOURCE)


def load_pings(spark, pings_filter=None):
    """Source pings fit for the kapanewon-level products, with a column grid_ok that marks the pings also
    fit for the 500 m grid. Which pings are removed is set by JOGJAPULSE_FILTER (see the module docstring);
    with the default, "v1.1", these are the default coordinates of data/default_points.csv and every
    remaining ping is grid_ok."""
    raw = raw_pings(spark)
    pings_filter = pings_filter or FILTER
    if pings_filter == "v1.1":
        pts = pd.read_csv(DEFAULT_POINTS_CSV)[["latitude", "longitude"]]
        pts_sdf = spark.createDataFrame(pts)
        return raw.join(F.broadcast(pts_sdf), ["latitude", "longitude"], "left_anti").withColumn("grid_ok", F.lit(True))
    if pings_filter == "none":
        return raw.withColumn("grid_ok", F.lit(True))
    if pings_filter == "thin_v1.1":
        # random thinning of the released input (a control): the pings kept by the v1.1 rule, each kept with the
        # probability of its WIB month given by JOGJAPULSE_THIN ("YYYY-MM:p,..."), decided by a hash of the ping
        kept = load_pings(spark, "v1.1")
        frac = dict(x.split(":") for x in os.environ["JOGJAPULSE_THIN"].split(","))
        month = F.date_format("datetime", "yyyy-MM")
        keep_p = F.lit(None).cast("double")
        for m, p in frac.items():
            keep_p = F.when(month == m, F.lit(float(p))).otherwise(keep_p)
        u = F.pmod(F.xxhash64("maid", "timestamp", "latitude", "longitude"), F.lit(1_000_000)) / F.lit(1_000_000.0)
        return kept.filter(u < keep_p)

    import location_quality as lq  # site keys, precision and classes; see that module
    if pings_filter in ("sinks_v1.1", "lattice_v1.1"):
        pts = spark.createDataFrame(pd.read_csv(DEFAULT_POINTS_CSV)[["latitude", "longitude"]])
        raw = raw.join(F.broadcast(pts), ["latitude", "longitude"], "left_anti")
    pings = lq.with_site(raw)
    helpers = [*lq.SITE, "decimals"]
    if pings_filter.startswith("devices:"):
        hot = lq.site_stats(pings).filter(F.col("n_devices") >= int(pings_filter.split(":")[1])).select(*lq.SITE)
        kept = pings.join(F.broadcast(hot), lq.SITE, "left_anti").withColumn("grid_ok", F.lit(True))
    elif pings_filter == "v1.1_sites":
        pts = lq.with_site(spark.createDataFrame(pd.read_csv(DEFAULT_POINTS_CSV)[["latitude", "longitude"]]))
        sites = lq.expand_sites(pts.select(*lq.SITE).distinct().withColumn("site_class", F.lit("sink"))).select(*lq.SITE)
        kept = pings.join(F.broadcast(sites), lq.SITE, "left_anti").withColumn("grid_ok", F.lit(True))
    elif pings_filter in ("sinks", "sinks_v1.1", "lattice_v1.1", "quality", "sinks_cells", "device"):
        pts = pd.read_csv(QUALITY_POINTS_CSV)[lq.SITE + ["site_class", "grid_ok"]]
        fit = spark.createDataFrame(pts[lq.SITE + ["grid_ok"]].rename(columns={"lat_e5": lq.JUDGED[0], "lon_e5": lq.JUDGED[1],
                                                                              "grid_ok": "site_grid_ok"}))
        classified = (lq.classify(lq.with_s2(pings, lq.s2_centres(spark)), spark.createDataFrame(pts[lq.SITE + ["site_class"]]))
                      .join(F.broadcast(fit), lq.JUDGED, "left"))
        cls = F.col("quality_class")
        dropped = {"sinks": ["sink"], "sinks_v1.1": ["sink"], "lattice_v1.1": list(lq.SIGNATURE_CLASSES), "quality": ["sink"], "sinks_cells": ["sink", *lq.SIGNATURE_CLASSES],
                   "device": [c for c in lq.CLASSES if c != "device"]}[pings_filter]
        grid = (F.lit(True) if pings_filter in ("sinks", "sinks_v1.1", "lattice_v1.1", "device")
                else (cls == "device") | ((cls == "shared") & F.coalesce(F.col("site_grid_ok"), F.lit(False))))
        kept = classified.filter(~cls.isin(*dropped)).withColumn("grid_ok", grid)
        helpers += ["s2_id", "s2_dist_m", "on_cross", "axis_m", "android_grid_m", "quality_class", "ref_ok", "ref_strict",
                    "ref_far", "site_grid_ok", *lq.JUDGED]
    elif pings_filter == "thin":
        # random thinning (a control): keep each source ping with the probability of its WIB month given by
        # JOGJAPULSE_THIN ("YYYY-MM:p,..."), decided by a hash of the ping, so that the run is reproducible
        frac = dict(x.split(":") for x in os.environ["JOGJAPULSE_THIN"].split(","))
        month = F.date_format("datetime", "yyyy-MM")
        keep_p = F.lit(None).cast("double")
        for m, p in frac.items():
            keep_p = F.when(month == m, F.lit(float(p))).otherwise(keep_p)
        u = F.pmod(F.xxhash64("maid", "timestamp", "latitude", "longitude"), F.lit(1_000_000)) / F.lit(1_000_000.0)
        kept = pings.filter(u < keep_p).withColumn("grid_ok", F.lit(True))
    else:
        raise ValueError(f"unknown JOGJAPULSE_FILTER: {pings_filter}")
    return kept.drop(*helpers)
