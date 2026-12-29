"""Location-quality classes for pings that carry no accuracy or source field.

The source pings hold a device id, a coordinate pair and a time, nothing about how the position was
obtained. As in mobile-network positioning, where every fix is reported with its method and uncertainty,
each ping is given a class from signatures that the data do contain:

  lattice     the position is (within S2_HALO_M of) the centre of an S2 level-12 cell, about 2.6 x 2.3 km here
              ("cell"; data/s2_level12_centres.csv, make_s2_centres.py)
  cross       the position is farther from that centre but shares exactly one coordinate with it ("cross":
              one coordinate of the cell centre, the other from elsewhere). The centre used is the empirical
              centre: the most reported position within VENDOR_SEARCH_M of the computed centre (data/
              s2_vendor_centres.csv, written by classify_locations.py; the file name is historical and does not
              attribute the centres to the vendor), else the computed centre moved by a fixed offset
  OS grid     the position is a node of the 2 km latitude/longitude grid that Android applies to approximate
              locations (AOSP LocationFudger; "android_grid")
  precision   the number of decimals of the coordinates. Two decimals or fewer place the ping on a grid of
              about 1 km or coarser ("coarse").
  coincidence the number of distinct devices that report exactly the same site. Positions measured by each
              device carry metre-scale noise, so the count at a site should resemble the counts at the
              neighbouring sites of the same precision; a site far above its neighbours is not a position
              measured by each device ("excess": a fallback or default coordinate, or a network-derived
              position shared by the devices at one place).

Sites are coordinate pairs on a 1e-5 degree lattice (about 1.1 m), held as integers. This merges the
forms in which one coordinate occurs in the source (longitudes stored through 32-bit floats, e.g.
110.3646011352539, and as 110.3646); a judged site also covers its 8 lattice neighbours (SITE_HALO), so
that a form rounded onto the next site stays with it. No expression uses a Python UDF, so the module runs
unchanged over Spark Connect.

A site reported by many devices is then judged by where those devices were, according to their own
device-specific positions (class "device", unflagged: no signature assigned; this includes positions at
small sites in excess and on the binary lattice, see flags/README.md) at most 30 minutes away (reference displacement). A site is fit for the kapanewon-level
products unless most of its reference pairs inside DIY lie in another kapanewon and their median distance exceeds
the 2-decimal resolution (about 1.1 km), and fit for the 500 m grid when the typical (median) displacement is
within half a cell. Medians are used because the displacement also holds the movement of the device;
the same statistic between two device-specific positions (baseline_displacement) measures that
movement. A judged site is supported only if: at least MIN_PAIRS reference pairs from at least
MIN_PAIR_DEVICES devices, and pairs with both positions inside DIY from at least MIN_PAIR_DEVICES devices.
A supported site that fails the first test is a "sink" (a default or fallback coordinate); one that passes
is a "shared" position: good for the zone, not necessarily for the address; a site that is not supported is
"unresolved".

Classes, first match wins: cell, cross, android_grid (signatures), sink / shared / unresolved (judged
sites), coarse, device (unflagged: no signature found; not a confirmed measurement).
Reference positions are device pings that are also away from the lattice and from the judged sites
(S2_REF_EXCLUSION_M, SITE_REF_HALO), so that a variant of the same snapped or shared position, a few
metres off, never serves as its own reference.
"""
import math
import os

import numpy as np
from pyspark.sql import Window
from pyspark.sql import functions as F

HERE = os.path.dirname(os.path.abspath(__file__))
S2_CENTRES_CSV = os.path.join(HERE, "data", "s2_level12_centres.csv")
VENDOR_CENTRES_CSV = os.environ.get("JOGJAPULSE_VENDOR_CENTRES", os.path.join(HERE, "data", "s2_vendor_centres.csv"))

SITE_SCALE = 100_000         # sites on a 1e-5 degree lattice
SITE_DECIMALS = 5
SITE_HALO = 1                # a judged site covers its 8 lattice neighbours (numeric forms of one coordinate)
S2_LEVEL = 12
S2_HALO_M = 50.0             # class cell: within this distance of the centre of its S2 level-12 cell. Pings
                             # concentrate 1-3 m from the computed centre, with an excess over the background
                             # density that falls off with distance; at 50-60 m a ping is as likely snapped as
                             # not (excess ratio 2), the boundary of the class (classify_locations.py histogram)
S2_REF_EXCLUSION_M = 100.0   # no reference position this close to an S2 centre (excess ratio near 1 beyond)
SITE_REF_HALO = 5            # no reference position within 5 lattice steps (about 5.5 m) of a judged site
VENDOR_SEARCH_M = 5.0        # the empirical centre of a cell: most reported position within 5 m of the computed centre
VENDOR_OFFSET_M = (-1.15, 1.31)  # median (north, east) offset of the empirical centres from the computed centres
CROSS_TOL_DEG = 1e-5 + 1e-9  # class cross: one coordinate equal to the empirical centre's to 1e-5 degrees
ANDROID_GRID_M = 2000.0      # AOSP LocationFudger grid step (metres; 111,000 m per degree of latitude)
ANDROID_M_PER_DEG = 111_000.0
ANDROID_GRID_R_M = 3.0       # class android_grid: within 3 m of a grid node
COARSE_MAX_DECIMALS = 2      # <= 2 decimals: about 1.1 km or coarser
MIN_CANDIDATE_DEVICES = 10   # sites with fewer devices are never tested
LIST_MIN_DEVICES = 100       # sites with at least this many devices are judged, listed and acted on
ALPHA = 0.01                 # nominal Bonferroni threshold of the coincidence (screening) test, per precision level
REFERENCE_GAP_S = 1800       # a reference position must lie within 30 minutes
REF_AXIS_EXCL_M = 5.0        # strict reference (uncertainty tables): more than 5 m from the lines through an empirical centre
REF_NODE_EXCL_M = 10.0       # ... and more than 10 m from an Android-grid node
REF_FAR_M = 1000.0           # sensitivity reference: also more than 1 km from the S2 centre
SIGNATURE_PERIODS = (("1-31 Dec", "2021-12-01", "2021-12-31"), ("1-18 Jan", "2022-01-01", "2022-01-18"),
                     ("19 Jan-15 Feb", "2022-01-19", "2022-02-15"), ("16 Feb-30 Apr", "2022-02-16", "2022-04-30"))
GAP_BANDS_S = (60, 300, 1800)  # reported separately: up to 1, 1-5 and 5-30 minutes
MIN_PAIRS = 20               # reference pairs needed to judge a site
MIN_PAIR_DEVICES = 5         # ... from at least this many devices, in all and with both positions inside DIY
ZONE_MIN_SHARE = 0.5         # fit for kapanewon products: share of reference positions in the kapanewon of the site
SINK_MIN_P50_M = 1100        # a sink is typically farther from its devices than the 2-decimal resolution
GRID_MAX_P50_M = 250         # fit for the 500 m grid: median reference displacement within half a cell
SHORT_LIVED_MAX_DAYS = 2     # a judged site seen on at most this many days is marked short_lived
DEVICE_GROUPS = 10           # devices split by a hash of the id, for standard errors across groups
DIST_BINS_M = (0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1250, 1500, 1750,
               2000, 2500, 3000, 4000, 5000, 7500, 10000, 15000, 20000, 30000, 50000)
CLASSES = ("cell", "cross", "android_grid", "sink", "shared", "unresolved", "coarse", "device")
SIGNATURE_CLASSES = ("cell", "cross", "android_grid")
EARTH_RADIUS_M = 6_371_000
SITE = ["lat_e5", "lon_e5"]


def with_site(df):
    """Add the integer site key (lat_e5, lon_e5) and the precision of the pair (decimals, 0-5)."""
    df = (df.withColumn("lat_e5", F.round(F.col("latitude") * SITE_SCALE).cast("long"))
            .withColumn("lon_e5", F.round(F.col("longitude") * SITE_SCALE).cast("long")))
    return df.withColumn("decimals", F.greatest(_decimals("lat_e5"), _decimals("lon_e5")))


def _decimals(col):
    """Decimals needed to write a coordinate held in 1e-5 degree units (5 = full site precision)."""
    c = F.abs(F.col(col))
    out = F.lit(0)
    for d in range(1, SITE_DECIMALS + 1):  # ends with the largest d whose decimal digit is non-zero
        digit_is_set = (c % (10 ** (SITE_DECIMALS - d + 1))) != (c % (10 ** (SITE_DECIMALS - d)))
        out = F.when(digit_is_set, F.lit(d)).otherwise(out)
    return out


def s2_centres(spark, vendor=None):
    """Spark DataFrame of the S2 level-12 cells: s2_id, s2_lat, s2_lon (computed centre) and v_lat, v_lon (empirical
    centre). vendor: pandas DataFrame s2_id, v_lat, v_lon; default data/s2_vendor_centres.csv (historical file name) if it
    exists. Cells without an empirical centre get the computed centre moved by VENDOR_OFFSET_M."""
    import pandas as pd
    c = pd.read_csv(S2_CENTRES_CSV, usecols=["s2_id", "s2_lat", "s2_lon"])
    if vendor is None and os.path.exists(VENDOR_CENTRES_CSV):
        vendor = pd.read_csv(VENDOR_CENTRES_CSV)
    if vendor is not None and len(vendor):
        c = c.merge(vendor[["s2_id", "v_lat", "v_lon"]], on="s2_id", how="left")
    else:
        c["v_lat"], c["v_lon"] = np.nan, np.nan
    dn, de = VENDOR_OFFSET_M
    c["v_lat"] = c["v_lat"].fillna(c["s2_lat"] + dn / 111_194.0)
    c["v_lon"] = c["v_lon"].fillna(c["s2_lon"] + de / (111_194.0 * np.cos(np.radians(c["s2_lat"]))))
    return spark.createDataFrame(c)


def vendor_centres(pings):
    """Empirical centre per S2 cell (pandas): the site within VENDOR_SEARCH_M of the computed centre with the most
    pings (ties: lowest site key). pings must come from with_site and with_s2."""
    near = (pings.filter(F.col("s2_dist_m") <= VENDOR_SEARCH_M).groupBy("s2_id", *SITE).agg(F.count("*").alias("n"))
            .withColumn("rk", F.row_number().over(Window.partitionBy("s2_id").orderBy(F.desc("n"), *SITE)))
            .filter(F.col("rk") == 1))
    return (near.select("s2_id", (F.col("lat_e5") / SITE_SCALE).alias("v_lat"), (F.col("lon_e5") / SITE_SCALE).alias("v_lon"),
                        F.col("n").alias("pings_at_centre")).orderBy("s2_id").toPandas())


def with_s2(df, centres, lat="latitude", lon="longitude"):
    """Add s2_id (the level-12 cell containing the position, Sedona ST_S2CellIDs) and s2_dist_m, the distance
    to the centre of that cell. Positions outside the cells of the table get null."""
    cell = F.expr(f"ST_S2CellIDs(ST_Point({lon}, {lat}), {S2_LEVEL})")[0]
    out = df.withColumn("s2_id", cell).join(F.broadcast(centres), "s2_id", "left")
    if "v_lat" not in centres.columns:
        out = out.withColumn("v_lat", F.lit(None).cast("double")).withColumn("v_lon", F.lit(None).cast("double"))
    out = out.withColumn("s2_dist_m", _distance_m(F.col(lat), F.col(lon), F.col("s2_lat"), F.col("s2_lon")))
    vdist = _distance_m(F.col(lat), F.col(lon), F.col("v_lat"), F.col("v_lon"))
    on_line = (F.abs(F.col(lat) - F.col("v_lat")) <= CROSS_TOL_DEG) | (F.abs(F.col(lon) - F.col("v_lon")) <= CROSS_TOL_DEG)
    out = out.withColumn("on_cross", F.coalesce(on_line & (vdist > S2_HALO_M), F.lit(False)))
    axis = F.least(F.abs(F.col(lat) - F.col("v_lat")) * 111_194.0,
                   F.abs(F.col(lon) - F.col("v_lon")) * 111_194.0 * F.cos(F.radians(F.col(lat))))
    out = out.withColumn("axis_m", axis)  # distance to the nearer line through the empirical centre (null without one)
    out = out.withColumn("android_grid_m", android_grid_distance(F.col(lat), F.col(lon)))
    return out.drop("s2_lat", "s2_lon", "v_lat", "v_lon")


def android_grid_distance(lat, lon):
    """Distance (m) to the nearest node of the 2 km approximate-location grid of AOSP LocationFudger: latitude
    step 2000 / 111,000 degrees; longitude step 2000 / (111,000 cos(node latitude)) degrees."""
    step_lat = ANDROID_GRID_M / ANDROID_M_PER_DEG
    node_lat = F.round(lat / step_lat) * step_lat
    step_lon = ANDROID_GRID_M / (ANDROID_M_PER_DEG * F.cos(F.radians(node_lat)))
    node_lon = F.round(lon / step_lon) * step_lon
    return _distance_m(lat, lon, node_lat, node_lon)


def site_stats(pings):
    """Distinct devices, pings and days per site, first and last day (pings must come from with_site)."""
    day = F.to_date("datetime")
    return (pings.groupBy(*SITE, "decimals")
            .agg(F.countDistinct("maid").alias("n_devices"), F.count("*").alias("n_pings"),
                 F.countDistinct(day).alias("n_days"), F.min(day).alias("first_day"), F.max(day).alias("last_day")))


def neighbour_counts(sites, candidates):
    """For each candidate site, the device counts at its 8 neighbours on the lattice of its own precision.

    Returns a pandas DataFrame with one row per candidate and the columns nb_median, nb_sum and nb_occupied.
    Only the candidates (sites with at least MIN_CANDIDATE_DEVICES devices) are brought to the driver.
    """
    step = F.pow(F.lit(10), F.lit(SITE_DECIMALS) - F.col("decimals")).cast("long")
    offsets = F.array(*[F.struct(F.lit(i).alias("di"), F.lit(j).alias("dj"))
                        for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)])
    nb = (candidates.select(*SITE, "decimals", F.explode(offsets).alias("o"))
          .select(F.col("lat_e5").alias("c_lat"), F.col("lon_e5").alias("c_lon"), "decimals",
                  (F.col("lat_e5") + F.col("o.di") * step).alias("lat_e5"),
                  (F.col("lon_e5") + F.col("o.dj") * step).alias("lon_e5")))
    found = (nb.join(sites.select(*SITE, F.col("n_devices").alias("nb_devices")), SITE, "left")
             .fillna({"nb_devices": 0})
             .groupBy("c_lat", "c_lon")
             .agg(F.expr("percentile_approx(nb_devices, 0.5)").alias("nb_median"),
                  F.sum("nb_devices").alias("nb_sum"),
                  F.sum((F.col("nb_devices") > 0).cast("int")).alias("nb_occupied")))
    return found.toPandas().rename(columns={"c_lat": "lat_e5", "c_lon": "lon_e5"})


def poisson_sf(n, expected, terms=400):
    """P(X >= n) for X ~ Poisson(expected), for arrays. Written with numpy only, so that the Spark
    environment needs no scipy; exact in the upper tail (n > expected), 1 otherwise."""
    n, lam = np.asarray(n, dtype=float), np.asarray(expected, dtype=float)
    log_first = -lam + n * np.log(lam) - np.vectorize(math.lgamma, otypes=[float])(n + 1)   # log P(X = n)
    ratios = lam[:, None] / (n[:, None] + np.arange(1, terms)[None, :])       # P(X = k + 1) / P(X = k)
    tail = np.exp(log_first) * (1 + np.cumprod(ratios, axis=1).sum(axis=1))
    return np.where(n <= lam, 1.0, np.minimum(tail, 1.0))


def coincidence_test(candidates, level_stats, alpha=ALPHA):
    """Flag the candidate sites whose device count is above what their neighbourhood explains.

    candidates   pandas: lat_e5, lon_e5, decimals, n_devices, n_pings, n_days, nb_median, nb_sum, nb_occupied
    level_stats  pandas: decimals, sites (occupied sites of that precision), mean_devices
    Null model: the count at a site is Poisson with mean equal to the median count of its 8 neighbours,
    not below the mean count of all sites of the same precision. A site is in excess when its upper-tail
    probability is below alpha / (number of sites of that precision) and its count exceeds the sum of its
    neighbours (an effect size that keeps dense but smooth areas out).
    """
    c = candidates.merge(level_stats[["decimals", "sites", "mean_devices"]], on="decimals", how="left")
    c["expected"] = np.maximum(c["nb_median"].astype(float), c["mean_devices"])
    c["p_value"] = poisson_sf(c["n_devices"], c["expected"])
    c["excess"] = ((c["decimals"] > COARSE_MAX_DECIMALS)  # coarser sites are coarse by precision alone
                   & (c["p_value"] < alpha / c["sites"]) & (c["n_devices"] > c["nb_sum"]))
    c["latitude"] = c["lat_e5"] / SITE_SCALE
    c["longitude"] = c["lon_e5"] / SITE_SCALE
    return c


def poisson_threshold(expected, tests, alpha=ALPHA):
    """Smallest device count that the test calls an excess, for one expectation and number of tests."""
    n = np.arange(math.floor(expected) + 1, math.floor(expected) + 200 + int(20 * math.sqrt(expected + 1)))
    return int(n[poisson_sf(n, np.full(len(n), float(expected))) < alpha / tests][0])


JUDGED = ["judged_lat_e5", "judged_lon_e5"]


def expand_sites(flagged, halo=SITE_HALO):
    """Judged sites with their lattice neighbours (Spark): every key within `halo` steps takes the class and
    the key (judged_lat_e5, judged_lon_e5) of the site; where two sites overlap, a sink wins, then the nearer
    site, then the lower site key."""
    offsets = F.array(*[F.struct(F.lit(i).alias("di"), F.lit(j).alias("dj"))
                        for i in range(-halo, halo + 1) for j in range(-halo, halo + 1)])
    rank = (F.when(F.col("site_class") == "sink", 0).otherwise(10)
            + F.abs(F.col("o.di")) + F.abs(F.col("o.dj")))
    keyed = (flagged.select(*SITE, "site_class", F.explode(offsets).alias("o"))
             .select((F.col("lat_e5") + F.col("o.di")).alias("lat_e5"), (F.col("lon_e5") + F.col("o.dj")).alias("lon_e5"),
                     F.struct(rank.alias("r"), F.col("lat_e5").alias("jl"), F.col("lon_e5").alias("jn"),
                              F.col("site_class").alias("c")).alias("v")))
    best = keyed.groupBy(*SITE).agg(F.min("v").alias("v"))  # lowest rank, then lowest site key: deterministic
    return best.select(*SITE, F.col("v.c").alias("site_class"), F.col("v.jl").alias(JUDGED[0]), F.col("v.jn").alias(JUDGED[1]))


def classify(pings, flagged):
    """Add quality_class to pings from with_site and with_s2: cell, cross, android_grid, sink, shared, unresolved, coarse
    or device,
    and judged_lat_e5 / judged_lon_e5, the key of the judged site a ping belongs to (null otherwise).

    flagged: Spark DataFrame of the judged sites with lat_e5, lon_e5 and site_class ('sink', 'shared', 'unresolved'
    or 'judged' in the first pass); each site also covers its lattice neighbours (expand_sites).
    """
    sites = flagged.select(*SITE, "site_class")
    near = expand_sites(sites, SITE_REF_HALO).select(*SITE, F.lit(True).alias("near_judged"))
    df = (pings.join(F.broadcast(expand_sites(sites)), SITE, "left")
               .join(F.broadcast(near), SITE, "left").fillna({"near_judged": False}))
    cls = (F.when(F.col("s2_dist_m") <= S2_HALO_M, F.lit("cell"))
           .when(F.col("on_cross"), F.lit("cross"))
           .when(F.col("android_grid_m") <= ANDROID_GRID_R_M, F.lit("android_grid"))
           .when(F.col("site_class").isNotNull(), F.col("site_class"))
           .when(F.col("decimals") <= COARSE_MAX_DECIMALS, F.lit("coarse"))
           .otherwise(F.lit("device")))
    df = df.withColumn("quality_class", cls).drop("site_class")
    at_site = F.col("quality_class").isin("sink", "shared", "unresolved", "judged")
    ref_ok = (F.col("quality_class") == "device") & (F.col("s2_dist_m") > S2_REF_EXCLUSION_M) & ~F.col("near_judged")
    ref_ok = F.coalesce(ref_ok, F.lit(False))
    # stricter references for the uncertainty tables: not beside the cross lines or an Android-grid node, where
    # a numeric variant of a snapped coordinate would pass as unflagged; ref_far is also away from the S2 centre
    strict = ref_ok & F.coalesce(F.col("axis_m") > REF_AXIS_EXCL_M, F.lit(True)) & \
        F.coalesce(F.col("android_grid_m") > REF_NODE_EXCL_M, F.lit(True)) if "axis_m" in df.columns else ref_ok
    far = strict & F.coalesce(F.col("s2_dist_m") > REF_FAR_M, F.lit(True))
    return (df.withColumns({k: F.when(at_site, F.col(k)) for k in JUDGED})
              .withColumn("ref_ok", ref_ok).withColumn("ref_strict", strict).withColumn("ref_far", far)
              .drop("near_judged"))


def by_judged_site(classified):
    """The pings of judged sites, with lat_e5 / lon_e5 set to the key of their site (numeric forms that
    rounded onto a neighbouring key are counted with the site)."""
    return (classified.filter(F.col(JUDGED[0]).isNotNull()).drop(*SITE)
            .withColumnRenamed(JUDGED[0], SITE[0]).withColumnRenamed(JUDGED[1], SITE[1]))


def sites_to_judge(tested):
    """The sites that are judged by reference displacement: at least LIST_MIN_DEVICES devices, not at an S2
    cell centre (those are class cell by their signature), and either in excess of their neighbourhood or
    coarse (pandas; `tested` comes from coincidence_test, with s2_dist_m of the site)."""
    many = tested["n_devices"] >= LIST_MIN_DEVICES
    off_lattice = ~(tested["s2_dist_m"] <= S2_HALO_M) if "s2_dist_m" in tested else True
    if "on_cross" in tested:
        off_lattice = off_lattice & ~tested["on_cross"].astype(bool) & ~(tested["android_grid_m"] <= ANDROID_GRID_R_M)
    return tested[many & off_lattice & (tested["excess"] | (tested["decimals"] <= COARSE_MAX_DECIMALS))].copy()


def level_table(sites):
    """Occupied sites and mean devices per site, by precision (a small pandas table)."""
    return (sites.groupBy("decimals").agg(F.count("*").alias("sites"), F.mean("n_devices").alias("mean_devices"),
                                          F.sum("n_pings").alias("pings"))
            .orderBy("decimals").toPandas())


def classify_first_pass(pings, judged_sites):
    """quality_class before the sites are judged: cell, cross, android_grid, judged (at a site to be judged),
    coarse or device."""
    flagged = judged_sites.select(*SITE).withColumn("site_class", F.lit("judged"))
    return classify(pings, flagged)


def _distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two coordinate columns (haversine)."""
    p1, p2 = F.radians(lat1), F.radians(lat2)
    a = F.pow(F.sin((p2 - p1) / 2), 2) + F.cos(p1) * F.cos(p2) * F.pow(F.sin(F.radians(lon2 - lon1) / 2), 2)
    return 2 * EARTH_RADIUS_M * F.asin(F.sqrt(a))


def reference_displacement(classified, max_gap_s=REFERENCE_GAP_S, subjects=None, ref_col="ref_ok"):
    """Distance from each subject ping to the same device's nearest-in-time device-specific position.

    subjects: Column selecting the pings to measure (default: every ping that is not of class device).
    The reference is the nearest earlier or later ping with ref_ok (class device, away from the lattice and
    from the judged sites; see classify), never the ping itself. This is
    the measured counterpart of the nominal uncertainty of a class: where the device was, according to
    its own position at most max_gap_s away, when it reported the coordinate. Returns the subject pings
    with ref_gap_s, displacement_m, ref_latitude and ref_longitude (null without a reference).
    """
    t = F.col("timestamp").cast("double")
    is_ref = F.col(ref_col)
    subjects = (F.col("quality_class") != "device") if subjects is None else subjects
    ref = F.when(is_ref, F.struct(t.alias("t"), F.col("latitude").alias("lat"), F.col("longitude").alias("lon")))
    # ties in time are broken by the coordinates, which are unique per device and time (no duplicates), so the
    # choice of reference does not depend on how Spark partitions the data
    w = Window.partitionBy("maid").orderBy(t, F.col("latitude"), F.col("longitude"))
    df = (classified
          .withColumn("prev", F.last(ref, ignorenulls=True).over(w.rowsBetween(Window.unboundedPreceding, -1)))
          .withColumn("next", F.first(ref, ignorenulls=True).over(w.rowsBetween(1, Window.unboundedFollowing)))
          .filter(subjects))
    use_prev = F.col("next").isNull() | (F.col("prev").isNotNull() & ((t - F.col("prev.t")) <= (F.col("next.t") - t)))
    df = df.withColumn("ref", F.when(use_prev, F.col("prev")).otherwise(F.col("next")))
    df = df.withColumn("ref_gap_s", F.abs(t - F.col("ref.t")))
    near = F.col("ref_gap_s") <= max_gap_s
    return (df.withColumn("displacement_m",
                          F.when(near, _distance_m(F.col("latitude"), F.col("longitude"), F.col("ref.lat"), F.col("ref.lon"))))
              .withColumn("ref_latitude", F.when(near, F.col("ref.lat")))
              .withColumn("ref_longitude", F.when(near, F.col("ref.lon")))
              .drop("prev", "next", "ref"))


def baseline_displacement(classified, max_gap_s=REFERENCE_GAP_S, ref_col="ref_ok"):
    """The same statistic between two device-specific positions of one device: how far a device moves
    in a given time (the baseline against which the displacement of the other classes is read)."""
    return reference_displacement(classified, max_gap_s, subjects=F.col("quality_class") == "device", ref_col=ref_col)


def signature_period(date_col="datetime"):
    """Period of a ping by WIB date (SIGNATURE_PERIODS): the panel changes of 1 January and 16 February and the
    change of composition on 19 January."""
    d = F.to_date(date_col)
    out = F.lit(None).cast("string")
    for label, lo, hi in reversed(SIGNATURE_PERIODS):
        out = F.when((d >= F.lit(lo)) & (d <= F.lit(hi)), F.lit(label)).otherwise(out)
    return out


def with_gap_band(displaced):
    """gap_band: '<=1 min', '1-5 min' or '5-30 min' (null without a reference within REFERENCE_GAP_S)."""
    g = F.col("ref_gap_s")
    band = F.lit(None).cast("string")
    for hi, label in reversed(list(zip(GAP_BANDS_S, ("<=1 min", "1-5 min", "5-30 min")))):
        band = F.when(g <= hi, F.lit(label)).otherwise(band)
    return displaced.withColumn("gap_band", F.when(F.col("displacement_m").isNotNull(), band))


def with_device_group(df, groups=DEVICE_GROUPS):
    """grp: 0..groups-1 from a hash of the device id (for standard errors across groups of devices)."""
    return df.withColumn("grp", F.pmod(F.xxhash64("maid"), F.lit(groups)).cast("int"))


def distance_bin(col="displacement_m"):
    """Lower edge (metres) of the DIST_BINS_M bin of a distance column."""
    b = F.lit(DIST_BINS_M[0])
    for edge in DIST_BINS_M[1:]:
        b = F.when(F.col(col) >= edge, F.lit(edge)).otherwise(b)
    return b


def displacement_summary(displaced, by):
    """Pings, reference pairs and displacement quantiles (metres) per group. Exact percentiles (deterministic;
    groups are sites or classes, small enough to sort)."""
    d = F.col("displacement_m")
    return (displaced.groupBy(*by)
            .agg(F.count("*").alias("pings"), F.count(d).alias("pairs"),
                 F.countDistinct(F.when(d.isNotNull(), F.col("maid"))).alias("pair_devices"),
                 F.expr("percentile(displacement_m, 0.5)").alias("p50_m"),
                 F.expr("percentile(displacement_m, 0.9)").alias("p90_m"),
                 F.mean((d <= GRID_MAX_P50_M).cast("double")).alias("share_within_250m")))


def zone_agreement(displaced, zones, by, code="KEC_CODE"):
    """Share of reference pairs whose reference position lies in the same zone as the ping, per group.

    zones: Spark DataFrame with the zone code and a Sedona geometry column `geom` (the kapanewon polygons).
    Uses the pairs with both positions inside a zone; needs the Sedona SQL functions (source_data.get_spark).
    """
    pairs = with_zones(displaced.filter(F.col("displacement_m").isNotNull()), zones, code)
    return pairs.groupBy(*by).agg(F.mean((F.col("zone_ping") == F.col("zone_ref")).cast("double")).alias("same_zone_share"),
                                  F.count("*").alias("diy_pairs"), F.countDistinct("maid").alias("diy_pair_devices"))


def with_zones(pairs, zones, code="KEC_CODE"):
    """Add zone_ping and zone_ref (zone codes of the ping and of its reference; inner joins)."""
    here = F.broadcast(zones.select(F.col(code).alias("zone_ping"), F.col("geom").alias("geom_ping")))
    there = F.broadcast(zones.select(F.col(code).alias("zone_ref"), F.col("geom").alias("geom_ref")))
    return (pairs.join(here, F.expr("ST_Contains(geom_ping, ST_Point(longitude, latitude))"))
                 .join(there, F.expr("ST_Contains(geom_ref, ST_Point(ref_longitude, ref_latitude))"))
                 .drop("geom_ping", "geom_ref"))


def judge_sites(sites, site_displacement):
    """site_class, zone_ok and grid_ok of the sites to judge (pandas in, pandas out).

    A site is supported (internal column `verified`) if it has at least MIN_PAIRS reference pairs from at least
    MIN_PAIR_DEVICES devices and pairs with both positions inside DIY from at least MIN_PAIR_DEVICES devices.
    A supported site is a sink if most of its DIY pairs lie in another kapanewon and its median displacement
    exceeds SINK_MIN_P50_M, otherwise shared (published as `local`); a site that is not supported is unresolved."""
    c = sites.merge(site_displacement, on=SITE, how="left")
    for k in ("pairs", "pair_devices", "diy_pair_devices"):
        c[k] = c[k].fillna(0).astype(int) if k in c else 0
    c["verified"] = ((c["pairs"] >= MIN_PAIRS) & (c["pair_devices"] >= MIN_PAIR_DEVICES)
                     & (c["diy_pair_devices"] >= MIN_PAIR_DEVICES) & c["same_zone_share"].notna())
    c["zone_ok"] = ~c["verified"] | (c["same_zone_share"] >= ZONE_MIN_SHARE) | (c["p50_m"] <= SINK_MIN_P50_M)
    c["grid_ok"] = c["verified"] & c["zone_ok"] & (c["p50_m"] <= GRID_MAX_P50_M) & (c["decimals"] > COARSE_MAX_DECIMALS)
    c["site_class"] = np.select([~c["verified"], ~c["zone_ok"]], ["unresolved", "sink"], "shared")
    if "n_days" in c:
        c["short_lived"] = c["n_days"] <= SHORT_LIVED_MAX_DAYS
    return c


def duplicate_pings(pings):
    """Number of pings that repeat an earlier ping exactly (device, time and coordinates)."""
    key = ["maid", "timestamp", "latitude", "longitude"]
    return pings.count() - pings.select(*key).distinct().count()
