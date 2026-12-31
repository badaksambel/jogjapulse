"""Disclosure checks across the released products of one release (released files only).

Counts below K devices are suppressed within each product. This script checks what the products reveal
when they are combined.

  1. OD flows against origin totals. An inter-zonal flow equal to the number of homed devices of its
     origin (or to those observed in daytime) would mean that every such device visited the destination.
  2. Grid against kapanewon product. For a kapanewon and day, the largest hourly count (product B) is a
     lower bound on the devices present, and the sum of the published cells (product A, cells assigned to
     a kapanewon by centroid) is an upper bound on the devices seen in published cells. The difference
     bounds from below the devices in suppressed cells; the check counts how often that bound is 1 to
     K - 1. It is a lower bound on a total over an unknown number of cells, not a count for any cell.

Output: checks/cross_product_check.csv under JOGJAPULSE_OUT; the same lines are printed with the prefix XPROD.
"""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder
sys.path.insert(0, "../release")

import geopandas as gpd
import pandas as pd

from paths import out_path

K = 5
FILES = {  # product: (file, key columns, count column)
    "A_cell500m_daily": ("presence_cell500m_daily.csv", ["cell_id", "date"], "n_maids"),
    "B_kapanewon_hourly": ("presence_kapanewon_hourly.csv", ["kapanewon_code", "date", "hour"], "n_maids"),
    "C_od_monthly": ("od_home_visits_kapanewon_monthly.csv", ["month", "origin_code", "dest_code"], "n_maids"),
}
CODES = {"kapanewon_code": str, "origin_code": str, "dest_code": str}
rows = []


def add(check, statistic, value, n=None, note=""):
    rows.append({"check": check, "statistic": statistic, "value": value, "n": n, "note": note})
    print("XPROD", check, statistic, value, "" if n is None else f"of {n}", note)


def small(diff):
    return (diff >= 1) & (diff <= K - 1)


# ============================================================
# 1. OD flows against origin totals
# ============================================================
od = pd.read_csv(out_path("output", FILES["C_od_monthly"][0]), dtype=CODES)
origin = pd.read_csv(out_path("output", "od_origin_homes_monthly.csv"), dtype=CODES)
m = od.merge(origin[["month", "origin_code", "n_homed_maids", "n_homed_maids_daytime"]], on=["month", "origin_code"])
inter = m[m["origin_code"] != m["dest_code"]]
add("od_vs_origin", "inter_zonal_flows_equal_to_homed_devices", int((inter["n_maids"] == inter["n_homed_maids"]).sum()), len(inter))
add("od_vs_origin", "inter_zonal_flows_equal_to_daytime_devices", int((inter["n_maids"] == inter["n_homed_maids_daytime"]).sum()), len(inter))
add("od_vs_origin", "largest_flow_share_of_daytime_devices", (inter["n_maids"] / inter["n_homed_maids_daytime"]).max())
add("od_vs_origin", "flows_differing_from_an_origin_total_by_1_to_4",
    int((small(m["n_homed_maids"] - m["n_maids"]) | small(m["n_homed_maids_daytime"] - m["n_maids"])).sum()), len(m),
    "complementary suppression should leave none")
add("od_vs_origin", "origin_months_with_published_diagonal", int((m["origin_code"] == m["dest_code"]).sum()), len(origin),
    "flows within the home kapanewon; the others are suppressed")

# ============================================================
# 2. Grid cells against the kapanewon product
# ============================================================
grid = pd.read_csv(out_path("output", FILES["A_cell500m_daily"][0]), parse_dates=["date"])
hourly = pd.read_csv(out_path("output", FILES["B_kapanewon_hourly"][0]), dtype=CODES, parse_dates=["date"])
kap = pd.read_csv("../release/data/kapanewon_wkt.csv", dtype={"KEC_CODE": str})
kap = gpd.GeoDataFrame(kap[["KEC_CODE"]], geometry=gpd.GeoSeries.from_wkt(kap["wkt"]), crs="EPSG:4326")
cells = grid.drop_duplicates("cell_id")[["cell_id", "centroid_lon", "centroid_lat"]]
cells = gpd.GeoDataFrame(cells[["cell_id"]], geometry=gpd.points_from_xy(cells["centroid_lon"], cells["centroid_lat"]), crs="EPSG:4326")
cells = gpd.sjoin(cells, kap, predicate="within", how="left")[["cell_id", "KEC_CODE"]]
upper = grid.merge(cells, on="cell_id").groupby(["KEC_CODE", "date"])["n_maids"].sum()
lower = hourly.groupby(["kapanewon_code", "date"])["n_maids"].max().rename_axis(["KEC_CODE", "date"])
bound = (lower - upper.reindex(lower.index, fill_value=0))
add("grid_vs_kapanewon", "cells_with_centroid_outside_all_kapanewon", int(cells["KEC_CODE"].isna().sum()), len(cells))
add("grid_vs_kapanewon", "kapanewon_days_with_bound_1_to_4", int(small(bound).sum()), len(bound),
    "lower bound on devices in suppressed cells; not a cell count")
add("grid_vs_kapanewon", "kapanewon_days_with_bound_5_or_more", int((bound >= K).sum()), len(bound))

pd.DataFrame(rows).to_csv(out_path("checks", "cross_product_check.csv"), index=False)
