"""Centres and outlines of the S2 level-12 cells over the study area (data/s2_level12_centres.csv).

Part of the source pings sit exactly on the centres of S2 level-12 cells (about 2.6 x 2.3 km here):
the position was replaced by the centre of the cell that contains it (location_quality.py, class "cell").
This script writes the public cell geometry that the classifier joins on: one row per cell covering the
bounding box BOX, with the 64-bit cell id as Spark and Sedona hold it (signed), the centre and the cell
polygon as WKT. Needs s2sphere (requirements.txt); the ids agree with Sedona's ST_S2CellIDs.
"""
import os

import pandas as pd
import s2sphere as s2

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # resolve relative paths from this folder

LEVEL = 12
BOX = (-8.30, 109.90, -7.40, 110.95)  # lat_min, lon_min, lat_max, lon_max: DIY with a margin


def signed(cell_id):
    return cell_id - (1 << 64) if cell_id >= (1 << 63) else cell_id


def main():
    rect = s2.LatLngRect.from_point_pair(s2.LatLng.from_degrees(BOX[0], BOX[1]), s2.LatLng.from_degrees(BOX[2], BOX[3]))
    coverer = s2.RegionCoverer()
    coverer.min_level = coverer.max_level = LEVEL
    coverer.max_cells = 1_000_000
    rows = []
    for cid in coverer.get_covering(rect):
        centre = cid.to_lat_lng()
        cell = s2.Cell(cid)
        ring = [s2.LatLng.from_point(cell.get_vertex(k)) for k in range(4)]
        ring.append(ring[0])
        wkt = "POLYGON((" + ", ".join(f"{v.lng().degrees:.9f} {v.lat().degrees:.9f}" for v in ring) + "))"
        rows.append({"s2_id": signed(cid.id()), "s2_token": cid.to_token(), "s2_lat": round(centre.lat().degrees, 9),
                     "s2_lon": round(centre.lng().degrees, 9), "wkt": wkt})
    out = pd.DataFrame(rows).sort_values("s2_id")
    out.to_csv("data/s2_level12_centres.csv", index=False)
    print(f"{len(out)} S2 level-{LEVEL} cells written to data/s2_level12_centres.csv")
    # the cells whose computed centre lies inside DIY (the union of the kapanewon polygons): data/s2_cells_diy.csv,
    # used for the area shares of the radial profile (validation/s2_radial_placebo.py, s2_radial_cells.py)
    import shapely
    import shapely.wkt
    kap = pd.read_csv("data/kapanewon_wkt.csv")
    diy = shapely.union_all([shapely.wkt.loads(w) for w in kap["wkt"]])
    inside = [r.s2_id for r in out.itertuples() if diy.contains(shapely.Point(r.s2_lon, r.s2_lat))]
    pd.DataFrame({"s2_id": inside}).to_csv("data/s2_cells_diy.csv", index=False)
    print(f"{len(inside)} cells with their centre in DIY written to data/s2_cells_diy.csv")


if __name__ == "__main__":
    main()
