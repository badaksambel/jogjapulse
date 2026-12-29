"""Location-quality flag files that accompany the released products (the products themselves are unchanged).

Usage: python release/quality_flags.py <quality folder> <released output folder> <target folder>
  quality folder   aggregates of the cluster runs: quality_points.csv, s2_vendor_centres.csv (classify_locations.py);
                   class_mix_daily_wib_retained.csv (class_mix_kapanewon.py with JOGJAPULSE_MIX_INPUT=retained); trust_cell500m_daily.csv, trust_kapanewon_hourly.csv,
                   trust_summary.csv (validation/trust_layer.py); effective_resolution.csv, uncertainty_by_class.csv and
                   displacement_coverage.csv (validation/effective_resolution.py, uncertainty_table.py on
                   displacement_profile.py)
  released output  the folder with the released CSV files (presence_cell500m_daily.csv is read for its cells)
  target folder    receives a copy of the released files, flags/ with the files described in FLAGS_README below,
                   and SHA256SUMS.txt over every file of the target folder.
No flag file holds a count of fewer than five devices (privacy/flags_check.py checks the published files).
"""
import hashlib
import os
import shutil
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
CELL_M = 500
REFERENCE = os.environ.get("JOGJAPULSE_REF", "ref_strict")  # reference rule of the separation tables
# one name per class in the paper and in the files
LABELS = {"device": "unflagged", "sink": "default", "cell": "s2_centre", "cross": "cross", "android_grid": "android_grid",
          "shared": "local", "unresolved": "unresolved", "coarse": "coarse", "device_baseline": "unflagged"}

FLAGS_README = """# Location-quality flags

These files accompany the released products and leave them unchanged. They describe what the coordinates show
about how the positions were produced. The source data carry no accuracy or source field, so the signatures are
patterns in the coordinates, not identified positioning methods. Article: Methods (subsection "Coordinate
signatures and support grades"), Technical Validation, Usage Notes.

Reading guide: users of the files need "Files" and "Conventions and disclosure control" (with "Residual exposure") near the end;
"Procedure" (steps 1-11) defines every class and number; the table of code and runs that follows records how each
output was produced.

## Code and run configuration (repository version v1.2)

Runs named in brackets are those used; release/runs_manifest.csv gives the run behind every flag file (its column `code` is
the commit the bundles were built from, +uncommitted meaning working changes, identified by the checksums).

| Step | Script | Settings |
|---|---|---|
| S2 centres and cell outlines; the 527 cells with their centre in DIY (release/data/s2_cells_diy.csv) | release/make_s2_centres.py | s2sphere 0.2.5; fixed box -8.30..-7.40 lat, 109.90..110.95 lon (DIY with a margin) |
| classes, judged sites, empirical centres | release/classify_locations.py, release/location_quality.py | defaults (run J12e, which also ran the products with JOGJAPULSE_FILTER=quality and explicit paths to the sites and centres; the device-based support rule of step 4 was applied afterwards with validation/apply_site_support.py to the pairs of validation/review_checks.py, which reproduce the pairs, medians and kapanewon shares of J12e exactly; classify_locations.py now applies it in step 4, and a run of it from start to end, J33, with classify_locations.py as released in v1.2, location_quality.py differing from the release only in comments and source_data.py differing only in the lattice_v1.1 filter, which J33 does not use, and comments, gives the same classes, pairs, devices, medians, kapanewon shares, empirical centres and hourly class mix, with diy_pairs blank instead of 0 where a site has no pair inside DIY) |
| support and stability of the site classes, pre-dawn share on a fixed panel | validation/review_checks.py (J29) | defaults |
| device-weighted judging of the sites (each device counted once: its pairs reduced to its median distance and its share of pairs in the site's kapanewon, then the median and mean over devices) | validation/site_device_weights.py (J32) | defaults |
| devices behind the bins of Figure 7d | validation/review_checks.py (J31) | JOGJAPULSE_RVW_STEPS=fig7c |
| hourly class mixes of all source pings and of the retained pings | validation/class_mix_source.py (J30) | defaults |
| class mixes of the retained pings | release/class_mix_kapanewon.py | JOGJAPULSE_MIX_INPUT=retained (also writes the province-hour presence with and without suppression used in the behavioural checks) |
| separation pairs | validation/displacement_profile.py | JOGJAPULSE_REF_VARIANTS=ref_ok,ref_strict,ref_far (three reference rules; Table 2 and these files use ref_strict, step 5; ref_ok drops the line and node exclusions, ref_far adds more than 1 km from the S2 centre; both are kept for comparison only) |
| separation tables | validation/effective_resolution.py, validation/uncertainty_table.py | defaults |
| devices, published-grid and S2-cell agreement and time sub-bands of the separation pairs | validation/separation_support.py (J30) | JOGJAPULSE_REF_VARIANTS=ref_strict,ref_far |
| radial profile per S2 cell (robustness) | validation/s2_radial_cells.py | defaults |
| radial profile around placebo points | validation/s2_radial_placebo.py (reads release/data/s2_cells_diy.csv, the 527 cells whose centre lies in DIY) | defaults |
| radial profile (Figure 7c) | validation/s2_radial_profile.py | JOGJAPULSE_PERIODS=signature |
| binary lattice of 2^15 x 1e-7 degree | validation/binary_lattice.py | defaults |
| pings at the sites in excess with 10-99 devices | validation/excess_small_sites.py | defaults |
| chance level of the cross | validation/cross_count.py | JOGJAPULSE_PERIODS=signature (the four periods; the default, three panel regimes, gives cross_count.csv) |
| support grades | validation/trust_layer.py | defaults (unflagged positions counted for both products; grades computed from 10 devices and published from 11, step 7; release/quality_flags.py publishes them with the levels of step 7) |
| behavioural checks | validation/behaviour_checks.py | defaults |
| Table 3 | release/home_location_full_period.py, release/tier1_presence.py, release/tier1_od.py with JOGJAPULSE_FILTER=sinks_v1.1 ("without defaults": the released input without the default class; J28b, with JOGJAPULSE_HOMET_VARIANTS=NV:sinks_v1.1, JOGJAPULSE_HOMET_OUT=home_transitions_nested.csv, JOGJAPULSE_HOMET_MIX=0), JOGJAPULSE_FILTER=lattice_v1.1 ("without S2-centre, cross, Android grid": the released input without these three classes, defaults kept; J34, with JOGJAPULSE_HOMET_VARIANTS=NL:lattice_v1.1, JOGJAPULSE_HOMET_OUT=home_transitions_nolattice.csv, JOGJAPULSE_HOMET_MIX=0), JOGJAPULSE_FILTER=device ("unflagged only") and JOGJAPULSE_FILTER=thin_v1.1 with JOGJAPULSE_THIN=2021-12:0.329056,2022-01:0.516116,2022-02:0.701694,2022-03:0.684681,2022-04:0.604679 ("random thinning": unflagged-only pings per month / retained pings per month; a ping is kept if
pmod(xxhash64(maid, timestamp, latitude, longitude), 10^6) / 10^6 is below the probability of its WIB month, with
Spark's xxhash64 and its default seed 42; one realisation, 19,503,298 pings inside DIY against 19,501,193 in the
unflagged-only run); validation/home_transitions.py (for the thinning with JOGJAPULSE_HOMET_VARIANTS=TH:thin_v1.1, JOGJAPULSE_HOMET_OUT=home_transitions_thin.csv, JOGJAPULSE_HOMET_MIX=0); validation/product_effects.py; validation/contribution_numbers.py for the row of monthly home-located devices (monthly_homes_kept_pct) | defaults |
| Figure 7 and its data | validation/plot_location_quality.py | defaults |
| numbers quoted in the article | validation/contribution_numbers.py | defaults |
| these files | release/quality_flags.py | JOGJAPULSE_REF=ref_strict (the default) |
| disclosure checks of these files | privacy/flags_check.py | none |

Cluster scripts read the source pings from JOGJAPULSE_SOURCE and write under JOGJAPULSE_OUT (quality/, output/);
local scripts take folders as arguments:
`python release/quality_flags.py <quality folder> <v1.1 output folder> <target folder>`;
`python privacy/flags_check.py <target folder> <folder with the released v1.1 CSV files>`;
`python validation/product_effects.py <v1.1 output> <output without defaults> <output of unflagged only> <home_transitions_table3.csv (validation/table3_transitions.py: the UF rows of home_transitions.csv, J18, and the rows of home_transitions_nested.csv, J28b, relabelled from NV to ND)> <flags/support_cell500m_daily.csv (the published grades)> <target csv> <output of the thinning> <home_transitions_thin.csv> <output without S2-centre, cross and Android grid> <home_transitions_nolattice.csv>`
Rules of Table 3 (validation/product_effects.py): the hourly profile of a kapanewon and month is the month's sum of
published n_maids in each hour over its monthly sum, hours without a published row counting as zero; r and the mean
absolute difference are computed for the kapanewon published in both v1.1 and the run in that month (78; 77 in April)
and their medians taken over them (a constant profile, which gives no r, did not occur). Top-k cells: k = 10% of the
month's v1.1 cells, half up (425, 448, 446, 140 and 106), the same k for the run and for the grade-ranked v1.1 grid,
which sums only rows graded A, B or AB; ties in a ranking go to the lower cell_id, or the lower origin and destination
code for the 20 largest flows. Population agreement: Pearson r of log home-located devices (counts of zero set to one)
against log population over the 78 kapanewon; the interval of the change is a paired bootstrap over kapanewon (5,000
resamples, NumPy default_rng with seed 20221215). Homes, in every run: the kapanewon with most nights, then most night
pings, then the lower kapanewon code. The random thinning is matched in expectation by month to the unflagged-only
run (one realisation).
(the thinning arguments give the column "Random thinning", the last two the column "Without S2-centre, cross, Android grid");
`python validation/contribution_numbers.py <work folder>`. Order: validation/plot_location_quality.py (writes
analysis_v4/figures/location_quality_figure.csv, which release/quality_flags.py needs for figure7_data.csv), then
release/quality_flags.py, privacy/flags_check.py, validation/product_effects.py and validation/contribution_numbers.py.
The work folder holds analysis_v4/quality/ (the
cluster aggregates), analysis_v4/tables/, analysis_v4/behaviour_v11/ and behaviour_uf/ (behaviour_checks.py with
JOGJAPULSE_OUT on the v1.1 output and on the output of JOGJAPULSE_FILTER=device), release_v1.1/ and
release_v1.2_candidate/flags/, cluster/logs/ (the driver logs of J1, J24b, J28b, J34 and variant_V6_device_v3, read for ping counts, and of J29, read for the fixed panel) and the product folders of the variant runs under cluster_runs/: j28b_nested_nd
(without defaults), j34_no_lattice (without S2-centre, cross, Android grid), variant_V6_device_v3 (unflagged only) and
j24b_thinning_v11 (thinning). The classification reads the judged sites and empirical centres from
release/data/quality_points.csv and release/data/s2_vendor_centres.csv (outputs of classify_locations.py, copied
there). The work folder also holds repo_full/ (this repository: release/data/default_points.csv, release/quality_flags.py
and privacy/flags_check.py are read); contribution_numbers.py writes analysis_v4/numbers.json in it and takes the
output folder of the unflagged-only run as an optional second argument. class_mix_hourly.csv and
class_mix_hourly_retained.csv come from validation/class_mix_source.py (J30). behaviour_checks.py
reads $JOGJAPULSE_OUT/output/ and writes to $JOGJAPULSE_FIG. The settings in this table are those of the runs; the
run specifications (in release/runs_manifest.csv) record the settings of each run; the manifests record the scripts and
output checksums, and the code bundle of each run holds the repository with release/data, including the two
non-distributed classification inputs (most run bundles do; J1, J10 and J12e lack one or both), which is why the
bundles are not published. release/runs_manifest.csv lists,
for every table, figure and flag file, the cluster runs, their steps and settings, the job ids and the checksum of the
code bundle of each run (`bundle_sha256`: SHA-256 of the bundle zip, first 16 hex digits; `code_py_sha256`: SHA-256
of the concatenation, over the .py files of the bundle sorted by their path in the zip, of the path in UTF-8, one NUL
byte and the file's bytes, first 16 hex digits; it identifies the code state of the run's bundle, which for the
earlier runs differs from the released scripts by later changes), and
the local steps. Runs made before the last change of a script or of a module it
imports (for example J12e, the classification, variant_V6_device_v3 and J29, whose Figure 7d mask was replaced by J31)
are identified there by their bundle. Nine runs (J17a, J18, J21, J23, J24b, J26, J27, J29, variant_V6_device_v3)
carried release/data/quality_points.csv with the labels before the support rule of step 4; the numbers taken from
them use only the unflagged, cross and S2-centre classes and the set of 1,587 judged sites, which the rule does not
change. J29 gives, per judged site and variant, the pairs, their devices and kapanewon shares and the median
distance; the classes of each variant, including the five-device conditions, are applied to these locally in
validation/contribution_numbers.py. J10 (cross_count.py) carried an older site table, which that script does not
read. JOGJAPULSE_HOMET_MIX=0 skips the class mix of the home pings in validation/home_transitions.py, which Table 3
does not use. What can be reproduced from what:
the procedure needs the source pings and runs only where they are held (the cluster runs); Figure 7b (to whole
percent) and 7c, support_summary.csv, the main values of the behavioural checks and the numbers quoted from the
flag files can be recomputed from flags/ and the released products; Figure 7d, Table 3, the variants of the
behavioural checks, the sensitivity analyses and the numbers that rest on unpublished aggregates
(analysis_v4/quality/) cannot be recomputed from the published files.
Local scripts that take no arguments read and write under JOGJAPULSE_OUT and JOGJAPULSE_FIG (defaults: sample_run/):
`JOGJAPULSE_OUT=<work>/analysis_v4 python validation/effective_resolution.py`, then
`validation/uncertainty_table.py` with the same setting;
`JOGJAPULSE_OUT=<work>/analysis_v4 JOGJAPULSE_FIG=<work>/analysis_v4/figures python validation/plot_location_quality.py`;
`JOGJAPULSE_OUT=<work>/cluster_runs/j1_baseline_v11 JOGJAPULSE_FIG=<work>/analysis_v4/behaviour_v11 python
validation/behaviour_checks.py` (j1_baseline_v11 holds output/ with the v1.1 products, identical to the release), and
the same with cluster_runs/variant_V6_device_v3 and behaviour_uf. Full order:
make_s2_centres, apply_site_support, table3_transitions, effective_resolution, uncertainty_table, plot_location_quality, behaviour_checks (twice), quality_flags
(its second argument is the release folder release_v1.1 with README.md), flags_check, product_effects,
contribution_numbers.

## Procedure

1. **Sites.** A site is a coordinate pair rounded to the 1e-5 degree lattice (`site_id` = latitude and longitude
   in units of 1e-5 degree, joined by `_`). Numeric forms of one coordinate that round to the same key (for example
   single- and double-precision copies) are one site, and its device count covers their distinct devices together,
   so a site can hold more devices than any exact pair (largest default site: 51,997 devices; largest exact pair:
   46,630). In the classification, a judged site also covers its 8 lattice neighbours; where two sites overlap, a
   default wins, then the nearer site, then the lower key (latitude, then longitude, in units of 1e-5 degree; when the pairs for judging are collected, all judged sites
   have one class, so a neighbour of two sites goes to the nearer site, then the lower key). Pings at neighbours take the site's class but are not
   counted in its devices or pings, so the default class (11.57 million source pings) slightly exceeds the
   sum of the pings at the 237 default sites (11.54 million). The 450 local and 900 unresolved sites hold 0.81 and
   0.74 million pings.
2. **S2 centres.** The computed centre of each S2 level-12 cell is the cell centre returned by the S2 geometry
   library (s2sphere 0.2.5; its cell ids agree with Apache Sedona's ST_S2CellIDs). The empirical
   centre of a cell is the site with the most pings within 5 m of the computed centre (ties: lowest key). The 417
   empirical centres lie on average 1.8 m from the computed ones (within 5 m by construction); 12 of them rest on
   very few (fewer than five) pings and may be ordinary positions, and the 373 with at least 100 pings lie on average
   1.75 m (at most 3.9 m) away. Cells without one use the computed centre moved 1.15 m south and 1.31 m east, the median offset of a first
   classification run (the 417 centres give 1.11 m and 1.32 m, with 111,194 m per degree). The empirical centres
   are not published (they rest on positions of identifiable small groups in some cells); the classification reads
   them from release/data/s2_vendor_centres.csv (a historical name: the centres are empirical, not attributed to the vendor), which, like release/data/quality_points.csv (exact site counts),
   is not distributed.
3. **Classes**, in this order (the first match wins):
   - `s2_centre`: within 50 m of the computed centre of the ping's own S2 level-12 cell;
   - `cross`: more than 50 m from the empirical centre of the cell, with exactly one coordinate within 1e-5 degree
     (about 1.1 m) of the empirical centre's. The two 50 m conditions use the two centres, so on the two lines
     stretches less than 5 m long just inside 50 m of the empirical centre but more than 50 m from the computed one
     stay `unflagged` (and, on the opposite arms, stretches just outside 50 m of the empirical centre are
     `s2_centre`);
   - `android_grid`: within 3 m of a node of a 2 km grid with latitude step 2000/111000 degree and longitude step
     2000/(111000 cos(node latitude)) degree, both from 0 degrees, the grid of the approximate-location
     obfuscation in the Android Open Source Project (LocationFudger); the match is a coincidence of coordinates,
     not an identified operating system;
   - `default`, `local` or `unresolved`: at a judged site or one of its 8 neighbours on the 1e-5 degree lattice
     (step 4);
     `decimals` of a site is the larger number of decimals of its two coordinates, after rounding to 1e-5 degree and
     dropping trailing zeros;
   - `coarse`: at most two decimals;
   - `unflagged`: none of the above; it means only that no signature was assigned (it includes positions on the
     binary lattice of step 10 and part of the pings at excess sites with 10-99 devices).
4. **Judged sites.** Every site with at least 10 devices is tested: expected count = the larger of the median of
   its 8 neighbours on the lattice of its own precision (step 10^-d degree for d decimals; empty neighbours count as
   0; the lower median of the 8 values) and the mean devices per occupied site with d decimals; the site is in
   excess if the Poisson upper-tail probability is below 0.01 / (number of occupied sites with d decimals) and it has
   more devices than its 8 neighbours together. This is a screening score with a nominal Bonferroni threshold: the
   expected count is estimated from the data and the fit of the Poisson model to spatial device counts is not shown,
   so the threshold does not establish a family-wise error rate. Sites with at most two decimals are coarse by precision and are not
   tested. A site is judged if it has at least 100 devices, does not itself lie within 50 m of a computed S2 centre,
   on a cross line or on an Android-grid node, and is in excess (called over-reported in the article) or has at most two decimals (1,587 sites). Judging
   uses reference positions: unflagged pings more than 100 m from the computed centre of their S2 cell and outside
   the square of +-5 lattice steps (1e-5 degree in each coordinate) around any judged site (all judged sites are
   excluded before any is classified). All distances in metres are great-circle (haversine) distances on a sphere of
   radius 6,371 km for the classes, pairs and references; the distance to the lines, the centre offsets and the ring
   areas use 111,194 m per degree, and `distance_to_s2_centre_m` is measured in UTM 49S. For each ping at the
   site or at one of its 8 lattice neighbours, the same device's reference nearest in time (the earlier one if an
   earlier and a later one are equally near; at equal timestamps, ties by latitude, then longitude; never the ping itself) is paired
   if it is at most 30 min away. One reference can serve several pings, so pairs are not devices. The number of pairs
   and their median distance (Spark's percentile at 0.5, interpolated between the two middle distances) use all pairs; the share in the site's kapanewon uses the pairs whose
   two positions lie inside DIY. A site is supported if it has at least 20 pairs from at least 5 distinct devices,
   and pairs with both positions inside DIY from at least 5 distinct devices. A supported site is `default` if fewer
   than half of its DIY pairs lie in the site's kapanewon and the median distance exceeds 1.1 km (the 0.01 degree
   step), otherwise `local` (supported, not a default: this does not show that the coordinate is a measured
   position; the rule cannot detect a fallback used only by devices of its own kapanewon, such as a kapanewon
   centroid); a site that is not supported is `unresolved` (875 of the 900 have fewer than 20 pairs,
   25 have pairs from fewer than five devices). The thresholds (100 devices, 20 pairs, 5 devices, half, 1.1 km,
   30 min) were set by judgement, not fitted. Hence a site is `local` whenever at least half of its DIY pairs lie in
   its kapanewon, even if their median distance exceeds 1.1 km (53 such sites, 0.41 million pings), and `local`
   includes 10 sites with at most two decimals, among them the 18th removed site (7.90 S, 110.13 E), whose pairs lie
   mostly in its large rural kapanewon. The pairs of every default site come from at least 5 devices in all and 5
   inside DIY; 25 sites have at least 20 pairs from fewer than five devices and are `unresolved`.
   Sensitivity (validation/review_checks.py, J29; numbers in the article): the classes were recomputed with time
   windows of 1, 5, 10 and 60 min, with the strict references of step 5, with strict references also more than 1 km
   from the S2 centre (`ref_far`), with references outside the square of +-5 steps around the 40,610 sites in excess with
   10-99 devices, and with both. Between `default` and `local` at most 11 sites change in any of these variants (12
   in combinations of other windows with other references); the other changes concern support: stricter
   references leave fewer pairs, so with strict references also more than 1 km from the S2 centre and outside the small
   sites in excess, 151 of the 237 defaults (0.77 of the 5.2 million retained pings of the default class) are no
   longer defaults (148 `unresolved`, 3 `local`), and with a 60 min window 88 unresolved sites gain
   support, 37 of them as defaults. Counting each device once instead of each pair (J32: the kapanewon share and
   the median distance over devices), 23 sites move between `default` and `local` (0.20 million pings); in a
   default site one device holds a median 18% of the pairs, and one device holds most pairs in 18 default and 11
   local sites.
   Sensitivity of the classes (sites of the 1,587; threshold rows computed in validation/contribution_numbers.py from
   quality_points.csv, reference and window rows from J29, the last row from J32):

   | Variant | Sites changing class | Between `default` and `local` | Supported to `unresolved` | `unresolved` to supported | Source pings at changed sites (million) |
   |---|---|---|---|---|---|
   | share 0.4 | 11 | 11 | 0 | 0 | 0.61 |
   | share 0.6 | 6 | 6 | 0 | 0 | 0.15 |
   | distance 0.5 km | 30 | 30 | 0 | 0 | 0.02 |
   | distance 2 km | 63 | 63 | 0 | 0 | 0.09 |
   | 10 pairs | 72 | 0 | 0 | 72 | 0.11 |
   | 50 pairs | 132 | 0 | 132 | 0 | 0.26 |
   | 3 devices | 12 | 0 | 0 | 12 | 0.02 |
   | 10 devices | 50 | 0 | 50 | 0 | 0.19 |
   | window 1 min | 189 | 11 | 178 | 0 | 0.75 |
   | window 5 min | 99 | 9 | 90 | 0 | 0.36 |
   | window 10 min | 62 | 5 | 57 | 0 | 0.20 |
   | window 60 min | 91 | 3 | 0 | 88 | 0.12 |
   | wider margins (step 5) | 18 | 2 | 16 | 0 | 0.07 |
   | references more than 1 km from the S2 centre | 508 | 11 | 497 | 0 | 1.11 |
   | references outside the small sites in excess | 435 | 8 | 427 | 0 | 0.39 |
   | both | 564 | 8 | 556 | 0 | 1.28 |
   | each device counted once | 23 | 23 | 0 | 0 | 0.20 |
   Sites in excess with 10-99 devices are not judged (40,610 sites with 4.0 million source pings,
   3,517 of them at S2 centres); their pings keep a signature class or stay unflagged. validation/excess_small_sites.py
   (J27) counts them: 2.2 million of them are unflagged, 11% of all unflagged pings (26% in December, 22% from 1 to
   18 January, 7.0% from 19 January to 15 February, 0.35% afterwards); 1.0 million are cross and 0.76 million
   S2-centre positions. Two small areas hold 1,056 of the 1,587
   judged sites (562 within 2 km of 7.83 S, 110.39 E, 53% of them reported on one day, 51 on one longitude;
   494 within 2 km of 7.66 S, 110.32 E, 95% reported on one day), with 2.9 and 3.6 pings per device and site; they are judged
   site by site. Sites reported on at most two days are classified
   like the others but not listed in `location_quality_sites.csv` (Conventions). The "lattice of its own precision" of the test has a
   step of 10^-d degree; the 8 neighbours that take a site's class and the 5 steps of the reference exclusion are on
   the 1e-5 degree lattice.
5. **Separation** (`signature_separation.csv`). Every ping of a class is a subject (for `unflagged`, every unflagged
   ping). The strict references are the device's unflagged positions more than 100 m from the computed centre of
   their S2 cell, more than 5 m from both lines through the empirical centre, more than 10 m from an Android-grid
   node and outside the square of +-5 lattice steps around a judged site. A subject is paired with the strict reference nearest in
   time (ties as in step 4) if that reference is at most 1 min away and both positions lie inside DIY. Each subject is used once; one reference can serve several
   subjects. Distances are counted in bins with edges 0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 500,
   750, 1000, 1250, 1500, 1750, 2000, 2500, 3000, 4000, 5000, 7500, 10000, 15000, 20000, 30000 and 50000 m (empty
   bins included; the last bin is open and taken as 50-75 km); quantiles are interpolated linearly within a bin. A
   separation includes the device's movement and the error of both positions; for `unflagged` it measures the
   consistency of consecutive positions, not their accuracy. `same_published_cell_500m_pct`: share of pairs whose
   two positions lie in one cell of the published 500 m UTM grid (EPSG:32749, as in tier1_presence.py);
   `same_s2_cell_pct`: share of pairs whose two positions lie in one S2 level-12 cell (Sedona ST_S2CellIDs).
   `same_cell_*`: for distance d (bin midpoint; 62.5 km for the last bin) and cell side L,
   p = E_t[(1-|d cos t|/L)+ (1-|d sin t|/L)+] with t uniform on [0, pi/2]: the probability that a square grid with a
   random origin and orientation puts both positions in one cell, averaged over the pairs; at 500 m it is close to
   the published grid. Within 1 min, validation/separation_support.py also splits the pairs by the time between the
   two positions (<=10 s, 10-30 s, 30-60 s): the separations of `s2_centre`, `cross` and `default` do not shrink at
   <=10 s (95%: 7.8, 3.3 and 41 km), those of `unflagged` do (140 m within 10 s, 520 m at 30-60 s). `same_kapanewon_*`: share of pairs whose two positions lie in one kapanewon, by the area of the
   subject (city = Kota Yogyakarta). All computed on all source pings. Pairs exist for 0.05-4.61% of the pings of the
   signature classes over the whole period, mostly from devices with dense records,
   so the results are conditional on such pairs. For `default` and `local`, separation and agreement are partly
   set by the classification rule (step 4), which uses pairs of the same kind (at most 30 min apart).
6. **No fit rule.** The separation table describes the signatures; it does not decide the grades.
7. **Support grades.** For a published row, q = share of its devices with at least one unflagged position in that row (both
   products). From 50 devices: A if q >= 0.9, B if 0.5 <= q < 0.9, C if q < 0.5 (round-number cut-offs set by
   judgement, the same for both products); with 11-49 devices: `AB` if q >= 0.5, C otherwise; rows with fewer than 11
   devices get `-`. These levels keep a grade, alone or with `n_pings`, from bounding a group of fewer than five
   devices: with 11-49 devices, `AB` means that at least half the devices have an unflagged position, so it bounds
   those without one by floor(n/2), at least five, and C that fewer than half have one, so it bounds those with one by
   ceil(n/2) - 1, at least five; from 50 devices, A leaves at most a tenth without one,
   at least five, and bounds the flagged pings of a kapanewon-hour by n_pings - ceil(0.9 n), at least five. One
   unflagged position is enough, so q rises with the activity of the
   devices, and a grade concerns devices (`n_maids`), not pings: a grade-A row can hold many flagged pings. In the
   kapanewon product, the S2-centre, cross and local positions of densely recorded devices often lie in the same
   kapanewon as their paired reference and default positions almost never (`same_kapanewon_*` in
   `signature_separation.csv`), so a grade C there need not mean a wrong count unless defaults weigh heavily (at night
   in March and April); this cannot be tested for sparsely recorded devices. Grades are
   heuristic indicators of support by unflagged positions, not bounds on positional accuracy: before mid-February,
   unflagged positions include the excess of step 8 and the binary lattice of step 10 (counted as support), and
   positions of other classes may lie in the same unit as their reference.
8. **Excess near the S2 centres** (Figure 7c, `figure7_data.csv`). For period p and 10 m ring k around the computed
   centres, A(k) = mean share of a cell's area in ring k over the 527 cells whose centre lies in DIY (Monte Carlo,
   release/quality_flags.py ring_area_share: 30,000 uniform points in each cell's bounding box, those inside the cell
   kept, seed 20220403, planar distances at 111,194 m per degree; the sampling error of a ring's share is about 1%
   at 60-100 m, so ratios between adjacent rings can differ from the analytic ones by a few percent), and
   r_p(k) = (unflagged pings of p in ring k / A(k)) divided by the median of that density over the rings at
   1.2-1.5 km (pings from all cells; the normalisation approximately cancels the difference between the two cell
   sets, which lies in the cells on the DIY border). Unsmoothed, r_p first
   falls to 1 at 1.3 km until 18 January and at 1.06 km from 19 January to 15 February. For comparison, a disc of
   radius 1 km covers pi km^2, 52% of the mean area of these cells (5.98 km^2), so a 500 m cell placed at random lies
   within 1 km of the centre of its S2 cell with a probability of about 52% (59% of the cells in `cell500m_lattice.csv`
   do; the article sets that against the level for moved centres, Conventions); likewise a position spread uniformly over a cell lies within 50 m of its centre with a
   probability of 0.13% (pi 50^2 m^2 / 5.98 km^2). The excess of period p is the sum over 50 m <= k < 1 km of
   pings_p(k) * max(0, 1 - r_late(k) / r_p(k)), with late = 16 Feb-30 Apr, as a share of all unflagged pings of p;
   stopping at 1 km, where r_p is still above 1, leaves out any excess beyond it, while setting negative differences
   to zero can add to it, so the direction of the error against the unknown number of displaced positions is not known.
   It compares profiles of different panels; it does not identify displaced positions. The later profile itself is
   1.4 times its far density at 60-100 m (pooled), and differences in panel composition and spatial activity may move the estimate either way. With
   areas and pings from the same 527 cells (s2_radial_placebo.csv, `true`) it is 41% (December), 46% (1-18 January)
   and 12% (19 January-15 February). validation/s2_radial_placebo.py also counts the profile around a placebo point
   in each cell (the computed centre moved by 0.37 and 0.29 of the spacing of the centres; it gives 0.8-1.7%), but
   that point lies about 1.1 km from the true centre, so its reference rings at 1.2-1.5 km cross the excess and the
   control is biased towards no excess; it is not used in the article (the other two shifts of step 9 put the point
   outside the cell). Unsmoothed, r_p falls to 1 at 0.98-1.36 km until 15 February depending on the reference band,
   so the extent of the excess is not well defined beyond about 1 km. The denominators (all unflagged pings of the
   period) are 4,518,912 (1-31 Dec), 2,008,198 (1-18 Jan), 8,598,520 (19 Jan-15 Feb) and 4,383,290 (16 Feb-30 Apr).
   Across cells (validation/s2_radial_cells.py, J26; per-cell area shares by sampling): of the cells with at least
   1,000 unflagged pings in a period, 90% (December), 92% (1-18 January), 69% (19 January-15 February) and 46%
   (16 February-30 April) have a higher density 50-500 m from the centre than 1.2-1.5 km away (median ratios 7.4,
   8.0, 1.8 and 0.88). With equal weights for the cells or without the 10% of cells with most pings the estimate is
   36-51%, 36-50% and 13-21%; a bootstrap over cells (500 resamples) gives 33-53%, 39-57% and 9-17%. These three
   variants are shares of the unflagged pings within 1.5 km of the centres of the cells used, on which the pooled
   estimate is 42%, 48% and 12%.
   With reference bands of 1.0-1.2,
   1.1-1.3 and 1.3-1.5 km instead of 1.2-1.5 km the excess is 37-46% until 18 January and 11-13% from 19 January to
   15 February. The main values are computed in validation/contribution_numbers.py from
   location_quality_figure.csv and s2_radial_profile.csv; the reference bands, the extent and the distribution by
   distance from `figure7b_rings.csv` (which gives the same values).
9. **Chance level of the cross.** validation/cross_count.py counts the pings more than 50 m from the empirical centre
   with one coordinate within 1e-5 degree of the centre's, over the 417 cells with an empirical centre, in each of
   the four periods, as a share of all source pings of the period (JOGJAPULSE_PERIODS=signature). Against the true
   centres this gives 7.6%, 10.0%, 5.4% and 0.6%, the cross class of Table 2; against a placebo centre, the
   empirical centre moved by (0.37, 0.29) of the spacing of the S2 centres (0.02057 degree in latitude, 0.02383
   degree in longitude), it gives 0.05-0.12%. Two further placebo centres, moved by (0.61, 0.17) and (0.23, 0.71),
   lie outside the cell, so only one of their lines crosses it (0.02-0.07%). A position spread uniformly over a cell
   lies on one of the two lines with a probability of about 0.2% (two bands 2.2 m wide) to 0.3% (three 1e-5 degree
   lattice values on each line). validation/contribution_numbers.py also counts the 1,587 judged sites within 5 m of
   one of the two lines (23, all 2.2 or 4.4 m from a line, so none on it within the 1e-5 degree tolerance) and the
   shares of the excess that fall in the 395 grid cells holding an S2 centre (25-26%, against their 6.9% of the
   cells).
10. **Binary lattice** (not a class in this release). validation/binary_lattice.py counts the pings whose two
   coordinates lie within 1e-5 degree of a node of the lattice of 2^15 x 1e-7 = 0.0032768 degree (about 360 m),
   counted from 0 degrees, as if the coordinates had been stored as integers of 1e-7 degree with the lowest 15 bits
   cleared. They are 2.2% of all source pings (2.7%, 3.6%, 2.2% and 0.09% in the four periods), against 0.16% on the
   same lattice moved by half a step; 34% of `local`, 29% of `unresolved`, 1.9% of `unflagged` (4.1% in December, 0.06% after 16
   February), 0.9% of `default` and below 0.1% of the S2-centre, cross and Android-grid classes; 219 of the 1,587 judged sites lie on it. The
   lattices of 2^14 and 2^16 x 1e-7 degree give 2.4% and 0.8%; the lattices are nested, so we report the concentration
   at a spacing of 2^15 x 1e-7 degree (0.0032768 degree) without identifying an operation; its generating mechanism is unknown.
11. **Android.** The Android-grid class matches the 2 km grid of LocationFudger in the Android versions current in
   2021-2022 (Android Open Source Project,
   frameworks/base/services/core/java/com/android/server/location/fudger/LocationFudger.java). The S2-centre
   positions are not explained by that grid: they do not lie on it.

## Files

| File | Content | Columns |
|---|---|---|
| `support_cell500m_daily.csv` | grade of every published row of `presence_cell500m_daily.csv` | `cell_id`, `date`, `grade` |
| `support_kapanewon_hourly.csv` | grade of every published row of `presence_kapanewon_hourly.csv` | `kapanewon_code`, `date`, `hour`, `grade` |
| `support_summary.csv` | per product file (`presence_cell500m_daily`, `presence_kapanewon_hourly`) and month (`YYYY-MM`): share of rows and of device presence (sum of `n_maids`) by grade (A, B, `AB`, C, `-`) | `product`, `month`, `grade`, `rows_pct`, `presence_pct` |
| `class_mix_daily.csv` | the main classes of all pings kept by the released rule, per WIB date: distinct devices and share of all retained pings (whole percent); local, unresolved, Android-grid and coarse positions are left out | `date`, `quality_class`, `devices`, `pings_pct` |
| `location_quality_sites.csv` | judged sites reported on more than two days, except 3 (see Conventions), by `site_id`; `site_class` `default`, `local` or `unresolved` (step 4); `reference_pairs` blank for `unresolved`; `median_over_1_1km`: median pair distance above 1.1 km (blank for `unresolved`); `on_binary_lattice` (step 10) | `site_id`, `latitude`, `longitude`, `decimals`, `site_class`, `devices`, `pings`, `reference_pairs`, `median_over_1_1km`, `on_binary_lattice` |
| `signature_shares.csv` | share of pings per class and period, of all source pings and of the retained pings (Table 2) | `pings`, `period`, `quality_class`, `share_pct` |
| `signature_separation.csv` | per class and period, step 5; `devices`: distinct devices behind the pairs, rounded like `pairs` | `quality_class`, `period`, `pairs`, `devices`, `pairs_pct_of_pings`, `separation_67_m`, `separation_95_m`, `same_published_cell_500m_pct`, `same_s2_cell_pct`, `same_cell_500m_pct`, `same_cell_2km_pct`, `same_kapanewon_pct`, `same_kapanewon_city_pct`, `same_kapanewon_kabupaten_pct` |
| `figure7_data.csv` | plotted values of Figure 7b (share of source pings, whole percent) and 7c (panel a is a schematic without data; running mean of r over three rings, two at the ends, at ring midpoints) | `panel`, `class_or_period`, `date_or_ring_midpoint_m`, `value` |
| `figure7b_rings.csv` | unflagged pings per period and 10 m ring from 50 m to 1.5 km around the computed centres, summed over all cells, and the mean share of a cell's area in the ring over the 527 cells whose centre lies in DIY (step 8) | `period`, `ring_from_m`, `unflagged_pings`, `area_share` |
| `cell500m_lattice.csv` | every published 500 m cell; distance from the cell centre to the nearest computed S2 centre, and the S2 level-12 cell that contains the cell centre (join with `s2_level12_cells.csv` to aggregate the grid to S2 cells) | `cell_id`, `holds_s2_centre`, `distance_to_s2_centre_m`, `s2_token` |
| `s2_level12_cells.csv` | the 2,015 S2 level-12 cells of the fixed box | `s2_id`, `s2_token`, `s2_lat`, `s2_lon`, `wkt` (cell outline, WGS 84) |

## Conventions and disclosure control

- **Class names**: `s2_centre`, `cross`, `android_grid`, `default`, `local`, `unresolved`, `coarse`, `unflagged`
  correspond to S2 centre, Cross, Android grid, Default, Local, Unresolved, Coarse and Unflagged in the article; in
  the code they are `cell`, `cross`, `android_grid`, `sink`, `shared`, `unresolved`, `coarse` and `device`
  (`device_baseline` for the unflagged pairs).
- **Keys**: `s2_id` is the 64-bit S2 cell id (integer); `site_id` as in step 1; `cell_id` as in the products.
- **Periods** (WIB dates): `1-31 Dec` 2021, `1-18 Jan`, `19 Jan-15 Feb`, `16 Feb-30 Apr` 2022, and `all`.
- **Days from 07:00 WIB**: Figure 7d (the first panel regime: from the start of the data to 06:59 WIB on 1 January),
  the pre-dawn check, the anomalies of 3 and 19 April and the steps of the February panel change use 24-hour days
  from 07:00 WIB (00:00 UTC), as in release/panel_calendar.py; the daily device counts of the released products
  change at this hour (validation/panel_regimes.py), but the signature changes of 19 January and 15 February fall in
  the hours starting at 01:00 and at 21:00-22:00 WIB.
- **Chance levels with moved centres** (validation/contribution_numbers.py, s2_placebo): the whole lattice of
  computed S2 centres is moved by one random offset, uniform over one spacing (0-0.02057 degree in latitude,
  0-0.02383 degree in longitude; 500 offsets, seed 20221215), and for each offset the share of the judged sites
  50-500 m from the nearest moved centre and the share of the published 500 m cells within 1 km of one are counted
  (planar distances at 7.8 S). Judged sites outside the two small areas of step 4: 34% observed against 13 +- 7%
  (mean +- standard deviation; default sites 19% against 13 +- 4%); published cells within 1 km of a centre: 59%
  against 52 +- 3%, no offset reaching the observed share.
- **Rounding**: every rounded value is rounded once, half up, from unrounded results: class-mix shares and
  Figure 7b to whole percent; `support_summary` shares to 0.1 percentage point; `signature_shares` and
  `pairs_pct_of_pings` to 0.01; separation quantiles to two significant figures; same-cell and same-kapanewon shares
  to whole percentages; `pairs` to 10 (below 1,000) or 100; Figure 7c to 0.001; `area_share` to 1e-8;
  `distance_to_s2_centre_m` to 1 m; site coordinates to 1e-5 degree; S2 centres and outlines to 1e-9 degree. No exact count below 81 devices or 2,500 pings
  appears in the files (`class_mix_daily.csv` has at least 81 devices per class and date; ring totals of unflagged
  pings are at least 2,500; the totals quoted in this README are larger, apart from the statements about releases
  v1.0 and v1.1 in Residual exposure, the 12 empirical centres of step 2, the 25 unresolved sites and the 12 sites
  of the three-device variant of step 4, the sites dominated by one device (step 4, Residual exposure) and the 1,115
  masked bins of Figure 7d).
- **Class mix**: `class_mix_daily.csv` lists only the four main classes (`s2_centre`, `cross`, `default`,
  `unflagged`), each with at least 81 devices on every date, so nothing is blank. Local, unresolved, Android-grid and
  coarse positions (40% of the retained pings on 1 December, then at most 8.6% of a day's) are left out, since they
  fall below 81 devices on some dates, and with shares in whole percent the smaller classes cannot be derived from
  the remainder (on 1 December the remainder is 40% of the pings, 41% from the rounded shares). `devices` counts the
  distinct devices of one class; devices of different classes do not add up. Mixes per kapanewon and month are not
  published: in their small units the rare classes could not be protected without suppressing most rows.
- **Separation**: the published-grid and S2-cell agreements need at least five pairs on each side; statistics need
  at least 400 pairs (20 beyond the 95% quantile) from at least 20 devices (the
  published quantiles and same-cell shares rest on at least 334 devices, the per-period same-kapanewon shares of Kota
  Yogyakarta on at least 81 devices); the three same-kapanewon shares
  (all, city, kabupaten) are shown only together, each with at least 20 pairs in its area and at least 5 on each
  side; a class with any blank period keeps only its `all` row.
- **Sites**: `devices` (`100-999`, `1000-9999`, `>=10000`), `pings` (`<10000`, `10000-99999`, `100000-999999`,
  `>=1000000`) and `reference_pairs` (`20-99`, `100-999`, `>=1000`; blank for `unresolved` sites, whose band would
  otherwise show, for a band of 20 or more, that their pairs come from 1-4 devices) in bands; no dates; of the distance
  statistics only whether the median pair distance exceeds 1.1 km (`median_over_1_1km`, supported sites); sorted by
  `site_id`. Exact counts or dates could be set against published cell-day counts or against
  release/data/default_points.csv (the removed coordinate pairs with their pings); checked site by site, the bands are
  consistent with both and narrow nothing below five (devices of different sites in one cell may overlap, so lower
  bounds of several sites cannot be summed). Sites reported on at most two days (944) are not listed, because a band could single
  them out on one day. For every other site, the 500 m cell must be published on at least three days, since a listed
  site is reported on at least three, and the cell's published counts, summed over the period, must reach the lower
  bound of the site's device band plus five; otherwise some of its devices would have been in the cell on unpublished
  days. The 18 removed sites are exempt: their bands are already reached by their removed pairs in
  release/data/default_points.csv, so the bands say nothing about the pings that remain in the products at other
  numeric forms of these keys (about 0.23 million; two of these sites lie in cells published on fewer than three
  days, one on two days and one on none); privacy/flags_check.py checks this. 3 sites fail and are not listed; 640 sites are listed.
- **Figure 7 data**: panel (b) in whole percent (a day's values need not add up to 100); the figure draws panel (b)
  from these rounded values, as a raster image also in vector output, so that no unrounded share can be read from it;
  in panel (d), bins with fewer than 25 pings or fewer than five devices (validation/review_checks.py, J31) are drawn
  like empty ones; a class with fewer than five devices on a date rounds to 0
  (release/quality_flags.py checks this against the device counts of the retained pings; the source pings add only
  the removed coordinate pairs, which are default and local positions, so the check is exact for the other classes
  and stricter than needed for these two).
- **Signature shares**: every class has a row in every period; a share is blank where the class is absent or could
  rest on fewer than five devices (checked against the
  hourly device counts of the class in the period).
- **Checks**: privacy/flags_check.py checks on the published files: only the listed files; the four classes, at
  least 81 devices and whole percent in the daily mix; whole percent in Figure 7b; pair shares blank with pair counts,
  statistics only with at least 400 (rounded) pairs, the three same-kapanewon shares together, only `all` rows for a
  class with a blank period, and the rounding of pairs, quantiles and shares; ring totals; shares to 0.01 in
  `signature_shares.csv`; bands and no dates in the site list; grades only in the support files; and, given the
  released products, the published days and the margins of the sites' cells, one grade per published row with `-`
  exactly below 11 devices, `AB` or C for 11-49 devices and A, B or C from 50, and the lattice covering exactly the
  published cells. release/quality_flags.py applies the rules that need unpublished counts
  (pairs and devices behind each statistic, the 20 pairs and 5 on each side of a share, short-lived sites).
- **Residual exposure**: no file gives a device count below five; the thresholds behind the other statistics count
  devices, pairs or pings as listed here (`unresolved` marks the sites without the support of step 4):
  pair counts on at least five devices; separation statistics on at least 400 pairs from at least 20 devices (the
  separation quantiles on at least 334 devices, every separation and agreement value of Table 2 on at least 154); the shares that count pairs (`same_published_cell_500m_pct`,
  `same_s2_cell_pct` and the three `same_kapanewon_*` shares) on at least 20 pairs with at least five pairs (not
  devices) on each side (`same_cell_500m_pct` and `same_cell_2km_pct` are probabilities
  computed from the distance distribution and have no sides); the class `default` or `local` of a site on pairs
  from at least five devices in all and five inside DIY (step 4; counts of sites and pairs, such as those in this
  README, aside); and every drawn bin of Figure 7d on at least 25 pings and five devices (1,115 bins with at least 25
  pings are drawn empty because fewer than five devices are behind them). The grade levels (step 7) are chosen so
  that no grade, alone or with `n_pings`, bounds a group of fewer than five devices; privacy/flags_check.py checks the
  levels against the published device counts. In 18 default and 11 local sites one device holds most of the pairs and so can
  decide the class (and, for local sites, `median_over_1_1km`) (five devices are behind every class, but not with equal weight).
  Twelve empirical centres rest on fewer than five pings. They are not published, no listed site lies in their cells, and
  the 21 listed sites within 5 m of a cross line lie in cells whose empirical centres rest on thousands of pings. The ring
  totals of Figure 7c are pooled over at least 113 cells per ring and period and protected by their size (at least 2,500
  pings), not by a device count.

  Within v1.1, od_summary.csv reports the 103 intra-zonal OD rows and 47 daytime origin totals removed by complementary
  suppression, so each such blank shows that a group of one to four devices exists. That suppression was applied in one
  pass. It therefore leaves a second-order bound on a further group of one to four devices in seven origin-months and a
  third-order bound (at most three devices, possibly none) in 36 more. n_pings - n_maids of a kapanewon-hour bounds the
  devices with more than one ping there (exactly one such device in 1,880 rows).

  Release v1.0 kept the default coordinates and had no complementary suppression. A comparison of v1.0 with v1.1 isolates
  groups of one to four devices, some of them single devices. We found these kinds:
  devices present only at a removed coordinate (5,296 kapanewon-hours and 41 grid rows differ by one to four devices),
  devices whose monthly home moved when the default coordinates were removed (125 origin totals and 738 flows),
  devices seen in daytime only at a removed coordinate (14 daytime totals and 100 flows), and
  groups that v1.1 suppresses and v1.0 shows (54 of the 96 intra-zonal flows removed in the kapanewon without a removed
  coordinate pair, and some of the blank daytime totals).
  For a single device this can show its monthly home and whether it visited a kapanewon in daytime. The list need not be
  complete. These groups are not identified persons, but single devices can be singled out. Users must not attempt to
  single out or re-identify devices. Restricting access to the OD and presence files of v1.0, its
  validation_night_presence_kapanewon.csv and its tier1_summary.csv prevents further access through that record only. It
  does not reach copies already downloaded, other files computed before the default coordinates were removed, or the
  groups within v1.1. The flags do not by themselves
  protect against disclosure through linked outputs.
"""


MIN_PAIRS = 20        # fewest pairs behind any published count or share
MIN_PAIRS_STATS = 400  # fewest pairs behind a separation statistic (20 beyond the 95% quantile)
MIN_DEVICES_STATS = 20  # fewest distinct devices behind a separation statistic (separation_support.csv)
CLASSES_OUT = ["s2_centre", "cross", "android_grid", "default", "local", "unresolved", "coarse", "unflagged"]
MIX_CLASSES = ["s2_centre", "cross", "default", "unflagged"]  # classes of class_mix_daily.csv (at least 81 devices a day)
PERIOD_DATES = {"1-31 Dec": ("2021-12-01", "2021-12-31"), "1-18 Jan": ("2022-01-01", "2022-01-18"),
                "19 Jan-15 Feb": ("2022-01-19", "2022-02-15"), "16 Feb-30 Apr": ("2022-02-16", "2022-04-30"),
                "all": ("2021-12-01", "2022-04-30")}


def half_up(x, nd=0):
    """Round half away from zero (once, at publication)."""
    if x != x:
        return np.nan
    from decimal import ROUND_HALF_UP, Decimal
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def two_sig(x):
    """Two significant figures (quantiles, so that bin counts cannot be solved back)."""
    if x != x or x == 0:
        return x
    return half_up(x, 1 - int(np.floor(np.log10(abs(x)))))


def separation_table(quality):
    """Table of steps 5-6 with disclosure control: statistics need at least MIN_PAIRS_STATS pairs (20 beyond the 95%
    quantile); a same-kapanewon share needs at least 20 pairs in its area and at least 5 on each side, and the three
    shares (all, city, kabupaten) are shown together or not at all; a class with any blank period keeps only its
    'all' row; pairs are rounded (10 below 1,000, else 100), quantiles to two significant figures, shares to whole
    percentages, all half up from unrounded values."""
    e = pd.read_csv(os.path.join(quality, "effective_resolution.csv"))
    e = e[e["reference"] == REFERENCE].set_index(["period", "measure"])
    h = pd.read_csv(os.path.join(quality, "displacement_histogram.csv"))
    h = h[(h["reference"] == REFERENCE) & (h["gap_band"] == "<=1 min")]
    h["same_zone"] = h["same_zone"].astype(str).str.lower() == "true"
    h = pd.concat([h, h.assign(period="all")])
    src = pd.read_csv(os.path.join(quality, "class_mix_hourly.csv"), parse_dates=["date"])
    sup = pd.read_csv(os.path.join(quality, "separation_support.csv"))  # validation/separation_support.py
    sup = sup[sup["reference"] == REFERENCE].set_index(["period", "measure", "area"])
    rows = []
    for (period, measure), g in h.groupby(["period", "measure"]):
        lo, hi = PERIOD_DATES[period]
        cls = "device" if measure == "device_baseline" else measure
        pings = src[(src["date"] >= lo) & (src["date"] <= hi) & (src["quality_class"] == cls)]["pings"].sum()
        n = int(g["pairs"].sum())
        r = {"quality_class": LABELS.get(measure, measure), "period": period, "n": n,
             "pairs_pct_of_pings": half_up(n / pings * 100, 2)}
        s_all = sup.loc[(period, measure, "all")]
        assert int(s_all["pairs"]) == n, f"support and histogram differ: {period} {measure}"
        r["devices"] = int(s_all["devices"])
        su = int(s_all["same_utm_cell_pairs"])  # at least five pairs on each side, as for the kapanewon shares
        r["same_published_cell_500m_pct"] = half_up(su / n * 100) if min(su, n - su) >= 5 else np.nan
        ss2 = int(s_all["same_s2_cell_pairs"])
        r["same_s2_cell_pct"] = half_up(ss2 / n * 100) if min(ss2, n - ss2) >= 5 else np.nan
        shares, ok_all = {}, True
        for area, gg in (("", g), ("_city", g[g["area"] == "city"]), ("_kabupaten", g[g["area"] == "kabupaten"])):
            na, same = int(gg["pairs"].sum()), int(gg.loc[gg["same_zone"], "pairs"].sum())
            dev = int(sup.loc[(period, measure, area.strip("_") or "all"), "devices"]) if na else 0
            ok_all &= na >= MIN_PAIRS and same >= 5 and na - same >= 5 and dev >= 5
            shares[f"same_kapanewon{area}_pct"] = half_up(same / na * 100) if na else np.nan
        r.update({k: (v if ok_all else np.nan) for k, v in shares.items()})
        er = e.loc[(period, measure)]
        r.update({"separation_67_m": two_sig(er["accuracy_67_m"]), "separation_95_m": two_sig(er["accuracy_95_m"]),
                  "same_cell_500m_pct": half_up(er["A_500m_pct"]), "same_cell_2km_pct": half_up(er["A_2000m_pct"])})
        rows.append(r)
    out = pd.DataFrame(rows)
    stats = [c for c in out.columns if c not in ("quality_class", "period", "n", "devices", "pairs_pct_of_pings")]
    few = (out["n"] < MIN_PAIRS_STATS) | (out["devices"] < MIN_DEVICES_STATS)
    out.loc[few, stats] = np.nan
    blank_any = out[(out["period"] != "all") & few]["quality_class"].unique()
    out = out[~((out["period"] != "all") & out["quality_class"].isin(blank_any))]
    out["pairs"] = [np.nan if n < MIN_PAIRS or d < 5 else half_up(n, -1 if n < 1000 else -2)
                    for n, d in zip(out["n"], out["devices"])]  # a pair count needs five devices
    out["pairs"] = out["pairs"].astype("Int64")
    # distinct devices behind the pairs, rounded like the pairs (shown only with the pair count)
    out["devices_r"] = [np.nan if pd.isna(p) else half_up(d, -1 if d < 1000 else -2) for p, d in zip(out["pairs"], out["devices"])]
    out["devices_r"] = out["devices_r"].astype("Int64")
    out.loc[out["pairs"].isna(), "pairs_pct_of_pings"] = np.nan  # the share would give the small count back
    out = out.drop(columns=["devices"]).rename(columns={"devices_r": "devices"})
    cols = ["quality_class", "period", "pairs", "devices", "pairs_pct_of_pings", "separation_67_m", "separation_95_m",
            "same_published_cell_500m_pct", "same_s2_cell_pct", "same_cell_500m_pct", "same_cell_2km_pct",
            "same_kapanewon_pct", "same_kapanewon_city_pct", "same_kapanewon_kabupaten_pct"]
    order = {c: i for i, c in enumerate(CLASSES_OUT)}
    per = {p: i for i, p in enumerate(PERIOD_DATES)}
    return out[cols].sort_values(["period", "quality_class"], key=lambda c: c.map(per) if c.name == "period" else c.map(order))


GRADE_FILES = (("presence_cell500m_daily", "presence_cell500m_daily.csv", "trust_cell500m_daily.csv", ["cell_id", "date"]),
               ("presence_kapanewon_hourly", "presence_kapanewon_hourly.csv", "trust_kapanewon_hourly.csv",
                ["kapanewon_code", "date", "hour"]))
GRADES_OUT = ("A", "B", "AB", "C", "-")


def published_grades(quality, released):
    """The grades as published, per product file: '-' below 11 devices; AB (q >= 0.5) or C for 11-49 devices; A, B or
    C from 50 devices. With these levels no grade, alone or with n_pings, bounds a group of fewer than five devices:
    for 11-49 devices, AB bounds the devices without an unflagged position by floor(n/2) and C those with one by
    ceil(n/2) - 1, both at least five; from
    50 devices, A leaves at most a tenth without one (at least five), and n_pings - ceil(0.9 n) >= 5."""
    out = {}
    for name, f, gfile, keys in GRADE_FILES:
        p = pd.read_csv(os.path.join(released, f), dtype={"kapanewon_code": str})
        g = pd.read_csv(os.path.join(quality, gfile), dtype={"kapanewon_code": str})
        m = g.merge(p[keys + ["n_maids", "n_pings"] if "n_pings" in p else keys + ["n_maids"]], on=keys, how="left")
        assert m["n_maids"].notna().all() and len(m) == len(p), f"{f}: grades and rows differ"
        n = m["n_maids"]
        grade = m["grade"].where(n >= 11, "-")
        grade = grade.where(~((n <= 49) & grade.isin(["A", "B"])), "AB")
        m["grade"] = grade
        assert not ((m["grade"] == "A") & (n < 50)).any() and not ((m["grade"] == "C") & (n < 11)).any()
        out[name] = m
    return out


def support_summary(quality, released):
    """Per product file and month: share of rows and of device presence (sum of n_maids) by published grade; unrounded."""
    rows = []
    for name, m in published_grades(quality, released).items():
        m = m.copy()
        m["month"] = m["date"].str[:7]
        for month, gg in m.groupby("month"):
            for gr in GRADES_OUT:
                sel = gg["grade"] == gr
                rows.append({"product": name, "month": month, "grade": gr, "rows_pct": sel.mean() * 100,
                             "presence_pct": gg.loc[sel, "n_maids"].sum() / gg["n_maids"].sum() * 100})
    return pd.DataFrame(rows)


def figure7_data(fig_csv, daily_retained):
    """Plotted values of Figure 7: (b) share of source pings by class and WIB date in whole percent (a class with
    fewer than five devices on a date rounds to 0, which is checked); (c) the plotted curve, a running mean over
    three 10 m rings, at the ring midpoints. Panel (a) is a schematic without data."""
    f = pd.read_csv(fig_csv)
    f["series"] = f["series"].replace(LABELS)
    a = f[f["panel"] == "b"].copy()
    a["y"] = a["y"].map(lambda v: int(half_up(v)))
    d = daily_retained.assign(quality_class=daily_retained["quality_class"].replace(LABELS))
    small = set(zip(d.loc[d["devices"].isna(), "date"], d.loc[d["devices"].isna(), "quality_class"]))
    shown_small = a[np.array([(x, c) in small for x, c in zip(a["x"], a["series"])]) & (a["y"] > 0).to_numpy()]
    assert shown_small.empty, f"a class with fewer than five devices shows a share: {shown_small.head()}"
    b = f[f["panel"] == "c"].copy()
    b["x"] = b["x"].astype(int)
    b = b.sort_values(["series", "x"])
    b["y"] = b.groupby("series")["y"].transform(lambda v: v.rolling(3, center=True, min_periods=1).mean()).map(lambda v: half_up(v, 3))
    b["x"] = b["x"] + 5
    a["y"], b["y"] = a["y"].astype(int).astype(object), b["y"].astype(object)  # whole percent; ratio to 0.001
    out = pd.concat([a, b])
    return out.rename(columns={"series": "class_or_period", "x": "date_or_ring_midpoint_m", "y": "value"})


def shares_table(quality):
    """Share of pings per class and period (Table 2): all source pings and the pings retained for the products."""
    rows = []
    for name, f in (("source", "class_mix_hourly.csv"), ("retained", "class_mix_hourly_retained.csv")):
        d = pd.read_csv(os.path.join(quality, f), parse_dates=["date"])
        for period, (lo, hi) in PERIOD_DATES.items():
            sel = d[(d["date"] >= lo) & (d["date"] <= hi)]
            x = sel.groupby("quality_class")["pings"].sum()
            # a class whose hourly device counts never reach five in the period may rest on fewer than five devices;
            # every class has a row in every period, blank also where it is absent, so a row does not show presence
            support = sel.groupby("quality_class")["devices"].max()
            for cls in sorted(d["quality_class"].unique()):
                v = x.get(cls, 0)
                ok = v > 0 and support.get(cls, 0) >= 5
                rows.append({"pings": name, "period": period, "quality_class": LABELS.get(cls, cls),
                             "share_pct": half_up(v / x.sum() * 100, 2) if ok else np.nan})
    return pd.DataFrame(rows)


def rings_table(quality):
    """Inputs of the excess estimate (README step 8): unflagged pings per period and 10 m ring, and the mean share of a
    cell's area in each ring (cells with their centre in DIY)."""
    p = os.path.join(quality, "s2_radial_profile.csv")
    if not os.path.exists(p):
        return None
    prof = pd.read_csv(p)
    prof = prof[(prof["quality_class"] == "device") & (prof["ring_from_m"] < 1500)]
    prof = prof.groupby(["regime", "ring_from_m"])["pings"].sum().reset_index()
    assert prof["pings"].min() >= 2500, "small ring count"
    sys.path.insert(0, os.path.join(HERE, "..", "validation"))
    area = ring_area_share()
    prof["area_share"] = prof["ring_from_m"].map(area).map(lambda v: half_up(v, 8))
    return prof.rename(columns={"regime": "period", "pings": "unflagged_pings"})


def ring_area_share(seed=20220403, points=30000, ring_m=10, shift=(0.0, 0.0)):
    """Mean share of a DIY S2 level-12 cell's area in each 10 m ring around its computed centre (as in Figure 7c), or
    around the centre moved by shift = (fraction of 0.02057 degree in latitude, of 0.02383 degree in longitude), the
    placebo points of validation/s2_radial_placebo.py."""
    import shapely
    import shapely.wkt
    rng = np.random.default_rng(seed)
    cells = pd.read_csv(os.path.join(HERE, "data", "s2_level12_centres.csv"))
    kap = pd.read_csv(os.path.join(HERE, "data", "kapanewon_wkt.csv"))
    diy = shapely.union_all([shapely.wkt.loads(w) for w in kap["wkt"]])
    share, n = np.zeros(int(2000 / ring_m)), 0
    for c in cells.itertuples():
        if not diy.contains(shapely.Point(c.s2_lon, c.s2_lat)):
            continue
        poly = shapely.wkt.loads(c.wkt)
        x0, y0, x1, y1 = poly.bounds
        pts = np.column_stack([rng.uniform(x0, x1, points), rng.uniform(y0, y1, points)])
        pts = pts[shapely.contains_xy(poly, pts[:, 0], pts[:, 1])]
        plat, plon = c.s2_lat + shift[0] * 0.02057, c.s2_lon + shift[1] * 0.02383
        d = np.hypot((pts[:, 1] - plat) * 111_194, (pts[:, 0] - plon) * 111_194 * np.cos(np.radians(plat)))
        share += np.histogram(d, bins=np.arange(0, 2000 + ring_m, ring_m))[0] / len(d)
        n += 1
    return pd.Series(share / n, index=np.arange(0, 2000, ring_m))


def main(quality, released, target):
    flags = os.path.join(target, "flags")
    if os.path.isdir(flags):
        shutil.rmtree(flags)
    os.makedirs(flags)
    for f in sorted(os.listdir(released)):
        if f.endswith(".csv") or f == "README.md":
            shutil.copy2(os.path.join(released, f), os.path.join(target, f))
    assert "{{" not in FLAGS_README, "unfilled number in FLAGS_README"
    open(os.path.join(flags, "README.md"), "w").write(FLAGS_README)
    readme = os.path.join(target, "README.md")
    if os.path.exists(readme):  # the release README of v1.2: version, file list, history and a pointer to flags/
        r = open(readme).read()
        edits = [("- **Version:** 1.1", "- **Version:** 1.2 (the products of 1.1 unchanged, with quality flags)"),
                 ("and homed devices fall from 237,719 to 207,019.",
                  "and homed devices fall from 237,719 to 207,019 (both with the full-period home rule of 1.1; release 1.0 "
                  "used an earlier full-period rule and has 511,419, Gondomanan ratio 2.25)."),
                 ("all 25 points have coarse coordinates (1–4 decimals)", "all 25 points have low-precision coordinates (1–4 decimals)"),
                 ("Lower-volume coarse points remain", "Lower-volume low-precision points remain"),
                 ("**Remaining coarse coordinates.**", "**Remaining low-precision coordinates.**"),
                 ("Pings at other coarse points (≤ 4 decimals", "Pings at other low-precision points (≤ 4 decimals"),
                 ("remaining coarse coordinates (limitation 9)", "remaining low-precision coordinates (limitation 9)"),
                 ("| `README.md` | This file | – | – |",
                  "| `flags/` | Quality flags (release 1.2): coordinate signatures, support grades for every published row of "
                  "the presence products, and the files behind Table 2 and Figure 7; see `flags/README.md` | – | – |\n"
                  "| `README.md` | This file | – | – |"),
                 ("## 12. Version history\n", "## 12. Version history\n\n- **1.2 (December 2026).** Adds `flags/` (quality "
                  "flags); the data files of 1.1 are unchanged, and this README corrects a few details (5,714 cells, "
                  "the population source, missing rows as 0–4 devices).\n"),
                 ("derived from GPS location data", "derived from location data"),
                 ("44,384,826 GPS location records", "44,384,826 location records"),
                 ("GPS fixes of different devices do not coincide", "Positions measured by different devices rarely coincide"),
                 ("| **Ping** | One GPS location record of a device. |", "| **Ping** | One location record of a device. |"),
                 ("(version 1.1). Zenodo. https://doi.org/10.5281/zenodo.24333942",
                  "(version 1.2). Zenodo. https://doi.org/10.5281/zenodo.25721296"),
                 ("according to [BPS source, reference year].",
                  "according to Badan Pusat Statistik Provinsi D.I. Yogyakarta, Proyeksi Penduduk Kecamatan se-Daerah "
                  "Istimewa Yogyakarta 2020–2035: Hasil Sensus Penduduk 2020 (SP2020), reference year 2021."),
                 ("(99.98% of source pings)", "(99.98% of the pings left after removing the default coordinates)"),
                 ("Distinct devices per 500 m × 500 m grid cell per day. 5,715 distinct cells, 151 days.",
                  "Distinct devices per 500 m × 500 m grid cell per day. 5,714 distinct cells, 151 days."),
                 ('A missing row therefore means "fewer than 5 devices" (or, for 103 intra-zonal OD rows, removal by '
                  'complementary suppression), **not zero**.',
                  'A missing row therefore means "0–4 devices" (or, for 103 intra-zonal OD rows, removal by '
                  'complementary suppression), **not necessarily zero**.'),
                 ("Two published counts must not differ by 1–4 devices, since subtracting them would reveal a small count.",
                  "A published total and a count nested in it must not differ by 1–4 devices, since subtracting them "
                  "would reveal a small count."),
                 ("Additive counts (`n_pings`) are published only in the kapanewon product.",
                  "Among the products, additive counts (`n_pings`) are published only in the kapanewon product (of the "
                  "quality flags, only the ring totals of `flags/figure7b_rings.csv`, each at least 2,500 pings, and "
                  "the rounded pair counts of `flags/signature_separation.csv` are ping counts)."),
                 ("Each day, hour and month is aggregated independently, with no cumulative or overlapping windows,",
                  "Each day, hour and month of the products is aggregated independently, with no cumulative or overlapping "
                  "windows (the quality flags also report whole periods, as shares, bands and rounded pair counts),"),
                 ("so suppressed values cannot be recovered by subtracting published values from totals; the remaining case "
                  "(origin totals vs. flows) is covered by the complementary suppression above.",
                  "so suppressed values cannot be recovered by subtracting published values from totals within this release; "
                  "the remaining case (origin totals vs. flows) is covered by the complementary suppression above, whose "
                  "blanks show that a group of one to four devices exists (applied in one pass, it leaves seven "
                  "second-order bounds (groups of one to four devices) and 36 third-order bounds (groups of at most three); n_pings - n_maids of a kapanewon-hour also bounds the devices with more than one "
                  "ping). Joint use with release 1.0 and the residual "
                  "exposure of the quality flags are described in `flags/README.md` (Residual exposure) and in the "
                  "associated article."),
                 ("so some presence near such points may reflect fallback locations rather than measured positions.",
                  "so some presence near such points may reflect fallback locations rather than measured positions; the "
                  "quality flags of release 1.2 (`flags/`) describe them and other coordinate signatures (13.8% of the "
                  "pings used are in the default class), with support grades for every presence row."),
                 ("\n## 7. Access to individual-level data",
                  "10. **Coordinate signatures (release 1.2, `flags/`).** Before 16 February 2022 a large share of the "
                  "positions lies at or near the centres of S2 level-12 cells (about 2.6 × 2.3 km), so read the 500 m grid "
                  "at the scale of the S2 cells (s2_token in flags/cell500m_lattice.csv) before that date; defaults occur in every month and weigh most in March and April, at "
                  "night above all in March; treat "
                  "1 December, 1–2 January, 19 January and 15–20 February as boundary days and 1–2 February, "
                  "1–2 March, 8 March and the "
                  "24 hours from 07:00 WIB on 3 April and on 19 April (71–74% of the unflagged pings "
                  "missing) as anomalies, and expect a higher share of default positions from 3 April for about two "
                  "weeks, because fewer unflagged positions are recorded; and use the support grades to "
                  "qualify rows. Details: `flags/README.md` and the Usage Notes of the associated article.\n"
                  "\n## 7. Access to individual-level data")]
        for old, new in edits:
            assert r.count(old) == 1, f"release README: {old[:40]}"
            r = r.replace(old, new)
        r += ("\n\n## 13. Quality flags (release 1.2)\n\nRelease 1.2 keeps the files above unchanged and adds the "
              "folder flags/: coordinate signatures, support grades for every published row of the presence "
              "products, and the files behind Table 2 and Figure 7. See flags/README.md, which also lists the scripts "
              "of the code repository (version 1.2) that produce them.\n")
        open(readme, "w").write(r)

    q = pd.read_csv(os.path.join(quality, "quality_points.csv"))
    q = q.assign(site_class=q["site_class"].replace(LABELS), site_id=q["lat_e5"].astype(str) + "_" + q["lon_e5"].astype(str),
                 latitude=(q["lat_e5"] / 1e5).round(5), longitude=(q["lon_e5"] / 1e5).round(5))
    q = q.rename(columns={"pairs": "reference_pairs"})
    q["reference_pairs"] = pd.cut(q["reference_pairs"], [-np.inf, 19, 99, 999, np.inf],
                                  labels=["<20", "20-99", "100-999", ">=1000"]).astype(str)  # bands, never exact pairs
    # short-lived sites (at most two days) are not listed: a published cell-day count could single them out
    q = q[~q["short_lived"].astype(bool)].copy()
    assert q["site_id"].is_unique, "site_id must be unique"
    # counts in bands and no dates, so that a site cannot be set against cell-day counts or against the list of
    # removed coordinates and their pings (release/data/default_points.csv)
    q["devices"] = pd.cut(q["n_devices"], [99, 999, 9999, np.inf], labels=["100-999", "1000-9999", ">=10000"]).astype(str)
    q["pings"] = pd.cut(q["n_pings"], [-np.inf, 9999, 99999, 999999, np.inf],
                        labels=["<10000", "10000-99999", "100000-999999", ">=1000000"]).astype(str)
    # Sites whose pings are in the products (all but the removed sites of release/data/default_points.csv) are set
    # against the published cell-day counts of their 500 m cell. A site is not listed if its cell is published on
    # fewer than three days (a listed site is reported on at least three, so one of its days would be an unpublished
    # cell-day with 1-4 devices), or if the cell's published counts, summed over the period, fall short of the lower
    # bound of the site's device band plus five (its devices would partly have been there on unpublished days).
    dp = pd.read_csv(os.path.join(HERE, "data", "default_points.csv"))
    removed_keys = {(int(round(a * 1e5)) + i, int(round(b * 1e5)) + j) for a, b in zip(dp["latitude"], dp["longitude"])
                    for i in (-1, 0, 1) for j in (-1, 0, 1)}
    removed = pd.Series([(a, b) in removed_keys for a, b in zip(q["lat_e5"], q["lon_e5"])], index=q.index)
    cd = pd.read_csv(os.path.join(released, "presence_cell500m_daily.csv"))
    sx, sy = Transformer.from_crs("EPSG:4326", "EPSG:32749", always_xy=True).transform(
        (q["lon_e5"] / 1e5).to_numpy(), (q["lat_e5"] / 1e5).to_numpy())
    q["cell_id"] = [f"E{int(e)}_N{int(n)}" for e, n in zip(np.floor(sx / CELL_M), np.floor(sy / CELL_M))]
    q["cell_sum"] = q["cell_id"].map(cd.groupby("cell_id")["n_maids"].sum()).fillna(0)
    q["cell_days"] = q["cell_id"].map(cd.groupby("cell_id")["date"].nunique()).fillna(0)
    lower = q["devices"].map({"100-999": 100, "1000-9999": 1000, ">=10000": 10000})
    thin = ~removed & ((q["cell_days"] < 3) | (q["cell_sum"] < lower + 5))
    print(f"removed sites among the listed: {int(removed.sum())}; sites not listed for their cell's published counts: "
          f"{int(thin.sum())}")
    q = q[~thin].copy()
    # an unresolved site with a pair band of 20 or more would show that its pairs come from 1-4 devices: blank band
    unres = q["site_class"] == "unresolved"
    q.loc[unres, "reference_pairs"] = np.nan
    # which branch of the rule: median pair distance above 1.1 km (supported sites only), and the binary lattice of
    # 2^15 x 1e-7 degree (both coordinates within 1e-5 degree of a node; from the published coordinates)
    q["median_over_1_1km"] = np.where(unres, None, (q["p50_m"] > 1100).map({True: "True", False: "False"}))
    step = 2 ** 15  # in units of 1e-7 degree
    on = lambda e5: (np.abs(e5 * 100 - np.round(e5 * 100 / step) * step) <= 100)  # noqa: E731
    q["on_binary_lattice"] = on(q["lat_e5"].to_numpy()) & on(q["lon_e5"].to_numpy())
    cols = ["site_id", "latitude", "longitude", "decimals", "site_class", "devices", "pings", "reference_pairs",
            "median_over_1_1km", "on_binary_lattice"]
    q = q.sort_values("site_id")  # not by size
    q["latitude"], q["longitude"] = q["latitude"].map("{:.5f}".format), q["longitude"].map("{:.5f}".format)
    q[cols].to_csv(os.path.join(flags, "location_quality_sites.csv"), index=False)

    cells = pd.read_csv(os.path.join(HERE, "data", "s2_level12_centres.csv"))
    cells.to_csv(os.path.join(flags, "s2_level12_cells.csv"), index=False)

    a = pd.read_csv(os.path.join(released, "presence_cell500m_daily.csv"), usecols=["cell_id"]).drop_duplicates()
    en = a["cell_id"].str.extract(r"E(-?\d+)_N(-?\d+)").astype(int)
    to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32749", always_xy=True)
    cx, cy = to_utm.transform(cells["s2_lon"].to_numpy(), cells["s2_lat"].to_numpy())
    x = (en[0].to_numpy() + 0.5) * CELL_M
    y = (en[1].to_numpy() + 0.5) * CELL_M
    d = np.sqrt((x[:, None] - cx[None, :]) ** 2 + (y[:, None] - cy[None, :]) ** 2).min(axis=1)
    holds = set(zip((cx // CELL_M).astype(int), (cy // CELL_M).astype(int)))
    import s2sphere  # the S2 level-12 cell that contains each 500 m cell's centre, for aggregating the grid to S2 cells
    lon_c, lat_c = Transformer.from_crs("EPSG:32749", "EPSG:4326", always_xy=True).transform(x, y)
    tok = [s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(la, lo)).parent(12).to_token()
           for la, lo in zip(lat_c, lon_c)]
    assert set(tok) <= set(cells["s2_token"].astype(str)), "a 500 m cell centre outside the listed S2 cells"
    lattice = pd.DataFrame({"cell_id": a["cell_id"].to_numpy(),
                            "holds_s2_centre": [(e, n) in holds for e, n in zip(en[0], en[1])],
                            "distance_to_s2_centre_m": [int(half_up(v)) for v in d],
                            "s2_token": tok})
    lattice.sort_values("cell_id").to_csv(os.path.join(flags, "cell500m_lattice.csv"), index=False)

    # daily mix of the retained pings: the four main classes only, shares of all retained pings in whole percent, so
    # that the smaller classes (local, unresolved, Android grid, coarse) cannot be derived from the remainder
    daily = pd.read_csv(os.path.join(quality, "class_mix_daily_wib_retained.csv"))
    daily["quality_class"] = daily["quality_class"].replace(LABELS)
    main5 = daily[daily["quality_class"].isin(MIX_CLASSES)].copy()
    assert len(main5) == daily["date"].nunique() * len(MIX_CLASSES) and (main5["devices"] >= 5).all(), "main class below five"
    main5["devices"] = main5["devices"].astype(int)
    main5["pings_pct"] = main5["pings_pct"].map(lambda v: int(half_up(v)))
    order = {c: i for i, c in enumerate(MIX_CLASSES)}
    main5.sort_values(["date", "quality_class"], key=lambda c: c.map(order) if c.name == "quality_class" else c)[
        ["date", "quality_class", "devices", "pings_pct"]].to_csv(os.path.join(flags, "class_mix_daily.csv"), index=False)
    pg = published_grades(quality, released)
    for (name, f, gfile, keys), dst in zip(GRADE_FILES, ("support_cell500m_daily.csv", "support_kapanewon_hourly.csv")):
        pg[name][keys + ["grade"]].to_csv(os.path.join(flags, dst), index=False)
    summ = support_summary(quality, released)
    for c in ("rows_pct", "presence_pct"):
        summ[c] = summ[c].map(lambda v: half_up(v, 1))
    summ.to_csv(os.path.join(flags, "support_summary.csv"), index=False)
    separation_table(quality).to_csv(os.path.join(flags, "signature_separation.csv"), index=False)
    shares_table(quality).to_csv(os.path.join(flags, "signature_shares.csv"), index=False)
    rings = rings_table(quality)
    if rings is not None:
        rings.to_csv(os.path.join(flags, "figure7b_rings.csv"), index=False)
    fig_csv = os.path.join(quality, "..", "figures", "location_quality_figure.csv")
    if os.path.exists(fig_csv):
        figure7_data(fig_csv, pd.read_csv(os.path.join(quality, "class_mix_daily_wib_retained.csv"))).to_csv(
            os.path.join(flags, "figure7_data.csv"), index=False)

    lines = []
    for root, _, files in os.walk(target):
        for f in sorted(files):
            if f == "SHA256SUMS.txt":
                continue
            p = os.path.join(root, f)
            lines.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, target)}")
    open(os.path.join(target, "SHA256SUMS.txt"), "w").write("\n".join(sorted(lines, key=lambda l: l.split('  ')[1])) + "\n")
    print(f"{len(lines)} files in {target}; cells holding an S2 centre: {int(lattice['holds_s2_centre'].sum())} of {len(lattice)}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
