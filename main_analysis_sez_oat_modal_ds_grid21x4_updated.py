#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Self-contained policy impact workflow for Avellino - SEZ-level residential
analysis with taxonomy-based fragility, GMM-simulated ground-motion fields.

What changed vs. policy_analysis_full_replacement_longformat_plots.py
----------------------------------------------------------------------
1. RESIDENTIAL EXPOSURE: SEZ (census tract) x taxonomy long table produced by
   create_sez_exposure_avellino.py (21 classes: URM 6 ages x LR/MR,
   RC 3 ages x LR/MR/HR), with Buildings / DwellingUnits / Population.
   Vulnerability classes A/B/C/D/EF are no longer used for residential.
2. RESIDENTIAL FRAGILITY: lognormal PGA fragility per taxonomy and DS1-5
   (fragility_params_by_taxonomy.csv: theta_g [g], beta).
3. GROUND MOTION: the four deterministic PGA_M{m} scenario columns are
   replaced by the stochastic ground-motion fields simulated with the
   Huang-Galasso GMM (simulate_ground_motion_sez.py):
       - Mw 6.9 finite-fault event   -> scenario label 6.9
       - Mw 5.0 point-source event   -> scenario label 5.0
   PGA is taken at SEZ centroids for residential rows and at the asset
   points for schools/bridges (asset-level analysis), with spatial and
   cross-IM correlation embedded in the simulated fields.
   N_GMF_REALISATIONS fields (subsampled from the saved 1000) act as the
   hazard realisations.
4. RESIDENTIAL POLICY UPGRADE: 'upgrade pct of the residential stock'
   now moves pct of Buildings/DUs/Population of every pre-modern taxonomy
   to the modern class of the SAME material and height class:
       URM+<age>+H       -> URM+>1981+H
       RC+1946-1970+H,
       RC+1971-1980+H    -> RC+>1980+H
   (the taxonomy analogue of the old A->C, B->C, D->EF moves).
   Bridge and school upgrades are unchanged.
5. Deterministic asset damage summaries (schools, bridges) use the modal
   integer DS conditional on each GMF and then average those modal states over
   GMF realisations; the
   'no worse than baseline' min-enforcement is retained everywhere.
   Bridge-network / hospital-accessibility analysis thresholds this
   expected ADS, as in the previous deterministic workflow.
6. Residential recovery is computed at SEZ resolution using the modal
   (most probable) DS per (SEZ x taxonomy) row and GMF realisation. Common,
   DS-indexed repair/IF draws are shared by all policies and constrained to be
   non-decreasing with DS; repair time,
   impeding factors, recovery-days totals accumulated per SEZ and then
   aggregated to municipality/province. Shelter and protracted
   displacement remain evaluated on municipality-level H (population in
   DS>=2), as the empirical displacement equations were calibrated at
   that scale.
7. Outputs: municipality-level long CSV and clean six-metric CSV as
   before (column 'magnitude' now holds 5.0 / 6.9), plus a SEZ-level
   residential metrics CSV for the policies in SEZ_OUTPUT_POLICIES.

What changed in the GRID21x4 (four-sector) version
--------------------------------------------------
8. HOSPITALS ARE THE FOURTH UPGRADE STREAM (levels 0, 0.05, ..., 1.00):
   hospital fragility (5 DS, vuln-class based like schools) is computed from
   the simulated GMFs; the upgrade moves buildings from vulnerability class
   D to E with n_floors unchanged (apply_hospital_upgrade), selection drawn
   from a fixed random priority ordering (nested across levels, varied over
   upgrade realisations).  The policy grid is now 21^4 = 194481 policies,
   base-21 encoded: policy = r*9261 + b*441 + s*21 + h; OAT id blocks move
   to multiples of 1,000,000.
9. ACCESSIBILITY ACCOUNTS FOR HOSPITAL DAMAGE: a hospital whose mean DS
   reaches HOSPITAL_FUNCTIONALITY_ADS_THRESHOLD (default 1.0) is
   non-functional and its capacity is zeroed in the 2SFCA (removed from the
   potential destinations), on top of the bridge-based network pruning.
   Accessibility therefore depends on TWO sectors, so an exact 21x21
   (bridge x hospital) cross-table is computed per upgrade realisation
   (cheap: distances depend only on the bridge level) and saved to
   OUT_ACCESS_BH_REALISATIONS_CSV for the downstream scoring script.
10. DS_TREATMENT toggle ("modal" | "sampled"): the per-GMF integer DS of
    residential/school/bridge/hospital assets is either the modal state
    (previous behaviour) or sampled from the full conditional fragility
    distribution at COMMON uniform draws shared across policies, then
    averaged over GMFs either way.
11. RT_SAMPLING toggle ("monotone" | "independent"): the common DS-indexed
    repair/IF draws are either constrained non-decreasing with DS (previous
    behaviour) or left fully probabilistic and independent per DS.
12. DIM #2 is now the number of bridges whose expected (GMF-mean) DS is >= 1
    for the total-impact formulation, and the corresponding percentage of
    bridges for the mean-impact formulation. Bridge-network functionality
    continues to use the existing expected-ADS threshold and is unchanged.
13. Earthquake impeding-factor parameters are updated to the supplied
    DS-specific distributions, and total IF delay is now
        IF_EQ,tot = IF_EQ,ins + max(IF_EQ,fin, IF_EQ,con, IF_EQ,per),
    where IF_EQ,con is the maximum of the six contractor-component delays.

Excluded (as before): tanks.

Author: Chenbo Wang - SEZ/taxonomy replacement generated from the
municipality-level no-tank policy workflow.
"""

from __future__ import annotations
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import os
import pickle
import warnings
from pathlib import Path

# -----------------------------------------------------------------------------
# FIX for mixed PROJ installations in Anaconda (same fix used in
# plot_avellino_assets_map_with_terrain.py). Must run before
# geopandas/rasterio/contextily/gdal are imported.
# -----------------------------------------------------------------------------
import pyproj
_PROJ_DATA = pyproj.datadir.get_data_dir()
os.environ["PROJ_LIB"] = _PROJ_DATA
os.environ["PROJ_DATA"] = _PROJ_DATA

import geopandas as gp
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import matplotlib as mlb
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from shapely.ops import unary_union
from scipy.spatial import cKDTree
from scipy.stats import norm as scipy_norm
from matplotlib.ticker import ScalarFormatter
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)
tqdm.pandas()


# =============================================================================
# 0. USER SETTINGS AND FILE PATHS
# =============================================================================

PLOT_SIX_METRIC_MAPS = True
# Six-metric maps are drawn from the RECONSTRUCTED full-grid clean file.
# GRID-21x4 ENCODING: policy = r*9261 + b*441 + s*21 + h (levels 0..20 =
# 0%..100% in 5% steps for res/bridge/school/hospital), so a uniform
# level-L policy has id 9724*L.
PLOT_SIX_METRIC_POLICIES = [9724 * L for L in range(0, 21, 2)]
#   0      = baseline / no upgrades
#   19448  = 10% upgrades across all four sectors
#   38896  = 20%   58344 = 30%   77792 = 40%   97240 = 50%
#   116688 = 60%  136136 = 70%  155584 = 80%  175032 = 90%
#   194480 = 100% upgrades across all four sectors
SIX_METRIC_MAP_DIR = Path(
    "/Users/patrick/Library/CloudStorage/Dropbox/Chenbo Maradona/Calculation results/policy figures SEZ"
)
SIX_METRIC_MAP_DIR.mkdir(parents=True, exist_ok=True)

PLOT_BRIDGE_NETWORK_MAPS = True
# Bridge-network disruption maps are drawn DURING the actual policy runs, and
# only the 81 one-at-a-time policies are actually simulated.  Bridge-network
# disruption depends only on the bridge level, so we plot the bridge-only OAT
# policies (20000 + level): 20002 = 10%, 20004 = 20%, ..., 20020 = 100%.
# Every grid policy with the same bridge level has the IDENTICAL disrupted
# network (the upgraded set depends only on pct_bridge via the fixed priority
# ordering in apply_bridge_upgrade, and is nested across levels).
PLOT_BRIDGE_NETWORK_POLICIES = [0] + [2_000_000 + lv for lv in range(2, 21, 2)]
BRIDGE_NETWORK_MAP_DIR = SIX_METRIC_MAP_DIR
BRIDGE_NETWORK_MAP_DIR.mkdir(parents=True, exist_ok=True)

MAP_DPI = 600

# -----------------------------------------------------------------------------
# Shared plotting style (matches plot_avellino_assets_map_with_terrain.py, so
# every map produced by this workflow shares one legend look and one marker
# scale with the overview asset map).
# -----------------------------------------------------------------------------
LEGEND_STYLE = dict(
    frameon=True,
    framealpha=0.95,
    edgecolor="#cccccc",
    fontsize=10,
    # title="Legend",
    title_fontsize=11,
)
COL_CENTROID = "#000000"
COL_SCHOOL = "#1f77b4"
COL_HOSPITAL = "#d62728"
COL_BRIDGE = "#2ca02c"
COL_BRIDGE_DAMAGED = "#fec44f"

MARKERSIZE_CENTROID = 20
MARKERSIZE_SCHOOL = 20
MARKERSIZE_HOSPITAL = 70
MARKERSIZE_BRIDGE = 25

LEGEND_MARKERSIZE_CENTROID = 9
LEGEND_MARKERSIZE_SCHOOL = 8
LEGEND_MARKERSIZE_HOSPITAL = 10
LEGEND_MARKERSIZE_BRIDGE = 9

# -----------------------------------------------------------------------------
# Terrain/context styling for choropleth maps (matches
# plot_avellino_assets_map_with_terrain.py): shaded-relief terrain OUTSIDE the
# Avellino province, an opaque choropleth fill masking the terrain INSIDE it,
# region tints, MATLAB-style scale bar, and a north arrow.
# -----------------------------------------------------------------------------
ADD_TERRAIN_TO_CHOROPLETH_MAPS = True   # set False to fall back to plain maps
ADD_TERRAIN_TO_NETWORK_MAPS = True      # same, for the bridge-network disruption maps

CRS_PLOT = "EPSG:3857"     # Web Mercator, required by the contextily tiles
PAD_FRAC = 0.08            # fractional padding around the province extent

COL_ITALY_FILL = (0.55, 0.62, 0.60)       # surrounding regions tint
COL_ITALY_ALPHA = 0.35
COL_CAMPANIA_FILL = (0.76, 0.86, 0.73)    # Campania tint
COL_CAMPANIA_ALPHA = 0.40
COL_PROVINCE_FILL = (222/255, 230/255, 220/255)   # flat opaque interior for non-choropleth
                                          # maps (e.g. bridge-network disruption),
                                          # masks the terrain inside the province
COL_MUNI_EDGE = (0.10, 0.10, 0.10)        # municipal boundary lines
COL_PROVINCE_EDGE = "black"               # outer province outline
COL_FALLBACK_BG = "#dcd8ce"               # used only if all tile providers fail

BASE_DIR = Path("/Users/patrick/Library/CloudStorage/Dropbox")

AVELLINO_SPATIAL_DIR = BASE_DIR / "Chenbo PhD folder/MARADONA/Avelliono spatial data"
EUCLIDE_DIR = BASE_DIR / "Chenbo PhD folder/MARADONA/EUCLIDE data/shapefiles"
MARADONA_CALC_DIR = BASE_DIR / "Chenbo Maradona/Calculation results"
MARADONA_FIG_DIR = BASE_DIR / "Chenbo Maradona/Figures"
ISTAT_DIR = BASE_DIR / "Chenbo Maradona/ISTAT housing and population"

# ISTAT 2026 region boundaries, used only for the region-tint styling on the
# terrain-backed choropleth maps (same file as plot_avellino_assets_map_with_terrain.py).
ISTAT_REGION_DIR = BASE_DIR / "Chenbo Maradona/ISTAT_2026_boundaries"
REGION_PATH = ISTAT_REGION_DIR / "Reg01012026_g_WGS84.shp"

MARADONA_CALC_DIR.mkdir(parents=True, exist_ok=True)
MARADONA_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Main input paths
BOUNDARY_PATH = AVELLINO_SPATIAL_DIR / "avellino municipals boundary.shp"
CENTROID_PATH = AVELLINO_SPATIAL_DIR / "centroid avellino municipals boundary and Pannarano.shp"
HOSPITAL_BEDS_PATH = AVELLINO_SPATIAL_DIR / "hospital_beds_Avellino.shp"

EXPOSURE_SCHOOL_PGA_PATH = AVELLINO_SPATIAL_DIR / "exposure_school_pga.json"
EXPOSURE_BRIDGE_PGA_PATH = AVELLINO_SPATIAL_DIR / "exposure_bridge_pga.geojson"
EXPOSURE_HOSPITAL_PGA_PATH = AVELLINO_SPATIAL_DIR / "exposure_hospital_pga.geojson"

# --- NEW residential inputs ---
EXPOSURE_RES_SEZ_PATH = ISTAT_DIR / "Avellino_SEZ_exposure_taxonomy_long.csv"
FRAGILITY_TAXONOMY_PATH = Path(
    "/Users/patrick/Library/CloudStorage/Dropbox/RETURN UniNa/Analysis/POMPEI/"
    "fragility_taxonomy/fragility_params_by_taxonomy.csv"
)

# --- NEW ground-motion inputs (outputs of simulate_ground_motion_sez.py) ---
GMF_DIR = MARADONA_CALC_DIR
GMF_ASSET_GEOJSON = GMF_DIR / "avellino_asset_locations_with_vs30_sez.geojson"
GMF_IM_ORDER_CSV = GMF_DIR / "gmf_im_order.csv"

# Scenario label (kept numeric so the old 'magnitude' column and the
# ADS_M{m} naming continue to work downstream) -> GMF file prefix.
SCENARIOS = {
    5.0: "M5p0_point_source_sez_assets",
    6.9: "M6p9_finite_fault_sez_assets",
}
MAGNITUDES = sorted(SCENARIOS.keys())

# School fragility (vuln-class based, unchanged for schools)
FRAGILITY_RESIDENTIAL_SCHOOL_PATH = AVELLINO_SPATIAL_DIR / "fragility_curves.xlsx"

AVELLINO_POP_PATH = EUCLIDE_DIR / "Avellino_comuni.geojson"

# Optional cache for road graph, to avoid repeated OSM downloads
GRAPH_CACHE_PATH = MARADONA_CALC_DIR / "avellino_drive_graph_32633.pkl"

# Policy settings.
#
# GRID-21x4 ENCODING (this version): the full factorial grid is
# 21x21x21x21 with per-sector upgrade levels 0..20 (0%, 5%, ..., 100%) for
# FOUR sectors -- residential, bridge, school, HOSPITAL -- encoded base 21:
#     policy = res_level*9261 + bridge_level*441 + school_level*21
#              + hospital_level                                  (0..194480)
#     pct    = 0.05 * level;  policy 0 = all-zero baseline (id unchanged)
#     uniform level-L policy id = 9724*L  (10% everywhere = 19448,
#     100% everywhere = 194480)
#
# FULL FACTORIAL GRID (194481 policies, never simulated, see below):
# POLICY_LIST = list(range(0, N_GRID_POLICIES))
#
# ONE-AT-A-TIME (OAT) RUN (81 policies):
# Metric-to-sector dependence:
#   residential -> recovery time, shelter, protracted displacement
#   bridge      -> bridge damage state
#   school      -> students losing in-person education
#   hospital    -> hospital damage state
#   bridge x hospital -> healthcare-accessibility drop (bridges prune the
#                        road network; hospitals with mean DS >= threshold
#                        lose their capacity)
# Every metric except accessibility depends on exactly ONE sector, so the
# full 21^4 grid separates into 4 x 20 OAT policies plus the baseline
# (level 0 of all four sectors), PLUS an exact 21x21 (bridge x hospital)
# accessibility cross-table -- cheap, because road distances depend only on
# the bridge level while the hospital level only zeroes capacities in the
# 2SFCA formula.  OAT id blocks, decoded in decode_policy():
#   1000001..1000020  res-only      at 5%..100%  (others = 0%)
#   2000001..2000020  bridge-only   at 5%..100%  (others = 0%)
#   3000001..3000020  school-only   at 5%..100%  (others = 0%)
#   4000001..4000020  hospital-only at 5%..100%  (others = 0%)
N_GRID_LEVELS = 21                      # per-sector levels 0..20
N_GRID_POLICIES = N_GRID_LEVELS ** 4    # 194481

OAT_RES_BASE = 1_000_000
OAT_BRIDGE_BASE = 2_000_000
OAT_SCHOOL_BASE = 3_000_000
OAT_HOSPITAL_BASE = 4_000_000

OAT_RES_POLICIES = [OAT_RES_BASE + lv for lv in range(1, 21)]
OAT_BRIDGE_POLICIES = [OAT_BRIDGE_BASE + lv for lv in range(1, 21)]
OAT_SCHOOL_POLICIES = [OAT_SCHOOL_BASE + lv for lv in range(1, 21)]
OAT_HOSPITAL_POLICIES = [OAT_HOSPITAL_BASE + lv for lv in range(1, 21)]
OAT_ALL_POLICIES = ([0] + OAT_RES_POLICIES + OAT_BRIDGE_POLICIES
                    + OAT_SCHOOL_POLICIES + OAT_HOSPITAL_POLICIES)

POLICY_LIST = list(OAT_ALL_POLICIES)

# After the OAT run, the FULL 194481-policy (21^4) grid is synthesised from
# the 81 OAT results plus the (bridge x hospital) accessibility cross-table:
# grid policy (r, b, s, h) = res-driven columns of res-only level r
# + bridge-damage columns of bridge-only level b + school columns of
# school-only level s + hospital-damage columns of hospital-only level h
# + accessibility columns of cross-table cell (b, h).  Level 0 -> baseline
# rows of policy 0 / cell (0, 0).  Because the upgrade selections are drawn
# from fixed random priority orderings seeded independently of the policy id
# (see apply_bridge_upgrade / apply_school_upgrade / apply_hospital_upgrade),
# which also makes the sets NESTED across levels, the reconstruction is
# EXACT: bit-identical to running all 194481 policies through this script.
#
# NOTE: the grid now spans 0..194480, which would collide with the old
# 10000/20000/30000-based OAT ids, so the OAT blocks move to multiples of
# 1,000,000 (block index = id // 1_000_000, level = id % 1_000_000).
#
# SIZE WARNING: the full-grid municipality CSV would be 194481 policies x
# ~238 (muni x magnitude) rows x ~70 columns (~46 M rows, tens of GB), so it
# is OFF by default.  The province CSV (2 rows per policy) and the clean
# six-metric file restricted to PLOT_SIX_METRIC_POLICIES are produced
# instead; the downstream scoring script never needs the full muni file (it
# composes benefits from the OAT + accessibility-table CSVs directly).
BUILD_FULL_GRID_FROM_OAT = True          # build province CSV + plot policies
WRITE_FULL_GRID_MUNI_CSV = False         # stream the ~46M-row muni CSV too

# Stochastic settings
N_GMF_REALISATIONS = 50     # GMF realisations used per scenario (<= saved 1000)
N_RT_REALISATIONS = 50       # repair-time/IF realisations per GMF realisation

# -----------------------------------------------------------------------------
# DAMAGE-STATE TREATMENT (all fragility-based assets: residential buildings,
# schools, bridges, hospitals)
#   "modal"   - most probable integer DS conditional on each GMF's PGA
#               (deterministic given the field; no DS-sampling noise)
#   "sampled" - one integer DS SAMPLED per (asset x GMF) from the full
#               conditional fragility distribution, by inverting the
#               exceedance CDF at a COMMON uniform draw that is shared by
#               every policy / upgrade state of that asset (common random
#               numbers).  Because an upgrade lowers every exceedance
#               probability, the sampled DS of an upgraded asset can never
#               exceed its non-upgraded DS in the same (asset, GMF) cell.
# In both cases the reported ADS_M{m} is the MEAN of the per-GMF integer DS
# over the GMF realisations.
# -----------------------------------------------------------------------------
DS_TREATMENT = "modal"          # "modal" | "sampled"

# -----------------------------------------------------------------------------
# REPAIR-TIME / IMPEDING-FACTOR SAMPLING
#   "monotone"    - the common DS-indexed repair/IF draws are forced
#                   non-decreasing over DS, element by element (T(DS=d) >=
#                   T(DS=d-1) for every draw), so moving stock to a lower DS
#                   can never increase recovery time through Monte Carlo
#                   noise (previous behaviour).
#   "independent" - fully probabilistic: each DS keeps its own independent
#                   draws with no cross-DS ordering imposed.
# -----------------------------------------------------------------------------
RT_SAMPLING = "monotone"        # "monotone" | "independent"

RANDOM_SEED_BASE = 1989

# -----------------------------------------------------------------------------
# UPGRADE-SELECTION REALISATIONS
# -----------------------------------------------------------------------------
# The bridge, school and hospital upgrade sets are drawn from single fixed
# random priority orderings.  Which specific (possibly network-critical)
# assets fall early or late in an ordering is itself an arbitrary modelling
# choice, so we simulate N_UPGRADE_REALISATIONS independent priority
# orderings and report results across them.  Only the SELECTION seeds vary
# realisations: the GMF subsample and the DS-indexed repair-time / impeding-
# factor draws are shared (common random numbers), so the spread across
# realisations isolates upgrade-selection uncertainty.
# Realisation 0 uses offset 0 and therefore reproduces the original run
# bit-for-bit.  Residential upgrades are proportional (no random selection),
# so res-only OAT policies and the baseline are computed once and reused.
N_UPGRADE_REALISATIONS = 20
UPGRADE_SELECTION_SEED_OFFSET = 0   # set per realisation in the __main__ loop

# Recovery settings
FULL_REPAIR_TIME_DAYS = 198.0

# What DS renders school unfunctional
SCHOOL_LOSS_ADS_THRESHOLD = 2.0

# Shelter/protracted displacement inputs for Italy
ITALY_INCOME_INDEX = 0.941
ITALY_PALMA_RATIO = 0.038040817

# Hospital accessibility settings
RUN_HOSPITAL_ACCESSIBILITY = True
BRIDGE_ADS_THRESHOLD_FOR_NETWORK_FAILURE = 1.0
HOSPITAL_ACCESS_D0_KM = 104.0
HOSPITAL_DECAY_KIND = "stepped"

# NEW: hospital damage/functionality/upgrade settings.  A hospital whose
# mean DS (modal or sampled, per DS_TREATMENT) reaches the threshold is
# NON-FUNCTIONAL: its capacity is set to 0 in the 2SFCA accessibility, i.e.
# it is removed from the potential destinations.  Hospital upgrades move
# buildings from vulnerability class D to class E, keeping n_floors
# unchanged (fragility parameters re-templated from existing class-E
# hospitals with the same floor count).
HOSPITAL_FUNCTIONALITY_ADS_THRESHOLD = 1.0
HOSPITAL_UPGRADE_FROM_CLASS = "D"
HOSPITAL_UPGRADE_TO_CLASS = "E"

# Output paths.  Grid-derived outputs carry a '_grid21x4' suffix (the
# reconstructed 21^4 four-sector grid, base-21 encoding); older outputs are
# not overwritten.  The raw 81-policy OAT results go to OUT_MUNI_OAT_CSV.
OUT_MUNI_CSV = MARADONA_CALC_DIR / "impact_metrics_municipality_SEZrun_policy_grid21x4.csv"
OUT_MUNI_OAT_CSV = MARADONA_CALC_DIR / "impact_metrics_municipality_SEZrun_policy_OAT81.csv"
OUT_PROV_CSV = MARADONA_CALC_DIR / "impact_metrics_province_SEZrun_policy_grid21x4.csv"
OUT_SEZ_CSV = MARADONA_CALC_DIR / "impact_metrics_SEZ_residential_selected_policies.csv"
OUT_CLEAN_SIX_MUNI_CSV = MARADONA_CALC_DIR / (
    "clean_six_total_mean_metrics_municipality_SEZrun_grid21x4_plot_policies.csv")
# Compact per-realisation outputs:
# (1) the clean six-metric municipality table for the 81 OAT policies ONLY,
#     stacked over upgrade realisations with an 'upgrade_realisation' column;
# (2) the (bridge_level x hospital_level) accessibility cross-table per
#     municipality, magnitude and upgrade realisation -- accessibility is the
#     one metric that depends on TWO sectors, so the downstream scoring
#     script needs this table (not just the OAT slices) to compose the full
#     21^4 grid exactly.
OUT_CLEAN_OAT_REALISATIONS_CSV = MARADONA_CALC_DIR / (
    "clean_six_total_mean_metrics_municipality_OAT_upgrade_realisations_grid21x4.csv")
OUT_ACCESS_BH_REALISATIONS_CSV = MARADONA_CALC_DIR / (
    "healthcare_accessibility_bridge_x_hospital_upgrade_realisations.csv")

# Policies for which the SEZ-level residential metrics are written out.
# SEZ residential metrics depend ONLY on the residential level, and SEZ
# records can only be produced for policies that are actually simulated, so
# these are the res-only OAT ids: 10002 = 10%, 10004 = 20%, ..., 10020 = 100%
# (equivalent to the res component of the uniform grid-21 ids 926/1852/.../9260).
SEZ_OUTPUT_POLICIES = [0] + [OAT_RES_BASE + lv for lv in range(2, 21, 2)]


# =============================================================================
# 1. GENERAL UTILITIES
# =============================================================================

def require_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{label} is missing required columns: {missing}")


def to_gdf_from_xy(
    df: pd.DataFrame,
    x_candidates=("lon", "Lon", "LONG", "x", "X"),
    y_candidates=("lat", "Lat", "LAT", "y", "Y"),
    src_crs: str = "EPSG:4326",
    to_crs=None,
) -> gp.GeoDataFrame:
    cols = {c.lower(): c for c in df.columns}
    xcol = next((cols[c] for c in cols if c in [xc.lower() for xc in x_candidates]), None)
    ycol = next((cols[c] for c in cols if c in [yc.lower() for yc in y_candidates]), None)

    if xcol is None or ycol is None:
        raise ValueError("Could not find lon/lat columns in dataframe.")

    gdf = gp.GeoDataFrame(
        df.copy(),
        geometry=gp.points_from_xy(df[xcol].astype(float), df[ycol].astype(float)),
        crs=src_crs,
    )
    if to_crs is not None:
        gdf = gdf.to_crs(to_crs)
    return gdf


def ensure_gdf(layer, target_crs) -> gp.GeoDataFrame:
    if isinstance(layer, gp.GeoDataFrame):
        if layer.crs is None:
            layer = layer.set_crs("EPSG:4326")
        return layer.to_crs(target_crs)
    return to_gdf_from_xy(layer, to_crs=target_crs)


def weighted_mean(values, weights) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(values[mask], weights=weights[mask]))


def norm_name(s) -> str:
    """Normalise municipality names for cross-dataset merges."""
    return str(s).strip().upper()


# =============================================================================
# 2. LOAD INPUT DATA
# =============================================================================

print("Loading input data...")

boundary_Avellino = gp.read_file(BOUNDARY_PATH)
target_crs = boundary_Avellino.crs
boundary_Avellino["muni_key"] = boundary_Avellino["com_name"].map(norm_name)

centroid_Avellino = gp.read_file(CENTROID_PATH).to_crs(32633)
hospitals_Avellino = gp.read_file(HOSPITAL_BEDS_PATH).to_crs(32633)

exposure_school_pga = pd.read_json(EXPOSURE_SCHOOL_PGA_PATH, orient="records")
exposure_bridge_pga = gp.read_file(EXPOSURE_BRIDGE_PGA_PATH)
exposure_hospital_pga = gp.read_file(EXPOSURE_HOSPITAL_PGA_PATH)

fragility_curves = pd.read_excel(FRAGILITY_RESIDENTIAL_SCHOOL_PATH, engine="openpyxl")

exposure_school_pga = ensure_gdf(exposure_school_pga, target_crs)
exposure_bridge_pga = ensure_gdf(exposure_bridge_pga, target_crs)
exposure_hospital_pga = ensure_gdf(exposure_hospital_pga, target_crs)

require_columns(
    exposure_bridge_pga,
    ["Media Damage (g)", "Media Collapse (g)",
     "Deviazione standard Damage (g)", "Deviazione standard Collapse (g)", "geometry"],
    "bridge exposure",
)

# -----------------------------------------------------------------------------
# 2a. SEZ-level residential exposure (taxonomy long format)
# -----------------------------------------------------------------------------

res_sez = pd.read_csv(EXPOSURE_RES_SEZ_PATH, sep=";")
require_columns(
    res_sez,
    ["SEZ", "PRO_COM", "Municipality", "Taxonomy",
     "Buildings", "DwellingUnits", "Population"],
    "SEZ residential exposure",
)
res_sez["SEZ"] = pd.to_numeric(res_sez["SEZ"], errors="coerce").astype("int64")
res_sez["muni_key"] = res_sez["Municipality"].map(norm_name)

# -----------------------------------------------------------------------------
# 2b. Taxonomy fragility (lognormal in PGA [g]): theta_g, beta per DS1..DS5
# -----------------------------------------------------------------------------

frag_tax = pd.read_csv(FRAGILITY_TAXONOMY_PATH)
require_columns(frag_tax, ["taxonomy", "damage_state", "theta_g", "beta"],
                "taxonomy fragility")


def harmonize_taxonomy(t: str) -> str:
    """Exposure labels -> fragility labels (only the 1919-45 age differs)."""
    return str(t).replace("+1919-1945+", "+1919-45+")


TAXONOMIES = sorted(res_sez["Taxonomy"].unique())
N_TAX = len(TAXONOMIES)
TAX_INDEX = {t: i for i, t in enumerate(TAXONOMIES)}

frag_theta = np.zeros((N_TAX, 5), dtype=float)   # theta_g per DS
frag_beta = np.zeros((N_TAX, 5), dtype=float)    # beta per DS
_frag = frag_tax.set_index(["taxonomy", "damage_state"])
for t, i in TAX_INDEX.items():
    tf = harmonize_taxonomy(t)
    for ds in range(1, 6):
        try:
            row = _frag.loc[(tf, f"DS{ds}")]
        except KeyError:
            raise KeyError(
                f"No fragility parameters for taxonomy '{t}' "
                f"(looked up '{tf}', DS{ds}) in {FRAGILITY_TAXONOMY_PATH}"
            )
        frag_theta[i, ds - 1] = float(row["theta_g"])
        frag_beta[i, ds - 1] = float(row["beta"])

print(f"Residential taxonomies: {N_TAX}; fragility parameters matched for all.")

# -----------------------------------------------------------------------------
# 2b-bis. Upgrade groups: material + height class (NOT a fixed "modern age").
# -----------------------------------------------------------------------------
# The most recent age class is not always the strongest: in
# fragility_params_by_taxonomy.csv, URM+1972-81+LR has more capacity
# (theta_g) than URM+>1981+LR at DS2-DS5, and only trails it at DS1. So
# instead of always upgrading to a hardcoded ">1981"/">1980" age, group every
# taxonomy by (material, height class) -- its age variants -- and upgrade
# towards the group's DS-by-DS envelope: theta_env[DS] = max(theta_g) over
# every class in the group at that DS, carrying the beta of whichever class
# attains that max (not any one class's own beta), then re-sorted so
# theta_env is non-decreasing across DS1..DS5 -- propagating the (theta,
# beta) pair together through that re-sort so beta always stays paired with
# the theta it came from. This guarantees an upgrade can only raise capacity,
# never lower it, at every damage state.
N_TAX_REAL = N_TAX
BASE_THETA = frag_theta.copy()
BASE_BETA = frag_beta.copy()

GROUP_MEMBERS: dict[tuple, list[int]] = {}
for t, i in TAX_INDEX.items():
    mat, age, h = t.split("+")
    GROUP_MEMBERS.setdefault((mat, h), []).append(i)

GROUP_ENV_THETA: dict[tuple, np.ndarray] = {}
GROUP_ENV_BETA: dict[tuple, np.ndarray] = {}
for key, members in GROUP_MEMBERS.items():
    env_t = np.empty(5)
    env_b = np.empty(5)
    run_t, run_b = None, None
    for i in range(5):
        local_t = np.array([BASE_THETA[c, i] for c in members])
        local_b = np.array([BASE_BETA[c, i] for c in members])
        k = int(np.argmax(local_t))
        cand_t, cand_b = float(local_t[k]), float(local_b[k])
        if run_t is None or cand_t >= run_t:
            run_t, run_b = cand_t, cand_b
        env_t[i] = run_t
        env_b[i] = run_b
    GROUP_ENV_THETA[key] = env_t
    GROUP_ENV_BETA[key] = env_b

# If one real class in the group already matches the envelope at every DS
# (e.g. RC+>1980+*, which genuinely dominates its whole group), it becomes
# the upgrade anchor directly -- no virtual column needed, and it is not
# itself upgradable. Otherwise (e.g. URM+*, where no single age wins every
# DS) a virtual "<material>+<height>+UPGRADED" column carries the blended
# envelope, and EVERY member of the group -- including a nominally "modern"
# class that is not actually the strongest everywhere -- is upgradable into
# it. Either way, a class that was never moved by a policy keeps scoring
# against its own original curve, so policy 0 reproduces the raw fragility
# file exactly.
UPGRADE_TARGET = np.arange(N_TAX)
IS_UPGRADABLE = np.zeros(N_TAX, dtype=bool)
UPGRADE_ENV_COL: dict[tuple, int] = {}
_extra_theta, _extra_beta, _extra_names = [], [], []

for key, members in sorted(GROUP_MEMBERS.items()):
    env_t = GROUP_ENV_THETA[key]
    anchor = next((c for c in members if np.allclose(BASE_THETA[c], env_t)), None)
    if anchor is not None:
        dest = anchor
    else:
        dest = N_TAX_REAL + len(_extra_theta)
        UPGRADE_ENV_COL[key] = dest
        _extra_theta.append(env_t)
        _extra_beta.append(GROUP_ENV_BETA[key])
        mat, h = key
        _extra_names.append(f"{mat}+{h}+UPGRADED")
    for c in members:
        UPGRADE_TARGET[c] = dest
        if c != dest:
            IS_UPGRADABLE[c] = True

if _extra_theta:
    frag_theta = np.vstack([BASE_THETA, np.asarray(_extra_theta)])
    frag_beta = np.vstack([BASE_BETA, np.asarray(_extra_beta)])
    TAXONOMIES = list(TAXONOMIES) + _extra_names
    TAX_INDEX = {t: i for i, t in enumerate(TAXONOMIES)}
    IS_UPGRADABLE = np.concatenate([IS_UPGRADABLE, np.zeros(len(_extra_names), dtype=bool)])
    UPGRADE_TARGET = np.concatenate(
        [UPGRADE_TARGET, np.arange(N_TAX_REAL, N_TAX_REAL + len(_extra_names))]
    )
    N_TAX = frag_theta.shape[0]
else:
    frag_theta = BASE_THETA
    frag_beta = BASE_BETA

print(f"[INFO] Upgrade groups: {len(GROUP_MEMBERS)} (material, height) groups; "
      f"{len(UPGRADE_ENV_COL)} of them needed a virtual '+UPGRADED' envelope "
      f"column because no single real age class dominates every damage state "
      f"({sorted(f'{m}+{h}' for m, h in UPGRADE_ENV_COL)}); the rest anchor "
      f"directly on their strongest real class. {int(IS_UPGRADABLE[:N_TAX_REAL].sum())} "
      f"of {N_TAX_REAL} real taxonomy classes are upgradable.")

# -----------------------------------------------------------------------------
# 2c. Wide (SEZ x taxonomy) exposure matrices
# -----------------------------------------------------------------------------

SEZ_IDS = np.sort(res_sez["SEZ"].unique())
N_SEZ = len(SEZ_IDS)
SEZ_INDEX = {s: i for i, s in enumerate(SEZ_IDS)}

sez_meta = (res_sez.groupby("SEZ")
            .agg(PRO_COM=("PRO_COM", "first"),
                 Municipality=("Municipality", "first"),
                 muni_key=("muni_key", "first"))
            .reindex(SEZ_IDS))

RES_W0 = {}   # metric -> (N_SEZ, N_TAX) baseline exposure
for metric in ["Buildings", "DwellingUnits", "Population"]:
    M = np.zeros((N_SEZ, N_TAX), dtype=float)
    rows = res_sez["SEZ"].map(SEZ_INDEX).to_numpy()
    cols = res_sez["Taxonomy"].map(TAX_INDEX).to_numpy()
    np.add.at(M, (rows, cols), pd.to_numeric(res_sez[metric], errors="coerce")
              .fillna(0.0).to_numpy(float))
    RES_W0[metric] = M

# Policy 0 (baseline, no upgrades) is exactly the raw exposure, so the total
# upgradable stock -- everything sitting in a non-anchor taxonomy class,
# i.e. NOT already the strongest available for its (material, height) group
# -- is just the raw exposure restricted to IS_UPGRADABLE columns.
_tot_upgrad_blg = float(RES_W0["Buildings"][:, IS_UPGRADABLE].sum())
_tot_upgrad_du = float(RES_W0["DwellingUnits"][:, IS_UPGRADABLE].sum())
_tot_upgrad_pop = float(RES_W0["Population"][:, IS_UPGRADABLE].sum())
print(
    f"[INFO] Policy 0 (baseline) upgradable residential stock: "
    f"{_tot_upgrad_blg:,.0f} buildings, {_tot_upgrad_du:,.0f} dwelling units, "
    f"{_tot_upgrad_pop:,.0f} population (out of "
    f"{RES_W0['Buildings'].sum():,.0f} / {RES_W0['DwellingUnits'].sum():,.0f} / "
    f"{RES_W0['Population'].sum():,.0f} total)."
)

# Row layout of the residential long arrays: SEZ-major x taxonomy
ROW_SEZ = np.repeat(np.arange(N_SEZ), N_TAX)      # SEZ index per row
ROW_TAX = np.tile(np.arange(N_TAX), N_SEZ)        # taxonomy index per row
N_RES_ROWS = N_SEZ * N_TAX

# Municipality grouping of SEZ
MUNI_KEYS = sez_meta["muni_key"].to_numpy()
MUNI_UNIQ, SEZ_MUNI_CODE = np.unique(MUNI_KEYS, return_inverse=True)
N_MUNI = len(MUNI_UNIQ)
MUNI_NAME = (sez_meta.drop_duplicates("muni_key")
             .set_index("muni_key")["Municipality"].reindex(MUNI_UNIQ).to_numpy())
MUNI_CODISTAT = (sez_meta.drop_duplicates("muni_key")
                 .set_index("muni_key")["PRO_COM"].reindex(MUNI_UNIQ).to_numpy())

unmatched = set(MUNI_UNIQ) - set(boundary_Avellino["muni_key"])
if unmatched:
    print(f"[WARN] {len(unmatched)} exposure municipality names not found in the "
          f"boundary layer (maps will show them as 'No data'): {sorted(unmatched)[:10]}")

# -----------------------------------------------------------------------------
# 2d. Ground-motion fields at SEZ centroids and asset locations
# -----------------------------------------------------------------------------

print("Loading simulated ground-motion fields...")

gmf_assets = gp.read_file(GMF_ASSET_GEOJSON).to_crs(32633)
im_order = pd.read_csv(GMF_IM_ORDER_CSV)["IM"].tolist()
PGA_IM_IDX = im_order.index("rotD50_pga")

_rng_gmf = np.random.default_rng(RANDOM_SEED_BASE)


def load_scenario_pga(prefix: str) -> np.ndarray:
    """(n_gmf_sites, N_GMF_REALISATIONS) PGA [g], subsampled realisations."""
    gmfs = np.load(GMF_DIR / f"{prefix}_gmfs.npy", mmap_mode="r")
    n_avail = gmfs.shape[0]
    take = min(N_GMF_REALISATIONS, n_avail)
    sel = np.sort(_rng_gmf.choice(n_avail, size=take, replace=False))
    return np.array(gmfs[sel, :, PGA_IM_IDX], dtype=np.float32).T


PGA_SITES = {m: load_scenario_pga(pfx) for m, pfx in SCENARIOS.items()}
N_GMF = {m: PGA_SITES[m].shape[1] for m in MAGNITUDES}

# --- SEZ centroid rows of the GMF asset table -------------------------------
gmf_sez = gmf_assets[gmf_assets["asset_type"] == "sez_centroid"].copy()
gmf_sez["SEZ"] = pd.to_numeric(gmf_sez["SEZ"], errors="coerce").astype("int64")
sez_to_gmfrow = dict(zip(gmf_sez["SEZ"], gmf_sez.index))
missing_sez = [s for s in SEZ_IDS if s not in sez_to_gmfrow]
if missing_sez:
    raise KeyError(
        f"{len(missing_sez)} exposure SEZ have no simulated GMF site "
        f"(first few: {missing_sez[:5]}). Re-run simulate_ground_motion_sez.py "
        f"with ONLY_TRACTS_WITH_EXPOSURE covering the exposure file."
    )
SEZ_GMF_ROW = np.array([sez_to_gmfrow[s] for s in SEZ_IDS], dtype=int)

# ln PGA at SEZ centroids: dict scenario -> (N_SEZ, n_gmf) float32
LN_PGA_SEZ = {m: np.log(np.maximum(PGA_SITES[m][SEZ_GMF_ROW, :], 1e-12))
              for m in MAGNITUDES}


def match_asset_pga(exposure_gdf: gp.GeoDataFrame, asset_type: str,
                    label: str, tol_m: float = 100.0) -> np.ndarray:
    """
    Match each exposure feature to its nearest simulated GMF site of the
    given asset_type; return the GMF-site row indices.
    """
    sim = gmf_assets[gmf_assets["asset_type"] == asset_type]
    if sim.empty:
        raise KeyError(f"No GMF sites with asset_type='{asset_type}'")
    tree = cKDTree(np.column_stack([sim.geometry.x, sim.geometry.y]))
    pts = exposure_gdf.to_crs(32633)
    d, j = tree.query(np.column_stack([pts.geometry.x, pts.geometry.y]))
    if np.max(d) > tol_m:
        print(f"[WARN] {label}: {np.sum(d > tol_m)} features matched to a GMF "
              f"site farther than {tol_m:.0f} m (max {np.max(d):.0f} m).")
    return sim.index.to_numpy()[j]


SCHOOL_GMF_ROW = match_asset_pga(exposure_school_pga, "school", "schools")
BRIDGE_GMF_ROW = match_asset_pga(exposure_bridge_pga, "bridge", "bridges")

# Hospitals join the fragility-based assets: match them to simulated GMF
# sites too.  If simulate_ground_motion_sez.py produced dedicated 'hospital'
# sites those are used; otherwise fall back to the nearest simulated site of
# ANY type (the fields are spatially correlated, so a nearby site is a
# reasonable proxy) and report the matching distances.
if (gmf_assets["asset_type"] == "hospital").any():
    HOSPITAL_GMF_ROW = match_asset_pga(exposure_hospital_pga, "hospital", "hospitals")
else:
    print("[WARN] No GMF sites with asset_type='hospital'; matching hospitals "
          "to the nearest simulated site of ANY type. For exact site "
          "conditions add hospitals to simulate_ground_motion_sez.py and "
          "re-simulate the fields.")
    _tree_any = cKDTree(np.column_stack([gmf_assets.geometry.x, gmf_assets.geometry.y]))
    _pts_h = exposure_hospital_pga.to_crs(32633)
    _d_h, _j_h = _tree_any.query(np.column_stack([_pts_h.geometry.x, _pts_h.geometry.y]))
    print(f"  Hospital -> GMF-site distance [m]: median {np.median(_d_h):.0f}, "
          f"max {np.max(_d_h):.0f}")
    HOSPITAL_GMF_ROW = gmf_assets.index.to_numpy()[_j_h]

# Hospital exposure must carry the same vulnerability-class/floors/fragility
# structure as schools so the D -> E upgrade can be applied.
require_columns(
    exposure_hospital_pga,
    ["vuln_class", "n_floors"]
    + [f"Mu_DS{i}" for i in range(1, 6)] + [f"Sigma_DS{i}" for i in range(1, 6)],
    "hospital exposure (vuln_class/n_floors are required for the D->E "
    "hospital upgrade; add them to exposure_hospital_pga.geojson if missing)",
)

# Keep untouched copies
SCHOOL_ORIG = exposure_school_pga.copy(deep=True)
BRIDGE_ORIG = exposure_bridge_pga.copy(deep=True)
HOSPITAL_ORIG = exposure_hospital_pga.copy(deep=True)

print("Input data loaded.")


# =============================================================================
# 3. POLICY DECODER AND UPGRADE FUNCTIONS
# =============================================================================

def decode_policy(policy):
    """
    GRID-21x4 (base-21) factorial policies 0..194480:
        policy = res_level*9261 + bridge_level*441 + school_level*21
                 + hospital_level
        per-sector levels 0..20  ->  upgrade pct 0.00, 0.05, ..., 1.00
        policy 0 = all-zero baseline (no upgrade), same id as before.

    one-at-a-time (OAT) policies -- one sector upgraded, others at 0%:
        1000001-1000020: res-only      level 1-20 (5%..100%)
        2000001-2000020: bridge-only   level 1-20
        3000001-3000020: school-only   level 1-20
        4000001-4000020: hospital-only level 1-20
    """
    policy = int(policy)

    # --- one-at-a-time policies ---------------------------------------------
    if policy >= 1_000_000:
        block, lv = divmod(policy, 1_000_000)
        if block not in (1, 2, 3, 4) or not (1 <= lv <= 20):
            raise ValueError(f"Unknown policy id {policy}")
        pct = round(0.05 * lv, 2)
        out = {
            "pct_res": 0.0, "pct_bridge": 0.0, "pct_school": 0.0,
            "pct_hospital": 0.0,
            "res_level": 0, "bridge_level": 0, "school_level": 0,
            "hospital_level": 0,
        }
        if block == 1:
            out["pct_res"], out["res_level"] = pct, lv
        elif block == 2:
            out["pct_bridge"], out["bridge_level"] = pct, lv
        elif block == 3:
            out["pct_school"], out["school_level"] = pct, lv
        else:
            out["pct_hospital"], out["hospital_level"] = pct, lv
        return out

    # --- factorial grid-21x4 policies 0..194480 -------------------------------
    if not (0 <= policy < N_GRID_POLICIES):
        raise ValueError(f"Unknown policy id {policy}")
    res_level, rem = divmod(policy, N_GRID_LEVELS ** 3)
    bridge_level, rem = divmod(rem, N_GRID_LEVELS ** 2)
    school_level, hospital_level = divmod(rem, N_GRID_LEVELS)

    return {
        "pct_res": round(0.05 * res_level, 2),
        "pct_bridge": round(0.05 * bridge_level, 2),
        "pct_school": round(0.05 * school_level, 2),
        "pct_hospital": round(0.05 * hospital_level, 2),
        "res_level": int(res_level),
        "bridge_level": int(bridge_level),
        "school_level": int(school_level),
        "hospital_level": int(hospital_level),
    }


def apply_residential_upgrade_taxonomy(W0: dict, pct_upgrade: float) -> tuple[dict, float]:
    """
    Move pct_upgrade of every upgradable taxonomy (Buildings, DUs, Population)
    to its group's upgrade destination (UPGRADE_TARGET): the strongest real
    class in its (material, height) group if one dominates every DS, or the
    virtual DS-envelope '+UPGRADED' column otherwise. A class that is not
    upgradable (IS_UPGRADABLE == False -- either it IS the group's anchor, or
    it's itself a virtual column) is left untouched, so it keeps scoring
    against its own original curve and policy 0 always reproduces the raw
    fragility file exactly.
    Returns (upgraded matrices, total upgraded buildings).
    """
    W1 = {k: v.copy() for k, v in W0.items()}
    if pct_upgrade <= 0:
        return W1, 0.0

    p = float(np.clip(pct_upgrade, 0.0, 1.0))
    blg_upgraded = 0.0
    for j in range(N_TAX):
        if not IS_UPGRADABLE[j]:
            continue
        dest = int(UPGRADE_TARGET[j])
        for k, M in W1.items():
            moved = M[:, j] * p
            M[:, j] -= moved
            M[:, dest] += moved
            if k == "Buildings":
                blg_upgraded += float(moved.sum())
    return W1, blg_upgraded


def apply_bridge_upgrade(df_bridge: gp.GeoDataFrame, pct_upgrade: float, bridge_level: int) -> gp.GeoDataFrame:
    """
    NOTE: the selection of WHICH bridges are upgraded is drawn from a single
    FIXED random priority ordering of the eligible bridges (seeded once,
    independently of both the policy id and the upgrade level); level lv
    upgrades the first n_select(lv) bridges of that ordering.  This has two
    consequences:
      1. Every policy with the same pct_bridge upgrades the identical set of
         bridges, which is what makes the one-at-a-time run an exact stand-in
         for the full grid (as before).
      2. The upgrade sets are NESTED across levels: every bridge upgraded at
         20% is also upgraded at 25%, 30%, ..., so increasing the upgrade
         ratio can only ADD upgraded bridges and can never make outcomes
         worse by swapping the upgraded subset.
    """
    df = df_bridge.copy(deep=True)

    df["bridge_upgraded_count"] = 0
    df["bridge_upgrade_fraction"] = float(pct_upgrade)

    if pct_upgrade <= 0:
        return df

    col_collapse = "Media Collapse (g)"
    col_damage = "Media Damage (g)"
    col_sd_dmg = "Deviazione standard Damage (g)"
    col_sd_col = "Deviazione standard Collapse (g)"

    for c in [col_collapse, col_damage, col_sd_dmg, col_sd_col]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    donor = (
        df[[col_damage, col_collapse, col_sd_dmg, col_sd_col]]
        .dropna(subset=[col_damage, col_collapse])
        .sort_values([col_damage, col_collapse], ascending=[False, False])
        .head(1)
    )
    if donor.empty:
        return df

    best_damage = float(donor[col_damage].iloc[0])
    best_collapse = float(donor[col_collapse].iloc[0])
    best_sd_dmg = float(donor[col_sd_dmg].iloc[0])
    best_sd_col = float(donor[col_sd_col].iloc[0])

    at_best = df[col_damage].eq(best_damage) & df[col_collapse].eq(best_collapse)
    eligible_idx = np.flatnonzero((~at_best).values)
    n_select = int(np.floor(len(eligible_idx) * float(pct_upgrade)))

    if n_select > 0:
        # Fixed (level-independent) seed: one random priority ordering shared
        # by ALL upgrade levels.  Taking the first n_select entries makes the
        # upgraded sets nested/monotone in pct_upgrade.  The realisation
        # offset changes the ordering between upgrade realisations while
        # keeping it identical across levels WITHIN a realisation (so the
        # nesting property, and hence the exact OAT reconstruction, holds
        # within every realisation).
        rng = np.random.default_rng(
            RANDOM_SEED_BASE + 1000 + UPGRADE_SELECTION_SEED_OFFSET)
        priority_order = rng.permutation(eligible_idx)
        chosen = priority_order[:n_select]
        df.loc[chosen, col_damage] = best_damage
        df.loc[chosen, col_collapse] = best_collapse
        df.loc[chosen, col_sd_dmg] = best_sd_dmg
        df.loc[chosen, col_sd_col] = best_sd_col
        df.loc[chosen, "bridge_upgraded_count"] = 1

    return df


def apply_school_upgrade(df_school: gp.GeoDataFrame, pct_upgrade: float, school_level: int) -> gp.GeoDataFrame:
    """
    NOTE: as for bridges, the schools to upgrade are taken as the first
    n_select entries of a single FIXED random priority ordering of the
    eligible schools (seed independent of policy id AND of the upgrade
    level).  Every policy with the same pct_school therefore upgrades the
    identical set of schools (as before), and in addition the upgrade sets
    are NESTED across levels: raising pct_school only ADDS upgraded schools,
    it never swaps them, so outcomes cannot get worse with a higher ratio.
    The E-vs-F destination class of each upgraded D-class school is likewise
    pre-drawn per school from a fixed-seed stream, so a given school maps to
    the same destination class at every upgrade level.
    """
    df = df_school.copy(deep=True)
    df["school_upgraded"] = 0

    if pct_upgrade <= 0:
        return df

    require_columns(df, ["vuln_class", "n_floors"], "school exposure")

    mu_cols = [f"Mu_DS{i}" for i in range(1, 6)]
    sigma_cols = [f"Sigma_DS{i}" for i in range(1, 6)]
    param_cols = mu_cols + sigma_cols
    require_columns(df, param_cols, "school exposure")

    for c in param_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    tmpl_basic = (
        df[df["vuln_class"].isin(["A", "B", "C", "D"])]
        .groupby(["vuln_class", "n_floors"])[param_cols]
        .median()
    )
    tmpl_ef = (
        df[df["vuln_class"].isin(["E", "F"])]
        .groupby("n_floors")[param_cols]
        .median()
    )
    tmpl_class_anyfloor = (
        df[df["vuln_class"].isin(["A", "B", "C", "D"])]
        .groupby("vuln_class")[param_cols]
        .median()
    )
    tmpl_ef_anyfloor = df[df["vuln_class"].isin(["E", "F"])][param_cols].median()
    tmpl_global = df[param_cols].median()

    eligible_mask = df["vuln_class"].isin(["A", "B", "D"])
    eligible_idx = np.flatnonzero(eligible_mask.values)
    n_select = int(np.floor(len(eligible_idx) * float(pct_upgrade)))
    if n_select <= 0:
        return df

    # Fixed (level-independent) seed: one random priority ordering shared by
    # ALL upgrade levels; taking the first n_select entries makes the
    # upgraded school sets nested/monotone in pct_upgrade.
    rng_sel = np.random.default_rng(
        RANDOM_SEED_BASE + 3000 + UPGRADE_SELECTION_SEED_OFFSET)
    priority_order = rng_sel.permutation(eligible_idx)
    chosen = priority_order[:n_select]

    # Pre-draw ONE uniform per eligible school (in the fixed eligible_idx
    # order) from a second fixed-seed stream.  The E-vs-F destination of a
    # D-class school then depends only on the school itself, never on how
    # many other schools happen to be upgraded at the current level.
    rng_ef = np.random.default_rng(
        RANDOM_SEED_BASE + 6000 + UPGRADE_SELECTION_SEED_OFFSET)
    ef_uniform = dict(zip(eligible_idx.tolist(), rng_ef.random(len(eligible_idx))))

    ef_props = (
        df[df["vuln_class"].isin(["E", "F"])]
        .groupby(["n_floors", "vuln_class"])
        .size()
        .unstack(fill_value=0)
    )

    def pick_E_or_F(nfloors, u):
        if nfloors in ef_props.index:
            nE = float(ef_props.loc[nfloors].get("E", 0.0))
            nF = float(ef_props.loc[nfloors].get("F", 0.0))
            if nE + nF > 0:
                return "E" if u < nE / (nE + nF) else "F"
        return "E"

    for i in chosen:
        old_cls = df.at[i, "vuln_class"]
        nf = int(df.at[i, "n_floors"])

        if old_cls in ["A", "B"]:
            new_cls = "C"
            key = ("C", nf)
            if key in tmpl_basic.index:
                params = tmpl_basic.loc[key]
            elif "C" in tmpl_class_anyfloor.index:
                params = tmpl_class_anyfloor.loc["C"]
            else:
                params = tmpl_global
        else:
            new_cls = pick_E_or_F(nf, ef_uniform[int(i)])
            if nf in tmpl_ef.index:
                params = tmpl_ef.loc[nf]
            elif not tmpl_ef_anyfloor.isna().all():
                params = tmpl_ef_anyfloor
            else:
                params = tmpl_global

        df.at[i, "vuln_class"] = new_cls
        for c in param_cols:
            df.at[i, c] = float(params[c]) if pd.notna(params[c]) else float(tmpl_global[c])

    df.loc[chosen, "school_upgraded"] = 1
    return df


def apply_hospital_upgrade(df_hospital: gp.GeoDataFrame, pct_upgrade: float,
                           hospital_level: int) -> gp.GeoDataFrame:
    """
    Hospital upgrade: move buildings from vulnerability class
    HOSPITAL_UPGRADE_FROM_CLASS ('D') to HOSPITAL_UPGRADE_TO_CLASS ('E'),
    keeping n_floors unchanged.  Fragility parameters of an upgraded hospital
    are re-templated as the median Mu/Sigma of existing class-E hospitals
    with the SAME floor count (fallbacks: class-E any floor count; class E/F
    pooled; global median), so capacity strictly reflects the destination
    class at the building's own height.

    As for bridges/schools, the hospitals to upgrade are the first n_select
    entries of a single FIXED random priority ordering of the eligible
    (class-D) hospitals -- seed independent of policy id AND of the upgrade
    level -- so upgrade sets are identical for equal pct_hospital and NESTED
    across levels: raising pct_hospital only ADDS upgraded hospitals.
    """
    df = df_hospital.copy(deep=True)
    df["hospital_upgraded"] = 0

    if pct_upgrade <= 0:
        return df

    mu_cols = [f"Mu_DS{i}" for i in range(1, 6)]
    sigma_cols = [f"Sigma_DS{i}" for i in range(1, 6)]
    param_cols = mu_cols + sigma_cols
    for c in param_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    to_cls = HOSPITAL_UPGRADE_TO_CLASS
    tmpl_to_by_floor = (
        df[df["vuln_class"] == to_cls]
        .groupby("n_floors")[param_cols]
        .median()
    )
    tmpl_to_anyfloor = df[df["vuln_class"] == to_cls][param_cols].median()
    tmpl_ef_anyfloor = df[df["vuln_class"].isin(["E", "F"])][param_cols].median()
    tmpl_global = df[param_cols].median()

    eligible_mask = df["vuln_class"] == HOSPITAL_UPGRADE_FROM_CLASS
    eligible_idx = np.flatnonzero(eligible_mask.values)
    n_select = int(np.floor(len(eligible_idx) * float(pct_upgrade)))
    if n_select <= 0:
        return df

    # Fixed (level-independent) seed -> nested upgrade sets, cf. schools.
    rng_sel = np.random.default_rng(
        RANDOM_SEED_BASE + 4000 + UPGRADE_SELECTION_SEED_OFFSET)
    priority_order = rng_sel.permutation(eligible_idx)
    chosen = priority_order[:n_select]

    for i in chosen:
        nf = int(df.at[i, "n_floors"])
        if nf in tmpl_to_by_floor.index:
            params = tmpl_to_by_floor.loc[nf]
        elif not tmpl_to_anyfloor.isna().all():
            params = tmpl_to_anyfloor
        elif not tmpl_ef_anyfloor.isna().all():
            params = tmpl_ef_anyfloor
        else:
            params = tmpl_global

        df.at[i, "vuln_class"] = to_cls          # n_floors deliberately kept
        for c in param_cols:
            df.at[i, c] = float(params[c]) if pd.notna(params[c]) else float(tmpl_global[c])

    df.loc[chosen, "hospital_upgraded"] = 1
    return df


# =============================================================================
# 4. DAMAGE FUNCTIONS (GMF-BASED)
# =============================================================================

def res_exceedance_probs(scenario: float) -> np.ndarray:
    """
    P(DS >= i | PGA_r) for the residential long rows.
    Returns float32 array of shape (5, N_RES_ROWS, n_gmf), with monotone
    non-increasing exceedance probabilities over i.
    Depends only on the scenario (exposure counts do not enter), so it is
    computed once and cached.
    """
    if scenario in _RES_PE_CACHE:
        return _RES_PE_CACHE[scenario]

    ln_pga_rows = LN_PGA_SEZ[scenario][ROW_SEZ, :]           # (rows, n_gmf)
    pe = np.empty((5, N_RES_ROWS, ln_pga_rows.shape[1]), dtype=np.float32)
    for i in range(5):
        ln_th = np.log(frag_theta[ROW_TAX, i]).astype(np.float32)[:, None]
        bt = frag_beta[ROW_TAX, i].astype(np.float32)[:, None]
        pe[i] = scipy_norm.cdf((ln_pga_rows - ln_th) / bt).astype(np.float32)
    # enforce monotone exceedance (guards against any DS crossing)
    np.minimum.accumulate(pe, axis=0, out=pe)
    _RES_PE_CACHE[scenario] = pe
    return pe


_RES_PE_CACHE: dict = {}


def modal_res_ds(pe: np.ndarray) -> np.ndarray:
    """Return the most probable integer DS for every (row, GMF).

    ``pe[i]`` is P(DS >= i+1). Exact state probabilities are recovered as:
        P(DS=0) = 1 - P(DS>=1)
        P(DS=d) = P(DS>=d) - P(DS>=d+1), d=1,...,4
        P(DS=5) = P(DS>=5)

    Ties are resolved toward the LOWER damage state by ``np.argmax`` because
    states are ordered 0,...,5. This is deterministic conditional on the GMF.
    """
    n_rows, n_gmf = pe.shape[1], pe.shape[2]
    p_ds = np.empty((6, n_rows, n_gmf), dtype=np.float32)
    p_ds[0] = 1.0 - pe[0]
    for d in range(1, 5):
        p_ds[d] = np.maximum(pe[d - 1] - pe[d], 0.0)
    p_ds[5] = pe[4]

    # Small numerical corrections, then renormalise.
    np.clip(p_ds, 0.0, 1.0, out=p_ds)
    denom = p_ds.sum(axis=0, keepdims=True)
    p_ds /= np.maximum(denom, 1e-12)
    return np.argmax(p_ds, axis=0).astype(np.int8)


# -----------------------------------------------------------------------------
# DS_TREATMENT machinery: COMMON uniform draws for the "sampled" treatment.
# One uniform per (asset, GMF, scenario), drawn once and shared by EVERY
# policy / upgrade state of that asset (common random numbers).  The sampled
# DS is the exceedance-CDF inverse at that uniform,
#     DS = sum_i 1[U < P(DS >= i)],
# which reproduces the exact conditional DS distribution; and because an
# upgrade lowers every P(DS >= i), the sampled DS of the upgraded state can
# never exceed the non-upgraded one in the same (asset, GMF) cell.
# -----------------------------------------------------------------------------
_DS_UNIFORM_CACHE: dict = {}
_DS_U_SEED_OFFSET = {"res": 80000, "school": 81000, "bridge": 82000,
                     "hospital": 83000}


def ds_uniforms(asset_kind: str, scenario: float, n_assets: int,
                n_gmf: int) -> np.ndarray:
    """Fixed-seed uniforms of shape (n_assets, n_gmf), cached per key."""
    key = (asset_kind, scenario, n_assets, n_gmf)
    if key not in _DS_UNIFORM_CACHE:
        rng = np.random.default_rng(
            RANDOM_SEED_BASE + _DS_U_SEED_OFFSET[asset_kind] + int(scenario * 10))
        _DS_UNIFORM_CACHE[key] = rng.random((n_assets, n_gmf)).astype(np.float32)
    return _DS_UNIFORM_CACHE[key]


def sampled_ds_from_pe(pe: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Sampled integer DS per (row, GMF): DS = sum_i 1[U < pe[i]].

    ``pe`` has shape (n_states-1, rows, n_gmf) with pe[i] = P(DS >= i+1),
    monotone non-increasing over i; ``u`` has shape (rows, n_gmf)."""
    ds = np.zeros(pe.shape[1:], dtype=np.int8)
    for i in range(pe.shape[0]):
        ds += (u < pe[i]).astype(np.int8)
    return ds


def ds_realisations_from_pe(pe: np.ndarray, asset_kind: str,
                            scenario: float) -> np.ndarray:
    """Integer DS per (row, GMF) under the chosen DS_TREATMENT."""
    if DS_TREATMENT == "modal":
        return modal_res_ds(pe)
    elif DS_TREATMENT == "sampled":
        u = ds_uniforms(asset_kind, scenario, pe.shape[1], pe.shape[2])
        return sampled_ds_from_pe(pe, u)
    raise ValueError(f"Unknown DS_TREATMENT '{DS_TREATMENT}'")


def residential_upgrade_flow_weights(W_base: dict, pct_upgrade: float):
    """Return retained and moved exposure weights for every original row.

    Each original SEZ-taxonomy row is represented explicitly. An upgradable
    fraction is evaluated at its destination taxonomy, while the remaining
    fraction stays at the source taxonomy. This preserves the baseline modal
    DS of stock already in an anchor/destination class.
    """
    p = float(np.clip(pct_upgrade, 0.0, 1.0))
    upgradable_row = IS_UPGRADABLE[ROW_TAX]
    dest_row = ROW_SEZ * N_TAX + UPGRADE_TARGET[ROW_TAX]

    retained, moved = {}, {}
    for metric, matrix in W_base.items():
        w0 = matrix.reshape(-1).astype(np.float64, copy=False)
        moved_w = np.where(upgradable_row, p * w0, 0.0)
        retained_w = w0 - moved_w
        retained[metric] = retained_w
        moved[metric] = moved_w

    return retained, moved, dest_row.astype(np.int64)


def res_mean_ds(pe: np.ndarray, scenario: float) -> np.ndarray:
    """Mean per-GMF integer residential DS (modal or sampled) for each row."""
    return ds_realisations_from_pe(pe, "res", scenario).mean(axis=1)


def asset_mean_ds_5ds(mu: np.ndarray, sigma: np.ndarray, pga: np.ndarray,
                      asset_kind: str, scenario: float) -> np.ndarray:
    """Mean per-GMF integer DS (0-5, modal or sampled) for 5-state assets."""
    ln_pga = np.log(np.maximum(pga, 1e-12))
    pe = np.empty((5, pga.shape[0], pga.shape[1]), dtype=np.float64)
    prev = np.ones(pga.shape, dtype=np.float64)
    for i in range(5):
        cur = scipy_norm.cdf(
            (ln_pga - np.log(np.maximum(mu[:, i], 1e-12))[:, None])
            / np.maximum(sigma[:, i], 1e-12)[:, None]
        )
        cur = np.minimum(cur, prev)
        pe[i] = cur
        prev = cur
    ds = ds_realisations_from_pe(pe.astype(np.float32), asset_kind, scenario)
    return ds.mean(axis=1)


def compute_asset_ads_columns(df: pd.DataFrame, gmf_rows: np.ndarray,
                              asset_kind: str = "school") -> pd.DataFrame:
    """Mean-DS columns (modal or sampled, per DS_TREATMENT) for 5-DS assets
    (schools, hospitals), from simulated PGA."""
    out = df.copy(deep=True)
    mu = np.column_stack([pd.to_numeric(out[f"Mu_DS{i}"], errors="coerce")
                          .to_numpy(float) for i in range(1, 6)])
    sg = np.column_stack([pd.to_numeric(out[f"Sigma_DS{i}"], errors="coerce")
                          .to_numpy(float) for i in range(1, 6)])
    for m in MAGNITUDES:
        pga = PGA_SITES[m][gmf_rows, :]
        out[f"ADS_M{m}"] = asset_mean_ds_5ds(mu, sg, pga, asset_kind, m)
    return out


def compute_bridge_ads_columns(df_bridge: pd.DataFrame, gmf_rows: np.ndarray,
                               eps: float = 1e-12) -> pd.DataFrame:
    """Mean per-GMF integer DS (0-2, modal or sampled) for bridges."""
    out = df_bridge.copy(deep=True)

    med_dmg = np.maximum(pd.to_numeric(out["Media Damage (g)"], errors="coerce").to_numpy(float), eps)
    med_col = np.maximum(pd.to_numeric(out["Media Collapse (g)"], errors="coerce").to_numpy(float), eps)
    sd_dmg = np.maximum(pd.to_numeric(out["Deviazione standard Damage (g)"], errors="coerce").to_numpy(float), eps)
    sd_col = np.maximum(pd.to_numeric(out["Deviazione standard Collapse (g)"], errors="coerce").to_numpy(float), eps)

    for m in MAGNITUDES:
        ln_pga = np.log(np.maximum(PGA_SITES[m][gmf_rows, :], eps))
        p2 = scipy_norm.cdf((ln_pga - np.log(med_col)[:, None]) / sd_col[:, None])
        p_ge1 = scipy_norm.cdf((ln_pga - np.log(med_dmg)[:, None]) / sd_dmg[:, None])
        p_ge1 = np.maximum(p_ge1, p2)

        if DS_TREATMENT == "sampled":
            u = ds_uniforms("bridge", m, p_ge1.shape[0], p_ge1.shape[1])
            ds = ((u < p_ge1).astype(np.int8) + (u < p2).astype(np.int8))
        else:
            p0 = 1.0 - p_ge1
            p1 = np.maximum(p_ge1 - p2, 0.0)
            probs = np.stack([p0, p1, p2], axis=0)
            probs /= np.maximum(probs.sum(axis=0, keepdims=True), 1e-12)
            ds = np.argmax(probs, axis=0).astype(np.int8)
        out[f"ADS_M{m}"] = ds.mean(axis=1)
    return out


# =============================================================================
# 5. REPAIR TIME, IMPEDING FACTORS, DISPLACEMENT
# =============================================================================

def beta_params_from_mean_cov(mean_percent: float, cov: float) -> tuple[float, float]:
    mean = mean_percent / 100.0
    sd = mean * cov
    var = sd ** 2
    tmp = mean * (1.0 - mean) / var - 1.0
    return mean * tmp, (1.0 - mean) * tmp


RT_RATIO_SPEC = {
    1: (9.9, 0.248),
    2: (25.1, 0.322),
    3: (56.2, 0.182),
    4: (85.2, 0.139),
    5: (85.2, 0.139),
}
BETA_PARS = {ds: beta_params_from_mean_cov(mu_p, cov) for ds, (mu_p, cov) in RT_RATIO_SPEC.items()}

# Supplied earthquake impeding-factor lognormal parameters: (median days, beta).
# Values in parentheses in the source table correspond to DS=1; values outside
# parentheses correspond to DS>1. Inspection and financing have one common
# distribution for all damaged states.
IF_COMMON = {
    "inspection": (3.9, 0.54),
    "financing": (262.9, 0.57),
}
IF_DS1 = {
    "permitting": (5.5, 0.86),
    "contractor_structural": (78.9, 0.39),
    "contractor_interior": (39.4, 0.35),
    "contractor_exterior": (71.8, 0.53),
    "contractor_mechanical": (66.8, 0.47),
    "contractor_electrical": (47.1, 0.43),
    "contractor_staircase": (44.9, 0.39),
}
IF_DS2P = {
    "permitting": (43.8, 0.32),
    "contractor_structural": (117.8, 0.33),
    "contractor_interior": (95.9, 0.43),
    "contractor_exterior": (113.9, 0.81),
    "contractor_mechanical": (105.7, 0.86),
    "contractor_electrical": (61.9, 0.30),
    "contractor_staircase": (94.8, 0.94),
}

CONTRACTOR_KEYS = [
    "contractor_structural", "contractor_interior", "contractor_exterior",
    "contractor_mechanical", "contractor_electrical", "contractor_staircase",
]


def _logn(median, beta, size, rng):
    return rng.lognormal(np.log(median), beta, size=size).astype(np.float32)


def sample_if_total(params: dict, size, rng) -> np.ndarray:
    """Sample IF_EQ,tot = IF_ins + max(IF_fin, IF_con, IF_per).

    IF_con is the maximum of the six contractor-component delays, as in the
    existing workflow; only the top-level combination rule is changed here.
    """
    insp = _logn(*IF_COMMON["inspection"], size, rng)
    perm = _logn(*params["permitting"], size, rng)
    fin = _logn(*IF_COMMON["financing"], size, rng)
    cont = np.maximum.reduce([_logn(*params[k], size, rng) for k in CONTRACTOR_KEYS])
    return insp + np.maximum.reduce([fin, cont, perm])


def sample_recovery_lookup(n_rt: int, rng) -> np.ndarray:
    """Sample one common recovery-time vector for each integer DS.

    Returns an array ``lookup[DS, rt_realisation]`` with shape (6, n_rt).
    All exposure rows assigned the same modal DS use the same repair/IF draws.
    The draws are subsequently made non-decreasing over DS, element by element,
    so moving exposure to a lower DS cannot increase recovery time because of
    Monte Carlo noise in the repair-time or impeding-factor samples.
    """
    lookup = np.zeros((6, n_rt), dtype=np.float32)
    for dsi in range(1, 6):
        a, b = BETA_PARS[dsi]
        rt = rng.beta(a, b, size=n_rt).astype(np.float32) * FULL_REPAIR_TIME_DAYS
        params = IF_DS1 if dsi == 1 else IF_DS2P
        if_days = sample_if_total(params, n_rt, rng)
        lookup[dsi] = rt + if_days

    if RT_SAMPLING == "monotone":
        # Explicit monotonicity guard: T(DS=d) >= T(DS=d-1) for every draw.
        np.maximum.accumulate(lookup, axis=0, out=lookup)
    elif RT_SAMPLING != "independent":
        raise ValueError(f"Unknown RT_SAMPLING '{RT_SAMPLING}'")
    return lookup


def recovery_matrix_from_modal_ds(ds: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    """Map each row's modal integer DS to its common recovery-time vector."""
    return lookup[np.asarray(ds, dtype=np.int8)]


SHELTER_COEFFS = {"c0": -8.416, "c1": 1.722, "c2": 3.430, "c3": -1.252, "c4": -0.724}
PROTRACTED_COEFFS = {"c0": -11.012, "c1": 1.395, "c2": 36.376, "c3": -1.845}


def sheltered_displacement(H, I=ITALY_INCOME_INDEX, P=ITALY_PALMA_RATIO):
    H = np.maximum(np.asarray(H, dtype=float), 1e-9)
    c = SHELTER_COEFFS
    ln_y = (c["c0"] + c["c1"] * np.log(H) + c["c2"] * (I > 0.7)
            + c["c3"] * (P > 0.065) + c["c4"] * (I * np.log(H)))
    return np.exp(ln_y)


def protracted_displacement(H, I=ITALY_INCOME_INDEX, P=ITALY_PALMA_RATIO):
    H = np.maximum(np.asarray(H, dtype=float), 1e-9)
    c = PROTRACTED_COEFFS
    ln_y = (c["c0"] + c["c1"] * np.log(H) + c["c2"] * max(P, 0.12)
            + c["c3"] * (P > 0.044))
    return np.exp(ln_y)


# =============================================================================
# 6. RESIDENTIAL STOCHASTIC RECOVERY (SEZ-LEVEL, STREAMING OVER GMFs)
# =============================================================================

def residential_recovery_and_displacement(policy: int, decoded: dict,
                                          W_base: dict, W_upg: dict):
    """
    For each scenario:
      - assign the modal (most probable) integer DS to each SEZ-taxonomy row
        for each GMF realisation. No individual DS draw is made;
      - evaluate retained and upgraded exposure separately; for each moved
        fraction use min(source modal DS, destination modal DS), preserving
        baseline stock while guaranteeing the upgrade is not worse;
      - use common DS-indexed repair/IF samples, identical for every policy,
        with recovery time explicitly non-decreasing over DS;
      - accumulate, per SEZ: H (population in DS>=2) per GMF, and
        buildings/DU/population recovery-days per (GMF x RT realisation).
    Returns (muni_rows, sez_rows) lists of dict records.
    """
    muni_records, sez_records = [], []

    for m in MAGNITUDES:
        n_gmf = N_GMF[m]
        pe = res_exceedance_probs(m)               # (5, rows, n_gmf)

        # The per-GMF integer DS (modal, or sampled at common uniforms) is
        # identical for every policy; policies differ only through exposure
        # reallocation among taxonomy rows.
        ds_all = ds_realisations_from_pe(pe, "res", m)

        # Explicit source-to-destination exposure flows. For moved exposure,
        # the effective modal DS is min(source DS, destination DS), which
        # guarantees that upgrading cannot worsen DS because of a modal-class
        # switch. Baseline exposure already in a destination class is not
        # altered by this guard.
        retained_w, moved_w, dest_row = residential_upgrade_flow_weights(
            W_base, decoded["pct_res"]
        )

        # Repair-time/IF randomness is also common across ALL policy levels.
        # Do not include policy or res_level in this seed.
        rng = np.random.default_rng(RANDOM_SEED_BASE + 70000 + int(m * 10))

        w_blg_ret = retained_w["Buildings"]
        w_du_ret = retained_w["DwellingUnits"]
        w_pop_ret = retained_w["Population"]
        w_blg_mov = moved_w["Buildings"]
        w_du_mov = moved_w["DwellingUnits"]
        w_pop_mov = moved_w["Population"]

        # --- accumulators -------------------------------------------------
        n_cols = n_gmf * N_RT_REALISATIONS
        H_sez = np.zeros((N_SEZ, n_gmf), dtype=np.float32)
        blg_days = np.zeros((N_SEZ, n_cols), dtype=np.float32)
        du_days = np.zeros((N_SEZ, n_cols), dtype=np.float32)
        pop_days = np.zeros((N_SEZ, n_cols), dtype=np.float32)

        for g in range(n_gmf):
            ds = ds_all[:, g]

            # For the upgraded fraction, evaluate the destination taxonomy.
            # The min guard handles rare non-monotone modal-category switches.
            ds_dest = ds_all[dest_row, g]
            ds_moved = np.minimum(ds, ds_dest)

            # Shelter and protracted-displacement input uses population whose
            # retained or moved exposure has modal DS >= 2 in this GMF.
            h_weights = (
                w_pop_ret * (ds >= 2)
                + w_pop_mov * (ds_moved >= 2)
            )
            H_sez[:, g] = np.bincount(
                ROW_SEZ, weights=h_weights, minlength=N_SEZ
            )

            # One common recovery vector per DS and GMF. The lookup is
            # monotone in DS and common across policies.
            rec_lookup = sample_recovery_lookup(N_RT_REALISATIONS, rng)
            rec_ret = recovery_matrix_from_modal_ds(ds, rec_lookup)
            rec_mov = recovery_matrix_from_modal_ds(ds_moved, rec_lookup)
            sl = slice(g * N_RT_REALISATIONS, (g + 1) * N_RT_REALISATIONS)
            np.add.at(
                blg_days[:, sl], ROW_SEZ,
                rec_ret * w_blg_ret[:, None] + rec_mov * w_blg_mov[:, None]
            )
            np.add.at(
                du_days[:, sl], ROW_SEZ,
                rec_ret * w_du_ret[:, None] + rec_mov * w_du_mov[:, None]
            )
            np.add.at(
                pop_days[:, sl], ROW_SEZ,
                rec_ret * w_pop_ret[:, None] + rec_mov * w_pop_mov[:, None]
            )

        # --- SEZ totals of exposure ----------------------------------------
        tot_blg_sez = W_upg["Buildings"].sum(axis=1)
        tot_du_sez = W_upg["DwellingUnits"].sum(axis=1)
        tot_pop_sez = W_upg["Population"].sum(axis=1)

        # --- municipality aggregation --------------------------------------
        def muni_sum(A):
            out = np.zeros((N_MUNI, A.shape[1]), dtype=np.float64)
            np.add.at(out, SEZ_MUNI_CODE, A)
            return out

        H_muni = muni_sum(H_sez)
        blg_days_m = muni_sum(blg_days)
        du_days_m = muni_sum(du_days)
        pop_days_m = muni_sum(pop_days)
        tot_blg_m = np.bincount(SEZ_MUNI_CODE, weights=tot_blg_sez, minlength=N_MUNI)
        tot_du_m = np.bincount(SEZ_MUNI_CODE, weights=tot_du_sez, minlength=N_MUNI)
        tot_pop_m = np.bincount(SEZ_MUNI_CODE, weights=tot_pop_sez, minlength=N_MUNI)

        for k in range(N_MUNI):
            H_real = H_muni[k]
            sheltered_real = sheltered_displacement(H_real)
            protracted_real = protracted_displacement(H_real)
            b, d, p = blg_days_m[k], du_days_m[k], pop_days_m[k]
            avg_b = b / tot_blg_m[k] if tot_blg_m[k] > 0 else np.full_like(b, np.nan)
            avg_d = d / tot_du_m[k] if tot_du_m[k] > 0 else np.full_like(d, np.nan)
            avg_p = p / tot_pop_m[k] if tot_pop_m[k] > 0 else np.full_like(p, np.nan)

            muni_records.append({
                "POLICY": policy,
                "pct_res": decoded["pct_res"],
                "pct_bridge": decoded["pct_bridge"],
                "pct_school": decoded["pct_school"],
                "pct_hospital": decoded["pct_hospital"],
                "res_level": decoded["res_level"],
                "bridge_level": decoded["bridge_level"],
                "school_level": decoded["school_level"],
                "hospital_level": decoded["hospital_level"],
                "magnitude": m,
                "codistat": MUNI_CODISTAT[k],
                "municipality": MUNI_NAME[k],

                "tot_blg": float(tot_blg_m[k]),
                "tot_du": float(tot_du_m[k]),
                "tot_pop": float(tot_pop_m[k]),

                "H_pop_DS_ge_2_mean": float(np.mean(H_real)),
                "H_pop_DS_ge_2_p50": float(np.percentile(H_real, 50)),
                "H_pop_DS_ge_2_p95": float(np.percentile(H_real, 95)),

                "peak_sheltered_mean": float(np.mean(sheltered_real)),
                "peak_sheltered_p50": float(np.percentile(sheltered_real, 50)),
                "peak_sheltered_p95": float(np.percentile(sheltered_real, 95)),

                "protracted_displacement_mean": float(np.mean(protracted_real)),
                "protracted_displacement_p50": float(np.percentile(protracted_real, 50)),
                "protracted_displacement_p95": float(np.percentile(protracted_real, 95)),

                "building_recovery_days_total_mean": float(np.mean(b)),
                "building_recovery_days_total_p50": float(np.percentile(b, 50)),
                "building_recovery_days_total_p95": float(np.percentile(b, 95)),

                "dwelling_recovery_days_total_mean": float(np.mean(d)),
                "dwelling_recovery_days_total_p50": float(np.percentile(d, 50)),
                "dwelling_recovery_days_total_p95": float(np.percentile(d, 95)),

                "person_recovery_days_total_mean": float(np.mean(p)),
                "person_recovery_days_total_p50": float(np.percentile(p, 50)),
                "person_recovery_days_total_p95": float(np.percentile(p, 95)),

                "avg_recovery_time_per_building_mean": float(np.nanmean(avg_b)),
                "avg_recovery_time_per_building_p50": float(np.nanpercentile(avg_b, 50)),
                "avg_recovery_time_per_building_p95": float(np.nanpercentile(avg_b, 95)),

                "avg_recovery_time_per_dwelling_mean": float(np.nanmean(avg_d)),
                "avg_recovery_time_per_dwelling_p50": float(np.nanpercentile(avg_d, 50)),
                "avg_recovery_time_per_dwelling_p95": float(np.nanpercentile(avg_d, 95)),

                "avg_recovery_time_per_person_mean": float(np.nanmean(avg_p)),
                "avg_recovery_time_per_person_p50": float(np.nanpercentile(avg_p, 50)),
                "avg_recovery_time_per_person_p95": float(np.nanpercentile(avg_p, 95)),
            })

        # --- SEZ-level residential output (selected policies only) ----------
        if policy in SEZ_OUTPUT_POLICIES:
            for s in range(N_SEZ):
                if tot_blg_sez[s] <= 0:
                    continue
                b = blg_days[s].astype(float)
                p = pop_days[s].astype(float)
                sez_records.append({
                    "POLICY": policy,
                    "magnitude": m,
                    "SEZ": SEZ_IDS[s],
                    "codistat": MUNI_CODISTAT[SEZ_MUNI_CODE[s]],
                    "municipality": MUNI_NAME[SEZ_MUNI_CODE[s]],
                    "tot_blg": float(tot_blg_sez[s]),
                    "tot_du": float(tot_du_sez[s]),
                    "tot_pop": float(tot_pop_sez[s]),
                    "H_pop_DS_ge_2_mean": float(H_sez[s].mean()),
                    "building_recovery_days_total_mean": float(b.mean()),
                    "building_recovery_days_total_p95": float(np.percentile(b, 95)),
                    "avg_recovery_time_per_building_mean":
                        float(b.mean() / tot_blg_sez[s]),
                    "person_recovery_days_total_mean": float(p.mean()),
                    "avg_recovery_time_per_person_mean":
                        float(p.mean() / tot_pop_sez[s]) if tot_pop_sez[s] > 0 else np.nan,
                })

    return muni_records, sez_records


# =============================================================================
# 7. RESIDENTIAL ADS SUMMARY (MEAN MODAL DS FROM GMFs)
# =============================================================================

def residential_ads_summary(W_final: dict) -> pd.DataFrame:
    """One row per municipality x scenario for residential ADS metrics."""
    rows = []
    w_blg = W_final["Buildings"].reshape(-1)
    w_du = W_final["DwellingUnits"].reshape(-1)
    w_pop = W_final["Population"].reshape(-1)

    for m in MAGNITUDES:
        pe = res_exceedance_probs(m)
        eads = res_mean_ds(pe, m)                         # (rows,)
        p_ge1 = pe[0].mean(axis=1)                        # E[P(DS>=1)]
        p_ge2 = pe[1].mean(axis=1)                        # E[P(DS>=2)]

        for k in range(N_MUNI):
            mask = SEZ_MUNI_CODE[ROW_SEZ] == k
            rows.append({
                "codistat": MUNI_CODISTAT[k],
                "municipality": MUNI_NAME[k],
                "magnitude": m,
                "ADS_bldg_wmean_res": weighted_mean(eads[mask], w_blg[mask]),
                "ADS_du_wmean_res": weighted_mean(eads[mask], w_du[mask]),
                "ADS_pop_wmean_res": weighted_mean(eads[mask], w_pop[mask]),
                # threshold on mean modal DS across GMFs
                "n_bldg_ADS_ge_1_res": float(np.sum(np.where(eads[mask] >= 1.0, w_blg[mask], 0.0))),
                "n_du_ADS_ge_1_res": float(np.sum(np.where(eads[mask] >= 1.0, w_du[mask], 0.0))),
                "pop_ADS_ge_1_res": float(np.sum(np.where(eads[mask] >= 1.0, w_pop[mask], 0.0))),
                "n_bldg_ADS_ge_2_res": float(np.sum(np.where(eads[mask] >= 2.0, w_blg[mask], 0.0))),
                "n_du_ADS_ge_2_res": float(np.sum(np.where(eads[mask] >= 2.0, w_du[mask], 0.0))),
                "pop_ADS_ge_2_res": float(np.sum(np.where(eads[mask] >= 2.0, w_pop[mask], 0.0))),
                # probabilistic expected counts (new, GMF-based)
                "n_bldg_DS_ge_1_exp_res": float(np.sum(p_ge1[mask] * w_blg[mask])),
                "n_bldg_DS_ge_2_exp_res": float(np.sum(p_ge2[mask] * w_blg[mask])),
                "pop_DS_ge_2_exp_res": float(np.sum(p_ge2[mask] * w_pop[mask])),
            })
    return pd.DataFrame(rows)


# =============================================================================
# 8. SCHOOL AND BRIDGE SUMMARIES (unchanged logic, GMF-based ADS)
# =============================================================================

def first_existing_col(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"Could not find a column for {label}. Tried: {candidates}")


def summarize_school_by_muni(school_final: gp.GeoDataFrame) -> pd.DataFrame:
    student_col = "students_per_building"
    if student_col not in school_final.columns:
        student_col = first_existing_col(
            school_final,
            ["students", "n_students", "student_count", "tot_students"],
            "school student count",
        )

    id_col = "cod_edi" if "cod_edi" in school_final.columns else school_final.index.name
    if id_col is None:
        school_final = school_final.copy()
        school_final["_school_id"] = np.arange(len(school_final))
        id_col = "_school_id"

    school_final = school_final.copy()
    school_final[student_col] = pd.to_numeric(school_final[student_col], errors="coerce").fillna(0.0)
    school_final["muni_key"] = school_final["municipality"].map(norm_name)

    rows = []
    for muni_key, g in school_final.groupby("muni_key", dropna=False):
        total_students = float(g[student_col].sum())
        n_school_buildings = int(g[id_col].nunique())
        school_upgraded_count = float(pd.to_numeric(g["school_upgraded"], errors="coerce").fillna(0.0).sum())

        for m in MAGNITUDES:
            ads = pd.to_numeric(g[f"ADS_M{m}"], errors="coerce").to_numpy(float)
            students = g[student_col].to_numpy(float)
            students_losing = float(np.nansum(np.where(ads >= SCHOOL_LOSS_ADS_THRESHOLD, students, 0.0)))
            pct = 100.0 * students_losing / total_students if total_students > 0 else np.nan
            rows.append({
                "muni_key": muni_key,
                "magnitude": m,
                "n_school_buildings_school": n_school_buildings,
                "students_total_school": total_students,
                "school_upgraded_count_school": school_upgraded_count,
                "ADS_building_mean_school": float(np.nanmean(ads)) if np.isfinite(ads).any() else np.nan,
                "ADS_students_wmean_school": weighted_mean(ads, students),
                "students_losing_in_person_education_school": students_losing,
                "pct_students_losing_in_person_education_school": pct,
            })
    return pd.DataFrame(rows)


def summarize_bridge_by_muni(bridge_final: gp.GeoDataFrame) -> pd.DataFrame:
    bridge_gdf = bridge_final.to_crs(boundary_Avellino.crs).copy()

    id_col = "id_rir" if "id_rir" in bridge_gdf.columns else None
    if id_col is None:
        bridge_gdf["_bridge_id"] = np.arange(len(bridge_gdf))
        id_col = "_bridge_id"

    keep_cols = [id_col, "geometry", "bridge_upgraded_count"] + [f"ADS_M{m}" for m in MAGNITUDES]
    bridge_clean = bridge_gdf[keep_cols].copy()

    bridge_with_muni = gp.sjoin(
        bridge_clean,
        boundary_Avellino[["muni_key", "geometry"]],
        how="left",
        predicate="intersects",
    ).drop_duplicates(subset=[id_col], keep="first")

    rows = []
    for muni_key, g in bridge_with_muni.groupby("muni_key", dropna=False):
        n_bridge = int(g[id_col].nunique())
        bridge_upgraded_count = float(pd.to_numeric(g["bridge_upgraded_count"], errors="coerce").fillna(0.0).sum())
        for m in MAGNITUDES:
            ads = pd.to_numeric(g[f"ADS_M{m}"], errors="coerce").to_numpy(float)

            # DIM #2 redefinition: a bridge is expected to experience damage
            # when its expected (GMF-mean) damage state is >= 1. The total
            # impact is the number of such bridges; the mean impact is their
            # percentage among all bridges in the municipality.
            n_expected_damaged = float(np.nansum(ads >= 1.0))
            pct_expected_damaged = (
                100.0 * n_expected_damaged / n_bridge if n_bridge > 0 else np.nan
            )

            rows.append({
                "muni_key": muni_key,
                "magnitude": m,
                "n_bridge_bridge": n_bridge,
                "bridge_upgraded_count_bridge": bridge_upgraded_count,

                # Legacy names are intentionally retained so all existing CSV
                # schemas and downstream scripts remain compatible. Their
                # meanings are now the revised DIM #2 definitions above.
                "total_bridge_damage_state_bridge": n_expected_damaged,
                "mean_bridge_damage_state_bridge": pct_expected_damaged,

                "n_bridge_ADS_ge_1_bridge": n_expected_damaged,
                "n_bridge_ADS_ge_1p5_bridge": float(np.nansum(ads >= 1.5)),
            })
    return pd.DataFrame(rows)


def summarize_hospital_by_muni(hospital_final: gp.GeoDataFrame) -> pd.DataFrame:
    """Municipality summary of hospital DAMAGE (fourth upgrade stream).

    Column suffix '_hospitaldmg' (NOT '_hospital', which is reserved for the
    accessibility columns): hospital-damage columns depend only on the
    hospital upgrade level, while accessibility depends on (bridge, hospital)
    jointly -- the reconstruction keys off these suffixes.
    """
    hosp_gdf = hospital_final.to_crs(boundary_Avellino.crs).copy()
    hosp_gdf["_hospital_id"] = np.arange(len(hosp_gdf))

    keep_cols = (["_hospital_id", "geometry", "hospital_upgraded"]
                 + [f"ADS_M{m}" for m in MAGNITUDES])
    hosp_clean = hosp_gdf[keep_cols].copy()

    hosp_with_muni = gp.sjoin(
        hosp_clean,
        boundary_Avellino[["muni_key", "geometry"]],
        how="left",
        predicate="intersects",
    ).drop_duplicates(subset=["_hospital_id"], keep="first")

    rows = []
    for muni_key, g in hosp_with_muni.groupby("muni_key", dropna=False):
        n_hospital = int(g["_hospital_id"].nunique())
        upgraded = float(pd.to_numeric(g["hospital_upgraded"], errors="coerce").fillna(0.0).sum())
        for m in MAGNITUDES:
            ads = pd.to_numeric(g[f"ADS_M{m}"], errors="coerce").to_numpy(float)
            rows.append({
                "muni_key": muni_key,
                "magnitude": m,
                "n_hospital_hospitaldmg": n_hospital,
                "hospital_upgraded_count_hospitaldmg": upgraded,
                "total_hospital_damage_state_hospitaldmg": float(np.nansum(ads)),
                "mean_hospital_damage_state_hospitaldmg": float(np.nanmean(ads)) if np.isfinite(ads).any() else np.nan,
                "n_hospital_nonfunctional_hospitaldmg": float(
                    np.nansum(ads >= HOSPITAL_FUNCTIONALITY_ADS_THRESHOLD)),
            })
    return pd.DataFrame(rows)


# =============================================================================
# 9. HOSPITAL ACCESSIBILITY (unchanged; expected-ADS threshold)
# =============================================================================

def load_or_build_graph() -> nx.MultiDiGraph:
    if GRAPH_CACHE_PATH.exists():
        print(f"Loading cached road graph: {GRAPH_CACHE_PATH}")
        with open(GRAPH_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    print("Downloading/building OSMnx road graph for Avellino, Italy...")
    graph = ox.graph_from_place("Avellino, Italy", network_type="drive")
    graph = ox.project_graph(graph, to_crs=32633)
    with open(GRAPH_CACHE_PATH, "wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
    return graph


def add_nearest_network_nodes(graph, centroids, hospitals, bridges):
    cent = centroids.to_crs(32633).copy()
    hosp = hospitals.to_crs(32633).copy()
    br = bridges.to_crs(32633).copy()
    cent["node"] = ox.distance.nearest_nodes(graph, cent.geometry.x, cent.geometry.y)
    hosp["node"] = ox.distance.nearest_nodes(graph, hosp.geometry.x, hosp.geometry.y)
    br["node"] = ox.distance.nearest_nodes(graph, br.geometry.x, br.geometry.y)
    return cent, hosp, br


def decay_weights(dist_km: np.ndarray, d0: float, kind: str = "stepped") -> np.ndarray:
    r = dist_km / d0
    W = np.zeros_like(r, dtype=float)
    if kind == "stepped":
        W[(r >= 0.0) & (r < 0.2)] = 1.0
        W[(r >= 0.2) & (r < 0.4)] = 0.8
        W[(r >= 0.4) & (r < 0.8)] = 0.55
        W[(r >= 0.8) & (r <= 1.0)] = 0.15
    else:
        W = np.exp(-r)
        W[r > 1.0] = 0.0
    W[~np.isfinite(dist_km)] = 0.0
    return W


def compute_fca_accessibility(dist_km, demand, capacity,
                              d0_km: float = HOSPITAL_ACCESS_D0_KM,
                              kind: str = HOSPITAL_DECAY_KIND) -> np.ndarray:
    W = decay_weights(dist_km, d0_km, kind=kind)
    demand = np.asarray(demand, dtype=float)
    capacity = np.asarray(capacity, dtype=float)
    denom_j = (demand[:, None] * W).sum(axis=0)
    ratio_j = np.divide(capacity, denom_j, out=np.zeros_like(capacity, dtype=float), where=denom_j > 0)
    return (W * ratio_j[None, :]).sum(axis=1)


def distance_matrix_to_hospitals(graph, centroids, hospitals) -> np.ndarray:
    n_i, n_j = len(centroids), len(hospitals)
    dist = np.full((n_i, n_j), np.nan, dtype=float)
    for j, hospital in hospitals.reset_index(drop=True).iterrows():
        target = hospital["node"]
        try:
            lengths_m = nx.single_source_dijkstra_path_length(graph, target, weight="length")
        except Exception:
            lengths_m = {}
        for i, centroid in centroids.reset_index(drop=True).iterrows():
            val_m = lengths_m.get(centroid["node"], np.nan)
            if np.isfinite(val_m):
                dist[i, j] = val_m / 1000.0
    return dist


def prepare_hospital_accessibility_inputs():
    if not RUN_HOSPITAL_ACCESSIBILITY:
        return None

    graph = load_or_build_graph()
    cent = centroid_Avellino.copy()
    hosp = hospitals_Avellino.copy()
    br = BRIDGE_ORIG.copy()
    cent, hosp, br = add_nearest_network_nodes(graph, cent, hosp, br)

    pop_gdf = gp.read_file(AVELLINO_POP_PATH)
    cent = cent.merge(pop_gdf, how="left", left_on="com_name", right_on="nome_com")

    if "pop_2011" not in cent.columns:
        pop_col = first_existing_col(cent, ["population", "pop", "Pop", "residenti", "POP2011"], "municipality population")
        cent["pop_2011"] = pd.to_numeric(cent[pop_col], errors="coerce")

    if len(cent) > 114:
        cent.loc[114, "pop_2011"] = 61489
    if len(cent) > 25:
        cent.loc[25, "pop_2011"] = 19081
    cent["pop_2011"] = pd.to_numeric(cent["pop_2011"], errors="coerce").fillna(0.0)

    hosp["capacity"] = pd.to_numeric(hosp["PL Program"], errors="coerce").fillna(0.0)

    # Map each accessibility hospital (beds shapefile, capacity source) to its
    # nearest fragility hospital (exposure_hospital_pga row, damage source),
    # so a damaged fragility hospital zeroes the right capacity entry.
    _expo_32633 = HOSPITAL_ORIG.to_crs(32633)
    _tree_expo = cKDTree(np.column_stack([_expo_32633.geometry.x,
                                          _expo_32633.geometry.y]))
    _hosp_32633 = hosp.to_crs(32633)
    _d_be, beds_to_expo = _tree_expo.query(
        np.column_stack([_hosp_32633.geometry.x, _hosp_32633.geometry.y]))
    if np.max(_d_be) > 250.0:
        print(f"[WARN] {int(np.sum(_d_be > 250.0))} accessibility hospitals "
              f"matched to a fragility hospital farther than 250 m "
              f"(max {np.max(_d_be):.0f} m); check that the beds shapefile "
              f"and exposure_hospital_pga.geojson describe the same facilities.")

    dist_normal = distance_matrix_to_hospitals(graph, cent, hosp)
    # Pre-event baseline: full network, ALL hospitals functional at full
    # capacity (damage only affects the post-event state).
    cent["A_F_normal_stepped"] = compute_fca_accessibility(
        dist_normal,
        demand=cent["pop_2011"].to_numpy(float),
        capacity=hosp["capacity"].to_numpy(float),
    )
    return {"graph": graph, "centroids": cent, "hospitals": hosp,
            "bridges_with_nodes": br, "beds_to_expo": beds_to_expo}


HOSPITAL_ACCESS_INPUTS = prepare_hospital_accessibility_inputs()


# Post-event distance matrices depend ONLY on which road nodes are damaged
# (i.e. on the bridge state), so they are cached by the damaged-node set:
# every (bridge level, hospital level) pair -- and every OAT policy sharing
# the same bridge state -- reuses the same Dijkstra pass, and the hospital
# level enters only through the (cheap, vectorised) capacity vector.
_DIST_POST_CACHE: dict = {}


def _post_event_distances(damaged_nodes: np.ndarray) -> np.ndarray:
    inputs = HOSPITAL_ACCESS_INPUTS
    key = frozenset(int(n) for n in damaged_nodes)
    if key in _DIST_POST_CACHE:
        return _DIST_POST_CACHE[key]

    graph_mod = inputs["graph"].copy()
    removed_edges = []
    for node in key:
        if node in graph_mod.nodes:
            removed_edges.extend(list(graph_mod.edges(node, keys=True)))
    if removed_edges:
        graph_mod.remove_edges_from(removed_edges)

    dist_post = distance_matrix_to_hospitals(
        graph_mod, inputs["centroids"], inputs["hospitals"])
    _DIST_POST_CACHE[key] = dist_post
    return dist_post


def _damaged_bridge_nodes(bridge_final_32633: gp.GeoDataFrame, m: float) -> np.ndarray:
    return (bridge_final_32633.loc[
        pd.to_numeric(bridge_final_32633[f"ADS_M{m}"], errors="coerce")
        >= BRIDGE_ADS_THRESHOLD_FOR_NETWORK_FAILURE,
        "node",
    ].dropna().astype(int).unique())


def _event_capacities(hospital_final: pd.DataFrame, m: float) -> np.ndarray:
    """Capacity vector of the accessibility hospitals under hospital damage:
    a hospital whose mean DS reaches HOSPITAL_FUNCTIONALITY_ADS_THRESHOLD is
    non-functional -> capacity 0 (removed from the potential destinations)."""
    inputs = HOSPITAL_ACCESS_INPUTS
    cap = inputs["hospitals"]["capacity"].to_numpy(float).copy()
    expo_ads = pd.to_numeric(hospital_final[f"ADS_M{m}"], errors="coerce").to_numpy(float)
    nonfunctional = expo_ads[inputs["beds_to_expo"]] >= HOSPITAL_FUNCTIONALITY_ADS_THRESHOLD
    cap[nonfunctional] = 0.0
    return cap


def compute_hospital_accessibility_for_policy(
        bridge_final: gp.GeoDataFrame,
        hospital_final: pd.DataFrame) -> pd.DataFrame:
    """Post-event 2SFCA accessibility under BOTH disruption mechanisms:
    bridges with ADS >= threshold prune the road network, and hospitals with
    mean DS >= threshold lose their capacity."""
    if not RUN_HOSPITAL_ACCESSIBILITY:
        rows = []
        for muni_key in boundary_Avellino["muni_key"].unique():
            for m in MAGNITUDES:
                rows.append({
                    "muni_key": muni_key,
                    "magnitude": m,
                    "A_F_normal_stepped_hospital": np.nan,
                    "A_F_event_stepped_hospital": np.nan,
                    "healthcare_access_drop_hospital": np.nan,
                })
        return pd.DataFrame(rows)

    inputs = HOSPITAL_ACCESS_INPUTS
    cent = inputs["centroids"]
    bridge_nodes = inputs["bridges_with_nodes"][["node"]].copy().reset_index(drop=True)

    bridge_final_32633 = bridge_final.to_crs(32633).copy().reset_index(drop=True)
    if "node" not in bridge_final_32633.columns:
        bridge_final_32633["node"] = bridge_nodes["node"].to_numpy()

    rows = []
    for m in MAGNITUDES:
        dist_post = _post_event_distances(_damaged_bridge_nodes(bridge_final_32633, m))
        access_event = compute_fca_accessibility(
            dist_post,
            demand=cent["pop_2011"].to_numpy(float),
            capacity=_event_capacities(hospital_final, m),
        )

        tmp = cent[["com_name", "A_F_normal_stepped"]].copy()
        tmp["A_F_event_stepped"] = access_event
        for _, r in tmp.iterrows():
            baseline, event = r["A_F_normal_stepped"], r["A_F_event_stepped"]
            drop = max(float(baseline) - float(event), 0.0) if pd.notna(baseline) and pd.notna(event) else np.nan
            rows.append({
                "muni_key": norm_name(r["com_name"]),
                "magnitude": m,
                "A_F_normal_stepped_hospital": baseline,
                "A_F_event_stepped_hospital": event,
                "healthcare_access_drop_hospital": drop,
            })
    return pd.DataFrame(rows)


# =============================================================================
# 9B. BRIDGE / ROAD-NETWORK DISRUPTION MAPS -- same terrain/context styling as
# the choropleth maps and plot_avellino_assets_map_with_terrain.py.
# =============================================================================

def _as_gdf_from_cached(df, crs=32633):
    df = df.copy()
    if isinstance(df, gp.GeoDataFrame):
        if df.crs is None:
            df = df.set_crs(crs)
        return df.to_crs(crs)
    if "geometry" in df.columns:
        return gp.GeoDataFrame(df, geometry="geometry", crs=crs).to_crs(crs)
    if "geometry_x" in df.columns:
        return gp.GeoDataFrame(df, geometry="geometry_x", crs=crs).to_crs(crs)
    if "geometry_y" in df.columns:
        return gp.GeoDataFrame(df, geometry="geometry_y", crs=crs).to_crs(crs)
    raise ValueError("Could not rebuild GeoDataFrame: no geometry column found.")


def plot_bridge_network_disruption_maps(policy, bridge_final, out_dir,
                                        ds_thresh=BRIDGE_ADS_THRESHOLD_FOR_NETWORK_FAILURE):
    if HOSPITAL_ACCESS_INPUTS is None:
        print("[INFO] Hospital/network inputs unavailable. Skipping bridge-network maps.")
        return

    # All routing/graph logic stays in the metric CRS (EPSG:32633) the graph
    # was built in -- only the final drawing step reprojects to Web Mercator
    # so it lines up with the same cached terrain image and province context
    # used by the choropleth maps.
    graph_base = HOSPITAL_ACCESS_INPUTS["graph"]
    cent = _as_gdf_from_cached(HOSPITAL_ACCESS_INPUTS["centroids"], crs=32633)
    hosp = _as_gdf_from_cached(HOSPITAL_ACCESS_INPUTS["hospitals"], crs=32633)
    bridge_nodes = HOSPITAL_ACCESS_INPUTS["bridges_with_nodes"][["node"]].copy().reset_index(drop=True)

    bridge_plot = bridge_final.to_crs(32633).copy().reset_index(drop=True)
    if "node" not in bridge_plot.columns:
        bridge_plot["node"] = bridge_nodes["node"].to_numpy()

    nodes_orig, edges_orig = ox.graph_to_gdfs(graph_base)

    policy_dir = Path(out_dir) / f"policy_{policy}"
    policy_dir.mkdir(parents=True, exist_ok=True)

    if ADD_TERRAIN_TO_NETWORK_MAPS:
        ctx = _get_province_context()
        xmin, xmax, ymin, ymax = ctx["xmin"], ctx["xmax"], ctx["ymin"], ctx["ymax"]
        cent_plot = cent.to_crs(CRS_PLOT)
        hosp_plot = hosp.to_crs(CRS_PLOT)
    else:
        boundary_plot = boundary_Avellino.to_crs(edges_orig.crs)
        xmin, ymin, xmax, ymax = boundary_plot.total_bounds
        cent_plot, hosp_plot = cent, hosp

    # Fixed data aspect ratio for the figure box, so the panel is never
    # stretched relative to true geographic proportions.
    _ext_w, _ext_h = xmax - xmin, ymax - ymin
    fig_w = 12.0
    fig_h = float(np.clip(fig_w * (_ext_h / _ext_w), 6.0, 14.0))

    for m in MAGNITUDES:
        ads_col = f"ADS_M{m}"
        damaged_bridges = bridge_plot.loc[pd.to_numeric(bridge_plot[ads_col], errors="coerce") >= ds_thresh].copy()
        functional_bridges = bridge_plot.loc[pd.to_numeric(bridge_plot[ads_col], errors="coerce") < ds_thresh].copy()

        damaged_nodes = damaged_bridges["node"].dropna().astype(int).unique().tolist()

        graph_modified = graph_base.copy()
        removed_edges = []
        for node in damaged_nodes:
            if node in graph_modified.nodes:
                removed_edges.extend(list(graph_modified.edges(node, keys=True)))
        if removed_edges:
            graph_modified.remove_edges_from(removed_edges)

        _, edges_eq = ox.graph_to_gdfs(graph_modified)
        removed_idx = edges_orig.index.difference(edges_eq.index)
        edges_removed = edges_orig.loc[removed_idx].copy()

        if ADD_TERRAIN_TO_NETWORK_MAPS:
            edges_eq_plot = edges_eq.to_crs(CRS_PLOT)
            edges_removed_plot = edges_removed.to_crs(CRS_PLOT) if not edges_removed.empty else edges_removed
            functional_bridges_plot = (functional_bridges.to_crs(CRS_PLOT)
                                      if not functional_bridges.empty else functional_bridges)
            damaged_bridges_plot = (damaged_bridges.to_crs(CRS_PLOT)
                                    if not damaged_bridges.empty else damaged_bridges)
        else:
            edges_eq_plot, edges_removed_plot = edges_eq, edges_removed
            functional_bridges_plot, damaged_bridges_plot = functional_bridges, damaged_bridges

        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.set_aspect("equal")

        if ADD_TERRAIN_TO_NETWORK_MAPS:
            # Region tints (terrain shows through them outside the province).
            if ctx["have_regions"]:
                ctx["regioni"].plot(ax=ax, facecolor=COL_ITALY_FILL, alpha=COL_ITALY_ALPHA,
                                    edgecolor="black", linewidth=0.2, zorder=0.6)
                ctx["campania"].plot(ax=ax, facecolor=COL_CAMPANIA_FILL, alpha=COL_CAMPANIA_ALPHA,
                                     edgecolor="black", linewidth=0.7, zorder=0.8)
            # Opaque flat interior masks the terrain inside the province, same
            # role as the province fill in plot_avellino_assets_map_with_terrain.py
            # (the road network / markers are drawn as overlays on top of it).
            ctx["province_gdf"].plot(ax=ax, facecolor=COL_PROVINCE_FILL, edgecolor="none", zorder=1)
            ctx["boundary_3857"].boundary.plot(ax=ax, color=COL_MUNI_EDGE, linestyle="dashed",
                                               linewidth=0.5, zorder=1.5)
            ctx["province_gdf"].boundary.plot(ax=ax, color="black", linewidth=4, alpha=0.15, zorder=2)
            ctx["province_gdf"].boundary.plot(ax=ax, color=COL_PROVINCE_EDGE, linewidth=1.2, zorder=2.5)
        else:
            boundary_plot.plot(ax=ax, facecolor="none", edgecolor=COL_MUNI_EDGE,
                               linestyle="dashed", linewidth=0.5, zorder=1)

        if not edges_removed_plot.empty:
            edges_removed_plot.plot(ax=ax, linewidth=1.5, color="red", alpha=0.9, zorder=3)
        edges_eq_plot.plot(ax=ax, linewidth=0.25, color="black", alpha=0.75, zorder=4)
        cent_plot.plot(ax=ax, marker=".", color=COL_CENTROID,
                       markersize=MARKERSIZE_CENTROID, zorder=5)
        hosp_plot.plot(ax=ax, marker="P", facecolor=COL_HOSPITAL, edgecolor="gray",
                       linewidth=0.5, markersize=MARKERSIZE_HOSPITAL, zorder=6)
        if not functional_bridges_plot.empty:
            functional_bridges_plot.plot(ax=ax, marker="^", facecolor=COL_BRIDGE,
                                        edgecolor="gray", linewidth=0.5,
                                        markersize=MARKERSIZE_BRIDGE, zorder=7)
        if not damaged_bridges_plot.empty:
            damaged_bridges_plot.plot(ax=ax, facecolor=COL_BRIDGE_DAMAGED, 
                                      markersize=MARKERSIZE_BRIDGE,edgecolor="gray", linewidth=0.5,
                                     marker="^", zorder=8)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.autoscale(False)

        if ADD_TERRAIN_TO_NETWORK_MAPS:
            draw_terrain_background(ax, xmin, xmax, ymin, ymax)
            add_matlab_style_scalebar(ax, xmin, xmax, ymin, ymax, ctx["lat_mid"])
            add_north_arrow(ax)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)

        ax.set_axis_off()

        legend_handles = []
        if ADD_TERRAIN_TO_NETWORK_MAPS:
            legend_handles.append(
                Patch(facecolor=COL_PROVINCE_FILL, edgecolor=COL_PROVINCE_EDGE,
                     linewidth=1.0, label="Avellino Province")
            )
        legend_handles += [
            Line2D([0], [0], color=COL_MUNI_EDGE, linestyle="--", linewidth=0.8, label="Municipality boundaries"),
            Line2D([0], [0], color="black", linewidth=0.8, label="Functional road network"),
            Line2D([0], [0], color="red", linewidth=1.5, label="Disconnected roads"),
            Line2D([0], [0], marker=".", color="none", markerfacecolor=COL_CENTROID,
                   markersize=LEGEND_MARKERSIZE_CENTROID, label="Municipality centroids"),
            Line2D([0], [0], marker="P", color="none", markerfacecolor=COL_HOSPITAL,
                   markeredgecolor="gray", markersize=LEGEND_MARKERSIZE_HOSPITAL, label="Hospitals"),
            Line2D([0], [0], marker="^", color="none", markerfacecolor=COL_BRIDGE,
                   markeredgecolor="gray", markersize=LEGEND_MARKERSIZE_BRIDGE, label="Functional bridges"),
            Line2D([0], [0], marker="^", color="none", markerfacecolor=COL_BRIDGE_DAMAGED,
                   markeredgecolor="gray", markersize=LEGEND_MARKERSIZE_BRIDGE, label="Non-functional bridges"),
        ]
        ax.legend(handles=legend_handles, loc="upper left", **LEGEND_STYLE)
        out_png = policy_dir / f"bridge_network_disruption_M{m}_policy_{policy}.png"
        fig.savefig(out_png, dpi=MAP_DPI, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved bridge-network disruption maps for policy {policy}: {policy_dir}")


# =============================================================================
# 10. POLICY CALCULATION
# =============================================================================

# -----------------------------------------------------------------------------
# Final (post-upgrade, min-enforced) asset states per upgrade LEVEL.  These
# helpers are the single source of truth used both by calculate_policy and by
# the (bridge x hospital) accessibility cross-table, so the table entries are
# exactly the states the OAT policies produce.  Results are cached per level
# and MUST be invalidated when UPGRADE_SELECTION_SEED_OFFSET changes (the
# __main__ realisation loop calls reset_level_state_caches()).
# -----------------------------------------------------------------------------
_BRIDGE_FINAL_CACHE: dict = {}
_HOSPITAL_FINAL_CACHE: dict = {}
_SCHOOL_FINAL_CACHE: dict = {}


def reset_level_state_caches():
    _BRIDGE_FINAL_CACHE.clear()
    _HOSPITAL_FINAL_CACHE.clear()
    _SCHOOL_FINAL_CACHE.clear()
    _DIST_POST_CACHE.clear()


def bridge_final_for_level(level: int) -> gp.GeoDataFrame:
    if level not in _BRIDGE_FINAL_CACHE:
        pct = round(0.05 * level, 2)
        bridge_base = BRIDGE_ORIG.copy(deep=True)
        bridge_upg = apply_bridge_upgrade(bridge_base, pct, level)
        base_ads = compute_bridge_ads_columns(bridge_base, BRIDGE_GMF_ROW)
        upg_ads = compute_bridge_ads_columns(bridge_upg, BRIDGE_GMF_ROW)
        final = upg_ads.copy()
        for m in MAGNITUDES:
            c = f"ADS_M{m}"
            final[c] = np.minimum(base_ads[c].to_numpy(float),
                                  upg_ads[c].to_numpy(float))
        _BRIDGE_FINAL_CACHE[level] = final
    return _BRIDGE_FINAL_CACHE[level]


def school_final_for_level(level: int) -> gp.GeoDataFrame:
    if level not in _SCHOOL_FINAL_CACHE:
        pct = round(0.05 * level, 2)
        school_base = SCHOOL_ORIG.copy(deep=True)
        school_upg = apply_school_upgrade(school_base, pct, level)
        base_ads = compute_asset_ads_columns(school_base, SCHOOL_GMF_ROW, "school")
        upg_ads = compute_asset_ads_columns(school_upg, SCHOOL_GMF_ROW, "school")
        final = upg_ads.copy()
        for m in MAGNITUDES:
            c = f"ADS_M{m}"
            final[c] = np.minimum(base_ads[c].to_numpy(float),
                                  upg_ads[c].to_numpy(float))
        _SCHOOL_FINAL_CACHE[level] = final
    return _SCHOOL_FINAL_CACHE[level]


def hospital_final_for_level(level: int) -> gp.GeoDataFrame:
    if level not in _HOSPITAL_FINAL_CACHE:
        pct = round(0.05 * level, 2)
        hospital_base = HOSPITAL_ORIG.copy(deep=True)
        hospital_upg = apply_hospital_upgrade(hospital_base, pct, level)
        base_ads = compute_asset_ads_columns(hospital_base, HOSPITAL_GMF_ROW, "hospital")
        upg_ads = compute_asset_ads_columns(hospital_upg, HOSPITAL_GMF_ROW, "hospital")
        final = upg_ads.copy()
        for m in MAGNITUDES:
            c = f"ADS_M{m}"
            final[c] = np.minimum(base_ads[c].to_numpy(float),
                                  upg_ads[c].to_numpy(float))
        _HOSPITAL_FINAL_CACHE[level] = final
    return _HOSPITAL_FINAL_CACHE[level]


def build_accessibility_bh_table() -> pd.DataFrame:
    """
    EXACT accessibility over the full 21x21 (bridge level x hospital level)
    cross-grid for the CURRENT upgrade realisation.

    Cheap by construction: post-event road distances depend only on the
    bridge level (21 cached Dijkstra passes per magnitude, the same ones the
    OAT bridge policies use), while the hospital level only changes the
    capacity vector inside the vectorised 2SFCA formula (441 evaluations per
    magnitude, milliseconds each).

    Returns a long DataFrame with columns [bridge_level, hospital_level,
    muni_key, magnitude, A_F_normal_stepped_hospital,
    A_F_event_stepped_hospital, healthcare_access_drop_hospital].
    """
    if not RUN_HOSPITAL_ACCESSIBILITY:
        return pd.DataFrame(columns=[
            "bridge_level", "hospital_level", "muni_key", "magnitude",
            "A_F_normal_stepped_hospital", "A_F_event_stepped_hospital",
            "healthcare_access_drop_hospital"])

    inputs = HOSPITAL_ACCESS_INPUTS
    cent = inputs["centroids"]
    demand = cent["pop_2011"].to_numpy(float)
    muni_keys = cent["com_name"].map(norm_name).to_numpy()
    baseline = cent["A_F_normal_stepped"].to_numpy(float)
    bridge_nodes = inputs["bridges_with_nodes"][["node"]].copy().reset_index(drop=True)

    frames = []
    for m in MAGNITUDES:
        caps = {h: _event_capacities(hospital_final_for_level(h), m)
                for h in range(N_GRID_LEVELS)}
        for b in range(N_GRID_LEVELS):
            bridge_final_32633 = (bridge_final_for_level(b)
                                  .to_crs(32633).copy().reset_index(drop=True))
            if "node" not in bridge_final_32633.columns:
                bridge_final_32633["node"] = bridge_nodes["node"].to_numpy()
            dist_post = _post_event_distances(
                _damaged_bridge_nodes(bridge_final_32633, m))
            for h in range(N_GRID_LEVELS):
                event = compute_fca_accessibility(dist_post, demand=demand,
                                                  capacity=caps[h])
                drop = np.maximum(baseline - event, 0.0)
                frames.append(pd.DataFrame({
                    "bridge_level": b,
                    "hospital_level": h,
                    "muni_key": muni_keys,
                    "magnitude": m,
                    "A_F_normal_stepped_hospital": baseline,
                    "A_F_event_stepped_hospital": event,
                    "healthcare_access_drop_hospital": drop,
                }))
    return pd.concat(frames, ignore_index=True)


def calculate_policy(policy: int):
    decoded = decode_policy(policy)

    print(
        f"\nPolicy {policy:>7}: "
        f"res={decoded['pct_res']*100:>3.0f}%, "
        f"bridge={decoded['pct_bridge']*100:>3.0f}%, "
        f"school={decoded['pct_school']*100:>3.0f}%, "
        f"hospital={decoded['pct_hospital']*100:>3.0f}%"
    )

    # ---- final (upgraded, 'no worse than baseline') asset states -------------
    W_base = RES_W0
    W_upg, blg_upgraded = apply_residential_upgrade_taxonomy(RES_W0, decoded["pct_res"])
    school_final = school_final_for_level(decoded["school_level"])
    bridge_final = bridge_final_for_level(decoded["bridge_level"])
    hospital_final = hospital_final_for_level(decoded["hospital_level"])

    if PLOT_BRIDGE_NETWORK_MAPS and policy in PLOT_BRIDGE_NETWORK_POLICIES:
        plot_bridge_network_disruption_maps(policy, bridge_final, BRIDGE_NETWORK_MAP_DIR)

    # ---- residential stochastic recovery/displacement (SEZ level) -----------
    muni_records, sez_records = residential_recovery_and_displacement(
        policy, decoded, W_base, W_upg)
    df_impact_muni = pd.DataFrame(muni_records)
    df_impact_muni["blg_upgraded_total"] = blg_upgraded
    df_impact_muni["muni_key"] = df_impact_muni["municipality"].map(norm_name)

    # ---- residential ADS summary --------------------------------------------
    df_res_ads = residential_ads_summary(W_upg)
    df_impact_muni = df_impact_muni.merge(
        df_res_ads, on=["codistat", "municipality", "magnitude"], how="left")

    # ---- school impacts -------------------------------------------------------
    df_school = summarize_school_by_muni(school_final)
    df_impact_muni = df_impact_muni.merge(df_school, on=["muni_key", "magnitude"], how="left")

    # ---- bridge impacts -------------------------------------------------------
    df_bridge = summarize_bridge_by_muni(bridge_final)
    df_impact_muni = df_impact_muni.merge(df_bridge, on=["muni_key", "magnitude"], how="left")

    # ---- hospital damage impacts (fourth upgrade stream) ----------------------
    df_hosp_dmg = summarize_hospital_by_muni(hospital_final)
    df_impact_muni = df_impact_muni.merge(df_hosp_dmg, on=["muni_key", "magnitude"], how="left")

    # ---- hospital accessibility (bridge network + hospital functionality) ----
    if RUN_HOSPITAL_ACCESSIBILITY:
        df_hosp = compute_hospital_accessibility_for_policy(bridge_final, hospital_final)
        df_impact_muni = df_impact_muni.merge(df_hosp, on=["muni_key", "magnitude"], how="left")

    return df_impact_muni, sez_records


# =============================================================================
# 11. CLEAN SIX-METRIC OUTPUT (unchanged)
# =============================================================================

def build_clean_six_metric_municipality_file(df_impact_muni_all: pd.DataFrame) -> pd.DataFrame:
    out = df_impact_muni_all.copy()

    out["pct_population_requiring_immediate_shelter"] = np.where(
        out["tot_pop"] > 0,
        100.0 * out["peak_sheltered_mean"] / out["tot_pop"],
        np.nan,
    )
    out["pct_population_facing_protracted_displacement"] = np.where(
        out["tot_pop"] > 0,
        100.0 * out["protracted_displacement_mean"] / out["tot_pop"],
        np.nan,
    )
    out["total_drop_healthcare_accessibility_x_population"] = (
        out["healthcare_access_drop_hospital"] * out["tot_pop"]
        if "healthcare_access_drop_hospital" in out.columns else np.nan
    )

    clean = pd.DataFrame({
        "POLICY": out["POLICY"],
        "pct_res": out["pct_res"],
        "pct_bridge": out["pct_bridge"],
        "pct_school": out["pct_school"],
        "pct_hospital": out["pct_hospital"],
        "res_level": out["res_level"],
        "bridge_level": out["bridge_level"],
        "school_level": out["school_level"],
        "hospital_level": out["hospital_level"],
        "magnitude": out["magnitude"],
        "codistat": out["codistat"],
        "municipality": out["municipality"],

        "total_residential_buildings": out["tot_blg"],
        "total_population": out["tot_pop"],
        "total_bridges": out.get("n_bridge_bridge", np.nan),
        "total_students": out.get("students_total_school", np.nan),
        "total_hospitals": out.get("n_hospital_hospitaldmg", np.nan),

        "total_residential_recovery_time_building_days": out["building_recovery_days_total_mean"],
        "mean_residential_recovery_time_days": out["avg_recovery_time_per_building_mean"],

        # Revised DIM #2. Legacy column names are retained for output-schema
        # compatibility: total = number of bridges with expected DS >= 1;
        # mean = percentage of bridges with expected DS >= 1.
        "total_bridge_damage_state_bridge": out.get("total_bridge_damage_state_bridge", np.nan),
        "mean_bridge_damage_state": out.get("mean_bridge_damage_state_bridge", np.nan),

        "peak_population_requiring_immediate_shelter_persons": out["peak_sheltered_mean"],
        "pct_population_requiring_immediate_shelter": out["pct_population_requiring_immediate_shelter"],

        "population_facing_protracted_displacement_persons": out["protracted_displacement_mean"],
        "pct_population_facing_protracted_displacement": out["pct_population_facing_protracted_displacement"],

        "students_losing_in_person_education_persons": out.get("students_losing_in_person_education_school", np.nan),
        "pct_students_losing_in_person_education": out.get("pct_students_losing_in_person_education_school", np.nan),

        # informative hospital-damage columns (not one of the six DIMs; the
        # hospital sector reaches the score only through accessibility)
        "total_hospital_damage_state": out.get("total_hospital_damage_state_hospitaldmg", np.nan),
        "mean_hospital_damage_state": out.get("mean_hospital_damage_state_hospitaldmg", np.nan),
        "n_hospitals_nonfunctional": out.get("n_hospital_nonfunctional_hospitaldmg", np.nan),

        "total_drop_healthcare_accessibility_x_population": out["total_drop_healthcare_accessibility_x_population"],
        "mean_drop_municipality_healthcare_accessibility": out.get("healthcare_access_drop_hospital", np.nan),
    })
    return clean


# -----------------------------------------------------------------------------
# Reconstruction of the FULL 21^4 grid municipality table from the
# one-at-a-time run PLUS the (bridge x hospital) accessibility cross-table
# (per-sector levels 0..20 = 0%..100%; level 0 rows come from baseline).
#
# Municipality-level columns by driving sector:
#   *_school       -> school upgrade only
#   *_bridge       -> bridge upgrade only (bridge damage summaries)
#   *_hospitaldmg  -> hospital upgrade only (hospital damage summaries)
#   *_hospital     -> accessibility: depends on BOTH the bridge level (road
#                     network pruning) and the hospital level (capacity
#                     zeroing) -> taken from the (b, h) cross-table, NOT from
#                     an OAT slice
#   everything else -> residential upgrade only (recovery, shelter,
#                     displacement, residential ADS, exposure totals)
# so grid policy (r, b, s, h) = res-only level r  +  bridge-only level b  +
# school-only level s  +  hospital-only level h  +  cross-table cell (b, h).
#
# Because the upgrade selections and the DS / recovery sampling are seeded
# independently of the policy id, running the full 194481-policy grid through
# this script would produce EXACTLY these values: the reconstruction is
# bit-identical to a full run, not an approximation.
# -----------------------------------------------------------------------------

RECON_ID_COLS = ["POLICY", "pct_res", "pct_bridge", "pct_school", "pct_hospital",
                 "res_level", "bridge_level", "school_level", "hospital_level"]
RECON_KEYS = ["magnitude", "codistat"]

ACCESS_COLS = ["A_F_normal_stepped_hospital", "A_F_event_stepped_hospital",
               "healthcare_access_drop_hospital"]


def _classify_muni_columns(cols: list[str]):
    school_cols = [c for c in cols if c.endswith("_school")]
    hospdmg_cols = [c for c in cols if c.endswith("_hospitaldmg")]
    access_cols = [c for c in cols if c.endswith("_hospital")]
    bridge_cols = [c for c in cols if c.endswith("_bridge")]
    other = school_cols + hospdmg_cols + access_cols + bridge_cols
    res_cols = [c for c in cols if c not in other]
    return res_cols, bridge_cols, school_cols, hospdmg_cols, access_cols


def _access_bh_tables(df_access_bh: pd.DataFrame,
                      muni_lookup: pd.DataFrame) -> dict:
    """Cross-table {(b, h): frame indexed by RECON_KEYS with ACCESS_COLS},
    keyed to the exposure municipalities via muni_key -> codistat."""
    acc = df_access_bh.merge(muni_lookup, on="muni_key", how="inner")
    tables = {}
    for (b, h), g in acc.groupby(["bridge_level", "hospital_level"]):
        tables[(int(b), int(h))] = (
            g.set_index(RECON_KEYS)[ACCESS_COLS].sort_index())
    missing = [(b, h) for b in range(N_GRID_LEVELS) for h in range(N_GRID_LEVELS)
               if (b, h) not in tables]
    if missing:
        raise ValueError(
            f"Accessibility cross-table is missing {len(missing)} "
            f"(bridge, hospital) cells, e.g. {missing[:5]}")
    return tables


def iter_full_grid_muni_from_oat(df_oat: pd.DataFrame,
                                 df_access_bh: pd.DataFrame,
                                 policies=None):
    """
    Yield (policy, block) for grid-21x4 policies (default: all 0..194480;
    pass an iterable of ids to restrict), where block is the municipality-
    level frame of that policy with exactly the same columns (and column
    order) as the OAT run output.  Accessibility columns come from the
    (bridge, hospital) cross-table.
    """
    col_order = list(df_oat.columns)
    data_cols = [c for c in col_order if c not in RECON_ID_COLS + RECON_KEYS]
    # 'municipality' carries no sector suffix and is res-classified, so the
    # municipality name travels with the residential table.
    res_cols, bridge_cols, school_cols, hospdmg_cols, access_cols = (
        _classify_muni_columns(data_cols))

    def sector_tables(base_id: int, cols: list[str]) -> dict[int, pd.DataFrame]:
        tables = {}
        for lv in range(0, N_GRID_LEVELS):
            pid = 0 if lv == 0 else base_id + lv
            df = df_oat.loc[df_oat["POLICY"] == pid, RECON_KEYS + cols]
            if df.empty:
                raise ValueError(
                    f"OAT policy {pid} missing from results; "
                    "cannot reconstruct the full grid."
                )
            tables[lv] = df.set_index(RECON_KEYS).sort_index()
        return tables

    res_t = sector_tables(OAT_RES_BASE, res_cols)
    br_t = sector_tables(OAT_BRIDGE_BASE, bridge_cols)
    sc_t = sector_tables(OAT_SCHOOL_BASE, school_cols)
    hd_t = sector_tables(OAT_HOSPITAL_BASE, hospdmg_cols)

    muni_lookup = (df_oat.loc[df_oat["POLICY"] == 0,
                              ["codistat", "municipality"]]
                   .drop_duplicates())
    muni_lookup = muni_lookup.assign(
        muni_key=muni_lookup["municipality"].map(norm_name))[["muni_key", "codistat"]]
    acc_t = (_access_bh_tables(df_access_bh, muni_lookup)
             if access_cols else None)

    if policies is None:
        policies = range(0, N_GRID_POLICIES)

    for policy in policies:
        d = decode_policy(policy)
        r, b = d["res_level"], d["bridge_level"]
        s, h = d["school_level"], d["hospital_level"]

        block = res_t[r].join(br_t[b]).join(sc_t[s]).join(hd_t[h])
        if acc_t is not None:
            block = block.join(acc_t[(b, h)])
        block = block.reset_index()
        block["POLICY"] = policy
        block["pct_res"] = d["pct_res"]
        block["pct_bridge"] = d["pct_bridge"]
        block["pct_school"] = d["pct_school"]
        block["pct_hospital"] = d["pct_hospital"]
        block["res_level"] = r
        block["bridge_level"] = b
        block["school_level"] = s
        block["hospital_level"] = h
        yield policy, block[col_order]


def detect_extensive_columns(df: pd.DataFrame) -> list[str]:
    """Columns aggregated by SUM (not MEAN) in the province summary --
    identical rules to the original workflow."""
    extensive_cols = [
        "tot_blg", "tot_du", "tot_pop",
        "H_pop_DS_ge_2_mean",
        "peak_sheltered_mean",
        "protracted_displacement_mean",
        "building_recovery_days_total_mean",
        "dwelling_recovery_days_total_mean",
        "person_recovery_days_total_mean",
    ]
    for c in df.columns:
        if (
            c.startswith("n_bldg_") or c.startswith("n_du_") or c.startswith("pop_ADS_")
            or c.startswith("pop_DS_") or c.startswith("n_school_")
            or c.startswith("students_total") or c.startswith("school_upgraded_count")
            or c.startswith("students_ADS_") or c.startswith("students_losing_in_person_education")
            or c.startswith("n_bridge") or c.startswith("bridge_upgraded_count")
            or c.startswith("total_bridge_damage_state")
            or c.startswith("n_hospital_") or c.startswith("hospital_upgraded_count")
            or c.startswith("total_hospital_damage_state")
            or c.startswith("total_drop_healthcare_accessibility")
        ):
            if c not in extensive_cols:
                extensive_cols.append(c)
    return extensive_cols


PROV_ID_COLS = ["POLICY", "pct_res", "pct_bridge", "pct_school", "pct_hospital",
                "res_level", "bridge_level", "school_level", "hospital_level",
                "magnitude"]


def province_aggregate(df: pd.DataFrame, extensive_cols: list[str]) -> pd.DataFrame:
    """Province-level aggregation with the original rules, plus revised DIM #2.

    Extensive quantities are summed and other numeric quantities are averaged,
    as before. For DIM #2, however, the province-level percentage is computed
    from the province totals (expected-damaged bridges / total bridges), so it
    is bridge-weighted rather than an unweighted mean of municipal percentages.
    """
    agg_dict = {}
    for c in df.columns:
        if c in PROV_ID_COLS or c in ["codistat", "municipality"]:
            continue
        if c in extensive_cols:
            agg_dict[c] = "sum"
        elif pd.api.types.is_numeric_dtype(df[c]):
            agg_dict[c] = "mean"

    out = df.groupby(PROV_ID_COLS, as_index=False).agg(agg_dict)
    if {"total_bridge_damage_state_bridge", "n_bridge_bridge"}.issubset(out.columns):
        out["mean_bridge_damage_state_bridge"] = np.where(
            out["n_bridge_bridge"] > 0,
            100.0 * out["total_bridge_damage_state_bridge"] / out["n_bridge_bridge"],
            np.nan,
        )
    return out


# =============================================================================
# 12. CLEAN SIX-METRIC MAPS (unchanged; panels per scenario)
# =============================================================================

TOTAL_METRIC_COLUMNS = {
    "building_total_recovery": (
        "total_residential_recovery_time_building_days",
        "Total recovery time for residential buildings",
        "residences x days",
    ),
    "bridge_total_damage": (
        "total_bridge_damage_state_bridge",
        "Number of bridges expected to experience damage",
        "bridges",
    ),
    "shelter_total": (
        "peak_population_requiring_immediate_shelter_persons",
        "Peak population requiring immediate shelter assistance",
        "persons",
    ),
    "protracted_total": (
        "population_facing_protracted_displacement_persons",
        "Population facing protracted displacement",
        "persons",
    ),
    "education_total": (
        "students_losing_in_person_education_persons",
        "Students losing access to in-person education",
        "students",
    ),
    "healthcare_total": (
        "total_drop_healthcare_accessibility_x_population",
        "Total drop in municipality-level healthcare accessibility x population",
        "person-weighted accessibility drop",
    ),
}

MEAN_METRIC_COLUMNS = {
    "building_mean_recovery": (
        "mean_residential_recovery_time_days",
        "Mean recovery time for residential buildings",
        "days",
    ),
    "bridge_mean_damage": (
        "mean_bridge_damage_state",
        "Bridges expected to experience damage",
        "%",
    ),
    "shelter_pct": (
        "pct_population_requiring_immediate_shelter",
        "Population requiring immediate shelter assistance",
        "%",
    ),
    "protracted_pct": (
        "pct_population_facing_protracted_displacement",
        "Population facing protracted displacement",
        "%",
    ),
    "education_pct": (
        "pct_students_losing_in_person_education",
        "Students losing access to in-person education",
        "%",
    ),
    "healthcare_mean_drop": (
        "mean_drop_municipality_healthcare_accessibility",
        "Drop in municipality-level healthcare accessibility",
        "unitless",
    ),
}


def _nice_vmin_vmax(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))
    if np.isclose(vmin, vmax):
        pad = 0.5 if np.isclose(vmin, 0.0) else abs(vmin) * 0.05
        return vmin - pad, vmax + pad
    return vmin, vmax


# -----------------------------------------------------------------------------
# 12a. Terrain/context backdrop for choropleth maps, matching
# plot_avellino_assets_map_with_terrain.py's look: shaded-relief terrain
# OUTSIDE the province, an opaque fill masking it INSIDE, region tints,
# MATLAB-style scale bar, north arrow. The province geometry, region layers,
# and the fetched terrain image never change across the many maps this
# script draws, so they are all built/fetched ONCE and cached.
# -----------------------------------------------------------------------------

_TERRAIN_IMG_CACHE = None   # (img_array, extent) once fetched, or "FAILED"


def get_cached_terrain_image(xmin, xmax, ymin, ymax):
    """Fetch the terrain basemap image for the (fixed) study-area extent
    once and reuse it for every subsequent choropleth panel, instead of
    re-fetching tiles per figure. Tries the same provider list, in the same
    order, as plot_avellino_assets_map_with_terrain.py."""
    global _TERRAIN_IMG_CACHE
    if _TERRAIN_IMG_CACHE is not None:
        return None if _TERRAIN_IMG_CACHE == "FAILED" else _TERRAIN_IMG_CACHE

    try:
        import contextily as cx
    except ImportError:
        print("[plot] contextily is not installed -> pip install contextily; "
              "choropleth maps will use a flat background instead of terrain.")
        _TERRAIN_IMG_CACHE = "FAILED"
        return None

    provider_names = [
        "Esri.WorldTopoMap",
        "OpenTopoMap",
        "Esri.WorldShadedRelief",
        "Esri.WorldHillshade",
        "Esri.WorldTerrain",
        "Esri.WorldPhysical",
    ]
    for name in provider_names:
        try:
            src = cx.providers
            for part in name.split("."):
                src = src[part]
        except (KeyError, AttributeError):
            continue
        try:
            print(f"[plot] Fetching terrain tiles (once, cached for all maps): {name} ...")
            img, ext = cx.bounds2img(xmin, ymin, xmax, ymax, source=src, ll=False)
            print(f"  OK: {name}")
            _TERRAIN_IMG_CACHE = (img, ext)
            return _TERRAIN_IMG_CACHE
        except Exception as err:
            print(f"  FAILED ({name}): {type(err).__name__}: {err}")

    _TERRAIN_IMG_CACHE = "FAILED"
    return None


def draw_terrain_background(ax, xmin, xmax, ymin, ymax):
    """Draw the cached terrain image (or a flat fallback) at zorder 0.

    IMPORTANT: do NOT pass aspect= to imshow here. Axes.imshow() calls
    self.set_aspect(aspect) whenever aspect is not None, which would silently
    override the equal-aspect set on the axes (ax.set_aspect("equal")) and
    stretch the whole panel -- terrain AND the choropleth/vector layers on
    top of it -- to fill the subplot box instead of preserving true
    geographic proportions.
    """
    cached = get_cached_terrain_image(xmin, xmax, ymin, ymax)
    if cached is not None:
        img, ext = cached
        ax.imshow(img, extent=ext, zorder=0, interpolation="bilinear")
        return True
    ax.add_patch(Rectangle(
        (xmin, ymin), xmax - xmin, ymax - ymin,
        facecolor=COL_FALLBACK_BG, edgecolor="none", zorder=0,
    ))
    return False


def add_matlab_style_scalebar(ax, xmin, xmax, ymin, ymax, lat_mid):
    """MATLAB geographic-axes style dual-unit (km / mi) scale bar (identical
    to plot_avellino_assets_map_with_terrain.py)."""
    W = xmax - xmin
    H = ymax - ymin
    merc_to_ground = np.cos(np.radians(lat_mid))
    ground_width_m = W * merc_to_ground

    def nice_length(target_m, unit_m):
        nice = [1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 100, 200, 500]
        vals = [v for v in nice if v * unit_m <= target_m]
        return vals[-1] if vals else nice[0]

    target = 0.20 * ground_width_m
    km_val = nice_length(target, 1_000.0)
    mi_val = nice_length(target, 1_609.344)
    km_len = km_val * 1_000.0 / merc_to_ground
    mi_len = mi_val * 1_609.344 / merc_to_ground

    x0 = xmin + 0.035 * W
    y_km = ymin + 0.075 * H
    y_mi = ymin + 0.045 * H
    tick = 0.008 * H
    style = dict(color="#3a3a3a", linewidth=1.6, zorder=11,
                 solid_capstyle="butt",
                 path_effects=[pe.withStroke(linewidth=3.2, foreground="white")])
    txt_style = dict(color="#3a3a3a", fontsize=10, va="center", ha="left", zorder=11,
                     path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])

    for y, blen, label in [(y_km, km_len, f"{km_val} km"), (y_mi, mi_len, f"{mi_val} mi")]:
        ax.plot([x0, x0 + blen], [y, y], **style)
        ax.plot([x0, x0], [y - tick, y + tick], **style)
        ax.plot([x0 + blen, x0 + blen], [y - tick, y + tick], **style)
        ax.text(x0 + blen + 0.012 * W, y, label, **txt_style)


def add_north_arrow(ax):
    """North arrow in axes-fraction coordinates -- same position/style as
    plot_mean_pga_sez_and_assets_terrain.py. Using axes fraction (rather than
    data coordinates) keeps it pinned just inside the top-right corner of the
    panel regardless of the data extent or aspect ratio, so it never ends up
    sitting at (or past) the edge of the figure."""
    x, y = 0.945, 0.835
    length = 0.075
    ax.annotate(
        "",
        xy=(x, y + length),
        xytext=(x, y),
        xycoords="axes fraction",
        arrowprops=dict(
            facecolor="#333333",
            edgecolor="white",
            linewidth=0.8,
            width=3.0,
            headwidth=11,
            headlength=11,
        ),
        zorder=20,
    )
    ax.text(
        x, y + length + 0.017, "N",
        transform=ax.transAxes,
        ha="center", va="bottom",
        fontsize=11, fontweight="bold",
        color="#333333",
        path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
        zorder=20,
    )


_PROVINCE_CTX = None


def _get_province_context():
    """One-time (cached) setup: the Web-Mercator boundary/province layers,
    ISTAT region tints, and padded extent shared by every choropleth map."""
    global _PROVINCE_CTX
    if _PROVINCE_CTX is not None:
        return _PROVINCE_CTX

    boundary_3857 = boundary_Avellino.to_crs(CRS_PLOT)

    clean = boundary_3857[boundary_3857.geometry.notna() & ~boundary_3857.geometry.is_empty]
    finite = np.isfinite(clean.geometry.bounds.values).all(axis=1)
    if not finite.all():
        clean = clean[finite]
    try:
        clean_geoms = clean.geometry.make_valid()
    except AttributeError:
        clean_geoms = clean.geometry.buffer(0)
    province_poly = unary_union(clean_geoms.values)
    if not province_poly.is_valid:
        province_poly = province_poly.buffer(0)
    province_gdf = gp.GeoDataFrame(geometry=[province_poly], crs=CRS_PLOT)

    try:
        regioni = gp.read_file(REGION_PATH).to_crs(CRS_PLOT)
        campania = regioni[regioni["DEN_REG"].str.strip().str.lower() == "campania"]
        have_regions = True
    except Exception as err:
        print(f"[plot] ISTAT region shapefile not available ({err}); "
              f"choropleth maps will show terrain without region tints.")
        regioni, campania, have_regions = None, None, False

    xmin, ymin, xmax, ymax = boundary_3857.total_bounds
    dx, dy = xmax - xmin, ymax - ymin
    xmin -= PAD_FRAC * dx
    xmax += PAD_FRAC * dx
    ymin -= PAD_FRAC * dy
    ymax += PAD_FRAC * dy

    lat_mid = gp.GeoSeries([province_poly.centroid], crs=CRS_PLOT).to_crs("EPSG:4326").iloc[0].y

    _PROVINCE_CTX = {
        "boundary_3857": boundary_3857,
        "province_gdf": province_gdf,
        "regioni": regioni,
        "campania": campania,
        "have_regions": have_regions,
        "xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax,
        "lat_mid": lat_mid,
    }
    return _PROVINCE_CTX


def plot_four_magnitude_metric_maps(clean_df, policy, metric_col, title, units,
                                    out_path, cmap="OrRd", vlimits=None):
    df_policy = clean_df.loc[clean_df["POLICY"] == policy].copy()
    df_policy["muni_key"] = df_policy["municipality"].map(norm_name)
    if vlimits is not None:
        # Shared scale (computed across all plotted policies) so maps of the
        # same metric are directly comparable between policies.
        vmin, vmax = vlimits
    else:
        vals = df_policy[metric_col].to_numpy(float) if metric_col in df_policy.columns else np.array([])
        vmin, vmax = _nice_vmin_vmax(vals)

    if ADD_TERRAIN_TO_CHOROPLETH_MAPS:
        ctx = _get_province_context()
        xmin, xmax, ymin, ymax = ctx["xmin"], ctx["xmax"], ctx["ymin"], ctx["ymax"]
        g_base = ctx["boundary_3857"][["muni_key", "geometry"]].copy()
    else:
        g_base = boundary_Avellino[["muni_key", "geometry"]].copy()
        xmin, ymin, xmax, ymax = g_base.total_bounds

    # Size the figure/margins from the true data aspect ratio (as
    # plot_mean_pga_sez_and_assets_terrain.py does with its fixed
    # figsize=(13.5, 6.2)), instead of a fixed figsize unrelated to the
    # province's actual shape -- otherwise equal-aspect panels end up
    # letterboxed inside their subplot slot, showing up as an oversized gap
    # between the two panels.
    n_panels = len(MAGNITUDES)
    panel_aspect = (ymax - ymin) / (xmax - xmin)
    panel_w_in = 5.6
    panel_h_in = panel_w_in * panel_aspect
    side_margin_in = 0.15
    top_margin_in = 0.45
    bottom_margin_in = 1.55   # room for the horizontal colorbar + label + legend
    wspace_frac = 0.035       # same panel gap as plot_mean_pga_sez_and_assets_terrain.py

    fig_w = panel_w_in * n_panels + side_margin_in * 2
    fig_h = panel_h_in + top_margin_in + bottom_margin_in

    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, fig_h))
    if n_panels == 1:
        axes = [axes]

    for ax, m in zip(axes, MAGNITUDES):
        ax.set_aspect("equal")

        if ADD_TERRAIN_TO_CHOROPLETH_MAPS:
            # Region tints first -- terrain shows through them outside the
            # province, exactly like the overview asset map.
            if ctx["have_regions"]:
                ctx["regioni"].plot(ax=ax, facecolor=COL_ITALY_FILL, alpha=COL_ITALY_ALPHA,
                                    edgecolor="black", linewidth=0.2, zorder=0.6)
                ctx["campania"].plot(ax=ax, facecolor=COL_CAMPANIA_FILL, alpha=COL_CAMPANIA_ALPHA,
                                     edgecolor="black", linewidth=0.7, zorder=0.8)

        df_m = df_policy.loc[df_policy["magnitude"] == m, ["muni_key", metric_col]].copy()
        g_plot = g_base.merge(df_m, on="muni_key", how="left")
        # The opaque choropleth fill plays the same role as the flat province
        # fill in plot_avellino_assets_map_with_terrain.py: it masks the
        # terrain UNDERNEATH it, so terrain is only visible outside the
        # municipal polygons.
        g_plot.plot(
            column=metric_col, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
            edgecolor=COL_MUNI_EDGE, linewidth=0.3, zorder=1,
            missing_kwds={"color": "lightgray", "hatch": "///",
                          "edgecolor": "black", "label": "No data", "zorder": 1},
        )

        if ADD_TERRAIN_TO_CHOROPLETH_MAPS:
            # Soft "lift" + crisp outline of the province boundary.
            ctx["province_gdf"].boundary.plot(ax=ax, color="black", linewidth=4, alpha=0.15, zorder=2)
            ctx["province_gdf"].boundary.plot(ax=ax, color=COL_PROVINCE_EDGE, linewidth=1.2, zorder=4)

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.autoscale(False)

        if ADD_TERRAIN_TO_CHOROPLETH_MAPS:
            draw_terrain_background(ax, xmin, xmax, ymin, ymax)
            add_matlab_style_scalebar(ax, xmin, xmax, ymin, ymax, ctx["lat_mid"])
            add_north_arrow(ax)
            # Re-assert extent: contextily/geopandas can silently rescale it.
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)

        # ax.set_title(f"M{m}", fontsize=12)
        ax.set_axis_off()

    norm = mlb.colors.Normalize(vmin=vmin, vmax=vmax)
    sm = mlb.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="horizontal",
                        fraction=0.05, pad=0.08, shrink=0.82)
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    cbar.formatter = formatter
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=10)
    cbar.ax.xaxis.get_offset_text().set_size(10)
    cbar.set_label(f"{title} [{units}]", fontsize=11, labelpad=12)

    missing_patch = Patch(facecolor="lightgray", edgecolor="black", hatch="///", label="No data")
    legend_kwargs = dict(LEGEND_STYLE)
    legend_kwargs.pop("title", None)
    legend_kwargs.pop("title_fontsize", None)
    axes[0].legend(handles=[missing_patch], loc="upper left", **legend_kwargs)

    fig.subplots_adjust(
        left=side_margin_in / fig_w,
        right=1.0 - side_margin_in / fig_w,
        top=1.0 - top_margin_in / fig_h,
        bottom=bottom_margin_in / fig_h,
        wspace=wspace_frac,
    )
    fig.savefig(out_path, dpi=MAP_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_clean_six_metric_maps(clean_df, policies):
    if not PLOT_SIX_METRIC_MAPS:
        return

    # ONE colour scale per metric, shared by every plotted policy (and both
    # magnitudes): limits are the min/max of that metric over ALL rows of the
    # policies being plotted, so identical colours mean identical values
    # across the whole map series.  With the 'no worse than baseline'
    # enforcement the max is in practice set by the baseline (policy 0) and
    # the min by the 100% policy, so the shared scale spans the full range.
    df_plot = clean_df.loc[clean_df["POLICY"].isin(list(policies))]
    shared_vlimits = {}
    for key, (col, _t, _u) in {**TOTAL_METRIC_COLUMNS, **MEAN_METRIC_COLUMNS}.items():
        if col in df_plot.columns:
            shared_vlimits[col] = _nice_vmin_vmax(df_plot[col].to_numpy(float))
        else:
            shared_vlimits[col] = _nice_vmin_vmax(np.array([]))

    for policy in policies:
        df_policy = clean_df.loc[clean_df["POLICY"] == policy]
        if df_policy.empty:
            print(f"[plot] Policy {policy} not found; skipping.")
            continue
        policy_dir = SIX_METRIC_MAP_DIR / f"policy_{policy}"
        policy_dir.mkdir(parents=True, exist_ok=True)

        for key, (col, title, units) in TOTAL_METRIC_COLUMNS.items():
            plot_four_magnitude_metric_maps(clean_df, policy, col, title, units,
                                            policy_dir / f"total_{key}_policy_{policy}.png", cmap="OrRd",
                                            vlimits=shared_vlimits[col])
        for key, (col, title, units) in MEAN_METRIC_COLUMNS.items():
            plot_four_magnitude_metric_maps(clean_df, policy, col, title, units,
                                            policy_dir / f"mean_{key}_policy_{policy}.png", cmap="PuBu",
                                            vlimits=shared_vlimits[col])
        print(f"Saved 12 clean six-metric maps for policy {policy}: {policy_dir}")


# =============================================================================
# 13. RUN ALL POLICIES AND SAVE FINAL OUTPUTS
# =============================================================================

if __name__ == "__main__":

    def _run_policy_set(policies, collect_sez=False):
        results, sez_all = [], []
        for policy in tqdm(policies, desc="Policies", unit="policy"):
            df_policy, sez_records = calculate_policy(policy)
            results.append(df_policy)
            if collect_sez:
                sez_all.extend(sez_records)
        return results, sez_all

    print("\n====================================================")
    print(f"Running one-at-a-time policies with {N_UPGRADE_REALISATIONS} "
          f"upgrade-selection realisations")
    print(f"({N_GMF} GMF realisations x {N_RT_REALISATIONS} RT realisations, "
          f"shared across realisations)...")
    print("====================================================\n")

    _orig_plot_bridge_maps = PLOT_BRIDGE_NETWORK_MAPS
    clean_realisation_blocks = []
    access_bh_realisation_blocks = []
    all_sez_records = []
    df_oat = None            # realisation-0 OAT frame (original outputs)
    df_access_bh_0 = None    # realisation-0 (bridge x hospital) access table
    _shared_res_baseline = None

    for k in range(N_UPGRADE_REALISATIONS):
        # Offset applied ONLY to the bridge/school/hospital selection seeds;
        # k = 0 reproduces the original single-realisation run exactly.
        UPGRADE_SELECTION_SEED_OFFSET = 100000 * k
        # The per-level asset-state and distance caches are keyed by level
        # only, so they must be cleared whenever the selection seeds change.
        reset_level_state_caches()
        # Bridge-network disruption maps depend on the selection, so plot
        # them only for the reference realisation to avoid overwriting.
        PLOT_BRIDGE_NETWORK_MAPS = _orig_plot_bridge_maps and (k == 0)

        print(f"\n--- Upgrade realisation {k + 1}/{N_UPGRADE_REALISATIONS} "
              f"(selection seed offset {UPGRADE_SELECTION_SEED_OFFSET}) ---")

        if k == 0:
            blocks, all_sez_records = _run_policy_set(POLICY_LIST, collect_sez=True)
            df_oat_k = pd.concat(blocks, ignore_index=True)
            df_oat = df_oat_k.drop(columns=["muni_key"], errors="ignore")
            # Baseline + residential-only OAT policies contain no random
            # upgrade selection (residential upgrades are proportional), so
            # they are identical in every realisation and are reused.
            _shared_res_baseline = df_oat.loc[
                df_oat["POLICY"].isin([0] + OAT_RES_POLICIES)].copy()
        else:
            blocks, _ = _run_policy_set(
                OAT_BRIDGE_POLICIES + OAT_SCHOOL_POLICIES + OAT_HOSPITAL_POLICIES)
            df_oat_k = pd.concat(
                [_shared_res_baseline]
                + [b.drop(columns=["muni_key"], errors="ignore") for b in blocks],
                ignore_index=True)

        clean_k = build_clean_six_metric_municipality_file(
            df_oat_k.drop(columns=["muni_key"], errors="ignore"))
        clean_k.insert(0, "upgrade_realisation", k)
        clean_realisation_blocks.append(clean_k)

        # Exact (bridge x hospital) accessibility cross-table for this
        # realisation.  All 21 distance matrices per magnitude are already in
        # the cache from the OAT bridge policies, so this is dominated by the
        # 441 vectorised 2SFCA evaluations per magnitude.
        print("Building the (bridge x hospital) accessibility cross-table...")
        df_access_bh_k = build_accessibility_bh_table()
        if k == 0:
            df_access_bh_0 = df_access_bh_k.copy()
        df_access_bh_k.insert(0, "upgrade_realisation", k)
        access_bh_realisation_blocks.append(df_access_bh_k)

    UPGRADE_SELECTION_SEED_OFFSET = 0
    PLOT_BRIDGE_NETWORK_MAPS = _orig_plot_bridge_maps

    df_clean_oat_realisations = pd.concat(clean_realisation_blocks, ignore_index=True)
    df_clean_oat_realisations.to_csv(OUT_CLEAN_OAT_REALISATIONS_CSV, index=False)
    print(f"\nSaved per-realisation OAT clean six-metric CSV "
          f"({N_UPGRADE_REALISATIONS} realisations x {len(POLICY_LIST)} policies): "
          f"{OUT_CLEAN_OAT_REALISATIONS_CSV}")

    df_access_bh_realisations = pd.concat(access_bh_realisation_blocks,
                                          ignore_index=True)
    df_access_bh_realisations.to_csv(OUT_ACCESS_BH_REALISATIONS_CSV, index=False)
    print(f"Saved per-realisation (bridge x hospital) accessibility CSV: "
          f"{OUT_ACCESS_BH_REALISATIONS_CSV}")

    # -------------------------------------------------------------------------
    # Everything below reproduces the ORIGINAL single-realisation outputs from
    # the reference realisation (k = 0), unchanged.
    # -------------------------------------------------------------------------

    # Raw 81-policy OAT results, kept for reference/debugging.
    df_oat.to_csv(OUT_MUNI_OAT_CSV, index=False)
    print(f"\nSaved raw OAT municipality CSV: {OUT_MUNI_OAT_CSV}")

    if all_sez_records:
        pd.DataFrame(all_sez_records).to_csv(OUT_SEZ_CSV, index=False)
        print(f"Saved SEZ-level residential CSV: {OUT_SEZ_CSV}")

    # -------------------------------------------------------------------------
    # RECONSTRUCT THE FULL 194481-POLICY (21^4) GRID from the OAT results plus
    # the (bridge x hospital) accessibility cross-table.  The province CSV
    # covers ALL policies (2 rows each); the clean six-metric file (and maps)
    # cover PLOT_SIX_METRIC_POLICIES; the full ~46M-row municipality CSV is
    # only streamed if WRITE_FULL_GRID_MUNI_CSV is enabled.
    # -------------------------------------------------------------------------
    if BUILD_FULL_GRID_FROM_OAT and set(OAT_ALL_POLICIES).issubset(set(POLICY_LIST)):
        print(f"\nReconstructing the full {N_GRID_POLICIES}-policy (21^4) grid "
              "from the OAT results + accessibility cross-table...")

        extensive_cols = detect_extensive_columns(df_oat)
        clean_blocks = []
        prov_blocks = []
        plot_policy_set = set(PLOT_SIX_METRIC_POLICIES)

        first = True
        for policy, block in tqdm(
                iter_full_grid_muni_from_oat(df_oat, df_access_bh_0),
                total=N_GRID_POLICIES, desc="Grid policies", unit="policy"):
            if WRITE_FULL_GRID_MUNI_CSV:
                block.to_csv(OUT_MUNI_CSV, mode="w" if first else "a",
                             header=first, index=False)
                first = False
            if policy in plot_policy_set:
                clean_blocks.append(build_clean_six_metric_municipality_file(block))
            prov_blocks.append(province_aggregate(block, extensive_cols))

        if WRITE_FULL_GRID_MUNI_CSV:
            print(f"Saved municipality CSV (full grid): {OUT_MUNI_CSV}")
        else:
            print("[INFO] Full-grid municipality CSV skipped "
                  "(WRITE_FULL_GRID_MUNI_CSV = False).")

        df_clean_six_muni = pd.concat(clean_blocks, ignore_index=True)
        df_impact_province_all = pd.concat(prov_blocks, ignore_index=True)
    else:
        # Fall back to the plain behaviour: outputs contain only the policies
        # that were actually run.
        df_oat.to_csv(OUT_MUNI_CSV, index=False)
        print(f"Saved municipality CSV: {OUT_MUNI_CSV}")
        df_clean_six_muni = build_clean_six_metric_municipality_file(df_oat)
        df_impact_province_all = province_aggregate(
            df_oat, detect_extensive_columns(df_oat))

    df_clean_six_muni.to_csv(OUT_CLEAN_SIX_MUNI_CSV, index=False)
    print(f"Saved clean six-metric municipality CSV: {OUT_CLEAN_SIX_MUNI_CSV}")

    plot_clean_six_metric_maps(df_clean_six_muni, PLOT_SIX_METRIC_POLICIES)

    # -------------------------------------------------------------------------
    # PROVINCE-LEVEL SUMMARY (unchanged aggregation rules; the groupby was
    # applied per policy block above, which is equivalent because groups never
    # span policies)
    # -------------------------------------------------------------------------
    df_impact_province_all["avg_recovery_time_per_building_mean"] = (
        df_impact_province_all["building_recovery_days_total_mean"]
        / df_impact_province_all["tot_blg"].replace(0, np.nan)
    )
    df_impact_province_all["avg_recovery_time_per_dwelling_mean"] = (
        df_impact_province_all["dwelling_recovery_days_total_mean"]
        / df_impact_province_all["tot_du"].replace(0, np.nan)
    )
    df_impact_province_all["avg_recovery_time_per_person_mean"] = (
        df_impact_province_all["person_recovery_days_total_mean"]
        / df_impact_province_all["tot_pop"].replace(0, np.nan)
    )

    df_impact_province_all.to_csv(OUT_PROV_CSV, index=False)
    print(f"Saved province CSV: {OUT_PROV_CSV}")

    print("Done.")
