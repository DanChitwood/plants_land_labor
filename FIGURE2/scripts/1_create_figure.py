import os
import unicodedata
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.font_manager import FontProperties
from shapely.geometry import LineString, MultiLineString

# ---------------------------------------------------------------------
# 1. Paths & Layout Controls (relative to ./scripts/)
# ---------------------------------------------------------------------
DATA_DIR = os.path.join("..", "data")
INPUT_DIR = os.path.join("..", "outputs", "modified_data")
DATASETS_DIR = os.path.join("..", "outputs", "datasets")
FIGURE_DIR = os.path.join("..", "outputs", "figures")

os.makedirs(FIGURE_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------------------
def standardize_name(name):
    if pd.isna(name):
        return name
    s = str(name).upper().strip()
    s = unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode("utf-8")
    return s.replace(".", "")


def union_geometries(gdf_in):
    if gdf_in.empty:
        return None
    if hasattr(gdf_in.geometry, "union_all"):
        return gdf_in.geometry.union_all()
    return gdf_in.geometry.unary_union


def extract_ca_pacific_coast_5070(gdf_counties):
    """
    Extracts California's Pacific coastline from county geometries,
    excluding borders shared with neighboring states (OR, NV, AZ) and the
    modern southern border with Mexico.
    """
    gdf_4326 = gdf_counties.to_crs("EPSG:4326")
    ca_rows = gdf_4326[gdf_4326["state_name"] == "CALIFORNIA"]
    if ca_rows.empty:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:5070")

    ca_poly = ca_rows.assign(_ca=1).dissolve(by="_ca").geometry.iloc[0]

    neighbor_states = ["OREGON", "NEVADA", "ARIZONA"]
    neighbors_gdf = gdf_4326[gdf_4326["state_name"].isin(neighbor_states)]

    exterior_only = ca_poly.boundary
    if not neighbors_gdf.empty:
        neighbors_union = union_geometries(neighbors_gdf)
        if neighbors_union is not None and not neighbors_union.is_empty:
            inland_shared = exterior_only.intersection(neighbors_union.buffer(0.002))
            exterior_only = exterior_only.difference(inland_shared.buffer(0.003))

    def is_pacific_coast_point(lon, lat):
        if lat < 32.95 and lon > -117.08:
            return False
        if lat >= 41.995:
            return False
        if lon >= -119.995 and lat >= 38.99:
            return False
        if lon >= -114.65:
            return False
        return True

    lines = []
    if not exterior_only.is_empty:
        geoms = (
            list(exterior_only.geoms)
            if exterior_only.geom_type in ("MultiLineString", "GeometryCollection")
            else [exterior_only]
        )
        for g in geoms:
            if g.geom_type == "LineString":
                current_seg = []
                for lon, lat in g.coords:
                    if is_pacific_coast_point(lon, lat):
                        current_seg.append((lon, lat))
                    else:
                        if len(current_seg) >= 2:
                            lines.append(LineString(current_seg))
                        current_seg = []
                if len(current_seg) >= 2:
                    lines.append(LineString(current_seg))

    if not lines:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:5070")

    return gpd.GeoDataFrame(
        {"name": ["CA Pacific Coast"]},
        geometry=[MultiLineString(lines)],
        crs="EPSG:4326",
    ).to_crs("EPSG:5070")


# ---------------------------------------------------------------------
# 3. Load Data & Geometries
# ---------------------------------------------------------------------
print("Loading data...")
candidate_master_paths = [
    os.path.join(DATASETS_DIR, "nass_census_merge.csv"),
    os.path.join(INPUT_DIR, "Unified_NASS_Census_Master.csv"),
    os.path.join(INPUT_DIR, "nass_census_merge.csv"),
    os.path.join(DATA_DIR, "nass_census_merge.csv"),
]
master_csv_path = next((p for p in candidate_master_paths if os.path.exists(p)), candidate_master_paths[0])
print(f"Using master CSV: {master_csv_path}")

df = pd.read_csv(master_csv_path, low_memory=False)
if "state_name" in df.columns:
    df["state_name"] = df["state_name"].apply(standardize_name)
if "county_name" in df.columns:
    df["county_name"] = df["county_name"].apply(standardize_name)

shapefile_path = os.path.join(DATA_DIR, "cb_2018_us_county_500k", "cb_2018_us_county_500k.shp")
gdf = gpd.read_file(shapefile_path)

territories = ["60", "66", "69", "72", "78"]
gdf = gdf[~gdf["STATEFP"].isin(territories)].copy()

fips_to_state = {
    "01": "ALABAMA", "02": "ALASKA", "04": "ARIZONA", "05": "ARKANSAS", "06": "CALIFORNIA", "08": "COLORADO",
    "09": "CONNECTICUT", "10": "DELAWARE", "11": "DISTRICT OF COLUMBIA", "12": "FLORIDA",
    "13": "GEORGIA", "15": "HAWAII", "16": "IDAHO", "17": "ILLINOIS", "18": "INDIANA", "19": "IOWA",
    "20": "KANSAS", "21": "KENTUCKY", "22": "LOUISIANA", "23": "MAINE", "24": "MARYLAND",
    "25": "MASSACHUSETTS", "26": "MICHIGAN", "27": "MINNESOTA", "28": "MISSISSIPPI",
    "29": "MISSOURI", "30": "MONTANA", "31": "NEBRASKA", "32": "NEVADA", "33": "NEW HAMPSHIRE",
    "34": "NEW JERSEY", "35": "NEW MEXICO", "36": "NEW YORK", "37": "NORTH CAROLINA",
    "38": "NORTH DAKOTA", "39": "OHIO", "40": "OKLAHOMA", "41": "OREGON", "42": "PENNSYLVANIA",
    "44": "RHODE ISLAND", "45": "SOUTH CAROLINA", "46": "SOUTH DAKOTA", "47": "TENNESSEE",
    "48": "TEXAS", "49": "UTAH", "50": "VERMONT", "51": "VIRGINIA", "53": "WASHINGTON",
    "54": "WEST VIRGINIA", "55": "WISCONSIN", "56": "WYOMING",
}
gdf["state_name"] = gdf["STATEFP"].map(fips_to_state).apply(standardize_name)
gdf["county_name"] = gdf["NAME"].apply(standardize_name)

map_df = gdf.merge(df, on=["state_name", "county_name"], how="left")
map_conus = map_df[~map_df["STATEFP"].isin(["02", "15"])].to_crs("EPSG:5070")


# ---------------------------------------------------------------------
# 4. Overlay Geometries
# ---------------------------------------------------------------------
boundary_csv_path = os.path.join(DATA_DIR, "mexico_1821_northern_boundary_rough.csv")
b_df = pd.read_csv(boundary_csv_path).sort_values("order")
line_1821_4326 = LineString(zip(b_df["longitude"], b_df["latitude"]))
mexico_1821_gdf = gpd.GeoDataFrame(
    {"name": ["1821 Northern Boundary"]},
    geometry=[line_1821_4326],
    crs="EPSG:4326",
).to_crs("EPSG:5070")

ca_pacific_gdf = extract_ca_pacific_coast_5070(map_conus)

confederate_states_11 = [
    "ALABAMA", "ARKANSAS", "FLORIDA", "GEORGIA", "LOUISIANA", "MISSISSIPPI",
    "NORTH CAROLINA", "SOUTH CAROLINA", "TENNESSEE", "TEXAS", "VIRGINIA",
]
confederacy_rows = map_conus[map_conus["state_name"].isin(confederate_states_11)]
confederacy_outer_gdf = (
    confederacy_rows.assign(_dissolve_key=1).dissolve(by="_dissolve_key")
    if not confederacy_rows.empty
    else gpd.GeoDataFrame(geometry=[], crs="EPSG:5070")
)

aiannh_path = os.path.join(DATA_DIR, "cb_2018_us_aiannh_500k", "cb_2018_us_aiannh_500k.shp")
aiannh_gdf = gpd.read_file(aiannh_path)
aiannh_4326 = aiannh_gdf.to_crs("EPSG:4326")
minx, miny, maxx, maxy = map_conus.to_crs("EPSG:4326").total_bounds
all_tribes_conus_gdf = aiannh_4326.cx[minx:maxx, miny:maxy].to_crs("EPSG:5070")


# ---------------------------------------------------------------------
# 5. Compute Symmetric Color Scale & Colormap
# ---------------------------------------------------------------------
target_demographics = [
    "WHITE",
    "BLACK OR AFRICAN AMERICAN",
    "AMERICAN INDIAN OR ALASKA NATIVE",
    "ASIAN",
    "NATIVE HAWAIIAN",
    "PACIFIC ISLANDER, (EXCL NATIVE HAWAIIAN)",
    "HISPANIC",
    "MULTI-RACE",
    "MALE",
    "FEMALE",
]

global_vmin = 0.0
global_vmax = 0.0
computed_gaps = []

for demo in target_demographics:
    land_col = f"{demo} (% of Total Acres)"
    pop_col = f"{demo} (% of Pop)"
    if land_col in map_conus.columns and pop_col in map_conus.columns:
        gap_col = f"{demo}_Rep_Gap"
        map_conus[gap_col] = pd.to_numeric(map_conus[land_col], errors="coerce") - pd.to_numeric(
            map_conus[pop_col], errors="coerce"
        )
        computed_gaps.append(gap_col)
        demo_min = map_conus[gap_col].min()
        demo_max = map_conus[gap_col].max()
        if not pd.isna(demo_min) and demo_min < global_vmin:
            global_vmin = demo_min
        if not pd.isna(demo_max) and demo_max > global_vmax:
            global_vmax = demo_max

if not computed_gaps:
    print(
        "WARNING: No '(% of Pop)' columns found in merged CSV. "
        "Panels will fall back to county outlines so the map is not blank."
    )

max_abs = max(abs(global_vmin), abs(global_vmax))
if pd.isna(max_abs) or max_abs <= 0:
    max_abs = 0.001

div_norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
rep_cmap = mcolors.LinearSegmentedColormap.from_list(
    "rep_gap_div",
    [
        (0.0, "#FF6800"),
        (0.5, "#FFFFFF"),
        (1.0, "#00538A"),
    ],
)


# ---------------------------------------------------------------------
# 6. Multi-Panel Figure Builder (English & Espanol)
# ---------------------------------------------------------------------
panel_labels = ["A", "B", "C", "D", "E", "F"]

panel_specs_en = [
    ("Hispanic", "HISPANIC"),
    ("Black or African American", "BLACK OR AFRICAN AMERICAN"),
    ("American Indian or Alaska Native", "AMERICAN INDIAN OR ALASKA NATIVE"),
    ("Female", "FEMALE"),
    ("White", "WHITE"),
    ("Male", "MALE"),
]

panel_specs_es = [
    ("Hispano", "HISPANIC"),
    ("Negro o afroamericano", "BLACK OR AFRICAN AMERICAN"),
    ("Indígena o nativo de Alaska", "AMERICAN INDIAN OR ALASKA NATIVE"),
    ("Mujer", "FEMALE"),
    ("Blanco", "WHITE"),
    ("Hombre", "MALE"),
]

panel_font = FontProperties(family=["Arial", "DejaVu Sans", "Helvetica"], weight="bold", size=14)
title_font = FontProperties(family=["Arial", "DejaVu Sans", "Helvetica"], weight="bold", size=11)


def plot_panel_a_lines(ax):
    mexico_1821_gdf.plot(ax=ax, color="black", linestyle="-", linewidth=1.5, zorder=4)
    if not ca_pacific_gdf.empty:
        ca_pacific_gdf.plot(ax=ax, color="black", linestyle="-", linewidth=1.5, zorder=4)


def plot_panel_b_lines(ax):
    if not confederacy_outer_gdf.empty:
        confederacy_outer_gdf.boundary.plot(ax=ax, color="black", linestyle="-", linewidth=1.5, zorder=4)


def plot_panel_c_lines(ax):
    if not all_tribes_conus_gdf.empty:
        all_tribes_conus_gdf.boundary.plot(
            ax=ax, color="#222222", linestyle="-", linewidth=0.45, alpha=0.85, zorder=4
        )


def save_figure2(panel_specs, legend_label, missing_label, output_path):
    fig = plt.figure(figsize=(8.5, 10.2), dpi=300)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        nrows=3, ncols=2,
        left=0.01, right=0.99, top=0.96, bottom=0.11,
        wspace=0.04, hspace=0.16,
    )

    for idx, ((title_text, demo_key), label_letter) in enumerate(zip(panel_specs, panel_labels)):
        row, col = divmod(idx, 2)
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor("white")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.text(0.0, 1.01, label_letter, transform=ax.transAxes, ha="left", va="bottom", fontproperties=panel_font, color="#111111")
        ax.text(0.5, 1.01, title_text, transform=ax.transAxes, ha="center", va="bottom", fontproperties=title_font, color="#111111")

        gap_col = f"{demo_key}_Rep_Gap"
        if gap_col not in map_conus.columns or map_conus[gap_col].notna().sum() == 0:
            map_conus.plot(color="#e6e6e6", linewidth=0.1, edgecolor="#ffffff", ax=ax, zorder=1)
            ax.text(
                0.5, 0.5, f"{missing_label}:\n{title_text}",
                transform=ax.transAxes, ha="center", va="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="none"),
                zorder=5,
            )
        else:
            map_conus.plot(
                column=gap_col,
                cmap=rep_cmap,
                norm=div_norm,
                linewidth=0.0,
                edgecolor="none",
                missing_kwds={"color": "#b8b8b8"},
                ax=ax,
                zorder=2,
            )

        if demo_key == "HISPANIC":
            plot_panel_a_lines(ax)
        elif demo_key == "BLACK OR AFRICAN AMERICAN":
            plot_panel_b_lines(ax)
        elif demo_key == "AMERICAN INDIAN OR ALASKA NATIVE":
            plot_panel_c_lines(ax)
        elif demo_key == "WHITE":
            plot_panel_a_lines(ax)
            plot_panel_b_lines(ax)
            plot_panel_c_lines(ax)

    cbar_ax = fig.add_axes([0.14, 0.048, 0.72, 0.016])
    sm = cm.ScalarMappable(norm=div_norm, cmap=rep_cmap)
    sm.set_array([])

    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label(legend_label, fontsize=10, labelpad=5, color="#111111")

    plt.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved figure to {output_path}")


english_path = os.path.join(FIGURE_DIR, "FIGURE2_ENGLISH.png")
espanol_path = os.path.join(FIGURE_DIR, "FIGURE2_ESPANOL.png")

save_figure2(
    panel_specs=panel_specs_en,
    legend_label="Representation Gap (% Land ownership - % Population)",
    missing_label="Missing data",
    output_path=english_path,
)

save_figure2(
    panel_specs=panel_specs_es,
    legend_label="Brecha de representación (% de propiedad de la tierra − % de población)",
    missing_label="Sin datos",
    output_path=espanol_path,
)

