import os
import re
import unicodedata
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

try:
    import geopandas as gpd
    from shapely.geometry import MultiPolygon
    HAS_GPD = True
except ImportError:
    HAS_GPD = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ---------------------------------------------------------------------
# 1. Paths & Layout Controls (relative to ./scripts/)
# ---------------------------------------------------------------------
INPUT_CSV = os.path.join("..", "outputs", "datasets", "maize_df.csv")
MAIZE_ALL_CSV = os.path.join("..", "data", "BaseMaicesNativos_maize.csv")
TEOCINTLE_CSV = os.path.join("..", "outputs", "datasets", "teocintle_df.csv")
FIGURES_DIR = os.path.join("..", "outputs", "figures")
CACHE_GEOJSON = os.path.join("..", "data", "mexico_states.geojson")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(os.path.dirname(CACHE_GEOJSON), exist_ok=True)

# Glyph / pie / scatter controls
COORD_BIN_DEG = 1.0                 # Binning grid in degrees lat/lon
PIE_RADIUS_DEG = COORD_BIN_DEG * 0.5  # Half-cell radius (size-independent pies)
GLYPH_ALPHA = 1.0                   # Solid/opaque fills for pies
PIE_OUTLINE_LW = 0.45               # Thin black outer outline around each pie
PIE_SEGMENTS = 36                   # Smoothness of pie wedges

SCATTER_SIZE = 2.2                  # Panel F scatter point size (pt^2)
SCATTER_ALPHA = 0.7                 # Panel F maize scatter alpha
TEOSINTE_SCATTER_COLOR = "orange"   # Panel F teosinte scatter color

# Legend typography
PANEL_LEGEND_FONTSIZE = 10
PANEL_LEGEND_TITLE_FONTSIZE = 10

# Map & page colors
PAGE_BG = "#ffffff"
PANEL_BG = "#ffffff"
STATE_FILL_COLOR = "#e6e6e6"
STATE_BORDER_COLOR = "#ffffff"
OUTLINE_COLOR = "#000000"
GRAY_OTHER = "#d9d9d9"

PALETTE_11 = [
    "#8dd3c7",
    "#ffffb3",
    "#bebada",
    "#fb8072",
    "#80b1d3",
    "#fdb462",
    "#b3de69",
    "#fccde5",
    "#d9d9d9",
    "#bc80bd",
    "#ccebc5",
]
NON_OTHER_COLORS = [c for c in PALETTE_11 if c.lower() != GRAY_OTHER]

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Helvetica"]


# ---------------------------------------------------------------------
# 2. Load data & projection
# ---------------------------------------------------------------------
LON0, LAT0 = -102.0, 23.0
R_EARTH = 6_371_000.0

def lonlat_to_xy(lon, lat):
    lon_r = np.radians(lon)
    lat_r = np.radians(lat)
    lon0_r = np.radians(LON0)
    lat0_r = np.radians(LAT0)
    x = R_EARTH * (lon_r - lon0_r) * np.cos(lat0_r)
    y = R_EARTH * (lat_r - lat0_r)
    return x, y

def deg_radius_to_meters(radius_deg):
    return R_EARTH * np.radians(radius_deg) * np.cos(np.radians(LAT0))

PIE_RADIUS_M = deg_radius_to_meters(PIE_RADIUS_DEG)

def assign_coord_bins(df, bin_deg=COORD_BIN_DEG):
    out = df.copy()
    if bin_deg and bin_deg > 0:
        out["lon_bin"] = (np.floor(out["Longitud"] / bin_deg) + 0.5) * bin_deg
        out["lat_bin"] = (np.floor(out["Latitud"] / bin_deg) + 0.5) * bin_deg
    else:
        out["lon_bin"] = out["Longitud"]
        out["lat_bin"] = out["Latitud"]
    out["bin_x"], out["bin_y"] = lonlat_to_xy(
        out["lon_bin"].values, out["lat_bin"].values
    )
    return out

def load_valid_coords(csv_path, apply_bins=True):
    d = pd.read_csv(csv_path, low_memory=False)
    lon_raw = d["Longitud"].astype(str).str.strip()
    lat_raw = d["Latitud"].astype(str).str.strip()
    d = d[
        ~lon_raw.isin(["", "NA", "NaN", "nan", "None", "null"])
        & ~lat_raw.isin(["", "NA", "NaN", "nan", "None", "null"])
    ].copy()
    d["Longitud"] = pd.to_numeric(d["Longitud"], errors="coerce")
    d["Latitud"] = pd.to_numeric(d["Latitud"], errors="coerce")
    valid = d.dropna(subset=["Longitud", "Latitud"]).copy()
    valid = valid[
        valid["Longitud"].between(-118.5, -86.0)
        & valid["Latitud"].between(14.0, 33.5)
    ].copy()
    valid["x"], valid["y"] = lonlat_to_xy(
        valid["Longitud"].values, valid["Latitud"].values
    )
    if apply_bins:
        valid = assign_coord_bins(valid, COORD_BIN_DEG)
    return valid

base_valid = load_valid_coords(INPUT_CSV, apply_bins=True)
teo_valid = load_valid_coords(TEOCINTLE_CSV, apply_bins=True) if os.path.exists(TEOCINTLE_CSV) else pd.DataFrame()
maize_all_valid = load_valid_coords(MAIZE_ALL_CSV, apply_bins=False) if os.path.exists(MAIZE_ALL_CSV) else base_valid
teo_all_valid = load_valid_coords(TEOCINTLE_CSV, apply_bins=False) if os.path.exists(TEOCINTLE_CSV) else pd.DataFrame()

# Trim excess Pacific ocean whitespace on the left while keeping Baja California inside the frame
xmin_data, xmax_data = lonlat_to_xy([-117.6, -86.4], [23.0, 23.0])[0]
ymin_data, ymax_data = lonlat_to_xy([-102.0, -102.0], [14.3, 33.0])[1]
xmin, xmax = xmin_data - 15_000.0, xmax_data + 35_000.0
ymin, ymax = ymin_data - 25_000.0, ymax_data + 25_000.0


# ---------------------------------------------------------------------
# 3. Load unwarped Mexico state polygons & borders (cached GeoJSON)
# ---------------------------------------------------------------------
GEOJSON_URLS = [
    "https://raw.githubusercontent.com/angelnmara/geojson/master/mexicoHigh.json",
    "https://raw.githubusercontent.com/staco/geojson-mexico-states/master/states.json",
]

def load_state_geometries():
    if not HAS_GPD:
        return [], []
    if not os.path.exists(CACHE_GEOJSON):
        for url in GEOJSON_URLS:
            try:
                urllib.request.urlretrieve(url, CACHE_GEOJSON)
                break
            except Exception:
                continue
    if not os.path.exists(CACHE_GEOJSON):
        return [], []
    try:
        gdf = gpd.read_file(CACHE_GEOJSON)
        gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")
    except Exception:
        return [], []

    polys_xy = []
    border_segments = []
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for poly in polys:
            ext_coords = np.array(poly.exterior.coords)
            if len(ext_coords) >= 3:
                ex, ey = lonlat_to_xy(ext_coords[:, 0], ext_coords[:, 1])
                polys_xy.append(np.column_stack([ex, ey]))
                border_segments.append(np.column_stack([ex, ey]))
            for ring in poly.interiors:
                coords = np.array(ring.coords)
                if len(coords) >= 2:
                    sx, sy = lonlat_to_xy(coords[:, 0], coords[:, 1])
                    border_segments.append(np.column_stack([sx, sy]))
    return polys_xy, border_segments

state_polys, state_segments = load_state_geometries()


# ---------------------------------------------------------------------
# 4. Text normalization & token helpers
# ---------------------------------------------------------------------
def strip_accents_lower(text):
    if pd.isna(text):
        return ""
    s = unicodedata.normalize("NFKD", str(text).lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s

def tokenize_clean(text):
    s = strip_accents_lower(text)
    s = re.sub(r"[^\w\s]", " ", s)
    return s.replace("_", " ").split()


# ---------------------------------------------------------------------
# 5. Build binned composition tables for pie charts & Panel F scatter
# ---------------------------------------------------------------------
def build_pie_table(sub_df, label_col="label", is_multi_label=False):
    if len(sub_df) == 0:
        return pd.DataFrame(columns=["lon_bin", "lat_bin", "x", "y", "label", "count", "total"])
    if is_multi_label:
        df = assign_coord_bins(sub_df, COORD_BIN_DEG)
        agg = (
            df.groupby(["lon_bin", "lat_bin", "label"], sort=False, as_index=False)
            .agg(x=("bin_x", "first"), y=("bin_y", "first"), count=("label", "size"))
        )
    else:
        agg = (
            sub_df.groupby(["lon_bin", "lat_bin", label_col], sort=False, as_index=False)
            .agg(x=("bin_x", "first"), y=("bin_y", "first"), count=(label_col, "size"))
            .rename(columns={label_col: "label"})
        )
    totals = agg.groupby(["lon_bin", "lat_bin"])["count"].transform("sum")
    agg["total"] = totals
    return agg

# Panel A: Raza primaria (Top 10 + Other)
p_race = base_valid.dropna(subset=["Raza primaria"]).copy()
top10_races = p_race["Raza primaria"].value_counts().head(10).index.tolist()
race_keys = top10_races + ["Other"]
race_colors = {
    r: NON_OTHER_COLORS[i % len(NON_OTHER_COLORS)]
    for i, r in enumerate(top10_races)
}
race_colors["Other"] = GRAY_OTHER
p_race["label"] = np.where(
    p_race["Raza primaria"].isin(top10_races), p_race["Raza primaria"], "Other"
)
pie_race = build_pie_table(p_race)

# Panel B: Sistema de Cultivo
p_sys = base_valid.dropna(subset=["Sistema de Cultivo"]).copy()
p_sys["label"] = p_sys["Sistema de Cultivo"].astype(str).str.strip()
p_sys = p_sys[p_sys["label"].isin(["Policultivo", "Monocultivo"])].copy()
sys_keys = ["Policultivo", "Monocultivo"]
sys_colors = {"Policultivo": "#fdb462", "Monocultivo": "#80b1d3"}
pie_sys = build_pie_table(p_sys)

# Panel C: Policultivo
POLI_TARGETS = [
    ("frijol", {"frijol"}),
    ("calabaza", {"calabaza"}),
    ("chepil", {"chepil"}),
    ("haba / habas", {"haba", "habas"}),
    ("mora", {"mora"}),
    ("jamaica", {"jamaica"}),
    ("chile", {"chile"}),
    ("quelite", {"quelite"}),
    ("ibes / ib", {"ibes", "ib"}),
    ("sandia", {"sandia"}),
    ("tomate", {"tomate"}),
]
poli_keys = [name for name, _ in POLI_TARGETS]
poli_colors = {name: PALETTE_11[i] for i, (name, _) in enumerate(POLI_TARGETS)}

poli_rows = []
for _, row in base_valid.dropna(subset=["Indicar cultivos asociados en el policultivo"]).iterrows():
    tokens = set(tokenize_clean(row["Indicar cultivos asociados en el policultivo"]))
    for name, target_set in POLI_TARGETS:
        if tokens & target_set:
            poli_rows.append({
                "Longitud": row["Longitud"],
                "Latitud": row["Latitud"],
                "label": name,
            })
pie_poli = build_pie_table(pd.DataFrame(poli_rows), is_multi_label=True)

# Panel D: Usos
USOS_TARGETS = [
    "grano", "forraje", "nixtamal", "tortilla", "elote", "tamal",
    "atole", "hoja", "totomoxtle", "combustible", "abono",
]
usos_colors = {w: PALETTE_11[i] for i, w in enumerate(USOS_TARGETS)}

usos_rows = []
for _, row in base_valid.iterrows():
    u1 = row["Usos"] if pd.notna(row["Usos"]) else ""
    u2 = row["Usos del grano"] if pd.notna(row["Usos del grano"]) else ""
    tokens = set(tokenize_clean(f"{u1} {u2}"))
    for w in USOS_TARGETS:
        if w in tokens:
            usos_rows.append({
                "Longitud": row["Longitud"],
                "Latitud": row["Latitud"],
                "label": w,
            })
pie_usos = build_pie_table(pd.DataFrame(usos_rows), is_multi_label=True)

# Panel E (swapped): Raza de teocintle
teo_keys = ["Balsas", "Chalco", "Mesa Central", "Nobogame"]
teo_colors = {
    "Balsas": "#80b1d3",
    "Chalco": "#fdb462",
    "Mesa Central": "#b3de69",
    "Nobogame": "#fb8072",
}
if len(teo_valid) > 0 and "Raza" in teo_valid.columns:
    p_teo = teo_valid.dropna(subset=["Raza"]).copy()
    p_teo["raza_norm"] = p_teo["Raza"].apply(lambda v: strip_accents_lower(v).strip())
    p_teo["label"] = p_teo["raza_norm"].map({
        "balsas": "Balsas",
        "chalco": "Chalco",
        "mesa central": "Mesa Central",
        "nobogame": "Nobogame",
    })
    p_teo = p_teo.dropna(subset=["label"]).copy()
    pie_teo = build_pie_table(p_teo)
else:
    pie_teo = pd.DataFrame(columns=["lon_bin", "lat_bin", "x", "y", "label", "count", "total"])


# ---------------------------------------------------------------------
# 6. Translation dictionaries (ES / EN)
# ---------------------------------------------------------------------
I18N = {
    "es": {
        "filename": "FIGURE1_ESPANOL.png",
        "panel_titles": {
            "A": "Raza primaria",
            "B": "Sistema de cultivo",
            "C": "Policultivo",
            "D": "Usos",
            "E": "Raza de teocintle",
            "F": "Registros de maíz",
        },
        "scatter_maize_label": "Registros de maíz",
        "scatter_teosinte_label": "Registros de teocintle",
        "labels": {
            "Other": "Otro",
            "Policultivo": "Policultivo",
            "Monocultivo": "Monocultivo",
            "frijol": "frijol",
            "calabaza": "calabaza",
            "chepil": "chepil",
            "haba / habas": "haba / habas",
            "mora": "mora",
            "jamaica": "jamaica",
            "chile": "chile",
            "quelite": "quelite",
            "ibes / ib": "ibes / ib",
            "sandia": "sandía",
            "tomate": "tomate",
            "grano": "grano",
            "forraje": "forraje",
            "nixtamal": "nixtamal",
            "tortilla": "tortilla",
            "elote": "elote",
            "tamal": "tamal",
            "atole": "atole",
            "hoja": "hoja",
            "totomoxtle": "totomoxtle",
            "combustible": "combustible",
            "abono": "abono",
            "Balsas": "Balsas",
            "Chalco": "Chalco",
            "Mesa Central": "Mesa Central",
            "Nobogame": "Nobogame",
        },
    },
    "en": {
        "filename": "FIGURE1_ENGLISH.png",
        "panel_titles": {
            "A": "Primary race",
            "B": "Cropping system",
            "C": "Polyculture",
            "D": "Uses",
            "E": "Teosinte race",
            "F": "Maize samples",
        },
        "scatter_maize_label": "Maize samples",
        "scatter_teosinte_label": "Teosinte samples",
        "labels": {
            "Other": "Other",
            "Policultivo": "Polyculture",
            "Monocultivo": "Monoculture",
            "frijol": "bean",
            "calabaza": "squash",
            "chepil": "chepil",
            "haba / habas": "fava bean",
            "mora": "blackberry",
            "jamaica": "hibiscus",
            "chile": "chili",
            "quelite": "quelite",
            "ibes / ib": "lima bean",
            "sandia": "watermelon",
            "tomate": "tomato",
            "grano": "grain",
            "forraje": "fodder",
            "nixtamal": "nixtamal",
            "tortilla": "tortilla",
            "elote": "corn on the cob",
            "tamal": "tamale",
            "atole": "atole",
            "hoja": "leaf",
            "totomoxtle": "husk",
            "combustible": "fuel",
            "abono": "fertilizer",
            "Balsas": "Balsas",
            "Chalco": "Chalco",
            "Mesa Central": "Mesa Central",
            "Nobogame": "Nobogame",
        },
    },
}


def draw_pie_wedge(ax, cx, cy, radius, start_deg, end_deg, facecolor, alpha=1.0, zorder=2):
    theta = np.linspace(np.radians(start_deg), np.radians(end_deg), PIE_SEGMENTS)
    xs = np.concatenate([[cx], cx + radius * np.cos(theta), [cx]])
    ys = np.concatenate([[cy], cy + radius * np.sin(theta), [cy]])
    poly = mpatches.Polygon(
        np.column_stack([xs, ys]),
        closed=True,
        facecolor=facecolor,
        edgecolor="none",
        linewidth=0.0,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(poly)


def render_figure(lang="es"):
    cfg = I18N[lang]
    out_path = os.path.join(FIGURES_DIR, cfg["filename"])

    FIG_WIDTH = 8.5
    FIG_HEIGHT = 11.0

    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=300, facecolor=PAGE_BG)
    gs = GridSpec(
        3, 2,
        figure=fig,
        wspace=0.02,
        hspace=0.0,
        left=0.015,
        right=0.985,
        top=0.992,
        bottom=0.012,
    )

    panel_configs = [
        ("A", pie_race, race_keys, race_colors, 3, "pie"),
        ("B", pie_sys, sys_keys, sys_colors, 2, "pie"),
        ("C", pie_poli, poli_keys, poli_colors, 3, "pie"),
        ("D", pie_usos, USOS_TARGETS, usos_colors, 3, "pie"),
        ("E", pie_teo, teo_keys, teo_colors, 2, "pie"),
        ("F", maize_all_valid, None, None, 1, "scatter"),
    ]

    for idx, (letter, table_df, keys, cmap, ncol, mode) in enumerate(panel_configs):
        r_i, c_i = divmod(idx, 2)
        sub_gs = gs[r_i, c_i].subgridspec(
            3, 1,
            height_ratios=[0.06, 0.68, 0.26],
            hspace=0.0,
        )

        ax_lbl = fig.add_subplot(sub_gs[0, 0])
        ax_map = fig.add_subplot(sub_gs[1, 0])
        ax_leg = fig.add_subplot(sub_gs[2, 0])

        ax_lbl.set_facecolor(PAGE_BG)
        ax_lbl.axis("off")
        ax_lbl.text(
            0.0, 0.0, letter,
            transform=ax_lbl.transAxes,
            ha="left", va="bottom",
            fontsize=14, fontweight="bold", color="#000000",
            family="Arial",
        )

        ax_map.set_facecolor(PANEL_BG)
        if state_polys:
            pc = PolyCollection(
                state_polys,
                facecolor=STATE_FILL_COLOR,
                edgecolor="none",
                linewidths=0.0,
                zorder=1,
            )
            ax_map.add_collection(pc)
        if state_segments:
            lc = LineCollection(
                state_segments,
                colors=STATE_BORDER_COLOR,
                linewidths=0.55,
                alpha=1.0,
                zorder=1.5,
            )
            ax_map.add_collection(lc)

        legend_title = cfg["panel_titles"][letter]

        if mode == "scatter":
            if len(table_df) > 0:
                ax_map.scatter(
                    table_df["x"].values,
                    table_df["y"].values,
                    s=SCATTER_SIZE,
                    c=OUTLINE_COLOR,
                    alpha=SCATTER_ALPHA,
                    edgecolors="none",
                    linewidths=0.0,
                    zorder=2,
                )
            if len(teo_all_valid) > 0:
                ax_map.scatter(
                    teo_all_valid["x"].values,
                    teo_all_valid["y"].values,
                    s=SCATTER_SIZE,
                    c=TEOSINTE_SCATTER_COLOR,
                    alpha=1.0,
                    edgecolors="none",
                    linewidths=0.0,
                    zorder=3,
                )
            ax_leg.set_facecolor(PAGE_BG)
            ax_leg.axis("off")
            handles = [
                Line2D(
                    [0], [0],
                    marker="o",
                    linestyle="None",
                    markerfacecolor=OUTLINE_COLOR,
                    markeredgecolor="none",
                    alpha=SCATTER_ALPHA,
                    markersize=np.sqrt(SCATTER_SIZE) * 2.4,
                    label=cfg["scatter_maize_label"],
                ),
                Line2D(
                    [0], [0],
                    marker="o",
                    linestyle="None",
                    markerfacecolor=TEOSINTE_SCATTER_COLOR,
                    markeredgecolor="none",
                    alpha=1.0,
                    markersize=np.sqrt(SCATTER_SIZE) * 2.4,
                    label=cfg["scatter_teosinte_label"],
                ),
            ]
            leg = ax_leg.legend(
                handles=handles,
                loc="upper center",
                frameon=False,
                ncol=1,
                fontsize=PANEL_LEGEND_FONTSIZE,
                title=None,
                borderaxespad=0.0,
            )
            if leg._legend_box is not None:
                leg._legend_box.align = "center"
        elif len(table_df) > 0:
            grouped = table_df.groupby(["lon_bin", "lat_bin"], sort=False)
            for (_, _), grp in grouped:
                cx = float(grp["x"].iloc[0])
                cy = float(grp["y"].iloc[0])
                total = float(grp["total"].iloc[0])

                start_deg = 90.0
                for _, row in grp.iterrows():
                    share = float(row["count"]) / max(total, 1.0)
                    sweep = share * 360.0
                    color = cmap.get(row["label"], GRAY_OTHER)
                    draw_pie_wedge(
                        ax_map, cx, cy, PIE_RADIUS_M,
                        start_deg, start_deg - sweep,
                        facecolor=color, alpha=GLYPH_ALPHA, zorder=2,
                    )
                    start_deg -= sweep

                if PIE_OUTLINE_LW > 0:
                    ring = mpatches.Circle(
                        (cx, cy),
                        radius=PIE_RADIUS_M,
                        facecolor="none",
                        edgecolor=OUTLINE_COLOR,
                        linewidth=PIE_OUTLINE_LW,
                        zorder=3,
                    )
                    ax_map.add_patch(ring)

            ax_leg.set_facecolor(PAGE_BG)
            ax_leg.axis("off")
            handles = [
                mpatches.Patch(
                    facecolor=cmap[k],
                    edgecolor=OUTLINE_COLOR if PIE_OUTLINE_LW > 0 else "none",
                    linewidth=PIE_OUTLINE_LW,
                    label=cfg["labels"].get(k, k),
                )
                for k in keys
            ]
            leg = ax_leg.legend(
                handles=handles,
                loc="upper center",
                frameon=False,
                ncol=ncol,
                fontsize=PANEL_LEGEND_FONTSIZE,
                title=legend_title,
                title_fontsize=PANEL_LEGEND_TITLE_FONTSIZE,
                handlelength=0.95,
                handleheight=0.75,
                columnspacing=0.65,
                labelspacing=0.22,
                borderaxespad=0.0,
            )
            if leg._legend_box is not None:
                leg._legend_box.align = "center"
        else:
            ax_leg.set_facecolor(PAGE_BG)
            ax_leg.axis("off")

        ax_map.set_xlim(xmin, xmax)
        ax_map.set_ylim(ymin, ymax)
        ax_map.set_aspect("equal", adjustable="box")
        ax_map.set_xticks([])
        ax_map.set_yticks([])
        for spine in ax_map.spines.values():
            spine.set_visible(False)

    plt.savefig(out_path, dpi=300, facecolor=PAGE_BG)
    plt.close(fig)

    if HAS_PIL:
        im = Image.open(out_path).convert("RGB")
        arr = np.asarray(im)
        non_white = np.argwhere(arr.min(axis=2) < 250)
        if len(non_white) > 0:
            y0, x0 = non_white.min(axis=0)
            y1, x1 = non_white.max(axis=0) + 1
            pad = 12
            x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
            x1, y1 = min(im.width, x1 + pad), min(im.height, y1 + pad)
            target_w, target_h = int(8.5 * 300), int(11.0 * 300)
            crop_w, crop_h = x1 - x0, y1 - y0
            if crop_w / crop_h > target_w / target_h:
                im.crop((0, y0, im.width, y1)).save(out_path)
            else:
                im.crop((x0, 0, x1, im.height)).save(out_path)

    print(f"Saved {lang.upper()} figure to: {out_path}")


render_figure("es")
render_figure("en")

