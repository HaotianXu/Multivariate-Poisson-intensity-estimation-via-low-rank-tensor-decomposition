from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

for k in ("PROJ_DATA", "PROJ_LIB", "GDAL_DATA", "GDAL_DRIVER_PATH"):
    os.environ.pop(k, None)

try:
    import rasterio
    import pathlib

    cand = pathlib.Path(rasterio.__file__).resolve().parent / "proj_data"
    if cand.exists():
        os.environ["PROJ_DATA"] = str(cand)
except Exception:
    pass

os.environ["SHAPE_RESTORE_SHX"] = "YES"

# ======================================================
# Project paths
# ======================================================
CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent

DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = ROOT_DIR / "figures"
SHAPEFILES_DIR = ROOT_DIR / "shapefiles"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_ADMIN0_SHP = SHAPEFILES_DIR / "ne_110m_admin_0_countries" / "ne_110m_admin_0_countries.shp"
LOCAL_STATES_SHP = SHAPEFILES_DIR / "ne_50m_admin_1_states_provinces" / "ne_50m_admin_1_states_provinces.shp"
LOCAL_COUNTIES_SHP = SHAPEFILES_DIR / "tl_2025_us_county" / "tl_2025_us_county.shp"

# California/Nevada earthquake box used by the earthquake data
EARTHQUAKE_LON_BOUNDS: Tuple[float, float] = (-124.41, -114.13)
EARTHQUAKE_LAT_BOUNDS: Tuple[float, float] = (32.53, 42.01)

EMPTY_PANEL_KEY = "__EMPTY_PANEL__"


def _label_struct(D: int, m: int, s: int) -> str:
    return rf"$\boldsymbol{{\widehat{{\lambda}}}}_{{\mathrm{{Mat}}/\mathrm{{Ten}}}}\ (m={m},\,D={D},\,s={s})$"


def _label_kie(D: int, c_scott: float) -> str:
    return rf"$\widehat{{\lambda}}_{{\mathrm{{KIE}}}}$"


def _label_test_empirical() -> str:
    return r"$\lambda_{\mathrm{Test}}$"


def build_pretty_label_map(D: int = 4, m: int = 20, c_scott: float = 1.0) -> Dict[str, str]:
    return {
        "TT s=2": _label_struct(D=D, m=m, s=2),
        "TT s=3": _label_struct(D=D, m=m, s=3),
        "TT s=4": _label_struct(D=D, m=m, s=4),
        "KDE": _label_kie(D=D, c_scott=c_scott),
        "Test": _label_test_empirical(),
    }


def get_plot_order(labels: List[str]) -> List[str]:
    preferred = [
        "Test",
        "KDE",
        "TT s=2",
        "TT s=3",
        EMPTY_PANEL_KEY,
        "TT s=4",
    ]
    return [label for label in preferred if label == EMPTY_PANEL_KEY or label in labels]


def inverse_normalize(
    X: np.ndarray,
    train_min: np.ndarray,
    train_max: np.ndarray,
) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    train_min = np.asarray(train_min, dtype=float)
    train_max = np.asarray(train_max, dtype=float)
    denom = np.maximum(train_max - train_min, 1e-12)
    return X * denom + train_min


def load_saved_arrays(base_dir: Path):
    train_min = np.load(base_dir / "train_min.npy")
    train_max = np.load(base_dir / "train_max.npy")

    arrays_norm = {
        "Test": np.load(base_dir / "X_test.npy"),
        "TT s=4": np.load(base_dir / "X_tt_s4.npy"),
        "TT s=3": np.load(base_dir / "X_tt_s3.npy"),
        "TT s=2": np.load(base_dir / "X_tt_s2.npy"),
    }

    arrays_norm["KDE"] = np.load(base_dir / "X_kde.npy")

    ordered = get_plot_order(list(arrays_norm.keys()))
    ordered = [k for k in ordered if k != EMPTY_PANEL_KEY]
    arrays_norm = {k: arrays_norm[k] for k in ordered}

    arrays_orig = {
        k: inverse_normalize(v, train_min, train_max)
        for k, v in arrays_norm.items()
    }

    return arrays_norm, arrays_orig, train_min, train_max


def pairwise_heatmap_grid(
    arrays_norm: Dict[str, np.ndarray],
    dim_1: int,
    dim_2: int,
    title: str,
    save_path: Optional[str] = None,
    bins: int = 100,
    sigma: float = 1.0,
    xlim: Tuple[float, float] = (-0.2, 1.0),
    ylim: Tuple[float, float] = (-0.2, 1.0),
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    figsize: Tuple[float, float] = (18, 14),
    pretty_labels: Optional[Dict[str, str]] = None,
) -> None:
    labels = list(arrays_norm.keys())
    labels_for_plot = get_plot_order(labels)

    H_list = []
    edges = None

    for lbl in labels_for_plot:
        if lbl == EMPTY_PANEL_KEY:
            H_list.append(None)
            continue

        A = arrays_norm[lbl]

        H, xedges, yedges = np.histogram2d(
            A[:, dim_1],
            A[:, dim_2],
            bins=bins,
            range=[xlim, ylim],
        )

        H = gaussian_filter(H, sigma=sigma)

        dx = xedges[1] - xedges[0]
        dy = yedges[1] - yedges[0]
        H = H / (H.sum() * dx * dy + 1e-12)

        H_list.append(H)
        edges = (xedges, yedges)

    valid_H = [H for H in H_list if H is not None]

    if not valid_H:
        raise RuntimeError("No arrays available to plot.")

    if vmin is None:
        vmin = min(H.min() for H in valid_H)
    if vmax is None:
        vmax = max(H.max() for H in valid_H)

    n_panels = len(labels_for_plot)
    ncols = 3
    nrows = int(np.ceil(n_panels / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    xedges, yedges = edges
    im = None

    for ax, H, lbl in zip(axes, H_list, labels_for_plot):
        if lbl == EMPTY_PANEL_KEY:
            ax.axis("off")
            continue

        im = ax.imshow(
            H.T,
            origin="lower",
            aspect="auto",
            extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
            vmin=vmin,
            vmax=vmax,
        )

        title_lbl = pretty_labels.get(lbl, lbl) if pretty_labels is not None else lbl
        ax.set_title(title_lbl, fontsize=12)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes[n_panels:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=18, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 0.92, 0.96])

    if im is not None:
        cax = fig.add_axes([0.93, 0.14, 0.015, 0.72])
        fig.colorbar(im, cax=cax)

    if save_path is not None:
        plt.savefig(save_path, dpi=220, bbox_inches="tight")
        print(f"[pairwise heatmap] saved figure to: {save_path}")

    plt.show()


def make_lonlat_grid(
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    nx: int = 120,
    ny: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    lons = np.linspace(lon_bounds[0], lon_bounds[1], nx)
    lats = np.linspace(lat_bounds[0], lat_bounds[1], ny)
    LON, LAT = np.meshgrid(lons, lats)
    return LON, LAT


def load_usa_geom_4326(
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    local_states_shp: Optional[str] = None,
):
    import geopandas as gpd
    from shapely.geometry import box

    shp = local_states_shp if local_states_shp is not None else str(LOCAL_STATES_SHP)

    states = gpd.read_file(shp)

    if states.crs is None:
        states = states.set_crs("EPSG:4326")
    else:
        states = states.to_crs("EPSG:4326")

    name_col = None
    for c in ["name", "NAME", "admin", "ADMIN", "name_en"]:
        if c in states.columns:
            name_col = c
            break

    if name_col is None:
        raise ValueError("Could not find a state-name column in the states shapefile.")

    ca_nv = states[
        states[name_col].astype(str).str.lower().isin(["california", "nevada"])
    ].copy()

    if ca_nv.shape[0] == 0:
        raise ValueError("Could not find California and Nevada in the states shapefile.")

    bbox = box(lon_bounds[0], lat_bounds[0], lon_bounds[1], lat_bounds[1])
    ca_nv["geometry"] = ca_nv.geometry.intersection(bbox)
    ca_nv = ca_nv[~ca_nv.is_empty]

    region = ca_nv.dissolve().geometry.iloc[0]

    if region.is_empty:
        raise RuntimeError("California/Nevada geometry empty after bbox intersection.")

    return region


def load_states_4326(
    local_states_shp: Optional[str],
    region_geom_4326,
):
    if local_states_shp is None:
        return None

    import geopandas as gpd

    gdf = gpd.read_file(local_states_shp)

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    name_col = None
    for c in ["name", "NAME", "admin", "ADMIN", "name_en"]:
        if c in gdf.columns:
            name_col = c
            break

    if name_col is not None:
        gdf = gdf[
            gdf[name_col].astype(str).str.lower().isin(["california", "nevada"])
        ].copy()

    states = gdf[gdf.geometry.intersects(region_geom_4326)].copy()

    if states.shape[0] == 0:
        return None

    states["geometry"] = states.geometry.intersection(region_geom_4326)
    states = states[~states.is_empty]

    return states


def load_counties_4326(
    local_counties_shp: Optional[str],
    region_geom_4326,
):
    if local_counties_shp is None:
        print("[counties] LOCAL_COUNTIES_SHP is None")
        return None

    import geopandas as gpd

    if not Path(local_counties_shp).exists():
        print(f"[counties] shapefile not found: {local_counties_shp}")
        return None

    counties = gpd.read_file(local_counties_shp)

    print("[counties] raw shape:", counties.shape)
    print("[counties] columns:", list(counties.columns))
    print("[counties] crs:", counties.crs)

    if counties.crs is None:
        counties = counties.set_crs("EPSG:4326")
    else:
        counties = counties.to_crs("EPSG:4326")

    if "STATEFP" in counties.columns:
        counties = counties[counties["STATEFP"].astype(str).str.zfill(2).isin(["06", "32"])].copy()
    elif "STATEFP10" in counties.columns:
        counties = counties[counties["STATEFP10"].astype(str).str.zfill(2).isin(["06", "32"])].copy()
    elif "STATE_NAME" in counties.columns:
        counties = counties[counties["STATE_NAME"].astype(str).str.lower().isin(["california", "nevada"])].copy()
    elif "STATE" in counties.columns:
        counties = counties[counties["STATE"].astype(str).str.lower().isin(["california", "nevada"])].copy()

    print("[counties] after CA/NV filter:", counties.shape)

    counties = counties[counties.geometry.intersects(region_geom_4326)].copy()
    print("[counties] after region intersection:", counties.shape)

    if counties.shape[0] == 0:
        return None

    counties["geometry"] = counties.geometry.intersection(region_geom_4326)
    counties = counties[~counties.is_empty].copy()

    print("[counties] final shape:", counties.shape)
    return counties


def _geom_to_mpl_path_4326(geom_4326):
    from matplotlib.path import Path

    if geom_4326 is None:
        return None

    paths = []

    def _ring_to_path(coords):
        verts = np.asarray(coords, dtype=float)

        if verts.shape[0] < 3:
            return None

        if not np.allclose(verts[0], verts[-1]):
            verts = np.vstack([verts, verts[0]])

        codes = np.full(len(verts), Path.LINETO, dtype=np.uint8)
        codes[0] = Path.MOVETO
        codes[-1] = Path.CLOSEPOLY

        return Path(verts, codes)

    def _poly_to_paths(poly):
        p = _ring_to_path(list(poly.exterior.coords))
        if p is not None:
            paths.append(p)

        for ring in poly.interiors:
            p = _ring_to_path(list(ring.coords))
            if p is not None:
                paths.append(p)

    gt = getattr(geom_4326, "geom_type", None)

    if gt == "Polygon":
        _poly_to_paths(geom_4326)
    elif gt == "MultiPolygon":
        for poly in geom_4326.geoms:
            _poly_to_paths(poly)
    elif hasattr(geom_4326, "geoms"):
        for g in geom_4326.geoms:
            sub = _geom_to_mpl_path_4326(g)
            if sub is not None:
                paths.append(sub)
    else:
        return None

    if not paths:
        return None

    vertices = np.concatenate([p.vertices for p in paths])
    codes = np.concatenate([p.codes for p in paths])

    return Path(vertices, codes)


def _iter_polygon_exteriors_xy_4326(geom_4326):
    gt = getattr(geom_4326, "geom_type", None)

    if gt == "Polygon":
        xs, ys = geom_4326.exterior.xy
        yield np.asarray(xs), np.asarray(ys)
    elif gt == "MultiPolygon":
        for poly in geom_4326.geoms:
            xs, ys = poly.exterior.xy
            yield np.asarray(xs), np.asarray(ys)
    elif hasattr(geom_4326, "geoms"):
        for g in geom_4326.geoms:
            yield from _iter_polygon_exteriors_xy_4326(g)


def sample_based_spatial_map(
    X_lonlat: np.ndarray,
    LON: np.ndarray,
    LAT: np.ndarray,
    sigma_cells: float = 1.0,
) -> np.ndarray:
    ny, nx = LON.shape

    lon_min, lon_max = float(LON.min()), float(LON.max())
    lat_min, lat_max = float(LAT.min()), float(LAT.max())

    H, _, _ = np.histogram2d(
        X_lonlat[:, 1],
        X_lonlat[:, 0],
        bins=[ny, nx],
        range=[[lat_min, lat_max], [lon_min, lon_max]],
    )

    if sigma_cells > 0:
        H_sum = float(H.sum())
        H = gaussian_filter(H, sigma=float(sigma_cells), mode="nearest")
        if H.sum() > 0:
            H = H * (H_sum / H.sum())

    dlat = (lat_max - lat_min) / ny
    dlon = (lon_max - lon_min) / nx
    cell_area = max(dlat * dlon, 1e-12)

    Z = H / (max(X_lonlat.shape[0], 1) * cell_area)
    return np.asarray(Z, dtype=float)


def build_earthquake_spatial_maps_from_arrays(
    arrays_orig: Dict[str, np.ndarray],
    LON: np.ndarray,
    LAT: np.ndarray,
    sigma_cells: float = 1.0,
) -> Dict[str, np.ndarray]:
    maps = {}

    for lbl, A in arrays_orig.items():
        # earthquake coordinate order:
        # dim 0 = latitude
        # dim 1 = longitude
        X_lonlat = np.column_stack([A[:, 1], A[:, 0]])

        maps[lbl] = sample_based_spatial_map(
            X_lonlat,
            LON,
            LAT,
            sigma_cells=sigma_cells,
        )

    return maps


def plot_region_maps_shared_scale_clean(
    maps: Dict[str, np.ndarray],
    LON: np.ndarray,
    LAT: np.ndarray,
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    title: str,
    cmap: str = "coolwarm",
    save_path: Optional[str] = None,
    local_admin0_shp: Optional[str] = None,
    local_states_shp: Optional[str] = None,
    local_counties_shp: Optional[str] = None,
    draw_states: bool = True,
    draw_counties: bool = True,
    outline_lw: float = 1.6,
    lw_states: float = 2.,
    lw_counties: float = 1.5,
    alpha_states: float = 0.90,
    alpha_counties: float = 0.28,
    suptitle_fontsize: int = 24,
    panel_title_fontsize: int = 18,
    raster_alpha: float = 1.0,
    figsize_scale_x: float = 6.2,
    figsize_scale_y: float = 4.3,
    pretty_labels: Optional[Dict[str, str]] = None,
) -> None:
    labels = list(maps.keys())
    ordered_labels = get_plot_order(labels)

    Zs = [np.asarray(maps[k], dtype=float) for k in labels]

    all_vals = np.concatenate([
        z[np.isfinite(z)].ravel()
        for z in Zs
        if np.isfinite(z).any()
    ])

    if all_vals.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin = 0.0
        vmax = float(np.percentile(all_vals, 99))
        if vmax <= vmin:
            vmax = vmin + 1e-12

    region_geom = load_usa_geom_4326(
        lon_bounds=lon_bounds,
        lat_bounds=lat_bounds,
        local_states_shp=local_states_shp,
    )

    region_path = _geom_to_mpl_path_4326(region_geom)

    states_gdf = None
    if draw_states:
        try:
            states_gdf = load_states_4326(local_states_shp, region_geom)
        except Exception as e:
            print("[plot clean] WARNING: failed to load states shapefile:", repr(e))
            states_gdf = None

    counties_gdf = None
    if draw_counties:
        try:
            counties_gdf = load_counties_4326(local_counties_shp, region_geom)
        except Exception as e:
            print("[plot clean] WARNING: failed to load county shapefile:", repr(e))
            counties_gdf = None

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad((1, 1, 1, 0))

    n = len(ordered_labels)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig = plt.figure(figsize=(figsize_scale_x * ncols, figsize_scale_y * nrows))
    fig.suptitle(title, fontsize=suptitle_fontsize, fontweight="bold", y=0.96)

    last_im = None

    lon_min, lon_max = lon_bounds
    lat_min, lat_max = lat_bounds

    for i, lbl in enumerate(ordered_labels, start=1):
        ax = fig.add_subplot(nrows, ncols, i)

        if lbl == EMPTY_PANEL_KEY:
            ax.axis("off")
            continue

        Z = np.asarray(maps[lbl], dtype=float)

        last_im = ax.imshow(
            Z,
            origin="lower",
            extent=[lon_min, lon_max, lat_min, lat_max],
            vmin=vmin,
            vmax=vmax,
            cmap=cmap_obj,
            alpha=raster_alpha,
            aspect="auto",
            interpolation="nearest",
            zorder=1,
        )

        if region_path is not None:
            last_im.set_clip_path(region_path, transform=ax.transData)

        # County boundaries: thin and transparent.
        if counties_gdf is not None:
            counties_gdf.boundary.plot(
                ax=ax,
                linewidth=lw_counties,
                color="black",
                alpha=alpha_counties,
                zorder=3,
            )

        # State boundaries: thicker.
        if states_gdf is not None:
            states_gdf.boundary.plot(
                ax=ax,
                linewidth=lw_states,
                color="black",
                alpha=alpha_states,
                zorder=4,
            )

        # Outer California/Nevada regional outline.
        for xs, ys in _iter_polygon_exteriors_xy_4326(region_geom):
            ax.plot(xs, ys, linewidth=outline_lw, color="black", alpha=0.95, zorder=5)

        ax.set_xlim(lon_bounds)
        ax.set_ylim(lat_bounds)
        ax.set_xticks([])
        ax.set_yticks([])

        title_lbl = pretty_labels.get(lbl, lbl) if pretty_labels is not None else lbl
        ax.set_title(title_lbl, fontsize=panel_title_fontsize, pad=10)

        ax.set_facecolor("white")

        for spine in ax.spines.values():
            spine.set_visible(False)

    if last_im is not None:
        cax = fig.add_axes([0.905, 0.14, 0.018, 0.74])
        cb = fig.colorbar(last_im, cax=cax)
        cb.ax.tick_params(labelsize=13)

    fig.subplots_adjust(
        left=0.03,
        right=0.89,
        bottom=0.06,
        top=0.82,
        wspace=-0.6,
        hspace=0.15,
    )

    if save_path is not None:
        plt.savefig(save_path, dpi=220, bbox_inches="tight")
        print(f"[plot clean] saved figure to: {save_path}")

    plt.show()


def main() -> None:
    

    arrays_norm, arrays_orig, _, _ = load_saved_arrays(OUTPUTS_DIR)

    pretty_labels = build_pretty_label_map(D=4, m=20, c_scott=1.0)

    pairwise_heatmap_grid(
        arrays_norm=arrays_norm,
        dim_1=1,   # longitude
        dim_2=0,   # latitude
        title="Earthquake data: normalized longitude/latitude heatmaps",
        save_path=str(FIGURES_DIR / "earthquake_heatmaps_lon_lat.png"),
        bins=100,
        sigma=1.0,
        xlim=(-0.2, 1.0),
        ylim=(-0.2, 1.0),
        vmin=0.0,
        vmax=15.0,
        pretty_labels=pretty_labels,
    )

    pairwise_heatmap_grid(
        arrays_norm=arrays_norm,
        dim_1=2,
        dim_2=3,
        title="Earthquake data: normalized depth/magnitude heatmaps",
        save_path=str(FIGURES_DIR / "earthquake_heatmaps_depth_mag.png"),
        bins=100,
        sigma=1.0,
        xlim=(-0.2, 1.0),
        ylim=(-0.2, 1.0),
        vmin=0.0,
        vmax=25.0,
        pretty_labels=pretty_labels,
    )

    LON, LAT = make_lonlat_grid(
        lon_bounds=EARTHQUAKE_LON_BOUNDS,
        lat_bounds=EARTHQUAKE_LAT_BOUNDS,
        nx=140,
        ny=110,
    )

    earthquake_maps = build_earthquake_spatial_maps_from_arrays(
        arrays_orig=arrays_orig,
        LON=LON,
        LAT=LAT,
        sigma_cells=1.0,
    )

    plot_region_maps_shared_scale_clean(
        maps=earthquake_maps,
        LON=LON,
        LAT=LAT,
        lon_bounds=EARTHQUAKE_LON_BOUNDS,
        lat_bounds=EARTHQUAKE_LAT_BOUNDS,
        title="California-Nevada Earthquake data: estimated latitude/longitude marginal intensity",
        save_path=str(FIGURES_DIR / "earthquake_ca_nv_marginal_maps_counties.png"),
        local_admin0_shp=str(LOCAL_ADMIN0_SHP),
        local_states_shp=str(LOCAL_STATES_SHP),
        local_counties_shp=str(LOCAL_COUNTIES_SHP),
        draw_states=True,
        draw_counties=True,
        pretty_labels=pretty_labels,
    )





import numpy as np
from shapely.geometry import box

def _county_display_name(name: str) -> str:
    custom = {
        "Carson City": "Carson\nCity",
        "San Francisco": "San\nFrancisco",
        "San Mateo": "San\nMateo",
        "Santa Clara": "Santa\nClara",
        "Contra Costa": "Contra\nCosta",
        "Los Angeles": "Los\nAngeles",
        "San Diego": "San\nDiego",
        "San Bernardino": "San\nBernardino",
        "El Dorado": "El\nDorado",
        "Santa Barbara": "Santa\nBarbara",
        "Santa Cruz": "Santa\nCruz",
        "San Luis Obispo": "San Luis\nObispo",
    }
    return custom.get(name, name)


def add_manual_county_labels(ax, counties_gdf, used_boxes):
    """
    Force a few small/crowded county labels to appear.
    """
    from shapely.geometry import box

    manual = {
        "San Francisco": {
            "x": -122.44,
            "y": 37.76,
            "text": "San\nFrancisco",
            "fontsize": 5.5,
        },
        "Carson City": {
            "x": -119.75,
            "y": 39.16,
            "text": "Carson\nCity",
            "fontsize": 5.5,
        },
        "Storey": {
            "x": -119.53,
            "y": 39.43,
            "text": "Storey",
            "fontsize": 5.5,
        },
        "Douglas": {
            "x": -119.60,
            "y": 38.98,
            "text": "Douglas",
            "fontsize": 5.5,
        },
    }

    counties_lookup = {str(r["NAME"]): r.geometry for _, r in counties_gdf.iterrows()}

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for name, spec in manual.items():
        geom = counties_lookup.get(name)
        if geom is None or geom.is_empty:
            print(f"[manual labels] county not found: {name}")
            continue

        txt = ax.text(
            spec["x"],
            spec["y"],
            spec["text"],
            ha="center",
            va="center",
            fontsize=spec["fontsize"],
            linespacing=0.85,
            color="black",
            zorder=20,
            clip_on=True,
        )

        fig.canvas.draw()
        bbox_disp = txt.get_window_extent(renderer=renderer)
        bbox_data = bbox_disp.transformed(ax.transData.inverted())
        bbox_poly = box(bbox_data.x0, bbox_data.y0, bbox_data.x1, bbox_data.y1)

        center_inside = geom.contains(bbox_poly.centroid)
        overlap = any(bbox_poly.intersects(prev_box) for prev_box in used_boxes)

        if center_inside and not overlap:
            used_boxes.append(bbox_poly)
            print(f"[manual labels] placed: {name}")
        else:
            txt.remove()
            print(f"[manual labels] could not place cleanly: {name}")

def _text_bbox_data_coords(ax, text_obj, renderer):
    """
    Return text bounding box in DATA coordinates.
    """
    bbox_disp = text_obj.get_window_extent(renderer=renderer)
    bbox_data = bbox_disp.transformed(ax.transData.inverted())
    return bbox_data


def _bbox_to_shapely_polygon(bbox):
    """
    Convert a matplotlib Bbox to a shapely rectangle.
    """
    return box(bbox.x0, bbox.y0, bbox.x1, bbox.y1)


def _candidate_offsets():
    """
    Candidate offsets (in lon/lat degrees) to try around the representative point.
    Start from center, then small shifts.
    """
    vals = [
        (0.00, 0.00),
        (0.05, 0.00), (-0.05, 0.00),
        (0.00, 0.05), (0.00, -0.05),
        (0.04, 0.04), (-0.04, 0.04), (0.04, -0.04), (-0.04, -0.04),
        (0.08, 0.00), (-0.08, 0.00),
        (0.00, 0.08), (0.00, -0.08),
    ]
    return vals



def place_labels_inside_counties(
    ax,
    counties_gdf,
    name_col: str = "NAME",
    base_fontsize: float = 8.5,
    min_fontsize: float = 5.5,
    skip_names: Optional[set] = None,
):
    """
    Place county labels mostly inside counties and reduce overlap.
    Returns the list of already-used bounding boxes so we can add manual labels later.
    """
    from shapely.geometry import box

    if skip_names is None:
        skip_names = set()

    def _text_bbox_data_coords(ax, text_obj, renderer):
        bbox_disp = text_obj.get_window_extent(renderer=renderer)
        return bbox_disp.transformed(ax.transData.inverted())

    def _bbox_to_shapely_polygon(bbox):
        return box(bbox.x0, bbox.y0, bbox.x1, bbox.y1)

    def _candidate_offsets():
        return [
            (0.00, 0.00),
            (0.03, 0.00), (-0.03, 0.00),
            (0.00, 0.03), (0.00, -0.03),
            (0.05, 0.00), (-0.05, 0.00),
            (0.00, 0.05), (0.00, -0.05),
            (0.04, 0.04), (-0.04, 0.04),
            (0.04, -0.04), (-0.04, -0.04),
            (0.08, 0.00), (-0.08, 0.00),
            (0.00, 0.08), (0.00, -0.08),
        ]

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    used_boxes = []

    gdf = counties_gdf.copy()
    gdf["area_for_sort"] = gdf.geometry.area
    gdf = gdf.sort_values("area_for_sort", ascending=True)

    tiny_counties = {
        "San Francisco",
        "San Mateo",
        "Santa Clara",
        "Alameda",
        "Contra Costa",
        "Marin",
        "Napa",
        "Solano",
        "Yolo",
        "Sutter",
        "Yuba",
        "Nevada",
        "Sierra",
        "Alpine",
        "Amador",
        "Calaveras",
        "Storey",
        "Carson City",
        "Douglas",
        "Lyon",
    }

    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        raw_name = str(row[name_col])

        if raw_name in skip_names:
            continue

        label = _county_display_name(raw_name)

        pt = geom.representative_point()
        x0, y0 = float(pt.x), float(pt.y)

        placed = False
        start_fs = 6.0 if raw_name in tiny_counties else base_fontsize

        for fs in np.arange(start_fs, min_fontsize - 0.01, -0.5):
            for dx, dy in _candidate_offsets():
                txt = ax.text(
                    x0 + dx,
                    y0 + dy,
                    label,
                    ha="center",
                    va="center",
                    fontsize=float(fs),
                    linespacing=0.85,
                    color="black",
                    zorder=10,
                    clip_on=True,
                )

                fig.canvas.draw()
                bbox_data = _text_bbox_data_coords(ax, txt, renderer)
                bbox_poly = _bbox_to_shapely_polygon(bbox_data)

                center_inside = geom.contains(bbox_poly.centroid)
                overlap = any(bbox_poly.intersects(prev_box) for prev_box in used_boxes)

                if center_inside and not overlap:
                    used_boxes.append(bbox_poly)
                    placed = True
                    break

                txt.remove()

            if placed:
                break

        if not placed:
            print(f"[labels] auto placement failed for: {raw_name}")

    return used_boxes



if __name__ == "__main__":
    main()
