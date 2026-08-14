from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# Clear external PROJ/GDAL environment overrides.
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

LOCAL_ADMIN0_SHP = (
    SHAPEFILES_DIR
    / "ne_110m_admin_0_countries"
    / "ne_110m_admin_0_countries.shp"
)

LOCAL_STATES_SHP = (
    SHAPEFILES_DIR
    / "ne_110m_admin_1_states_provinces"
    / "ne_110m_admin_1_states_provinces.shp"
)

CONUS_LON_BOUNDS: Tuple[float, float] = (-125.0, -66.5)
CONUS_LAT_BOUNDS: Tuple[float, float] = (24.0, 49.5)

EMPTY_PANEL_KEY = "__EMPTY_PANEL__"


# ======================================================
# Pretty labels
# ======================================================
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


# ======================================================
# Loading / normalization
# ======================================================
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


# ======================================================
# Pairwise heatmaps in normalized space
# ======================================================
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


# ======================================================
# Clean USA polygon map helpers
# ======================================================
def make_conus_lonlat_grid(
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    nx: int = 140,
    ny: int = 90,
) -> Tuple[np.ndarray, np.ndarray]:
    lons = np.linspace(lon_bounds[0], lon_bounds[1], nx)
    lats = np.linspace(lat_bounds[0], lat_bounds[1], ny)
    LON, LAT = np.meshgrid(lons, lats)
    return LON, LAT


def load_conus_geom_4326(
    lon_bounds: Tuple[float, float],
    lat_bounds: Tuple[float, float],
    local_admin0_shp: Optional[str] = None,
):
    import geopandas as gpd
    from shapely.geometry import box

    if local_admin0_shp is not None:
        gdf = gpd.read_file(local_admin0_shp)
    else:
        try:
            gdf = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
        except Exception as e:
            raise RuntimeError(
                "Could not load USA geometry. Provide LOCAL_ADMIN0_SHP or install geopandas datasets support."
            ) from e

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    cand = None
    for col in ["ADMIN", "NAME", "name", "admin", "SOVEREIGNT", "sovereignt"]:
        if col in gdf.columns:
            m = gdf[col].astype(str).str.strip().str.lower().eq("united states of america")
            if m.any():
                cand = gdf[m]
                break

    if cand is None:
        for col in gdf.columns:
            if gdf[col].dtype == object:
                m = gdf[col].astype(str).str.contains("United States", case=False, na=False)
                if m.any():
                    cand = gdf[m]
                    break

    if cand is None or cand.shape[0] == 0:
        raise RuntimeError("USA geometry not found in admin0 shapefile.")

    usa = cand.dissolve().geometry.iloc[0]
    bbox = box(lon_bounds[0], lat_bounds[0], lon_bounds[1], lat_bounds[1])
    conus = usa.intersection(bbox)

    if conus.is_empty:
        raise RuntimeError("CONUS geometry empty after bbox intersection.")

    conus_gdf = gpd.GeoDataFrame({"geometry": [conus]}, crs="EPSG:4326")
    return conus_gdf.geometry.iloc[0]


def load_states_4326(
    local_states_shp: Optional[str],
    conus_geom_4326,
):
    if local_states_shp is None:
        return None

    import geopandas as gpd

    gdf = gpd.read_file(local_states_shp)

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")

    states = gdf[gdf.geometry.intersects(conus_geom_4326)].copy()

    if states.shape[0] == 0:
        return None

    states["geometry"] = states.geometry.intersection(conus_geom_4326)
    states = states[~states.is_empty]

    return states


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


# ======================================================
# Sample-based marginal maps on clean USA polygon
# ======================================================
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


def build_sample_based_maps_from_arrays(
    arrays_orig: Dict[str, np.ndarray],
    which: str,
    LON: np.ndarray,
    LAT: np.ndarray,
    sigma_cells: float = 1.0,
) -> Dict[str, np.ndarray]:
    if which not in {"start", "end"}:
        raise ValueError("which must be 'start' or 'end'.")

    if which == "start":
        idx_lon, idx_lat = 0, 1
    else:
        idx_lon, idx_lat = 2, 3

    maps = {}

    for lbl, A in arrays_orig.items():
        X_lonlat = np.column_stack([A[:, idx_lon], A[:, idx_lat]])
        maps[lbl] = sample_based_spatial_map(
            X_lonlat,
            LON,
            LAT,
            sigma_cells=sigma_cells,
        )

    return maps


# ======================================================
# Clean clipped USA map plotting
# ======================================================
def plot_conus_maps_shared_scale_clean(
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
    draw_states: bool = True,
    outline_lw: float = 1.6,
    lw_states: float = 1.4,
    alpha_states: float = 0.85,
    suptitle_fontsize: int = 24,
    panel_title_fontsize: int = 18,
    raster_alpha: float = 1,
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

    conus_geom = load_conus_geom_4326(
        lon_bounds=lon_bounds,
        lat_bounds=lat_bounds,
        local_admin0_shp=local_admin0_shp,
    )

    conus_path = _geom_to_mpl_path_4326(conus_geom)

    states_gdf = None

    if draw_states:
        try:
            states_gdf = load_states_4326(local_states_shp, conus_geom)
        except Exception as e:
            print("[plot clean] WARNING: failed to load states shapefile:", repr(e))
            states_gdf = None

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

        if conus_path is not None:
            last_im.set_clip_path(conus_path, transform=ax.transData)

        for xs, ys in _iter_polygon_exteriors_xy_4326(conus_geom):
            ax.plot(xs, ys, linewidth=outline_lw, color="black", alpha=0.95, zorder=5)

        if states_gdf is not None:
            states_gdf.boundary.plot(
                ax=ax,
                linewidth=lw_states,
                color="black",
                alpha=alpha_states,
                zorder=4,
            )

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
        top=0.88,
        wspace=0.01,
        hspace=0.06,
    )

    if save_path is not None:
        plt.savefig(save_path, dpi=220, bbox_inches="tight")
        print(f"[plot clean] saved figure to: {save_path}")

    plt.show()


# ======================================================
# Main
# ======================================================
def main() -> None:
    arrays_norm, arrays_orig, _, _ = load_saved_arrays(OUTPUTS_DIR)

    pretty_labels = build_pretty_label_map(D=4, m=20, c_scott=1.0)

    pairwise_heatmap_grid(
        arrays_norm=arrays_norm,
        dim_1=0,
        dim_2=1,
        title="Pairwise heatmaps in normalized space: (0,1)",
        save_path=str(FIGURES_DIR / "heatmaps_pair_01.png"),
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
        title="Pairwise heatmaps in normalized space: (2,3)",
        save_path=str(FIGURES_DIR / "heatmaps_pair_23.png"),
        bins=100,
        sigma=1.0,
        xlim=(-0.2, 1.0),
        ylim=(-0.2, 1.0),
        vmin=0.0,
        vmax=25.0,
        pretty_labels=pretty_labels,
    )

    start_lon_bounds = CONUS_LON_BOUNDS
    start_lat_bounds = CONUS_LAT_BOUNDS

    end_lon_bounds = CONUS_LON_BOUNDS
    end_lat_bounds = CONUS_LAT_BOUNDS

    LON_start, LAT_start = make_conus_lonlat_grid(
        lon_bounds=start_lon_bounds,
        lat_bounds=start_lat_bounds,
        nx=140,
        ny=90,
    )

    start_maps = build_sample_based_maps_from_arrays(
        arrays_orig=arrays_orig,
        which="start",
        LON=LON_start,
        LAT=LAT_start,
        sigma_cells=1.0,
    )

    plot_conus_maps_shared_scale_clean(
        maps=start_maps,
        LON=LON_start,
        LAT=LAT_start,
        lon_bounds=start_lon_bounds,
        lat_bounds=start_lat_bounds,
        title="Tornado data: estimated start-location marginal intensity",
        save_path=str(FIGURES_DIR / "conus_start_marginal_maps.png"),
        local_admin0_shp=LOCAL_ADMIN0_SHP,
        local_states_shp=LOCAL_STATES_SHP,
        draw_states=True,
        pretty_labels=pretty_labels,
    )

    LON_end, LAT_end = make_conus_lonlat_grid(
        lon_bounds=end_lon_bounds,
        lat_bounds=end_lat_bounds,
        nx=140,
        ny=90,
    )

    end_maps = build_sample_based_maps_from_arrays(
        arrays_orig=arrays_orig,
        which="end",
        LON=LON_end,
        LAT=LAT_end,
        sigma_cells=1.0,
    )

    plot_conus_maps_shared_scale_clean(
        maps=end_maps,
        LON=LON_end,
        LAT=LAT_end,
        lon_bounds=end_lon_bounds,
        lat_bounds=end_lat_bounds,
        title="Tornado data: estimated end-location marginal intensity",
        save_path=str(FIGURES_DIR / "conus_end_marginal_maps.png"),
        local_admin0_shp=LOCAL_ADMIN0_SHP,
        local_states_shp=LOCAL_STATES_SHP,
        draw_states=True,
        pretty_labels=pretty_labels,
    )


if __name__ == "__main__":
    main()
