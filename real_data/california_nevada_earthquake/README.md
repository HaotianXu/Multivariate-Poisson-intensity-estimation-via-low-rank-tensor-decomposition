# Appendix C.2 Real Data Application: California--Nevada Earthquakes

This folder contains the code and data files needed to reproduce the California--Nevada earthquake analysis reported in Appendix C.2 of the paper. The analysis uses event-level earthquake records in a four-dimensional attribute space:

```text
(latitude, longitude, depth, magnitude)
```

The workflow has two stages:

1. fit the Matrix/Tensor estimator and selected baselines, then save generated samples and summary files;
2. use the saved arrays to generate normalized heatmaps and California--Nevada marginal intensity maps.

## Folder structure

The folder should have the following structure:

```text
real_data/california_nevada_earthquake/
├── README.md
├── code/
│   ├── CalNev_earthquake.py
│   ├── plot_CalNev_earthquake_maps.py
│   ├── Tucker_grouped.py
│   └── (shared helpers are installed from `../../../src/tensor_intensity_repro/`)
├── data/
│   └── data.csv
├── outputs/
├── figures/
└── shapefiles/
    ├── ne_50m_admin_1_states_provinces/
    │   ├── ne_50m_admin_1_states_provinces.shp
    │   ├── ne_50m_admin_1_states_provinces.dbf
    │   ├── ne_50m_admin_1_states_provinces.shx
    │   ├── ne_50m_admin_1_states_provinces.prj
    │   └── ...
    └── tl_2025_us_county/
        ├── tl_2025_us_county.shp
        ├── tl_2025_us_county.dbf
        ├── tl_2025_us_county.shx
        ├── tl_2025_us_county.prj
        └── ...
```

The `outputs/` and `figures/` folders are used to store reusable numerical outputs and generated figures. The scripts create these folders if they are not already present.

## Input data

Place the California--Nevada earthquake CSV file in:

```text
real_data/california_nevada_earthquake/data/data.csv
```

The CSV file must contain at least the following columns:

```text
latitude, longitude, depth, mag
```

If a `time` column is present, the fitting script sorts the events by time before fitting the models. If a `type` column is present, the script prints the event-type counts as part of the data summary.

The analysis uses the four columns:

```text
latitude
longitude
depth
mag
```

These variables are normalized to `[0,1]^4` before model fitting. The plotting script maps generated and held-out samples back to the original coordinate scale using the saved normalization files.

## Data description

Appendix C.2 analyzes a regional subset of the USGS earthquake catalog. Each event is represented as one observation in the four-dimensional space:

```text
(latitude, longitude, depth, magnitude)
```

Unlike the national earthquake analysis in Section 5.4, which aggregates events by day and treats each day as one point-pattern realization, this regional analysis is performed at the event level. Thus, the goal is to estimate a joint first-order intensity over spatial location and event characteristics.

The paper uses a California--Nevada regional subset with latitude and longitude ranges matching the region displayed in the maps. The plotting script uses the following longitude--latitude plotting box:

```text
longitude in [-124.41, -114.13]
latitude  in [32.53, 42.01]
```

## Software requirements

The scripts were run with Python 3 using the standard scientific Python stack. Required Python packages include:

```text
numpy
pandas
scipy
scikit-learn
matplotlib
certifi
geopandas
shapely
pyproj
rasterio
```

The Matrix/Tensor estimators require the local files:

```text
real_data/california_nevada_earthquake/code/Tucker_grouped.py
src/tensor_intensity_repro/regional/local_basis.py
src/tensor_intensity_repro/regional/sampling_local.py
```

The sliced Wasserstein and kernel baseline routines use:

```text
src/tensor_intensity_repro/regional/distance.py
src/tensor_intensity_repro/regional/kde.py
```

## Main scripts

There are two main scripts.

### 1. `code/CalNev_earthquake.py`

This script reads the regional earthquake CSV file, normalizes the four variables to `[0,1]^4`, fits the selected estimators, computes held-out sliced Wasserstein-2 distances, and optionally saves reusable outputs to `outputs/`.

By default, the selected methods are:

```python
METHODS_TO_RUN = [
    "tt_s4",
    "tt_s3",
    "tt_s2",
    "kde",
]
```

The script uses a train/test split of the normalized event-level data. Each fitted method generates a sample of the same size as the held-out test set, and the sliced Wasserstein-2 distance is computed between the generated sample and the held-out test sample.

The script contains the option:

```python
save_outputs = False
```

To save reusable outputs for the plotting script, set:

```python
save_outputs = True
```

before running `code/CalNev_earthquake.py`.

When outputs are saved, the script writes files to `outputs/`, including:

```text
earthquake_clean.csv
data.npy
train_min.npy
train_max.npy
denom.npy
X_train.npy
X_test.npy
X_tt_s2.npy
X_tt_s3.npy
X_tt_s4.npy
X_kde.npy
score_summary.csv
pairwise_relative_error_long.csv
pairwise_relative_error_matrix.csv
TT_s2.pkl
TT_s3.pkl
TT_s4.pkl
```

### 2. `code/plot_CalNev_earthquake_maps.py`

This script reads the saved arrays from `outputs/` and generates figures in `figures/`. It creates normalized two-dimensional heatmaps and California--Nevada longitude--latitude marginal intensity maps.

With the default plotting option including KIE, the plotting script expects the following files to exist in `outputs/`:

```text
train_min.npy
train_max.npy
X_test.npy
X_tt_s2.npy
X_tt_s3.npy
X_tt_s4.npy
X_kde.npy
```

The plotting script uses the following bundled shapefiles under `shapefiles/`:

```text
shapefiles/ne_50m_admin_1_states_provinces/ne_50m_admin_1_states_provinces.shp
shapefiles/tl_2025_us_county/tl_2025_us_county.shp
```

It saves figures to `figures/`, including:

```text
earthquake_heatmaps_lon_lat.png
earthquake_heatmaps_depth_mag.png
earthquake_ca_nv_marginal_maps_counties.png
```

## How to run

After installing the top-level requirements, run from the repository root:

```bash
python real_data/california_nevada_earthquake/code/CalNev_earthquake.py
```

Then run:

```bash
python real_data/california_nevada_earthquake/code/plot_CalNev_earthquake_maps.py
```

Alternatively, from inside the `code/` folder:

```bash
cd real_data/california_nevada_earthquake/code
python CalNev_earthquake.py
python plot_CalNev_earthquake_maps.py
```

Before running the plotting script, make sure that `save_outputs = True` was set in `CalNev_earthquake.py` and that the required `.npy` files were written to `outputs/`.

## Required shapefiles

The plotting script requires the bundled Natural Earth state/province layer
and Census county layer. They are already located inside:

```text
real_data/california_nevada_earthquake/shapefiles/
```

The required folders are:

```text
ne_50m_admin_1_states_provinces/
tl_2025_us_county/
```

Each shapefile folder should contain the `.shp`, `.dbf`, `.shx`, and `.prj` files at minimum. For example:

```text
ne_50m_admin_1_states_provinces.shp
ne_50m_admin_1_states_provinces.dbf
ne_50m_admin_1_states_provinces.shx
ne_50m_admin_1_states_provinces.prj
```

and similarly for the state and county shapefiles.

The county shapefile is used to draw California and Nevada county boundaries
and should contain standard fields such as `STATEFP` and `NAME`. The bundled
`tl_2025_us_county` layer contains the 75 counties in California and Nevada
(`STATEFP \in \{06, 32\}`), matching the plotting region. The full national
TIGER/Line county shapefile is available from the U.S. Census Bureau at
<https://www.census.gov/cgi-bin/geo/shapefiles/index.php?year=2025&layers=COUNTY>.

## Reproducibility settings

The fitting script sets a fixed random seed for Python and NumPy:

```python
SEED = 123
```

The train/test split is controlled by the split settings in `code/CalNev_earthquake.py`.

The default Matrix/Tensor settings include:

```python
n = 20
max_iterate = 10
threshold_s4 = 10
ranks_s4 = [5, 5, 5, 5]
ranks_s3 = [25, 25, 25]
```

The coordinate ordering is:

```text
0 = latitude
1 = longitude
2 = depth
3 = magnitude
```

The grouped structures used by the Matrix/Tensor estimators are specified directly in the fitting script.

## Relation to the paper

Appendix C.2 analyzes a regional California--Nevada subset of the USGS earthquake catalog. Each seismic event is treated as one observation in the four-dimensional event space formed by latitude, longitude, depth, and magnitude.

Since the true intensity function is not available for real data, the paper evaluates the fitted estimators using two complementary forms of evidence:

1. longitude--latitude marginal intensity maps, obtained by marginalizing over depth and magnitude;

2. sliced Wasserstein-2 distances comparing samples generated from each fitted estimator with held-out events in the full normalized four-dimensional space.

The empirical reference map is constructed from held-out events. The Matrix/Tensor estimators are compared with the kernel intensity estimator. The results in the paper show that the Matrix/Tensor estimators recover localized seismic features more clearly than the kernel estimator, which tends to oversmooth the intensity surface.

## Troubleshooting

If the plotting script cannot find counties or state boundaries, check that the shapefile folders contain the `.shp`, `.shx`, `.dbf`, `.prj`, and associated files, not only the `.shp` file.

## Citation/source note

The original earthquake records are publicly available from the U.S. Geological Survey Earthquake Catalog:

```text
https://earthquake.usgs.gov/earthquakes/search/
```

The exact filtered CSV bundled in `data/data.csv` should be used to reproduce the numerical and graphical results in the paper, since the online USGS catalog may change over time.
