# Appendix C.1 Real Data Application: NOAA Tornado Events

This folder contains the code and supporting files needed to reproduce the NOAA tornado real-data analysis reported in Appendix C.1 of the paper. The application uses tornado event records from the NOAA/NCEI Storm Events database for the years 2020--2024. Each tornado event is represented as a four-dimensional point using the start and end geographic coordinates:

\[
(\text{start longitude},\ \text{start latitude},\ \text{end longitude},\ \text{end latitude}).
\]

The analysis fits the Matrix/Tensor estimator \(\widehat{\lambda}_{\mathrm{Mat/Ten}}\) with \(s \in \{2,3,4\}\) and the kernel intensity estimator \(\widehat{\lambda}_{\mathrm{KIE}}\). In the code, the kernel intensity estimator is labeled as `kde` or `KDE`. The scripts compute held-out sliced Wasserstein-2 distances and produce marginal intensity maps for tornado start and end locations over the conterminous United States.

## Folder structure

The folder should have the following structure:

```text
real_data/noaa_tornado/
├── README.md
├── code/
│   ├── tornado.py
│   ├── plot_tornado_maps.py
│   ├── Tucker_grouped.py
│   └── (shared helpers are installed from `../../../src/tensor_intensity_repro/`)
├── data/
│   └── data.npy             (frozen 7,832 x 4 analysis matrix)
├── outputs/
├── figures/
└── shapefiles/
    ├── ne_110m_admin_0_countries/
    │   ├── ne_110m_admin_0_countries.shp
    │   ├── ne_110m_admin_0_countries.dbf
    │   ├── ne_110m_admin_0_countries.shx
    │   ├── ne_110m_admin_0_countries.prj
    │   └── ...
    └── ne_110m_admin_1_states_provinces/
        ├── ne_110m_admin_1_states_provinces.shp
        ├── ne_110m_admin_1_states_provinces.dbf
        ├── ne_110m_admin_1_states_provinces.shx
        ├── ne_110m_admin_1_states_provinces.prj
        └── ...
```

The `data/`, `outputs/`, and `figures/` folders are used to store downloaded data, reusable numerical outputs, and generated figures. The main data script creates these folders if they are not already present.

## Data

The main data script downloads NOAA/NCEI Storm Events detail files directly
from the public archive:

```text
https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/
```

The script reads the yearly Storm Events detail files for 2020--2024, keeps tornado records, and retains events with valid starting and ending coordinates. The resulting four variables are:

```text
start_lon
start_lat
end_lon
end_lat
```

Rows with missing values in these four coordinates are removed. The resulting data matrix has dimension \(D=4\). The coordinates are normalized to `[0,1]^4` before model fitting. The original coordinate scale is recovered in the plotting script using the saved normalization files.

With the script settings used for Appendix C.1, the retained dataset contains 7,832 tornado events. The retained counts by year are:

```text
2020: 1,253
2021: 1,536
2022: 1,384
2023: 1,522
2024: 2,137
```

The coordinate ranges before normalization are:

```text
longitude from -149.66 to -65.88
latitude  from 18.17 to 61.13
```

The fitted models and SW2 computations use the full retained four-dimensional coordinate data after normalization. The map visualizations are displayed over the conterminous U.S. plotting window specified in `plot_tornado_maps.py`:

```text
longitude in [-125.0, -66.5]
latitude  in [24.0, 49.5]
```

The bundled `data/data.npy` is an analysis-ready copy of the retained four-
coordinate matrix. The current fitting script rebuilds this matrix from the
NOAA files, so network access is required when re-running `code/tornado.py`.

## Software requirements

The scripts were run with Python 3 using the standard scientific Python stack. Required Python packages include:

```text
numpy
pandas
scipy
scikit-learn
matplotlib
requests
certifi
geopandas
shapely
pyproj
rasterio
```

The Matrix/Tensor estimators require the local files:

```text
code/Tucker_grouped.py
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

### 1. `code/tornado.py`

This script downloads and preprocesses the NOAA tornado data, fits the
selected estimators, computes held-out sliced Wasserstein-2 distances, and
optionally saves reusable outputs to `outputs/`.

By default, the selected methods are:

```python
METHODS_TO_RUN = [
    "tt_s4",
    "tt_s3",
    "tt_s2",
    "kde",
]
```

The script uses a train/test split of the normalized event-level data. The fitted methods generate samples of the same size as the held-out test set, and the sliced Wasserstein-2 distance is computed between the generated sample and the held-out test sample.

The script contains the option:

```python
save_outputs = False
```

To save reusable outputs for the plotting script, set:

```python
save_outputs = True
```

before running `code/tornado.py`.

When outputs are saved, the script writes files to `outputs/`, including:

```text
tornado_details_all.csv
tornado_ppp.csv
ppp.csv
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
relative_l2_error_long.csv
relative_l2_error_matrix.csv
TT_s2.pkl
TT_s3.pkl
TT_s4.pkl
```

### 2. `code/plot_tornado_maps.py`

This script reads the saved arrays from `outputs/` and generates figures in `figures/`. It creates normalized two-dimensional heatmaps and conterminous U.S. maps for the start-location and end-location marginal intensities.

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

The script uses local Natural Earth shapefiles stored under `shapefiles/`:

```text
shapefiles/ne_110m_admin_0_countries/ne_110m_admin_0_countries.shp
shapefiles/ne_110m_admin_1_states_provinces/ne_110m_admin_1_states_provinces.shp
```

It saves figures to `figures/`, including:

```text
heatmaps_pair_01.png
heatmaps_pair_23.png
conus_start_marginal_maps.png
conus_end_marginal_maps.png
```

## How to run

From the repository root, run:

```bash
python real_data/noaa_tornado/code/tornado.py
```

Then run:

```bash
python real_data/noaa_tornado/code/plot_tornado_maps.py
```

Alternatively, from inside the `code/` folder:

```bash
cd real_data/noaa_tornado/code
python tornado.py
python plot_tornado_maps.py
```

Before running the plotting script, make sure that `save_outputs = True` was set in `tornado.py` and that the required `.npy` files were written to `outputs/`.

## Required shapefiles

The plotting script requires Natural Earth shapefiles. Place the full shapefile folders inside:

```text
real_data/noaa_tornado/shapefiles/
```

The required folders are:

```text
ne_110m_admin_0_countries/
ne_110m_admin_1_states_provinces/
```

Each shapefile folder should contain the `.shp`, `.dbf`, `.shx`, and `.prj` files at minimum. For example:

```text
ne_110m_admin_0_countries.shp
ne_110m_admin_0_countries.dbf
ne_110m_admin_0_countries.shx
ne_110m_admin_0_countries.prj
```

and:

```text
ne_110m_admin_1_states_provinces.shp
ne_110m_admin_1_states_provinces.dbf
ne_110m_admin_1_states_provinces.shx
ne_110m_admin_1_states_provinces.prj
```

## Reproducibility settings

The script sets a fixed random seed for Python and NumPy:

```python
SEED = 123
```

The train/test split is controlled by the split settings in `code/tornado.py`.

The default Matrix/Tensor settings include:

```python
n = 20
max_iterate = 10
threshold_s4 = 10
ranks_s4 = [5, 5, 5, 5]
ranks_s3 = [25, 25, 25]
```

The grouped structures used by the Matrix/Tensor estimators are specified in the script. The coordinate ordering is:

```text
0 = start longitude
1 = start latitude
2 = end longitude
3 = end latitude
```

## Relation to the paper

Appendix C.1 analyzes NOAA tornado events from 2020--2024. Each tornado event is treated as one observation in the four-dimensional trajectory space formed by its start and end coordinates.

Since the true intensity function is not available for real data, the paper evaluates the fitted estimators using two complementary forms of evidence:

1. longitude--latitude marginal intensity maps for tornado starting locations and ending locations;

2. sliced Wasserstein-2 distances comparing samples generated from each fitted estimator with held-out tornado events in the full normalized four-dimensional space.

The empirical reference maps are constructed from held-out tornado events. The Matrix/Tensor estimators are compared with the kernel intensity estimator. The results in the paper show that the Matrix/Tensor estimators provide closer agreement with the held-out empirical distribution and recover localized spatial features more clearly than the kernel estimator, which tends to oversmooth the intensity surface.

## Citation/source note

The original tornado records are publicly available from the NOAA/NCEI Storm Events Database:

```text
https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/
```

The exact downloaded and filtered data used for the paper can be reproduced by running `code/tornado.py` with the same script settings and NOAA archive files available at the time of download.
