# Section 5.4 Real Data Application: USGS Earthquakes in the Conterminous United States

This folder contains the code and data files needed to reproduce the real-data analysis in Section 5.4 of the paper. The application uses earthquake records from the U.S. Geological Survey (USGS) Earthquake Catalog and treats each calendar day as one point-pattern realization in a four-dimensional attribute space: latitude, longitude, depth, and magnitude.

The two main scripts are:

- `code/plot-Section5.4.py`: fits the Matrix/Tensor estimators and the kernel intensity estimator (KIE), then generates the longitude--latitude marginal intensity maps for Section 5.4. It also uses local shapefiles for the CONUS map background.

- `code/sw2-Section5.4.py`: fits the estimators and computes the sliced Wasserstein-2 distance between samples generated from each fitted estimator and the held-out test data.

## Folder structure

The folder should have the following structure:

```text
real_data/usgs_national_earthquake/
├── README.md
├── code/
│   ├── plot-Section5.4.py
│   └── sw2-Section5.4.py
├── data/
│   └── earthquake.csv
├── shapefiles/
│   ├── ne_50m_admin_0_countries/
│   │   ├── ne_50m_admin_0_countries.shp
│   │   ├── ne_50m_admin_0_countries.shx
│   │   ├── ne_50m_admin_0_countries.dbf
│   │   └── ...
│   └── ne_50m_admin_1_states_provinces/
│       ├── ne_50m_admin_1_states_provinces.shp
│       ├── ne_50m_admin_1_states_provinces.shx
│       ├── ne_50m_admin_1_states_provinces.dbf
│       └── ...
└── figures/
```

The `figures/` folder stores the generated map. The sliced-Wasserstein script
prints its numerical summary to the terminal.

## Data

The input file is:

```text
data/earthquake.csv
```

The CSV file should contain the USGS earthquake catalog with at least the following columns:

```text
time, latitude, longitude, depth, mag
```

The scripts filter the data to the conterminous United States using geographic bounds consistent with the analysis in the paper. The four attributes used in the analysis are:

```text
latitude, longitude, depth, magnitude
```

Each attribute is normalized to `[0,1]` before estimation, so the estimators are fit on the normalized four-dimensional space `[0,1]^4`.

The code treats each calendar day as one point-pattern realization. Thus, the observations used by the estimators are daily point patterns, where each point corresponds to one earthquake event on that day.

## Date range

The analysis uses earthquake records over the date range described in Section 5.4 of the paper. The filtering step treats the ending date as an exclusive upper bound. Therefore, if the script is set to

```text
start_date = "1990-01-01"
end_date   = "2025-01-01"
```

then the retained records satisfy

```text
1990-01-01 <= date < 2025-01-01
```

which corresponds to including events through 2024-12-31.

To reproduce the numerical values reported in the paper, the date range in the scripts should match the date range used to create the bundled file `data/earthquake.csv`.

## Software requirements

The scripts were run with Python 3.10 using the Anaconda Python distribution on macOS. They are standard Python scripts and can also be run on Linux if the required dependencies are installed.

Required Python packages include:

```text
numpy
pandas
scipy
scikit-learn
matplotlib
geopandas
shapely
pyproj
contextily
rasterio
```

## Running the map script

From inside `real_data/usgs_national_earthquake/`, run:

```bash
python code/plot-Section5.4.py
```

This script fits the estimators on a training split of the daily point-pattern realizations and generates longitude--latitude marginal intensity maps. The displayed maps compare the fitted marginal intensities with an empirical reference map computed from held-out earthquake events.

The script uses local Natural Earth shapefiles in the `shapefiles/` folder to draw the U.S. boundary and state outlines. It also retrieves the CartoDB Positron basemap through `contextily`, so an exact map rerun requires internet access or a populated local tile cache. The resulting figure is saved under the `figures/` folder.

## Running the sliced Wasserstein script

From inside `real_data/usgs_national_earthquake/`, run:

```bash
python code/sw2-Section5.4.py
```

This script fits the estimators and evaluates them using a held-out sliced Wasserstein-2 comparison. For each fitted intensity estimator, the script generates samples from the fitted model and compares them with the held-out test events in the normalized four-dimensional space.

The sliced Wasserstein-2 distance is computed using random one-dimensional projections. Smaller values indicate closer agreement between the distribution of samples generated from the fitted estimator and the empirical held-out distribution.

## Main outputs

The plotting script produces a longitude--latitude marginal intensity figure and saves it under:

```text
figures/
```

The sliced Wasserstein script prints a summary of the form:

```text
=== SUMMARY: SW2 VS TEST SET (mean ± std over splits) ===
  Tucker_grouped(D=4,m=10,s=3) : SW2=...
  Tucker_grouped(D=4,m=10,s=2) : SW2=...
  Tucker_grouped(D=4,m=10,s=4) : SW2=...
  KIE(D=4) : SW2=...
  ...
```

These values correspond to the held-out distributional comparison reported in the Section 5.4 real-data table.

## Relation to the paper

Section 5.4 analyzes earthquake records in the conterminous United States using four attributes: latitude, longitude, depth, and magnitude. The catalog is aggregated at the daily level, and each day is treated as one realization of a point process on the normalized four-dimensional attribute space.

Since the true intensity function is not available for real data, the paper evaluates the fitted estimators using two complementary forms of evidence:

1. longitude--latitude marginal intensity maps, which visually compare the fitted spatial marginal intensities with the held-out empirical spatial distribution;

2. sliced Wasserstein-2 distances, which compare generated samples from each fitted estimator with the held-out test data in the full four-dimensional normalized attribute space.

The Matrix/Tensor estimators are compared with the kernel intensity estimator. The results reported in the paper show that the Matrix/Tensor estimators provide closer agreement with the held-out empirical distribution under the sliced Wasserstein-2 metric and recover localized spatial features more clearly in the longitude--latitude marginal maps.

## Citation/source note

The original earthquake records are publicly available from the U.S. Geological Survey Earthquake Catalog:

```text
https://earthquake.usgs.gov/earthquakes/search/
```

The exact filtered CSV bundled in `data/earthquake.csv` should be used to reproduce the numerical and graphical results in the paper, since the online USGS catalog may change over time.
