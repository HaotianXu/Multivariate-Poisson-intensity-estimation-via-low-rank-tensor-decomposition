# Data dictionary

This file summarizes the variables used by the three real-data analyses.
Source-specific fields retained in the CSV files but not listed here are not
used by the estimators.

## National and California--Nevada earthquake data

Files:

- `real_data/usgs_national_earthquake/data/earthquake.csv`
- `real_data/california_nevada_earthquake/data/data.csv`

| Variable | Type | Unit / coding |
|---|---|---|
| `time` | ISO-8601 text | UTC date-time |
| `latitude` | floating point | decimal degrees north |
| `longitude` | floating point | decimal degrees east; west is negative |
| `depth` | floating point | kilometers |
| `mag` | floating point | reported earthquake magnitude |

Both analyses min--max normalize the four numeric variables before fitting.
The national analysis groups events by UTC calendar day; the regional
California--Nevada analysis treats rows as event-level observations. The
application READMEs document their filters and plotting domains.

## NOAA tornado data

File: `real_data/noaa_tornado/data/data.npy`

The file is a `float64` NumPy array with shape `(7832, 4)`. Columns are:

| Column | Variable | Unit |
|---:|---|---|
| 0 | starting longitude | decimal degrees east; west is negative |
| 1 | starting latitude | decimal degrees north |
| 2 | ending longitude | decimal degrees east; west is negative |
| 3 | ending latitude | decimal degrees north |

Rows are tornado events from 2020--2024 with complete start and end
coordinates. The fitting code reconstructs the array from the public NOAA
files and min--max normalizes each column before fitting.

## Saved arrays

Across the regional applications, `X_train.npy` and `X_test.npy` are
normalized observations, `X_tt_s*.npy` files are samples from Matrix/Tensor
fits, and `X_kde.npy` contains generated samples from the KIE baseline.
`train_min.npy`, `train_max.npy`, and `denom.npy` store the coordinate-wise
transformation back to the source scale.
