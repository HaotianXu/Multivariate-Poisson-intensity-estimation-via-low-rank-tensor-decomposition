import re
import requests
import random
import ssl
import certifi
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from tensor_intensity_repro.regional.distance import sliced_wasserstein_2
from Tucker_grouped import Tucker, canonical_groups
from tensor_intensity_repro.regional.kde import kernel_density

# --------------------------------------------------
# Project paths
# --------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent

DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = ROOT_DIR / "figures"
SHAPEFILES_DIR = ROOT_DIR / "shapefiles"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# reproducibility
# --------------------------------------------------
SEED = 123
random.seed(SEED)
np.random.seed(SEED)

ssl._create_default_https_context = lambda: ssl.create_default_context(
    cafile=certifi.where()
)

# --------------------------------------------------
# settings
# --------------------------------------------------
years = range(2020, 2025)
base_dir = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
index_url = base_dir

test_size = 0.25
random_state = 100

n = 20
max_iterate = 10

save_outputs = False

# --------------------------------------------------
# choose methods to run
# --------------------------------------------------
METHODS_TO_RUN = [
    "tt_s4",
    "tt_s3",
    "tt_s2",
    "kde",
]

run_tt_s4 = "tt_s4" in METHODS_TO_RUN
run_tt_s3 = "tt_s3" in METHODS_TO_RUN
run_tt_s2 = "tt_s2" in METHODS_TO_RUN
run_kde = "kde" in METHODS_TO_RUN

# --------------------------------------------------
# Tucker settings
# --------------------------------------------------
s4_mode = "threshold"
threshold_s4 = 10
ranks_s4 = [5, 5, 5, 5]
ranks_s3 = [25, 25, 25]

clip_generated_to_unit_cube = True

# --------------------------------------------------
# helpers
# --------------------------------------------------
def find_detail_file_for_year(year, html_text):
    pattern = rf"StormEvents_details-ftp_v1\.0_d{year}_c\d{{8}}\.csv\.gz"
    matches = re.findall(pattern, html_text)
    if not matches:
        return None
    return max(matches)


def parse_damage(x):
    if pd.isna(x):
        return np.nan

    s = str(x).strip().upper()

    if s == "" or s == "0" or s == "0.00K":
        return 0.0

    m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*([KMB]?)", s)
    if m is None:
        return np.nan

    val = float(m.group(1))
    suffix = m.group(2)
    mult = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9}[suffix]

    return val * mult


def ef_to_int(x):
    if pd.isna(x):
        return np.nan

    s = str(x).strip().upper()
    m = re.fullmatch(r"EF([0-5])", s)

    if m:
        return int(m.group(1))

    return np.nan


def print_block(msg):
    print("\n" + "=" * 70)
    print(msg)
    print("=" * 70)


def maybe_clip_unit_cube(X, do_clip=True):
    X = np.asarray(X, dtype=float)
    if do_clip:
        X = np.clip(X, 0.0, 1.0)
    return X


def evaluate_intensity(model, X):
    """
    Evaluate an estimated intensity/density object on X.

    Tries the common interfaces:
    - model.compute(X)
    - model.evaluate(X)
    - model.density(X)
    - model.predict(X)
    - model(X)
    """
    X = np.asarray(X, dtype=float)

    if hasattr(model, "compute"):
        vals = model.compute(X)
    elif hasattr(model, "evaluate"):
        vals = model.evaluate(X)
    elif hasattr(model, "density"):
        vals = model.density(X)
    elif hasattr(model, "predict"):
        vals = model.predict(X)
    elif callable(model):
        vals = model(X)
    else:
        raise AttributeError(
            f"Model of type {type(model)} does not expose compute/evaluate/density/predict/call."
        )

    vals = np.asarray(vals, dtype=float).reshape(-1)

    if vals.shape[0] != X.shape[0]:
        raise ValueError(
            f"Intensity output has length {vals.shape[0]}, but X has {X.shape[0]} rows."
        )

    vals = np.maximum(vals, 1e-12)
    return vals


def relative_l2_error(lambda_1, lambda_2, eps=1e-12):
    """
    Relative L2 error:
        ||lambda_1(test) - lambda_2(test)||_2 / ||lambda_2(test)||_2
    """
    lambda_1 = np.asarray(lambda_1, dtype=float)
    lambda_2 = np.asarray(lambda_2, dtype=float)

    numerator = np.linalg.norm(lambda_1 - lambda_2)
    denominator = np.linalg.norm(lambda_2) + eps

    return numerator / denominator


# --------------------------------------------------
# NOAA
# --------------------------------------------------
print_block("Reading NOAA index")
resp = requests.get(index_url, timeout=30)
resp.raise_for_status()
html = resp.text

# --------------------------------------------------
# download tornado rows
# --------------------------------------------------
print_block("Downloading tornado rows")
frames = []

for year in years:
    fname = find_detail_file_for_year(year, html)

    if fname is None:
        print(f"[skip] no file found for {year}")
        continue

    url = base_dir + fname
    print(f"[read] {url}")

    df = pd.read_csv(url, compression="gzip", low_memory=False)
    df.columns = [c.lower() for c in df.columns]

    if "event_type" not in df.columns:
        print(f"[skip] event_type not found for {year}")
        continue

    tor = df[df["event_type"].astype(str).str.strip().str.lower() == "tornado"].copy()
    tor["source_file"] = fname
    tor["data_year"] = year

    frames.append(tor)

if not frames:
    raise ValueError("No tornado rows were loaded.")

tornado = pd.concat(frames, ignore_index=True)

keep_cols = [
    "event_id", "episode_id", "year", "month_name", "state", "state_fips",
    "cz_name", "cz_type", "cz_fips", "wfo", "begin_date_time", "end_date_time",
    "cz_timezone", "begin_lat", "begin_lon", "end_lat", "end_lon",
    "injuries_direct", "injuries_indirect", "deaths_direct", "deaths_indirect",
    "damage_property", "damage_crops", "tor_f_scale", "tor_length", "tor_width",
    "source", "event_narrative", "episode_narrative", "source_file", "data_year",
]
keep_cols = [c for c in keep_cols if c in tornado.columns]
tornado = tornado[keep_cols].copy()

for col in ["begin_date_time", "end_date_time"]:
    if col in tornado.columns:
        tornado[col] = pd.to_datetime(tornado[col], errors="coerce")

for col in [
    "begin_lat", "begin_lon", "end_lat", "end_lon",
    "injuries_direct", "injuries_indirect",
    "deaths_direct", "deaths_indirect",
    "tor_length", "tor_width",
]:
    if col in tornado.columns:
        tornado[col] = pd.to_numeric(tornado[col], errors="coerce")

if "damage_property" in tornado.columns:
    tornado["damage_property_num"] = tornado["damage_property"].map(parse_damage)

if "damage_crops" in tornado.columns:
    tornado["damage_crops_num"] = tornado["damage_crops"].map(parse_damage)

if "tor_f_scale" in tornado.columns:
    tornado["tor_f_scale_num"] = tornado["tor_f_scale"].map(ef_to_int)

required = [
    "begin_date_time",
    "begin_lon",
    "begin_lat",
    "end_lon",
    "end_lat",
]
ppp = tornado.dropna(subset=required).copy()

ppp = ppp.rename(
    columns={
        "begin_date_time": "time",
        "begin_lon": "start_lon",
        "begin_lat": "start_lat",
        "end_lon": "end_lon",
        "end_lat": "end_lat",
    }
)

ppp_cols = [
    "event_id", "time", "start_lon", "start_lat", "end_lon", "end_lat",
    "state", "cz_name", "cz_timezone", "tor_f_scale", "tor_f_scale_num",
    "tor_length", "tor_width", "deaths_direct", "injuries_direct",
    "damage_property_num", "source_file", "data_year",
]
ppp_cols = [c for c in ppp_cols if c in ppp.columns]
ppp = ppp[ppp_cols].copy()

if "time" in ppp.columns:
    ppp = ppp.sort_values("time").reset_index(drop=True)

if save_outputs:
    tornado.to_csv(OUTPUTS_DIR / "tornado_details_all.csv", index=False)
    ppp.to_csv(OUTPUTS_DIR / "tornado_ppp.csv", index=False)
    ppp.to_csv(OUTPUTS_DIR / "ppp.csv", index=False)

cols = ["start_lon", "start_lat", "end_lon", "end_lat"]
data_locations = ppp[cols].copy()
data = np.array(data_locations, dtype=float)


print("Number of tornado events:", data.shape[0])
print("Dimension D:", data.shape[1])
print("Coordinate ranges before normalization:")
print(pd.DataFrame(data, columns=cols).agg(["min", "max"]))
print("Years:", sorted(ppp["data_year"].unique()))
print("Number of events by year:")
print(ppp["data_year"].value_counts().sort_index())

if save_outputs:
    np.save(OUTPUTS_DIR / "data.npy", data)

train_min = data.min(axis=0)
train_max = data.max(axis=0)
denom = np.maximum(train_max - train_min, 1e-12)
data = (data - train_min) / denom

if save_outputs:
    np.save(OUTPUTS_DIR / "train_min.npy", train_min)
    np.save(OUTPUTS_DIR / "train_max.npy", train_max)
    np.save(OUTPUTS_DIR / "denom.npy", denom)

X_train, X_test = train_test_split(
    data,
    test_size=test_size,
    random_state=random_state,
)

N = X_test.shape[0]

if save_outputs:
    np.save(OUTPUTS_DIR / "X_train.npy", X_train)
    np.save(OUTPUTS_DIR / "X_test.npy", X_test)

# --------------------------------------------------
# initialize outputs
# --------------------------------------------------
TT_s4 = None
TT_s3 = None
TT_s2 = None
kde_model = None

X_tt_s4 = None
X_tt_s3 = None
X_tt_s2 = None
X_kde = None

sw2_tt_s4 = np.nan
sw2_tt_s3 = np.nan
sw2_tt_s2 = np.nan
sw2_kde = np.nan

# --------------------------------------------------
# s=4 singleton-group Tucker method
# --------------------------------------------------
if run_tt_s4:
    print_block("Fitting Tucker s=4 exact legacy path")

    if s4_mode == "threshold":
        TT_s4 = Tucker(
            n=n,
            X_train=X_train,
            max_iterate=max_iterate,
            groups=canonical_groups(4, 4),
            threshold=threshold_s4,
            s4_mode="threshold",
        )
    else:
        TT_s4 = Tucker(
            n=n,
            X_train=X_train,
            max_iterate=max_iterate,
            groups=canonical_groups(4, 4),
            ranks=ranks_s4,
            s4_mode="ranks",
        )

    X_tt_s4 = TT_s4.sample(N)
    X_tt_s4 = maybe_clip_unit_cube(X_tt_s4, clip_generated_to_unit_cube)

    sw2_tt_s4 = sliced_wasserstein_2(X_test, X_tt_s4)
    print("SW2(tt_s4) =", sw2_tt_s4)

    if save_outputs:
        np.save(OUTPUTS_DIR / "X_tt_s4.npy", X_tt_s4)
        with open(OUTPUTS_DIR / "TT_s4.pkl", "wb") as f:
            pickle.dump(TT_s4, f)
else:
    print("[skip] Tucker s=4")

# --------------------------------------------------
# s=3 grouped
# --------------------------------------------------
if run_tt_s3:
    print_block("Fitting Tucker s=3")

    TT_s3 = Tucker(
        n=n,
        X_train=X_train,
        max_iterate=max_iterate,
        ranks=ranks_s3,
        groups=[[0, 2], [1], [3]],
        grid_size_2d=60,
        random_seed=SEED,
    )

    X_tt_s3 = TT_s3.sample(N)
    X_tt_s3 = maybe_clip_unit_cube(X_tt_s3, clip_generated_to_unit_cube)

    sw2_tt_s3 = sliced_wasserstein_2(X_test, X_tt_s3)
    print("SW2(tt_s3) =", sw2_tt_s3)

    if save_outputs:
        np.save(OUTPUTS_DIR / "X_tt_s3.npy", X_tt_s3)
        with open(OUTPUTS_DIR / "TT_s3.pkl", "wb") as f:
            pickle.dump(TT_s3, f)
else:
    print("[skip] Tucker s=3")

# --------------------------------------------------
# s=2 grouped
# --------------------------------------------------
if run_tt_s2:
    print_block("Fitting Tucker s=2")

    TT_s2 = Tucker(
        n=n,
        X_train=X_train,
        max_iterate=max_iterate,
        groups=[[1, 3], [0, 2]],
        gamma_s2=10,
        grid_size_2d=160,
        random_seed=SEED,
    )

    X_tt_s2 = TT_s2.sample(N)
    X_tt_s2 = maybe_clip_unit_cube(X_tt_s2, clip_generated_to_unit_cube)

    sw2_tt_s2 = sliced_wasserstein_2(X_test, X_tt_s2)
    print("SW2(tt_s2) =", sw2_tt_s2)

    if save_outputs:
        np.save(OUTPUTS_DIR / "X_tt_s2.npy", X_tt_s2)
        with open(OUTPUTS_DIR / "TT_s2.pkl", "wb") as f:
            pickle.dump(TT_s2, f)
else:
    print("[skip] Tucker s=2")

# --------------------------------------------------
# KDE
# --------------------------------------------------
if run_kde:
    print_block("Fitting KDE")

    kde_model = kernel_density(X_train)

    X_kde = kde_model.kernel.resample(N).T
    X_kde = maybe_clip_unit_cube(X_kde, clip_generated_to_unit_cube)

    sw2_kde = sliced_wasserstein_2(X_test, X_kde)
    print("SW2(kde) =", sw2_kde)

    if save_outputs:
        np.save(OUTPUTS_DIR / "X_kde.npy", X_kde)
else:
    print("[skip] KDE")

# --------------------------------------------------
# summary: SW2
# --------------------------------------------------
score_rows = []

if run_tt_s4:
    score_rows.append({"method": "tt_s4", "sw2": float(sw2_tt_s4)})
if run_tt_s3:
    score_rows.append({"method": "tt_s3", "sw2": float(sw2_tt_s3)})
if run_tt_s2:
    score_rows.append({"method": "tt_s2", "sw2": float(sw2_tt_s2)})
if run_kde:
    score_rows.append({"method": "kde", "sw2": float(sw2_kde)})
score_df = pd.DataFrame(score_rows)

if len(score_df) > 0:
    score_df = score_df.sort_values("sw2").reset_index(drop=True)

    if save_outputs:
        score_df.to_csv(OUTPUTS_DIR / "score_summary.csv", index=False)

    print_block("Score summary")
    print(score_df)
else:
    print("No methods were run.")

# --------------------------------------------------
# pairwise relative L2 error between estimated intensities
# --------------------------------------------------
print_block("Pairwise relative L2 error between estimated intensities")

intensity_models = {}

if run_tt_s4 and TT_s4 is not None:
    intensity_models["tt_s4"] = TT_s4

if run_tt_s3 and TT_s3 is not None:
    intensity_models["tt_s3"] = TT_s3

if run_tt_s2 and TT_s2 is not None:
    intensity_models["tt_s2"] = TT_s2

if run_kde and kde_model is not None:
    intensity_models["kde"] = kde_model

lambda_hat_on_test = {}

for method_name, model in intensity_models.items():
    try:
        lambda_hat_on_test[method_name] = evaluate_intensity(model, X_test)
        print(f"[ok] evaluated intensity for {method_name}")
    except Exception as e:
        print(f"[skip] could not evaluate intensity for {method_name}: {e}")

relative_l2_rows = []
method_names = list(lambda_hat_on_test.keys())

for m1 in method_names:
    for m2 in method_names:
        relative_l2_rows.append(
            {
                "lambda_1": m1,
                "lambda_2": m2,
                "relative_l2_error": float(
                    relative_l2_error(
                        lambda_hat_on_test[m1],
                        lambda_hat_on_test[m2],
                    )
                ),
            }
        )

relative_l2_df = pd.DataFrame(relative_l2_rows)

if len(relative_l2_df) > 0:
    relative_l2_matrix = relative_l2_df.pivot(
        index="lambda_1",
        columns="lambda_2",
        values="relative_l2_error",
    )

    print(relative_l2_df)

    print_block("Relative L2 error matrix")
    print(relative_l2_matrix)

    if save_outputs:
        relative_l2_df.to_csv(OUTPUTS_DIR / "relative_l2_error_long.csv", index=False)
        relative_l2_matrix.to_csv(OUTPUTS_DIR / "relative_l2_error_matrix.csv")
else:
    print("No explicit intensity functions were available for relative L2 error.")
