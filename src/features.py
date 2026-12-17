"""Feature building and model training for the walk-forward test (src/lookback.py).

The features are the same as in the dissertation notebook (Stage 2):
calendar terms on the local clock, Agile prices h, h+1, 7 and 14 days earlier,
the mean and minimum price of the origin day, embedded wind and solar
generation (NESO), and wind speed, solar radiation and cloud cover (Open-Meteo).

The training prices (Oct 2024 - Sep 2026) include VAT at 5%. They are divided by 1.05 for
modelling and the forecasts multiplied back, which leaves the gradient boosting forecasts
unchanged because the model's splits and leaf values scale with the target.
"""
import numpy as np
import pandas as pd

TZ = "Europe/London"
SLOTS_PER_DAY = 48
HORIZONS = (1, 2, 3)
TRAIN_VAT = 1.05  # VAT factor included in the training price file

CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]
WIND = ["wind_emb", "wind_kmh"]
SOLAR = ["solar_emb", "radiation_wm2", "cloud_pct"]
INPUTS = WIND + SOLAR

GB_PARAMS = dict(learning_rate=0.1, max_iter=400, max_leaf_nodes=7,
                 min_samples_leaf=40, early_stopping=False, random_state=42)


def local_dates(index: pd.DatetimeIndex) -> np.ndarray:
    return index.tz_convert(TZ).date


def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(TZ)
    hour = local.hour + local.minute / 60
    dow = local.dayofweek
    month = local.month
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
        "month_sin": np.sin(2 * np.pi * month / 12), "month_cos": np.cos(2 * np.pi * month / 12),
        "is_weekend": (dow >= 5).astype(int),
    }, index=index)


def price_features(price: pd.Series, h: int) -> pd.DataFrame:
    """Lagged prices for a forecast h days ahead. `price` must sit on a regular
    30-minute UTC grid (missing future prices as NaN)."""
    out = pd.DataFrame(index=price.index)
    for k in (h, h + 1, 7, 14):
        out[f"price_lag_{k}d"] = price.shift(SLOTS_PER_DAY * k)
    day = local_dates(price.index)
    daily = price.groupby(day)
    out["origin_day_mean"] = daily.transform("mean").shift(SLOTS_PER_DAY * h)
    out["origin_day_min"] = daily.transform("min").shift(SLOTS_PER_DAY * h)
    return out


def build_features(frame: pd.DataFrame, h: int) -> pd.DataFrame:
    """frame: 30-minute UTC grid with column `price` (p/kWh) and INPUTS."""
    X = pd.concat([calendar(frame.index), price_features(frame["price"], h), frame[INPUTS]], axis=1)
    return X


def feature_names(h: int) -> list:
    return CAL + [f"price_lag_{k}d" for k in (h, h + 1, 7, 14)] + ["origin_day_mean", "origin_day_min"] + INPUTS


def load_training(path) -> pd.DataFrame:
    d = pd.read_csv(path, index_col="ts_utc", parse_dates=["ts_utc"])
    d.index = pd.DatetimeIndex(d.index, tz="UTC") if d.index.tz is None else d.index.tz_convert("UTC")
    d["price"] = d.pop("import_p") / TRAIN_VAT
    return d


def train_models(train: pd.DataFrame) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    models = {}
    for h in HORIZONS:
        X = build_features(train, h)[feature_names(h)]
        ok = X.notna().all(axis=1)
        models[h] = HistGradientBoostingRegressor(**GB_PARAMS).fit(X[ok], train["price"][ok])
    return models
