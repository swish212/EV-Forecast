"""Look back at the dissertation's test year (October 2025 to September 2026).

`walk_forward` repeats the dissertation's expanding-window walk-forward test for the
Stage 2 gradient boosting model: twelve monthly folds, each trained on all data up to
three days before the test month begins. Its output is saved as data/backtest.csv
(run `python make_backtest.py`), so the app does not have to refit 36 models.

`night` and `year` cost the charging schedules for a chosen driver on the actual
prices of that period, as in Chapter 4 of the dissertation.
"""
import pandas as pd

from .features import HORIZONS, TRAIN_VAT, TZ, GB_PARAMS, build_features, feature_names, local_dates
from .schedule import fill, plan, window

TEST_START = pd.Timestamp("2025-10-01")
TEST_END = pd.Timestamp("2026-09-29")   # last test day (local date)
GAP_DAYS = 3


def walk_forward(train: pd.DataFrame) -> pd.DataFrame:
    """Forecasts for every test half-hour at each horizon, in p/kWh including VAT at 5%
    (the prices that applied during the test year)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    day = pd.to_datetime(pd.Series(local_dates(train.index), index=train.index))
    test = (day >= TEST_START) & (day <= TEST_END)
    out = pd.DataFrame({"actual": train.loc[test, "price"] * TRAIN_VAT})
    t = train.index
    for h in HORIZONS:
        X = build_features(train, h)[feature_names(h)]
        ok = X.notna().all(axis=1) & train["price"].notna()
        fc = pd.Series(index=out.index, dtype=float)
        for month in pd.period_range(TEST_START, TEST_END, freq="M"):
            t0 = month.start_time.tz_localize(TZ).tz_convert("UTC")          # test month, local clock
            t1 = (month + 1).start_time.tz_localize(TZ).tz_convert("UTC")
            fit = ok & (t <= t0 - pd.Timedelta(days=GAP_DAYS))               # training ends 3 days before
            rows = test & (t >= t0) & (t < t1)
            model = HistGradientBoostingRegressor(**GB_PARAMS).fit(X[fit], train.loc[fit, "price"])
            fc[t[rows]] = model.predict(X[rows]) * TRAIN_VAT
        out[f"forecast_h{h}"] = fc
    return out.round(4)


def load_backtest(path) -> pd.DataFrame:
    d = pd.read_csv(path, index_col="ts_utc", parse_dates=["ts_utc"])
    d.index = pd.DatetimeIndex(d.index, tz="UTC") if d.index.tz is None else d.index.tz_convert("UTC")
    return d


def nights(bt: pd.DataFrame, plug, depart) -> list:
    """Plug-in days whose whole charging window lies inside the test year."""
    days = pd.date_range(TEST_START, TEST_END).date
    return [d for d in days if len(w := window(d, plug, depart)) and w.isin(bt.index).all()]


def night(bt: pd.DataFrame, day, plug, depart, energy_kwh: float, slot_kwh: float, h: int) -> dict:
    """Schedules for one night. The forecast plan picks slots on the h-day-ahead forecast;
    every schedule is costed on the actual prices."""
    slots = window(day, plug, depart)
    actual = bt["actual"].reindex(slots)
    fc = bt[f"forecast_h{h}"].reindex(slots)
    base = plan(actual, slots, energy_kwh, slot_kwh)   # smart on actual prices = perfect foresight
    forecast = fill(list(fc.sort_values(kind="stable").index), energy_kwh, slot_kwh)
    cost = lambda k: float((k * actual).sum())
    sched = {"forecast": forecast, "perfect": base["smart"], "timer": base["timer"], "immediate": base["immediate"]}
    return {"slots": slots, "schedules": sched, "cost": {k: cost(v) for k, v in sched.items()},
            "mae": float((fc - actual).abs().mean())}


def year(bt: pd.DataFrame, plug, depart, energy_kwh: float, slot_kwh: float, h: int) -> dict:
    """Annual cost in pounds of each schedule over every night of the test year
    (mean nightly cost x 365, as in the dissertation)."""
    days = nights(bt, plug, depart)
    costs = pd.DataFrame([night(bt, d, plug, depart, energy_kwh, slot_kwh, h)["cost"] for d in days])
    return {"nights": len(days), "annual": (costs.mean() * 365 / 100).to_dict()}
