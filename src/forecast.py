"""Turn live data into half-hourly price forecasts for the next three days."""
import numpy as np
import pandas as pd

from .features import HORIZONS, INPUTS, TZ, build_features, feature_names, local_dates


def slots_in_local_day(day) -> pd.DatetimeIndex:
    start = pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    return pd.date_range(start, end, freq="30min", inclusive="left")


def last_complete_day(prices: pd.Series):
    """Latest local date whose every half-hour has a published price."""
    days = sorted(set(local_dates(prices.index)), reverse=True)
    for day in days:
        if slots_in_local_day(day).isin(prices.index).all():
            return day
    raise ValueError("No complete day of published prices")


def make_forecast(models: dict, rates: pd.DataFrame, neso: pd.DataFrame, wx: pd.DataFrame):
    """Returns (table, info).

    table: one row per half-hour from the start of the published history to the end
    of the third forecast day, with columns
      published_exc  - Agile price without VAT where published
      forecast_exc   - model forecast without VAT (forecast days only)
      horizon        - days ahead of the last published day (1-3), 0 if published
      price_exc      - published where available, otherwise the forecast
    info: dict with the last published day, the VAT factor and any input gaps.
    """
    published = rates["exc_vat"]
    last_day = last_complete_day(published)
    # current VAT factor from the most recent published half-hours (1.0 while VAT is 0%)
    recent = rates.tail(48)
    nz = recent[recent["exc_vat"].abs() > 0.5]
    vat = float((nz["inc_vat"] / nz["exc_vat"]).median()) if len(nz) else 1.0

    target_days = [pd.Timestamp(last_day) + pd.Timedelta(days=h) for h in HORIZONS]
    end = slots_in_local_day(target_days[-1].date())[-1]
    grid = pd.date_range(published.index.min(), end, freq="30min", tz="UTC")
    frame = pd.DataFrame(index=grid)
    frame["price"] = published.reindex(grid)
    # keep only fully published days as history; drop any partial day after last_day
    frame.loc[local_dates(grid) > last_day, "price"] = np.nan
    inputs = pd.concat([neso, wx], axis=1, sort=True)
    frame = frame.join(inputs[INPUTS], how="left")

    frame["forecast_exc"] = np.nan
    frame["horizon"] = 0
    gaps = {}
    for h, day in zip(HORIZONS, target_days):
        idx = slots_in_local_day(day.date())
        X = build_features(frame, h).loc[idx, feature_names(h)]
        missing = X.columns[X.isna().any()].tolist()
        if missing:
            gaps[day.date()] = missing
        ok = X.notna().all(axis=1)
        if ok.any():
            frame.loc[idx[ok.values], "forecast_exc"] = models[h].predict(X[ok])
        frame.loc[idx, "horizon"] = h

    table = pd.DataFrame({
        "published_exc": published.reindex(grid),
        "forecast_exc": frame["forecast_exc"],
        "horizon": frame["horizon"],
    })
    table["price_exc"] = table["published_exc"].where(table["published_exc"].notna(), table["forecast_exc"])
    info = {"last_published_day": last_day, "vat": vat,
            "forecast_days": [d.date() for d in target_days], "gaps": gaps}
    return table, info
