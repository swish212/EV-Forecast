"""Turn live data into half-hourly price forecasts for the three days after the last published price.

Octopus publishes each day's Agile prices at about 16:00, covering 23:00 to 23:00 UK time,
so the published prices usually stop at 23:00 rather than at midnight. Every half-hour after
the last published one is forecast, up to three days ahead. Each half-hour uses the model
for the smallest horizon h (1, 2 or 3 days) whose lagged price (same half-hour h days
earlier) is already published.
"""
import numpy as np
import pandas as pd

from .features import HORIZONS, INPUTS, TZ, build_features, feature_names

DAY = pd.Timedelta(days=1)
SLOT = pd.Timedelta(minutes=30)


def slots_in_local_day(day) -> pd.DatetimeIndex:
    start = pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")
    end = (pd.Timestamp(day) + DAY).tz_localize(TZ).tz_convert("UTC")
    return pd.date_range(start, end, freq="30min", inclusive="left")


def make_forecast(models: dict, rates: pd.DataFrame, neso: pd.DataFrame, wx: pd.DataFrame):
    """Returns (table, info).

    table: one row per half-hour from the start of the price history to three days after the
    last published price, with columns
      published_exc  - Agile price without VAT where published
      forecast_exc   - model forecast without VAT (unpublished half-hours only)
      horizon        - model used (1-3 days ahead), 0 where the price is published
      price_exc      - published where available, otherwise the forecast
    info: dict with the end of the published prices, the VAT factor and any input gaps.
    """
    published = rates["exc_vat"]
    pub_end = published.index.max() + SLOT          # first half-hour without a published price
    # current VAT factor from the most recent published half-hours (1.0 while VAT is 0%)
    recent = rates.tail(48)
    nz = recent[recent["exc_vat"].abs() > 0.5]
    vat = float((nz["inc_vat"] / nz["exc_vat"]).median()) if len(nz) else 1.0

    fc_end = pub_end + len(HORIZONS) * DAY
    grid = pd.date_range(published.index.min(), fc_end, freq="30min", tz="UTC", inclusive="left")
    frame = pd.DataFrame(index=grid)
    frame["price"] = published.reindex(grid)
    inputs = pd.concat([neso, wx], axis=1, sort=True)
    frame = frame.join(inputs[INPUTS], how="left")

    targets = grid[grid >= pub_end]
    # smallest h with the same half-hour h days earlier already published
    need = np.ceil(((targets - pub_end) + SLOT) / DAY).astype(int)
    frame["forecast_exc"] = np.nan
    frame["horizon"] = 0
    gaps = {}
    for h in HORIZONS:
        idx = targets[need == h]
        if len(idx) == 0:
            continue
        X = build_features(frame, h).loc[idx, feature_names(h)]
        ok = X.notna().all(axis=1)
        for col in X.columns[X.isna().any()]:
            gaps.setdefault(col, []).extend(idx[X[col].isna().values].tolist())
        if ok.any():
            frame.loc[idx[ok.values], "forecast_exc"] = models[h].predict(X[ok])
        frame.loc[idx, "horizon"] = h

    table = pd.DataFrame({
        "published_exc": published.reindex(grid),
        "forecast_exc": frame["forecast_exc"],
        "horizon": frame["horizon"],
    })
    table["price_exc"] = table["published_exc"].where(table["published_exc"].notna(), table["forecast_exc"])
    info = {"published_until": pub_end, "forecast_until": fc_end, "vat": vat, "gaps": gaps}
    return table, info
