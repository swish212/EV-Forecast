"""Live data from three public sources (no API keys needed).

* Octopus Energy: Agile Octopus half-hourly unit rates (product AGILE-24-10-01).
* NESO: embedded wind and solar forecasts, half-hourly, up to 14 days ahead.
* Open-Meteo: hourly weather forecast for the training location near Wolverhampton.

Each function returns a pandas object on a UTC index so that it lines up with
the training data.
"""
import time

import pandas as pd
import requests

from .features import TZ

TIMEOUT = 30
OCTOPUS_PRODUCT = "AGILE-24-10-01"
OCTOPUS_BASE = "https://api.octopus.energy/v1/products"
NESO_URL = "https://api.neso.energy/api/3/action/datastore_search"
NESO_RESOURCE = "db6c038f-98af-4570-ab60-24d71ebd0ae5"  # Embedded Solar and Wind Forecast
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
LAT, LON = 52.55, -2.18  # same point as the training weather file


RETRY_STATUS = {429, 500, 502, 503, 504}
WAITS = (2, 5, 10)  # seconds between attempts


def _get(url, params=None):
    """GET a JSON response. Busy or rate-limited replies (429, 5xx) are retried up to
    three times, waiting as the server asks (Retry-After) or 2, 5 and 10 seconds."""
    for attempt in range(len(WAITS) + 1):
        r = requests.get(url, params=params, timeout=TIMEOUT, headers={"User-Agent": "agile-ev-forecast"})
        if r.status_code not in RETRY_STATUS or attempt == len(WAITS):
            break
        wait = r.headers.get("Retry-After", "")
        time.sleep(min(float(wait), 30) if wait.replace(".", "", 1).isdigit() else WAITS[attempt])
    r.raise_for_status()
    return r.json()


def agile_rates(region: str = "E", days_back: int = 21, get=_get) -> pd.DataFrame:
    """Published Agile rates from `days_back` days ago to the latest available.
    Returns columns `exc_vat` and `inc_vat` (p/kWh), indexed by period start (UTC)."""
    tariff = f"E-1R-{OCTOPUS_PRODUCT}-{region}"
    url = f"{OCTOPUS_BASE}/{OCTOPUS_PRODUCT}/electricity-tariffs/{tariff}/standard-unit-rates/"
    start = (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=days_back)).strftime("%Y-%m-%dT%H:%MZ")
    params = {"period_from": start, "page_size": 1500}
    rows = []
    while url:
        js = get(url, params)
        rows += js["results"]
        url, params = js.get("next"), None
    if not rows:
        raise ValueError("Octopus returned no Agile rates")
    d = pd.DataFrame(rows)
    d["ts"] = pd.to_datetime(d["valid_from"], utc=True)
    d = d.drop_duplicates("ts").set_index("ts").sort_index()
    return d[["value_exc_vat", "value_inc_vat"]].rename(columns={"value_exc_vat": "exc_vat", "value_inc_vat": "inc_vat"})


def neso_embedded(get=_get) -> pd.DataFrame:
    """Latest NESO embedded wind and solar forecast (MW), indexed by period start (UTC).
    Timestamps are built from settlement date and period exactly as for the training data."""
    js = get(NESO_URL, {"resource_id": NESO_RESOURCE, "limit": 5000})
    recs = js["result"]["records"]
    if not recs:
        raise ValueError("NESO returned no embedded forecast records")
    d = pd.DataFrame(recs)
    date = pd.to_datetime(d["SETTLEMENT_DATE"]).dt.tz_localize(None).dt.normalize()
    midnight_utc = date.dt.tz_localize(TZ).dt.tz_convert("UTC")
    d["ts"] = midnight_utc + pd.to_timedelta((d["SETTLEMENT_PERIOD"].astype(int) - 1) * 30, unit="min")
    d = d.drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    out = pd.DataFrame({"wind_emb": pd.to_numeric(d["EMBEDDED_WIND_FORECAST"]),
                        "solar_emb": pd.to_numeric(d["EMBEDDED_SOLAR_FORECAST"])})
    return out


def weather(get=_get) -> pd.DataFrame:
    """Hourly Open-Meteo forecast, aligned the same way as the training data:
    labels moved back one hour and each value held across its two half-hours."""
    js = get(OPEN_METEO_URL, {
        "latitude": LAT, "longitude": LON, "timezone": "GMT",
        "hourly": "cloud_cover,wind_speed_10m,shortwave_radiation",
        "past_days": 1, "forecast_days": 7,
    })
    hr = js["hourly"]
    w = pd.DataFrame({"cloud_pct": hr["cloud_cover"], "wind_kmh": hr["wind_speed_10m"],
                      "radiation_wm2": hr["shortwave_radiation"]},
                     index=pd.to_datetime(hr["time"]).tz_localize("UTC"))
    w.index = w.index - pd.Timedelta(hours=1)
    grid = pd.date_range(w.index.min(), w.index.max() + pd.Timedelta(minutes=30), freq="30min", tz="UTC")
    return w.reindex(grid, method="ffill", tolerance=pd.Timedelta("1h"))
