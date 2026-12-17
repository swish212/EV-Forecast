# When should I charge? Agile Octopus forecast for the West Midlands

A Streamlit app with two tabs:

- **Live forecast** forecasts Agile Octopus electricity prices for the West Midlands (region E)
  up to three days beyond the last published day, and plans the cheapest half-hours to charge an
  electric car.
- **Look back at the test year** replays any night of the dissertation's test year
  (1 October 2025 to 29 September 2026) with the forecasts the model made at the time, and shows
  what the forecast plan, a midnight timer, charging immediately and perfect foresight would have
  cost on the prices actually charged, for that night and for the whole year.

It is a live demonstration of the gradient boosting model from the MSc Data Science dissertation
*Forecast-based smart EV charging on Agile Octopus prices* (Saheed, student 2538938,
University of Wolverhampton, 2026).

**Live app:** https://ev-forecast.streamlit.app/

## How it works

1. **Fetches live data** (no API keys needed):
   - Agile Octopus half-hourly prices from the Octopus Energy API (product `AGILE-24-10-01`, region E);
   - NESO's embedded wind and solar generation forecasts (up to 14 days ahead);
   - Open-Meteo's hourly forecast of wind speed, solar radiation and cloud cover at 52.55° N, 2.18° W.
2. **Forecasts prices.** Octopus publishes each day's prices at about 16:00, covering 23:00 to 23:00, so
   every half-hour after the last published price is forecast, up to three days ahead, using the model
   for the smallest horizon whose lagged price is already published. One `HistGradientBoostingRegressor` per horizon (1, 2 and 3 days ahead),
   trained when the app starts on Agile West Midlands prices from 30 September 2024 to
   29 September 2026 (`data/train.csv`). Settings: learning rate 0.1, 400 trees, 7 leaves,
   40 observations per leaf, early stopping off, random state 42. The inputs are the dissertation's
   Stage 2 features: time of day, day of week and month; prices 1–3, 7 and 14 days earlier and the
   origin day's mean and minimum; embedded wind and solar; wind speed, radiation and cloud cover.
3. **Plans charging.** For your plug-in time, departure time, energy and charger power, it picks the
   cheapest half-hours and compares the cost with charging immediately and with a midnight timer.

## The look-back tab

`data/backtest.csv` holds the walk-forward forecasts for every half-hour of the test year at one, two
and three days ahead: twelve monthly folds, each model trained only on data up to three days before
its test month, exactly as in Chapter 3 of the dissertation. It is made by `python make_backtest.py`
(about half a minute) so the app does not refit 36 models when it starts. Prices in this tab include
VAT at 5%, as charged at the time. With the default settings (the Commuter profile, two days ahead)
the yearly figures reproduce Table 4.6 of the dissertation to within about £1.

## How far to trust it

In the dissertation's walk-forward test (October 2025 to September 2026) the model's mean absolute
error was about 3.1, 3.4 and 3.6 p/kWh at one, two and three days ahead. Those tests used **observed**
wind, solar and weather; this app feeds the model **forecasts** of them, so live errors will be larger.
The app is a demonstration, not a validated result.

Prices are modelled without VAT, because VAT on household electricity in Great Britain changed from
5% to 0% on 1 October 2026. The training file includes VAT at 5% and is divided by 1.05; displayed
prices use the VAT rate in Octopus's latest published prices.

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests (use saved sample responses, no internet needed):

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

## Repository contents

| Path | What it is |
|---|---|
| `app.py` | The Streamlit page |
| `src/fetch.py` | Calls to the Octopus, NESO and Open-Meteo APIs |
| `src/features.py` | Feature building and model training, shared by training and live forecasting |
| `src/forecast.py` | Builds the live half-hourly forecast |
| `src/schedule.py` | Cheapest-slots charging scheduler and costing |
| `src/lookback.py` | Walk-forward test and costing for the look-back tab |
| `make_backtest.py` | Rebuilds `data/backtest.csv` |
| `data/backtest.csv` | Walk-forward forecasts for the test year, 1–3 days ahead (17,472 half-hours) |
| `data/train.csv` | Cleaned training data, 30 Sep 2024 to 29 Sep 2026 (35,040 half-hours) |
| `tests/` | Six automated tests using generated sample API responses and the saved test-year forecasts |

## Data sources and licences

- Prices: Octopus Energy, Agile Octopus published tariff rates.
- Embedded wind and solar: National Energy System Operator (NESO), NESO Open Data Licence.
- Weather: [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0 (Zippenfenig, 2023, doi:10.5281/zenodo.7970649).
- Training data: the same three sources, October 2024 to September 2026, as described in Chapter 3
  of the dissertation.

Not financial advice.
