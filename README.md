# When should I charge? Agile Octopus forecasts for the West Midlands

A Streamlit app that replays the test year of the MSc Data Science dissertation
*Forecast-based smart EV charging on Agile Octopus prices* (Saheed, student 2538938,
University of Wolverhampton, 2026).

Pick any night from 1 October 2025 to 29 September 2026, a forecast horizon (one, two or three
days ahead) and your charging settings. The app shows what charging on the model's forecast would
have cost on the prices actually charged that night, compared with a midnight timer, charging
immediately and perfect foresight, and the same comparison over the whole test year.

**Live app:** https://ev-forecast.streamlit.app/

## How it works

1. **Forecasts.** `data/backtest.csv` holds the forecasts of the Stage 2 gradient boosting model
   (`HistGradientBoostingRegressor`: learning rate 0.1, 400 trees, 7 leaves, 40 observations per leaf,
   early stopping off, random state 42) for every half-hour of the test year at one, two and three
   days ahead. They come from the dissertation's expanding-window walk-forward test: twelve monthly
   folds, each model trained only on data up to three days before its test month. The inputs are
   time of day, day of week and month; Agile prices h, h+1, 7 and 14 days earlier and the origin
   day's mean and minimum; NESO embedded wind and solar generation; and Open-Meteo wind speed, solar
   radiation and cloud cover.
2. **Charging plans.** For the chosen plug-in time, departure time, energy and charger power, the
   forecast plan takes the half-hours the forecast ranks cheapest; perfect foresight takes the
   half-hours that were actually cheapest; the timer charges from 00:00; and immediate charging starts
   at plug-in. All four are costed on the actual prices, which include VAT at 5% as charged at the time.
3. **The whole year.** The yearly cost of each plan is the mean nightly cost over the 363 nights of
   the test year, times 365, as in Chapter 4 of the dissertation. With the default settings (the
   Commuter profile, two days ahead) it reproduces Table 4.6 to within about £1.

To rebuild `data/backtest.csv` from `data/train.csv` (about half a minute):

```bash
python make_backtest.py
```

## How far to trust it

The forecasts use **observed** wind, solar and weather, as in the dissertation, so the savings are an
upper bound on what forecasts of those inputs would achieve. Costs are for one household on the
Agile tariff in the West Midlands. Not financial advice.

## Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests (no internet needed):

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

## Repository contents

| Path | What it is |
|---|---|
| `app.py` | The Streamlit page |
| `src/features.py` | Feature building and model settings |
| `src/lookback.py` | Walk-forward test and costing of each night and of the whole year |
| `src/schedule.py` | Charging windows, cheapest-slots scheduler and costing |
| `make_backtest.py` | Rebuilds `data/backtest.csv` |
| `data/train.csv` | Cleaned data, 30 Sep 2024 to 29 Sep 2026 (35,040 half-hours) |
| `data/backtest.csv` | Walk-forward forecasts for the test year, 1–3 days ahead (17,472 half-hours) |
| `tests/` | Four automated tests |
| `analysis/` | The dissertation's analysis notebook and raw data |

## Data sources and licences

- Prices: Octopus Energy, Agile Octopus published tariff rates.
- Embedded wind and solar: National Energy System Operator (NESO), NESO Open Data Licence.
- Weather: [Open-Meteo.com](https://open-meteo.com/), CC BY 4.0 (Zippenfenig, 2023, doi:10.5281/zenodo.7970649).

Not financial advice.
