"""Agile Octopus price forecast and EV charging planner (West Midlands).

Live demonstration of the gradient boosting model from the MSc dissertation
"Forecast-based smart EV charging on Agile Octopus prices".
Run locally with:  streamlit run app.py
"""
import datetime as dt
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src import fetch
from src.features import TZ, load_training, train_models
from src.forecast import make_forecast, slots_in_local_day
from src.schedule import plan, window

ROOT = Path(__file__).parent
KWH_PER_MILE = 0.328  # DESNZ 2026 conversion factor for an average battery-electric car

st.set_page_config(page_title="Agile EV charging forecast", layout="wide")


# ---------------------------------------------------------------- data access
def _sample_get(url, params=None):
    """Offline mode for testing: read saved API responses instead of the internet."""
    folder = Path(os.environ["AGILE_APP_SAMPLE"])
    name = "octopus.json" if "octopus" in url else "neso.json" if "neso" in url else "openmeteo.json"
    return json.loads((folder / name).read_text())


GET = _sample_get if os.environ.get("AGILE_APP_SAMPLE") else fetch._get


@st.cache_resource(show_spinner="Training the forecasting models (first visit only)...")
def get_models():
    return train_models(load_training(ROOT / "data" / "train.csv"))


@st.cache_data(ttl=1800, show_spinner="Fetching the latest prices and forecasts...")
def get_live():
    out, errors = {}, {}
    for name, fn in (("rates", fetch.agile_rates), ("neso", fetch.neso_embedded), ("weather", fetch.weather)):
        try:
            out[name] = fn(get=GET)
        except Exception as e:  # show a readable message instead of a crash
            errors[name] = f"{type(e).__name__}: {e}"
    out["fetched_at"] = pd.Timestamp.now(tz=TZ)
    return out, errors


# ---------------------------------------------------------------- page
st.title("When should I charge? Agile Octopus forecast for the West Midlands")
st.caption("A live demonstration from an MSc Data Science dissertation (University of Wolverhampton). "
           "Prices are forecast up to three days beyond the last published day, then the cheapest "
           "half-hours are picked for your charging window.")

models = get_models()
live, errors = get_live()
if errors:
    st.error("Some live data could not be fetched, so the forecast cannot be made right now.\n\n"
             + "\n".join(f"- **{k}**: {v}" for k, v in errors.items()))
    if st.button("Try again"):
        get_live.clear()
        st.rerun()
    st.stop()

table, info = make_forecast(models, live["rates"], live["neso"], live["weather"])
vat = info["vat"]
table["price"] = table["price_exc"] * vat
table["local"] = table.index.tz_convert(TZ)

for col, ts in info["gaps"].items():
    first, last = min(ts).tz_convert(TZ), max(ts).tz_convert(TZ)
    st.warning(f"Input `{col}` is missing for {len(ts)} half-hours ({first:%a %d %b %H:%M} to {last:%a %d %b %H:%M}); "
               "those half-hours have no forecast.")

# ---------------------------------------------------------------- driver settings
with st.sidebar:
    st.header("Your charging")
    plug = st.time_input("Plug-in time", dt.time(18, 0), step=1800)
    depart = st.time_input("Departure time", dt.time(7, 0), step=1800)
    unit = st.radio("Energy needed", ["kWh", "miles"], horizontal=True)
    if unit == "kWh":
        energy = st.number_input("kWh to add", 1.0, 100.0, 8.4, 0.1)
    else:
        miles = st.number_input("Miles to cover", 1.0, 400.0, 26.0, 1.0)
        energy = miles * KWH_PER_MILE
        st.caption(f"≈ {energy:.1f} kWh at {KWH_PER_MILE} kWh per mile")
    power = st.selectbox("Charger power", [3.6, 7.0, 11.0], index=1, format_func=lambda k: f"{k:g} kW")
    slot_kwh = power / 2

    # nights whose whole window has a price (published or forecast)
    have = table["price"].dropna().index
    today = pd.Timestamp.now(tz=TZ).date()
    nights = []
    for k in range(0, 5):
        d = today + dt.timedelta(days=k)
        w = window(d, plug, depart)
        if len(w) and w.isin(have).all() and w[0] >= pd.Timestamp.now(tz="UTC").floor("30min"):
            nights.append(d)
    if not nights:
        st.error("No upcoming window is fully covered by published or forecast prices.")
        st.stop()
    uses_fc = [table.loc[window(d, plug, depart), "published_exc"].isna().any() for d in nights]
    default = uses_fc.index(True) if True in uses_fc else 0
    night = st.selectbox("Plug-in day", nights, index=default,
                         format_func=lambda d: f"{d:%a %d %b}" + (" (forecast prices)" if uses_fc[nights.index(d)] else " (published prices)"))

# ---------------------------------------------------------------- results
slots = window(night, plug, depart)
res = plan(table["price"], slots, energy, slot_kwh)
if len(slots) * slot_kwh < energy:
    st.warning(f"The window is too short to add {energy:.1f} kWh at {power:g} kW; "
               "the plan charges in every half-hour and still falls short.")

src = table.loc[slots]
n_fc = int(src["published_exc"].isna().sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Planned cost", f"£{res['cost']['smart'] / 100:.2f}")
c2.metric("Charge immediately", f"£{res['cost']['immediate'] / 100:.2f}",
          f"plan saves £{(res['cost']['immediate'] - res['cost']['smart']) / 100:.2f}", delta_color="off")
c3.metric("Midnight timer", f"£{res['cost']['timer'] / 100:.2f}",
          f"plan saves £{(res['cost']['timer'] - res['cost']['smart']) / 100:.2f}", delta_color="off")
c4.metric("Half-hours using forecasts", f"{n_fc} of {len(slots)}")
st.caption("Costs use published prices where they exist and forecasts elsewhere, so they are estimates. "
           + ("VAT on household electricity is currently 0%." if abs(vat - 1) < 0.005 else f"Prices include VAT (×{vat:.2f})."))

# chart: last two published days and the forecast days
start = slots_in_local_day((info["published_until"].tz_convert(TZ) - pd.Timedelta(days=2)).date())[0]
view = table.loc[start:].reset_index(names="ts")
view["Source"] = view["published_exc"].notna().map({True: "Published", False: "Forecast"})
view["Charging"] = view["ts"].isin(res["smart"][res["smart"] > 0].index)
lines = alt.Chart(view.dropna(subset=["price"])).mark_line(interpolate="step-after").encode(
    x=alt.X("local:T", title=None),
    y=alt.Y("price:Q", title="p/kWh"),
    color=alt.Color("Source:N", scale=alt.Scale(domain=["Published", "Forecast"], range=["#1f77b4", "#ff7f0e"])),
    tooltip=[alt.Tooltip("local:T", format="%a %d %b %H:%M"), alt.Tooltip("price:Q", format=".2f"), "Source"])
bars = alt.Chart(view[view["Charging"]]).mark_bar(opacity=0.25, color="#2ca02c", width=6).encode(
    x="local:T", y=alt.Y("price:Q"))
st.altair_chart((bars + lines).properties(height=360), width="stretch")
st.caption("Green bars mark the half-hours chosen for your charge.")

chosen = res["smart"][res["smart"] > 0].sort_index()
plan_tbl = pd.DataFrame({
    "Time": chosen.index.tz_convert(TZ).strftime("%a %d %b %H:%M"),
    "kWh": chosen.values.round(2),
    "Price (p/kWh)": table.loc[chosen.index, "price"].values.round(2),
    "Source": table.loc[chosen.index, "published_exc"].notna().map({True: "Published", False: "Forecast"}).values,
})
st.subheader("Your charging plan")
st.dataframe(plan_tbl, hide_index=True, width="stretch")

st.download_button("Download the half-hourly forecast (CSV)",
                   table.loc[start:, ["published_exc", "forecast_exc", "horizon"]]
                   .assign(price_shown=table.loc[start:, "price"]).to_csv().encode(),
                   "agile_forecast.csv", "text/csv")

with st.expander("How this works and how far to trust it"):
    st.markdown(f"""
- **Model.** Gradient boosting (scikit-learn `HistGradientBoostingRegressor`), one model for each of
  1, 2 and 3 days ahead, trained on Agile West Midlands prices from 30 September 2024 to
  29 September 2026. Inputs: time of day, day of week and month; prices 1–3, 7 and 14 days earlier;
  NESO embedded wind and solar generation; Open-Meteo wind speed, solar radiation and cloud cover.
- **Published prices.** Octopus publishes the next day's prices at about 16:00, covering 23:00 to 23:00.
  Prices are published up to **{info['published_until'].tz_convert(TZ):%a %d %b %H:%M}**; every half-hour
  for the following three days is forecast, each with the 1-, 2- or 3-day model as far ahead as it lies.
- **Accuracy.** In the dissertation's walk-forward test (October 2025 to September 2026) the model's mean
  absolute error was about 3.1, 3.4 and 3.6 p/kWh at one, two and three days ahead. Those tests used
  *observed* wind, solar and weather. Here the model receives *forecasts* of them, so expect larger
  errors, especially on day 3. This page is a demonstration, not a validated result.
- **Saving.** Most of the saving from smart charging comes from avoiding the 16:00–19:00 peak, which a
  simple midnight timer also does. The forecast adds a smaller extra saving on top.
- **Prices without VAT.** The model works on prices without VAT, because VAT on household electricity
  changed from 5% to 0% on 1 October 2026; the VAT rate shown is taken from Octopus's latest prices.
- Not financial advice. Your own tariff, region and charger may differ.
""")

st.caption(
    f"Data fetched {live['fetched_at']:%a %d %b %H:%M} (refreshed every 30 minutes). "
    "Prices: Octopus Energy Agile Octopus, region E (West Midlands). "
    "Embedded wind and solar forecasts: National Energy System Operator, NESO Open Data Licence. "
    "[Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0.")
