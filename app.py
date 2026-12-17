"""Agile Octopus price forecast and EV charging planner (West Midlands).

Two tabs: a live forecast for the coming nights, and a look back at the dissertation's
test year (October 2025 to September 2026). Live demonstration of the gradient boosting model from the MSc dissertation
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
from src.lookback import load_backtest, nights as test_nights, night as test_night, year as test_year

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


SOURCES = {"rates": fetch.agile_rates, "neso": fetch.neso_embedded, "weather": fetch.weather}
STALE_LIMIT = pd.Timedelta(hours=6)   # how old a saved copy may be when a source is unavailable


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_source(name):
    """One source, cached for 30 minutes. A failure raises, so it is not cached."""
    return SOURCES[name](get=GET), pd.Timestamp.now(tz=TZ)


@st.cache_resource
def last_good():
    """The most recent successful download of each source, shared by all visitors."""
    return {}


def get_live():
    out, errors, stale = {}, {}, {}
    saved = last_good()
    with st.spinner("Fetching the latest prices and forecasts..."):
        for name in SOURCES:
            try:
                out[name], when = fetch_source(name)
                saved[name] = (out[name], when)
            except Exception as e:  # use the last good copy if it is recent, else report the error
                if name in saved and pd.Timestamp.now(tz=TZ) - saved[name][1] <= STALE_LIMIT:
                    out[name], stale[name] = saved[name]
                else:
                    errors[name] = f"{type(e).__name__}: {e}"
    out["fetched_at"] = pd.Timestamp.now(tz=TZ)
    return out, errors, stale


# ---------------------------------------------------------------- page
st.title("When should I charge? Agile Octopus forecast for the West Midlands")
st.caption("A demonstration from an MSc Data Science dissertation (University of Wolverhampton). "
           "**Look back**: replay any night of the dissertation's test year and see what the forecast plan would have "
           "cost. **Live forecast**: prices are forecast up to three days beyond the last published day, then the "
           "cheapest half-hours are picked for your charging window.")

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



def live_tab():
    models = get_models()
    live, errors, stale = get_live()
    if errors:
        busy = any("429" in v for v in errors.values())
        st.error("Some live data could not be fetched, so the forecast cannot be made right now."
                 + (" A data provider is limiting requests at the moment; this usually clears within a few minutes."
                    if busy else "") + "\n\n"
                 + "\n".join(f"- **{k}**: {v}" for k, v in errors.items())
                 + "\n\nThe **Look back at the test year** tab does not need live data and still works.")
        if st.button("Try again"):
            st.rerun()
        return
    for k, when in stale.items():
        st.info(f"The {k} data could not be refreshed just now, so the copy downloaded at {when:%H:%M} is used.")

    table, info = make_forecast(models, live["rates"], live["neso"], live["weather"])
    vat = info["vat"]
    table["price"] = table["price_exc"] * vat
    table["local"] = table.index.tz_convert(TZ)

    for col, ts in info["gaps"].items():
        first, last = min(ts).tz_convert(TZ), max(ts).tz_convert(TZ)
        st.warning(f"Input `{col}` is missing for {len(ts)} half-hours ({first:%a %d %b %H:%M} to {last:%a %d %b %H:%M}); "
                   "those half-hours have no forecast.")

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
        return
    uses_fc = [table.loc[window(d, plug, depart), "published_exc"].isna().any() for d in nights]
    default = uses_fc.index(True) if True in uses_fc else 0
    night = st.selectbox("Plug-in day (live forecast)", nights, index=default,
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



# ---------------------------------------------------------------- look-back tab
@st.cache_data(show_spinner=False)
def get_backtest():
    return load_backtest(ROOT / "data" / "backtest.csv")


@st.cache_data(show_spinner="Costing every night of the test year...")
def get_year(plug, depart, energy, slot_kwh, h):
    return test_year(get_backtest(), plug, depart, energy, slot_kwh, h)


AHEAD = {1: "1 day ahead", 2: "2 days ahead", 3: "3 days ahead"}
NAMES = {"forecast": "Forecast plan", "perfect": "Perfect foresight", "timer": "Midnight timer", "immediate": "Charge immediately"}


def lookback_tab():
    st.markdown("Replay any night of the dissertation's **test year (1 October 2025 to 29 September 2026)**. "
                "The forecasts are the ones the model made in the walk-forward test, trained only on data from "
                "before each test month, and every plan is costed on the prices that were actually charged. "
                "Use the sidebar to change the plug-in time, departure time, energy and charger.")
    bt = get_backtest()
    days = test_nights(bt, plug, depart)
    if not days:
        st.error("No night of the test year fits this charging window.")
        return
    c1, c2 = st.columns([1, 2])
    day = c1.date_input("Plug-in day", dt.date(2026, 2, 3), min_value=days[0], max_value=days[-1], format="DD/MM/YYYY")
    h = c2.radio("Forecast made", [1, 2, 3], index=1, horizontal=True, format_func=AHEAD.get,
                 help="How many days before the day it covers the forecast was made. Two days ahead is the "
                      "dissertation's main case.")
    if day not in days:
        st.error("The charging window for that day runs outside the test year. Pick another day.")
        return
    res = test_night(bt, day, plug, depart, energy, slot_kwh, h)
    slots, cost, sch = res["slots"], res["cost"], res["schedules"]
    if len(slots) * slot_kwh < energy:
        st.warning(f"The window is too short to add {energy:.1f} kWh at {power:g} kW; "
                   "every schedule charges in every half-hour and still falls short.")

    st.subheader(f"Night of {day:%A %d %B %Y}")
    m = st.columns(4)
    m[0].metric("Forecast plan", f"£{cost['forecast'] / 100:.2f}",
                f"£{(cost['timer'] - cost['forecast']) / 100:.2f} less than the timer", delta_color="off", delta_arrow="off")
    m[1].metric("Perfect foresight", f"£{cost['perfect'] / 100:.2f}",
                f"£{(cost['forecast'] - cost['perfect']) / 100:.2f} below the forecast plan", delta_color="off", delta_arrow="off")
    m[2].metric("Midnight timer", f"£{cost['timer'] / 100:.2f}")
    m[3].metric("Charge immediately", f"£{cost['immediate'] / 100:.2f}")
    picked = sch["forecast"][sch["forecast"] > 0].index
    best = sch["perfect"][sch["perfect"] > 0].index
    st.caption(f"All four plans are costed on the actual prices of that night. {len(picked.intersection(best))} of the "
               f"{len(picked)} half-hours the forecast picked were among the {len(best)} cheapest. The forecast's average "
               f"error over the window was {res['mae']:.2f} p/kWh. Prices include VAT at 5%, as charged at the time.")

    # chart: the plug-in day and the next day
    a = pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")
    b = (pd.Timestamp(day) + pd.Timedelta(days=2)).tz_localize(TZ).tz_convert("UTC")
    v = bt.loc[a:b - pd.Timedelta(minutes=30), ["actual", f"forecast_h{h}"]].rename(
        columns={"actual": "Actual price", f"forecast_h{h}": f"Forecast ({AHEAD[h]})"})
    v["local"] = v.index.tz_convert(TZ).tz_localize(None)
    long = v.melt("local", var_name="Series", value_name="p/kWh")
    lines = alt.Chart(long).mark_line(interpolate="step-after").encode(
        x=alt.X("local:T", title=None, axis=alt.Axis(format="%a %H:%M")), y=alt.Y("p/kWh:Q"),
        color=alt.Color("Series:N", scale=alt.Scale(range=["#1f77b4", "#ff7f0e"])),
        tooltip=[alt.Tooltip("local:T", format="%a %d %b %H:%M"), "Series", alt.Tooltip("p/kWh:Q", format=".2f")])
    marks = pd.DataFrame({"local": list(picked.tz_convert(TZ).tz_localize(None)) + list(best.tz_convert(TZ).tz_localize(None)),
                          "Plan": ["Forecast plan"] * len(picked) + ["Perfect foresight"] * len(best)})
    marks["p/kWh"] = list(bt.loc[picked, "actual"]) + list(bt.loc[best, "actual"])
    bars = alt.Chart(marks[marks.Plan == "Forecast plan"]).mark_bar(opacity=0.25, color="#2ca02c", width=6).encode(
        x="local:T", y="p/kWh:Q")
    dots = alt.Chart(marks[marks.Plan == "Perfect foresight"]).mark_point(shape="diamond", color="black", size=60, filled=True).encode(
        x="local:T", y="p/kWh:Q")
    window_rule = alt.Chart(pd.DataFrame({"start": [slots[0].tz_convert(TZ).tz_localize(None)],
                                          "end": [(slots[-1] + pd.Timedelta(minutes=30)).tz_convert(TZ).tz_localize(None)]})
                            ).mark_rect(opacity=0.06, color="grey").encode(x="start:T", x2="end:T")
    st.altair_chart((window_rule + bars + lines + dots).properties(height=360), width="stretch")
    st.caption("Grey band: the charging window. Green bars: half-hours chosen by the forecast plan. "
               "Black diamonds: the cheapest half-hours, which perfect foresight would have chosen.")

    rows = []
    for k in ("forecast", "perfect"):
        s = sch[k][sch[k] > 0].sort_index()
        rows += [{"Plan": NAMES[k], "Time": t.tz_convert(TZ).strftime("%a %d %b %H:%M"), "kWh": round(x, 2),
                  "Forecast (p/kWh)": round(bt.loc[t, f"forecast_h{h}"], 2),
                  "Actual (p/kWh)": round(bt.loc[t, "actual"], 2)} for t, x in s.items()]
    with st.expander("Half-hours chosen on this night"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("The whole test year with these settings")
    y = get_year(plug, depart, energy, slot_kwh, h)
    yr = pd.DataFrame({"Plan": [NAMES[k] for k in ("immediate", "timer", "forecast", "perfect")],
                       "£ per year": [y["annual"][k] for k in ("immediate", "timer", "forecast", "perfect")]})
    gap = y["annual"]["timer"] - y["annual"]["perfect"]
    kept = (y["annual"]["timer"] - y["annual"]["forecast"]) / gap if gap > 0.5 else float("nan")
    c1, c2 = st.columns([3, 2])
    c1.altair_chart(alt.Chart(yr).mark_bar().encode(
        x=alt.X("£ per year:Q"), y=alt.Y("Plan:N", sort=None, title=None),
        color=alt.Color("Plan:N", legend=None, scale=alt.Scale(domain=list(yr["Plan"]), range=["#d62728", "#7f7f7f", "#2ca02c", "#000000"])),
        tooltip=["Plan", alt.Tooltip("£ per year:Q", format=",.0f")]).properties(height=180), width="stretch")
    c2.metric("Forecast plan saves against the timer", f"£{y['annual']['timer'] - y['annual']['forecast']:,.0f} a year")
    if kept == kept:
        c2.metric("Share of the possible saving kept", f"{kept:.0%}",
                  help="How much of the gap between the midnight timer and perfect foresight the forecast closes.")
    st.caption(f"Mean cost over the {y['nights']} nights of the test year, times 365, as in Chapter 4 of the dissertation. "
               "With the default settings (Commuter profile, two days ahead) this reproduces Table 4.6 to within about £1, "
               "the small difference coming from the scikit-learn version (see Appendix A).")


tab_back, tab_live = st.tabs(["Look back at the test year", "Live forecast"])
with tab_back:
    lookback_tab()
with tab_live:
    live_tab()
