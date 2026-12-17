"""Agile Octopus EV charging: a look back at the dissertation's test year (West Midlands).

Replays any night from 1 October 2025 to 29 September 2026 with the forecasts the Stage 2
gradient boosting model made in the walk-forward test of the MSc dissertation
"Forecast-based smart EV charging on Agile Octopus prices", and costs each charging plan
on the prices actually charged.
Run locally with:  streamlit run app.py
"""
import datetime as dt
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.features import TZ
from src.lookback import load_backtest, nights as test_nights, night as test_night, year as test_year

ROOT = Path(__file__).parent
KWH_PER_MILE = 0.328  # DESNZ 2026 conversion factor for an average battery-electric car

st.set_page_config(page_title="Agile EV charging: test-year replay", layout="wide")

st.title("When should I charge? Agile Octopus forecasts for the West Midlands")
st.caption("A demonstration from an MSc Data Science dissertation (University of Wolverhampton). "
           "Replay any night of the test year and see what charging on the model's forecast would have cost, "
           "compared with a midnight timer, charging immediately and perfect foresight.")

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




# ---------------------------------------------------------------- look back at the test year
@st.cache_data(show_spinner=False)
def get_backtest():
    return load_backtest(ROOT / "data" / "backtest.csv")


@st.cache_data(show_spinner="Costing every night of the test year...")
def get_year(plug, depart, energy, slot_kwh, h):
    return test_year(get_backtest(), plug, depart, energy, slot_kwh, h)


AHEAD = {1: "1 day ahead", 2: "2 days ahead", 3: "3 days ahead"}
NAMES = {"forecast": "Forecast plan", "perfect": "Perfect foresight", "timer": "Midnight timer", "immediate": "Charge immediately"}


def lookback_tab():
    st.markdown("Pick any night of the dissertation's **test year (1 October 2025 to 29 September 2026)**. "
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

lookback_tab()

st.caption("Prices: Octopus Energy Agile Octopus, region E (West Midlands). "
           "Embedded wind and solar: National Energy System Operator, NESO Open Data Licence. "
           "[Weather data by Open-Meteo.com](https://open-meteo.com/), CC BY 4.0. Not financial advice.")
