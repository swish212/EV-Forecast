import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import HORIZONS, TZ
from src.lookback import load_backtest, night, year
from src.schedule import fill, plan, window


def test_scheduler():
    import pandas as pd
    slots = pd.date_range("2026-02-03 18:00", periods=26, freq="30min", tz="UTC")
    prices = pd.Series(10.0, index=slots)
    k = fill(list(prices.sort_values(kind="stable").index), 8.4, 3.5)
    assert abs(k.sum() - 8.4) < 1e-9 and k.index[0] == slots[0]
    prices.iloc[5] = 1.0
    res = plan(prices, slots, 8.4, 3.5)
    assert res["smart"].loc[slots[5]] == 3.5
    assert res["cost"]["smart"] <= min(res["cost"]["immediate"], res["cost"]["timer"]) + 1e-9


def test_window_clock_change():
    w = window(dt.date(2025, 10, 25), dt.time(18), dt.time(7))   # clocks went back on 26 Oct 2025
    assert len(w) == 28 and w.tz_convert(TZ)[0].hour == 18


def test_lookback_reproduces_dissertation():
    bt = load_backtest(ROOT / "data" / "backtest.csv")
    assert len(bt) == 17472 and not bt.isna().any().any()
    mae = {h: (bt[f"forecast_h{h}"] - bt["actual"]).abs().mean() for h in HORIZONS}
    assert abs(mae[1] - 3.084) < 0.01 and abs(mae[2] - 3.455) < 0.01 and abs(mae[3] - 3.631) < 0.01  # Table A.2
    y = year(bt, dt.time(18), dt.time(7), 8.4, 3.5, 2)                     # Commuter, two days ahead
    assert y["nights"] == 363
    a = y["annual"]
    assert round(a["immediate"]) == 1121 and round(a["timer"]) == 556 and round(a["perfect"]) == 486   # Table 4.6
    assert abs(a["forecast"] - 513) <= 2
    one = night(bt, dt.date(2026, 2, 3), dt.time(18), dt.time(7), 8.4, 3.5, 2)
    assert one["cost"]["perfect"] <= one["cost"]["forecast"] + 1e-9
    assert abs(one["schedules"]["forecast"].sum() - 8.4) < 1e-9


def test_app_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.error) == 0, [e.value for e in at.error]
    labels = [m.label for m in at.metric]
    assert labels[:4] == ["Forecast plan", "Perfect foresight", "Midnight timer", "Charge immediately"]
    assert at.metric[0].value.startswith("£")
