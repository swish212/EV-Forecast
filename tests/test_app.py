import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import fetch
from src.features import HORIZONS, load_training, train_models, feature_names, TZ
from src.forecast import make_forecast, slots_in_local_day
from src.schedule import fill, plan, window
from tests.make_samples import build


@pytest.fixture(scope="session")
def samples(tmp_path_factory):
    folder = tmp_path_factory.mktemp("samples")
    build(folder)
    def get(url, params=None):
        name = "octopus.json" if "octopus" in url else "neso.json" if "neso" in url else "openmeteo.json"
        return json.loads((folder / name).read_text())
    return folder, get


@pytest.fixture(scope="session")
def models():
    return train_models(load_training(ROOT / "data" / "train.csv"))


def test_parsers(samples):
    _, get = samples
    r = fetch.agile_rates(get=get); n = fetch.neso_embedded(get=get); w = fetch.weather(get=get)
    assert r.index.is_monotonic_increasing and r.index.tz is not None
    assert {"wind_emb", "solar_emb"} <= set(n.columns) and n.index.is_unique
    assert w.index.freq is not None or (w.index.to_series().diff().dropna() == pd.Timedelta("30min")).all()


def test_forecast_three_days(samples, models):
    _, get = samples
    table, info = make_forecast(models, fetch.agile_rates(get=get), fetch.neso_embedded(get=get), fetch.weather(get=get))
    assert not info["gaps"]
    for h, day in zip(HORIZONS, info["forecast_days"]):
        idx = slots_in_local_day(day)
        fc = table.loc[idx, "forecast_exc"]
        assert fc.notna().all() and fc.between(-30, 110).all(), (h, day)
    assert abs(info["vat"] - 1.0) < 1e-6


def test_scheduler():
    slots = pd.date_range("2026-12-15 18:00", periods=26, freq="30min", tz="UTC")
    prices = pd.Series(10.0, index=slots)
    k = fill(list(prices.sort_values(kind="stable").index), 8.4, 3.5)
    assert abs(k.sum() - 8.4) < 1e-9 and k.index[0] == slots[0]
    prices.iloc[5] = 1.0
    res = plan(prices, slots, 8.4, 3.5)
    assert res["smart"].loc[slots[5]] == 3.5
    assert res["cost"]["smart"] <= min(res["cost"]["immediate"], res["cost"]["timer"]) + 1e-9


def test_window_clock_change():
    import datetime as dt
    w = window(dt.date(2026, 10, 24), dt.time(18), dt.time(7))   # clocks go back on 25 Oct 2026
    assert len(w) == 28 and w.tz_convert(TZ)[0].hour == 18


def test_app_runs(samples):
    from streamlit.testing.v1 import AppTest
    os.environ["AGILE_APP_SAMPLE"] = str(samples[0])
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert len(at.error) == 0, [e.value for e in at.error]
    assert at.metric[0].value.startswith("£")
