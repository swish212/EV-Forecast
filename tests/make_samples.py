"""Build sample API responses shaped like the real Octopus, NESO and Open-Meteo replies,
dated around today, from the training data. Used only by the tests."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TZ = "Europe/London"


def build(folder: Path, published_until_tomorrow=True):
    folder.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "data" / "train.csv", index_col="ts_utc", parse_dates=["ts_utc"])
    today = pd.Timestamp.now(tz=TZ).normalize()
    last_pub = today + pd.Timedelta(days=1 if published_until_tomorrow else 0)
    start = (today - pd.Timedelta(days=22)).tz_convert("UTC")
    end_pub = (last_pub + pd.Timedelta(hours=23)).tz_convert("UTC")  # Agile days run 23:00 to 23:00
    end_all = (today + pd.Timedelta(days=15)).tz_convert("UTC")
    grid = pd.date_range(start, end_all, freq="30min", inclusive="left")
    # borrow a winter stretch of real data, laid onto the new dates
    src = d.loc["2025-11-20":].iloc[: len(grid)]
    s = pd.DataFrame(src.values, index=grid, columns=src.columns)
    pub = s.loc[: end_pub - pd.Timedelta(minutes=30), "import_p"] / 1.05  # ex-VAT, VAT now 0%
    res = [{"value_exc_vat": round(v, 4), "value_inc_vat": round(v, 4),
            "valid_from": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "valid_to": (t + pd.Timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "payment_method": None} for t, v in pub.iloc[::-1].items()]
    (folder / "octopus.json").write_text(json.dumps({"count": len(res), "next": None, "previous": None, "results": res}))
    fut = s.loc[today.tz_convert("UTC"):]
    loc = fut.index.tz_convert(TZ)
    recs = []
    for (t, l), (_, r) in zip(zip(fut.index, loc), fut.iterrows()):
        day = l.normalize()
        sp = int((t - day.tz_convert("UTC")) / pd.Timedelta(minutes=30)) + 1
        recs.append({"_id": len(recs) + 1, "DATE_GMT": t.strftime("%Y-%m-%dT00:00:00"), "TIME_GMT": t.strftime("%H:%M"),
                     "SETTLEMENT_DATE": day.strftime("%Y-%m-%dT00:00:00"), "SETTLEMENT_PERIOD": sp,
                     "EMBEDDED_WIND_FORECAST": int(r.wind_emb), "EMBEDDED_WIND_CAPACITY": 6600,
                     "EMBEDDED_SOLAR_FORECAST": int(r.solar_emb), "EMBEDDED_SOLAR_CAPACITY": 20000})
    (folder / "neso.json").write_text(json.dumps({"success": True, "result": {"records": recs, "total": len(recs)}}))
    hrs = pd.date_range((today - pd.Timedelta(days=1)).tz_convert("UTC").floor("D"), periods=8 * 24, freq="h", tz="UTC")
    w = s.reindex(hrs - pd.Timedelta(hours=1), method="nearest")
    (folder / "openmeteo.json").write_text(json.dumps({"latitude": 52.55, "longitude": -2.18, "timezone": "GMT",
        "hourly": {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in hrs],
                   "cloud_cover": w.cloud_pct.round().astype(int).tolist(),
                   "wind_speed_10m": w.wind_kmh.round(1).tolist(),
                   "shortwave_radiation": w.radiation_wm2.round(1).tolist()}}))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
