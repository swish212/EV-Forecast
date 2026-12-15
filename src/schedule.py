"""Cheapest-slots charging scheduler, as in Section 3.8 of the dissertation."""
import pandas as pd

from .features import TZ


def window(plug_in_day, plug_in_time, depart_time) -> pd.DatetimeIndex:
    """Half-hour slots (UTC starts) from plug-in on `plug_in_day` to departure the next morning.
    If departure is later in the day than plug-in, it is taken as the same day."""
    a = pd.Timestamp.combine(plug_in_day, plug_in_time)
    b = pd.Timestamp.combine(plug_in_day, depart_time)
    if b <= a:
        b += pd.Timedelta(days=1)
    to_utc = lambda t: t.tz_localize(TZ, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")
    a, b = to_utc(a), to_utc(b)
    a = a.ceil("30min")
    b = b.floor("30min")
    return pd.date_range(a, b, freq="30min", inclusive="left")


def fill(order, energy_kwh: float, slot_kwh: float) -> pd.Series:
    """Give each slot in `order` up to `slot_kwh` until the energy is delivered."""
    kwh = pd.Series(0.0, index=pd.DatetimeIndex(order))
    left = energy_kwh
    for s in order:
        x = min(slot_kwh, left)
        kwh[s] = x
        left -= x
        if left <= 1e-9:
            break
    return kwh


def plan(prices: pd.Series, slots: pd.DatetimeIndex, energy_kwh: float, slot_kwh: float) -> dict:
    """Schedules for one charging window, all costed on the same `prices` (p/kWh).

    smart     - cheapest slots by price (ties go to the earliest slot)
    immediate - charge from plug-in onwards
    timer     - charge from 00:00 local time onwards
    """
    p = prices.reindex(slots)
    smart = fill(list(p.sort_values(kind="stable").index), energy_kwh, slot_kwh)
    immediate = fill(list(slots), energy_kwh, slot_kwh)
    local = slots.tz_convert(TZ)
    start_day = local[0].date()
    after_midnight = [s for s, l in zip(slots, local) if l.date() > start_day]
    timer = fill(after_midnight, energy_kwh, slot_kwh) if len(after_midnight) * slot_kwh >= energy_kwh - 1e-9 else immediate
    cost = lambda k: float((k * p).sum())
    return {"smart": smart, "immediate": immediate, "timer": timer,
            "cost": {"smart": cost(smart), "immediate": cost(immediate), "timer": cost(timer)}}
