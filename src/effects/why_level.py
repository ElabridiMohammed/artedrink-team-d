"""Stop 4 of the "why" review: the normal level (customer x quarter) and the calendar (weekday). Rule in docs/decisions.md, 19 Dec (stop 4).

    python -W ignore -m src.effects.why_level ../ArteDrink_Data

(1) The published model with other levels. (2) The published model with five more calendar controls from calendar_events.csv.
(3) Facts: 5L sales by weekday, by quarter, in Ramadan.
"""
import json, sys
import numpy as np, pandas as pd
from .common import OUT, load
from .nir import DAYS, System, estimate, REF_STILL
from arte_load import read

FIVE = ["BRZ_500", "MNT_500"]


class WithCalendar(System):
    """The published design plus calendar columns that are the same for every customer."""
    extra = None

    def design(self, live=None, shift=0):
        X = super().design(live, shift)
        return np.concatenate([X, np.broadcast_to(self.extra[None], (X.shape[0],) + self.extra.shape)], axis=2)


def calendar_columns(folder):
    e = read(folder, "calendar_events"); e["date"] = pd.to_datetime(e.date)
    d = pd.Series(DAYS)
    ram = np.zeros(len(DAYS), bool)
    for a, z in zip(e[e.event == "Ramadan start"].date.sort_values(), e[e.event == "Ramadan end"].date.sort_values()):
        ram |= ((d >= a) & (d <= z)).values
    hol = d.isin(e[~e.event.str.startswith("Ramadan")].date).values
    eid = e[e.event.str.startswith("Eid") & e.notes.str.contains("first day")].date
    pre = np.zeros(len(DAYS), bool)
    for x in eid:
        pre |= ((d >= x - pd.Timedelta(days=7)) & (d < x)).values
    cols = {"days 1 to 3 of a month": (DAYS.day <= 3), "last 3 days of a month": (DAYS.day > DAYS.days_in_month - 3), "Ramadan": ram, "public holiday": hol, "7 days before Eid": pre}
    return np.stack([np.asarray(v, float) for v in cols.values()], 1), list(cols), {k: int(np.asarray(v).sum()) for k, v in cols.items()}


def one(S, n=600):
    e = estimate(S, FIVE, ["SLV_200"], REF_STILL, n=n, shifts=0, two_way=False)
    t = e["total"]
    return {"deal_days_only": e["during"], "plus_weeks_after": e["own_brand"], "plus_sel_va_2l": t, "move_half_the_days": {"value": -t["value"] / 2, "low": -t["high"] / 2, "high": -t["low"] / 2}}


def facts(S, ram):
    g = S.L[S.L["product"].isin(FIVE)]
    wd = g.groupby(g.date.dt.dayofweek).net.sum()
    q = g[g.date < "2018-01-01"].groupby(g.date.dt.quarter).net.sum()
    daily = pd.Series(S.y(FIVE).sum(0), index=DAYS)
    return {"share_of_5l_sales_by_weekday_monday_first": [float(x) for x in (wd / wd.sum()).reindex(range(7), fill_value=0)],
            "share_of_5l_sales_by_quarter_2015_to_2017": [float(x) for x in (q / q.sum()).reindex(range(1, 5))],
            "5l_sales_per_day_ramadan_against_other_days": float(daily[ram].mean() / daily[~ram].mean())}


def main(folder):
    L, _ = load(folder)
    res = {"levels": {}}
    per = lambda f: pd.PeriodIndex(DAYS, freq=f).factorize()[0]
    for nm, q in {"one level per customer": np.zeros(len(DAYS), int), "customer x quarter (published)": per("Q"), "customer x month": per("M"), "customer x 60 days": np.arange(len(DAYS)) // 60}.items():
        S = System(L); S.q = q
        res["levels"][nm] = one(S)
    C, names, counts = calendar_columns(folder)
    W = WithCalendar(L); W.extra = C
    res["with_calendar_controls"] = {"controls": names, "days_marked": counts, **one(W)}
    res["facts"] = facts(System(L), C[:, names.index("Ramadan")] > 0)
    (OUT / "why_level.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    k = lambda x: f"{x['value']:,.0f} [{x['low']:,.0f}, {x['high']:,.0f}]"
    for nm, x in r["levels"].items():
        print(f"{nm:32s} gain {k(x['deal_days_only'])} | total {k(x['plus_sel_va_2l'])} | move {k(x['move_half_the_days'])}")
    x = r["with_calendar_controls"]
    print(f"{'+ calendar controls':32s} gain {k(x['deal_days_only'])} | total {k(x['plus_sel_va_2l'])} | move {k(x['move_half_the_days'])}", x["days_marked"])
    print(json.dumps(r["facts"], indent=1))
