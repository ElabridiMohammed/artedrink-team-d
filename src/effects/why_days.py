"""Stop 2 of the "why" review: how we find deal days. Rule in docs/decisions.md, 19 Dec 20:37.

    python -W ignore -m src.effects.why_days ../ArteDrink_Data

(1) Accuracy of the calendar against each wholesaler's own big orders (never used for its own calendar).
(2) The published model with other calendar settings, one change at a time.
(3) The effect model's calendar against the calendar of Test 2 (arte_load.deal_days). (4) Bars found in promo_details.
"""
import json, sys
import numpy as np, pandas as pd
from .common import OUT, load
from .nir import BARS, DAYS, SWITCH, System, estimate, REF_STILL
from arte_load import deal_days, LAST_FULL_DAY

FIVE = ["BRZ_500", "MNT_500"]


def loo(L, k, customers, bar, window=3, carry=6, share=.5):
    """common.loo_days with the share as a setting (published: half)."""
    ci, di = {c: i for i, c in enumerate(customers)}, {t: i for i, t in enumerate(DAYS)}
    g = L[(L["product"] == k) & L.CodeClient.isin(ci) & (L.QTE_PACK > 0) & (L.date >= DAYS[0]) & (L.date <= DAYS[-1])]
    g = g[g.bottles >= .99 * bar]
    n = np.zeros((len(customers), len(DAYS))); d = n.copy()
    i, t = g.CodeClient.map(ci).values, g.date.map(di).values
    np.add.at(n, (i, t), 1); np.add.at(d, (i, t), g.discounted.astype(int).values)
    roll = lambda a: np.apply_along_axis(lambda z: np.convolve(z, np.ones(window), "same"), 1, a.sum(0) - a)
    n, d = roll(n), roll(d)
    st = np.where(n > 0, (d / np.maximum(n, 1) >= share).astype(float), np.nan)
    return pd.DataFrame(st).T.ffill(limit=carry).fillna(0).T.values


def calendar(S, **kw):
    late = np.arange(len(DAYS)) >= DAYS.get_loc(SWITCH)
    return {d: np.where(late, loo(S.L, d, S.cust, BARS[d][1], **kw), loo(S.L, d, S.cust, BARS[d][0], **kw)) for d in S.deals}


def weeks(S, live):
    """Weeks of last year with a 5L deal, just after one, or normal: same reading as the published 51-week strip."""
    v = np.maximum.reduce([live[k].mean(0) for k in FIVE])
    wk = DAYS - pd.to_timedelta(DAYS.weekday, unit="D")
    W = pd.DatetimeIndex(sorted(set(wk))); W = W[(W >= "2017-03-06") & (W <= "2018-02-19")]
    on = pd.Series(v).groupby(wk).mean().reindex(W).values
    past = pd.Series(v).rolling(S.after, min_periods=1).max().shift(1).fillna(0).groupby(wk).max().reindex(W).values
    st = np.where(on > .5, "on", np.where(past > .5, "after", "normal"))
    return {s: int((st == s).sum()) for s in ("on", "after", "normal")}


def accuracy(S, live):
    out = {}
    ci, di = {c: i for i, c in enumerate(S.cust)}, {t: i for i, t in enumerate(DAYS)}
    for k in FIVE:
        g = S.L[(S.L["product"] == k) & (S.L.QTE_PACK > 0) & (S.L.date >= DAYS[0]) & (S.L.date <= DAYS[-1])]
        g = g[g.bottles >= .99 * np.where(g.date >= SWITCH, BARS[k][1], BARS[k][0])]
        st = live[k][g.CodeClient.map(ci).values, g.date.map(di).values]
        for nm, m in {"all_years": np.ones(len(g), bool), "before_dec_2016": (g.date < SWITCH).values, "last_year": g.year.values}.items():
            a, b = st[m] > .5, g.discounted.values[m]
            po = float((a == b).mean()); pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
            out.setdefault(k, {})[nm] = {"big_orders": int(m.sum()), "agree": po, "kappa": (po - pe) / (1 - pe) if pe < 1 else None,
                                         "discounted_when_we_say_deal": float(b[a].mean()) if a.any() else None,
                                         "full_price_when_we_say_no_deal": float(1 - b[~a].mean()) if (~a).any() else None,
                                         "share_we_call_deal": float(a.mean())}
    return out


def bars(L, P):
    code = L.drop_duplicates("CODE_PRODUIT").set_index("CODE_PRODUIT")["product"]
    p = P[P.PAIEDPRODUCT_CODE.notna() & (P.market == "INDIRECT_MOH") & (P.BREAKPOINTTYPE != 2)].copy()
    p["product"] = p.PAIEDPRODUCT_CODE.map(code)
    p = p[p["product"].isin(list(BARS))]
    p["late"] = p.date >= SWITCH
    m = L[(L.market == "INDIRECT_MOH") & (L.QTE_PACK > 0)]
    bpp = (m.bottles / m.QTE_PACK).groupby([m["product"], m.date >= SWITCH]).median()
    out = {}
    for (k, late), g in p.groupby(["product", "late"]):
        tier = g.groupby("PROMO_CODE").MINIMUMVALUE.min() * bpp.get((k, late), np.nan)      # lowest tier of each code, in bottles
        rows = g.PROMO_CODE.map(tier)
        out.setdefault(k, {})["from_dec_2016" if late else "before_dec_2016"] = {
            "typed_in_nir_py": BARS[k][int(late)], "bars_found_bottles_by_share_of_deal_rows": {str(int(b)): float(s) for b, s in rows.value_counts(normalize=True).head(4).items()}}
    return out


def main(folder):
    L, P = load(folder)
    S = System(L)
    pub = calendar(S)
    assert all(np.array_equal(pub[d], S.live[d]) for d in S.deals), "copy of loo_days differs from the published one"
    res = {"accuracy": accuracy(S, pub), "bars": bars(L, P)}
    runs = {"published (3 days, half, kept 6)": {}, "window 1 day": {"window": 1}, "window 7 days": {"window": 7},
            "share two thirds": {"share": 2 / 3}, "kept 3 days": {"carry": 3}, "kept 14 days": {"carry": 14}}
    rows = []
    for nm, kw in runs.items():
        live = calendar(S, **kw); S.live = live
        e = estimate(S, FIVE, ["SLV_200"], REF_STILL, n=600, shifts=0, two_way=False)
        t = e["total"]
        rows.append({"setting": nm, "deal_day_share_last_year": float(np.maximum(live["BRZ_500"], live["MNT_500"])[S.year].mean()),
                     "weeks_last_year": weeks(S, live), "deal_days_only": e["during"], "plus_sel_va_2l": t,
                     "move_half_the_days": {"value": -t["value"] / 2, "low": -t["high"] / 2, "high": -t["low"] / 2},
                     "accuracy_all_years": {k: v["all_years"]["agree"] for k, v in accuracy(S, live).items()}})
    S.live = pub
    res["settings"] = rows
    cal = deal_days(L[L.date <= LAST_FULL_DAY], folder)
    res["two_calendars"] = {}
    for k in FIVE:
        c = cal[("INDIRECT_MOH", k)].reindex(index=S.cust, columns=DAYS).values
        m = S.active & ~np.isnan(c)
        a, b = S.live[k][m] > .5, c[m] > .5
        res["two_calendars"][k] = {"customer_days": int(m.sum()), "agree": float((a == b).mean()), "deal_share_effect_model": float(a.mean()), "deal_share_test2_model": float(b.mean())}
    (OUT / "why_days.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    print(json.dumps({k: r[k] for k in ("accuracy", "bars", "two_calendars")}, indent=1))
    k = lambda x: f"{x['value']:,.0f} [{x['low']:,.0f}, {x['high']:,.0f}]"
    for x in r["settings"]:
        print(f"{x['setting']:34s} deal days {100*x['deal_day_share_last_year']:.0f}% weeks {x['weeks_last_year']} | gain {k(x['deal_days_only'])} | move {k(x['move_half_the_days'])} | accuracy {x['accuracy_all_years']}")
