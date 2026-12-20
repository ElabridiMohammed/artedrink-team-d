"""Why a 3-day window, "half" and a 6-day hold for the deal calendar? Rule in docs/decisions.md, 19 Dec 23:12.

    python -W ignore -m src.effects.why_window ../ArteDrink_Data

Bryza 5L and Monta 5L, Mohammedia wholesalers, the published calendar code (common.loo_days).
Agreement of the calendar with each wholesaler's own big orders, which are never used for its own calendar,
for other windows, holds and shares, one change at a time. Grouped results only: no customer id is written.
"""
import json, sys
import numpy as np, pandas as pd
from .common import OUT, load
from .nir import BARS, DAYS, SWITCH, System

FIVE = ["BRZ_500", "MNT_500"]
WINDOWS = [1, 3, 5, 7, 9, 11, 15, 21]
HOLDS = [0, 1, 2, 3, 4, 6, 8, 10, 14, 21, None]          # None = forever
SHARES = [1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4]
BUCKETS = [(1, 2), (3, 4), (5, 6), (7, 10), (11, 20), (21, 10 ** 6)]


def counts(S, k, window, loo=True):
    """Big orders over a centred window (n) and how many had the discount (d), customers x days, one pair per bar.
    loo=True leaves each customer's own orders out (the published calendar); loo=False gives the market, 1 x days."""
    ci, di = {c: i for i, c in enumerate(S.cust)}, {t: i for i, t in enumerate(DAYS)}
    g = S.L[(S.L["product"] == k) & S.L.CodeClient.isin(ci) & (S.L.QTE_PACK > 0) & (S.L.date >= DAYS[0]) & (S.L.date <= DAYS[-1])]
    out = []
    for bar in BARS[k]:
        h = g[g.bottles >= .99 * bar]
        n = np.zeros((len(S.cust), len(DAYS))); d = n.copy()
        i, t = h.CodeClient.map(ci).values, h.date.map(di).values
        np.add.at(n, (i, t), 1); np.add.at(d, (i, t), h.discounted.astype(int).values)
        if loo:
            roll = lambda a: np.apply_along_axis(lambda z: np.convolve(z, np.ones(window), "same"), 1, a.sum(0) - a)
        else:
            roll = lambda a: np.convolve(a.sum(0), np.ones(window), "same")[None, :]
        out.append((roll(n), roll(d)))
    return out


def state(n, d, share=.5, hold=6):
    """The published rule: deal on if at least `share` of the big orders seen had the discount; no order seen: keep the
    last state for up to `hold` days, then "no deal"."""
    st = np.where(n > 0, (d / np.maximum(n, 1) >= share).astype(float), np.nan)
    f = pd.DataFrame(st).T
    if hold is None:
        f = f.ffill()
    elif hold > 0:
        f = f.ffill(limit=hold)
    return f.fillna(0).T.values


def runs(mask):
    m = np.concatenate([[False], mask, [False]]).astype(int)
    dm = np.diff(m)
    return np.where(dm == 1)[0], np.where(dm == -1)[0]


def main(folder):
    L, _ = load(folder)
    S = System(L)
    late = np.arange(len(DAYS)) >= DAYS.get_loc(SWITCH)
    ci, di = {c: i for i, c in enumerate(S.cust)}, {t: i for i, t in enumerate(DAYS)}
    O = {}
    for k in FIVE:
        g = S.L[(S.L["product"] == k) & S.L.CodeClient.isin(ci) & (S.L.QTE_PACK > 0) & (S.L.date >= DAYS[0]) & (S.L.date <= DAYS[-1])]
        O[k] = g[g.bottles >= .99 * np.where(g.date >= SWITCH, BARS[k][1], BARS[k][0])]
    idx = {k: (O[k].CodeClient.map(ci).values, O[k].date.map(di).values) for k in FIVE}
    disc = np.concatenate([O[k].discounted.values.astype(bool) for k in FIVE])
    cid = np.concatenate([idx[k][0] for k in FIVE])

    cache = {}
    def pair(k, window):
        if (k, window) not in cache:
            cache[k, window] = counts(S, k, window)
        return cache[k, window]

    def cal(k, window=3, share=.5, hold=6):
        (n0, d0), (n1, d1) = pair(k, window)
        return np.where(late, state(n1, d1, share, hold), state(n0, d0, share, hold))

    for k in FIVE:
        assert np.array_equal(cal(k), S.live[k]), "copy of loo_days differs from the published one"

    def agree(**kw):
        return np.concatenate([cal(k, **kw)[idx[k]] > .5 for k in FIVE]) == disc

    # quiet day for an own order: no other wholesaler bought big within a day of it (the hold decides that day)
    n3 = {k: np.where(late, pair(k, 3)[1][0], pair(k, 3)[0][0]) for k in FIVE}
    quiet = np.concatenate([n3[k][idx[k]] == 0 for k in FIVE])

    C = len(S.cust)
    W = np.random.default_rng(61).multinomial(C, np.ones(C) / C, size=1000)
    Nc = np.bincount(cid, minlength=C).astype(float)
    def boot(ok, m=None):
        m = np.ones(len(ok), bool) if m is None else m
        A = np.bincount(cid[m], weights=ok[m].astype(float), minlength=C)
        N = np.bincount(cid[m], minlength=C).astype(float)
        return W @ A / np.maximum(W @ N, 1)

    lab = lambda v: "forever" if v is None else (round(v, 3) if isinstance(v, float) else v)
    res = {"big_orders_checked": {k: int(len(O[k])) for k in FIVE}, "own_orders_on_quiet_days": int(quiet.sum())}

    def scan(key, values, pub):
        oks = {lab(v): agree(**{key: v}) for v in values}
        pts = {v: float(ok.mean()) for v, ok in oks.items()}
        best = max(pts, key=pts.get)
        bp = boot(oks[lab(pub)])
        se = float((boot(oks[best]) - bp).std())
        rows = []
        for v in values:
            ok, dd = oks[lab(v)], boot(oks[lab(v)]) - bp
            row = {"value": lab(v), "agree": pts[lab(v)], "minus_published": pts[lab(v)] - pts[lab(pub)],
                   "low": float(np.quantile(dd, .05)), "high": float(np.quantile(dd, .95))}
            if key == "window":
                row["customer_days_with_orders_seen"] = float(np.mean([np.where(late, pair(k, v)[1][0], pair(k, v)[0][0])[S.active].__gt__(0).mean() for k in FIVE]))
            if key == "hold":
                row["agree_on_quiet_days"] = float(ok[quiet].mean())
                qd = boot(ok, quiet) - boot(oks[lab(pub)], quiet)
                row["quiet_minus_published_low"], row["quiet_minus_published_high"] = float(np.quantile(qd, .05)), float(np.quantile(qd, .95))
            rows.append(row)
        return {"rows": rows, "published": lab(pub), "best": best, "best_minus_published": pts[best] - pts[lab(pub)],
                "one_standard_error": se, "supported": bool(pts[best] - pts[lab(pub)] <= se)}

    res["window"] = scan("window", WINDOWS, 3)
    res["hold"] = scan("hold", HOLDS, 6)
    res["share"] = scan("share", SHARES, .5)

    # how each customer-day is decided with the published setting
    how = {}
    for k in FIVE:
        ev, held = [], []
        for n, _ in pair(k, 3):
            e = n > 0
            f = pd.DataFrame(np.where(e, 1.0, np.nan)).T.ffill(limit=6).T.values
            ev.append(e); held.append(~e & ~np.isnan(f))
        e, h = np.where(late, ev[1], ev[0]), np.where(late, held[1], held[0])
        for nm, m in {"all_years": S.active, "last_year": S.year}.items():
            how.setdefault(k, {})[nm] = {"orders_seen": float(e[m].mean()), "hold": float(h[m].mean()), "default_no_deal": float((~e & ~h)[m].mean())}
    res["how_days_are_decided"] = how

    # quiet spells: runs of days with no big order from the other wholesalers within a day
    spells = {b: {"spells": 0, "days": 0, "bounded": 0, "same_after": 0, "deal_after": 0} for b in BUCKETS}
    for k in FIVE:
        (n0, d0), (n1, d1) = pair(k, 3)
        n, d = np.where(late, n1, n0), np.where(late, d1, d0)
        st = d / np.maximum(n, 1) >= .5
        for i in range(C):
            a = np.where(S.active[i])[0]
            if not len(a):
                continue
            lo, hi = a.min(), a.max() + 1
            s, e = runs(n[i, lo:hi] == 0)
            for s_, e_ in zip(s, e):
                ln = e_ - s_
                b = next(b for b in BUCKETS if b[0] <= ln <= b[1])
                spells[b]["spells"] += 1; spells[b]["days"] += int(ln)
                if s_ > 0 and lo + e_ < hi:
                    before, after = st[i, lo + s_ - 1], st[i, lo + e_]
                    spells[b]["bounded"] += 1; spells[b]["same_after"] += int(before == after); spells[b]["deal_after"] += int(after)
    res["quiet_spells"] = [{"length": f"{b[0]}-{b[1]}" if b[1] < 10 ** 6 else f"{b[0]}+", **v,
                            "share_same_after": v["same_after"] / v["bounded"] if v["bounded"] else None,
                            "share_deal_after": v["deal_after"] / v["bounded"] if v["bounded"] else None} for b, v in spells.items()]

    # the market view: share of big orders with the discount over 3 days, per day (all wholesalers)
    hist = {}
    for k in FIVE:
        (n0, d0), (n1, d1) = counts(S, k, 3, loo=False)
        n, d = np.where(late, n1, n0)[0], np.where(late, d1, d0)[0]
        for nm, m in {"days_with_1_or_more": n >= 1, "days_with_3_or_more": n >= 3}.items():
            sh = d[m] / n[m]
            h, _ = np.histogram(sh, bins=np.linspace(0, 1, 11))
            hist.setdefault(k, {})[nm] = {"days": int(m.sum()), "counts_by_tenth": h.tolist(),
                                          "share_between_quarter_and_three_quarters": float(((sh > .25) & (sh < .75)).mean())}
    res["share_of_big_orders_discounted"] = hist

    # orders below the bar cannot get the deal: check
    below = {}
    for k in FIVE:
        g = S.L[(S.L["product"] == k) & S.L.CodeClient.isin(ci) & (S.L.QTE_PACK > 0) & (S.L.date >= DAYS[0]) & (S.L.date <= DAYS[-1])]
        bar = np.where(g.date >= SWITCH, BARS[k][1], BARS[k][0])
        lo_ = g.bottles < .99 * bar
        below[k] = {"orders_below_bar": int(lo_.sum()), "discounted_below_bar": float(g.discounted[lo_].mean()),
                    "orders_at_or_above_bar": int((~lo_).sum()), "discounted_at_or_above_bar": float(g.discounted[~lo_].mean())}
    res["below_the_bar"] = below

    # one example for the chart: last year, per day, big orders with and without the discount, and the calendar
    yr = (DAYS >= "2017-03-01") & (DAYS <= "2018-02-28")
    ex = {"first_day": str(DAYS[yr][0].date())}
    for k in FIVE:
        g = O[k][O[k].year]
        t = g.date.map(di).values
        dn = np.bincount(t[g.discounted.values.astype(bool)], minlength=len(DAYS))[yr]
        fu = np.bincount(t[~g.discounted.values.astype(bool)], minlength=len(DAYS))[yr]
        act = S.active[:, yr]
        live = np.where(act.sum(0) > 0, (S.live[k][:, yr] * act).sum(0) / np.maximum(act.sum(0), 1), np.nan)
        ex[k] = {"discounted": dn.tolist(), "full_price": fu.tolist(), "share_of_wholesalers_on_deal": [round(float(x), 3) for x in live]}
    res["example_last_year"] = ex

    (OUT / "why_window.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    print("orders checked", r["big_orders_checked"], "own orders on quiet days", r["own_orders_on_quiet_days"])
    for key in ("window", "hold", "share"):
        s = r[key]
        print(f"\n{key}: published {s['published']} best {s['best']} (+{100*s['best_minus_published']:.2f} pts) se {100*s['one_standard_error']:.2f} supported {s['supported']}")
        for x in s["rows"]:
            extra = ""
            if "customer_days_with_orders_seen" in x: extra = f" | days with orders seen {100*x['customer_days_with_orders_seen']:.0f}%"
            if "agree_on_quiet_days" in x: extra = f" | quiet days {100*x['agree_on_quiet_days']:.1f}% [{100*x['quiet_minus_published_low']:+.1f}, {100*x['quiet_minus_published_high']:+.1f}]"
            print(f"  {str(x['value']):8s} {100*x['agree']:.1f}%  vs ours {100*x['minus_published']:+.2f} [{100*x['low']:+.2f}, {100*x['high']:+.2f}]{extra}")
    print("\nhow decided", json.dumps(r["how_days_are_decided"]))
    for x in r["quiet_spells"]:
        print("spell", x["length"], "spells", x["spells"], "days", x["days"], "same after", x["share_same_after"], "deal after", x["share_deal_after"])
    print(json.dumps(r["share_of_big_orders_discounted"]))
    print(json.dumps(r["below_the_bar"]))
