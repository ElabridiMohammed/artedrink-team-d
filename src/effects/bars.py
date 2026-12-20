"""What happened when a bar moved: the December 2016 pack change, DIRECT's 5L raises, and the basket's five changes."""
import numpy as np
import pandas as pd
from .common import KEY, LAST_FULL_DAY, UNIT, loo_days, matrix, rng90
from .nir import DAYS, draws

NAMES = {"BRZ_500": "Bryza 5L", "MNT_500": "Monta 5L", "PRL_100": "Perlis 1L", "SLV_200": "Sel Va 2L"}
ERAS = {"before": ("2015-06-01", "2016-11-30"), "after": ("2016-12-05", "2018-02-28")}
EXP = {("BRZ_500", "before"): 10, ("BRZ_500", "after"): 20, ("MNT_500", "before"): 10, ("MNT_500", "after"): 22,
       ("PRL_100", "before"): 60, ("PRL_100", "after"): 60}


def era_cells(L, cust, k, bar, a, z, state_bar=None):
    """Per customer: big orders and net sales on live and other days, and the number of such days."""
    days = DAYS[(DAYS >= a) & (DAYS <= z)]
    st = loo_days(L, k, cust, DAYS, state_bar or bar)[:, (DAYS >= a) & (DAYS <= z)]
    g = L[(L["product"] == k) & (L.QTE_PACK > 0)]
    big = matrix(g.assign(one=1.0), cust, days, "one", g.bottles >= .99 * bar)
    net = matrix(g, cust, days, "net")
    on, off = st == 1, st == 0
    return np.stack([(big * off).sum(1), (big * on).sum(1), (net * off).sum(1), (net * on).sum(1), off.sum(1), on.sum(1)], 1), g, st


def rates(c):
    """c [..., 6] summed over customers -> happen-anyway, sales lift."""
    bo, bl, vo, vl, O, N = np.moveaxis(c, -1, 0)
    with np.errstate(all="ignore"):
        return np.stack([(bo / O) / (bl / N), (vl / N) / (vo / O) - 1], -1)


def december_2016(L, n=2000, seed=5, bars=EXP, eras=ERAS):
    M = L[(L.market == "INDIRECT_MOH") & (L.CodeClient != KEY)]
    cust = sorted(M[M["product"].isin(UNIT)].CodeClient.unique())
    W = draws(len(cust), n, np.random.default_rng(seed))
    pt, bs, rows = {}, {}, []
    for (k, e), bar in bars.items():
        a, z = eras[e]
        if k == "PRL_100" and e == "before" and eras is ERAS:
            a = "2016-02-15"                                       # no 60-bottle Perlis deal before that date
        c, g, st = era_cells(M, cust, k, bar, pd.Timestamp(a), pd.Timestamp(z))
        pt[k, e], bs[k, e] = rates(c.sum(0)), rates(W @ c)
        x = g[(g.date >= a) & (g.date <= z)]
        lv = st[pd.Index(cust).get_indexer(x.CodeClient), (x.date - pd.Timestamp(a)).dt.days]
        off = x[lv == 0]
        own = float(off.groupby("CodeClient").bottles.median().median())          # each customer's own median, then the middle customer
        allo = float(off.bottles.median())
        rows.append(dict(product=NAMES[k], era=e, bar_bottles=bar, usual_order_bottles=own, usual_order_all_orders_bottles=allo,
                         bar_over_usual=bar / own, bar_over_usual_all_orders=bar / allo, off_orders_already_at_bar=float((off.bottles >= .99 * bar).mean()),
                         orders_off=int((lv == 0).sum()), orders_live=int((lv == 1).sum()), accounts=int(x.CodeClient.nunique()),
                         happen_anyway=rng90(pt[k, e][0], bs[k, e][:, 0], 3), sales_lift=rng90(pt[k, e][1], bs[k, e][:, 1], 3)))
    ch = {}
    for k in dict.fromkeys(k for k, _ in bars):
        dp, db = pt[k, "after"] - pt[k, "before"], bs[k, "after"] - bs[k, "before"]
        ch[NAMES[k]] = {"happen_anyway": rng90(dp[0], db[:, 0], 3), "sales_lift": rng90(dp[1], db[:, 1], 3)}
        if k != "PRL_100":
            rp, rb = pt["PRL_100", "after"] - pt["PRL_100", "before"], bs["PRL_100", "after"] - bs["PRL_100", "before"]
            ch[NAMES[k] + " minus Perlis 1L"] = {"happen_anyway": rng90(dp[0] - rp[0], db[:, 0] - rb[:, 0], 3),
                                                  "sales_lift": rng90(dp[1] - rp[1], db[:, 1] - rb[:, 1], 3)}
    return {"eras": rows, "change": ch}


def event(L, own, ref, date, w, cust, W, gap=0):
    """Change in net sales of `own` products around a date, against `ref` products of the same accounts. Log points."""
    t, d = pd.Timestamp(date), pd.Timedelta(days=w)
    f = lambda m, a, z: L[m & (L.date >= a) & (L.date < z)].groupby("CodeClient").net.sum().reindex(cust).fillna(0).values
    mo, mr = own(L), ref(L)
    c = np.stack([f(mo, t, t + d), f(mo, t - d, t), f(mr, t, t + d), f(mr, t - d, t)], 1)
    g = lambda s: np.log(np.maximum(s[..., 0], 1) / np.maximum(s[..., 1], 1))
    h = lambda s: np.log(np.maximum(s[..., 2], 1) / np.maximum(s[..., 3], 1))
    s, b = c.sum(0), W @ c
    return dict(raw=(g(s), g(b)), vs_ref=(g(s) - h(s), g(b) - h(b)), base=c[:, 1])


def pooled(events, steps, kind):
    """Percent change of net sales per +10% on the bar; events weighted by the size of the step (least squares through zero)."""
    x = np.array(steps)
    p = np.array([e[kind][0] for e in events])
    b = np.stack([e[kind][1] for e in events], 1)
    k = np.log(1.1)
    return (p @ x) / (x @ x) * k, (b @ x) / (x @ x) * k
