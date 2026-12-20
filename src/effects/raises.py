"""How sales moved in the year after a bar was raised on single-product deals, and what that says about raising others."""
import numpy as np
import pandas as pd
from .common import KEY, rng90
from .nir import draws

# product, channel, bar before and after in bottles, first day, last day; compared with the same days one year earlier
RAISES = [("BRZ_500", "INDIRECT_MOH", 10, 20, "2016-12-05", "2017-11-30"), ("MNT_500", "INDIRECT_MOH", 10, 22, "2016-12-05", "2017-11-30"),
          ("BRZ_500", "DIRECT_CASA", 12, 20, "2017-07-24", "2018-02-28"), ("MNT_500", "DIRECT_CASA", 12, 16, "2017-07-25", "2018-02-28"),
          ("BRZ_500", "INDIRECT_OUJDA", 10, 20, "2016-09-27", "2017-05-31"), ("MNT_500", "INDIRECT_OUJDA", 10, 20, "2016-09-27", "2017-05-31")]
FIVE = ["BRZ_500", "MNT_500"]
CONTROL_PRODUCTS = ["SLV_200", "SLV_150", "SLV_33", "SLV_50", "MNT_150", "PRL_100", "PRL_50", "PRL_33", "ZST_100"]


def yoy(L, market, own, a, z, cust):
    g = L[(L.market == market) & L["product"].isin(own) & (L.CodeClient != KEY)]
    A, Z, y = pd.Timestamp(a), pd.Timestamp(z), pd.DateOffset(years=1)
    f = lambda a, z: g[(g.date >= a) & (g.date <= z)].groupby("CodeClient").net.sum().reindex(cust).fillna(0).values
    return np.stack([f(A, Z), f(A - y, Z - y)], 1)


def lr(c):
    return np.log(np.maximum(c[..., 0], 1) / np.maximum(c[..., 1], 1))


def reaction(L, n=2000, seed=4, events=RAISES):
    rng = np.random.default_rng(seed)
    mk = {m: sorted(L[(L.market == m) & (L.CodeClient != KEY)].CodeClient.unique()) for m in {e[1] for e in events}}
    W = {m: draws(len(c), n, rng) for m, c in sorted(mk.items())}
    rows, pt, bs, step = [], [], [], []
    for k, m, b0, b1, a, z in events:
        own = yoy(L, m, [k], a, z, mk[m])
        oth = yoy(L, m, [p for p in L["product"].unique() if p not in FIVE], a, z, mk[m])
        p1, d1 = lr(own.sum(0)), lr(W[m] @ own)
        p2, d2 = p1 - lr(oth.sum(0)), d1 - lr(W[m] @ oth)
        pt.append((p1, p2)); bs.append((d1, d2)); step.append(np.log(b1 / b0))
        pc = lambda p, d: rng90(np.exp(p) - 1, np.exp(d) - 1, 3)
        rows.append(dict(product=k, market={"INDIRECT_MOH": "Mohammedia wholesalers", "DIRECT_CASA": "Direct accounts", "INDIRECT_OUJDA": "Oujda wholesalers"}[m], accounts=len(mk[m]), bar_before=b0, bar_after=b1, start=a, end=z, sales_before=float(own[:, 1].sum()), sales_after=float(own[:, 0].sum()),
                         change_own_past=pc(p1, d1), change_vs_other_products=pc(p2, d2)))
    x = np.array(step)
    pt, bs = np.array(pt), np.array(bs)                               # event x comparison (x draw)
    v = np.array([r["sales_before"] for r in rows])                   # weight by sales: Oujda is 4 customers and 1/7 of the value
    pool = lambda w: (w * x @ pt / (w * x @ x), np.einsum("e,ecd->cd", w * x, bs) / (w * x @ x))
    (e0, eb), (q0, qb) = pool(v), pool(np.ones(len(v)))
    # placebo: the same calculation for products whose bar did not move on those dates
    pl = []
    for _, m, _, _, a, z in {(e[1], e[4][:7]): e for e in events}.values():
        for p in CONTROL_PRODUCTS:
            own = lr(yoy(L, m, [p], a, z, mk[m]).sum(0))
            oth = lr(yoy(L, m, [q for q in L["product"].unique() if q != p and q not in FIVE], a, z, mk[m]).sum(0))
            pl.append((own, own - oth))
    return dict(rows=rows, elasticity=e0, draws=eb, placebo=np.array(pl), steps=x, weights=v, equal_weights=(q0, qb))
