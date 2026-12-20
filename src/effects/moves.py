"""Size the moves in MAD a year: the basket bar (A), and the bar rule on the standing single-product deals."""
import numpy as np
import pandas as pd
from .common import KEY, Y0, Y1, rng90
from .deals import DEALS, assign
from .nir import draws

CUT = [0, 5, 10, 20, 40, 60, 80, 1e9]
RULE = ["direct-selva-2l", "direct-selva-small", "direct-monta-5l", "direct-bryza-5l", "wholesale-selva-small", "wholesale-monta-small"]
NEW_BAR = 12                                                          # packs: just above the usual 10-11


def basket_orders(L, d, P):
    """One row per 13% basket order of the last 12 months: size, discount paid, and what it would get without the basket.

    The basket replaces the single-product deals. An order that loses it falls back on those, at their own low bars.
    Fallback rate = what DIRECT orders without the basket really received, by product and line size, same year.
    """
    x = d[d.year & (assign(d) == "direct-basket")].copy()
    ids = P[P.basket13].groupby("SINVOICE_CODE")
    f = L[(L.market == "DIRECT_CASA") & L.year & (L.QTE_PACK > 0) & ~L.NUMERO_FACTURE.isin(ids.groups)]
    f = f.assign(sz=pd.cut(f.QTE_PACK, CUT, right=False))
    t = f.groupby(["product", "sz"], observed=False)[["REMISE", "list"]].sum()
    rate = (t.REMISE / t["list"]).groupby("product").ffill().fillna(0)
    x["sz"] = pd.cut(x.QTE_PACK, CUT, right=False)
    x["fallback"] = np.array([rate.get((p, s), 0.0) for p, s in zip(x["product"], x.sz)]) * x["list"]
    o = x.groupby("NUMERO_FACTURE").agg(c=("CodeClient", "first"), packs=("QTE_PACK", "sum"), paid=("REMISE", "sum"), fallback=("fallback", "sum"), net=("net", "sum"))
    o["size"] = np.maximum(o.packs, ids.BREAKPOINTQUANTITY.max().reindex(o.index).fillna(0))
    return o, rate


def size_basket(o, bars, n=2000, seed=1):
    acc = sorted(o.c.unique())
    W = draws(len(acc), n, np.random.default_rng(seed))
    out = {}
    for b in bars:
        m = o["size"] < b
        c = pd.DataFrame({"gross": o.paid * m, "net": (o.paid - o.fallback) * m, "sales": o.net * m, "n": m * 1.0}).groupby(o.c).sum().reindex(acc).values
        s, B = c.sum(0), W @ c
        out[b] = dict(orders_lose=int(s[3]), accounts=int((c[:, 3] > 0).sum()), sales_affected=float(s[2]), gross=rng90(s[0], B[:, 0]), after_fallback=rng90(s[1], B[:, 1]),
                      break_even=float(s[1] / (s[1] + s[2])) if s[2] else None, break_even_gross=float(s[0] / (s[0] + s[2])) if s[2] else None)
    return out


def rule_lines(L, d):
    """Discounted lines of the standing deals whose bar sits at or under the usual order, with the size that counts for the bar."""
    y = d[d.year].assign(deal=lambda x: assign(x))
    y = y[y.deal.isin(RULE) & (y.QTE_PACK > 0) & (y.CodeClient != KEY)]
    allq = L[L.year & (L.QTE_PACK > 0)]
    size = np.zeros(len(y))
    for i in RULE:                                                    # mixed deals count the whole family on the invoice
        q = allq[allq["product"].isin(DEALS[i][2])].groupby("NUMERO_FACTURE").QTE_PACK.sum()
        m = (y.deal == i).values
        size[m] = y.NUMERO_FACTURE[m].map(q).values
    return y.assign(fam=size)


def size_rule(y, bar, n=2000, seed=2):
    cust = sorted(y.CodeClient.unique())
    W = draws(len(cust), n, np.random.default_rng(seed))
    m = y.fam < bar
    c = pd.DataFrame({"s": y.REMISE * m, "v": y.net * m}).groupby(y.CodeClient).sum().reindex(cust).values
    s, B = c.sum(0), W @ c
    per = {i: float(y.REMISE[m & (y.deal == i)].sum()) for i in RULE}
    return dict(bar=bar, saving=rng90(s[0], B[:, 0]), sales_affected=float(s[1]), orders=int(y.NUMERO_FACTURE[m].nunique()), accounts=int(y.CodeClient[m].nunique()),
                break_even=float(s[0] / (s[0] + s[1])), by_deal=per, cells=c, cust=cust)
