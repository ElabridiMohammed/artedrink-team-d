"""What each bar would cost: the table behind the bar control. Arithmetic on last year's orders, before customers react."""
import numpy as np
import pandas as pd
from .common import BASKET_RE, KEY, rng90
from .deals import DEALS, assign
from .moves import CUT
from .nir import draws

# deal: (bars to offer in packs, width of the size groups in the chart)
OPTIONS = {"direct-basket": ([100, 120, 140, 160, 180, 200, 220, 240, 260, 300], 10),
           "direct-selva-2l": ([5, 8, 10, 12, 15, 18, 20, 22, 25, 30], 1),
           "direct-monta-5l": ([6, 8, 10, 11, 12, 15, 18, 20, 22, 25], 1),
           "wholesale-selva-small": ([6, 8, 11, 13, 15, 18, 20, 22, 25, 30], 1),
           "wholesale-5l": ([5, 8, 10, 11, 12, 15, 18, 20, 22], 1)}


def orders_of(L, d, P, deal, rate):
    """One row per order: size for the bar, discount paid, what would be paid with and without the deal, net sales."""
    name, seg, prods, *_ = DEALS[deal]
    mk = L.market == "DIRECT_CASA" if seg == "direct" else L.market != "DIRECT_CASA"
    g = L[mk & L.year & (L.QTE_PACK > 0) & (L.CodeClient != KEY) & L["product"].isin(prods)].copy()
    b13 = P[P.basket13].groupby("SINVOICE_CODE")
    inb = g.NUMERO_FACTURE.isin(b13.groups)
    if deal == "direct-basket":
        acc = g.CodeClient[inb].unique()
        g = g[g.CodeClient.isin(acc)]
        sz = pd.cut(g.QTE_PACK, CUT, right=False)
        g["without"] = np.array([rate.get((p, s), 0.0) for p, s in zip(g["product"], sz)]) * g["list"]
        o = g.groupby("NUMERO_FACTURE").agg(c=("CodeClient", "first"), size=("QTE_PACK", "sum"), lst=("list", "sum"), paid=("REMISE", "sum"), net=("net", "sum"), without=("without", "sum"))
        bp = b13.BREAKPOINTQUANTITY.max().reindex(o.index)
        o["size"] = np.maximum(o["size"], bp.fillna(0))
        on = bp.notna()
        o["with_"] = np.where(on, o.paid, np.maximum(.13 * o.lst, o.paid))
        o["without"] = np.where(on, o.without, o.paid)
        return o
    g = g[~inb]
    k = d[d.year].assign(deal=lambda x: assign(x))
    mine = k[k.deal == deal]
    keys = pd.MultiIndex.from_frame(g[["NUMERO_FACTURE", "CODE_PRODUIT"]])
    g["paid"] = np.where(keys.isin(pd.MultiIndex.from_frame(mine[["NUMERO_FACTURE", "CODE_PRODUIT"]])), g.REMISE, 0.0)
    # the two 5L brands have the same minimum, but each must reach it alone: one row per brand on an invoice
    by = ["NUMERO_FACTURE", "product"] if deal == "wholesale-5l" else "NUMERO_FACTURE"
    o = g.groupby(by).agg(c=("CodeClient", "first"), size=("QTE_PACK", "sum"), lst=("list", "sum"), paid=("paid", "sum"), net=("net", "sum"))
    cur = DEALS[deal][5][0]
    above = o["size"] >= cur
    r = o.paid[above].sum() / o.lst[above].sum()                      # includes the days when the deal does not run
    o["with_"] = np.where(above, o.paid, np.maximum(r * o.lst, o.paid))
    o["without"] = 0.0
    return o


def bar_table(o, deal, usual, n=2000, seed=6):
    bars, w = OPTIONS[deal]
    cur, unit = DEALS[deal][5]
    acc = sorted(o.c.unique())
    W = draws(len(acc), n, np.random.default_rng(seed))
    cost = lambda b: np.where(o["size"] >= b, o.with_, o.without)
    base = cost(cur)
    opts = []
    for b in bars:
        c = cost(b)
        by = pd.Series(base - c).groupby(o.c.values).sum().reindex(acc).values
        q = o["size"] >= b
        lose = (o["size"] < b) & (o["size"] >= cur) & (base > c + .005)
        s = float(by.sum())
        net = float(o.net[lose].sum())
        be = round(s / (s + net), 3) if b > cur and s > 0 else None
        near = int((lose & (o["size"] >= .75 * b)).sum())
        if b == cur:
            adv = "Today's minimum."
        elif b < cur:
            adv = f"Gives the deal to {int(((o['size'] >= b) & (o['size'] < cur)).sum())} more orders that already happen."
        elif not lose.sum():
            adv = "Same orders qualify as today."
        else:
            adv = f"{int(lose.sum())} orders lose the deal, {near} of them within a quarter of the new minimum. Pays unless they shrink by more than {be:.0%}."
        opts.append(dict(bar=b, qualifying=int(q.sum()), total=int(len(o)), discount_paid=round(float(np.where(q, o.with_, 0).sum())),
                         impact=rng90(s, W @ by, 0) if b != cur else {"value": 0.0, "low": 0.0, "high": 0.0},
                         break_even_drop=be, verdict="modify", advice=adv))
    z = (o["size"] // w * w).round().astype(int).clip(lower=1).value_counts().sort_index()
    return dict(deal_id=deal, unit=unit, current=cur, usual=usual, orders=[dict(size=int(a), count=int(c)) for a, c in z.items()], options=opts)
