"""How much discount money goes to offers that almost never stop?   python -W ignore -m src.effects.never_stops ../ArteDrink_Data

Offer = same market, same product, same rate (or the 13% mixed basket). For each customer, only the OTHER customers' orders are asked.
A day is judged by the nearest day with a big enough order: "on" if one got the rate, "off" if none did. Method of the sceptic, rewritten on our loader.
"""
import json, sys
import numpy as np, pandas as pd
from .common import BASKET_RE, KEY, OUT, Y0, attach, load
N = 365; LIMITS = (.5, .6, .7, .8, .9, .95)


def near(days, hit):
    g = pd.Series(hit).groupby(days).max(); j = g.index.values
    if not len(j): return np.nan, 0
    return float(g.values[np.abs(j[None, :] - np.arange(N)[:, None]).argmin(1)].mean()), len(j)


def build(folder, q=.25):
    L, P = load(folder); L = L[L.year & (L.QTE_PACK > 0)].copy(); L["t"] = (L.date - Y0).dt.days; L["rate"] = np.where(L.list > 0, 100 * L.REMISE / L.list, 0)
    a = attach(L, P); basket = set(zip(a.NUMERO_FACTURE, a.CODE_PRODUIT)); m = a.PROMO_CODE.str.contains(BASKET_RE, na=False); key13 = set(zip(a.NUMERO_FACTURE[m], a.CODE_PRODUIT[m]))
    L["b"] = [k in key13 for k in zip(L.NUMERO_FACTURE, L.CODE_PRODUIT)]; L["offer"] = np.where(L.b, "BASKET", L["product"] + "|" + L.rate.round().astype(int).astype(str)); d = L[L.discounted]
    o1 = L.groupby(["NUMERO_FACTURE", "product"]).agg(q=("list", "sum"), c=("CodeClient", "first"), m=("market", "first"), t=("t", "first"), r=("rate", "max")).reset_index()
    w = L[L.BRAND.str.strip().isin(["SLV", "BRZ", "MNT"]) & ~L["product"].str.endswith("_500")]; ob = w.groupby("NUMERO_FACTURE").agg(q=("QTE_PACK", "sum"), c=("CodeClient", "first"), m=("market", "first"), t=("t", "first"), hit=("b", "max"), rem=("REMISE", "sum"), li=("list", "sum")).reset_index(); rows = []
    for (mk, k), g in d.groupby(["market", "offer"]):
        if k == "BASKET": o = ob[(ob.m == mk) & (ob.q >= 180)]; o = o[o.hit | (100 * o.rem / o.li < 12)]; h = o.hit
        else:
            p, r = k.split("|"); r = float(r); o = o1[(o1.m == mk) & (o1["product"] == p)]; use = (o.r - r).abs() < .6
            if use.any(): o = o[o.q >= o.q[use].quantile(q)]
            use = (o.r - r).abs() < .6; keep = use | (o.r < r - 1); o, h = o[keep], use[keep]
        for c, gc in g.groupby("CodeClient"): s = (o.c != c).values; f, n = near(o.t.values[s], h.values[s]); rows.append((mk, k, c == KEY, gc.REMISE.sum(), f, n))
    return pd.DataFrame(rows, columns=["market", "offer", "key", "mad", "on", "days"])


def main(folder):
    out = {}; T = None
    for q in (.1, .25, .5):
        t = build(folder, q); T = t if q == .25 else T; out[f"order_size_from_percentile_{int(100*q)}"] = {f"runs_{int(100*x)}_percent_of_days": float(100 * t.mad[t.on >= x].sum() / t.mad.sum()) for x in LIMITS}
    s = T[T.on >= .8]; out["total"] = float(T.mad.sum()); out["split_at_80_percent"] = {"all": float(s.mad.sum()), "direct_13_percent_basket": float(s.mad[s.offer == "BASKET"].sum()), "largest_account": float(s.mad[s.key].sum()), "everything_else": float(s.mad[(s.offer != "BASKET") & ~s.key].sum())}
    out["at_least_20_judged_days_percent"] = float(100 * s.mad[s.days >= 20].sum() / T.mad.sum()); g = s[~s.key].groupby(["market", "offer"]).agg(mad=("mad", "sum"), customers=("mad", "size")).sort_values("mad", ascending=False).head(12)
    out["biggest"] = [{"market": i[0], "offer": i[1], "mad": float(r.mad), "customers": int(r.customers)} for i, r in g.iterrows()]; (OUT / "never_stops.json").write_text(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=1))
