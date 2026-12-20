"""One-line answers with a number each, and how small an effect a pilot could see."""
import numpy as np
import pandas as pd
from .common import KEY, loo_days, matrix, rng90
from .nir import DAYS, SWITCH, draws


def free_or_percent(L, d, n=2000, seed=8):
    """Same deal written two ways. Spend split, and sales lift on live days by the way the OTHER customers were paid."""
    y = d[d.year]
    free = y.QTE_GRATUIT > 0
    M = L[(L.market == "INDIRECT_MOH") & (L.CodeClient != KEY) & (L.date < SWITCH)]
    cust = sorted(M.CodeClient.unique())
    W = draws(len(cust), n, np.random.default_rng(seed))
    w = np.array(DAYS < SWITCH)[None, :]
    tot, off = {"free": 0, "percent": 0}, 0
    for k in ["BRZ_500", "MNT_500", "SLV_200"]:
        g = M[(M["product"] == k) & (M.QTE_PACK > 0)].assign(isfree=lambda x: x.QTE_GRATUIT > 0)
        bar = 40 if k == "SLV_200" else 10
        a = loo_days(g, k, cust, DAYS, bar)
        fr = loo_days(g[g.discounted], k, cust, DAYS, bar, flag="isfree")        # 1 = the others got free units
        net = matrix(g, cust, DAYS)
        for nm, s in {"free": (a == 1) & (fr == 1), "percent": (a == 1) & (fr == 0)}.items():
            tot[nm] = tot[nm] + np.stack([(net * s * w).sum(1), (s * w).sum(1)], 1)
        s = (a == 0) & w
        off = off + np.stack([(net * s).sum(1), s.sum(1)], 1)
    lift = lambda t, o: (t[..., 0] / t[..., 1]) / (o[..., 0] / o[..., 1]) - 1
    p = {k: lift(t.sum(0), off.sum(0)) for k, t in tot.items()}
    b = {k: lift(W @ t, W @ off) for k, t in tot.items()}
    return dict(spend_free=float(y.REMISE[free].sum()), share_free=float(y.REMISE[free].sum() / y.REMISE.sum()), lift_free=rng90(p["free"], b["free"], 3),
                lift_percent=rng90(p["percent"], b["percent"], 3), lift_difference=rng90(p["free"] - p["percent"], b["free"] - b["percent"], 3),
                live_customer_days={k: int(v.sum(0)[1]) for k, v in tot.items()})


def returns(L):
    r, b = L[L.QTE_PACK < 0].sort_values("date"), L[L.QTE_PACK > 0].sort_values("date")
    a = pd.merge_asof(r[["date", "CodeClient", "product", "list"]], b[["date", "CodeClient", "product", "discounted"]], on="date", by=["CodeClient", "product"], tolerance=pd.Timedelta(days=45))
    a = a[a.discounted.notna()].assign(discounted=lambda x: x.discounted.astype(bool))
    sold, back = b.groupby("discounted")["list"].sum(), -a.groupby("discounted")["list"].sum()
    return dict(share_of_sales=float(-r.net.sum() / b.net.sum()), lines=int(len(r)), matched=int(len(a)),
                after_full_price=float(back.get(False, 0) / sold[False]), after_deal=float(back.get(True, 0) / sold[True]))


def dependence(L):
    y = L[L.year & (L.QTE_PACK > 0)]
    y = y.assign(dl=y["list"] * y.discounted)
    g = y.groupby(["TYPE_CANAL", "CodeClient"])[["dl", "list"]].sum()
    s = g.dl / g["list"]
    f = lambda v: dict(median=float(v.median()), accounts=int(len(v)), over_80=int((v > .8).sum()))
    return {"direct": f(s["DIRECT"]), "wholesale": f(s["INDIRECT"]), "share_of_list_sales_in_over_80": float(g["list"][s > .8].sum() / g["list"].sum())}


def pilot_power(L, prods, skip, days=56, seed=1):
    """Half of the accounts get the change: how large a drop in net sales would the pilot notice?"""
    D = L[(L.CodeClient != KEY) & L["product"].isin(prods) & ~L.NUMERO_FACTURE.isin(skip)]
    cu = np.array(sorted(D.CodeClient.unique()))
    rng, v, w = np.random.default_rng(seed), [], pd.Timedelta(days=days)
    f = lambda a, z: D[(D.date >= a) & (D.date < z)].groupby("CodeClient").net.sum().reindex(cu).fillna(0).values
    for t in pd.date_range("2015-08-01", "2017-08-30", freq="21D"):
        A, B = f(t, t + w), f(t - w, t)
        for _ in range(60):
            h = rng.random(len(cu)) < .5
            v.append(np.log(A[h].sum() / B[h].sum()) - np.log(A[~h].sum() / B[~h].sum()))
    sd = float(np.std(v))
    return dict(days=days, sd_log=sd, smallest_drop_seen=float(1 - np.exp(-2.49 * sd)))   # 5% one-sided, 80% power
