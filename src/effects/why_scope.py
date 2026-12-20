"""Stop 1 of the "why" review: data and scope. Rule in docs/decisions.md, 19 Dec 20:34.

    python -W ignore -m src.effects.why_scope ../ArteDrink_Data

Facts behind each scope choice, then two tests on the published 5L model: leave one wholesaler out at a time, and the
largest account put back. Customers are named by size rank only, never by id.
"""
import json, sys
import numpy as np, pandas as pd
from . import nir as N
from .common import KEY, OUT, load
from .nir import System, estimate, REF_STILL

FIVE = ["BRZ_500", "MNT_500"]


def run(S, n=1000):
    """Published model, customer resampling only (no fake calendars, so ranges are a little narrower than published)."""
    e = estimate(S, FIVE, ["SLV_200"], REF_STILL, n=n, shifts=0, two_way=False)
    t = e["total"]
    return {"customers": e["customers"], "deal_days_only": e["during"], "plus_weeks_after": e["own_brand"], "plus_sel_va_2l": t,
            "move_half_the_days": {"value": -t["value"] / 2, "low": -t["high"] / 2, "high": -t["low"] / 2}}


def facts(L):
    out = {}
    late = L[(L.date > "2018-02-28")]
    yr = L[L.year]
    out["march_2018"] = {"days_with_sales": int(late.date.nunique()), "last_day": str(late.date.max().date()) if len(late) else None,
                         "net_sales": float(late.net.sum()), "average_month_last_year": float(yr.net.sum() / 12)}
    # pack price of the 5L brands at Mohammedia wholesalers, by half-year: the pack doubles, the bottle price does not
    m5 = L[(L.market == "INDIRECT_MOH") & L["product"].isin(FIVE) & (L.QTE_PACK > 0)]
    h = m5.date.dt.year.astype(str) + np.where(m5.date.dt.month <= 6, "-H1", "-H2")
    out["pack_price_5l"] = {p: {k: float(v) for k, v in g.groupby(h[g.index]).pack_price.median().items()} for p, g in m5.groupby("product")}
    out["bottles_per_pack_5l"] = {p: {k: float(v) for k, v in g.groupby(h[g.index]).apply(lambda x: (x.bottles / x.QTE_PACK).median()).items()} for p, g in m5.groupby("product")}
    # customers on two price lists
    raw = L.TYPE_CANAL + "_" + L.PRICELIST_CODE.fillna("?")
    two = raw.groupby(L.CodeClient).nunique()
    two = two[two > 1].index
    t = L[L.CodeClient.isin(two)]
    out["two_price_lists"] = {"customers": int(len(two)), "their_net_sales_on_the_other_list_share": float(t.net[(raw[t.index] != t.market)].sum() / t.net.sum()),
                              "share_of_all_net_sales": float(t.net.sum() / L.net.sum())}
    # markets: who has the 5L deals, and how many customers
    rows = []
    for mk, g in L.groupby("market"):
        y = g[g.year]
        rows.append({"market": mk, "customers": int(g.CodeClient.nunique()), "customers_last_year": int(y.CodeClient.nunique()),
                     "net_sales_last_year": float(y.net.sum()), "net_5l_last_year": float(y.net[y["product"].isin(FIVE)].sum()),
                     "discount_5l_last_year": float(y.REMISE[y["product"].isin(FIVE)].sum())})
    out["markets"] = sorted(rows, key=lambda r: -r["net_5l_last_year"])
    # the largest account
    moh = L[L.market == "INDIRECT_MOH"]
    ym = moh[moh.year]
    k = ym[ym.CodeClient == KEY]
    k50 = k[k["product"].str.endswith("_50") & (k.QTE_PACK > 0)]
    out["largest_account"] = {"market": str(L.market[L.CodeClient == KEY].iloc[0]), "share_of_mohammedia_wholesale_net_sales_last_year": float(k.net.sum() / ym.net.sum()),
                              "share_of_mohammedia_5l_net_sales_last_year": float(k.net[k["product"].isin(FIVE)].sum() / ym.net[ym["product"].isin(FIVE)].sum()),
                              "its_50cl_lines_discounted_from_8_feb_2017": float(k50[k50.date >= "2017-02-08"].discounted.mean()),
                              "largest_overall": bool(L.groupby("CodeClient").net.sum().idxmax() == KEY)}
    # gaps between two order days of the same wholesaler (any product): why a customer counts until 60 days after the last order
    o = moh[moh.CodeClient != KEY].drop_duplicates(["CodeClient", "date"]).sort_values("date")
    gap = o.groupby("CodeClient").date.diff().dt.days.dropna()
    out["days_between_order_days"] = {"gaps": int(len(gap)), "p50": float(gap.median()), "p90": float(gap.quantile(.9)), "p99": float(gap.quantile(.99)),
                                      "share_over_60_days": float((gap > 60).mean())}
    return out


def main(folder):
    L, _ = load(folder)
    res = {"facts": facts(L)}
    S = System(L)
    base = run(S)
    res["all_23"] = base
    size = S.L[S.L.year].groupby("CodeClient").net.sum().reindex(S.cust).fillna(0)
    rank = size.rank(ascending=False, method="first").astype(int)
    loo = []
    for c in S.cust:
        r = run(System(L, drop=[c]), n=400)
        loo.append({"size_rank_of_customer_left_out": int(rank[c]), "share_of_net_sales_last_year": float(size[c] / size.sum()),
                    **{k: r[k] for k in ("deal_days_only", "plus_sel_va_2l", "move_half_the_days")}})
    loo.sort(key=lambda r: r["size_rank_of_customer_left_out"])
    res["leave_one_out"] = loo
    v = lambda k: [r[k]["value"] for r in loo]
    res["leave_one_out_summary"] = {k: {"min": min(v(k)), "max": max(v(k)), "above_zero": int(sum(x > 0 for x in v(k)))} for k in ("deal_days_only", "plus_sel_va_2l", "move_half_the_days")}
    N.KEY = "__nobody__"                                    # the largest account put back
    try:
        res["largest_account_in"] = run(System(L))
    finally:
        N.KEY = KEY
    (OUT / "why_scope.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    print(json.dumps(r["facts"], indent=1))
    k = lambda x: f"{x['value']:,.0f} [{x['low']:,.0f}, {x['high']:,.0f}]"
    for nm in ("all_23", "largest_account_in"):
        print(nm, r[nm]["customers"], "| deal days", k(r[nm]["deal_days_only"]), "| total", k(r[nm]["plus_sel_va_2l"]), "| move", k(r[nm]["move_half_the_days"]))
    print(json.dumps(r["leave_one_out_summary"], indent=1))
    for x in r["leave_one_out"]:
        print(x["size_rank_of_customer_left_out"], f"{100*x['share_of_net_sales_last_year']:.1f}%", "deal days", round(x["deal_days_only"]["value"]), "move", k(x["move_half_the_days"]))
