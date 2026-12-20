"""Everything the model may know about a customer, product and week. Written by the model teammate.

Rule: a feature for week W may use only information known before W starts. tests/test_model.py checks
this by changing the future and confirming that no earlier feature moves.

Every history feature below is built from weeks W-1 and earlier (shift(1) before any rolling window).
The calendar (month, Ramadan) is known in advance. Product, brand, size and market are fixed facts.
"""
import numpy as np
import pandas as pd

KEYS = ["customer", "product"]


def _roll(g, w, fn="mean", minp=1):
    """Rolling statistic over the w weeks before W (never W itself)."""
    return g.transform(lambda x: getattr(x.shift(1).rolling(w, min_periods=minp), fn)())


def _weeks_since(flag, grp):
    """Weeks since the last week (strictly before W) where flag was true; NaN if never."""
    idx = pd.Series(np.arange(len(flag)), index=flag.index, dtype=float)
    last = idx.where(flag).groupby(grp).transform(lambda x: x.shift(1).ffill())
    pos = idx.groupby(grp).cumcount()
    return (idx - last).where(last.notna()), pos


def _grid_lag_sum(p, by, value, windows):
    """Sum of `value` over all rows sharing `by` (e.g. a customer's whole basket), over the w weeks
    before W. Built on a full week grid, so it never includes week W."""
    t = p.pivot_table(index="week", columns=by, values=value, aggfunc="sum")
    full = pd.date_range(p.week.min(), p.week.max(), freq="7D")
    t = t.reindex(full).fillna(0.0).shift(1)
    out = {}
    for w in windows:
        r = t.rolling(w, min_periods=1).mean()
        s = r.stack()
        s.index.names = ["week", by]
        out[w] = p[["week", by]].merge(s.rename("v").reset_index(), on=["week", by], how="left").v.values
    return out


def make_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Return one row per panel row, same index, numeric columns only."""
    p = panel.sort_values(KEYS + ["week"]).copy()
    grp = [p.customer, p["product"]]
    g = p.groupby(KEYS).net
    f = pd.DataFrame(index=p.index)

    # --- recent level (the fixed rule is mean_13w) ---
    for k in (1, 2, 3, 4, 52):
        f[f"lag{k}"] = g.shift(k)
    for w in (4, 8, 13, 26, 52):
        f[f"mean_{w}w"] = _roll(g, w)
    f["max_13w"] = _roll(g, 13, "max")
    f["std_13w"] = _roll(g, 13, "std", 2)
    # same season last year: weeks W-54 .. W-50
    f["mean_ly"] = g.transform(lambda x: x.shift(50).rolling(5, min_periods=1).mean())

    # --- order rhythm ---
    order = (p.net > 0).astype(float)
    go = order.groupby(grp)
    for w in (4, 13, 26, 52):
        f[f"freq_{w}w"] = go.transform(lambda x, w=w: x.shift(1).rolling(w, min_periods=1).mean())
    since, pos = _weeks_since(p.net > 0, grp)
    f["weeks_since_order"] = since
    f["history_weeks"] = pos
    # average size of an order, when there is one (last 26 weeks)
    pos_net = p.net.where(p.net > 0)
    f["size_when_order_26w"] = pos_net.groupby(grp).transform(lambda x: x.shift(1).rolling(26, min_periods=1).mean())
    f["size_when_order_52w"] = pos_net.groupby(grp).transform(lambda x: x.shift(1).rolling(52, min_periods=1).mean())
    gap = 1.0 / f["freq_26w"].replace(0, np.nan)            # usual weeks between orders
    f["due_ratio"] = f["weeks_since_order"] / gap             # >1: an order is overdue

    # --- what happened in deal weeks vs no-deal weeks before ---
    off = p.deal_off.astype(float)
    f["deal_share_last1"] = p.groupby(KEYS).deal_share.shift(1)
    f["deal_share_4w"] = _roll(p.groupby(KEYS).deal_share, 4)
    f["deal_share_13w"] = _roll(p.groupby(KEYS).deal_share, 13)
    nd_net = p.net.where(p.deal_off)                          # no-deal weeks only
    for w in (13, 26, 52):
        f[f"nodeal_mean_{w}w"] = nd_net.groupby(grp).transform(lambda x, w=w: x.shift(1).rolling(w, min_periods=1).mean())
    f["nodeal_weeks_26w"] = off.groupby(grp).transform(lambda x: x.shift(1).rolling(26, min_periods=1).sum())
    od = p.own_discount.astype(float)
    f["own_discount_13w"] = od.groupby(grp).transform(lambda x: x.shift(1).rolling(13, min_periods=1).mean())
    f["weeks_since_deal"], _ = _weeks_since(p.deal_share > 0, grp)
    # bought a lot in the last deal weeks -> may still have stock
    f["deal_net_4w"] = p.net.where(~p.deal_off, 0).groupby(grp).transform(lambda x: x.shift(1).rolling(4, min_periods=1).sum())

    # --- customer basket (all products of the customer, 13 weeks before W) ---
    # Product and market totals were tried and removed: on the validation weeks they pushed the winter
    # predictions up to +70% too high (they follow market-wide swings that do not repeat).
    f["cust_mean_13w"] = _grid_lag_sum(p, "customer", "net", (13,))[13]
    f["share_of_cust_13w"] = f["mean_13w"] / f["cust_mean_13w"].replace(0, np.nan)
    f["trend_13_52"] = f["mean_13w"] / f["mean_52w"].replace(0, np.nan)

    # --- calendar (known in advance) ---
    f["month"] = p.week.dt.month
    f["weekofyear"] = p.week.dt.isocalendar().week.astype(int).values
    f["ramadan_share"] = p.ramadan_share
    rs = p.groupby(KEYS).ramadan_share
    f["ramadan_next"] = rs.shift(-1).fillna(p.ramadan_share)   # calendar: next week is known in advance
    f["ramadan_prev"] = rs.shift(1)

    # --- fixed facts about the product and the market ---
    brand = p["product"].str.rsplit("_", n=1).str[0]
    f["format"] = pd.to_numeric(p["product"].str.rsplit("_", n=1).str[1], errors="coerce")
    f["brand_code"] = brand.astype("category").cat.codes
    f["product_code"] = p["product"].astype("category").cat.codes
    f["market_code"] = p.market.astype("category").cat.codes
    f["indirect"] = (p.channel == "INDIRECT").astype(int)

    f = f.replace([np.inf, -np.inf], np.nan).astype(float)
    return f.reindex(panel.index)


# columns handled as categories by the boosting model
CATEGORICAL = ["brand_code", "product_code", "market_code"]
