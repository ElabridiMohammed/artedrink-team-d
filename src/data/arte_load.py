"""Load the five ArteDrink files and build the weekly table the model learns from.

    from arte_load import load_lines, weekly_panel
    lines = load_lines("data")          # one row per product on an invoice, cleaned
    panel = weekly_panel(lines, "data") # one row per customer x product x week

Do not change this file. The team lead uses the same one, so our numbers match.
"""
from pathlib import Path
import numpy as np
import pandas as pd

FILES = ["sales_rows", "invoice_head", "invoice_lines", "promo_details", "calendar_events"]
LAST_FULL_DAY = pd.Timestamp("2018-02-28")   # March 2018 is incomplete


def find(folder, name):
    """Find a CSV anywhere under the data folder (the official pack nests some in data/csv)."""
    hits = sorted(Path(folder).rglob(f"{name}.csv"))
    if not hits:
        raise FileNotFoundError(f"{name}.csv is not in '{folder}'. Put the five CSV files there.")
    return hits[0]


def read(folder, name):
    d = pd.read_csv(find(folder, name), low_memory=False, na_values=["NULL"])
    for c in d.select_dtypes(include="object"):
        d[c] = d[c].str.strip()
    return d


def load_lines(folder):
    s, h = read(folder, "sales_rows"), read(folder, "invoice_head")
    n = len(s)
    s = s.merge(h[["SINVOICE_CODE", "PRICELIST_CODE"]], left_on="NUMERO_FACTURE",
                right_on="SINVOICE_CODE", how="left", validate="m:1").drop(columns="SINVOICE_CODE")
    assert len(s) == n, "the join changed the number of rows"
    s["date"] = pd.to_datetime(dict(year=s.ANNEE, month=s.MOIS, day=s.JOUR))
    s["product"] = s.BRAND + "_" + s.FORMAT.astype(str)
    m = s.TYPE_CANAL + "_" + s.PRICELIST_CODE.fillna("?")
    s["market"] = s.CodeClient.map(m.groupby(s.CodeClient).agg(lambda x: x.mode()[0]))   # one market per customer: a few appear on two price lists
    s["net"] = s.CA_NET                       # already after discounts and free units
    s["list"] = s.CA_NET + s.REMISE           # same goods at list price
    s["discounted"] = s.REMISE > 0            # NOT "has a promo code": many discounted lines have none
    # price of one pack in that quarter; pack sizes change over time, so never compare packs
    pos = s.QTE_PACK > 0
    paid = s.CA_NET + np.where(s.QTE_GRATUIT > 0, 0, s.REMISE)
    q = s.date.dt.to_period("Q")
    s["pack_price"] = (paid / s.QTE_PACK.where(pos)).groupby([s.CODE_PRODUIT, q]).transform("median")
    s["size"] = s.QTE_PACK * s.pack_price     # order size in MAD at list price
    return s


def entry_bars(lines, folder):
    """Lowest order (MAD at list price) that unlocked each single-product deal, by market and day."""
    p = read(folder, "promo_details")
    p = p[p.PAIEDPRODUCT_CODE.notna()]
    j = lines[lines.QTE_PACK > 0].merge(
        p[["SINVOICE_CODE", "PAIEDPRODUCT_CODE", "PROMO_CODE", "MINIMUMVALUE"]],
        left_on=["NUMERO_FACTURE", "CODE_PRODUIT"], right_on=["SINVOICE_CODE", "PAIEDPRODUCT_CODE"])
    # free-unit deals record the tier reached (10, 20, 30), so take the lowest tier of the code
    j["bar"] = j.groupby(["PROMO_CODE", "CODE_PRODUIT"]).MINIMUMVALUE.transform("min") * j.pack_price
    return j.groupby(["market", "product", "date"]).bar.median()


def deal_days(lines, folder, window=3, carry=6):
    """Was a deal running for this customer, product and day?

    Deals are only recorded on orders that used them, so a customer's own orders cannot tell us:
    their big orders would define the deal days. We ask only the OTHER customers of the same market:
    a discounted order says "running"; a full-price order above the bar says "not running".
    """
    days = pd.date_range(lines.date.min(), LAST_FULL_DAY)
    bars, out = entry_bars(lines, folder), {}
    ok = lines[(lines.QTE_PACK > 0) & (lines.date <= LAST_FULL_DAY)]
    for (m, k), g in ok.groupby(["market", "product"]):
        cust = sorted(g.CodeClient.unique())
        if len(cust) < 3:
            continue
        b = bars.loc[m, k] if (m, k) in bars.index.droplevel(2) else pd.Series(dtype=float)
        bar = b.reindex(days).ffill().bfill().fillna(10 * g.pack_price.median())
        sig = g[g.discounted | (g["size"] >= .99 * g.date.map(bar))]
        mat = lambda v: (sig.assign(v=v(sig)).pivot_table(index="CodeClient", columns="date", values="v", aggfunc="sum")
                         .reindex(index=cust, columns=days).fillna(0).values)
        n, d = mat(lambda x: 1), mat(lambda x: x.discounted.astype(int))
        kern = np.ones(window)
        roll = lambda a: np.apply_along_axis(lambda z: np.convolve(z, kern, "same"), 1, a.sum(0) - a)
        n, d = roll(n), roll(d)
        st = np.where(n > 0, (d / np.maximum(n, 1) >= .5).astype(float), np.nan)
        out[m, k] = pd.DataFrame(st, index=cust, columns=days).T.ffill(limit=carry).fillna(0).T
    return out


def weekly_panel(lines, folder, min_weeks=20):
    """Customer x product x week (weeks start on Monday). Empty weeks are kept as zero sales."""
    s = lines[lines.date <= LAST_FULL_DAY].copy()
    s["week"] = s.date - pd.to_timedelta(s.date.dt.weekday, unit="D")
    weeks = pd.date_range(s.week.min(), s.week.max(), freq="7D")[1:-1]        # full weeks only
    cal, rows = deal_days(s, folder), []
    for (m, k), days in cal.items():
        g = s[(s.market == m) & (s["product"] == k)]
        wk = days.columns - pd.to_timedelta(days.columns.weekday, unit="D")
        share = days.T.groupby(wk).mean().T
        agg = lambda c: g.pivot_table(index="CodeClient", columns="week", values=c, aggfunc="sum").reindex(columns=weeks).fillna(0)
        net, lst, own = agg("net"), agg("list"), agg("discounted")
        for c in net.index:
            if (net.loc[c] > 0).sum() < min_weeks:
                continue
            first = net.columns[(net.loc[c] != 0).values][0]
            w = weeks[weeks >= first]
            rows.append(pd.DataFrame(dict(
                channel=m.split("_")[0], market=m, customer=c, product=k, week=w,
                net=net.loc[c, w].values, list=lst.loc[c, w].values,
                deal_share=share.loc[c].reindex(w).fillna(0).values,
                own_discount=own.loc[c, w].values > 0)))
    p = pd.concat(rows, ignore_index=True)
    assert not p.duplicated(["customer", "product", "week"]).any(), "a customer-product-week appears twice"
    p["deal_off"] = p.deal_share == 0
    p["key_account"] = p.customer == s.groupby("CodeClient").net.sum().idxmax()   # the largest account: kept out of the test
    e = read(folder, "calendar_events"); e["date"] = pd.to_datetime(e.date)
    ram = pd.Series(0.0, index=pd.date_range(weeks[0], weeks[-1] + pd.Timedelta(days=6)))
    for a, z in zip(e[e.event == "Ramadan start"].date.sort_values(), e[e.event == "Ramadan end"].date.sort_values()):
        ram.loc[a:z] = 1
    p["ramadan_share"] = p.week.map({w: ram.loc[w:w + pd.Timedelta(days=6)].mean() for w in weeks})
    return p.sort_values(["customer", "product", "week"], ignore_index=True)


if __name__ == "__main__":
    import sys
    folder = sys.argv[1] if len(sys.argv) > 1 else "data"
    L = load_lines(folder); P = weekly_panel(L, folder)
    print(f"{len(L):,} lines, {len(P):,} customer-product-weeks, {P.deal_off.mean():.0%} with no deal running")
    print(P.groupby("market").agg(customers=("customer", "nunique"), products=("product", "nunique"),
                                  rows=("net", "size"), no_deal=("deal_off", "mean")).round(2).to_string())
