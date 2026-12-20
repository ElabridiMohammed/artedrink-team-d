"""Loading, product groups, and the link between a discounted sales line and the deal that paid for it."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from arte_load import load_lines, read, LAST_FULL_DAY  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "effects"
WORK = ROOT / "work"
Y0, Y1 = pd.Timestamp("2017-03-01"), pd.Timestamp("2018-02-28")      # last 12 full months
KEY = os.environ["ARTE_KEY_ACCOUNT"]  # Set by run.py from net sales.
UNIT = {"BRZ_500": 10.50, "MNT_500": 11.60, "SLV_200": 5.10, "PRL_100": 6.50}   # MAD per bottle

BASKET_RE = r"(?:SLV_MNT_BRZ|MNT_BRZ_SLV).*(?:11%|13%|14%)"           # the DIRECT mixed-water basket, all its names


def enrich(L):
    """Bottles, and a flag for the last 12 months."""
    L = L.assign(year=(L.date >= Y0) & (L.date <= Y1))
    L["bottles"] = L.QTE_PACK * (L.pack_price / L["product"].map(UNIT)).round().clip(lower=1)
    return L


def load(folder):
    """Sales lines with bottles, plus promo rows with exact duplicates kept and flagged."""
    L = load_lines(folder)
    L = enrich(L)
    P = read(folder, "promo_details")
    P["D"] = P.DISCOUNT.abs()
    inv = L.drop_duplicates("NUMERO_FACTURE").set_index("NUMERO_FACTURE")
    for c in ["CodeClient", "market", "date"]:
        P[c] = P.SINVOICE_CODE.map(inv[c])
    P["basket13"] = P.PROMO_CODE.str.contains(BASKET_RE, na=False, regex=True)
    return L, P


# product families named in basket rules -> product codes BRAND_FORMAT
_FMT = {"500": "5L|500", "200": "2L|200", "150": "150", "100": "1L|100|PRL1", "50": r"(?<!1)50(?!0)", "33": "33"}


def family_products(fam, products):
    """Products a basket family can hold. Brand must be named; formats restrict when they are named."""
    f = str(fam).upper()
    out = set()
    for pr in products:
        b, z = pr.rsplit("_", 1)
        names = {"SLV": ["SLV"], "MNT": ["MNT"], "BRZ": ["BRZ", "BRYZA"], "PRL": ["PRL"], "VVR": ["VVR", "VIVA"], "ZST": ["ZST"], "FZO": ["FZO"]}.get(b, [b])
        if "PALIER" in f or "ALL" == f or any(n in f for n in names):
            out.add(pr)
    if "SAUF_5L" in f or "HOR_5L" in f or "HORS_5L" in f:
        out = {p for p in out if not p.endswith("_500")}
    elif "HORS_SLV2L" in f:
        out.discard("SLV_200")
    return out


def attach(L, P):
    """Give every discounted line the promo row that explains it: same product first, then a basket of the invoice."""
    d = L[L.discounted].copy()
    single = P[P.PAIEDPRODUCT_CODE.notna()].sort_values("D", ascending=False).drop_duplicates(["SINVOICE_CODE", "PAIEDPRODUCT_CODE"])
    cols = ["PROMO_CODE", "MINIMUMVALUE", "BREAKPOINTTYPE", "AMOUNT", "FREEQUANTITY", "PAIEDPROMOPRODUCTFAMILY_CODE"]
    d = d.merge(single[["SINVOICE_CODE", "PAIEDPRODUCT_CODE"] + cols], how="left",
                left_on=["NUMERO_FACTURE", "CODE_PRODUIT"], right_on=["SINVOICE_CODE", "PAIEDPRODUCT_CODE"])
    d["how"] = np.where(d.PROMO_CODE.notna(), "single", None)
    prods = sorted(L["product"].unique())
    B = P[P.PAIEDPRODUCT_CODE.isna()]
    fams = {f: family_products(f, prods) for f in B.PAIEDPROMOPRODUCTFAMILY_CODE.dropna().unique()}
    by_inv = {k: g for k, g in B.groupby("SINVOICE_CODE")}
    d = d.reset_index(drop=True)
    for i in d.index[d.how.isna()]:
        g = by_inv.get(d.at[i, "NUMERO_FACTURE"])
        if g is None:
            continue
        hit = g[[d.at[i, "product"] in fams.get(f, ()) for f in g.PAIEDPROMOPRODUCTFAMILY_CODE]]
        g = hit if len(hit) else g
        if len(g) > 1:                                   # several baskets: the one whose rate fits the line best
            r = d.at[i, "REMISE"] / d.at[i, "list"]
            g = g.iloc[(g.AMOUNT.abs() / 100 - r).abs().argsort()]
        for c in cols:
            d.at[i, c] = g.iloc[0][c]
        d.at[i, "how"] = "basket"
    d["how"] = d.how.fillna("no record")
    return d


def loo_days(L, k, customers, days, bar, window=3, carry=6, unit="bottles", flag="discounted"):
    """Was the deal on product k live for customer i on day t? Only the other customers of the market are asked."""
    ci, di = {c: i for i, c in enumerate(customers)}, {t: i for i, t in enumerate(days)}
    g = L[(L["product"] == k) & L.CodeClient.isin(ci) & (L.QTE_PACK > 0) & (L.date >= days[0]) & (L.date <= days[-1])]
    b = g.date.map(bar) if callable(bar) else bar
    g = g[g[unit] >= .99 * b]
    n = np.zeros((len(customers), len(days)))
    d = n.copy()
    i, t = g.CodeClient.map(ci).values, g.date.map(di).values
    np.add.at(n, (i, t), 1)
    np.add.at(d, (i, t), g[flag].astype(int).values)
    roll = lambda a: np.apply_along_axis(lambda z: np.convolve(z, np.ones(window), "same"), 1, a.sum(0) - a)
    n, d = roll(n), roll(d)
    st = np.where(n > 0, (d / np.maximum(n, 1) >= .5).astype(float), np.nan)
    return pd.DataFrame(st).T.ffill(limit=carry).fillna(0).T.values


def matrix(L, customers, days, col="net", mask=None):
    """Customers x days sums of one column."""
    g = L if mask is None else L[mask]
    g = g[g.CodeClient.isin(customers) & (g.date >= days[0]) & (g.date <= days[-1])]
    a = np.zeros((len(customers), len(days)))
    i = pd.Index(customers).get_indexer(g.CodeClient)
    t = pd.Index(days).get_indexer(g.date)
    np.add.at(a, (i, t), g[col].values)
    return a


def rng90(v, b, d=None):
    f = (lambda x: round(float(x), d)) if d is not None else float
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    return {"value": f(v), "low": f(np.percentile(b, 5)), "high": f(np.percentile(b, 95))}
