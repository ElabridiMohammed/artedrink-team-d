"""The deals that matter, and which deal each discounted line of the last 12 months belongs to."""
import numpy as np
import pandas as pd
from .common import BASKET_RE, KEY

SELVA, MONTA = ["SLV_150", "SLV_50", "SLV_33"], ["MNT_150", "MNT_50", "MNT_33"]
BRAND = {"SLV": "selva", "MNT": "monta", "BRZ": "bryza", "PRL": "perlis", "VVR": "vivra", "ZST": "zesta", "FZO": "fizzo"}
PACK, MIX = "single_pct", "basket_pct"

# id: name, segment, products, type, offer today, bar today (packs), what one pack of the bar means
DEALS = {
    "direct-basket": ("Mixed water basket, 13%", "direct", SELVA + ["SLV_200"] + MONTA + ["BRZ_150"], MIX,
                      "13% off from 140 packs of Sel Va, Monta and Bryza, 5L excluded; 14% from 400 packs", (140, "packs")),
    "direct-monta-small": ("Monta 1.5L, 50cl and 33cl", "direct", MONTA, PACK, "12.5% off from 7 to 15 packs, 16.7% from 20 to 60 packs", (7, "packs")),
    "direct-selva-small": ("Sel Va 1.5L, 50cl and 33cl", "direct", SELVA, PACK, "9% off from 5 to 11 packs, or 20 packs mixed", (10, "packs")),
    "direct-selva-2l": ("Sel Va 2L, 10+1 free", "direct", ["SLV_200"], "single_free", "1 free for every 10 packs", (10, "packs")),
    "direct-monta-5l": ("Monta 5L", "direct", ["MNT_500"], PACK, "11% off from 8 packs (16 bottles); 9% from 5 packs", (8, "packs")),
    "direct-bryza-5l": ("Bryza 5L", "direct", ["BRZ_500"], PACK, "9% off from 10 packs (20 bottles); 11% from 16 packs", (10, "packs")),
    "direct-vivra-33": ("Vivra 33cl, permanent 24%", "direct", ["VVR_33"], PACK, "24% off, no minimum", None),
    "wholesale-selva-small": ("Sel Va 1.5L, 50cl and 33cl", "wholesale", SELVA, PACK, "9% off from 11 packs, 11% from 16; 10+1 free for distributors", (11, "packs")),
    "wholesale-monta-small": ("Monta 1.5L, 50cl and 33cl", "wholesale", MONTA, PACK, "11% off from 9 packs, 12.5% to 16.7% from 16 to 24; 10+1 free for distributors", (10, "packs")),
    "wholesale-vivra-33": ("Vivra 33cl, permanent 24%", "wholesale", ["VVR_33"], PACK, "24% off, no minimum", None),
    "wholesale-range": ("Whole-range basket in MAD", "wholesale", None, MIX, "11% off from 7,000 MAD; 2,500 MAD for some weeks", (7000, "MAD")),
    "wholesale-5l": ("Bryza 5L and Monta 5L", "wholesale", ["BRZ_500", "MNT_500"], PACK, "9% off from 10 packs (20 bottles) of Bryza or 11 packs (22 bottles) of Monta", (11, "packs")),
    "wholesale-perlis-1l": ("Perlis 1L sparkling", "wholesale", ["PRL_100"], PACK, "9% off from 10 to 11 packs", (10, "packs")),
    "key-account-50cl": ("Sel Va 50cl, largest account", "key_account", ["SLV_50"], PACK, "9% off from 10 packs, permanent, one account", (10, "packs")),
}


# shown as one deal, kept apart in nir.json and deals_detail.json
APART = {"wholesale-bryza-5l": ("wholesale-5l", "BRZ_500"), "wholesale-monta-5l": ("wholesale-5l", "MNT_500")}


def assign(d):
    """Deal id of each discounted line (None = small deals we do not list)."""
    seg = np.where(d.market == "DIRECT_CASA", "direct", "wholesale")
    out = pd.Series(None, index=d.index, dtype=object)
    for i, (_, s, prods, *_r) in DEALS.items():
        if prods and s in ("direct", "wholesale") and i != "direct-basket":
            out[(seg == s) & d["product"].isin(prods)] = i
    out[d.PROMO_CODE.str.startswith("ALL_PRODUCT", na=False) & (d.BREAKPOINTTYPE == 2)] = "wholesale-range"
    out[(d.CodeClient == KEY) & (d["product"] == "SLV_50")] = "key-account-50cl"
    out[(seg == "direct") & d.PROMO_CODE.str.contains(BASKET_RE, na=False, regex=True)] = "direct-basket"
    return out


def describe(d, net_year):
    """Spend, sales, orders, accounts and the hidden share for each deal, last 12 months."""
    y = d[d.year].assign(deal=lambda x: assign(x), hidden=lambda x: x.PROMO_CODE_ARTICLE.isna() & x.PROMO_CODE_MIX_ARTICLE.isna())
    tot = y.REMISE.sum()
    rows = {}
    for i in [*DEALS, *APART]:
        g = y[y.deal == i] if i in DEALS else y[(y.deal == APART[i][0]) & (y["product"] == APART[i][1])]
        free = g.REMISE[g.QTE_GRATUIT > 0].sum() / g.REMISE.sum()
        by = g.groupby("CodeClient").REMISE.sum()
        rows[i] = dict(spend=float(g.REMISE.sum()), sales=float(g.net.sum()), orders=int(g.NUMERO_FACTURE.nunique()), accounts=int(g.CodeClient.nunique()),
                       hidden_share=float(g.REMISE[g.hidden].sum() / g.REMISE.sum()), free_units_share=float(free), top_account_share=float(by.max() / by.sum()),
                       typical_order=float(g.groupby("NUMERO_FACTURE").QTE_PACK.sum().median()), share_of_spend=float(g.REMISE.sum() / tot))
    covered = sum(r["spend"] for i, r in rows.items() if i in DEALS) / tot
    hid = float(y.REMISE[y.hidden].sum() / tot)
    alld = d.assign(hidden=d.PROMO_CODE_ARTICLE.isna() & d.PROMO_CODE_MIX_ARTICLE.isna())
    return rows, dict(total=float(tot), covered=float(covered), hidden_share_year=hid,
                      hidden_share_all=float(alld.REMISE[alld.hidden].sum() / alld.REMISE.sum()), no_promo_record=float(y.REMISE[y.how == "no record"].sum()))
