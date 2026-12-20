"""Give every discounted line the deal it came from.

    from arte_load import load_lines
    from deal_names import name_deals, summary
    lines = load_lines(folder)
    names = name_deals(lines, folder)      # one row per discounted line, same index as `lines`
    lines = lines.join(names)

More than half of the discount value in sales_rows carries no promo code. promo_details lists the
deals used on each invoice, but not the lines they touched. We find the line in this order:

    code      the code is already in sales_rows
    product   the deal is on this very product
    basket    the deal is on a group of products, and its % off is the % off of the line
    stacked   two deals on the invoice add up to the line's % off; the larger one is named
    free      the deal is a basket with free units, and the line carries free or 100% off units
    only deal nothing matched, but the invoice used a single deal: likely, not checked
    none      no name found

`checked` is True when the discounts of the lines given to a deal add up to the amount in
promo_details (within 0.10 MAD).
"""
import numpy as np
import pandas as pd
from arte_load import read

TOL = .15          # percentage points between the deal's % and the line's %
COLS = ["PROMO_CODE", "PROMO_LINE_NUMBER", "NAME", "PROMOTYPE", "BREAKPOINTTYPE", "MINIMUMVALUE",
        "BREAKPOINTQUANTITY", "AMOUNT", "DISCOUNT", "PAIEDPRODUCT_CODE", "PAIEDPROMOPRODUCTFAMILY_CODE"]
OUT = ["deal_code", "deal_name", "deal_scope", "deal_type", "deal_bar_unit", "deal_tier", "match", "checked"]


def name_deals(lines, folder, use_codes=True):
    """use_codes=False ignores the codes in sales_rows: it is how we test the method on lines whose code we know."""
    s = lines.loc[lines.REMISE > 0, ["NUMERO_FACTURE", "CODE_PRODUIT", "REMISE", "list", "QTE_GRATUIT",
                                     "PROMO_CODE_ARTICLE", "PROMO_CODE_MIX_ARTICLE"]].copy()
    s["code"] = s.PROMO_CODE_ARTICLE.fillna(s.PROMO_CODE_MIX_ARTICLE)
    s["rate"] = 100 * s.REMISE / s.list
    s["line"] = s.index
    p = read(folder, "promo_details").reset_index(names="deal")
    p["basket"] = p.PAIEDPRODUCT_CODE.isna()
    p["off"] = np.where(p.PROMOTYPE == 1, -p.AMOUNT, np.nan)
    j = s.merge(p[["SINVOICE_CODE", "deal", "basket", "off"] + COLS], left_on="NUMERO_FACTURE", right_on="SINVOICE_CODE")
    same_product = j.PAIEDPRODUCT_CODE == j.CODE_PRODUIT
    same_rate = (j.off - j.rate).abs() <= TOL
    free = (j.PROMOTYPE != 1) & ((j.QTE_GRATUIT > 0) | (j.rate > 99))
    single = j.groupby("line").deal.transform("size") == 1
    known = use_codes & (j.code == j.PROMO_CODE)
    # two % deals on one line: the second applies either to the full price or to what is left
    pct = j[j.off.notna() & (j.basket | same_product)][["line", "deal", "off", "rate"]]
    two = pct.merge(pct[["line", "deal", "off"]], on="line", suffixes=("", "_2"))
    two = two[(two.deal != two.deal_2) & (two.off >= two.off_2)]
    adds = (two.off + two.off_2 - two.rate).abs() <= TOL
    compounds = (two.off + two.off_2 * (1 - two.off / 100) - two.rate).abs() <= TOL
    pairs = set(zip(two.line[adds | compounds], two.deal[adds | compounds]))
    stacked = pd.Series([k in pairs for k in zip(j.line, j.deal)], index=j.index, dtype=bool)

    product_ok = same_product & (same_rate | (j.PROMOTYPE != 1))
    rules = [("code", known), ("product", product_ok), ("basket", j.basket & same_rate), ("stacked", stacked),
             ("free", j.basket & free), ("only deal", single)]
    j["rank"] = np.select([r for _, r in rules], range(len(rules)), 99)
    j = j[j["rank"] < 99]
    j["match"] = j["rank"].map(dict(enumerate(n for n, _ in rules)))
    # ties (two baskets with the same %): prefer the basket this product is most often in, learned from lines without a tie
    best = j[j["rank"] == j.groupby("line")["rank"].transform("min")].copy()
    sure = best[best.groupby("line").deal.transform("size") == 1]
    seen = sure.groupby(["PAIEDPROMOPRODUCTFAMILY_CODE", "CODE_PRODUIT"]).size().rename("seen").reset_index()
    best = best.merge(seen, on=["PAIEDPROMOPRODUCTFAMILY_CODE", "CODE_PRODUIT"], how="left").fillna({"seen": 0})
    best["gap"] = (best.DISCOUNT - best.REMISE).abs()
    best = best.sort_values(["line", "seen", "gap"], ascending=[True, False, True]).drop_duplicates("line")
    best["checked"] = (best.groupby("deal").REMISE.transform("sum") - best.DISCOUNT).abs() <= .10
    best["deal_scope"] = np.where(best.basket, "basket", "single product")
    best["deal_type"] = best.PROMOTYPE.map({1: "% off", 4: "free units"}).fillna("other")
    best["deal_bar_unit"] = best.BREAKPOINTTYPE.map({1: "packs", 2: "MAD"})
    best = best.rename(columns={"PROMO_CODE": "deal_code", "NAME": "deal_name", "MINIMUMVALUE": "deal_tier"})
    out = best.set_index("line")[OUT].reindex(s.index)
    if use_codes:                                   # a code in sales_rows always wins, even if the invoice join failed
        out["deal_code"] = s.code.fillna(out.deal_code)
        out.loc[s.code.notna(), "match"] = "code"
    out["match"] = out["match"].fillna("none")
    out["checked"] = out.checked.eq(True)
    return out


def summary(lines, names):
    """How many of the lines without a code now have a name, and which deals they belong to."""
    d = lines.loc[names.index, ["TYPE_CANAL", "REMISE", "PROMO_CODE_ARTICLE", "PROMO_CODE_MIX_ARTICLE"]].join(names)
    d = d[d.PROMO_CODE_ARTICLE.isna() & d.PROMO_CODE_MIX_ARTICLE.isna()]
    how = d.groupby(["match", "checked"]).REMISE.agg(lines="size", mad="sum")
    how["share"] = how.mad / d.REMISE.sum()
    deals = d.groupby(["deal_code", "deal_scope"]).REMISE.agg(lines="size", mad="sum").sort_values("mad", ascending=False)
    deals["share"] = deals.mad / d.REMISE.sum()
    return how, deals


if __name__ == "__main__":
    import sys
    from arte_load import load_lines
    folder = sys.argv[1]
    L = load_lines(folder)
    how, deals = summary(L, name_deals(L, folder))
    print(how.round(3).to_string()); print(deals.head(15).round(3).to_string())
