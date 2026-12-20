"""Two checks on the raw files: why yearly discounts differ between files, and what the missing invoices look like.

    python src/data/discount_checks.py ../ArteDrink_Data        # prints grouped results only

    gap_table(folder)        from the discounts in sales_rows to those in promo_details, cause by cause
    missing_invoices(folder) the invoices that are in invoice_head but not in sales_rows, by group
    missing_lines(folder)    those invoices rebuilt in the shape of load_lines(), for a sensitivity run
"""
import numpy as np
import pandas as pd
from arte_load import load_lines, read

YEAR = (pd.Timestamp("2017-03-01"), pd.Timestamp("2018-02-28 23:59:59"))
DEAL = ["cust", "PROMO_CODE", "PROMO_LINE_NUMBER", "PROMO_LINE_DETAIL_NUMBER", "BREAKPOINTQUANTITY", "DISCOUNT"]


def heads(folder):
    h = read(folder, "invoice_head").rename(columns={"Code client": "cust", "SINVOICETYPE_CODE": "type"})
    h["when"] = pd.to_datetime(h.THEDATE)
    h["missing"] = ~h.SINVOICE_CODE.isin(read(folder, "sales_rows").NUMERO_FACTURE)
    return h


def gap_table(folder, period=YEAR):
    """Every step is in MAD, VAT included. The steps add up exactly to the promo_details total."""
    h = heads(folder).set_index("SINVOICE_CODE")
    s, p, l = (read(folder, f) for f in ["sales_rows", "promo_details", "invoice_lines"])
    p = p.join(h[["cust", "when", "type"]], on="SINVOICE_CODE")
    i = h[["when", "type", "missing"]].copy()
    i["sales"] = s.groupby("NUMERO_FACTURE").REMISE.sum()
    i["promo"] = p.groupby("SINVOICE_CODE").DISCOUNT.sum()
    i = i.fillna({"sales": 0, "promo": 0})
    i["extra"] = i.promo - i.sales
    off = ~i.missing & (i.extra.abs() > .05)
    # the same deal, to the cent, on two sales of one customer within a day: one order written on two invoices
    q = p[(p.type == "10") & (p.DISCOUNT > 0)].sort_values("when")
    g = q.groupby(DEAL).when
    near = (q.when - g.shift() <= pd.Timedelta("1D")) | (g.shift(-1) - q.when <= pd.Timedelta("1D"))
    split = i.index.isin(q.SINVOICE_CODE[near])
    # a deal on one product that is not among the paid lines of the invoice
    paid = l[(l.FREEGOODLINE == 0) & (l.QUANTITY != 0)]
    on = pd.MultiIndex.from_frame(q[["SINVOICE_CODE", "PAIEDPRODUCT_CODE"]]).isin(pd.MultiIndex.from_frame(paid[["SINVOICE_CODE", "PRODUCT_CODE"]]))
    absent = q[q.PAIEDPRODUCT_CODE.notna() & ~on].groupby("SINVOICE_CODE").DISCOUNT.sum().reindex(i.index).fillna(0)
    t = i.when.between(*period)
    note, rest = off & (i.type == "40"), off & (i.type != "40") & ~split
    free = l[l.FREEGOODLINE == 1]
    rows = [
        ("Discounts in sales_rows", i.sales[t].sum(), (t & (i.sales != 0)).sum()),
        ("Type 40 notes that repeat the deal of the sale just before them", i.extra[t & note & (i.extra > 0)].sum(), (t & note & (i.extra > 0)).sum()),
        ("Type 40 note with a discount but no deal recorded", i.extra[t & note & (i.extra < 0)].sum(), (t & note & (i.extra < 0)).sum()),
        ("One order on two invoices, the full deal written on both", i.extra[t & off & (i.type != "40") & split].sum(), (t & off & (i.type != "40") & split).sum()),
        ("Deal on a product that was not invoiced", absent[t & rest].sum(), (t & rest & (absent > 0)).sum()),
        ("Basket deal worked out on more packs than were invoiced", (i.extra - absent)[t & rest].sum(), (t & rest & (i.extra - absent > .05)).sum()),
        ("Free units valued differently", float((free.DISCOUNT - free.QUANTITY * free.UNITPRICE)[free.SINVOICE_CODE.isin(i.index[t & ~i.missing])].sum()), 0),
        ("Rounding", i.extra[t & ~i.missing & ~off].sum(), 0),
        ("= promo_details, invoices that are in sales_rows", i.promo[t & ~i.missing].sum(), (t & ~i.missing & (i.promo != 0)).sum()),
        ("Invoices missing from sales_rows", i.promo[t & i.missing].sum(), (t & i.missing & (i.promo != 0)).sum()),
        ("= promo_details, all invoices", i.promo[t].sum(), (t & (i.promo != 0)).sum()),
    ]
    return pd.DataFrame(rows, columns=["step", "mad", "invoices"]).set_index("step")


def missing_invoices(folder, by):
    """by: 'channel', 'year', 'market' or 'cust'. Discount share = discounts / (amount + discounts)."""
    h, s = heads(folder), load_lines(folder)
    one = s.groupby("CodeClient")[["TYPE_CANAL", "market"]].first()
    h = h.join(one.rename(columns={"TYPE_CANAL": "channel"}), on="cust").assign(year=h.when.dt.year)
    g = h.groupby([by, "missing"]).agg(invoices=("AMOUNT", "size"), amount=("AMOUNT", "sum"), discount=("DISCOUNT", "sum"), median=("AMOUNT", "median"))
    g["share"] = g.discount / (g.amount + g.discount)
    w = g.unstack("missing").fillna(0)
    return pd.DataFrame({"missing": w["invoices"][True], "missing_rate": w["invoices"][True] / w["invoices"].sum(axis=1),
                         "missing_value": w["amount"][True], "missing_value_rate": w["amount"][True] / w["amount"].sum(axis=1),
                         "median_present": w["median"][False], "median_missing": w["median"][True],
                         "discount_share_present": w["share"][False], "discount_share_missing": w["share"][True]})


def rebuild(folder):
    """One row per invoice and product, from invoice_lines. Net = (quantity - returned - damaged) x price - discount."""
    l = read(folder, "invoice_lines")
    l["q"] = l.QUANTITY - l.RETURNEDQUANTITY - l.RETURNEDDAMAGEDQUANTITY1 - l.RETURNEDDAMAGEDQUANTITY2
    free = l.FREEGOODLINE == 1
    l = l.assign(QTE_PACK=l.q.where(~free, 0), QTE_GRATUIT=l.QUANTITY.where(free, 0), REMISE=l.DISCOUNT,
                 CA_NET=(l.q * l.UNITPRICE - l.DISCOUNT).where(~free, 0))
    return l.groupby(["SINVOICE_CODE", "PRODUCT_CODE"], as_index=False)[["QTE_PACK", "QTE_GRATUIT", "REMISE", "CA_NET"]].sum()


def missing_lines(folder):
    """The missing invoices in the shape of load_lines(); append them with pd.concat for a sensitivity run."""
    s, h = load_lines(folder), heads(folder)
    r = rebuild(folder).merge(h.loc[h.missing, ["SINVOICE_CODE", "cust", "when", "PRICELIST_CODE"]], on="SINVOICE_CODE")
    r = r.rename(columns={"SINVOICE_CODE": "NUMERO_FACTURE", "PRODUCT_CODE": "CODE_PRODUIT", "cust": "CodeClient"})
    r = r.merge(s.drop_duplicates("CODE_PRODUIT")[["CODE_PRODUIT", "PRODUIT", "BRAND", "FORMAT", "product"]], on="CODE_PRODUIT")
    r = r.merge(s.groupby("CodeClient")[["TYPE_CANAL", "market"]].first(), left_on="CodeClient", right_index=True)
    r["date"] = r.pop("when").dt.normalize()
    r["net"], r["list"], r["discounted"] = r.CA_NET, r.CA_NET + r.REMISE, r.REMISE > 0
    price = s.assign(q=s.date.dt.to_period("Q")).groupby(["CODE_PRODUIT", "q"]).pack_price.median()
    key = pd.MultiIndex.from_arrays([r.CODE_PRODUIT, r.date.dt.to_period("Q")])
    r["pack_price"] = price.reindex(key).fillna(0).values
    r["pack_price"] = r.pack_price.where(r.pack_price > 0, r.CODE_PRODUIT.map(s.groupby("CODE_PRODUIT").pack_price.median()))
    r["size"] = r.QTE_PACK * r.pack_price
    return r


if __name__ == "__main__":
    import sys
    folder = sys.argv[1]
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(gap_table(folder).round(2).to_string())
    for by in ["channel", "market", "year"]:
        print(missing_invoices(folder, by).round(3).to_string())
