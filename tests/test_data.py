"""Checks on the raw data and on our loader. Run from artedrink/:  .venv/bin/python -m pytest tests/test_data.py -q

The data folder comes from ARTE_DATA (default ../ArteDrink_Data). Without it every test is skipped.
Each test holds a figure measured on the real files, with a tight tolerance: if one fails, the data or the loader changed.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))
import arte_load as al  # noqa: E402
import deal_names  # noqa: E402
import discount_checks as dc  # noqa: E402

DATA = Path(os.environ.get("ARTE_DATA", ROOT.parent / "ArteDrink_Data"))
pytestmark = pytest.mark.skipif(not all(list(DATA.rglob(f"{n}.csv")) for n in al.FILES) if DATA.is_dir() else True,
                                reason=f"the five CSV files are not in {DATA}")
YEAR = ("2017-03-01", "2018-02-28")


def near(value, target, tol):
    assert abs(value - target) <= tol, f"{value:,.4f} instead of {target:,.4f} (tolerance {tol})"


@pytest.fixture(scope="module")
def raw():
    """Starter notebook, cells 3 and 5, without our loader."""
    d = {n: pd.read_csv(al.find(DATA, n), low_memory=False, na_values=["NULL"]) for n in al.FILES}
    for n in al.FILES[:4]:
        for c in d[n].select_dtypes(include="object"):
            d[n][c] = d[n][c].str.strip()
    s = d["sales_rows"]
    s["date"] = pd.to_datetime(dict(year=s.ANNEE, month=s.MOIS, day=s.JOUR))
    s["month"] = s.date.dt.to_period("M").dt.to_timestamp()
    s["has_article"], s["has_mix"] = s.PROMO_CODE_ARTICLE.notna(), s.PROMO_CODE_MIX_ARTICLE.notna()     # cell 7
    s["is_promo"] = s.has_article | s.has_mix
    return d


@pytest.fixture(scope="module")
def sales(raw): return raw["sales_rows"]


@pytest.fixture(scope="module")
def head(raw): return raw["invoice_head"]


@pytest.fixture(scope="module")
def inv_lines(raw): return raw["invoice_lines"]


@pytest.fixture(scope="module")
def promo(raw): return raw["promo_details"]


@pytest.fixture(scope="module")
def lines(): return al.load_lines(DATA)


@pytest.fixture(scope="module")
def names(lines): return deal_names.name_deals(lines, DATA)


def soldout_rate(sales, inv_lines):
    flag = inv_lines.groupby(["SINVOICE_CODE", "PRODUCT_CODE"]).SOLDOUT.max()
    key = pd.MultiIndex.from_frame(sales[["NUMERO_FACTURE", "CODE_PRODUIT"]])
    return sales.assign(so=flag.reindex(key).values, disc=sales.REMISE > 0).groupby(["TYPE_CANAL", "disc"]).so.mean()


# ---------------------------------------------------------------- known totals

def test_totals(lines, head):
    assert len(lines) == 29204
    assert lines.NUMERO_FACTURE.nunique() == 11057
    near(lines.net.sum(), 11188965.63, .5)
    near(lines.REMISE.sum(), 1035111.37, .5)
    c = lines.groupby("TYPE_CANAL")[["net", "REMISE"]].sum()
    near(c.net["DIRECT"], 5217898, 1); near(c.net["INDIRECT"], 5971068, 1)
    near(c.REMISE["DIRECT"], 666532.32, .5); near(c.REMISE["INDIRECT"], 368579.05, .5)


def test_missing_invoices(head, sales):
    m = ~head.SINVOICE_CODE.isin(sales.NUMERO_FACTURE)
    assert (len(head), m.sum()) == (12313, 1256)
    near(head.AMOUNT[m].sum(), 1635048.53, .5)
    near(head.AMOUNT[m].sum() / head.AMOUNT.sum(), .1274, .0001)
    d = head.DISCOUNT.groupby(m).sum() / (head.AMOUNT + head.DISCOUNT).groupby(m).sum()
    near(d[False], .0846, .0001); near(d[True], .0668, .0001)


def test_last_twelve_months(lines):
    y = lines[lines.date.between(*YEAR)]
    near(y.net.sum(), 3871222.32, .5)
    near(y.REMISE.sum(), 409234.68, .5)
    near(y.REMISE.sum() / y.list.sum(), .0956, .0001)


# ---------------------------------------------------------------- tables printed in the starter notebook

def test_notebook_cell_3_shapes(raw):
    cols = dict(sales_rows=(29204, 34), invoice_head=(12313, 24), invoice_lines=(39865, 19), promo_details=(12848, 21), calendar_events=(72, 3))
    for n, shape in cols.items():
        assert pd.read_csv(al.find(DATA, n), low_memory=False).shape == shape, n


def test_notebook_cell_5_dates_and_flavours(sales):
    assert (str(sales.date.min().date()), str(sales.date.max().date())) == ("2015-01-02", "2018-03-09")
    assert sales.PARFUM.value_counts().head(5).to_dict() == dict(NORMAL=27911, ORANGE=419, TROPICAL=304, VERT=174, COLA=130)


def test_notebook_cell_7_flags(sales):
    a, m = sales.has_article, sales.has_mix
    assert (int((~a & ~m).sum()), int((a & ~m).sum()), int((m & ~a).sum()), int((a & m).sum())) == (20992, 6280, 1932, 0)
    art = sales.b_PROMOTYPE.map({"FREEGOODS": "free goods", "% DISCOUNT": "% discount"}).fillna("-")
    mix = sales.c_PROMOTYPE.map({"FREEGOODS": "free goods", "REMISE": "% discount"}).fillna("-")
    t = pd.crosstab(art, mix)
    assert t.loc[["% discount", "-", "free goods"], ["% discount", "-", "free goods"]].values.tolist() == [[0, 2223, 0], [941, 20992, 991], [0, 4057, 0]]
    assert int((sales.QTE_PACK < 0).sum()) == 421
    assert int((sales.QTE_GRATUIT > 0).sum()) == 5154


def test_notebook_cell_9_joins(sales, head, inv_lines, promo):
    inv, h, codes = set(sales.NUMERO_FACTURE), set(head.SINVOICE_CODE), set(promo.PROMO_CODE)
    cov = lambda a, b: (len(set(a) & b), len(set(a)))
    assert cov(inv, h) == (11057, 11057)
    assert cov(h, inv) == (11057, 12313)
    assert cov(inv_lines.SINVOICE_CODE, h) == (12313, 12313)
    assert cov(inv_lines.SINVOICE_CODE, inv) == (11057, 12313)
    assert cov(promo.SINVOICE_CODE, h) == (9055, 9055)
    assert cov(promo.SINVOICE_CODE, inv) == (8191, 9055)
    assert cov(sales.CodeClient, set(head["Code client"])) == (60, 60)
    assert cov(sales.PROMO_CODE_ARTICLE.dropna(), codes) == (158, 158)
    assert cov(sales.PROMO_CODE_MIX_ARTICLE.dropna(), codes) == (180, 180)
    assert (int((inv_lines.FREEGOODLINE == 1).sum()), int((inv_lines.FREEGOODLINE == 0).sum())) == (5861, 34004)


def test_notebook_cell_10_example_invoice(sales, inv_lines):
    ex = sales.loc[sales.QTE_GRATUIT > 0, "NUMERO_FACTURE"].iloc[0]
    s = sales.loc[sales.NUMERO_FACTURE == ex, ["CODE_PRODUIT", "QTE_PACK", "QTE_GRATUIT", "REMISE", "CA_NET", "PROMO_CODE_ARTICLE"]]
    assert s.values.tolist() == [["10020.BT", 80.0, 8, 40.8, 408.0, "PP_SLV200 (10+1)"]]
    l = inv_lines.loc[inv_lines.SINVOICE_CODE == ex, ["SINVOICE_LINE_NUMBER", "QUANTITY", "UNITPRICE", "DISCOUNT", "FREEGOODLINE"]]
    assert l.values.tolist() == [[10, 80, 5.1, 0, 0], [20, 8, 5.1, 40.8, 1]]


def test_notebook_cell_12_tables(sales):
    m = sales.groupby("month").size()
    assert m.iloc[[0, 1, 2, -3, -2, -1]].tolist() == [531, 420, 589, 820, 623, 160]
    c = sales.groupby("TYPE_CANAL").agg(r=("CA_NET", "size"), k=("CodeClient", "nunique"), n=("CA_NET", "sum"), u=("QTE_PACK", "sum"), f=("QTE_GRATUIT", "sum")).round(0)
    assert c.loc["DIRECT"].tolist() == [12108, 30, 5217898, 288062, 6523]
    assert c.loc["INDIRECT"].tolist() == [17096, 30, 5971068, 250969, 6625]
    b = sales.groupby("BRAND").agg(r=("CA_NET", "size"), n=("CA_NET", "sum"), u=("QTE_PACK", "sum"), p=("is_promo", "mean")).round(2)
    printed = dict(SLV=[11308, 6753529.48, 357041.35, .29], MNT=[5630, 1935128.44, 85989.00, .37], PRL=[5804, 1185986.69, 21337.33, .05],
                   BRZ=[2928, 719429.70, 51879.50, .41], VVR=[1272, 316167.28, 17494.50, .88], ZST=[1699, 226423.18, 3768.00, .04], FZO=[563, 52300.87, 1521.00, .17])
    assert set(b.index) == set(printed)
    for k, v in printed.items():
        assert b.loc[k].tolist() == pytest.approx(v, abs=.011), k


def test_notebook_cell_13_first_year(sales):
    t = sales.groupby("month").agg(r=("is_promo", "size"), p=("is_promo", "sum"), a=("has_article", "sum"), m=("has_mix", "sum")).head(12)
    assert t.values.tolist() == [[531, 103, 81, 22], [420, 100, 94, 6], [589, 111, 106, 5], [556, 131, 124, 7], [817, 220, 214, 6], [686, 186, 170, 16],
                                 [791, 220, 205, 15], [986, 265, 204, 61], [821, 233, 182, 51], [726, 205, 178, 27], [716, 199, 183, 16], [684, 227, 212, 15]]
    assert (t.p / t.r).round(3).tolist() == [.194, .238, .188, .236, .269, .271, .278, .269, .284, .282, .278, .332]


def test_notebook_cell_17_calendar(raw):
    e = raw["calendar_events"].event.value_counts()
    assert (len(e), e["Eid al-Fitr"], e["Eid al-Adha"], e["Ramadan start"], e["Ramadan end"], e["Unity Day"]) == (17, 8, 8, 4, 4, 1)


# ---------------------------------------------------------------- where the data contradicts the dictionary

def test_amount_includes_vat(head):
    """Dictionary: AMOUNT excludes VAT, and the amount due is AMOUNT + VAT + fixed tax."""
    ok = lambda v: ((head.DUEAMOUNT - v).abs() < .02).mean()
    near(ok(head.AMOUNT + head.FIXEDTAXAMOUNT), .7767, .0005)
    near(ok(head.AMOUNT + head.VAT1AMOUNT), .0012, .0002)
    near(head.VAT1AMOUNT.sum() / head.AMOUNT.sum(), 1 / 6, .0002)         # 20% VAT inside the amount, not on top


def test_net_sales_include_vat(sales, head):
    """So CA_NET includes VAT too: it adds up to AMOUNT, within 1% on 99.9% of invoices."""
    net = sales.groupby("NUMERO_FACTURE").CA_NET.sum()
    amount = head.set_index("SINVOICE_CODE").AMOUNT.reindex(net.index)
    near(((net - amount).abs() <= .01 * amount.abs() + .05).mean(), .9986, .0003)
    near(amount.sum() / net.sum(), 1.0007, .0001)


def test_remise_is_not_b_plus_c(sales):
    """Dictionary: REMISE = b_DISCOUNT + c_DISCOUNT."""
    d = sales[sales.REMISE > 0]
    both = d.b_DISCOUNT.fillna(0) + d.c_DISCOUNT.fillna(0)
    near(((both - d.REMISE).abs() < .05).mean(), .5912, .0005)
    near(both.sum(), 500434.19, .5)


def test_remise_and_net_come_from_invoice_lines(sales):
    """What REMISE and CA_NET really are. Net = (quantity - returned - damaged) x price - discount."""
    r = dc.rebuild(DATA)
    g = sales.groupby(["NUMERO_FACTURE", "CODE_PRODUIT"], as_index=False)[["QTE_PACK", "QTE_GRATUIT", "REMISE", "CA_NET"]].sum()
    m = g.merge(r, left_on=["NUMERO_FACTURE", "CODE_PRODUIT"], right_on=["SINVOICE_CODE", "PRODUCT_CODE"], suffixes=("", "_r"))
    assert len(m) == len(g) == 29204
    for c in ["QTE_PACK", "QTE_GRATUIT", "REMISE", "CA_NET"]:
        assert (m[c] - m[c + "_r"]).abs().max() < .05, c


def test_qte_pack_is_paid_units(sales, inv_lines):
    """Dictionary: QTE_PACK may include the free units. It never does."""
    f = sales[sales.QTE_GRATUIT > 0]
    key = pd.MultiIndex.from_frame(f[["NUMERO_FACTURE", "CODE_PRODUIT"]])
    q = inv_lines.groupby(["SINVOICE_CODE", "PRODUCT_CODE", "FREEGOODLINE"]).QUANTITY.sum().unstack().reindex(key).fillna(0)
    near((f.QTE_PACK.values == q[0].values).mean(), .9990, .0002)
    assert (f.QTE_PACK.values == (q[0] + q[1]).values).sum() == 0
    assert (f.QTE_GRATUIT.values == q[1].values).all()


def test_minimumvalue_is_the_tier_reached(promo):
    """Dictionary: the minimum that triggers the deal. On free-unit deals it is the tier; the bar is the lowest tier of the code."""
    f = promo[promo.PROMOTYPE == 4]
    d = f[f.PROMO_CODE == "PP_SLV200 (10+1)"].MINIMUMVALUE
    assert (len(d), d.min(), d.max(), d.nunique() > 5) == (1257, 10, 480, True)
    low = f.groupby("PROMO_CODE").MINIMUMVALUE.transform("min")
    near((f.MINIMUMVALUE > low).mean(), .5164, .0005)               # over half the rows hold a tier above the bar
    assert (f.groupby("PROMO_CODE").MINIMUMVALUE.nunique() > 1).sum() == 120


def test_type_40_is_positive_in_net_sales(head, sales, promo):
    """Dictionary: type 40 is likely a credit or return. In sales_rows its lines are positive, and it follows a sale by seconds."""
    t = head.set_index("SINVOICE_CODE").SINVOICETYPE_CODE
    assert t.value_counts().to_dict() == {"10": 11984, "40": 285, "?": 44}
    n = sales[sales.NUMERO_FACTURE.map(t) == "40"]
    assert (len(n), (n.CA_NET < 0).sum()) == (539, 0)
    near(n.CA_NET.sum(), 42450.61, .5)
    assert (sales[sales.QTE_PACK < 0].NUMERO_FACTURE.map(t) == "10").all()         # the true returns sit on ordinary invoices
    h = head.assign(when=pd.to_datetime(head.THEDATE)).sort_values("when")
    sale = h.loc[h.SINVOICETYPE_CODE == "10", ["Code client", "when"]].assign(sale=lambda x: x.when)
    j = pd.merge_asof(h[h.SINVOICETYPE_CODE == "40"], sale, on="when", by="Code client")
    near(((j.when - j.sale) <= pd.Timedelta("10min")).mean(), .9789, .004)


# ---------------------------------------------------------------- traps

def test_trap_1_promotion_is_remise_not_a_code(sales):
    d = sales[sales.REMISE > 0]
    hidden = d[~d.is_promo]
    assert len(hidden) == 5657
    near(hidden.REMISE.sum(), 533825.69, .5)
    near(hidden.REMISE.sum() / sales.REMISE.sum(), .5157, .0005)
    direct = sales[(sales.TYPE_CANAL == "DIRECT") & ~sales.is_promo]
    near((direct.REMISE > 0).mean(), .5402, .0005)


def test_trap_2_packs_changed(lines):
    u = lines[(lines.QTE_PACK > 0) & lines.NUMERO_FACTURE.notna()]
    price = u.groupby("CODE_PRODUIT").pack_price.median()
    for old, new, times in [("10077.BT", "10077.B2", 2), ("10050.BT", "10050.B2", 2), ("10020.BT", "10020.P6", 4), ("10020.BT", "10020.B4", 4),
                            ("10038.P3", "10131.P3", .5), ("10006.P3", "10011.P3", .5), ("10002.P4", "10008.P4", .5), ("10004.P4", "10010.P4", .5)]:
        near(price[new] / price[old], times, .002)
    near(price["10077.BT"], 10.50, .005); near(price["10050.BT"], 11.60, .01); near(price["10020.BT"], 5.10, .005)
    near(price["10038.P3"] / 12, 6.50, .005)
    day = u.groupby(["market", "CODE_PRODUIT"]).date.agg(["min", "max"])
    assert str(day.loc[("DIRECT_CASA", "10077.B2"), "min"].date()) == "2016-03-11"
    assert str(day.loc[("INDIRECT_MOH", "10077.BT"), "max"].date()) == "2016-11-30"
    assert str(day.loc[("INDIRECT_MOH", "10077.B2"), "min"].date()) == "2016-12-02"
    assert str(day.loc[("INDIRECT_OUJDA", "10077.B2"), "min"].date()) == "2016-09-27"       # Oujda switched two months earlier


def test_trap_2_no_code_kept_its_name_when_the_pack_halved(lines):
    """The facts skill says 1.5L, 33cl and 50cl kept the code while the pack halved. They did not: the article number changed
    (10006.P3 became 10011.P3), only the suffix stayed. No code's price per pack ever moves by half."""
    u = lines[(lines.QTE_PACK > 0)]
    q = u.groupby(["TYPE_CANAL", "CODE_PRODUIT", u.date.dt.to_period("Q")]).pack_price.median().groupby(level=[0, 1]).agg(["min", "max"])
    assert (q["max"] / q["min"]).max() < 1.5
    first = u[u.market == "INDIRECT_OUJDA"].groupby("CODE_PRODUIT").date.min()
    assert first["10011.P3"] < pd.Timestamp("2015-02-01")                  # Oujda had the small packs from the start


def test_trap_3_ten_plus_one_equals_nine_percent(lines):
    f = lines[(lines.PROMO_CODE_ARTICLE == "PP_SLV200 (10+1)") & (lines.QTE_PACK == 10 * lines.QTE_GRATUIT)]
    off = (100 * f.REMISE / f.list - 100 / 11).abs() > .02
    assert (len(f), off.sum()) == (1087, 1)                                       # the one exception also got 9.09% on top
    p = lines[lines.discounted & (lines.QTE_GRATUIT == 0)]
    assert ((100 * p.REMISE / p.list).round(1) == 9.1).sum() == 4737


def test_trap_4_net_already_excludes_discounts(sales, inv_lines):
    """Paid quantity x price - discount gives CA_NET; taking REMISE off again would remove 1.04M MAD twice."""
    r = dc.rebuild(DATA).set_index("SINVOICE_CODE")
    present = r.index.isin(sales.NUMERO_FACTURE)
    near(r.CA_NET[present].sum(), sales.CA_NET.sum() + 1014.8, 5)           # three lines (1,015 MAD) exist only in invoice_lines
    free = inv_lines[inv_lines.FREEGOODLINE == 1]
    assert (free.QUANTITY * free.UNITPRICE - free.DISCOUNT).abs().max() < .02     # free units are valued at the list price


def test_trap_5_deals_are_recorded_only_when_used(promo, lines):
    below = promo[promo.BREAKPOINTQUANTITY < promo.MINIMUMVALUE - .001]             # an order below the bar is never recorded
    assert len(below) == 2 and (below.BREAKPOINTQUANTITY < 0).all()               # the two exceptions are cancelled orders (-13 packs)
    base = al.deal_days(lines, DATA)
    cust = lines.groupby("CodeClient")["product"].nunique().idxmax()                                                           # change one customer's own discounts
    lied = lines.assign(discounted=lines.discounted ^ (lines.CodeClient == cust))
    other = al.deal_days(lied, DATA)
    mine = [k for k in base if cust in base[k].index]
    assert len(mine) > 10
    assert all((base[k].loc[cust] == other[k].loc[cust]).all() for k in mine)      # their own calendar must not move
    assert any((base[k].drop(index=cust) != other[k].drop(index=cust)).any().any() for k in mine)   # the others' calendar does


def test_trap_6_some_bars_are_in_mad(promo):
    v = promo[promo.BREAKPOINTTYPE == 2]
    assert len(v) == 116
    assert (v.MINIMUMVALUE.min(), v.MINIMUMVALUE.median(), v.MINIMUMVALUE.max()) == (250, 1500, 7000)
    assert v.PAIEDPRODUCT_CODE.isna().all()                                       # all on baskets


def test_trap_7_largest_account(lines, head):
    """-9.09% on 50cl is permanent only from 2017. Before that the account paid full price, mostly on type '?' invoices."""
    largest = lines.groupby("CodeClient").net.sum().idxmax()
    k = lines[(lines.CodeClient == largest) & (lines["product"] == "SLV_50")]
    t = k.NUMERO_FACTURE.map(head.set_index("SINVOICE_CODE").SINVOICETYPE_CODE)
    late = k[(t == "10") & (k.date >= "2017-01-01")]
    assert (len(late), late.discounted.all()) == (51, True)
    near((100 * late.REMISE / late.list).median(), 9.09, .005)
    assert (k[t == "?"].REMISE == 0).all() and k[t == "?"].date.max() < pd.Timestamp("2016-12-01")
    near(k[t == "?"].net.sum(), 558598.36, .5)


def test_trap_8_march_2018_is_partial(lines, raw):
    m = lines[lines.date > al.LAST_FULL_DAY]
    assert (len(m), str(m.date.max().date())) == (160, "2018-03-09")
    e = raw["calendar_events"]
    assert (e.event.eq("Ramadan start") & e.date.eq("2015-03-23")).any()          # relabelled: Ramadan 2015 really began in June


def test_trap_9_sold_out(sales, inv_lines):
    near(inv_lines.SOLDOUT.mean(), .0439, .0001)
    r = soldout_rate(sales, inv_lines)
    near(r["INDIRECT", True], .0268, .0002); near(r["INDIRECT", False], .0571, .0002)


# ---------------------------------------------------------------- loader, gap and deal names

def test_loader_one_market_per_customer(lines):
    assert (lines.groupby("CodeClient").market.nunique() == 1).all()
    assert (lines.groupby("CodeClient").PRICELIST_CODE.nunique() > 1).sum() == 15


def test_weekly_panel(lines):
    p = al.weekly_panel(lines, DATA)
    assert len(p) == 59771 and not p.duplicated(["customer", "product", "week"]).any()
    assert p.week.max() + pd.Timedelta(days=6) <= al.LAST_FULL_DAY
    near(p.deal_off.mean(), .3169, .0005)


def test_gap_between_files():
    g = dc.gap_table(DATA).mad
    near(g.iloc[0], 409234.68, .5); near(g["= promo_details, invoices that are in sales_rows"], 440132.14, .5); near(g.iloc[-1], 468981.89, .5)
    near(g.iloc[:8].sum(), g.iloc[8], .05)                                        # the causes add up
    near(g.iloc[8] + g.iloc[9], g.iloc[10], .05)
    near(g["Type 40 notes that repeat the deal of the sale just before them"], 19854.39, .5)
    near(g["One order on two invoices, the full deal written on both"], 3601.55, .5)
    near(g["Invoices missing from sales_rows"], 28849.76, .5)
    near(g["Free units valued differently"], 0, .05)


def test_missing_lines_rebuild(head, sales):
    m = dc.missing_lines(DATA)
    assert m.NUMERO_FACTURE.nunique() == 1256 and not m.NUMERO_FACTURE.isin(sales.NUMERO_FACTURE).any()
    near(m.REMISE.sum(), 117085.50, .5); near(m.net.sum(), 1636705.22, 5)


def test_deal_names_coverage(lines, names):
    d = names.join(lines[["REMISE", "PROMO_CODE_ARTICLE", "PROMO_CODE_MIX_ARTICLE"]])
    d = d[d.PROMO_CODE_ARTICLE.isna() & d.PROMO_CODE_MIX_ARTICLE.isna()]
    assert len(d) == 5657 and d.index.is_unique
    assert int(d.deal_code.isna().sum()) == 15
    near(d.REMISE[d.deal_code.notna()].sum() / d.REMISE.sum(), .9986, .0002)
    near(d.REMISE[d.checked].sum() / d.REMISE.sum(), .9391, .0005)
    top = d.groupby("deal_code").REMISE.sum().nlargest(2)
    assert top.index.tolist() == ["PP_MNT_BRZ_SLV>100_13%", "PP_MNT_BRZ_SLV>180_13%"]


def test_deal_names_on_lines_with_a_known_code(lines):
    """Hide the codes, name the deals, compare: right on every single-product line and on 98.9% of basket lines."""
    t = deal_names.name_deals(lines, DATA, use_codes=False).join(lines[["PROMO_CODE_ARTICLE", "PROMO_CODE_MIX_ARTICLE"]])
    a, m = t[t.PROMO_CODE_ARTICLE.notna()], t[t.PROMO_CODE_MIX_ARTICLE.notna()]
    assert (a.deal_code == a.PROMO_CODE_ARTICLE).all()
    near((m.deal_code == m.PROMO_CODE_MIX_ARTICLE).mean(), .9886, .001)
