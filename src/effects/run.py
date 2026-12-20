"""Rebuild every deal result:  .venv/bin/python -m src.effects.run --data ../ArteDrink_Data

Writes grouped results only (no customer or invoice id) to results/effects/.
"""
import argparse
import json
import time
import numpy as np
import pandas as pd
from . import always_on, answers, bars, deals as D, lead as lead5, moves, numbers, raises, whatif
from .common import KEY, OUT, Y0, Y1, attach, enrich, load, loo_days, rng90
from .nir import AFTER, DAYS, REF_PERLIS, REF_STILL, SISTERS, System, against_oujda, draws, estimate, published, timeline
from .text import words
from arte_load import deal_days, read
from discount_checks import missing_lines

T0 = time.time()
BARNOW, BARNEW = 10.5, moves.NEW_BAR


def say(*a):
    print(f"{time.time() - T0:5.0f}s", *a, flush=True)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else (round(float(x)) if abs(x) >= 100 else round(float(x), 4))
    return int(x) if isinstance(x, np.integer) else x


def save(name, obj):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    t = json.dumps(clean(obj), indent=1, ensure_ascii=False)
    assert not any(s in t for s in ("CUST0", "DL0", "S01-", "S16-", "S75-")), f"{name} holds an id"
    p.write_text(t + "\n")


neg = lambda r: {"value": -r["value"], "low": -r["high"], "high": -r["low"]}
show = lambda r: f"{r['value']:+,.0f} [{r['low']:+,.0f}, {r['high']:+,.0f}]"
above = lambda *rs: bool(all(r["low"] > 0 for r in rs))
grow = lambda p, b, n=3: rng90(np.exp(p) - 1, np.exp(b) - 1, n)


def outcome(a, b):
    if above(a, b):
        return "holds"
    return "reverses" if (a["low"] > 0 and b["high"] < 0) or (a["high"] < 0 and b["low"] > 0) else "uncertain"


def rule_base(L, inb):
    t = 0.0
    for i in moves.RULE:
        mk = L.market == "DIRECT_CASA" if i.startswith("direct") else L.market != "DIRECT_CASA"
        t += float(L[mk & L.year & (L.CodeClient != KEY) & L["product"].isin(D.DEALS[i][2]) & ~L.NUMERO_FACTURE.isin(inb)].net.sum())
    return t


def main(folder, n, shifts):
    L, P = load(folder)
    d = attach(L, P)
    net_year = float(L[L.year].net.sum())
    moh = L[(L.market == "INDIRECT_MOH") & (L.CodeClient != KEY)]
    cust = sorted(moh.CodeClient.unique())
    inb = set(P[P.basket13].SINVOICE_CODE)
    facts, totals = D.describe(d, net_year)
    say(f"listed deals cover {totals['covered']:.1%} of {totals['total']:,.0f} MAD")
    lost = enrich(missing_lines(folder))
    L2 = pd.concat([L, lost], ignore_index=True)                       # stress: the invoices missing from sales_rows put back

    # ---- NIR of the deals that switch on and off
    S = System(L)
    five = ["BRZ_500", "MNT_500"]
    spec = {"wholesale-bryza-5l": (five[:1], SISTERS["BRZ_500"], REF_STILL), "wholesale-monta-5l": (five[1:], SISTERS["MNT_500"], REF_STILL),
            "wholesale-perlis-1l": (["PRL_100"], SISTERS["PRL_100"], REF_PERLIS), "rotation-5l": (five, ["SLV_200"], REF_STILL)}
    nir, stress = {}, {}
    for i, (ks, si, ref) in spec.items():
        e = estimate(S, ks, si, ref, n=n, shifts=shifts)
        e["published"] = published(e)
        if i == "rotation-5l" or i.endswith("5l"):
            e["published"]["total_vs_oujda"] = against_oujda(S, L, ks, ks + si, n=n)
        nir[i] = e
        say(i, "NIR", show(e["published"]["total"]))
    il = read(folder, "invoice_lines")
    so = pd.MultiIndex.from_frame(il.loc[il.SOLDOUT == 1, ["SINVOICE_CODE", "PRODUCT_CODE"]].drop_duplicates())
    sold = pd.MultiIndex.from_frame(L[["NUMERO_FACTURE", "CODE_PRODUIT"]]).isin(so)
    half = System(L)
    half.active = half.active & (DAYS < "2016-12-01")[None, :]
    half.year = half.active & (DAYS >= "2015-12-01")[None, :]
    level = System(L)
    level.q = np.arange(len(DAYS)) // 60
    variants = {"main": S, "after-window 28 days": System(L, after=28), "after-window 42 days": System(L, after=42),
                "largest account out": System(L, drop=[moh.groupby("CodeClient").net.sum().idxmax()]), "sold-out lines out": System(L, lines=~sold),
                "missing invoices put back": System(L2), "before December 2016 only": half, "after December 2016 only": System(L, start="2016-12-01"),
                "customer level every 60 days": level}
    for i, (ks, si, ref) in spec.items():
        stress[i] = {nm: {q: e[q] for q in ["own_brand", "sister_brands", "total", "total_vs_reference"]}
                     for nm, s in variants.items() for e in [estimate(s, ks, si, ref, n=600, shifts=0, two_way=False)]}
    still = [p for p in L["product"].unique() if p not in five + ["SLV_200"]]
    e = estimate(S, five, ["SLV_200"], still, n=600, shifts=100, two_way=False)
    stress["rotation-5l"]["reference = all other drinks"] = {"total_vs_reference": e["total_vs_reference"], "placebo_sd": e["placebo"]["total_vs_reference"]["sd"]}
    stress["wholesale-perlis-1l"]["sisters one by one"] = {p: estimate(S, ["PRL_100"], [p], REF_PERLIS, n=400, shifts=0, two_way=False)["sister_brands"]
                                                             for p in ["PRL_25", "PRL_33", "PRL_50", "ZST_100"]}
    save("nir.json", {"method": f"Same customer and quarter, days without the deal; after-window {AFTER} days. Range = wider of customer resampling and shifted calendars.",
                      "scope": "Mohammedia wholesalers, 23 customers, largest account apart", "deals": nir, "stress": stress})
    say("stress done")

    # ---- bars that moved
    dec = bars.december_2016(L, n=n)
    fake = {"before": ("2015-06-01", "2016-02-28"), "after": ("2016-03-01", "2016-11-30")}
    pl = bars.december_2016(L, n=n, eras=fake, bars={(k, e): b for k, b in [("BRZ_500", 10), ("MNT_500", 10), ("PRL_100", 60)] for e in fake})["change"]
    rx = raises.reaction(L, n=n)
    rx2 = raises.reaction(L2, n=600)
    saved = {}
    for k, b in [("BRZ_500", 20), ("MNT_500", 22)]:
        g = moh[(moh["product"] == k) & moh.year & (moh.QTE_PACK > 0)]
        lv = loo_days(moh, k, cust, DAYS, b)[pd.Index(cust).get_indexer(g.CodeClient), pd.Index(DAYS).get_indexer(g.date)]
        q = g[(lv == 1) & (g.bottles >= 10)]
        saved[k] = float((q["list"] * .0909).sum() - q.REMISE.sum())

    X = L[L.market == "DIRECT_CASA"]
    acc = sorted(X[X.NUMERO_FACTURE.isin(inb)].CodeClient.unique())
    X = X[X.CodeClient.isin(acc)]
    el = lambda x: x.BRAND.isin(["SLV", "BRZ", "MNT"]) & ~x.FORMAT.isin([500, 800])
    rest = lambda x: ~el(x)
    EV = [("2016-12-27", 120, 180, 28), ("2017-01-27", 180, 140, 28), ("2017-05-13", 140, 160, 56), ("2017-11-07", 160, 180, 28), ("2017-12-05", 180, 140, 28)]
    W = draws(len(acc), n, np.random.default_rng(3))
    ev = [bars.event(X, el, rest, t, w, acc, W) for t, _, _, w in EV]
    st = [np.log(b / a) for _, a, b, _ in EV]
    one = np.ones((1, len(acc)))
    skip = [pd.Timestamp(e[0]) for e in EV] + [pd.Timestamp("2016-03-11")]
    pb = np.array([(z["raw"][0], z["vs_ref"][0]) for t in pd.date_range("2015-07-01", "2018-01-01", freq="7D") if min(abs((t - a).days) for a in skip) >= 28
                   for z in [bars.event(X, el, rest, t, 28, acc, one)]])
    to200 = np.log(200 / 140) / np.log(1.1)
    pool = {}
    for j, kind in enumerate(["raw", "vs_ref"]):
        p, b = bars.pooled(ev, st, kind)
        h = 1.645 * pb[:, j].std() * np.log(1.1) / np.sqrt(np.sum(np.square(st))) * to200
        r = rng90(p * to200, b * to200)
        pool[kind] = {q: float(np.exp(v) - 1) for q, v in {"value": r["value"], "low": min(r["low"], r["value"] - h), "high": max(r["high"], r["value"] + h)}.items()}

    # ---- the moves
    o, rate = moves.basket_orders(L, d, P)
    usual_b = {r["product"]: r["usual_order_bottles"] for r in dec["eras"] if r["era"] == "after"}
    usual = {"wholesale-bryza-5l": usual_b["Bryza 5L"] / 2, "wholesale-monta-5l": usual_b["Monta 5L"] / 2, "wholesale-perlis-1l": usual_b["Perlis 1L"] / 6}
    tabs = {i: whatif.bar_table(whatif.orders_of(L, d, P, i, rate), i, usual.get(i), n=n) for i in whatif.OPTIONS}
    for i, t in tabs.items():
        save(f"bar/{i}.json", t)
    szA = moves.size_basket(o, [160, 180, 200, 240, 300, 10 ** 6], n=n)
    A = next(x for x in tabs["direct-basket"]["options"] if x["bar"] == 200)
    el_sales = float(X[el(X) & X.year].net.sum())
    yb = moves.rule_lines(L, d)
    rule = {b: moves.size_rule(yb, b, n=n) for b in (12, 15, 20)}
    R = rule[BARNEW]
    base = rule_base(L, inb)
    step = np.log(BARNEW / BARNOW)
    x, wv = rx["steps"], rx["weights"]

    def test(el_, dr, w, c, B=base):
        """Yearly NIR of the raise: the pooled change in net sales after past raises, applied to these products."""
        sd = rx["placebo"][:, c].std() * np.sqrt(np.sum((w * x) ** 2)) / np.sum(w * x * x)
        p, b = el_[c] * step, dr[c] * step
        lo, hi = min(np.percentile(b, 5), p - 1.645 * sd * step), max(np.percentile(b, 95), p + 1.645 * sd * step)
        return {"value": B * (np.exp(p) - 1), "low": B * (np.exp(lo) - 1), "high": B * (np.exp(hi) - 1)}

    t1 = [test(rx["elasticity"], rx["draws"], wv, c) for c in (0, 1)]
    no_oujda = raises.reaction(L, n=600, events=[e for e in raises.RAISES if "OUJDA" not in e[1]])
    t1s = {"every raise counts the same": [test(*rx["equal_weights"], np.ones(len(x)), c) for c in (0, 1)],
           "without Oujda": [{q: base * (np.exp(v * step) - 1) for q, v in rng90(no_oujda["elasticity"][c], no_oujda["draws"][c]).items()} for c in (0, 1)],
           "missing invoices put back": [{q: rule_base(L2, inb) * (np.exp(v * step) - 1) for q, v in rng90(rx2["elasticity"][c], rx2["draws"][c]).items()} for c in (0, 1)]}
    # the same calculation one year earlier, when no minimum had moved (Oujda would need 2014: not in the data)
    quiet = [(k, m, a, b, f, z) for k, m, a, b, f, z in [("BRZ_500", "INDIRECT_MOH", 10, 20, "2016-01-05", "2016-11-30"), ("MNT_500", "INDIRECT_MOH", 10, 22, "2016-01-05", "2016-11-30"),
                                                         ("BRZ_500", "DIRECT_CASA", 12, 20, "2016-07-24", "2017-02-28"), ("MNT_500", "DIRECT_CASA", 12, 16, "2016-07-25", "2017-02-28")]]
    qt = raises.reaction(L, n=n, events=quiet)
    quiet_mad = {nm: {q: base * (np.exp(v * step) - 1) for q, v in rng90(qt["elasticity"][c], qt["draws"][c]).items()} for c, nm in enumerate(["own_past", "vs_other_drinks"])}
    prod = sorted({p for i in moves.RULE for p in D.DEALS[i][2]})
    power = {w: answers.pilot_power(L, prod, inb, w) for w in (56, 182)}
    m = yb.fam < BARNEW
    late = yb.date >= "2017-09-01"
    yb2 = moves.rule_lines(L2, attach(L2, P))
    h = read(folder, "invoice_head")
    when = pd.to_datetime(h.THEDATE).dt.normalize()
    hy = h[(when >= Y0) & (when <= Y1)]
    rule_stress = {"largest account in these deals out": float(np.delete(R["cells"][:, 0], R["cells"][:, 0].argmax()).sum()),
                   "first half, doubled": float(2 * yb.REMISE[m & ~late].sum()), "second half, doubled": float(2 * yb.REMISE[m & late].sum()),
                   "sold-out lines out": float(yb.REMISE[m & ~pd.MultiIndex.from_frame(yb[["NUMERO_FACTURE", "CODE_PRODUIT"]]).isin(so)].sum()),
                   "missing invoices put back": moves.size_rule(yb2, BARNEW, n=600)["saving"]["value"]}
    rot, per = nir["rotation-5l"]["published"], nir["wholesale-perlis-1l"]["published"]
    C1, C2, C3 = neg(rot["total"]), neg(rot["total_vs_oujda"]), neg(rot["total_vs_reference"])
    B1, B2 = per["total"], per["total_vs_reference"]
    sh = lambda r: {q: round(v / net_year, 5) for q, v in r.items()}
    loss = A["impact"]["value"] / el_sales
    mv = {
        "net_sales_year": net_year,
        "A_basket_bar_140_to_200": {
            "before_reaction": A["impact"], "share_of_net_sales": sh(A["impact"]), "break_even_drop_of_affected_orders": A["break_even_drop"],
            "if_fallback_deals_are_ignored": szA[200]["gross"], "break_even_if_ignored": szA[200]["break_even_gross"], "by_bar": szA,
            "basket_discount": float(o.paid.sum()), "same_orders_on_the_standing_deals": float(o.fallback.sum()), "extra_cost_of_the_basket": szA[10 ** 6]["after_fallback"],
            "five_changes": [dict(date=e[0], bar_before=e[1], bar_after=e[2], window_days=e[3], own_past=grow(*z["raw"]), vs_other_products=grow(*z["vs_ref"])) for e, z in zip(EV, ev)],
            "pooled_sales_change_for_140_to_200": pool, "placebo_sd_log_28_days": {"own_past": pb[:, 0].std(), "vs_other_products": pb[:, 1].std()},
            "eligible_net_sales_of_these_accounts": el_sales, "sales_drop_that_cancels_it": loss, "passes": bool(min(pool["raw"]["low"], pool["vs_ref"]["low"]) > -loss)},
        "B_double_perlis_1l_days": {"first_comparison": B1, "with_reference": B2, "own_brand_only": per["own_brand"], "share_of_net_sales": sh(B1),
                                    "break_even": "Pays only if extra days work like today's, and if the Perlis 25cl gain is real.", "passes": above(B1, B2)},
        "C_end_5l_rotation": {"first_comparison": C1, "against_oujda": C2, "against_perlis": C3, "own_brand_only": neg(rot["own_brand"]), "sister_brand": neg(rot["sister_brands"]),
                              "share_of_net_sales": sh(C1), "passes": above(C1, C2)},
        "RULE_single_product_bars_to_12_packs": {
            "before_reaction": R["saving"], "share_of_net_sales": sh(R["saving"]), "break_even_drop_of_affected_orders": R["break_even"], "break_even_drop_of_all_sales_of_these_products": R["saving"]["value"] / base,
            "orders": R["orders"], "accounts": R["accounts"], "sales_affected": R["sales_affected"], "sales_of_these_products": base, "by_deal": R["by_deal"],
            "other_bars": {b: r["saving"] for b, r in rule.items()}, "stress": rule_stress,
            "after_reaction_from_past_raises": t1, "after_reaction_stress": t1s, "pilot_power": power, "passes": above(*t1)},
        "missing_invoices_share_of_value_year": float(hy.AMOUNT[~hy.SINVOICE_CODE.isin(L.NUMERO_FACTURE)].sum() / hy.AMOUNT.sum()),
    }
    ok = [q for q, v in mv.items() if isinstance(v, dict) and v.get("passes")]
    mv["choice"] = {"rule": "Largest move above zero under both comparisons. A only if past bar changes rule out a loss beyond its break-even. Otherwise the bar rule itself.",
                    "passed": ok, "lead": ok[0] if ok else "RULE_single_product_bars_to_12_packs", "status": "supported" if ok else "pilot only: no move passed",
                    "final": "Not followed. The team leads with the wholesalers' 5L deals on fewer days: see lead.json. Chosen after seeing results."}
    save("moves.json", mv)
    save("bar_changes.json", {"december_2016": dec, "placebo_fake_date_1_march_2016": pl, "discount_the_doubling_saves_a_year": saved, "year_after_a_raise": rx["rows"],
                              "placebo_sd_log": {"own_past": rx["placebo"][:, 0].std(), "vs_other_products": rx["placebo"][:, 1].std(), "cases": len(rx["placebo"])},
                              "one_year_earlier_with_no_raise": {"yearly_mad": quiet_mad, "rows": qt["rows"]}, "reading": "Cannot tell, in either direction. The same calculation in a period with no raise also gives a drop.",
                              "notes": ["Happen-anyway falls partly by construction: fewer full-price orders reach a higher bar.",
                                        "Usual order = the middle customer's own median on deal-free days. All-orders medians lean to a few frequent big buyers; they are reported too.",
                                        "Perlis 1L is a weak reference: its bar stayed at 60 to 66 bottles on its own deals, but only 12 such lines follow December 2016 and other deals had lower bars.",
                                        "Oujda doubled its 5L bar on 27 September 2016. Only 4 customers: its ranges are fragile.",
                                        "Direct Monta is not a clean raise: 20 bottles from 25 July to 12 September 2017, then 16 bottles at 11%, plus a 10-bottle tier at 9% from 26 September. Direct Bryza had offers at 16 and 18 bottles between March and July 2017."]})
    say("lead:", mv["choice"]["lead"], "|", mv["choice"]["status"])

    # ---- the lead: fewer 5L deal days
    ld = lead5.build(L, S, nir, stress["rotation-5l"], net_year, n, min(shifts, 150))
    tl = ld.pop("test1")
    tl["sentence"] = ("Against any day without the deal, cutting deal days loses sales. But most of those days come just after a deal, so they are not normal days. "
                      "Against days clear of the deal and the five weeks after, the range includes zero: we cannot tell.")
    save("lead.json", {**ld, "test1": "test1_5l_half_days in test1.json"})
    say("the lead", show(ld["move"]["half_the_days"]), "| Test 1:", tl["outcome"])

    # ---- Test 1
    dec_ = lambda r, yes, no: yes if r["low"] > 0 else (no if r["high"] < 0 else "Cannot tell")
    ow, oc = outcome(*t1), outcome(C1, C2)
    save("test1.json", {
        "test1_5l_half_days": tl,
        "test1": dict(recommendation=f"Lift the minimum of the standing single-product deals from 10-11 to {BARNEW} packs, as a test",
                      alternative="Sales after past raises moved with the season or the market, not with the minimum.",
                      assumption="Compare with the same accounts one year earlier, then take away the change on their other drinks.",
                      comparisons=[dict(label="Same accounts, same season a year before", nir=t1[0], decision=dec_(t1[0], "Raise", "Do not raise")),
                                   dict(label="The same, minus the change on their other drinks", nir=t1[1], decision=dec_(t1[1], "Raise", "Do not raise"))],
                      outcome=ow, sentence="Past raises do not tell us what a raise does. Next to other drinks, a period with no raise shows an even larger drop."),
        "test1_rotation_5l": dict(recommendation="End the Bryza and Monta 5L rotation for wholesalers", alternative="The 5L deals ran in weak weeks, so sister brands fell for another reason.",
                                  assumption="Compare with the customer's own deal-free days, then take away what Oujda wholesalers did on the same days.",
                                  comparisons=[dict(label="Own deal-free days, Sel Va 2L counted", nir=C1, decision=dec_(C1, "End", "Keep")),
                                               dict(label="The same, against Oujda wholesalers", nir=C2, decision=dec_(C2, "End", "Keep"))],
                                  outcome=oc, sentence="Ending the rotation looks slightly good on own days, but no comparison is precise enough to act on.")})

    # ---- deals that never stop
    save("always_on.json", always_on.build(L, P, d, szA[10 ** 6]["after_fallback"], rot, n))
    say("always-on deals")

    # ---- timelines
    expl = ("We compare each week with what the same customers bought on days without the deal, in the same quarter. "
            "Weeks just after a deal are tracked too, because customers who stocked up buy less.")
    shown = {"wholesale-5l": nir["rotation-5l"], "wholesale-perlis-1l": nir["wholesale-perlis-1l"]}   # the deals on screen that have a NIR
    for i, ks in [("wholesale-5l", five), ("wholesale-perlis-1l", ["PRL_100"])]:
        rows, err = timeline(S, ks)
        e = shown[i]["published"]
        save(f"timeline/{i}.json", dict(deal_id=i, weeks=rows, during=e["during"], after=e["after"], sister_brands=e["sister_brands"], total=e["total"], model_explained=expl, typical_error=round(err, 2), **(lead5.screen(ld) if i == "wholesale-5l" else {})))

    # ---- one-line answers
    q1, q2, q3 = answers.free_or_percent(L, d, n), answers.returns(L), answers.dependence(L)
    pc = lambda v, k=0: f"{100 * v:.{k}f}%"
    rp = lambda r: f"{100 * r['value']:+.0f}% [{100 * r['low']:+.0f}, {100 * r['high']:+.0f}]"
    save("answers.json", {
        "free_units_or_percent": {**q1, "line": f"Free units hold {pc(q1['share_free'])} of discount value. Sales rose {rp(q1['lift_free'])} on free-unit days and {rp(q1['lift_percent'])} on % off days. The gap, {rp(q1['lift_difference'])}, is too wide to name a winner."},
        "returns": {**q2, "line": f"Returns are {pc(q2['share_of_sales'], 1)} of sales: {pc(q2['after_deal'], 2)} after a deal, {pc(q2['after_full_price'], 2)} after full price. They change no result."},
        "deal_dependent_accounts": {**q3, "line": f"The median direct account buys {pc(q3['direct']['median'])} of its value on a deal, the median wholesaler {pc(q3['wholesale']['median'])}. {q3['direct']['over_80']} of {q3['direct']['accounts']} direct accounts are above 80%."}})

    # ---- the deals, in the contract's fields
    cal = deal_days(L, folder)
    used = d[d.year & (D.assign(d) == "direct-basket")].date.unique()

    def share(i):
        _, seg, prods, *_r = D.DEALS[i]
        if i == "direct-basket":                                       # a day counts if an order used it within a week
            t = pd.Series(1.0, index=pd.DatetimeIndex(used)).reindex(pd.date_range(Y0, Y1)).fillna(0)
            return float(t.rolling(15, center=True, min_periods=1).max().mean())
        if i == "wholesale-5l":                                        # at least one of the two runs
            return ld["customer_days_free"]["either"]["deal_days_last_year"]
        if i in shown:
            return nir[i]["live_share_year"]
        if i == "key-account-50cl":
            return 1.0
        if i == "wholesale-range":
            return None
        mk = "DIRECT_CASA" if seg == "direct" else "INDIRECT_MOH"
        ps = [p for p in prods if (mk, p) in cal]
        return float(np.average([cal[mk, p].loc[:, Y0:Y1].values.mean() for p in ps], weights=[L[(L.market == mk) & (L["product"] == p) & L.year].net.sum() for p in ps]))

    after = {r["product"]: r for r in dec["eras"] if r["era"] == "after"}
    names = {"wholesale-perlis-1l": "Perlis 1L"}                       # the two 5L brands differ too much for one figure: see deals_detail.json
    T = words(nir, szA[10 ** 6]["after_fallback"], R["by_deal"], o.paid.sum(), BARNEW)
    out, detail = [], {}
    for i, (name, seg, prods, typ, offer, bar) in D.DEALS.items():
        f = facts[i]
        kind, verdict, strength, action, why, over, nonir = T[i]
        out.append(dict(id=i, name=name, segment=seg, brands=sorted({D.BRAND[p.split("_")[0]] for p in prods}) if prods else ["monta", "perlis", "selva", "zesta"], promo_type=typ,
                        no_code=bool(f["hidden_share"] > .5), offer=offer, bar=dict(value=bar[0], unit=bar[1]) if bar else None,
                        usual_order=dict(value=usual[i], unit="packs") if i in usual else None, spend=round(f["spend"]), sales=round(f["sales"]), orders=f["orders"], accounts=f["accounts"],
                        deal_days_share=share(i), happen_anyway=after[names[i]]["happen_anyway"] if i in names else None, nir=shown[i]["published"]["total"] if i in shown else None,
                        kind=kind, verdict=verdict, evidence=strength, action=action, why=why, overturn=over))
        detail[i] = {**f, "why_no_nir": nonir, "nir_parts": shown[i]["published"] if i in shown else None}
    for i, nm in {"wholesale-bryza-5l": "Bryza 5L", "wholesale-monta-5l": "Monta 5L"}.items():
        detail[i] = {**facts[i], "shown_as": "wholesale-5l", "usual_order_packs": usual[i], "happen_anyway": after[nm]["happen_anyway"], "deal_days_share": nir[i]["live_share_year"], "why_no_nir": None, "nir_parts": nir[i]["published"]}
    out.sort(key=lambda z: -z["spend"])
    save("deals.json", out)
    save("deals_detail.json", {"totals": totals, "deals": detail})
    brands = {"selva": "Sel Va", "monta": "Monta", "bryza": "Bryza", "perlis": "Perlis", "vivra": "Vivra", "zesta": "Zesta"}
    lab = lambda m_: [dict(id=a, label=b) for a, b in m_.items()]
    save("meta.json", dict(sample=False, period={"from": str(Y0.date()), "to": str(Y1.date())}, segments=lab({"direct": "Direct accounts", "wholesale": "Wholesalers", "key_account": "Largest account"}), brands=lab(brands),
                           promo_types=lab({"single_free": "Single product, free units", "single_pct": "Single product, % off", "basket_free": "Basket, free units", "basket_pct": "Basket, % off"}),
                           lead_deal_id="wholesale-5l", net_sales_year=round(net_year), spend_year=round(totals["total"])))

    # ---- numbers for the deck
    num = lambda r, f=1.0, k=0: {q: (round(v * f, k) if k else int(round(v * f))) for q, v in r.items()}
    eras = {(r["product"], r["era"]): r for r in dec["eras"]}
    hd, lab5 = ld["move"], lead5.YEAR_LABEL.lower()
    bar = "Minimums to 12 packs (not the lead): "
    N = {"net_sales_year": (dict(value=round(net_year)), "MAD", "Net sales, last 12 months, VAT included"), "spend_year": (dict(value=round(totals["total"])), "MAD", "Discounts given, last 12 months (REMISE)"),
         "hidden_share": (dict(value=round(100 * totals["hidden_share_all"])), "%", "Discount value with no promo code in the sales file, all years"),
         "hidden_share_year": (dict(value=round(100 * totals["hidden_share_year"])), "%", "The same, last 12 months"),
         "lead_impact": (num(hd["half_the_days"]), "MAD", "Half as many 5L deal days, " + lab5), "lead_impact_share": (num(hd["half_the_days"], 100 / net_year, 2), "%", "The same, as a share of net sales"),
         "lead_bar_now": (dict(value=11), "packs", bar + "minimum today"), "lead_bar_new": (dict(value=BARNEW), "packs", bar + "minimum to test"),
         "lead_break_even": (dict(value=round(100 * hd["break_even"]["share_that_must_come_back"])), "%", "Share of the dip and Sel Va 2L loss that must come back for the move to pay"),
         "bar_rule_impact": (num(R["saving"]), "MAD", bar + "discount no longer paid, before customers react"), "bar_rule_break_even": (dict(value=round(100 * R["break_even"], 1)), "%", bar + "drop in affected orders at which it stops paying"),
         "reset_bar_before": (dict(value=10), "bottles", "Monta 5L, wholesalers: bar before"), "reset_bar_after": (dict(value=22), "bottles", "Monta 5L, wholesalers: bar after"),
         "reset_anyway_before": (num(eras["Monta 5L", "before"]["happen_anyway"], 100), "%", "Monta 5L: orders that would happen anyway, before"),
         "reset_anyway_after": (num(eras["Monta 5L", "after"]["happen_anyway"], 100), "%", "Monta 5L: the same, after"),
         "case_own_brand": (num(rot["own_brand"], 1 / 52), "MAD", "5L rotation: weekly effect on Bryza and Monta 5L, weeks after included"),
         "case_sister_brand": (num(rot["sister_brands"], 1 / 52), "MAD", "5L rotation: weekly effect on Sel Va 2L"),
         "test1_first": (num(tl["comparisons"][0]["nir"]), "MAD", "Half as many 5L deal days. " + tl["comparisons"][0]["label"]), "test1_second": (num(tl["comparisons"][1]["nir"]), "MAD", "Half as many 5L deal days. " + tl["comparisons"][1]["label"]),
         "basket_cost_on_paper": (dict(value=round(o.paid.sum())), "MAD", "13% basket: discount invoiced"), "basket_extra_cost": (num(szA[10 ** 6]["after_fallback"]), "MAD", "13% basket: cost above the standing deals"),
         "move_a_impact": (num(A["impact"]), "MAD", "Basket minimum 140 to 200 packs, before customers react"), "move_a_break_even": (dict(value=round(100 * A["break_even_drop"], 1)), "%", "Its break-even"),
         "move_b_impact": (num(B1), "MAD", "Twice as many Perlis 1L deal days"), "move_c_impact": (num(C1), "MAD", "End the 5L rotation")}
    save("effects_numbers.json", {"numbers": {a: {**v, "unit": u, "label": t} for a, (v, u, t) in N.items()},
                                  "words": {"lead_action": {"value": lead5.ACTION}, "test1_outcome": {"value": tl["outcome"]}}})
    numbers.build()
    say("done")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="../ArteDrink_Data")
    a.add_argument("--draws", type=int, default=2000)
    a.add_argument("--shifts", type=int, default=400)
    z = a.parse_args()
    main(z.data, z.draws, z.shifts)
