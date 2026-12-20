"""The lead: run the wholesalers' Bryza and Monta 5L deals on half as many days, with breaks longer than the after-window.

Written down before any figure of this step was computed:
  ADVICE RULE   range of what the deals add a year wholly above zero: "Keep the days". Wholly below zero: "Cut the days".
                Range with zero inside: "Cannot tell". The same rule for every way of counting.
  DIFFERENCE    Bryza and Monta may get different advice only if the range of their difference excludes zero.
  LINK          main assumption: every deal day taken away takes its own share with it: what it added that day, the dip after,
                and the Sel Va 2L loss. Second assumption, as a check: the dip exists or not, whatever the number of deal days.
"""
import numpy as np
from .common import rng90
from .nir import DAYS, System, draws, widen

FIVE = ["BRZ_500", "MNT_500"]
OUTCOMES = [["BRZ_500"], ["MNT_500"], ["SLV_200"]]
ON, OFF = 14, 49                                                       # one example calendar: both deals together, 2 weeks on, 7 off
ACTION = "Cut the wholesalers' Bryza and Monta 5L deals to half as many days: both together, 2 weeks on, then 7 weeks off."
YEAR_LABEL = "Average effect 2015 to 2018, applied to last year's deal days"


class Present(System):
    """The second assumption: after-days count once, however many deal days came before."""
    def design(self, live=None, shift=0):
        X = super().design(live, shift).copy()
        for j in range(len(self.deals)):
            X[..., 3 * j + 1:3 * j + 3] = X[..., 3 * j + 1:3 * j + 3] > 0
        return X


class AnyOtherDay(System):
    """Test 1, first comparison: the dip after a deal is treated as a normal day."""
    def design(self, live=None, shift=0):
        X = super().design(live, shift).copy()
        for j in range(len(self.deals)):
            X[..., 3 * j + 1:3 * j + 3] = 0
        return X


def coefs(s, F, wc=None, wq=None):
    S, K = F["S"], F["K"]
    nC, nQ = S.shape[:2]
    wc = np.ones((1, nC)) if wc is None else wc
    wq = np.ones((len(wc), nQ)) if wq is None else wq
    T = np.einsum("bi,bj,ijkl->bkl", wc, wq, S, optimize=True)
    return np.linalg.solve(T[:, :K, :K] + 1e-6 * np.eye(K), T[:, :K, K:])


def pieces(s, B, E, wc):
    """MAD a year [draw, deal, part, outcome]: the two 5L deals; parts = on the day, after; outcomes = Bryza, Monta, Sel Va 2L."""
    e = wc @ E
    v = (e[:, :, None] * B[:, :E.shape[1]]).reshape(len(wc), len(s.deals), 3, -1)
    v = np.stack([v[:, :, 0], v[:, :, 1] + v[:, :, 2]], 2)
    return v[:, [s.deals.index(k) for k in FIVE]]


def tables(v):
    """Cumulative counts: one deal at a time, both, and Monta minus Bryza."""
    d = np.arange(2)
    dur, aft = v[:, d, 0, d], v[:, d, 1, d]                            # own brand
    other5 = np.stack([v[:, 0, :, 1].sum(1), v[:, 1, :, 0].sum(1)], 1)
    sel = v[:, :, :, 2].sum(2)
    # both deals: the two 5L brands count as one group, as in nir.json, so what one takes from the other is already out
    both = {"deal_days_only": v[:, :, 0, :2].sum((1, 2)), "plus_weeks_after": v[:, :, :, :2].sum((1, 2, 3)), "plus_sel_va_2l": v.sum((1, 2, 3))}
    out = {"both": both, "bryza": {"deal_days_only": dur[:, 0], "plus_weeks_after": (dur + aft)[:, 0], "plus_sister_brands": (dur + aft + other5 + sel)[:, 0]},
           "monta": {"deal_days_only": dur[:, 1], "plus_weeks_after": (dur + aft)[:, 1], "plus_sister_brands": (dur + aft + other5 + sel)[:, 1]}}
    out["monta_minus_bryza"] = {k: out["monta"][k] - out["bryza"][k] for k in out["monta"]}
    out["parts"] = {"after": aft.sum(1), "other_5l_brand": other5.sum(1), "sel_va_2l": sel.sum(1)}
    return out


def measure(s, n, shifts, seed=61):
    """Value and 90% range of every count: the wider of customer resampling and shifted calendars."""
    rng = np.random.default_rng(seed)
    F = s.fit(OUTCOMES)
    one, W = np.ones((1, len(s.cust))), draws(len(s.cust), n, rng)
    p, b = tables(pieces(s, coefs(s, F), F["E"], one)), tables(pieces(s, coefs(s, F, W), F["E"], W))
    q = tables(pieces(s, coefs(s, F, W, draws(F["S"].shape[1], n, rng)), F["E"], W))
    lo, hi = 60, len(DAYS) - 60
    fk = []
    for k in rng.integers(lo, hi, shifts):
        G = s.fit(OUTCOMES, shift=int(k))
        fk.append(tables(pieces(s, coefs(s, G), G["E"], one)))
    out = {}
    for g in p:
        out[g] = {}
        for k in p[g]:
            r, sd = rng90(p[g][k][0], b[g][k]), float(np.std([f[g][k][0] for f in fk]))
            h = 1.645 * sd
            out[g][k] = {"value": r["value"], "low": min(r["low"], r["value"] - h), "high": max(r["high"], r["value"] + h),
                         "fake_calendars_as_large": float(np.mean([abs(f[g][k][0]) >= abs(r["value"]) for f in fk])), "quarters_resampled_too": rng90(p[g][k][0], q[g][k])}
    return out


def advice(r):
    return "Keep the days" if r["low"] > 0 else ("Cut the days" if r["high"] < 0 else "Cannot tell")


plain = lambda r: {k: r[k] for k in ("value", "low", "high")}
scale = lambda r, f: {"value": r["value"] * f, **dict(zip(("low", "high"), sorted((r["low"] * f, r["high"] * f))))}


def screen(ld):
    """The two optional lists of the timeline: the ways of counting, and the plans against today."""
    ids = {"deal_days_only": "days", "plus_weeks_after": "after", "plus_sel_va_2l": "sister"}
    views = [dict(id=ids[w["id"]], label=w["label"], **w["nir"], advice=w["advice"]) for w in ld["three_ways_of_counting"]]
    d, m = ld["customer_days_free"]["either"]["deal_days_last_year"], ld["move"]
    said = lambda r, word: word if advice(r) == "Cannot tell" else ("It pays" if r["low"] > 0 else "It loses sales")
    plans = [dict(id="today", label="As last year", deal_days_share=d, value=0.0, low=0.0, high=0.0, advice="The starting point."),
             dict(id="half", label="Half the days, real breaks", deal_days_share=d / 2, **m["half_the_days"], advice=said(m["half_the_days"], "Our choice. The range includes zero, so review it against the breaks.")),
             dict(id="stop", label="Stop completely", deal_days_share=0.0, **m["stop_completely"], advice=said(m["stop_completely"], "Cannot tell. A bigger bet on the same evidence."))]
    return {"views": views, "plans": plans}


def free_days(s):
    """Share of customer-days with no deal and no deal in the last 35 days: the only days that show plain sales."""
    f = {}
    c = lambda a: np.cumsum(np.pad(a, ((0, 0), (s.after + 1, 0))), 1)
    for nm, a in {"bryza": s.live["BRZ_500"], "monta": s.live["MNT_500"], "either": np.maximum(s.live["BRZ_500"], s.live["MNT_500"])}.items():
        k = c(a)
        past = k[:, s.after:-1] - k[:, :-s.after - 1]
        z = (a == 0) & (past == 0)
        v = (a.mean(0) > .5).astype(int)[-365:]
        e = np.flatnonzero(np.diff(np.r_[-1, v, -1]))
        f[nm] = {"deal_days_last_year": a[s.year].mean(), "deal_days_all_years": a[s.active].mean(), "free_last_year": z[s.year].mean(), "free_all_years": z[s.active].mean(),
                 "longest_break_last_year_days": int(max(j - i for i, j in zip(e[:-1], e[1:]) if v[i] == 0))}
    return f


def calendar(s, n, shifts, seed=62):
    """The example calendar against last year's, under both assumptions. Averaged over the starting week of the cycle."""
    rng = np.random.default_rng(seed)
    one, W = np.ones((1, len(s.cust))), draws(len(s.cust), n, rng)
    t = np.arange(len(DAYS))
    plans = [{**s.live, **{k: np.broadcast_to((((t + o) % (ON + OFF)) < ON).astype(float), s.live[k].shape) for k in FIVE}} for o in range(0, ON + OFF, 7)]
    j = [3 * s.deals.index(k) + i for k in FIVE for i in range(3)]

    def change(F, E1, B, w):
        return np.einsum("bk,bko->b", w @ (E1 - F["E"])[:, j], B[:, j])

    X1 = np.mean([np.einsum("it,itk->ik", s.year.astype(float), s.design(live=p)[..., :3 * len(s.deals)]) for p in plans], 0)
    F = s.fit(OUTCOMES)
    v, b = change(F, X1, coefs(s, F), one)[0], change(F, X1, coefs(s, F, W), W)
    fk = []
    for k in rng.integers(60, len(DAYS) - 60, shifts):
        G = s.fit(OUTCOMES, shift=int(k))
        fk.append(change(G, X1, coefs(s, G), one)[0])
    r, h = rng90(v, b), 1.645 * np.std(fk)
    return {"value": r["value"], "low": min(r["low"], v - h), "high": max(r["high"], v + h)}


def can_we_see_it(L, seed=63):
    """What one year on the example calendar could show: the spread of the yearly total when that calendar is laid on past years."""
    v = []
    for a, z in (("2015-03-01", "2016-02-29"), ("2016-03-01", "2017-02-28"), ("2017-03-01", "2018-02-28")):
        for o in range(0, ON + OFF, 9):
            s = System(L, start=a)
            t = np.arange(len(DAYS))
            s.live = {**s.live, **{k: np.broadcast_to((((t + o) % (ON + OFF)) < ON).astype(float), s.live[k].shape) for k in FIVE}}
            s.active = s.active & (DAYS <= z)[None, :]
            s.year = s.active
            F = s.fit(OUTCOMES)
            v.append(tables(pieces(s, coefs(s, F), F["E"], np.ones((1, len(s.cust)))))["both"])
    f = lambda k: 2.49 * float(np.std([x[k][0] for x in v]))
    return {"smallest_yearly_total_one_year_can_show": f("plus_sel_va_2l"), "smallest_deal_day_gain_one_year_can_show": f("deal_days_only"), "tries": len(v), "basis": "5% one-sided test, 80% power"}


def test1(S, L, total, n, shifts):
    """Same KPI (net sales of the two 5L brands and Sel Va 2L, a year, of halving the deal days). One assumption changes: what a normal day is."""
    naive = plain(measure(AnyOtherDay(L), n, shifts, seed=64)["both"]["plus_sel_va_2l"])
    a, b = scale(naive, -.5), scale(total, -.5)
    dec = lambda r: "Cut the days" if r["low"] > 0 else ("Keep the days" if r["high"] < 0 else "Cannot tell")
    da, db = dec(a), dec(b)
    oc = "uncertain" if "Cannot tell" in (da, db) else ("holds" if da == db else "reverses")
    return dict(recommendation=ACTION, alternative="Sales after a deal are normal sales, not a dip that the deal caused.",
                assumption="What counts as a normal day: any day without the deal, or only days that are also clear of the five weeks after one.",
                comparisons=[dict(label="Against any day without the deal", nir=a, decision=da), dict(label="Against days clear of the deal and the five weeks after", nir=b, decision=db)],
                outcome=oc, sentence="")


def build(L, S, nir, stress, net_year, n, shifts):
    X = S.L
    last = System(L, start="2017-03-01")
    m, y = measure(S, n, shifts), measure(last, n, shifts)
    halves = {"before December 2016": None, "from December 2016": measure(System(L, start="2016-12-01"), 600, 60)["both"]["plus_sel_va_2l"]}
    h1 = System(L)
    h1.active = h1.active & (DAYS < "2016-12-01")[None, :]
    h1.year = h1.active & (DAYS >= "2015-12-01")[None, :]
    halves["before December 2016"] = measure(h1, 600, 60)["both"]["plus_sel_va_2l"]
    # one source for the main figures: the published values of nir.json
    col = {"deal_days_only": "during", "plus_weeks_after": "own_brand", "plus_sel_va_2l": "total", "plus_sister_brands": "total"}
    pub = lambda i, ks: {k: {**nir[i]["published"][col[k]], "fake_calendars_as_large": nir[i]["placebo"][col[k]]["share_as_large"]} for k in ks}
    cnt = pub("rotation-5l", m["both"])
    deal = {"bryza": pub("wholesale-bryza-5l", m["bryza"]), "monta": pub("wholesale-monta-5l", m["monta"])}
    rows = [("deal_days_only", "Deal days only"), ("plus_weeks_after", "Plus the 5 weeks after"), ("plus_sel_va_2l", "Plus Sel Va 2L")]
    ways = [dict(id=k, label=l, nir=plain(cnt[k]), advice=advice(cnt[k]), last_year_alone=plain(y["both"][k]), advice_last_year_alone=advice(y["both"][k]),
                 fake_calendars_as_large=cnt[k]["fake_calendars_as_large"]) for k, l in rows]
    T, D = plain(cnt["plus_sel_va_2l"]), plain(cnt["deal_days_only"])
    half, stop = scale(T, -.5), scale(T, -1)
    share = lambda r: {k: v / net_year for k, v in r.items()}
    g = X[X.year & X.discounted & X["product"].isin(FIVE)]
    disc = float(g.REMISE.sum())
    give, back = D["value"] / 2, (D["value"] - T["value"]) / 2
    move = dict(
        before="Deals as they ran last year", after="Half as many deal days, with breaks of more than 35 days for both deals at once",
        half_the_days=half, share_of_net_sales=share(half), stop_completely=stop, stop_share_of_net_sales=share(stop), last_year_alone={"half_the_days": scale(plain(y["both"]["plus_sel_va_2l"]), -.5), "stop_completely": scale(plain(y["both"]["plus_sel_va_2l"]), -1)},
        link="Each deal day taken away takes its own share with it: what it added that day, the dip after, and the Sel Va 2L drop. Half the days means half the effect.",
        discounts=dict(given_last_year=disc, no_longer_given=disc / 2, note="Paid only if no order moves into the remaining deal days. Already inside the net sales figure: do not add it."),
        break_even=dict(sales_given_up=give, sales_that_should_come_back=back, share_that_must_come_back=give / back,
                        line="The move pays if at least this share of the estimated dip and Sel Va 2L drop really comes back."),
        if_we_are_wrong=dict(low_end=half["low"], nothing_comes_back=scale(D, -.5), stop_and_nothing_comes_back=scale(D, -1)),
        example_calendar=dict(days_on=ON, days_off=OFF, share_of_days=ON / (ON + OFF), each_day_counts=calendar(S, n, shifts), dip_once_per_break=calendar(Present(L), n, shifts),
                              note="Both deals together, 2 weeks on and 7 weeks off: 22% of days each, against 51% and 37% last year. Two ways to link fewer days to the effect."))
    ao = stress["reference = all other drinks"]
    ouj = nir["rotation-5l"]["published"]["total_vs_oujda"]
    per = nir["rotation-5l"]["published"]["total_vs_reference"]
    return dict(label=YEAR_LABEL, scope="Mohammedia wholesalers, 23 customers, largest account apart", advice_rule="Range wholly above zero: keep the days. Wholly below: cut the days. Zero inside: cannot tell.",
                three_ways_of_counting=ways, move=move, parts={k: nir["rotation-5l"]["published"][k] for k in ("during", "after", "sister_brands")}, by_deal={k: {a: {**plain(b), "advice": advice(b)} for a, b in v.items()} for k, v in deal.items()},
                monta_minus_bryza={"all_years": m["monta_minus_bryza"], "last_year_alone": y["monta_minus_bryza"]},
                last_year_alone=y, halves=halves, customer_days_free=free_days(S), quarters_resampled_too=nir["rotation-5l"]["two_way"]["total"],
                one_year_test=can_we_see_it(L), test1=test1(S, L, T, n, shifts), other_references={"move_against_oujda": scale(ouj, -.5), "move_against_perlis": scale(per, -.5), "move_against_all_other_drinks": scale(widen(ao["total_vs_reference"], ao["placebo_sd"]), -.5),
                                  "reading": "Next to other drinks, the 5L deals look better and the move worse. Other drinks sold less on deal days: either the deals ran in weak weeks, or they also take from other drinks. The data cannot separate the two."},
                move_under_other_choices={k: scale(v["total"], -.5) for k, v in stress.items() if "total" in v and k != "main"})
