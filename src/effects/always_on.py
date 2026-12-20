"""Deals that never stop: what happened when they began, how dependent accounts are, and what an on/off schedule could show.

Choices fixed before any result: main window 6 months, the first 30 days left out (a first basket order is large by
construction), reference = DIRECT accounts that never used the basket. 12 months and no gap are stress runs.
Added after seeing the first result (a rise of several hundred percent is not believable): the same accounts' products
outside the basket, the observed MAD, and the runs that leave accounts out.
"""
import numpy as np
import pandas as pd
from . import deals as D
from .common import KEY, LAST_FULL_DAY, Y0, Y1, matrix, rng90
from .nir import DAYS, SWITCH, System, draws

WATER = lambda x: x.BRAND.isin(["SLV", "BRZ", "MNT"]) & ~x.FORMAT.isin([500, 800])
SMALL = ["SLV_150", "SLV_50", "SLV_33", "MNT_150", "MNT_50", "MNT_33"]
LARGE = ["SLV_200", "BRZ_500", "MNT_500", "PRL_100", "PRL_50", "PRL_33"]
pct = lambda p, b: rng90(np.exp(p) - 1, np.exp(b) - 1, 3)


def wide(r, sd):
    """Wider of customer resampling and the spread of fake starts; r and the result are shares, sd is in logs."""
    v, h = np.log1p(r["value"]), 1.645 * sd
    return {"value": r["value"], "low": min(r["low"], float(np.expm1(v - h))), "high": max(r["high"], float(np.expm1(v + h)))}


def rates(C, t, days, gap):
    """Daily sales of each row after and before position t; the part before may be shorter, never under 90 days."""
    a, z = t + gap, min(t + gap + days, C.shape[1] - 1)
    b = max(t - days, 0)
    return (C[:, z] - C[:, a]) / max(z - a, 1), (C[:, t] - C[:, b]) / max(t - b, 1)


def start_effect(Y, starts, ctrl, days=182, gap=30, wi=None, wc=None, mad=False):
    """Log change of the starters' sales after / before, alone and against the reference on the same days."""
    C = np.concatenate([np.zeros((len(Y), 1)), np.cumsum(Y, 1)], 1)
    wi = np.ones((1, len(starts))) if wi is None else wi
    wc = np.ones((1, len(ctrl))) if wc is None else wc
    post = pre = exp = 0.0
    for j, (i, t) in enumerate(starts):
        p, b = rates(C, t, days, gap)
        r = (wc @ p[ctrl]) / np.maximum(wc @ b[ctrl], 1e-9)
        post, pre, exp = post + wi[:, j] * p[i], pre + wi[:, j] * b[i], exp + wi[:, j] * b[i] * r
    eps = 1e-9
    if mad:                                                            # MAD over the window, not a ratio
        return (post - pre) * days, (post - exp) * days
    return np.log(np.maximum(post, eps) / np.maximum(pre, eps)), np.log(np.maximum(post, eps) / np.maximum(exp, eps))


def basket_start(L, P, n, seed=31):
    X = L[(L.market == "DIRECT_CASA") & WATER(L)]
    B = P[P.basket13 & (P.market == "DIRECT_CASA") & (P.date <= LAST_FULL_DAY)]
    days = pd.date_range(L.date.min(), LAST_FULL_DAY)
    cust = sorted(L[L.market == "DIRECT_CASA"].CodeClient.unique())
    net, lst = matrix(X, cust, days), matrix(X, cust, days, "list")
    uses = B.groupby("CodeClient").agg(f=("date", "min"), k=("SINVOICE_CODE", "nunique"))
    pos = {c: (days.get_loc(r.f), r.k) for c, r in uses.iterrows()}
    ctrl = [i for i, c in enumerate(cust) if c not in pos]
    allst = [(cust.index(c), t) for c, (t, _) in pos.items() if t >= 90 and t + 120 < len(days)]
    regular = [(cust.index(c), t) for c, (t, k) in pos.items() if t >= 90 and t + 120 < len(days) and k >= 5]
    cut = days.get_loc(pd.Timestamp("2015-04-27"))
    aprilcut = [s for s in allst if cut <= s[1] <= cut + 45]
    rng = np.random.default_rng(seed)
    out = {"basket_orders_first_month_of_data": int((B.date <= "2015-01-31").sum()), "accounts_ever": len(pos), "accounts_with_no_before": int(sum(t < 90 for t, _ in pos.values())),
           "accounts_with_a_visible_start": len(allst), "reference_accounts": len(ctrl), "share_of_last_year_sales_with_no_before": float(
               X[X.year & X.CodeClient.isin([c for c, (t, _) in pos.items() if t < 90])].net.sum() / X[X.year & X.CodeClient.isin(B[(B.date >= Y0) & (B.date <= Y1)].CodeClient)].net.sum())}

    def run(Y, st, days_=182, gap=30):
        wi, wc = draws(len(st), n, rng), draws(len(ctrl), n, rng)
        p, b = start_effect(Y, st, ctrl, days_, gap), start_effect(Y, st, ctrl, days_, gap, wi, wc)
        fk = []                                                        # same accounts, random dates a year or more after the true start
        for _ in range(300):
            f = [(i, int(rng.integers(t + 365, len(days) - 150))) for i, t in st if t + 365 < len(days) - 150]
            if len(f) >= 2:
                fk.append([v[0] for v in start_effect(Y, f, ctrl, days_, gap)])
        fk = np.array(fk)
        r = {}
        for c, nm in enumerate(["own_past", "vs_other_accounts"]):
            q = pct(p[c][0], b[c])
            r[nm] = {**wide(q, fk[:, c].std()), "resampling_only": q, "fake_dates": {"mean": float(np.expm1(fk[:, c].mean())), "sd_log": float(fk[:, c].std()), "share_as_large": float(np.mean(np.abs(fk[:, c]) >= abs(p[c][0])))}}
        return r

    out["net_sales"] = {"6 months": run(net, allst), "12 months": run(net, allst, 365), "6 months, first order counted": run(net, allst, 182, 0),
                        "6 months, regular users only": run(net, regular), "accounts that began when the minimum was cut on 27 April 2015": {"accounts": len(aprilcut), **run(net, aprilcut)}}
    big = max(allst, key=lambda s: net[s[0]].sum())
    late = [s for s in allst if s[1] >= 365]
    yr = pd.Timestamp("2016-01-01")
    for nm, st in [("6 months, largest account left out", [s for s in allst if s != big]), ("6 months, began in 2015", [s for s in allst if days[s[1]] < yr]), ("6 months, began later", [s for s in allst if days[s[1]] >= yr])]:
        out["net_sales"][nm] = {"accounts": len(st), **run(net, st)}
    # same months a year before: only possible for accounts that began after 2015
    C = np.concatenate([np.zeros((len(net), 1)), np.cumsum(net, 1)], 1)

    def year_before(w, wi, wc):
        post = pre = exp = 0.0
        for j, (i, t) in enumerate(late):
            z = min(t + w, C.shape[1] - 1)
            g = lambda k: (C[k, z] - C[k, t], C[k, z - 365] - C[k, t - 365])
            a, b = g(i)
            ca, cb = g(ctrl)
            post, pre, exp = post + wi[:, j] * a, pre + wi[:, j] * b, exp + wi[:, j] * b * (wc @ ca) / np.maximum(wc @ cb, 1)
        return np.log(np.maximum(post, 1) / np.maximum(pre, 1)), np.log(np.maximum(post, 1) / np.maximum(exp, 1))

    one = lambda k: np.ones((1, len(k)))
    wi, wc = draws(len(late), n, rng), draws(len(ctrl), n, rng)
    out["same_months_a_year_before"] = {"accounts": len(late), "note": "Only these accounts have a full year before. Fragile."}
    for m, w in ((6, 182), (12, 365)):
        p, b = year_before(w, one(late), one(ctrl)), year_before(w, wi, wc)
        out["same_months_a_year_before"][f"{m} months"] = {"vs_year_before": pct(p[0][0], b[0]), "vs_other_accounts": pct(p[1][0], b[1])}
    # the same accounts' products that the basket does not cover: if they rise too, the account was growing anyway
    oth = matrix(L[(L.market == "DIRECT_CASA") & ~WATER(L)], cust, days)
    wi, wc = draws(len(allst), n, rng), draws(len(ctrl), n, rng)
    f = lambda Y, a, c, **k: start_effect(Y, allst, ctrl, wi=a, wc=c, **k)
    o1, ob_ = f(oth, one(allst), one(ctrl)), f(oth, wi, wc)
    w1, wb = f(net, one(allst), one(ctrl)), f(net, wi, wc)
    out["products_outside_the_basket"] = {"own_past": pct(o1[0][0], ob_[0]), "vs_other_accounts": pct(o1[1][0], ob_[1]), "water_compared_with_them": pct(w1[0][0] - o1[0][0], wb[0] - ob_[0])}
    m1, mb = f(net, one(allst), one(ctrl), mad=True), f(net, wi, wc, mad=True)
    out["mad_in_the_6_months_after"] = {"own_past": rng90(m1[0][0], mb[0], 0), "vs_other_accounts": rng90(m1[1][0], mb[1], 0)}
    out["list_value"] = {"6 months": run(lst, allst), "12 months": run(lst, allst, 365)}
    # were they growing before? second half of the 'before' window against its first half, same reference
    tr = [(i, t - min(t, 182) // 2) for i, t in allst]
    half = min(t for _, t in allst) // 2
    wi, wc = draws(len(tr), n, rng), draws(len(ctrl), n, rng)
    p, b = start_effect(net, tr, ctrl, half, 0), start_effect(net, tr, ctrl, half, 0, wi, wc)
    out["already_rising_before"] = {"days_each_side": half, "own_past": pct(p[0][0], b[0]), "vs_other_accounts": pct(p[1][0], b[1])}
    # selection check: accounts that never had the basket, 'started' at their first unusually large order
    ob = X[X.QTE_PACK > 0].groupby(["CodeClient", "date"])["list"].sum().reset_index()
    ps = []
    for i in ctrl:
        g = ob[ob.CodeClient == cust[i]].sort_values("date")
        big = g[(g["list"] >= g["list"].quantile(.9)) & (g.date >= days[90])]
        if len(big) and days.get_loc(big.date.iloc[0]) + 120 < len(days):
            ps.append((i, days.get_loc(big.date.iloc[0])))
    q = [start_effect(net, [s], [c for c in ctrl if c != s[0]]) for s in ps]
    k = np.array([net[s[0], max(s[1] - 182, 0):s[1]].sum() for s in ps])
    agg = np.array([np.exp(v[1][0]) for v in q])
    out["same_test_on_accounts_without_the_basket"] = {"accounts": len(ps), "growth_after_first_large_order": float((agg * k).sum() / k.sum() - 1), "gap_days": 30}
    return out


def yoy_start(L, own, ref, date, months, cust, rcust, n, seed, all_dates):
    """Sales of `own` in the months after a date against the same months a year before; alone and against `ref`."""
    rng = np.random.default_rng(seed)
    C = lambda m, cs: np.concatenate([np.zeros((len(cs), 1)), np.cumsum(matrix(L[m], cs, DAYS), 1)], 1)
    A, R = C(own, cust), C(ref, rcust)
    w = 182 if months == 6 else 365

    def f(t, wa, wr):
        z = min(t + w, len(DAYS))
        s = lambda M, W: np.log(np.maximum(W @ (M[:, z] - M[:, t]), 1) / np.maximum(W @ (M[:, z - 365] - M[:, t - 365]), 1))
        a, r = s(A, wa), s(R, wr)
        return a, a - r

    one = lambda c: np.ones((1, len(c)))
    t = DAYS.get_loc(pd.Timestamp(date))
    same = cust == rcust
    wa = draws(len(cust), n, rng)
    wr = wa if same else draws(len(rcust), n, rng)
    p, b = f(t, one(cust), one(rcust)), f(t, wa, wr)
    fk = np.array([[v[0] for v in f(DAYS.get_loc(x), one(cust), one(rcust))] for x in all_dates if 365 <= DAYS.get_loc(x) <= len(DAYS) - w])
    res = {"window_days": w}
    for c, nm in enumerate(["vs_year_before", "vs_reference"]):
        q = pct(p[c][0], b[c]) if len(cust) > 1 else {"value": round(float(np.expm1(p[c][0])), 3), "low": None, "high": None}
        res[nm] = {**q, "fake_dates": ({"tried": len(fk), "lowest": float(np.expm1(fk[:, c].min())), "highest": float(np.expm1(fk[:, c].max())), "sd_log": float(fk[:, c].std())} if len(fk) else None)}
    return res


def dependence_over_time(L):
    y = L[(L.QTE_PACK > 0) & (L.date <= LAST_FULL_DAY) & (L.date >= "2015-01-01")]
    y = y.assign(dl=y["list"] * y.discounted, h=y.date.dt.year.astype(str) + " H" + ((y.date.dt.month > 6) + 1).astype(str), ch=np.where(y.CodeClient == KEY, "key_account", np.where(y.TYPE_CANAL == "DIRECT", "direct", "wholesale")))
    g = y.groupby(["ch", "h", "CodeClient"])[["dl", "list"]].sum()
    m = (g.dl / g["list"]).groupby(level=[0, 1]).median()
    t = g.groupby(level=[0, 1]).sum()
    chg = {}
    for c in ["direct", "wholesale"]:                                  # same months, first against third year; customers resampled
        a, b = [g.loc[(c, h)].reindex(sorted(y[y.ch == c].CodeClient.unique())).fillna(0).to_numpy() for h in ("2015 H1", "2017 H1")]
        w = draws(len(a), 2000, np.random.default_rng(7))
        f = lambda W: (W @ b[:, 0]) / (W @ b[:, 1]) - (W @ a[:, 0]) / (W @ a[:, 1])
        both = (a[:, 1] > 0) & (b[:, 1] > 0)
        chg[c] = {"points_2015H1_to_2017H1": rng90(f(np.ones((1, len(a))))[0], f(w), 3), "same_accounts_only": float(f(both[None, :].astype(float))[0]), "accounts_in_both": int(both.sum())}
    return {"change": chg, **{c: {h: {"share_of_value": float(t.dl[c, h] / t["list"][c, h]), "median_account": float(m[c, h])} for h in t.loc[c].index} for c in ["direct", "wholesale"]}}


def waiting(L, n=2000, shifts=300, seed=12):
    """Do customers hold back in the 7 days before a deal starts? On/off deals of the Mohammedia wholesalers."""
    out = {}
    for k in ["BRZ_500", "MNT_500", "SLV_200", "PRL_100"]:
        s = System(L, deals=[k])
        a = s.live[k]
        Y = s.y([k])

        def fit(shift, W):
            v = np.roll(a, shift, 1)
            c = np.cumsum(np.pad(v, ((0, 0), (1, 7))), 1)
            lead = ((c[:, 8:8 + v.shape[1]] - c[:, 1:1 + v.shape[1]]) > 0) & (v == 0)
            c2 = np.cumsum(np.pad(v, ((0, 0), (15, 0))), 1)
            past = ((c2[:, 14:14 + v.shape[1]] - c2[:, 0:v.shape[1]]) > 0) & (v == 0) & ~lead
            S, K = s.cells(np.stack([v, lead, past], 2).astype(float), [Y])
            T = np.einsum("bi,ijkl->bkl", W, S)
            return np.linalg.solve(T[:, :K, :K] + 1e-6 * np.eye(K), T[:, :K, K:])[:, 1, 0], (lead & s.active).sum(1)

        W = draws(len(s.cust), n, np.random.default_rng(seed))
        p, ld = fit(0, np.ones((1, len(s.cust))))
        b, _ = fit(0, W)
        off = (Y * s.active * (a == 0)).sum(1), (s.active * (a == 0)).sum(1)
        m, mb = off[0].sum() / off[1].sum(), (W @ off[0]) / (W @ off[1])
        fk = np.array([fit(int(x), np.ones((1, len(s.cust))))[0][0] / m for x in np.random.default_rng(seed).integers(60, len(DAYS) - 60, shifts)])
        q = rng90(p[0] / m, b / mb, 3)
        h = 1.645 * fk.std()
        out[k] = {"value": q["value"], "low": min(q["low"], q["value"] - h), "high": max(q["high"], q["value"] + h), "fake_dates_as_large": float(np.mean(np.abs(fk) >= abs(q["value"])))}
    return out


def schedule(L, cust, seed=41, sims=400):
    """On/off test on the basket: half the accounts with, half without, swapping every block. Noise taken from real past weeks."""
    days = pd.date_range("2015-01-05", "2018-02-25")
    Y = matrix(L[(L.market == "DIRECT_CASA") & WATER(L)], cust, days).reshape(len(cust), -1, 7).sum(2)
    rng = np.random.default_rng(seed)
    N = Y.shape[1]

    def sd(T, block, log_weight):
        e = []
        for _ in range(sims):
            t0 = rng.integers(0, N - T + 1)
            y = Y[:, t0:t0 + T]
            g = rng.permutation(len(cust)) < len(cust) // 2
            s = ((np.arange(T) // block) % 2 == 0)[None, :] ^ g[:, None]
            m = y.mean(1, keepdims=True)
            if log_weight:                                             # every account counts the same
                ok = m[:, 0] > 0
                y, s, m = y[ok] / m[ok], s[ok], np.ones((ok.sum(), 1))
            z = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + y.mean()
            x = s - s.mean(1, keepdims=True) - s.mean(0, keepdims=True) + s.mean()
            e.append((x * z).sum() / (x * x).sum() / y.mean())
        return float(np.std(e))

    tab = []
    for block in (2, 4, 8):
        for T in (8, 16, 24, 52, 104):
            if T % (2 * block) == 0 or T >= 24:
                a, b = sd(T, block, False), sd(T, block, True)
                tab.append(dict(block_weeks=block, weeks=T, smallest_change_mad_weighted=2.49 * a, smallest_change_each_account_equal=2.49 * b))
    best = min((r for r in tab if r["weeks"] == 104), key=lambda r: r["smallest_change_mad_weighted"])
    k = best["smallest_change_mad_weighted"]
    eq = min(r["smallest_change_each_account_equal"] for r in tab if r["weeks"] == 104)
    need = {f"{int(100 * c)}%": {"weeks_mad_weighted": int(np.ceil(104 * (k / c) ** 2)), "weeks_each_account_equal": int(np.ceil(104 * (eq / c) ** 2))} for c in (.05, .10, .20)}
    return dict(accounts=len(cust), best_block_weeks=best["block_weeks"], table=tab, weeks_needed=need, basis="5% one-sided test, 80% power; no carry-over between blocks, so real tests need longer")


def build(L, P, d, extra, rot, n=2000):
    """extra = cost of the basket above the standing deals; rot = published NIR parts of the 5L rotation."""
    net_year = float(L[L.year].net.sum())
    use = P[P.basket13 & (P.date >= Y0) & (P.date <= Y1)].CodeClient.unique()
    ever = P[P.basket13].CodeClient.dropna().unique()
    w = L[(L.market == "DIRECT_CASA") & WATER(L) & L.year]
    base = {"accounts_in_last_year": len(use), "water_sales_of_them": float(w[w.CodeClient.isin(use)].net.sum()), "accounts_ever": len(ever), "water_sales_of_all_ever": float(w[w.CodeClient.isin(ever)].net.sum())}
    b0 = base["water_sales_of_them"]
    be = {q: extra[q] / b0 for q in extra}
    s = basket_start(L, P, n)
    lv = s["list_value"]["6 months"]["vs_other_accounts"]
    pos = lambda r, x: "above" if r["low"] > x else ("below" if r["high"] < x else "across")
    cond = dict(as_written_threshold=.031, checked_threshold=be, on_list_value=pos(lv, be["value"]), on_list_value_against_0_031=pos(lv, .031), on_net_sales_against_zero=pos(s["net_sales"]["6 months"]["vs_other_accounts"], 0.0),
                note="3.1% applies to volume or list value. Net sales already contain the discount, so there the break-even is 0%.",
                result_as_written="Above: the basket pays, do not touch it. The set-windows move fails condition 2.",
                trust="Low. The basket was already there in January 2015, so it has no start in the data. The test uses each account's first basket order, and the account chose that date. "
                      "A basket order is a large water order by definition, so part of the rise is automatic. Read it as: no support for cutting the basket, not as the size of its effect.")
    # key account
    k50 = (L.CodeClient == KEY) & (L["product"] == "SLV_50")
    date = "2017-02-08"
    oth = sorted(L[(L.market == "INDIRECT_MOH") & (L.CodeClient != KEY)].CodeClient.unique())
    fake = pd.date_range("2016-01-05", "2016-08-08", freq="14D")
    key = {f"{m} months": yoy_start(L, k50, L.CodeClient.isin(oth) & (L["product"] == "SLV_50"), date, m, [KEY], oth, n, 51, fake) for m in (6, 12)}
    g = L[(L["product"] == "SLV_50") & L.CodeClient.isin(oth)]
    a_, b_ = [g[(g.date >= x) & (g.date < y)].groupby("CodeClient").net.sum() for x, y in (("2017-02-08", "2018-02-08"), ("2016-02-08", "2017-02-08"))]
    gr = (a_ / b_[b_ > 2000]).reindex(b_[b_ > 2000].index).fillna(0) - 1
    km = L[(L.CodeClient == KEY) & (L.date >= "2016-02-01") & (L.date < "2017-02-01")].date.dt.to_period("M").nunique()
    key["other_wholesalers_same_year"] = {"accounts": len(gr), "median_change": float(gr.median()), "share_growing_as_much": float((gr >= key["12 months"]["vs_year_before"]["value"]).mean())}
    key["months_without_any_order_in_the_year_before"] = int(12 - km)
    key["range"] = "One account: customers cannot be resampled, so there is no honest 90% range."
    key["verdict"] = "Cannot tell. Sales tripled against a weak year with seven empty months, but stand only slightly above the year before that, and were already recovering."
    v = lambda a, z: float(L[k50 & (L.date >= a) & (L.date <= z)].net.sum())
    key["net_sales_50cl"] = {"8 Feb 2015 to 7 Feb 2016": v("2015-02-08", "2016-02-07"), "8 Feb 2016 to 7 Feb 2017": v("2016-02-08", "2017-02-07"), "8 Feb 2017 to 7 Feb 2018": v("2017-02-08", "2018-02-07")}
    q = [(f"six months to {z}", v(a, z)) for a, z in [("2016-02-08", "2016-08-07"), ("2016-08-08", "2017-02-07")]]
    key["before_the_start"] = dict(q)
    # wholesalers' small formats: became near-permanent on 1 July 2016
    own, ref = L["product"].isin(SMALL), L["product"].isin(LARGE)
    m_ = L.CodeClient.isin(oth)
    sh = lambda a, z: float((lambda g: g["list"][g.discounted].sum() / g["list"].sum())(L[m_ & own & (L.QTE_PACK > 0) & (L.date >= a) & (L.date <= z)]))
    small = {"share_of_value_on_deal": {"H1 2016": sh("2016-01-01", "2016-06-30"), "H2 2016": sh("2016-07-01", "2016-12-31"), "2017": sh("2017-01-01", "2017-12-31")},
             **{f"{m} months": yoy_start(L, m_ & own, m_ & ref, "2016-07-01", m, oth, oth, n, 52, pd.date_range("2017-01-05", "2017-08-25", freq="14D")) for m in (6, 12)}}
    small["verdict"] = "Cannot tell. The deals had already spread before this date, and fake dates give rises nearly as large or larger."
    others = {"direct-vivra-33 and wholesale-vivra-33": "On a deal from the first bottle sold: no before.", "direct-bryza-5l and direct-monta-5l": "On a deal since January 2015: no before.",
              "direct-monta-small, direct-selva-small, direct-selva-2l": "The codes change, but these drinks were already on one deal or another from January 2015: no clean start."}
    dep = dependence_over_time(L)
    half = {q: extra[q] / 2 for q in extra}
    o_net = float(d[d.year & (D.assign(d) == "direct-basket")].net.sum())
    stake = dict(extra_cost_full_time=extra, saving_at_half_the_time_before_reaction=half, share_of_net_sales={q: half[q] / net_year for q in half},
                 break_even_drop_of_basket_orders_when_off=extra["value"] / (extra["value"] + o_net), break_even_drop_of_their_water_sales=half["value"] / b0,
                 note="The most it can save. If accounts move their orders into the on weeks, the saving goes to zero.")
    c1, c2 = s["mad_in_the_6_months_after"]["own_past"], s["mad_in_the_6_months_after"]["vs_other_accounts"]
    dec = lambda r: "Keep the basket" if r["low"] > 0 else ("Set windows" if r["high"] < 0 else "Cannot tell")
    oc = "holds" if min(c1["low"], c2["low"]) > 0 else ("uncertain" if "Cannot tell" in (dec(c1), dec(c2)) or dec(c1) == dec(c2) else "reverses")
    test = dict(recommendation="Keep the 13% basket as it is", alternative="Accounts took the basket because they were already growing, so the rise is not the deal.",
                assumption="Net sales in the 6 months after the first basket order (first 30 days left out), against the same accounts before, then also against direct accounts without the basket.",
                comparisons=[dict(label="Same accounts, before", nir=c1, decision=dec(c1)), dict(label="Minus direct accounts without the basket", nir=c2, decision=dec(c2))],
                outcome=oc, sentence="Both comparisons show a rise, but both share the same weakness: accounts chose when to start.",
                caution="Not a causal estimate: a discount worth about 4% more is not a believable reason for sales to multiply.")
    dr = rot["during"]
    tc = dict(recommendation="Keep the Bryza and Monta 5L deals for wholesalers", alternative="The sales were only moved from later weeks and from Sel Va 2L.", assumption="Count the five weeks after and the sister brand, not only the deal days.",
              comparisons=[dict(label="Deal days only", nir=dr, decision="Keep" if dr["low"] > 0 else "Cannot tell"), dict(label="Deal days, weeks after and Sel Va 2L", nir=rot["total"], decision="Keep" if rot["total"]["low"] > 0 else ("End" if rot["total"]["high"] < 0 else "Cannot tell"))],
              outcome="uncertain", sentence="On deal days the 5L deals add sales. Count the weeks after and Sel Va 2L, and the gain can no longer be told from zero.",
              caution="The first line is the sales lift, only one part of NIR. This shows what a wider count changes; it is not one KPI under two references.")
    u = P[P.basket13].date.drop_duplicates().sort_values()
    tw = {"deals_with_pauses": waiting(L, n), "basket": f"Never paused: the longest time between two basket orders in the market is {int(u.diff().dt.days.max())} days. Waiting for it cannot be measured."}
    return dict(base=base, basket_start=s, condition_2=cond, key_account_start=key, wholesale_small_formats_start=small, no_visible_start=others, deal_dependence=dep, waiting_before_a_deal=tw,
                schedule_13_accounts=schedule(L, sorted(use)), schedule_all_30_accounts=schedule(L, sorted(L[L.market == "DIRECT_CASA"].CodeClient.unique())), money=stake, test1_candidate=test, test1_5l_deal_days_or_all=tc)
