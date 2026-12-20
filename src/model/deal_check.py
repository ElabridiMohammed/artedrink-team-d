"""What would the Mohammedia wholesalers have bought without the Bryza 5L and Monta 5L deals? Two methods, one check.

    python src/model/deal_check.py <data>      about a minute, writes results/model/deal_check.json (grouped, no ids)

(a) the fixed rule: mean of the previous 13 weeks, exactly as scored in Test 2
(b) boosting (the model teammate's two-step model), trained on no-deal weeks only

How a deal could leak into its own baseline, and what is done about it
1. The 13-week average holds earlier deal weeks and earlier dips, so "actual minus rule" is too small during a deal.
   A true "clean weeks only" average is impossible: almost no week is free of both 5L deals and their after-window.
   So the rule stays as it is, and the deal exposure goes through the same 13-week average:
       actual - mean13(actual) = level + during * (D - mean13(D)) + after * (S - mean13(S))
   D = share of the week with the deal, S = deal weeks in the 5 weeks before. Solving it removes the leak.
2. Boosting: every input is built from weeks with no deal on that product. Last week's sales, deal flags and the
   customer's basket are dropped, so a second deal week never sees the first. No prediction feeds another one.
   Each quarter is predicted by a model that did not see that quarter. Its history still holds dips and the other
   deals, so the deal weeks contained in its own inputs are added as control columns.
3. "level" is each method's remaining bias. It is estimated, reported, and not counted as a deal effect.

Reading rules, written before the first run
- A part agrees with the causal-analyst ("same direction") only if both 90% ranges lie on the same side of zero.
  Ranges on opposite sides: "different". Anything else: "cannot tell".
- What would overturn the result: shifted calendars giving a "during" effect as large in more than 10% of shifts,
  or a bias of more than 5% of sales on no-deal weeks after the correction.
- Ranges: 90%, the wider of whole customers resampled (2,000 draws) and all shifted calendars. Nothing is tuned here.
"""
import json
import os
import sys
import time
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src" / "data"), str(ROOT / "src" / "model")]
OWN, SISTER = ["BRZ_500", "MNT_500"], "SLV_200"
PRODUCTS = OWN + [SISTER]
MARKET, WINDOW, AFTER = "INDIRECT_MOH", 13, 5
YEAR = (pd.Timestamp("2017-03-06"), pd.Timestamp("2018-02-19"))          # the 51 full weeks of the last 12 months
PARTS = ["during", "after", "sister_brands", "total"]
METHODS = {"rule": "13-week average (fixed rule)", "boosting": "Gradient boosting, no-deal weeks only"}


# ---------- boosting on no-deal weeks only
def clean_features(p):
    """Inputs for one row per panel row, from earlier weeks with no deal on that product. Nothing about deals."""
    g = [p.customer, p["product"]]
    nd = p.net.where(p.deal_off)
    f = pd.DataFrame(index=p.index)

    def past(v, fn):
        """fn on the no-deal weeks only, carried to every row, then moved one week: never week W itself."""
        s = v[p.deal_off]
        s = fn(s.groupby([x[p.deal_off] for x in g])).reindex(p.index)
        s = s.groupby(g).ffill()
        return s.groupby(g).shift(1)
    roll = lambda w, how="mean": (lambda x: x.transform(lambda y: getattr(y.rolling(w, min_periods=1), how)()))
    f["last"] = past(nd, lambda x: x.transform(lambda y: y))
    for w in (2, 4, 8, 13, 26):
        f[f"mean_{w}"] = past(nd, roll(w))
    f["max_13"] = past(nd, roll(13, "max"))
    bought = (nd > 0).astype(float)
    for w in (4, 13, 26):
        f[f"freq_{w}"] = past(bought, roll(w))
    f["size_26"] = past(nd.where(nd > 0), roll(26))
    f["nodeal_weeks"] = past(nd.notna().astype(float), lambda x: x.cumsum())
    f["month"], f["weekofyear"] = p.week.dt.month, p.week.dt.isocalendar().week.astype(int).values
    f["ramadan_share"] = p.ramadan_share
    f["format"] = pd.to_numeric(p["product"].str.rsplit("_", n=1).str[1], errors="coerce")
    f["brand_code"] = p["product"].str.rsplit("_", n=1).str[0].astype("category").cat.codes
    f["product_code"] = p["product"].astype("category").cat.codes
    f["market_code"] = p.market.astype("category").cat.codes
    f["indirect"] = (p.channel == "INDIRECT").astype(int)
    return f.astype(float)


def predict_by_quarter(p, f, want):
    """Each quarter is predicted by a model trained on the no-deal weeks of all other quarters."""
    from train import fit_boosting
    q = p.week.dt.to_period("Q")
    ok = p.deal_off & (f.nodeal_weeks >= 4)
    out = pd.Series(np.nan, index=p.index)
    for z in sorted(q[want].unique()):
        tr, te = ok & (q != z), want & (q == z)
        out[te] = fit_boosting(f[tr], p.net[tr], "hurdle")(f[te])
    return out


# ---------- the arithmetic that takes the deals' own effect out of the baseline
def history_index(week, use, n=WINDOW):
    """For each row of one customer-product (time order): week numbers of its last n usable weeks before it, -1 if missing."""
    pool = week[use]
    end = np.searchsorted(pool, week)                                     # usable weeks strictly before this one
    i = end[:, None] - 1 - np.arange(n)
    return np.where(i >= 0, pool[np.maximum(i, 0)] if len(pool) else -1, -1)


def mean_over(E, c, H):
    """Mean of E[customer, week] over the weeks in H."""
    v = np.where(H >= 0, E[c[:, None], np.maximum(H, 0)], 0)
    return v.sum(1) / np.maximum((H >= 0).sum(1), 1)


def past_weeks(E, after):
    """Deal weeks in the `after` weeks before each week."""
    S = np.zeros_like(E)
    for j in range(1, after + 1):
        S[:, j:] += E[:, :-j]
    return S


class Table:
    """Rows = customer, 5L or Sel Va 2L product, week. E[k] = share of the week with deal k running, customer x week."""

    def __init__(self, r, customers, n_weeks, E, window=WINDOW):
        """r: customer number c, product number k, week number w, net, off (no deal on this product), pred (boosting), all sorted c, k, w."""
        self.r, self.E, self.nC, self.nW = r.reset_index(drop=True), E, customers, n_weeks
        H, G = np.full((len(r), window), -1), np.full((len(r), WINDOW), -1)
        for _, i in self.r.groupby(["c", "k"]).indices.items():
            w = self.r.w.values[i]
            H[i] = history_index(w, np.ones(len(i), bool), window)
            G[i] = history_index(w, self.r.off.values[i], WINDOW)
        N = np.zeros((customers, len(PRODUCTS), n_weeks))
        N[self.r.c, self.r.k, self.r.w] = self.r.net
        m = (H >= 0).sum(1)
        rule = np.where(H >= 0, N[self.r.c.values[:, None], self.r.k.values[:, None], np.maximum(H, 0)], 0).sum(1) / np.maximum(m, 1)
        self.hist = {"rule": H, "boosting": G}
        self.base = {"rule": rule, "boosting": self.r.pred.values if "pred" in r else np.full(len(r), np.nan)}
        self.use = {"rule": (m == window), "boosting": ((G >= 0).sum(1) >= 4) & np.isfinite(self.base["boosting"])}

    def design(self, method, after=AFTER, shift=0, controls=True):
        """Returns (columns to regress on, plain exposure D and S of each deal)."""
        c, w, H = self.r.c.values, self.r.w.values, self.hist[method]
        X, plain = [], []
        for k in range(len(PRODUCTS)):
            D = np.roll(self.E[k], shift, axis=1) if shift else self.E[k]
            for Z in (D, past_weeks(D, after)):
                x, h = Z[c, w], mean_over(Z, c, H)
                plain.append(x)
                X.append([x - h] if method == "rule" else [x, h])
        cols = [x[0] for x in X] + [x[1] for x in X if len(x) > 1 and controls] + [np.ones(len(c))]
        return np.stack(cols, 1), np.stack(plain, 1)

    def fit(self, method, rows, expo_rows, after=AFTER, shift=0, controls=True):
        """Cross-products by customer and product, so that resampling customers is a matter of weights."""
        X, P = self.design(method, after, shift, controls)
        gap = self.r.net.values - self.base[method]
        K, nk = X.shape[1], len(PRODUCTS)
        A, b, e = np.zeros((self.nC, nk, K, K)), np.zeros((self.nC, nk, K)), np.zeros((self.nC, nk, 6))
        ok = rows & self.use[method]
        for k in range(nk):
            for c in range(self.nC):
                i = np.flatnonzero((self.r.c.values == c) & (self.r.k.values == k) & ok)
                if len(i):
                    A[c, k], b[c, k] = X[i].T @ X[i], X[i].T @ gap[i]
                j = (self.r.c.values == c) & (self.r.k.values == k) & expo_rows
                e[c, k] = P[j].sum(0)
        return A, b, e

    @staticmethod
    def coef(F, wc):
        A, b, e = F
        K = A.shape[-1]
        AA = np.einsum("dc,ckij->dkij", wc, A) + 1e-6 * np.eye(K)
        return np.linalg.solve(AA, np.einsum("dc,cki->dki", wc, b)[..., None])[..., 0]

    @classmethod
    def parts(cls, F, wc, deals=(0, 1)):
        """MAD by part [draw, part]: during and after on Bryza + Monta 5L, then Sel Va 2L, then the sum."""
        B, e = cls.coef(F, wc), np.einsum("dc,ckj->dkj", wc, F[2])
        v = B[:, :, :6] * e                                                # draw x product x (D, S of each deal)
        d = sum(v[:, :2, 2 * k].sum(1) for k in deals)
        a = sum(v[:, :2, 2 * k + 1].sum(1) for k in deals)
        s = sum(v[:, 2, 2 * k] + v[:, 2, 2 * k + 1] for k in deals)
        return np.stack([d, a, s, d + a + s], 1)


def estimate(t, method, rows, expo_rows, after=AFTER, n=2000, seed=19, deals=(0, 1), shifts=True, controls=True):
    rng = np.random.default_rng(seed)
    wc = np.stack([np.bincount(x, minlength=t.nC) for x in rng.integers(0, t.nC, (n, t.nC))]).astype(float)
    one, F = np.ones((1, t.nC)), t.fit(method, rows, expo_rows, after, controls=controls)
    v, b = t.parts(F, one, deals)[0], t.parts(F, wc, deals)
    out = {}
    pl = np.array([t.parts(t.fit(method, rows, expo_rows, after, s), one, deals)[0] for s in range(8, t.nW - 7, 3)]) if shifts else None
    for i, k in enumerate(PARTS):
        lo, hi = np.percentile(b[:, i], [5, 95])
        out[k] = dict(value=v[i], low=lo, high=hi)
        if shifts:
            h = 1.645 * pl[:, i].std()
            out[k] = dict(value=v[i], low=min(lo, v[i] - h), high=max(hi, v[i] + h), customers_only=[lo, hi],
                          shifted_calendars_as_large=float(np.mean(np.abs(pl[:, i]) >= abs(v[i]))))
    return out


def as_is(t, method, rows):
    """The same comparison with no correction: what one would report by trusting the prediction blindly."""
    r, gap = t.r, t.r.net.values - t.base[method]
    ok = rows & t.use[method]
    D = np.stack([t.E[k][r.c, r.w] for k in range(3)], 1)
    S = np.stack([past_weeks(t.E[k], AFTER)[r.c, r.w] for k in range(3)], 1)
    own = r.k.values < 2
    mine, before = D[np.arange(len(r)), r.k], S[np.arange(len(r)), r.k]
    v = [gap[ok & own & (mine > 0)].sum(), gap[ok & own & (mine == 0) & (before > 0)].sum(),
         gap[ok & ~own & ((D[:, :2] > 0) | (S[:, :2] > 0)).any(1)].sum()]
    return dict(zip(PARTS, v + [sum(v)]))


def zero_check(t, method, rows, show):
    """Weeks with no deal on the product: the gap should be about zero. Before, and after the correction (coefficients from other quarters).
    rows: used to estimate. show: {name: rows to report}."""
    r, X = t.r, t.design(method)[0]
    gap, ok = r.net.values - t.base[method], rows & t.use[method]
    fixed = np.full(len(r), np.nan)
    block = r.w.values // 13
    for k in range(3):
        for b in np.unique(block[ok]):
            tr, te = ok & (r.k.values == k) & (block != b), ok & (r.k.values == k) & (block == b)
            B = np.linalg.lstsq(X[tr], gap[tr], rcond=None)[0]
            fixed[te] = gap[te] - X[te] @ B
    out = {}
    for (span, inside), (name, ks) in product(show.items(), {"bryza_and_monta_5l": [0, 1], "sel_va_2l": [2]}.items()):
        i = ok & inside & r.k.isin(ks).values & r.off.values
        s = r.net.values[i].sum()
        # bias: + means the method guesses too high
        out.setdefault(span, {})[name] = dict(weeks=int(len(np.unique(r.w.values[i]))), cases=int(i.sum()), bias_as_is=-gap[i].sum() / s, bias_after_correction=-fixed[i].sum() / s)
    return out


def side(r):
    return 1 if r["low"] > 0 else -1 if r["high"] < 0 else 0


def compare(ours, theirs):
    out = {}
    for k in PARTS:
        a, b = side(ours[k]), side(theirs[k])
        out[k] = "same direction" if a * b > 0 else "different" if a * b < 0 else "cannot tell"
    return out


def build(folder):
    """The table for Mohammedia wholesalers, largest account apart, with the boosting prediction for each row."""
    from arte_load import load_lines, weekly_panel
    L = load_lines(folder)
    p = weekly_panel(L, folder)
    last = L[L.date <= "2018-02-28"].groupby("CodeClient").date.max() + pd.Timedelta(days=60)
    want = (p.market == MARKET) & ~p.key_account & p["product"].isin(PRODUCTS)
    p["pred"] = predict_by_quarter(p, clean_features(p), want)
    r = p[want & (p.week <= p.customer.map(last))].copy()                # a customer who left is not a lost sale
    weeks = pd.date_range(p.week.min(), p.week.max(), freq="7D")
    cust = sorted(r.customer.unique())
    E = []
    for k in PRODUCTS:
        x = p[want & (p["product"] == k)].pivot_table(index="customer", columns="week", values="deal_share").reindex(index=cust, columns=weeks)
        E.append(x.fillna(x.mean()).fillna(0).values)                      # customer without this product: the market's calendar
    r["c"], r["k"], r["w"] = pd.Index(cust).get_indexer(r.customer), pd.Index(PRODUCTS).get_indexer(r["product"]), weeks.get_indexer(r.week)
    r["off"] = r.deal_off
    r = r.sort_values(["c", "k", "w"])
    return Table(r[["c", "k", "w", "net", "off", "pred"]], len(cust), len(weeks), E), weeks, r


def tidy(x):
    if isinstance(x, dict):
        return {str(k): tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 3) if abs(x) < 10 else int(round(float(x)))
    return x


def main(folder):
    t0 = time.time()
    t, weeks, r = build(folder)
    print(f"table and boosting ready ({time.time() - t0:.0f}s)", flush=True)
    every = np.ones(len(t.r), bool)
    year = (weeks[t.r.w] >= YEAR[0]) & (weeks[t.r.w] <= YEAR[1])
    five = np.maximum(t.E[0].mean(0), t.E[1].mean(0)) > 0
    near = past_weeks(five[None].astype(float), AFTER)[0] > 0
    theirs = json.loads((ROOT / "results" / "effects" / "nir.json").read_text(encoding="utf-8"))["deals"]["rotation-5l"]["published"]
    out = {"question": "What did the Bryza 5L and Monta 5L deals add, against what each customer would have bought without them?",
           "scope": f"Mohammedia wholesalers, {t.nC} customers, largest account apart. MAD with VAT, for the 51 full weeks of the last 12 months.",
           "reading": "during = Bryza and Monta 5L in deal weeks; after = the same products in the 5 weeks after; sister_brands = Sel Va 2L in both; total = the sum.",
           "range": "90%: the wider of whole customers resampled 2,000 times and shifted calendars.",
           "weeks": {"all": len(weeks), "with_a_5l_deal": int(five.sum()), "free_of_deal_and_after_window": int((~five & ~near).sum()),
                     "last_12_months_free_of_both": int((~five & ~near)[(weeks >= YEAR[0]) & (weeks <= YEAR[1])].sum())},
           "sales": {"five_litre": t.r.net[year & (t.r.k < 2)].sum(), "sel_va_2l": t.r.net[year & (t.r.k == 2)].sum()}, "methods": {}}
    for m, name in METHODS.items():
        a = estimate(t, m, every, year)
        b = estimate(t, m, year, year)
        x = {"name": name, "all_years_effect_on_last_year_days": a, "last_12_months_alone": b,
             "no_correction": {"last_12_months": as_is(t, m, year), "all_years": as_is(t, m, every)},
             "by_deal": {n: estimate(t, m, every, year, deals=(k,), shifts=False) for k, n in enumerate(["bryza_5l", "monta_5l"])},
             "check_on_no_deal_weeks": zero_check(t, m, every, {"all_years": every, "last_12_months": year}),
             "stress_total": {f"after-window {w} weeks": estimate(t, m, every, year, after=w, shifts=False)["total"] for w in (4, 6)},
             "against_causal_analyst": compare(a, theirs), "cases": int(t.use[m].sum())}
        big = t.r.groupby("c").net.sum().idxmax()
        x["stress_total"]["largest customer out"] = estimate(t, m, (t.r.c != big).values, year & (t.r.c != big).values, shifts=False)["total"]
        half = (weeks[t.r.w] < "2016-12-01")
        x["stress_total"]["before December 2016"] = estimate(t, m, np.asarray(half), year, shifts=False)["total"]
        x["stress_total"]["from December 2016"] = estimate(t, m, np.asarray(~half), year, shifts=False)["total"]
        x["no_deal_check_passed"] = {n: all(abs(v["bias_after_correction"]) <= .05 for v in z.values()) for n, z in x["check_on_no_deal_weeks"].items()}
        if m == "boosting":                                                # added after seeing the first results
            x["without_control_columns"] = {n: estimate(t, m, z, year, shifts=False, controls=False) for n, z in [("all_years", every), ("last_12_months_alone", year)]}
        out["methods"][m] = x
        print(m, {k: tidy(a[k]) for k in PARTS}, f"({time.time() - t0:.0f}s)", flush=True)
    out["causal_analyst"] = {k: theirs[k] for k in PARTS}
    o = ROOT / "results" / "model"
    o.mkdir(parents=True, exist_ok=True)
    (o / "deal_check.json").write_text(json.dumps(tidy(out), indent=1), encoding="utf-8")
    print(json.dumps(tidy({k: out[k] for k in ("weeks", "sales", "causal_analyst")})), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "ArteDrink_Data")
