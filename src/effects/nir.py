"""Net incremental revenue of deals that switch on and off (wholesalers of Mohammedia, key account apart).

Comparison: the same customer, same quarter, on days when the deal was not running for the OTHER customers.
Daily net sales = customer x quarter level + effect while live + effect of live days in the past weeks (the after-dip).
All overlapping deals are in one model, so Bryza days are not credited to Monta and the reverse.
Every part is additive by customer x quarter, so resampling customers is a matter of weights.
"""
import numpy as np
import pandas as pd
from .common import KEY, LAST_FULL_DAY, Y0, loo_days, matrix, rng90

DAYS = pd.date_range("2015-01-05", LAST_FULL_DAY)
SWITCH = pd.Timestamp("2016-12-01")
BARS = {"BRZ_500": (10, 20), "MNT_500": (10, 22), "SLV_200": (40, 44), "PRL_100": (60, 60)}   # bottles, before / after
DEALS = list(BARS)
# fixed before any result was seen
SISTERS = {"BRZ_500": ["MNT_500", "SLV_200"], "MNT_500": ["BRZ_500", "SLV_200"],
           "PRL_100": ["PRL_50", "PRL_33", "PRL_25", "ZST_100"], "SLV_200": ["BRZ_500", "MNT_500"]}
REF_STILL = ["PRL_100", "PRL_50", "PRL_33", "PRL_25"]                        # untouched reference for the 5L deals
REF_PERLIS = ["BRZ_500", "MNT_500", "SLV_200"]                               # untouched reference for Perlis 1L
AFTER = 35                                                                   # days; 28 and 42 as stress


class System:
    def __init__(self, L, market="INDIRECT_MOH", after=AFTER, drop=(), start=None, lines=None, deals=DEALS):
        X = L if lines is None else L[lines]
        X = X[(X.market == market) & (X.CodeClient != KEY) & ~X.CodeClient.isin(drop)]
        self.L, self.after, self.deals = X, after, deals
        self.cust = sorted(X.CodeClient.unique())
        self.q = pd.PeriodIndex(DAYS, freq="Q").factorize()[0]
        k = np.arange(len(DAYS)) >= DAYS.get_loc(SWITCH)
        self.live = {}
        for d in deals:
            a, b = BARS[d]
            self.live[d] = np.where(k, loo_days(X, d, self.cust, DAYS, b), loo_days(X, d, self.cust, DAYS, a))
        first = X.groupby("CodeClient").date.min().reindex(self.cust).values
        last = X.groupby("CodeClient").date.max().reindex(self.cust).values
        t = DAYS.values[None, :]
        self.active = (t >= first[:, None]) & (t <= last[:, None] + np.timedelta64(60, "D"))
        if start is not None:
            self.active &= DAYS.values[None, :] >= np.datetime64(start)
        self.year = (DAYS >= Y0)[None, :] & self.active
        self.Y = {}

    def y(self, prods):
        key = tuple(sorted(prods))
        if key not in self.Y:
            self.Y[key] = matrix(self.L[self.L["product"].isin(key)], self.cust, DAYS)
        return self.Y[key]

    def design(self, live=None, shift=0):
        """live, live days in the past 1-14 days, live days in the past 15-AFTER days; for each deal."""
        out = []
        for d in self.deals:
            a = (live or self.live)[d]
            if shift:
                a = np.roll(a, shift, axis=1)
            c = np.cumsum(np.pad(a, ((0, 0), (self.after + 1, 0))), axis=1)
            m = self.after + 1
            p = lambda lo, hi: c[:, m - lo:m - lo + a.shape[1]] - c[:, m - hi - 1:m - hi - 1 + a.shape[1]]
            out += [a, p(1, 14), p(15, self.after)]
        dow = DAYS.dayofweek.values
        out += [np.broadcast_to((dow == j).astype(float), out[0].shape) for j in range(1, 7)]
        return np.stack(out, axis=2)

    def cells(self, X, ys):
        """Cross-products by customer x quarter after removing the customer x quarter mean."""
        nC, nT, K = X.shape
        Z = np.concatenate([X, np.stack(ys, axis=2)], axis=2)
        nq = self.q.max() + 1
        w = self.active.astype(float)
        S = np.zeros((nC, nq, K + len(ys), K + len(ys)))
        for j in range(nq):
            t = np.flatnonzero(self.q == j)
            z, ww = Z[:, t], w[:, t]
            n = ww.sum(1)
            mu = np.einsum("it,itk->ik", ww, z) / np.maximum(n, 1)[:, None]
            z = (z - mu[:, None]) * ww[..., None]
            S[:, j] = np.einsum("itk,itl->ikl", z, z)
        return S, K

    def fit(self, outcomes, shift=0):
        """Coefficients for each outcome, with the year's exposure, per customer weight."""
        X = self.design(shift=shift)
        S, K = self.cells(X, [self.y(o) for o in outcomes])
        E = np.einsum("it,itk->ik", self.year.astype(float), X[..., :3 * len(self.deals)])
        return dict(S=S, K=K, E=E, Ybar=np.array([(self.y(o) * self.year).sum(1) for o in outcomes]).T)

    @staticmethod
    def effects(F, wc=None, wq=None):
        """Yearly MAD [draw, deal, part, outcome]; parts = live, after."""
        S, K, E = F["S"], F["K"], F["E"]
        nC, nQ = S.shape[:2]
        wc = np.ones((1, nC)) if wc is None else wc
        wq = np.ones((len(wc), nQ)) if wq is None else wq
        T = np.einsum("bi,bj,ijkl->bkl", wc, wq, S, optimize=True)
        A = T[:, :K, :K] + 1e-6 * np.eye(K)
        B = np.linalg.solve(A, T[:, :K, K:])
        e = wc @ E                                                     # exposure of the year
        nd = E.shape[1] // 3
        v = e[:, :, None] * B[:, :3 * nd]
        v = v.reshape(len(wc), nd, 3, -1)
        return np.stack([v[:, :, 0], v[:, :, 1] + v[:, :, 2]], axis=2)


def draws(n_units, n, rng):
    return np.stack([np.bincount(r, minlength=n_units) for r in rng.integers(0, n_units, (n, n_units))]).astype(float)


def estimate(sys_, ks, sisters, ref, n=2000, seed=19, shifts=400, two_way=True):
    """NIR of running deals `ks` together: during, after, sister brands, total; plus the same against a reference.

    Reference: what happened on the same days to products the deal does not touch, scaled to the same sales level.
    """
    rng = np.random.default_rng(seed)
    own = [list(ks), list(sisters), list(ref)]
    F = sys_.fit(own)
    ix = [sys_.deals.index(k) for k in ks]

    def parts(e, yb):
        e = e[:, ix].sum(1)                                            # draw x part x outcome
        during, after, sis = e[:, 0, 0], e[:, 1, 0], e[:, :, 1].sum(1)
        tot = during + after + sis
        scale = (yb[:, 0] + yb[:, 1]) / yb[:, 2]
        return np.stack([during, after, sis, tot, tot - scale * e[:, :, 2].sum(1), during + after], 1)

    nC, nQ = F["S"].shape[:2]
    yb = F["Ybar"]
    point = parts(sys_.effects(F), yb.sum(0)[None])[0]
    wc = draws(nC, n, rng)
    bs = parts(sys_.effects(F, wc), wc @ yb)
    out = {k: rng90(point[i], bs[:, i]) for i, k in enumerate(["during", "after", "sister_brands", "total", "total_vs_reference", "own_brand"])}
    if two_way:
        b2 = parts(sys_.effects(F, wc, draws(nQ, n, rng)), wc @ yb)
        out["two_way"] = {k: rng90(point[i], b2[:, i]) for i, k in [(3, "total"), (4, "total_vs_reference"), (5, "own_brand"), (2, "sister_brands")]}
    if shifts:
        N = len(DAYS)
        pl = np.array([parts(sys_.effects(sys_.fit(own, shift=int(s))), yb.sum(0)[None])[0] for s in rng.integers(60, N - 60, shifts)])
        out["placebo"] = {k: {"share_as_large": float(np.mean(np.abs(pl[:, i]) >= abs(point[i]))), "mean": float(pl[:, i].mean()), "sd": float(pl[:, i].std())}
                          for i, k in enumerate(["during", "after", "sister_brands", "total", "total_vs_reference", "own_brand"])}
    live = np.mean([sys_.live[k][sys_.year].mean() for k in ks])
    out["live_share_year"] = float(live)
    out["customers"] = nC
    out["pulses_year"] = {k: pulses(sys_.live[k].mean(0)[-365:]) for k in ks}
    out["pulses_all"] = {k: pulses(sys_.live[k].mean(0)) for k in ks}
    out["sales_year"] = float(yb[:, 0].sum())
    out["sister_sales_year"] = float(yb[:, 1].sum())
    return out


def pulses(v):
    z = (v > .5).astype(int)
    return int(((z[1:] == 1) & (z[:-1] == 0)).sum() + z[0])


def widen(r, sd):
    """Published range: the wider of customer resampling and the spread of the shifted calendars, on each side."""
    h = 1.645 * sd
    return {"value": r["value"], "low": min(r["low"], r["value"] - h), "high": max(r["high"], r["value"] + h)}


def published(e):
    return {k: widen(e[k], e["placebo"][k]["sd"]) for k in ["during", "after", "sister_brands", "total", "total_vs_reference", "own_brand"]}


def timeline(s, ks, n=400, seed=7):
    """Weekly net sales of the products `ks` together (a deal is on when one of them has it), real against expected with no deal. Expected = real level minus the fitted deal effects."""
    F = s.fit([ks])
    S, K = F["S"], F["K"]
    X, Y = s.design(), s.y(ks)
    act = s.active
    nd = 3 * len(s.deals)
    j = [3 * s.deals.index(k) + i for k in ks for i in range(3)]

    def base(B):
        mu = np.zeros(Y.shape)
        for q in range(s.q.max() + 1):
            t = np.flatnonzero(s.q == q)
            w = act[:, t]
            m = np.where(w, Y[:, t] - X[:, t] @ B, 0).sum(1) / np.maximum(w.sum(1), 1)
            mu[:, t] = m[:, None]
        f = mu + X @ B
        return np.where(act, f - X[..., j] @ B[j], 0), np.where(act, f, 0)

    solve = lambda w: np.linalg.solve(np.einsum("i,ijkl->kl", w, S)[:K, :K] + 1e-6 * np.eye(K), np.einsum("i,ijkl->kl", w, S)[:K, K])
    e, fitted = base(solve(np.ones(len(s.cust))))
    wk = DAYS - pd.to_timedelta(DAYS.weekday, unit="D")
    weeks = pd.DatetimeIndex(sorted(set(wk)))
    weeks = weeks[(weeks >= "2017-03-06") & (weeks <= "2018-02-19")]
    g = lambda a: pd.Series(np.asarray(a)).groupby(wk).sum().reindex(weeks).values
    E, A = g(e.sum(0)), g((Y * act).sum(0))
    res = np.where(act, Y - fitted, 0)
    full = pd.Series(res.sum(0)).groupby(wk).sum()
    sd_week = full.std()
    rng = np.random.default_rng(seed)
    b = np.array([g(base(solve(w))[0].sum(0)) for w in draws(len(s.cust), n // 10, rng)])
    half = 1.645 * np.sqrt(b.std(0) ** 2 + sd_week ** 2)
    live = np.maximum.reduce([s.live[k].mean(0) for k in ks])
    L = pd.Series(live).groupby(wk).mean().reindex(weeks).values
    past = pd.Series(live).rolling(s.after, min_periods=1).max().shift(1).fillna(0)
    Pw = past.groupby(wk).max().reindex(weeks).values
    cw = pd.DataFrame(np.abs(pd.DataFrame(res.T).groupby(wk).sum())).values
    yw = pd.DataFrame(Y.T).groupby(wk).sum().values
    state = np.where(L > .5, "on", np.where(Pw > .5, "after", "off"))
    rows = [dict(week=str(w.date()), actual=round(float(a)), expected=round(float(max(x, 0))), expected_low=round(float(max(x - h, 0))), expected_high=round(float(x + h)), state=str(st))
            for w, a, x, h, st in zip(weeks, A, E, half, state)]
    return rows, float(cw.sum() / yw.sum())


def against_oujda(s, L, ks, group, n=2000, seed=23, shifts=200):
    """Second comparison: what the Oujda wholesalers bought of the same products on the same days.

    Their deals run on other days (correlation under 0.1), so a move there is season or market, not this deal.
    Only 4 customers: the range is fragile.
    """
    o = System(L, market="INDIRECT_OUJDA")
    o.live = {d: np.repeat(s.live[d].mean(0)[None], len(o.cust), 0) for d in o.deals}
    ix = [o.deals.index(k) for k in ks]
    F, G = o.fit([group]), s.fit([group])
    f = lambda F, w: s.effects(F, w)[..., 0][:, ix].sum((1, 2))
    rng = np.random.default_rng(seed)
    wo, wm = draws(len(o.cust), n, rng), draws(len(s.cust), n, rng)
    yo, ym = F["Ybar"][:, 0], G["Ybar"][:, 0]
    p = f(G, np.ones((1, len(s.cust))))[0] - f(F, np.ones((1, len(o.cust))))[0] * ym.sum() / yo.sum()
    b = f(G, wm) - f(F, wo) * (wm @ ym) / np.maximum(wo @ yo, 1)
    pl = []
    for k in rng.integers(60, len(DAYS) - 60, shifts):
        a, c = s.fit([group], shift=int(k)), o.fit([group], shift=int(k))
        pl.append(f(a, np.ones((1, len(s.cust))))[0] - f(c, np.ones((1, len(o.cust))))[0] * ym.sum() / yo.sum())
    return widen(rng90(p, b), float(np.std(pl)))
