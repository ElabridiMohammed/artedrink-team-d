"""Stop 3 of the "why" review: why a regression, and why a linear one. Rule in docs/decisions.md, 19 Dec (stop 3).

    python -W ignore -m src.effects.why_linear ../ArteDrink_Data

(1) The published model in multiplicative form (Poisson, same terms, same customer x quarter levels), turned into MAD a year
on last year's days, with whole customers resampled. (2) Facts: overlap of the two 5L deals, weeks partly on and partly off,
days with no 5L sale, and what a plain average of deal days against other days would say.
"""
import json, sys
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import PoissonRegressor
from .common import OUT, load, rng90
from .nir import DAYS, System, draws

FIVE = ["BRZ_500", "MNT_500"]


class Poisson:
    def __init__(self, S):
        X = S.design()                                                    # customers x days x (4 deals x 3 terms, 6 weekdays)
        nC, nT, K = X.shape
        self.a = S.active.ravel()
        self.cust = np.repeat(np.arange(nC), nT)[self.a]
        self.g = self.cust * (S.q.max() + 1) + np.tile(S.q, nC)[self.a]
        self.M = X.reshape(-1, K)[self.a] / np.r_[np.tile([1, 14, S.after - 14], len(S.deals)), np.ones(6)]
        self.year = S.year.ravel()[self.a]
        self.live = [3 * S.deals.index(k) for k in FIVE]
        self.all5 = [3 * S.deals.index(k) + i for k in FIVE for i in range(3)]

    def parts(self, y, w):
        """MAD a year on last year's days: [deal-day terms switched off, all 5L terms switched off]."""
        yy, ww = np.maximum(y.ravel()[self.a], 0) / 100, w[self.cust]
        keep = np.bincount(self.g, yy * ww)[self.g] > 0                  # a level with no sale at all has no Poisson estimate
        u, inv = np.unique(self.g[keep], return_inverse=True)
        G = csr_matrix((np.ones(len(inv)), (np.arange(len(inv)), inv)), shape=(len(inv), len(u)))
        m = PoissonRegressor(alpha=1e-5, max_iter=3000, tol=1e-7, solver="newton-cholesky").fit(hstack([csr_matrix(self.M[keep]), G]).tocsr(), yy[keep], sample_weight=ww[keep])
        yr = self.year[keep]
        Mk, Gk, wy = self.M[keep][yr], G[yr], ww[keep][yr]
        pred = lambda M: m.predict(hstack([csr_matrix(M), Gk]).tocsr())
        base = pred(Mk)
        off = lambda j: (lambda M: (M.__setitem__((slice(None), j), 0), M)[1])(Mk.copy())
        return 100 * np.array([np.sum(wy * (base - pred(off(self.live)))), np.sum(wy * (base - pred(off(self.all5))))]), float(np.exp(m.coef_[self.live[0]]) - 1), float(np.exp(m.coef_[self.live[1]]) - 1)


def facts(S):
    b, m = S.live["BRZ_500"] > .5, S.live["MNT_500"] > .5
    out = {}
    for nm, mask in (("last_year", S.year), ("all_years", S.active)):
        e, both = (b | m)[mask].mean(), (b & m)[mask].mean()
        out[f"overlap_{nm}"] = {"either": float(e), "both": float(both), "both_as_share_of_either": float(both / e), "bryza": float(b[mask].mean()), "monta": float(m[mask].mean())}
    out["daily_correlation_of_the_two_calendars"] = float(np.corrcoef(b.mean(0), m.mean(0))[0, 1])
    wk = DAYS - pd.to_timedelta(DAYS.weekday, unit="D")
    on = pd.DataFrame((b | m).T.astype(float), index=DAYS).groupby(wk).mean()
    act = pd.DataFrame(S.active.T.astype(float), index=DAYS).groupby(wk).mean() == 1
    yr = on.index >= "2017-03-06"
    part = (on > 0) & (on < 1)
    out["customer_weeks_partly_on"] = {"all_years": float(part.values[act.values].mean()), "last_year": float(part.values[yr][act.values[yr]].mean())}
    y = S.y(FIVE)
    out["customer_days_with_no_5l_sale"] = float((y[S.active] == 0).mean())
    # plain comparison, no model: each customer's average day with a 5L deal against its other days, times its deal days last year
    either = (b | m)
    gain = 0.0
    for i in range(len(S.cust)):
        a = S.active[i]
        if either[i, a].any() and (~either[i, a]).any():
            gain += (y[i, a & either[i]].mean() - y[i, a & ~either[i]].mean()) * (S.year[i] & either[i]).sum()
    out["plain_average_deal_days_against_other_days_mad_last_year"] = float(gain)
    return out


def main(folder, n=1000):
    L, _ = load(folder)
    S = System(L)
    P = Poisson(S)
    own, sis = S.y(FIVE), S.y(["SLV_200"])
    one = np.ones(len(S.cust))
    po, pb, pm = P.parts(own, one)
    ps = P.parts(sis, one)[0]
    point = np.array([po[0], po[1], po[1] + ps[1]])
    B = []
    for w in draws(len(S.cust), n, np.random.default_rng(31)):
        o, s = P.parts(own, w)[0], P.parts(sis, w)[0]
        B.append([o[0], o[1], o[1] + s[1]])
    B = np.array(B)
    res = {"poisson_mad_a_year": {k: rng90(point[i], B[:, i]) for i, k in enumerate(["deal_days_only", "plus_weeks_after", "plus_sel_va_2l"])},
           "poisson_deal_day_effect_percent": {"BRZ_500": 100 * pb, "MNT_500": 100 * pm}, "draws": n}
    t = res["poisson_mad_a_year"]["plus_sel_va_2l"]
    res["poisson_mad_a_year"]["move_half_the_days"] = {"value": -t["value"] / 2, "low": -t["high"] / 2, "high": -t["low"] / 2}
    res["published_linear"] = {"deal_days_only": [37438, 21129, 55534], "plus_weeks_after": [14629, -12668, 41926], "plus_sel_va_2l": [-11588, -47432, 24255], "move_half_the_days": [5794, -12128, 23716]}
    res["facts"] = facts(S)
    (OUT / "why_linear.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    k = lambda x: f"{x['value']:,.0f} [{x['low']:,.0f}, {x['high']:,.0f}]"
    for nm, x in r["poisson_mad_a_year"].items():
        print(f"Poisson {nm:20s} {k(x)}   published linear {r['published_linear'][nm]}")
    print(r["poisson_deal_day_effect_percent"])
    print(json.dumps(r["facts"], indent=1))
