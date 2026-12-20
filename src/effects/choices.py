"""Are our modelling choices supported by the data? Rule in docs/decisions.md, 19:09.

    python -W ignore -m src.effects.choices ../ArteDrink_Data
"""
import json, sys
import numpy as np, pandas as pd
from .common import KEY, OUT, load
from .nir import DAYS, System, draws

FIVE = ["BRZ_500", "MNT_500"]; WINDOWS = [0, 14, 21, 28, 35, 42, 49, 56]


def past(a, lo, hi):
    """Deal days between lo and hi days ago."""
    m = hi + 1; c = np.cumsum(np.pad(a, ((0, 0), (m, 0))), axis=1); n = a.shape[1]
    return c[:, m - lo:m - lo + n] - c[:, m - hi - 1:m - hi - 1 + n]


def features(S, bins):
    X = []
    for d in S.deals:
        a = S.live[d].astype(float); X += [a] + [past(a, lo, hi) for lo, hi in bins]
    dow = DAYS.dayofweek.values
    return np.stack(X + [np.broadcast_to((dow == j).astype(float), a.shape) for j in range(1, 7)], axis=2)


def bins_for(w): return [] if w == 0 else [(1, 14)] if w == 14 else [(1, 14), (15, w)]


def demean(M, g, w, n):
    s = np.stack([np.bincount(g, w * M[:, j], n) for j in range(M.shape[1])], 1); k = np.bincount(g, w, n); return s / np.maximum(k, 1)[:, None], k


def holdout(S, y, X, level, reps=4, folds=10):
    """Mean squared error on hidden weeks, by customer-week and for all customers together. One value per fold."""
    nC, nT = y.shape; act = S.active.ravel(); per = np.tile(level, nC); cu = np.repeat(np.arange(nC), nT); g = cu * (level.max() + 1) + per; ng = g.max() + 1
    week = np.tile(np.arange(nT) // 7, nC); Z = np.c_[X.reshape(-1, X.shape[2]), y.ravel()]; out = []
    for r in range(reps):
        f = np.random.default_rng(100 + r).permutation(week.max() + 1) % folds
        for k in range(folds):
            te = act & (f[week] == k); tr = (act & ~te).astype(float); mu, n = demean(Z, g, tr, ng); mc, _ = demean(Z, cu, tr, nC)
            mu = np.where(n[:, None] >= 7, mu, np.nan); m = mu[g]; m = np.where(np.isnan(m), mc[cu], m)
            D = (Z - m); T = D * tr[:, None]; A = T.T @ T; b = np.linalg.solve(A[:-1, :-1] + 1e-6 * np.eye(A.shape[0] - 1), A[:-1, -1])
            e = (D[:, -1] - D[:, :-1] @ b) * te; cw = np.bincount(cu * (week.max() + 1) + week, e); tot = np.bincount(week, e)
            used = np.unique(week[te]); ncw = len(np.unique((cu * (week.max() + 1) + week)[te])); out.append((np.sum(cw ** 2) / ncw, np.sum(tot[used] ** 2) / len(used)))
    return np.array(out)


def main(folder):
    L, _ = load(folder); S = System(L); y = S.y(FIVE).astype(float)
    per = lambda f: pd.PeriodIndex(DAYS, freq=f).factorize()[0]
    levels = {"customer only": np.zeros(len(DAYS), int), "customer x quarter": per("Q"), "customer x month": per("M"), "customer x 60 days": np.arange(len(DAYS)) // 60}
    runs = {("window", w): (bins_for(w), levels["customer x quarter"]) for w in WINDOWS} | {("level", k): (bins_for(35), v) for k, v in levels.items()}
    err = {k: holdout(S, y, features(S, b), lv) for k, (b, lv) in runs.items()}; res = {}
    for part in ("window", "level"):
        E = {k[1]: v for k, v in err.items() if k[0] == part}; best = {i: min(E, key=lambda q: E[q][:, i].mean()) for i in (0, 1)}; rows = []
        for q, v in E.items():
            r = {"choice": q}
            for i, nm in ((0, "by_customer_week"), (1, "all_customers")):
                b = E[best[i]][:, i]; d = v[:, i] - b; r[nm] = {"root_mean_square_error": float(np.sqrt(v[:, i].mean())), "gap_to_best_percent": float(100 * d.mean() / b.mean()), "standard_error_percent": float(100 * d.reshape(4, 10).mean(0).std(ddof=1) / np.sqrt(10) / b.mean())}
                r[nm]["supported"] = bool(d.mean() <= d.reshape(4, 10).mean(0).std(ddof=1) / np.sqrt(10) + 1e-9)
            rows.append(r)
        res[part] = {"best": {"by_customer_week": best[0], "all_customers": best[1]}, "rows": rows}
    # days between two 5L orders of one wholesaler
    m = L[(L.market == "INDIRECT_MOH") & (L.CodeClient != KEY) & L["product"].isin(FIVE) & (L.QTE_PACK > 0)]
    gap = m.drop_duplicates(["CodeClient", "date"]).sort_values("date").groupby("CodeClient").date.diff().dt.days.dropna()
    big = m[m.discounted].drop_duplicates(["CodeClient", "date"])[["CodeClient", "date"]]; allo = m.drop_duplicates(["CodeClient", "date"])[["CodeClient", "date"]].sort_values("date"); allo["next"] = allo.groupby("CodeClient").date.shift(-1)
    g2 = (big.merge(allo, on=["CodeClient", "date"]).eval("next - date")).dt.days.dropna(); q = lambda s: {"orders": len(s), **{f"p{p}": float(np.percentile(s, p)) for p in (50, 75, 80, 90)}, "share_within_35_days": float((s <= 35).mean()), "share_within_28_days": float((s <= 28).mean())}
    res["days_between_5l_orders"] = {"all_orders": q(gap), "after_an_order_on_the_deal": q(g2)}
    # effect of one deal day in each of the eight weeks that follow, both 5L deals, customers resampled
    b8 = [(7 * i + 1, 7 * i + 7) for i in range(8)]; X = features(S, b8); nC, nT = y.shape; lv = levels["customer x quarter"]; nq = lv.max() + 1; w = S.active.astype(float); Z = np.concatenate([X, y[..., None]], 2); C = np.zeros((nC, Z.shape[2], Z.shape[2]))
    for j in range(nq):
        t = lv == j; z, ww = Z[:, t], w[:, t]; mu = np.einsum("it,itk->ik", ww, z) / np.maximum(ww.sum(1), 1)[:, None]; z = (z - mu[:, None]) * ww[..., None]; C += np.einsum("itk,itl->ikl", z, z)
    def beta(wt): A = np.tensordot(wt, C, 1); return np.linalg.solve(A[:-1, :-1] + 1e-6 * np.eye(len(A) - 1), A[:-1, -1])
    expo = np.einsum("it,itk->k", S.year.astype(float), X); ix = [[S.deals.index(d) * 9 + j for d in FIVE] for j in range(9)]
    prof = lambda b: np.array([sum(b[i] * expo[i] for i in I) for I in ix]); pt = prof(beta(np.ones(nC))); B = np.array([prof(beta(x)) for x in draws(nC, 1000, np.random.default_rng(19))])
    res["week_by_week_mad_a_year"] = [{"week_after": j, "value": float(pt[j]), "low": float(np.percentile(B[:, j], 5)), "high": float(np.percentile(B[:, j], 95))} for j in range(9)]
    res["running_total_mad_a_year"] = [{"weeks_counted": j, "value": float(pt[:j + 1].sum()), "low": float(np.percentile(B[:, :j + 1].sum(1), 5)), "high": float(np.percentile(B[:, :j + 1].sum(1), 95))} for j in range(9)]
    try:
        from sklearn.linear_model import PoissonRegressor; from sklearn.preprocessing import OneHotEncoder; from scipy.sparse import hstack, csr_matrix
        X35 = features(S, bins_for(35)); a = S.active.ravel(); g = (np.repeat(np.arange(nC), nT) * nq + np.tile(lv, nC))[a]; yy = np.maximum(y.ravel()[a], 0) / 100; M = X35.reshape(-1, X35.shape[2])[a]; M = M / np.r_[np.tile([1, 14, 21], 4), np.ones(6)]
        keep = np.isin(g, np.flatnonzero(np.bincount(g, yy) > 0)); G = OneHotEncoder().fit_transform(g[keep, None]); p = PoissonRegressor(alpha=1e-5, max_iter=3000, tol=1e-7, solver="newton-cholesky").fit(hstack([csr_matrix(M[keep]), G]).tocsr(), yy[keep])
        res["poisson_deal_day_effect_percent"] = {d: float(100 * (np.exp(p.coef_[S.deals.index(d) * 3]) - 1)) for d in FIVE}
    except ImportError: res["poisson_deal_day_effect_percent"] = None
    z = y[S.active]; res["days_with_no_5l_sale"] = float((z == 0).mean()); res["days_below_zero"] = int((z < 0).sum())
    (OUT / "choices.json").write_text(json.dumps(res, indent=1)); return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    for p in ("window", "level"):
        print(p, r[p]["best"])
        for x in r[p]["rows"]: print("  ", x["choice"], *[(round(x[k]["root_mean_square_error"], 1), f"+{x[k]['gap_to_best_percent']:.2f}% se {x[k]['standard_error_percent']:.2f}", x[k]["supported"]) for k in ("by_customer_week", "all_customers")])
    print(r["days_between_5l_orders"]); [print(x) for x in r["week_by_week_mad_a_year"]]; print([(x["weeks_counted"], round(x["value"]), round(x["low"]), round(x["high"])) for x in r["running_total_mad_a_year"]]); print(r["poisson_deal_day_effect_percent"], r["days_with_no_5l_sale"], r["days_below_zero"])
