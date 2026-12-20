"""Stop 5 of the "why" review: the after-deal terms (beta 2: deal days 1 to 14 days ago; beta 3: 15 to 35 days ago).
Rule in docs/decisions.md, 19 Dec (stop 5).

    python -W ignore -m src.effects.why_after ../ArteDrink_Data

(1) Shape of the after-terms with 35 days: one term, two (published), five weekly ones: hidden-week error and the move.
(2) The deal-day gain and the move with after-windows from 0 to 56 days.
"""
import json, sys
import numpy as np, pandas as pd
from .common import OUT, load, rng90
from .nir import DAYS, System, draws
from .choices import holdout, past

FIVE = ["BRZ_500", "MNT_500"]


def design(S, bins):
    """Live, then deal days in each window of past days, for every deal; then the weekday."""
    out, cols = [], {}
    for d in S.deals:
        a = S.live[d].astype(float)
        cols[d] = list(range(len(out), len(out) + 1 + len(bins)))
        out += [a] + [past(a, lo, hi) for lo, hi in bins]
    dow = DAYS.dayofweek.values
    out += [np.broadcast_to((dow == j).astype(float), out[0].shape) for j in range(1, 7)]
    return np.stack(out, axis=2), cols


def mad(S, X, cols, n=600, seed=41):
    """MAD a year on last year's days for the two 5L deals: deal days only, plus the weeks after, plus Sel Va 2L; customers resampled."""
    C, K = S.cells(X, [S.y(FIVE), S.y(["SLV_200"])])
    C = C.sum(1)                                                         # customer x terms x terms, quarters added up
    E = np.einsum("it,itk->ik", S.year.astype(float), X)
    W = np.vstack([np.ones(len(S.cust)), draws(len(S.cust), n, np.random.default_rng(seed))])
    T = np.einsum("bi,ikl->bkl", W, C)
    B = np.linalg.solve(T[:, :K, :K] + 1e-6 * np.eye(K), T[:, :K, K:])  # draws x terms x (own, Sel Va 2L)
    v = (W @ E)[:, :, None] * B
    live = [cols[d][0] for d in FIVE]; every = [j for d in FIVE for j in cols[d]]
    parts = np.stack([v[:, live, 0].sum(1), v[:, every, 0].sum(1), v[:, every, 0].sum(1) + v[:, every, 1].sum(1)], 1)
    out = {k: rng90(parts[0, i], parts[1:, i]) for i, k in enumerate(["deal_days_only", "plus_weeks_after", "plus_sel_va_2l"])}
    t = out["plus_sel_va_2l"]
    out["move_half_the_days"] = {"value": -t["value"] / 2, "low": -t["high"] / 2, "high": -t["low"] / 2}
    return out


def bins_for(w):
    return [] if w == 0 else [(1, w)] if w <= 14 else [(1, 14), (15, w)]


def main(folder):
    L, _ = load(folder)
    S = System(L)
    X, cols = design(S, bins_for(35))
    assert np.allclose(X, S.design()), "this design must equal the published one"
    check = mad(S, X, cols, n=10)
    assert abs(check["deal_days_only"]["value"] - 37438) < 5 and abs(check["plus_sel_va_2l"]["value"] + 11588) < 5, check
    res = {"shapes_35_days": {}, "windows": {}}
    y, lv = S.y(FIVE).astype(float), S.q
    shapes = {"one term, days 1 to 35": [(1, 35)], "two terms, 1 to 14 and 15 to 35 (published)": [(1, 14), (15, 35)],
              "five weekly terms": [(1, 7), (8, 14), (15, 21), (22, 28), (29, 35)]}
    err = {}
    for nm, b in shapes.items():
        Xs, cs = design(S, b)
        err[nm] = holdout(S, y, Xs, lv)
        res["shapes_35_days"][nm] = {"effect": mad(S, Xs, cs)}
    for i, part in ((0, "by_customer_week"), (1, "all_customers")):
        best = min(err, key=lambda q: err[q][:, i].mean())
        for nm, v in err.items():
            d = v[:, i] - err[best][:, i]; se = d.reshape(4, 10).mean(0).std(ddof=1) / np.sqrt(10)
            res["shapes_35_days"][nm][part] = {"gap_to_best_percent": float(100 * d.mean() / err[best][:, i].mean()), "standard_error_percent": float(100 * se / err[best][:, i].mean()), "supported": bool(d.mean() <= se + 1e-9), "best": best == nm}
    for w in (0, 7, 14, 21, 28, 35, 42, 49, 56):                       # the window changes only the design, so the same System serves
        Xw, cw = design(S, bins_for(w))
        res["windows"][w] = mad(S, Xw, cw)
    (OUT / "why_after.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    k = lambda x: f"{x['value']:,.0f} [{x['low']:,.0f}, {x['high']:,.0f}]"
    for nm, x in r["shapes_35_days"].items():
        print(f"{nm:46s} move {k(x['effect']['move_half_the_days'])} | week {x['by_customer_week']} | total {x['all_customers']}")
    for w, x in r["windows"].items():
        print(f"{w:>3} days: gain {k(x['deal_days_only'])} | plus after {k(x['plus_weeks_after'])} | total {k(x['plus_sel_va_2l'])} | move {k(x['move_half_the_days'])}")
