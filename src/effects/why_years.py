"""Stop 7 of the "why" review: is the deal-day effect the same each year, so that pooling 2015 to 2018 is fair?
Rule in docs/decisions.md, 19 Dec (stop 7).

    python -W ignore -m src.effects.why_years ../ArteDrink_Data
"""
import json, sys
import numpy as np
from .common import OUT, load, rng90
from .nir import DAYS, System, draws
from .choices import past

FIVE = ["BRZ_500", "MNT_500"]
CUTS = ["2016-03-01", "2017-03-01"]
NAMES = ["Jan 2015 to Feb 2016", "Mar 2016 to Feb 2017", "Mar 2017 to Feb 2018 (last year)"]


def main(folder):
    L, _ = load(folder)
    S = System(L)
    period = np.searchsorted(np.array(CUTS, dtype="datetime64[D]"), DAYS.values.astype("datetime64[D]"), side="right")
    out, cols = [], {}
    for d in S.deals:
        a = S.live[d].astype(float)
        cols[d] = len(out)
        out += ([a * (period == p)[None, :] for p in range(3)] if d in FIVE else [a]) + [past(a, 1, 14), past(a, 15, 35)]
    dow = DAYS.dayofweek.values
    out += [np.broadcast_to((dow == j).astype(float), out[0].shape) for j in range(1, 7)]
    X = np.stack(out, axis=2)
    C, K = S.cells(X, [S.y(FIVE)]); C = C.sum(1)
    W = np.vstack([np.ones(len(S.cust)), draws(len(S.cust), 1000, np.random.default_rng(47))])
    T = np.einsum("bi,ikl->bkl", W, C)
    B = np.linalg.solve(T[:, :K, :K] + 1e-6 * np.eye(K), T[:, :K, K:])[:, :, 0]
    n = np.einsum("it,itk->k", S.active.astype(float), X)                   # deal customer-days in each period
    per = []
    res = {"mad_per_wholesaler_per_deal_day": {}}
    for p in range(3):
        j = [cols[d] + p for d in FIVE]
        v = (B[:, j] * n[j]).sum(1) / n[j].sum()
        per.append((v, n[j].sum()))
        res["mad_per_wholesaler_per_deal_day"][NAMES[p]] = {**rng90(v[0], v[1:]), "deal_customer_days": float(n[j].sum())}
    early = (per[0][0] * per[0][1] + per[1][0] * per[1][1]) / (per[0][1] + per[1][1])
    res["last_year_minus_earlier"] = rng90((per[2][0] - early)[0], (per[2][0] - early)[1:])
    E = np.einsum("it,itk->k", S.year.astype(float), X)
    j = [cols[d] + 2 for d in FIVE]
    res["deal_day_gain_last_year_with_its_own_value"] = rng90(float((E[j] * B[0, j]).sum()), (B[1:, j] * E[j]).sum(1))
    (OUT / "why_years.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    k = lambda x: f"{x['value']:,.1f} [{x['low']:,.1f}, {x['high']:,.1f}]"
    for nm, x in r["mad_per_wholesaler_per_deal_day"].items():
        print(f"{nm:34s} {k(x)}  ({x['deal_customer_days']:.0f} deal customer-days)")
    print("last year minus earlier", k(r["last_year_minus_earlier"]))
    print("deal-day gain last year, own value", k(r["deal_day_gain_last_year_with_its_own_value"]))
