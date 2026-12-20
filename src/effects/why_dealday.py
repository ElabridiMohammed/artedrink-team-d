"""Stop 6 of the "why" review: the deal-day term (beta 1), and the reference brands. Rule in docs/decisions.md, 19 Dec (stop 6).

    python -W ignore -m src.effects.why_dealday ../ArteDrink_Data

(1) Does a deal sell as much on day 10 of a run as on day 1? Live term split by day of the run.
(2) The move next to each other brand, one at a time (Part E of assumptions.md).
"""
import json, sys
import numpy as np, pandas as pd
from .common import OUT, load, rng90
from .nir import DAYS, System, draws, estimate, REF_STILL
from .choices import holdout, past
from .lead import ON, OFF

FIVE = ["BRZ_500", "MNT_500"]
BINS = [(1, 3), (4, 7), (8, 14), (15, 10_000)]
NAMES = ["days 1 to 3", "days 4 to 7", "days 8 to 14", "day 15 and later"]


def run_position(a):
    """1, 2, 3 ... inside each run of deal days, 0 when the deal is off."""
    a = (a > .5).astype(int); c = np.cumsum(a, 1)
    return (c - np.maximum.accumulate(np.where(a == 0, c, 0), 1)) * a


def design(S, live, split):
    out, cols = [], {}
    for d in S.deals:
        a = live[d].astype(float)
        cols[d] = len(out)
        if split:
            p = run_position(a); out += [((p >= lo) & (p <= hi)).astype(float) for lo, hi in BINS]
        else:
            out += [a]
        out += [past(a, 1, 14), past(a, 15, 35)]
    dow = DAYS.dayofweek.values
    out += [np.broadcast_to((dow == j).astype(float), out[0].shape) for j in range(1, 7)]
    return np.stack(out, axis=2), cols


def coefs(S, X, W):
    C, K = S.cells(X, [S.y(FIVE)]); C = C.sum(1)
    T = np.einsum("bi,ikl->bkl", W, C)
    return np.linalg.solve(T[:, :K, :K] + 1e-6 * np.eye(K), T[:, :K, K:])[:, :, 0]      # draws x terms, MAD per customer-day


def plans(S):
    t = np.arange(len(DAYS))
    return [{**S.live, **{k: np.broadcast_to((((t + o) % (ON + OFF)) < ON).astype(float), S.live[k].shape) for k in FIVE}} for o in range(0, ON + OFF, 7)]


def gain(S, B, live, split):
    """Deal-day gain on last year's days for the two 5L deals, under a calendar."""
    X, cols = design(S, live, split)
    E = np.einsum("it,itk->k", S.year.astype(float), X)
    j = [cols[d] + i for d in FIVE for i in (range(4) if split else range(1))]
    return float(E[j] @ B[j])


def main(folder):
    L, _ = load(folder)
    S = System(L)
    W = np.vstack([np.ones(len(S.cust)), draws(len(S.cust), 1000, np.random.default_rng(43))])
    X1, c1 = design(S, S.live, False); X4, c4 = design(S, S.live, True)
    assert np.allclose(X1, S.design())
    B1, B4 = coefs(S, X1, W), coefs(S, X4, W)
    E4 = np.einsum("it,itk->k", S.year.astype(float), X4)
    res = {"day_of_run": {}}
    per = []
    for b in range(4):
        j = [c4[d] + b for d in FIVE]; n = E4[j]
        v = (B4[:, j] * n).sum(1) / max(n.sum(), 1)
        per.append(v)
        res["day_of_run"][NAMES[b]] = {"mad_per_wholesaler_per_deal_day": rng90(v[0], v[1:]), "customer_days_last_year": float(n.sum())}
    d = per[0] - per[2]
    res["days_1_to_3_minus_days_8_to_14"] = rng90(d[0], d[1:])
    j1 = [c1[d] for d in FIVE]; n1 = np.einsum("it,itk->k", S.year.astype(float), X1)[j1]
    res["straight_line_mad_per_wholesaler_per_deal_day"] = rng90(((B1[:, j1] * n1).sum(1) / n1.sum())[0], ((B1[:, j1] * n1).sum(1) / n1.sum())[1:])
    y, lv = S.y(FIVE).astype(float), S.q
    e1, e4 = holdout(S, y, X1, lv), holdout(S, y, X4, lv)
    res["hidden_weeks"] = {}
    for i, part in ((0, "by_customer_week"), (1, "all_customers")):
        dd = e4[:, i] - e1[:, i]; se = dd.reshape(4, 10).mean(0).std(ddof=1) / np.sqrt(10)
        res["hidden_weeks"][part] = {"split_minus_straight_percent": float(100 * dd.mean() / e1[:, i].mean()), "standard_error_percent": float(100 * se / e1[:, i].mean())}
    runs = run_position(np.maximum(S.live["BRZ_500"], S.live["MNT_500"]))
    ends = (runs > 0) & (np.roll(runs, -1, 1) == 0)
    res["run_length_last_year_days"] = {k: float(v) for k, v in pd.Series(runs[ends & S.year]).describe(percentiles=[.25, .5, .75]).items()}
    P = plans(S)
    for nm, split, B, in (("straight line", False, B1[0]), ("split by day of run", True, B4[0])):
        now = gain(S, B, S.live, split); new = np.mean([gain(S, B, p, split) for p in P])
        res.setdefault("example_calendar_keeps", {})[nm] = {"deal_day_gain_last_year": now, "deal_day_gain_example_calendar": new, "share_kept": new / now}
    # (2) references one at a time
    prods = S.L[S.L.year].groupby("product").net.sum()
    brands = {"Perlis (published reference)": REF_STILL, "Sel Va, other sizes": ["SLV_50", "SLV_150", "SLV_33", "SLV_75"], "Monta, other sizes": ["MNT_150", "MNT_50", "MNT_33"],
              "Vivra": [p for p in prods.index if p.startswith("VVR")], "Zesta": [p for p in prods.index if p.startswith("ZST")],
              "all other drinks": [p for p in prods.index if p not in FIVE + ["SLV_200"]]}
    res["references"] = {}
    for nm, ref in brands.items():
        ref = [p for p in ref if p in prods.index]
        e = estimate(S, FIVE, ["SLV_200"], ref, n=600, shifts=0, two_way=False)
        t = e["total_vs_reference"]
        res["references"][nm] = {"sales_last_year": float(prods[ref].sum()), "move_half_the_days": {"value": -t["value"] / 2, "low": -t["high"] / 2, "high": -t["low"] / 2}}
    (OUT / "why_dealday.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    k = lambda x: f"{x['value']:,.1f} [{x['low']:,.1f}, {x['high']:,.1f}]"
    for nm, x in r["day_of_run"].items():
        print(f"{nm:18s} {k(x['mad_per_wholesaler_per_deal_day'])} MAD per wholesaler per deal day, {x['customer_days_last_year']:.0f} customer-days")
    print("straight line", k(r["straight_line_mad_per_wholesaler_per_deal_day"]), "| days 1-3 minus 8-14", k(r["days_1_to_3_minus_days_8_to_14"]))
    print("hidden weeks", r["hidden_weeks"]); print("run length", r["run_length_last_year_days"]); print("calendar", r["example_calendar_keeps"])
    for nm, x in r["references"].items():
        m = x["move_half_the_days"]; print(f"{nm:30s} sales {x['sales_last_year']:>10,.0f}  move {m['value']:>9,.0f} [{m['low']:,.0f}, {m['high']:,.0f}]")
