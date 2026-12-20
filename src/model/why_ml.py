"""Stop 10 of the "why" review: the ML baseline (Test 2). Rule in docs/decisions.md, 19 Dec (stop 10).

    python src/model/why_ml.py

Reads the stored test predictions (work/model/output/predictions.csv, never shipped) and results/model/scores.json.
Writes grouped results only to results/model/why_ml.json.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LIMITS = [0.03, 0.05, 0.07, 0.10]


def main():
    s = json.loads((ROOT / "results/model/scores.json").read_text())
    m = s["models"]
    res = {"winner_by_limit": {}}
    for lim in LIMITS:
        fair = {c: v for c, v in m.items() if abs(v["bias"]) <= lim}
        res["winner_by_limit"][f"{lim:.0%}"] = {"inside": sorted(fair), "winner": min(fair, key=lambda c: fair[c]["error"]) if fair else None}
    df = pd.read_csv(ROOT / "work/model/output/predictions.csv", parse_dates=["week"])
    assert len(df) == s["cases"] == 4752
    a = df.net.values
    res["zero_weeks_share"] = float((a == 0).mean())
    res["forecast_of_zero"] = {"error": float(np.abs(a).sum() / a.sum()), "bias": -1.0}
    weeks = df.week.unique(); idx = [np.flatnonzero((df.week == w).values) for w in weeks]
    J = np.random.default_rng(1).integers(0, len(weeks), (2000, len(weeks)))
    sq = {c: np.array([((a - df[c].values)[i] ** 2).sum() for i in idx]) for c in ("pred_rule", "pred_boosting")}
    n = np.array([len(i) for i in idx])
    rmse = {c: float(np.sqrt(sq[c].sum() / n.sum())) for c in sq}
    gap = np.sqrt(sq["pred_boosting"][J].sum(1) / n[J].sum(1)) - np.sqrt(sq["pred_rule"][J].sum(1) / n[J].sum(1))
    res["root_mean_squared_error_mad"] = {**rmse, "boosting_minus_rule": rmse["pred_boosting"] - rmse["pred_rule"],
                                          "boosting_minus_rule_90": [float(np.percentile(gap, 5)), float(np.percentile(gap, 95))],
                                          "mean_weekly_sale_mad": float(a.mean())}
    (ROOT / "results/model/why_ml.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
