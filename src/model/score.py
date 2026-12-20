"""Score output/predictions.csv and write output/scores.json.

score() is the agreed rule and is unchanged. Added by the ml-engineer: error on totals, and the stored TabICL score.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))

FOLDS = {1: ("2017-03-06", "2017-06-26"), 2: ("2017-07-03", "2017-10-23"), 3: ("2017-10-30", "2018-02-19")}   # first day of first / last test week
MODELS = {"pred_rule": "13-week average (fixed rule)", "pred_boosting": "Gradient boosting", "pred_tabicl": "TabICL v2"}
KEY = ["customer", "product", "week"]
BIAS_LIMIT = .05


def test_cases(panel):
    """The cases every contender is scored on: wholesalers, no deal running, largest account left out."""
    ok = panel[(panel.channel == "INDIRECT") & panel.deal_off & ~panel.key_account]
    return pd.concat([ok[ok.week.between(*map(pd.Timestamp, w))].assign(fold=f) for f, w in FOLDS.items()], ignore_index=True)


def wape(a, p): return float(np.abs(a - p).sum() / a.sum())
def bias(a, p): return float(p.sum() / a.sum() - 1)


def score(df, draws=2000, seed=1):
    cols = [c for c in MODELS if c in df and df[c].notna().all()]
    weeks = df.week.unique(); idx = {w: np.flatnonzero((df.week == w).values) for w in weeks}
    A = np.array([df.net.values[idx[w]].sum() for w in weeks])
    E = {c: np.array([np.abs(df.net.values - df[c].values)[idx[w]].sum() for w in weeks]) for c in cols}
    S = {c: np.array([df[c].values[idx[w]].sum() for w in weeks]) for c in cols}
    J = np.random.default_rng(seed).integers(0, len(weeks), (draws, len(weeks)))      # resample whole weeks
    rng = lambda v: [round(float(np.percentile(v, q)), 4) for q in (5, 95)]
    a = A[J].sum(1); out = {"cases": len(df), "weeks": len(weeks), "models": {}}
    for c in cols:
        e = E[c][J].sum(1) / a; b = S[c][J].sum(1) / a - 1
        out["models"][c] = {"name": MODELS[c], "error": round(wape(df.net, df[c]), 4), "error_90": rng(e),
            "bias": round(bias(df.net, df[c]), 4), "bias_90": rng(b),
            "by_fold": {int(f): [round(wape(g.net, g[c]), 4), round(bias(g.net, g[c]), 4)] for f, g in df.groupby("fold")}}
        if c != "pred_rule":
            out["models"][c]["error_minus_rule_90"] = rng(e - E["pred_rule"][J].sum(1) / a)
    fair = {c: m for c, m in out["models"].items() if abs(m["bias"]) <= BIAS_LIMIT} 
    out["winner"] = min(fair, key=lambda c: fair[c]["error"]) if fair else None
    if "lo80" in df: out["coverage_80"] = round(float(((df.net >= df.lo80) & (df.net <= df.hi80)).mean()), 3)
    return out


def totals(df):
    """Extra information, not used to choose the winner: the same predictions added up before they are compared."""
    cols = [c for c in MODELS if c in df and df[c].notna().all()]
    d = df.copy()
    d["block"] = d.groupby("fold").week.transform(lambda w: (w - w.min()).dt.days // 28)
    full = d[d.groupby(["fold", "block"]).week.transform("nunique") == 4]         # the last week of each period is left over
    views = {"all_customers_one_week": (d, ["week"]), "all_customers_four_weeks": (full, ["fold", "block"]),
             "one_customer_all_products_four_weeks": (full, ["customer", "fold", "block"]),
             "one_customer_one_product_four_weeks": (full, ["customer", "product", "fold", "block"])}
    out = {"note": "Extra information. The winner is chosen on single customer-weeks, as fixed before. Weeks with no deal only, so totals hold fewer customers when more deals run."}
    for k, (x, by) in views.items():
        g = x.groupby(by)[["net", *cols]].sum()
        out[k] = {"totals": len(g), **{c: round(wape(g.net, g[c]), 4) for c in cols}}
    g = df[df["product"].isin(["BRZ_500", "MNT_500", "SLV_200"])].groupby("product")
    out["bias_by_product"] = {k: {c: round(bias(x.net, x[c]), 4) for c in cols} for k, x in g}      # a good total can hide errors that cancel
    return out


def add_stored(r, path=Path(__file__).with_name("tabicl_stored.json")):
    """TabICL takes 15 minutes: when it was not rerun, show its stored score, but only for the very same test cases."""
    if "pred_tabicl" in r["models"] or not path.is_file():
        return r
    s = json.loads(path.read_text(encoding="utf-8"))
    if r["cases"] == s["cases"] and abs(r["models"]["pred_rule"]["error"] - s["rule_error"]) < 1e-4:
        r["models"]["pred_tabicl"] = {**s["score"], "name": "TabICL v2 (stored score, not rerun)", "stored": True}
    return r


if __name__ == "__main__":
    o = Path("output"); df = pd.read_csv(o / "predictions.csv", parse_dates=["week"])
    r = add_stored(score(df)); r["totals"] = totals(df); (o / "scores.json").write_text(json.dumps(r, indent=2)); print(json.dumps(r, indent=2))
