"""Why 13 weeks, and why not a linear regression? Rule in docs/decisions.md, 19:11.   python -W ignore src/model/choices.py ../ArteDrink_Data"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import train as T, score as S
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer


def main(folder):
    panel = T.weekly_panel(T.load_lines(folder), folder); F = T.make_features(panel); out = {}
    num = [c for c in F.columns if c not in T.CATEGORICAL]; cat = [c for c in F.columns if c in T.CATEGORICAL]; X = F.copy(); X[num] = X[num].astype(float).fillna(0.0)
    for name, folds in (("choice_year_2016_17", T.VALID_FOLDS), ("test_year_2017_18", S.FOLDS)):
        c = T.cases_for(panel, folds); P = {f"average_{w}_weeks": F.loc[c.index, f"mean_{w}w"].fillna(0.0).values for w in (4, 8, 13, 26, 52)}; lin = pd.Series(0.0, index=c.index)
        for f, (a, _) in folds.items():
            tr = T.train_rows(panel, pd.Timestamp(a), "all"); te = c.index[c.fold == f]
            m = make_pipeline(make_column_transformer((StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), cat)), Ridge(alpha=1.0)).fit(X[tr], panel.net[tr].clip(lower=0)); lin[te] = np.clip(m.predict(X.loc[te]), 0, None)
        P["linear_regression"] = lin.values; y = c.net.values; wk = c.week.values; W = np.unique(wk); J = np.random.default_rng(1).integers(0, len(W), (2000, len(W))); by = lambda v: pd.Series(v).groupby(wk).sum().reindex(W).values[J].sum(1); A = by(y); e13 = by(np.abs(y - P["average_13_weeks"])) / A; out[name] = {}
        for k, p in P.items(): e = by(np.abs(y - p)) / A; out[name][k] = {"error": S.wape(y, p), "bias": S.bias(y, p), "bias_90": np.percentile(by(p) / A - 1, [5, 95]).tolist(), "error_minus_13_weeks_90": np.percentile(e - e13, [5, 95]).tolist(), "inside_limit": abs(S.bias(y, p)) <= .05}
        ok = {k: v for k, v in out[name].items() if v["inside_limit"]}; out[name]["winner"] = min(ok, key=lambda k: ok[k]["error"]) if ok else None
    (T.ROOT / "results" / "model" / "choices.json").write_text(json.dumps(out, indent=1, default=bool)); return out


if __name__ == "__main__":
    for k, v in main(sys.argv[1]).items():
        print(k, "winner", v.pop("winner")); [print("  ", n, f"{100*m['error']:.1f}% bias {100*m['bias']:+.1f}% [{100*m['bias_90'][0]:.1f}, {100*m['bias_90'][1]:.1f}] gap to 13w [{100*m['error_minus_13_weeks_90'][0]:.1f}, {100*m['error_minus_13_weeks_90'][1]:.1f}]") for n, m in v.items()]
