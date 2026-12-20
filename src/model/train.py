"""Predict no-deal weekly sales (net, MAD) for every test case. Written by the model teammate, adapted for run.py.

    python src/model/train.py <data>              -> output/predictions.csv (the three official test periods)
    python src/model/train.py <data> --validate   -> scores on three EARLIER periods (2016-03 .. 2017-02),
                                                     the only place settings were chosen
    --tabicl (or ARTE_TABICL=1) also runs TabICL: about 15 minutes, and it downloads its checkpoint the first time.
    Without it, score.py shows TabICL's stored score, labelled as stored.

Predictions name customers, so "output" is always work/model/output, which is never shipped.

For each period: train only on no-deal weeks that end before the period starts. Same seed every run.
"""
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work" / "model" / "output"
sys.path[:0] = [str(ROOT / "src" / "data"), str(ROOT / "src" / "model")]
from arte_load import load_lines, weekly_panel
import score as S
from features import make_features, CATEGORICAL

SEED = 0
BASE_FLOOR = 20.0        # MAD: the ratio model never anchors on a level below this
RATIO_CAP = 4.0          # a week is predicted at most 4x the pair's own recent level
CAL_WEEKS = 16          # weeks just before each period, used to correct the level and calibrate the range
VALID_FOLDS = {1: ("2016-03-07", "2016-06-27"), 2: ("2016-07-04", "2016-10-24"), 3: ("2016-10-31", "2017-02-27")}

# settings chosen on VALID_FOLDS only (see docs/model_method.md)
CFG = dict(model="hurdle", level_fix=False, train_rows="all", tabicl_rows=10_000, range_bins=8)

HGB = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=40,
           l2_regularization=1.0, random_state=SEED)


def cases_for(panel, folds):
    """Same filter as score.test_cases, for any set of periods."""
    ok = panel[(panel.channel == "INDIRECT") & panel.deal_off & ~panel.key_account]
    return pd.concat([ok[ok.week.between(*map(pd.Timestamp, w))].assign(fold=f) for f, w in folds.items()])


def rule(F):
    """Fixed rule: mean net of the previous 13 weeks, zeros and deal weeks included; 0 without history."""
    return F["mean_13w"].fillna(0.0).values


def cat_mask(cols):
    return [c in CATEGORICAL for c in cols]


def base_level(X, col):
    """The customer-product's own recent level, the anchor the ratio model corrects."""
    return np.clip(X[col].fillna(0.0).values, BASE_FLOOR, None)


def fit_boosting(X, y, kind, base_col="mean_13w"):
    """Return a function X -> expected net (a mean, not a median)."""
    cm = cat_mask(X.columns)
    y = y.clip(lower=0)                         # 112 weeks of returns (< 0.1% of sales): read as no sale
    if kind == "ratio":
        # Poisson on net / own level, weighted by that level: same as a Poisson model with the level as
        # offset. The model learns how much this week differs from the pair's usual level.
        b = base_level(X, base_col)
        m = HistGradientBoostingRegressor(loss="poisson", categorical_features=cm, **HGB).fit(X, y.values / b, sample_weight=b)
        return lambda Z: np.clip(m.predict(Z), 0, RATIO_CAP) * base_level(Z, base_col)
    if kind == "poisson":
        m = HistGradientBoostingRegressor(loss="poisson", categorical_features=cm, **HGB).fit(X, y)
        return lambda Z: m.predict(Z)
    # hurdle: P(order this week) x expected amount when there is an order
    clf = HistGradientBoostingClassifier(categorical_features=cm, **HGB).fit(X, (y > 0).astype(int))
    pos = y > 0
    reg = HistGradientBoostingRegressor(loss="gamma", categorical_features=cm, **HGB).fit(X[pos], y[pos])
    return lambda Z: clf.predict_proba(Z)[:, 1] * reg.predict(Z)


def train_rows(panel, end, how):
    m = panel.deal_off & (panel.week < end)
    if how == "indirect":
        m &= panel.channel == "INDIRECT"
    return m


def fit_tabicl(X, y, max_rows):
    from tabicl import TabICLRegressor
    if len(X) > max_rows:                       # most recent rows
        X, y = X.iloc[-max_rows:], y.iloc[-max_rows:]
    m = TabICLRegressor(random_state=SEED, device="cpu")
    m.fit(X.fillna(-1).values, y.clip(lower=0).values)

    def pred(Z):
        Zv = Z.fillna(-1).values
        try:
            out = m.predict(Zv, output_type="mean")
        except TypeError:
            out = m.predict(Zv)
        return np.clip(np.asarray(out, float), 0, None)
    return pred


def range_table(pred, actual, bins):
    """80% range by prediction level: on calibration weeks, group cases by predicted value and keep the
    10th and 90th percentile of what really happened in each group."""
    edges = np.unique(np.quantile(pred, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    b = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, len(edges) - 2)
    lo, hi = [], []
    for i in range(len(edges) - 1):
        a = actual[b == i]
        if not len(a):
            lo.append(0.0); hi.append(0.0); continue
        l = np.quantile(a, .10)
        # many weeks are exactly 0: when the low end is 0 all of them are inside, so set the high end
        # to hold 80% of the group in total (not 10% to 90%, which would hold far more than 80%)
        below = (a < l).mean()
        lo.append(l); hi.append(np.quantile(a, min(1.0, below + .80)))
    return edges, np.array(lo), np.array(hi)


def apply_range(tab, pred):
    edges, lo, hi = tab
    b = np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, len(edges) - 2)
    return lo[b], hi[b]


def run(panel, F, folds, cfg, use_tabicl=True, log=print):
    cols = list(F.columns)
    cases = cases_for(panel, folds)
    out = []
    for f, (a, z) in folds.items():
        start = pd.Timestamp(a)
        c = cases[cases.fold == f]
        Xc = F.loc[c.index, cols]
        res = dict(pred_rule=rule(F.loc[c.index]))

        # calibration window: the CAL_WEEKS just before the period, predicted by a model that stops before it
        cal_start = start - pd.Timedelta(weeks=CAL_WEEKS)
        cal = cases_for(panel, {0: (cal_start, start - pd.Timedelta(days=7))})
        tr_cal = train_rows(panel, cal_start, cfg["train_rows"])
        tr = train_rows(panel, start, cfg["train_rows"])

        t = time.time()
        m_cal = fit_boosting(F.loc[tr_cal, cols], panel.net[tr_cal], cfg["model"], cfg.get("base", "mean_13w"))
        p_cal = m_cal(F.loc[cal.index, cols])
        factor = cal.net.sum() / p_cal.sum() if cfg["level_fix"] else 1.0
        m = fit_boosting(F.loc[tr, cols], panel.net[tr], cfg["model"], cfg.get("base", "mean_13w"))
        res["pred_boosting"] = np.clip(m(Xc) * factor, 0, None)
        log(f"  period {f}: boosting trained on {tr.sum():,} rows, level factor {factor:.3f} ({time.time()-t:.0f}s)")

        if use_tabicl:
            t = time.time()
            try:
                by_week = lambda m: panel.loc[m].sort_values(["week", "customer", "product"], kind="stable").index
                tfac = 1.0
                if cfg["level_fix"]:
                    ic = by_week(tr_cal)
                    pt_cal = fit_tabicl(F.loc[ic, cols], panel.net[ic], cfg["tabicl_rows"])(F.loc[cal.index, cols])
                    tfac = cal.net.sum() / pt_cal.sum()
                it = by_week(tr)
                mt = fit_tabicl(F.loc[it, cols], panel.net[it], cfg["tabicl_rows"])
                res["pred_tabicl"] = np.clip(mt(Xc) * tfac, 0, None)
                log(f"  period {f}: TabICL level factor {tfac:.3f} ({time.time()-t:.0f}s)")
            except Exception as e:                      # keep going without it, and say so
                log(f"  period {f}: TabICL failed: {e!r}")
                use_tabicl = False

        # 80% range around the boosting prediction, calibrated on the weeks before the period
        tab = range_table(p_cal * factor, cal.net.values, cfg["range_bins"])
        res["lo80"], res["hi80"] = apply_range(tab, res["pred_boosting"])
        out.append(c[S.KEY + ["fold", "net"]].assign(**res))
    d = pd.concat(out, ignore_index=True)
    if "pred_tabicl" in d and d.pred_tabicl.isna().any():
        d = d.drop(columns="pred_tabicl")
    return d


def summary(d):
    r = S.score(d)
    rows = [f"    {c:14s} error {m['error']:.4f}  bias {m['bias']:+.4f}  by period "
            + " ".join(f"{k}:{v[0]:.3f}/{v[1]:+.3f}" for k, v in m["by_fold"].items())
            for c, m in r["models"].items()]
    return "\n".join(rows) + f"\n    winner {r['winner']}, 80% range holds {r.get('coverage_80')}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = args[0] if args else ROOT.parent / "ArteDrink_Data"
    validate = "--validate" in sys.argv
    use_tabicl = "--tabicl" in sys.argv or os.environ.get("ARTE_TABICL") == "1"
    np.random.seed(SEED)
    panel = weekly_panel(load_lines(folder), folder)
    F = make_features(panel)
    if validate:
        d = run(panel, F, VALID_FOLDS, CFG, use_tabicl)
        print("VALIDATION (2016-03 .. 2017-02, never the test periods)\n" + summary(d))
        return
    d = run(panel, F, S.FOLDS, CFG, use_tabicl)
    expect = S.test_cases(panel)
    assert len(d) == len(expect), "test cases do not match score.test_cases"
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "predictions.csv", index=False)
    print(f"wrote {len(d):,} rows to work/model/output/predictions.csv")


if __name__ == "__main__":
    main()
