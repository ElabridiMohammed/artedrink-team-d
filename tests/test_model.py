"""Checks on the model and on the 5L deal check. Run from artedrink/:  .venv/bin/python -m pytest tests/test_model.py -q

The data folder comes from ARTE_DATA (default ../ArteDrink_Data). Without it only the made-up cases run.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "data"), str(ROOT / "src" / "model")]
os.environ.setdefault("OMP_NUM_THREADS", "3")
import arte_load as al  # noqa: E402
import deal_check as dc  # noqa: E402
import score as S  # noqa: E402
import train as T  # noqa: E402
from features import make_features  # noqa: E402

DATA = Path(os.environ.get("ARTE_DATA", ROOT.parent / "ArteDrink_Data"))
RESULTS = ROOT / "results" / "model"
needs_data = pytest.mark.skipif(not (DATA.is_dir() and all(list(DATA.rglob(f"{n}.csv")) for n in al.FILES)), reason=f"the five CSV files are not in {DATA}")


@pytest.fixture(scope="module")
def panel():
    return al.weekly_panel(al.load_lines(DATA), DATA)


@pytest.fixture(scope="module")
def F(panel):
    return make_features(panel)


def scramble(panel, rows):
    """The same table with nonsense sales in some rows."""
    q, g = panel.copy(), np.random.default_rng(0)
    q.loc[rows, ["net", "list"]] = g.uniform(0, 9999, (int(rows.sum()), 2))
    q.loc[rows, "own_discount"] = g.random(int(rows.sum())) > .5
    return q


@needs_data
def test_no_input_sees_the_week_or_later(panel, F):
    cut = pd.Timestamp("2017-07-03")
    q, early = scramble(panel, panel.week >= cut), panel.week <= cut
    pd.testing.assert_frame_equal(F[early], make_features(q)[early])
    pd.testing.assert_frame_equal(dc.clean_features(panel)[early], dc.clean_features(q)[early])


@needs_data
def test_deal_weeks_never_reach_the_inputs_of_the_deal_check(panel):
    """Change every sale made in a deal week, past ones included: the no-deal inputs must not move."""
    pd.testing.assert_frame_equal(dc.clean_features(panel), dc.clean_features(scramble(panel, ~panel.deal_off)))


@needs_data
def test_training_stops_before_the_period(panel, F):
    """Nonsense sales after the first day of period 1 must not change what is predicted for its first week."""
    start = pd.Timestamp(S.FOLDS[1][0])
    q, one = scramble(panel, panel.week >= start), {1: S.FOLDS[1]}
    a = T.run(panel, F, one, T.CFG, use_tabicl=False, log=lambda *_: None)
    b = T.run(q, make_features(q), one, T.CFG, use_tabicl=False, log=lambda *_: None)
    first = a.week == start
    assert first.sum() > 30
    for c in ["pred_rule", "pred_boosting", "lo80", "hi80"]:
        np.testing.assert_allclose(a[first][c], b[first][c])


@needs_data
def test_scores_reproduce(panel, F):
    d = T.run(panel, F, S.FOLDS, T.CFG, use_tabicl=False, log=lambda *_: None)
    new, old = json.loads(json.dumps(S.score(d))), json.loads((RESULTS / "scores.json").read_text())
    assert new["cases"] == old["cases"] == 4752 and new["winner"] == old["winner"] == "pred_rule"
    assert new["models"]["pred_rule"] == old["models"]["pred_rule"]
    for k in ("error", "bias"):                                  # boosting can move in the third digit between computers
        assert abs(new["models"]["pred_boosting"][k] - old["models"]["pred_boosting"][k]) < .01
    for v, x in S.totals(d).items():
        if "pred_rule" in x:
            assert abs(x["pred_rule"] - old["totals"][v]["pred_rule"]) < 1e-4


def test_stored_tabicl_is_labelled_and_tied_to_the_same_cases():
    s = json.loads((ROOT / "src/model/tabicl_stored.json").read_text())
    r = lambda cases: {"cases": cases, "models": {"pred_rule": {"error": s["rule_error"]}}}
    m = S.add_stored(r(s["cases"]))["models"]["pred_tabicl"]
    assert m["stored"] and "stored" in m["name"]
    assert "pred_tabicl" not in S.add_stored(r(s["cases"] + 1))["models"]


def test_correction_finds_a_planted_effect():
    """Made-up sales with a known deal: +100 in a deal week, -10 for each deal week in the 5 before, -40 and -5 on the sister."""
    g, nC, nW = np.random.default_rng(3), 15, 160
    E = [np.repeat((g.random(nW) < .45).astype(float)[None], nC, 0) for _ in range(3)]
    c, k, w = [x.ravel() for x in np.meshgrid(range(nC), range(3), range(nW), indexing="ij")]
    past = [dc.past_weeks(e, 5) for e in E]
    own = lambda z: np.choose(k, [z[0][c, w], z[1][c, w], np.zeros(len(c))])
    five = lambda z: np.where(k == 2, z[0][c, w] + z[1][c, w], 0)
    net = 300 + 20 * c + 100 * own(E) - 10 * own(past) - 40 * five(E) - 5 * five(past) + g.normal(0, 5, len(c))
    t = dc.Table(pd.DataFrame(dict(c=c, k=k, w=w, net=net, off=own(E) == 0)), nC, nW, E)
    every = np.ones(len(c), bool)
    got = dc.estimate(t, "rule", every, every, n=50, shifts=False)
    true = {"during": 100 * own(E).sum(), "after": -10 * own(past).sum(), "sister_brands": (-40 * five(E) - 5 * five(past)).sum()}
    for p, v in true.items():
        assert abs(got[p]["value"] - v) < .05 * abs(v), p
    assert dc.as_is(t, "rule", every)["during"] < .75 * true["during"]     # without the correction the gain is far too small


@needs_data
def test_deal_check_reproduces(panel):
    d = json.loads((RESULTS / "deal_check.json").read_text())
    for m in d["methods"].values():
        for r in (m["all_years_effect_on_last_year_days"], m["last_12_months_alone"]):
            assert abs(r["during"]["value"] + r["after"]["value"] + r["sister_brands"]["value"] - r["total"]["value"]) <= 2
            assert all(r[p]["low"] <= r[p]["value"] <= r[p]["high"] for p in dc.PARTS)
    want = (panel.market == dc.MARKET) & ~panel.key_account & panel["product"].isin(dc.PRODUCTS)
    f = make_features(panel[want])
    t, weeks, r = dc.build(DATA)
    same = t.use["rule"]
    np.testing.assert_allclose(t.base["rule"][same], f.mean_13w.reindex(r.index).values[same], atol=1e-6)      # the rule is the scored one
    year = (weeks[t.r.w] >= dc.YEAR[0]) & (weeks[t.r.w] <= dc.YEAR[1])
    for m in dc.METHODS:
        now = dc.estimate(t, m, np.ones(len(t.r), bool), year, n=20, shifts=False)
        for p in dc.PARTS:
            old = d["methods"][m]["all_years_effect_on_last_year_days"][p]["value"]
            assert abs(now[p]["value"] - old) <= (1 if m == "rule" else 3000), (m, p)


def test_no_ids_in_results():
    text = "".join(p.read_text(encoding="utf-8") for p in RESULTS.rglob("*") if p.is_file())
    text += (ROOT / "src/model/tabicl_stored.json").read_text()
    assert not re.search(r"CUST\d+|INV\w*\d{4,}", text)
    if DATA.is_dir() and list(DATA.rglob("sales_rows.csv")):
        s = pd.read_csv(al.find(DATA, "sales_rows"), usecols=["CodeClient", "NUMERO_FACTURE"], dtype=str)
        ids = {x.strip() for c in s for x in s[c].dropna().unique()}
        assert not ids & set(re.findall(r"[\w/-]+", text))
    assert not list(RESULTS.glob("*.csv"))
