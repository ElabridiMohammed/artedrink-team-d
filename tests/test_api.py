"""Checks on the answers of the server. Run from this folder:  python -m pytest tests/test_api.py -q

Starts the real server on a free port of this computer, asks every address, and compares with the agreed format.
"""
import json
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import package  # noqa: E402
import run  # noqa: E402
from src.api import server as srv  # noqa: E402
from src.api.contract import SHAPES  # noqa: E402

DEALS = [d["id"] for d in json.loads((ROOT / "results/effects/deals.json").read_text(encoding="utf-8"))]
STORED = {k: {p.stem for p in (ROOT / "results/effects" / k).glob("*.json")} for k in ("timeline", "bar")}


def serve(app):
    sock, port = run.free_port(8700)
    s = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    threading.Thread(target=s.run, kwargs={"sockets": [sock]}, daemon=True).start()
    while not s.started:
        time.sleep(.02)
    return s, f"http://127.0.0.1:{port}"


@pytest.fixture(scope="module")
def base():
    s, url = serve(srv.create_app())
    yield url
    s.should_exit = True


def get(url, **headers):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=10)
    except urllib.error.HTTPError as e:
        r = e
    with r:
        return r.status, r.headers.get("content-type", ""), r.read().decode("utf-8")


def answer(url, status=200):
    code, kind, body = get(url)
    assert code == status and kind.startswith("application/json"), (url, code, kind)
    return json.loads(body)


PATHS = ["meta", "deals", "trust"] + [f"{k}/{i}" for k in STORED for i in sorted(STORED[k])]


@pytest.mark.parametrize("path", PATHS)
def test_answer_fits_the_contract(base, path):
    """Every field present, none added, right types, and low <= value <= high in every range (see contract.py)."""
    SHAPES[path.split("/")[0]].validate_python(answer(f"{base}/api/{path}"))


def test_ids_agree(base):
    m, deals = answer(f"{base}/api/meta"), answer(f"{base}/api/deals")
    ids = [d["id"] for d in deals]
    assert m["sample"] is False
    assert m["lead_deal_id"] in ids and len(ids) == len(set(ids))
    known = {k: {o["id"] for o in m[k]} for k in ("segments", "brands", "promo_types")}
    for d in deals:
        assert d["segment"] in known["segments"] and d["promo_type"] in known["promo_types"] and set(d["brands"]) <= known["brands"]
    for k in STORED:
        assert STORED[k] <= set(ids)
        for i in STORED[k]:
            assert answer(f"{base}/api/{k}/{i}")["deal_id"] == i


def test_lead_is_one_deal_with_views_and_plans(base):
    m, deals = answer(f"{base}/api/meta"), {d["id"]: d for d in answer(f"{base}/api/deals")}
    assert m["lead_deal_id"] == "wholesale-5l" and not {"wholesale-bryza-5l", "wholesale-monta-5l"} & set(deals)
    d, t = deals["wholesale-5l"], answer(f"{base}/api/timeline/wholesale-5l")
    assert set(d["brands"]) == {"bryza", "monta"} and d["nir"] == t["total"] and d["action"].startswith("Cut ")
    views, plans = {v["id"]: v for v in t["views"]}, {p["id"]: p for p in t["plans"]}
    assert list(views) == ["days", "after", "sister"] and list(plans) == ["today", "half", "stop"]
    same = lambda x, y: all(abs(x[k] - y[k]) <= 1 for k in ("value", "low", "high"))
    assert same(views["days"], t["during"]) and same(views["sister"], t["total"])
    for v in views.values():                                    # the advice follows the fixed rule
        assert v["advice"] == ("Keep the days" if v["low"] > 0 else "Cut the days" if v["high"] < 0 else "Cannot tell")
    assert plans["today"]["value"] == 0 and plans["today"]["deal_days_share"] == d["deal_days_share"]
    assert abs(plans["half"]["deal_days_share"] * 2 - d["deal_days_share"]) < .001 and abs(plans["half"]["value"] * 2 - plans["stop"]["value"]) <= 1
    assert same(plans["stop"], {"value": -t["total"]["value"], "low": -t["total"]["high"], "high": -t["total"]["low"]})


def test_timeline_without_views_and_plans_still_fits(base):
    t = answer(f"{base}/api/timeline/wholesale-perlis-1l")
    assert "views" not in t and "plans" not in t
    SHAPES["timeline"].validate_python(t)


def test_numbers_match_the_screens(base):
    n = json.loads((ROOT / "results/numbers.json").read_text(encoding="utf-8"))
    t = answer(f"{base}/api/timeline/wholesale-5l")
    for i, v in zip(("count_deal_days", "count_weeks_after", "count_sister"), t["views"]):
        assert n["numbers"][i]["value"] == v["value"]
    assert n["words"]["lead_action"]["value"] == answer(f"{base}/api/trust")["test1"]["recommendation"]


def test_missing_gives_404_as_json(base):
    assert set(DEALS) - STORED["timeline"] and set(DEALS) - STORED["bar"]
    for k in STORED:
        for i in sorted(set(DEALS) - STORED[k]) + ["nope", "..%2Fmeta", "%2e%2e%2fdeals", "..%5Cmeta", "deals.json", "%00", "*"]:
            assert "detail" in answer(f"{base}/api/{k}/{i}", 404)
    answer(f"{base}/api/nothing", 404)
    answer(f"{base}/api/timeline/../../../run.py", 404)


def test_no_customer_or_invoice_id_in_any_answer(base):
    for p in PATHS:
        body = get(f"{base}/api/{p}")[2]
        assert not package.IDS.search(body.encode()), p
        assert not re.search(r"CUST\d", body), p


def test_other_host_names_are_refused(base):
    assert get(f"{base}/api/meta", Host="example.com")[0] == 400


def test_page_with_and_without_the_interface(tmp_path):
    s, url = serve(srv.create_app(tmp_path))
    code, kind, body = get(url + "/")
    assert code == 200 and "html" in kind and "not built yet" in body
    s.should_exit = True
    (tmp_path / "index.html").write_text("<p>screens</p>")
    (tmp_path / "a.js").write_text("1")
    s, url = serve(srv.create_app(tmp_path))
    assert "screens" in get(url + "/")[2]
    assert "javascript" in get(url + "/a.js")[1]
    answer(url + "/api/meta")
    answer(url + "/api/nothing", 404)
    s.should_exit = True


def test_test2_before_and_after_the_model_run(tmp_path, monkeypatch):
    rule = {"name": "Rule", "error": 1.2, "error_90": [1.1, 1.3], "bias": -.02}
    model = {"name": "Model", "error": 1.1, "error_90": [1.0, 1.2], "bias": -.01, "error_minus_rule_90": [-.2, .01]}
    monkeypatch.setattr(srv, "RESULTS", tmp_path)
    assert srv.test2()["cases"] == 0 and "Not run yet" in srv.test2()["sentence"]
    (tmp_path / "model").mkdir()
    for win, word in [("pred_rule", "rule wins"), ("pred_boosting", "cannot tell"), (None, "choose none")]:
        (tmp_path / "model/scores.json").write_text(json.dumps({"cases": 10, "winner": win, "models": {"pred_rule": rule, "pred_boosting": model}}))
        t = srv.test2()
        assert word in t["sentence"] and sum(c["chosen"] for c in t["contenders"]) == (win is not None)
        SHAPES["trust"].validate_python({"test1": srv_test1(), "test2": t, "checks": [], "gaps": [], "change_our_mind": []})


def srv_test1():
    r = {"value": 1, "low": 0, "high": 2}
    return dict(recommendation="", alternative="", assumption="", comparisons=[dict(label="", nir=r, decision="")], outcome="uncertain", sentence="")


def test_data_check_speaks_plainly(tmp_path):
    assert "does not exist" in run.check_data(tmp_path / "no")[1][0]
    assert len(run.check_data(tmp_path)[1]) == 5
    (tmp_path / "csv").mkdir()
    for n, c in run.NEED.items():
        (tmp_path / "csv" / f"{n}.csv").write_text(",".join(c) + "\n")
    assert run.check_data(tmp_path)[1] == []                    # files in a subfolder are fine
    (tmp_path / "csv/calendar_events.csv").write_text("date\n")
    assert run.check_data(tmp_path)[1] == ["calendar_events.csv has no column event"]


def test_rebuild_on_empty_files_keeps_the_stored_results(tmp_path):
    (tmp_path / "sales_rows.csv").write_text(",".join(run.NEED["sales_rows"]) + "\n")
    before = (run.EFFECTS / "deals.json").read_bytes()
    assert run.rebuild(tmp_path, {"sales_rows": tmp_path / "sales_rows.csv"}) is False
    assert (run.EFFECTS / "deals.json").read_bytes() == before


def test_taken_port_moves_to_the_next():
    a, p = run.free_port(8800)
    b, q = run.free_port(p)
    a.close(), b.close()
    assert q > p


def test_package_refuses_ids(tmp_path):
    (tmp_path / "results").mkdir()
    shutil.copy(ROOT / "run.py", tmp_path)
    out = tmp_path / "submission/platform.zip"
    assert package.build(tmp_path, out) and out.exists()
    out.unlink()
    for text in ("CUST" + "000001", "S01" + "-00124", "DL" + "012345678"):
        (tmp_path / "results/x.json").write_text(text)
        assert not package.build(tmp_path, out) and not out.exists()


def test_package_as_it_stands_has_no_id():
    files, _ = package.collect(ROOT)
    assert package.find_ids(files) == []
    assert not [f for f in files if f.endswith(".csv") or f.startswith(("work/", "docs/", ".venv/")) or "node_modules" in f]


def test_one_recommendation_everywhere():
    import json
    from pathlib import Path
    r = Path(__file__).resolve().parents[1] / "results"
    read = lambda p: json.loads((r / p).read_text(encoding="utf-8"))
    said = {read("lead.json")["deal_text"]["action"], read("numbers.json")["words"]["lead_action"]["value"], read("effects/test1.json")["test1_5l_half_days"]["recommendation"],
            next(d["action"] for d in read("effects/deals.json") if d["id"] == "wholesale-5l")}
    assert len(said) == 1, said
