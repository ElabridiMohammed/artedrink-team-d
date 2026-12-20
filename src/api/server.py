"""Serves the stored results in the agreed format (ui/src/contract.ts), and the prebuilt interface. Reads no customer data."""
import json
import mimetypes
from pathlib import Path

mimetypes.add_type("text/javascript", ".js")                   # some Windows setups call it plain text, and browsers refuse it
ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
EFFECTS = RESULTS / "effects"
DIST = ROOT / "ui" / "dist"
QUESTION = "Can a model predict a week with no deal better than a simple 13-week average?"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---- the answers
def lead():
    """results/lead.json holds everything that depends on the lead. Change the lead there, nowhere else."""
    return load(RESULTS / "lead.json")


def meta():
    return {**load(EFFECTS / "meta.json"), "sample": False, "lead_deal_id": lead()["lead_deal_id"]}


def deals():
    c, out = lead(), load(EFFECTS / "deals.json")
    for d in out:
        if d["id"] == c["lead_deal_id"]:
            d.update({k: v for k, v in c.get("deal_text", {}).items() if k in ("action", "why", "overturn")})
            d["why"] = " ".join(x for x in (d["why"], c.get("why_note")) if x)
    return out


def detail(kind, deal_id):
    """The id is looked up in the list of stored files. It never becomes part of a path."""
    known = {p.stem: p for p in (EFFECTS / kind).glob("*.json")}
    if deal_id not in known:
        from fastapi import HTTPException
        raise HTTPException(404, "There is no such deal, or nothing was measured for it.")
    return load(known[deal_id])


def test1():
    c = load(EFFECTS / "test1.json")
    if (EFFECTS / "always_on.json").exists():
        c = {**{k: v for k, v in load(EFFECTS / "always_on.json").items() if k.startswith("test1_")}, **c}
    t = c[lead()["test1"]]
    out = {k: t[k] for k in ("recommendation", "alternative", "assumption", "comparisons", "outcome", "sentence")}
    if t.get("caution"):                                        # the analyst's warning must not get lost
        out["sentence"] += " " + t["caution"]
    return out


def test2():
    p = RESULTS / "model" / "scores.json"
    if not p.exists():
        return {"question": QUESTION, "cases": 0, "contenders": [],
                "sentence": "Not run yet. The final comparison of the simple rule and the models has no stored result, so we claim nothing here."}
    s = load(p)
    m, win = s["models"], s.get("winner")
    contenders = [{"name": v["name"], "kind": "rule" if k == "pred_rule" else "model", "bias": v["bias"], "chosen": k == win,
                   "error": {"value": v["error"], "low": v["error_90"][0], "high": v["error_90"][1]}} for k, v in m.items()]
    if win is None:
        line = "Every contender guesses more than 5% too high or too low in total, so we choose none."
    elif win == "pred_rule":
        line = "The simple rule wins: no model is closer without guessing more than 5% too high or too low in total."
    elif m[win]["error_minus_rule_90"][1] < 0:
        line = (f"{m[win]['name']} is closer than the simple rule: wrong by {m[win]['error']:.1%} on average against {m['pred_rule']['error']:.1%}. "
                "The range of the gap stays on its side.")
    else:
        line = f"{m[win]['name']} is a little closer than the simple rule, but the range of the gap includes zero: we cannot tell them apart."
    return {"question": QUESTION, "cases": s["cases"], "contenders": contenders, "sentence": line}


def trust():
    d, n = load(EFFECTS / "deals.json"), load(EFFECTS / "effects_numbers.json")["numbers"]
    fill = {"hidden_share": n["hidden_share"]["value"], "deals": len(d), "with_nir": sum(x["nir"] is not None for x in d)}
    t = load(Path(__file__).with_name("trust_text.json"))
    return {"test1": test1(), "test2": test2(), "checks": [{k: v.format(**fill) for k, v in c.items()} for c in t["checks"]],
            "gaps": [g.format(**fill) for g in t["gaps"]], "change_our_mind": lead()["change_our_mind"]}


def problems():
    """Plain list of what does not fit the agreed format. Empty when all is well. run.py prints it at launch."""
    from .contract import SHAPES
    out = []

    def look(name, shape, build):
        try:
            answer = build()
            SHAPES[shape].validate_python(answer)
            return answer
        except Exception as e:                                  # a broken file must be reported, not stop the launch
            out.append(f"{name}: {type(e).__name__}: {str(e)[:300]}")

    look("trust", "trust", trust)
    m, d = look("meta", "meta", meta), look("deals", "deals", deals)
    for kind in ("timeline", "bar"):
        for p in sorted((EFFECTS / kind).glob("*.json")):
            look(f"{kind}/{p.stem}", kind, lambda: detail(kind, p.stem))
    if m and d and m["lead_deal_id"] not in {x["id"] for x in d}:
        out.append(f"lead.json names '{m['lead_deal_id']}', which is not in the list of deals")
    return out


# ---- the web server
NO_UI = """<!doctype html><html lang="en"><meta charset="utf-8"><title>ArteDrink promotions</title>
<body style="font:16px/1.5 system-ui;max-width:40rem;margin:4rem auto;padding:0 1rem">
<h1>The interface is not built yet</h1><p>The server works and the stored results are ready. The screens are missing: the folder <code>ui/dist</code> does not exist.</p>
<p>Put the prebuilt interface there and start again. Until then, the results can be read here:</p>
<ul><li><a href="./api/meta">meta</a></li><li><a href="./api/deals">deals</a></li><li><a href="./api/trust">trust</a></li></ul></body></html>"""


def create_app(dist=DIST):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])   # other names pointed at this machine are refused

    @app.middleware("http")
    async def fresh(request, call_next):
        r = await call_next(request)
        r.headers["Cache-Control"] = "no-cache"                 # a rebuild shows up on the next reload
        return r

    @app.exception_handler(Exception)
    async def broken(request, exc):
        return JSONResponse({"detail": f"A stored result could not be read ({type(exc).__name__}). See the terminal."}, 500)

    app.get("/api/meta")(lambda: meta())
    app.get("/api/deals")(lambda: deals())
    app.get("/api/trust")(lambda: trust())

    @app.get("/api/timeline/{deal_id}")
    def _timeline(deal_id: str):
        return detail("timeline", deal_id)

    @app.get("/api/bar/{deal_id}")
    def _bar(deal_id: str):
        return detail("bar", deal_id)

    @app.get("/api/{rest:path}")
    def _unknown(rest: str):
        from fastapi import HTTPException
        raise HTTPException(404, "There is no such address.")

    if (Path(dist) / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True))
    else:
        app.get("/", response_class=HTMLResponse)(lambda: NO_UI)
    return app
