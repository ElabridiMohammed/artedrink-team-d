"""What our main results become with other after-windows and levels.   python -W ignore -m src.effects.choices_impact ../ArteDrink_Data"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from .common import OUT, load
from .nir import DAYS, System, estimate
FIVE = ["BRZ_500", "MNT_500"]; REF = ["PRL_100", "PRL_50", "PRL_33", "PRL_25"]


def one(L, after, level):
    S = System(L, after=after)
    if level == "customer only": S.q = np.zeros(len(DAYS), int)
    if level == "customer x 60 days": S.q = np.arange(len(DAYS)) // 60
    e = estimate(S, FIVE, ["SLV_200"], REF, n=2000, shifts=400, two_way=False); P = {}
    for k in ("during", "after", "sister_brands", "total"):
        h = 1.645 * e["placebo"][k]["sd"]; x = e[k]; P[k] = [x["value"], min(x["low"], x["value"] - h), max(x["high"], x["value"] + h)]
    # weeks with no 5L deal, and none in the days before: median customer view, as in the 51-week strip
    on = (np.mean([np.maximum(S.live[FIVE[0]], S.live[FIVE[1]])[i] for i in range(len(S.cust))], axis=0) >= .5).astype(int); ok = pd.Series(on).rolling(after + 1, min_periods=1).max().values == 0
    wk = pd.Series(ok, index=DAYS).groupby(pd.Grouper(freq="W")).agg(["mean", "size"]); wk = wk[wk["size"] == 7]["mean"]; c = S.live[FIVE[0]].astype(bool) | S.live[FIVE[1]].astype(bool); cum = pd.DataFrame(c.T).rolling(after + 1, min_periods=1).max().values.T == 0
    return {"after_days": after, "level": level, **P, "half_the_days": [-P["total"][0] / 2, -P["total"][2] / 2, -P["total"][1] / 2], "normal_weeks_last_year": int((wk["2017-03-05":] == 1).sum()), "normal_weeks_all_years": int((wk == 1).sum()), "weeks_all_years": len(wk), "normal_customer_days_last_year": float(cum[S.year].mean())}


def main(folder):
    L, _ = load(folder); todo = [(35, "customer x quarter"), (14, "customer x quarter"), (21, "customer x quarter"), (35, "customer only"), (14, "customer only"), (14, "customer x 60 days")]
    with ThreadPoolExecutor(3) as p: r = list(p.map(lambda a: one(L, *a), todo))
    (OUT / "choices_impact.json").write_text(json.dumps(r, indent=1)); return r


if __name__ == "__main__":
    for x in main(sys.argv[1]): print(x["after_days"], x["level"], *[f"{k} {[round(v/1000,1) for v in x[k]]}" for k in ("during", "after", "sister_brands", "total", "half_the_days")], "normal weeks", x["normal_weeks_last_year"], x["normal_weeks_all_years"], "of", x["weeks_all_years"], round(100 * x["normal_customer_days_last_year"], 1), "% of days")
