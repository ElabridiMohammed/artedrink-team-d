"""Stop 9 of the "why" review: how big a fall can the go-back brake see? Rule in docs/decisions.md, 19 Dec (stop 9).

    python -W ignore -m src.effects.why_rules ../ArteDrink_Data

Noise = past year-on-year changes of 18-week sales of the three products (same windows as go_back.py). A true fall d is laid
on each past window: (1 + x)(1 - d) - 1. Windows overlap, so this is a guide, not a test.
"""
import json, sys
import numpy as np, pandas as pd
from .common import KEY, OUT, load

FALLS = [0, 6.3, 10, 15, 20, 25]
LIMITS = [5, 10, 13.5, 15, 20]


def main(folder):
    L, _ = load(folder)
    m = L[(L.market == "INDIRECT_MOH") & (L.CodeClient != KEY) & L["product"].isin(["BRZ_500", "MNT_500", "SLV_200"]) & (L.date <= "2018-02-25")]
    a = m.groupby(pd.Grouper(key="date", freq="W")).net.sum().rolling(18).sum().dropna()
    x = (a / a.shift(52) - 1).dropna().values
    rings = {f"limit {lim}%": {f"true fall {d}%": float(np.mean(((1 + x) * (1 - d / 100) - 1) < -lim / 100)) for d in FALLS} for lim in LIMITS}
    res = {"windows": int(len(x)), "share_that_rings": rings,
           "normal_weeks_per_year_new_calendar": {"dip of 35 days": round(365 / 63 * (49 - 35) / 7, 1), "dip of 14 days": round(365 / 63 * (49 - 14) / 7, 1), "last year": 0}}
    (OUT / "why_rules.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    print(r["windows"], "windows;", r["normal_weeks_per_year_new_calendar"])
    for lim, v in r["share_that_rings"].items():
        print(f"{lim:12s}", " ".join(f"{k.split()[-1]:>6s}:{100*s:5.0f}%" for k, s in v.items()))
