"""Do the 5L products and Sel Va 2L move more than all other drinks on the same deal days? Rule fixed in docs/decisions.md, 14:36.

    python -m src.effects.versus_others ../ArteDrink_Data quarter|month [n draws] [n shifts]
Same daily model as nir.py. Reference = every other product of the same customers, scaled to the same yearly sales.
"""
import json, sys
import numpy as np, pandas as pd
from .common import load, rng90, OUT
from .nir import DAYS, System, draws

FIVE = ["BRZ_500", "MNT_500"]


def main(folder, level="quarter", n=1000, shifts=100):
    L, _ = load(folder); S = System(L)
    if level == "month": S.q = pd.PeriodIndex(DAYS, freq="M").factorize()[0]
    others = [p for p in L["product"].unique() if p not in FIVE + ["SLV_200"]]
    F = S.fit([FIVE, ["SLV_200"], others]); ix = [S.deals.index(k) for k in FIVE]; Y = F["Ybar"]
    names = ["own_during", "own_after", "selva2l", "total", "others_pct_during", "others_pct_after", "own_pct_during", "own_pct_after", "selva2l_pct_during", "selva2l_pct_after",
             "own_during_vs_others", "own_after_vs_others", "selva2l_vs_others", "total_vs_others"]
    def parts(e, y):
        e = e[:, ix].sum(1); d, a = e[:, 0], e[:, 1]; so, ss = y[:, 0] / y[:, 2], y[:, 1] / y[:, 2]
        own_d, own_a, sv = d[:, 0] - so * d[:, 2], a[:, 0] - so * a[:, 2], d[:, 1] + a[:, 1] - ss * (d[:, 2] + a[:, 2])
        pc = lambda v, k: v / y[:, k]
        return np.stack([d[:, 0], a[:, 0], d[:, 1] + a[:, 1], d[:, 0] + a[:, 0] + d[:, 1] + a[:, 1], pc(d[:, 2], 2), pc(a[:, 2], 2), pc(d[:, 0], 0), pc(a[:, 0], 0), pc(d[:, 1], 1), pc(a[:, 1], 1),
                         own_d, own_a, sv, own_d + own_a + sv], 1)
    pt = parts(S.effects(F), Y.sum(0)[None])[0]; rng = np.random.default_rng(19); w = draws(len(S.cust), n, rng); b = parts(S.effects(F, w), w @ Y)
    pl = np.array([parts(S.effects(S.fit([FIVE, ["SLV_200"], others], shift=int(s))), Y.sum(0)[None])[0] for s in rng.integers(60, len(DAYS) - 60, shifts)])
    out = {}
    for i, k in enumerate(names):
        r = rng90(pt[i], b[:, i]); h = 1.645 * pl[:, i].std()
        out[k] = {"value": float(pt[i]), "low": float(min(r["low"], pt[i] - h)), "high": float(max(r["high"], pt[i] + h)), "fake_dates_as_large": float(np.mean(np.abs(pl[:, i]) >= abs(pt[i])))}
    return {"level": level, "customers": len(S.cust), "yearly_sales": dict(zip(["own", "selva2l", "others"], map(float, Y.sum(0)))), "results": out}


if __name__ == "__main__":
    a = sys.argv; r = main(a[1], a[2], *map(int, a[3:]))
    (OUT / f"versus_others_{a[2]}.json").write_text(json.dumps(r, indent=1))
    print(a[2], {k: round(v) for k, v in r["yearly_sales"].items()})
    for k, v in r["results"].items():
        s = 100 if "pct" in k else 1; print(f"  {k:24s}{v['value']*s:10.1f} [{v['low']*s:9.1f}, {v['high']*s:9.1f}]  fake {v['fake_dates_as_large']:.2f}")
