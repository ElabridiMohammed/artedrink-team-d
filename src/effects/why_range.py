"""Stop 8 of the "why" review: how wide are the ranges, computed three ways and at three levels? Rule in docs/decisions.md, 19 Dec (stop 8).

    python -W ignore -m src.effects.why_range ../ArteDrink_Data

(a) whole customers resampled; (b) published: the wider of (a) and the spread of fake calendars; (c) customers and quarters resampled.
"""
import json, sys
import numpy as np
from .common import OUT, load
from .nir import DAYS, System, draws, REF_STILL

FIVE = ["BRZ_500", "MNT_500"]
LEVELS = {"80%": (10, 90, 1.2816), "90%": (5, 95, 1.6449), "95%": (2.5, 97.5, 1.96)}
NAMES = ["deal_days_only", "plus_weeks_after", "plus_sel_va_2l", "move_half_the_days"]


def main(folder, n=2000, shifts=400, seed=53):
    L, _ = load(folder)
    S = System(L)
    rng = np.random.default_rng(seed)
    own = [FIVE, ["SLV_200"], REF_STILL]
    ix = [S.deals.index(k) for k in FIVE]

    def parts(e):
        e = e[:, ix].sum(1)
        during, after, sis = e[:, 0, 0], e[:, 1, 0], e[:, :, 1].sum(1)
        tot = during + after + sis
        return np.stack([during, during + after, tot, -tot / 2], 1)

    F = S.fit(own)
    nC, nQ = F["S"].shape[:2]
    point = parts(S.effects(F))[0]
    wc = draws(nC, n, rng)
    a = parts(S.effects(F, wc))
    c = parts(S.effects(F, wc, draws(nQ, n, rng)))
    fake = np.array([parts(S.effects(S.fit(own, shift=int(s))))[0] for s in rng.integers(60, len(DAYS) - 60, shifts)])
    sd = fake.std(0)
    res = {"point": dict(zip(NAMES, point.tolist())), "fake_calendars_as_large": dict(zip(NAMES, np.mean(np.abs(fake) >= np.abs(point), 0).tolist())), "ranges": {}}
    for lv, (lo, hi, z) in LEVELS.items():
        ca, cc = np.percentile(a, [lo, hi], 0), np.percentile(c, [lo, hi], 0)
        res["ranges"][lv] = {nm: {"customers": [ca[0, i], ca[1, i]], "published_method": [min(ca[0, i], point[i] - z * sd[i]), max(ca[1, i], point[i] + z * sd[i])],
                                  "customers_and_quarters": [cc[0, i], cc[1, i]]} for i, nm in enumerate(NAMES)}
    (OUT / "why_range.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(sys.argv[1])
    print({k: round(v) for k, v in r["point"].items()}, "fake calendars as large:", {k: round(v, 3) for k, v in r["fake_calendars_as_large"].items()})
    for lv, x in r["ranges"].items():
        for nm, w in x.items():
            print(lv, f"{nm:20s}", " | ".join(f"{k} [{v[0]:,.0f}, {v[1]:,.0f}]" for k, v in w.items()))
