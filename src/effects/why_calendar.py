"""Check of the "nothing comes back" cost for the real calendar (both 5L deals together, 2 weeks on, 7 off). Rule in docs/decisions.md, 20 Dec.

    python -W ignore -m src.effects.why_calendar ../ArteDrink_Data

Same code as lead.calendar, but also keeps only the deal-day terms on 5L sales: the deal-day gain lost if nothing comes back.
"""
import json, sys
import numpy as np
from .common import OUT, load, rng90
from .nir import DAYS, System, draws
from .lead import ON, OFF, FIVE, OUTCOMES, coefs


def main(folder, n=2000, shifts=150, seed=62):
    L, _ = load(folder)
    s = System(L)
    rng = np.random.default_rng(seed)
    one, W = np.ones((1, len(s.cust))), draws(len(s.cust), n, rng)
    t = np.arange(len(DAYS))
    plans = [{**s.live, **{k: np.broadcast_to((((t + o) % (ON + OFF)) < ON).astype(float), s.live[k].shape) for k in FIVE}} for o in range(0, ON + OFF, 7)]
    j = [3 * s.deals.index(k) + i for k in FIVE for i in range(3)]
    j0 = [3 * s.deals.index(k) for k in FIVE]

    def change(F, E1, B, w, terms, outs):
        return np.einsum("bk,bko->b", w @ (E1 - F["E"])[:, terms], B[:, terms][:, :, outs])

    X1 = np.mean([np.einsum("it,itk->ik", s.year.astype(float), s.design(live=p)[..., :3 * len(s.deals)]) for p in plans], 0)
    F = s.fit(OUTCOMES)
    B1, BW = coefs(s, F), coefs(s, F, W)
    cases = {"total_all_parts": (j, [0, 1, 2]), "deal_days_only_5l": (j0, [0, 1])}
    v = {k: change(F, X1, B1, one, *c)[0] for k, c in cases.items()}
    b = {k: change(F, X1, BW, W, *c) for k, c in cases.items()}
    fk = {k: [] for k in cases}
    for sh in rng.integers(60, len(DAYS) - 60, shifts):
        G = s.fit(OUTCOMES, shift=int(sh))
        BG = coefs(s, G)
        for k, c in cases.items():
            fk[k].append(change(G, X1, BG, one, *c)[0])
    out = {}
    for k in cases:
        r, h = rng90(v[k], b[k]), 1.645 * np.std(fk[k])
        out[k] = {"value": float(r["value"]), "low": float(min(r["low"], v[k] - h)), "high": float(max(r["high"], v[k] + h))}
    share = lambda live: float((s.year * (live > .5)).sum() / s.year.sum())
    out["share_of_days"] = {"last_year": {k: share(s.live[k]) for k in FIVE}, "real_calendar": ON / (ON + OFF)}
    out["note"] = "deal_days_only_5l = the deal-day gain lost under the real calendar, if nothing comes back. total_all_parts should match lead.json example_calendar each_day_counts."
    (OUT / "why_calendar.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../ArteDrink_Data")
