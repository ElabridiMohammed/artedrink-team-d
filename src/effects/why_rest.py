"""Where the discount money that does NOT go to offers that never stop goes.   python -W ignore -m src.effects.why_rest ../ArteDrink_Data
For the question "22% stops and starts: why did you measure only 3%?". Same offers and same judging as never_stops.py. Grouped results only, no customer id."""
import json, sys
from .common import OUT
from .never_stops import build


def main(folder):
    T = build(folder, .25); rest = T[(T.on < .8) | T.on.isna()]
    g = rest.groupby(["market", "offer"]).agg(mad=("mad", "sum"), customers=("mad", "size"), on=("on", "mean")).sort_values("mad", ascending=False)
    out = {"total": float(T.mad.sum()), "never_stops": float(T.mad[T.on >= .8].sum()), "stop_and_start": float(T.mad[T.on < .8].sum()), "cannot_judge": float(T.mad[T.on.isna()].sum()),
           "offers_in_rest": int(len(g)), "offers_over_2000_mad": int((g.mad > 2000).sum()), "money_in_offers_under_2000_mad": float(g.mad[g.mad <= 2000].sum()),
           "biggest": [{"market": i[0], "offer": i[1], "mad": float(r.mad), "customers": int(r.customers), "share_of_days_on": None if r.on != r.on else float(r.on)} for i, r in g.head(15).iterrows()]}
    (OUT / "why_rest.json").write_text(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    r = main(sys.argv[1]); print({k: v for k, v in r.items() if k != "biggest"})
