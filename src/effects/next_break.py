"""The second step of the rule "no deal without a break": the wholesalers' Sel Va 1.5L, 50cl and 33cl deals. Arithmetic, not an estimate of effect.

    python -m src.effects.next_break ../ArteDrink_Data
On discounted orders, without the discount each bottle brings more. Break-even = fall in volume that leaves net sales unchanged = discount / list value.
"""
import json, sys
from .common import KEY, OUT, load


def main(folder):
    L, _ = load(folder)
    m = L[L.year & (L.market == "INDIRECT_MOH") & (L.CodeClient != KEY) & L["product"].isin(["SLV_150", "SLV_50", "SLV_33"])]
    d = m[m.discounted]
    r = {"scope": "Mohammedia wholesalers, 23 customers, largest account apart, last 12 months", "net_sales": float(m.net.sum()), "discounts": float(m.REMISE.sum()),
         "share_of_list_value_bought_on_the_deal": float(d.list.sum() / m.list.sum()), "break_even_volume_fall": float(d.REMISE.sum() / d.list.sum())}
    (OUT / "next_break.json").write_text(json.dumps(r, indent=1)); return r


if __name__ == "__main__":
    print(main(sys.argv[1]))
