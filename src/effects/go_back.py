"""When to go back to the old calendar: how much do 18-week sales of Bryza 5L, Monta 5L and Sel Va 2L move from one year to the next by themselves?

    python -m src.effects.go_back ../ArteDrink_Data
The limit is set just outside what happened without any change of plan. Windows overlap, so this is a guide, not a test.
"""
import json, sys
import pandas as pd
from .common import KEY, OUT, load

WEEKS, LIMIT = 18, 15      # two cycles of nine weeks; limit in %


def main(folder):
    L, _ = load(folder)
    m = L[(L.market == "INDIRECT_MOH") & (L.CodeClient != KEY) & L["product"].isin(["BRZ_500", "MNT_500", "SLV_200"]) & (L.date <= "2018-02-25")]
    a = m.groupby(pd.Grouper(key="date", freq="W")).net.sum().rolling(WEEKS).sum().dropna()
    x = (100 * (a / a.shift(52) - 1)).dropna()
    bad = json.loads((OUT / "lead.json").read_text(encoding="utf-8"))["move"]["if_we_are_wrong"]["nothing_comes_back"]["value"]
    year = float(m[m.year].net.sum())
    r = {"three_products_sales_last_year": year, "bad_case_share_of_three_products": bad / year, "weeks": WEEKS, "limit": LIMIT, "windows": len(x), "low_5_percent": float(x.quantile(.05)), "median": float(x.median()), "share_of_windows_beyond_limit": float((x < -LIMIT).mean()),
         "scope": "Mohammedia wholesalers, 23 customers, against the same weeks a year before, 2015 to 2018. Windows overlap."}
    (OUT / "go_back.json").write_text(json.dumps(r, indent=1)); return r


if __name__ == "__main__":
    print(main(sys.argv[1]))
