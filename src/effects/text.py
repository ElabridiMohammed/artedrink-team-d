"""The words shown next to each deal: kind, verdict, evidence, action, why, what would overturn it, why there is no NIR."""

from .lead import ACTION


def words(nir, extra, by_deal, basket_paid, bar):
    always = "The deal ran almost every day, so there are no deal-free days to compare with."
    pause = "Keep it for now. Plan one break, so its effect can be measured."
    silent = "Sales hold during the break: the deal then adds nothing."
    t = {}
    t["direct-basket"] = ("unclear", "keep", "weak", "Keep it, and leave its minimum alone: a higher one saves little.",
                          f"These orders would fall back on the standing 9% deals. The basket costs {basket_paid:,.0f} MAD on paper, but only about {extra['value']:,.0f} more than those deals.",
                          "Accounts that lose the 13% do not take up the 9% deals.", always + " Its minimum moved five times, but the ranges are too wide.")
    for i, what in [("direct-selva-2l", "80% of orders on the deal are exactly 10 or 20 packs"), ("direct-selva-small", "64% of orders on the deal are exactly 11 or 22 packs"),
                    ("direct-monta-5l", "60% of orders on the deal are exactly 11 or 22 packs"), ("direct-bryza-5l", "48% of orders on the deal are exactly 11 or 22 packs"),
                    ("wholesale-selva-small", "43% of orders on the deal are 10, 11, 20 or 22 packs"), ("wholesale-monta-small", "28% of orders on the deal are exactly 10 or 20 packs")]:
        t[i] = ("unclear", "keep", "weak", pause, f"Customers order to the minimum: {what}. {by_deal[i]:,.0f} MAD a year goes to orders below {bar} packs.",
                silent, always)
    t["direct-monta-small"] = ("unclear", "modify", "weak", "Replace the overlapping tiers with one clear list of minimums.", "Several tiers overlap, from 7 to 80 packs, at 12.5% to 21%.", "Accounts on the high tiers turn out to buy clearly more in total.", always)
    for i in ("direct-vivra-33", "wholesale-vivra-33"):
        t[i] = ("unclear", "keep", "weak", pause, "It is a permanent 24% price cut with no condition.", silent, always)
    t["wholesale-range"] = ("unclear", "modify", "weak", "Run it again only if some accounts do not get it, to compare.", "It ran for a few short windows, and few orders used it.", "A repeat shows extra sales against the accounts without it.", "About a dozen orders used it: too few for a range.")
    m = lambda r: f"{round(r['value'], -2):+,.0f}"
    e = nir["rotation-5l"]["published"]
    t["wholesale-5l"] = ("unclear", "modify", "weak", ACTION,
                         f"They add {m(e['during'])} MAD while they run. Count the weeks after ({m(e['after'])}) and Sel Va 2L ({m(e['sister_brands'])}), and we cannot tell. Other drinks also sold less on those days, so the deal may not be the cause.",
                         "Total water sales drop in weeks without the deal.", None)
    e = nir["wholesale-perlis-1l"]["published"]
    t["wholesale-perlis-1l"] = ("unclear", "keep", "weak", "Keep the offer as it is. Do not add days yet.", f"It adds {m(e['during'])} MAD while it runs, then sales move by {m(e['after'])} in the next five weeks.",
                                "Extra days bring sales that do not come back as a dip.", None)
    t["key-account-50cl"] = ("unclear", "modify", "weak", "Settle it in the yearly contract, not as a promotion.", "One account gets 9% on every order since February 2017. It works as a price, not as a deal.",
                             "The account buys less without it.", "One account, always on: nothing to compare with.")
    return t
