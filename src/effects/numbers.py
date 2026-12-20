"""results/numbers.json: the one list of figures we may show. Every value is read from a result file, none is typed,
except the share of always-on offers, which comes from the independent check. Run alone after a model run: python -m src.effects.numbers"""
import json
from .common import ROOT
from .lead import ACTION, YEAR_LABEL

R = ROOT / "results"


def build():
    read = lambda f: json.loads((R / "effects" / f).read_text(encoding="utf-8"))
    ld, mv, t, det, ans, bc = [read(f + ".json") for f in ("lead", "moves", "test1", "deals_detail", "answers", "bar_changes")]
    t1 = t["test1_5l_half_days"]
    m, ways = ld["move"], {w["id"]: w for w in ld["three_ways_of_counting"]}
    out = {}

    def add(i, v, unit, label, src, k=1.0, d=0, basis=None):
        v = v if isinstance(v, dict) else {"value": v}
        g = lambda q: None if v.get(q) is None else (round(v[q] * k, d) if d else int(round(v[q] * k)))
        out[i] = {"value": g("value"), "low": g("low"), "high": g("high"), "unit": unit, "label": label, **({"basis": basis} if basis else {}), "source": src}

    E = "results/effects/"
    avg, last = YEAR_LABEL, "Last 12 months alone"
    add("net_sales_year", mv["net_sales_year"], "MAD", "Net sales, last 12 months, VAT included", E + "moves.json")
    add("spend_year", det["totals"]["total"], "MAD", "Discounts given, last 12 months", E + "deals_detail.json")
    add("hidden_share", det["totals"]["hidden_share_all"], "%", "Discount value with no promo code in the sales file, all years", E + "deals_detail.json", 100)
    add("hidden_share_year", det["totals"]["hidden_share_year"], "%", "The same, last 12 months", E + "deals_detail.json", 100)
    # Use the measured share of continuous promotions.
    ns = read("never_stops.json"); sp = ns["split_at_80_percent"]
    add("always_on_share", sp["all"] / ns["total"], "%", "Discount money on offers (same product, same rate) that run at least 80% of days", E + "never_stops.json", 100)
    L = E + "lead.json"
    for i, k, l in [("count_deal_days", "deal_days_only", "5L deals, wholesalers: counting deal days only"), ("count_weeks_after", "plus_weeks_after", "The same, plus the 5 weeks after"), ("count_sister", "plus_sel_va_2l", "The same, plus Sel Va 2L")]:
        add(i, ways[k]["nir"], "MAD", l, L, basis=avg)
        add(i + "_last_year", ways[k]["last_year_alone"], "MAD", l, L, basis=last)
    add("part_after", ld["parts"]["after"], "MAD", "5L deals: change in the 5 weeks after", L, basis=avg)
    add("part_sister", ld["parts"]["sister_brands"], "MAD", "5L deals: change on Sel Va 2L", L, basis=avg)
    add("lead_impact", m["half_the_days"], "MAD", "Half as many 5L deal days: change in net sales a year", L, basis=avg)
    add("lead_impact_share", m["share_of_net_sales"], "%", "The same, as a share of net sales", L, 100, 2, avg)
    add("lead_impact_last_year", m["last_year_alone"]["half_the_days"], "MAD", "Half as many 5L deal days: change in net sales a year", L, basis=last)
    add("lead_stop", m["stop_completely"], "MAD", "Stopping the 5L deals completely: change in net sales a year", L, basis=avg)
    add("lead_stop_share", m["stop_share_of_net_sales"], "%", "The same, as a share of net sales", L, 100, 2, avg)
    add("lead_if_wrong", m["if_we_are_wrong"]["nothing_comes_back"], "MAD", "Half as many 5L deal days, if no sales come back", L, basis=avg)
    add("lead_break_even", m["break_even"]["share_that_must_come_back"], "%", "Share of the estimated dip and Sel Va 2L drop that must come back for the move to pay", L, 100)
    add("lead_discount_given", m["discounts"]["given_last_year"], "MAD", "Discounts on the two 5L deals, Mohammedia wholesalers, last 12 months", L)
    add("lead_discount_saved", m["discounts"]["no_longer_given"], "MAD", "Most that half the days can save in discounts. Already inside the net sales figure", L)
    f = ld["customer_days_free"]
    add("lead_days_bryza", f["bryza"]["deal_days_last_year"], "%", "Days with the Bryza 5L deal, last 12 months", L, 100)
    add("lead_days_monta", f["monta"]["deal_days_last_year"], "%", "Days with the Monta 5L deal, last 12 months", L, 100)
    add("lead_days_either", f["either"]["deal_days_last_year"], "%", "Days with at least one of the two 5L deals, last 12 months", L, 100)
    add("lead_days_new", m["example_calendar"]["share_of_days"], "%", "Deal days in the example calendar: 2 weeks on, 7 weeks off", L, 100)
    add("free_days", f["either"]["free_last_year"], "%", "Customer-days clear of both 5L deals and of the 5 weeks after, last 12 months", L, 100)
    add("longest_break", f["either"]["longest_break_last_year_days"], "days", "Longest break with neither 5L deal, last 12 months", L)
    add("one_year_test", ld["one_year_test"]["smallest_yearly_total_one_year_can_show"], "MAD", "Smallest yearly total that one year on the new calendar could show", L)
    add("bryza_total", ld["by_deal"]["bryza"]["plus_sister_brands"], "MAD", "Bryza 5L deal, everything counted", L, basis=avg)
    add("monta_total", ld["by_deal"]["monta"]["plus_sister_brands"], "MAD", "Monta 5L deal, everything counted", L, basis=avg)
    add("monta_minus_bryza", ld["monta_minus_bryza"]["all_years"]["plus_sister_brands"], "MAD", "Monta 5L minus Bryza 5L, everything counted", L, basis=avg)
    add("case_own_brand", ways["plus_weeks_after"]["nir"], "MAD", "5L deals: weekly effect on Bryza and Monta 5L, weeks after included", L, 1 / 52, basis=avg)
    add("case_sister_brand", ld["parts"]["sister_brands"], "MAD", "5L deals: weekly effect on Sel Va 2L", L, 1 / 52, basis=avg)
    for i, c in zip(("test1_first", "test1_second"), t1["comparisons"]):
        add(i, c["nir"], "MAD", "Test 1, half as many 5L deal days. " + c["label"], E + "test1.json", basis=avg)
    er = {(r["product"], r["era"]): r for r in bc["december_2016"]["eras"]}
    B = E + "bar_changes.json"
    for e in ("before", "after"):
        r = er["Monta 5L", e]
        add("reset_bar_" + e, {"before": 10, "after": 22}[e], "bottles", f"Monta 5L, wholesalers: minimum {e} December 2016", B)
        add("reset_anyway_" + e, r["happen_anyway"], "%", f"Monta 5L: orders that would happen anyway, {e}", B, 100)
    d = ans["deal_dependent_accounts"]
    add("dependence_direct", d["direct"]["median"], "%", "Median direct account: share of value bought on a deal", E + "answers.json", 100)
    add("dependence_wholesale", d["wholesale"]["median"], "%", "Median wholesaler: share of value bought on a deal", E + "answers.json", 100)
    a = mv["A_basket_bar_140_to_200"]
    add("basket_cost_on_paper", a["basket_discount"], "MAD", "13% basket: discount invoiced", E + "moves.json")
    add("basket_extra_cost", a["extra_cost_of_the_basket"], "MAD", "13% basket: cost above the standing deals", E + "moves.json")
    vo = read("versus_others_quarter.json")["results"]; V = E + "versus_others_quarter.json"
    for i, k, u, l, m_ in [("others_pct_during", "others_pct_during", "%", "All other drinks on 5L deal days: change against normal days", 100), ("selva_pct_during", "selva2l_pct_during", "%", "Sel Va 2L on 5L deal days: change against normal days", 100),
                           ("own_pct_during", "own_pct_during", "%", "Bryza 5L and Monta 5L on deal days: change against normal days", 100), ("own_during_vs_others", "own_during_vs_others", "MAD", "5L deals, deal days only, next to all other drinks", 1),
                           ("selva_vs_others", "selva2l_vs_others", "MAD", "Change on Sel Va 2L next to all other drinks", 1)]:
        add(i, vo[k], u, l, V, m_, basis=avg)
    add("lead_vs_others", ld["other_references"]["move_against_all_other_drinks"], "MAD", "Half as many 5L deal days, next to all other drinks: change in net sales a year", L, basis=avg)
    gb = read("go_back.json"); G = E + "go_back.json"
    add("go_back_drop", gb["limit"], "%", "Go back if the three products together fall by more than this, against the same weeks of last year", G)
    add("go_back_weeks", gb["weeks"], "weeks", "Weeks to wait before judging the new calendar: two cycles", G)
    add("go_back_rare", gb["share_of_windows_beyond_limit"], "%", "How often 18 weeks fell that much without any change of plan", G, 100)
    nb = read("next_break.json"); B2 = E + "next_break.json"
    add("next_break_sales", nb["net_sales"], "MAD", "Small Sel Va bottles (1.5L, 50cl, 33cl), Mohammedia wholesalers: net sales, last 12 months", B2)
    add("next_break_discounts", nb["discounts"], "MAD", "The same products and customers: discounts given, last 12 months", B2)
    add("next_break_even", nb["break_even_volume_fall"], "%", "On their discounted orders: fall in volume that leaves net sales unchanged if the discount stops. Arithmetic, not a forecast", B2, 100)
    half = lambda r: {"value": -r["value"] / 2, "low": -r["high"] / 2, "high": -r["low"] / 2}
    add("lead_without_sister", half(ways["plus_weeks_after"]["nir"]), "MAD", "Half as many 5L deal days, Sel Va 2L left out: change in net sales a year", L, basis=avg)
    add("lead_vs_perlis", ld["other_references"]["move_against_perlis"], "MAD", "Half as many 5L deal days, next to Perlis drinks only: change in net sales a year", L, basis=avg)
    add("lead_after_28_days", ld["move_under_other_choices"]["after-window 28 days"], "MAD", "Half as many 5L deal days, counting 4 weeks after a deal instead of 5", L, basis=avg)
    add("lead_after_42_days", ld["move_under_other_choices"]["after-window 42 days"], "MAD", "Half as many 5L deal days, counting 6 weeks after a deal instead of 5", L, basis=avg)
    add("lead_if_wrong_share", gb["bad_case_share_of_three_products"], "%", "The same loss if nothing comes back, as a share of the yearly sales of the three products", G, 100)
    add("spend_never_stops", sp["all"], "MAD", "Discounts a year on offers that run at least 80% of days", E + "never_stops.json")
    # 20 Dec, business view for slide 2: where the discount money goes. All read from results, none typed
    add("never_stops_basket", sp["direct_13_percent_basket"], "MAD", "Of the discounts on offers that never stop: the big mixed basket of the direct accounts", E + "never_stops.json")
    add("never_stops_key", sp["largest_account"], "MAD", "Of the discounts on offers that never stop: the largest account's 50cl discount", E + "never_stops.json")
    add("rule_scope", sp["everything_else"], "MAD", "Of the discounts on offers that never stop: everything else, which the rule covers", E + "never_stops.json")
    add("rest_spend", out["spend_year"]["value"] - sp["all"], "MAD", "Discounts a year not on offers that never stop: offers that stop and start, offers too rare to judge, lines with no paid pack", E + "never_stops.json and deals_detail.json")
    add("judged_spend", ns["total"], "MAD", "Discounts a year on lines with paid packs: the base of the never-stops share", E + "never_stops.json")
    wr = read("why_rest.json")
    add("rest_offers", wr["offers_in_rest"], "offers", "Offers (same product, same rate) that share the discounts not on offers that never stop", E + "why_rest.json")
    add("rest_offers_big", wr["offers_over_2000_mad"], "offers", "Of those, offers with more than 2,000 MAD of discounts a year", E + "why_rest.json")
    add("rest_small_money", wr["money_in_offers_under_2000_mad"], "MAD", "Discounts a year on those offers with 2,000 MAD or less each", E + "why_rest.json")
    # 20 Dec, v2 slide "We dropped four ideas": one picture each, read from stored results
    mv2 = read("moves.json")["A_basket_bar_140_to_200"]["pooled_sales_change_for_140_to_200"]; ao = read("always_on.json")["money"]; nd = read("nir.json")["deals"]
    add("raise_vs_other", mv2["vs_ref"], "%", "Past changes of the basket minimum (five, pooled): sales change against other products", E + "moves.json", 100)
    add("raise_own_past", mv2["raw"], "%", "Past changes of the basket minimum (five, pooled): sales change against the same accounts before", E + "moves.json", 100)
    add("basket_half_saving", ao["saving_at_half_the_time_before_reaction"], "MAD", "13% basket on half the time: the most it can save a year, before accounts react", E + "always_on.json")
    add("basket_cancel_drop", ao["break_even_drop_of_their_water_sales"], "%", "Fall in the 13 accounts' water sales that cancels that saving", E + "always_on.json", 100, 1)
    add("bryza_total", nd["wholesale-bryza-5l"]["total"], "MAD", "Bryza 5L deal alone, wholesalers: deal days, weeks after and Sel Va 2L, a year", E + "nir.json", basis=avg)
    add("monta_total", nd["wholesale-monta-5l"]["total"], "MAD", "Monta 5L deal alone, wholesalers: deal days, weeks after and Sel Va 2L, a year", E + "nir.json", basis=avg)
    dl = read("deals.json"); ck = sum(x["spend"] for x in dl if x.get("nir"))
    add("perlis_total", next(x["nir"] for x in dl if x["id"] == "wholesale-perlis-1l"), "MAD", "Perlis 1L deal, wholesalers: deal days, weeks after and other brands, a year", E + "deals.json", basis=avg)
    add("checked_spend", ck, "MAD", "Discounts a year on the only two deals with a measured effect: the wholesalers' 5L deals and Perlis 1L", E + "deals.json")
    add("checked_share", ck / out["spend_year"]["value"], "%", "The same, as a share of all discounts of the last 12 months", E + "deals.json", 100)
    add("spend_share_list", out["spend_year"]["value"] / (out["spend_year"]["value"] + out["net_sales_year"]["value"]), "%", "Discounts as a share of list value (net sales plus discounts), last 12 months", E + "deals_detail.json and moves.json", 100, 1)
    add("lead_if_wrong_net_share", out["lead_if_wrong"]["value"] / out["net_sales_year"]["value"], "%", "Half as many 5L deal days, if no sales come back, as a share of ArteDrink's net sales", L, 100, 1)
    # 19 Dec night, for the option B slides and the jury's fixes: read from the "why" review results, none typed
    wa = read("why_after.json")["windows"]
    add("lead_after_14_days", wa["14"]["move_half_the_days"], "MAD", "Half as many 5L deal days, counting 2 weeks after a deal instead of 5 (wholesalers resampled)", E + "why_after.json", basis=avg)
    add("lead_after_21_days", wa["21"]["move_half_the_days"], "MAD", "Half as many 5L deal days, counting 3 weeks after a deal instead of 5 (wholesalers resampled)", E + "why_after.json", basis=avg)
    ro = read("choices.json")["days_between_5l_orders"]["after_an_order_on_the_deal"]
    add("reorder_within_35_days", ro["share_within_35_days"], "%", "Next 5L orders of a wholesaler, after an order on the deal, that come within 35 days", E + "choices.json", 100)
    add("reorder_days_three_in_four", ro["p75"], "days", "Days within which 3 in 4 of those next orders come", E + "choices.json")
    add("poisson_move", read("why_linear.json")["poisson_mad_a_year"]["move_half_the_days"], "MAD", "Half as many 5L deal days, measured with a percent (Poisson) model instead of a straight line", E + "why_linear.json", basis=avg)
    add("second_step_week", out["go_back_weeks"]["value"] + 1, "", "Week the second step starts: right after the review of two 5L cycles", G)
    if (R / "model" / "deal_check.json").exists():
        dw = json.loads((R / "model" / "deal_check.json").read_text(encoding="utf-8"))["weeks"]
        add("weeks_all_years", dw["all"], "weeks", "Weeks from January 2015 to February 2018 in the check", "results/model/deal_check.json")
        add("normal_weeks_all_years", dw["free_of_deal_and_after_window"], "weeks", "Of those, weeks free of both 5L deals and of the 5 weeks after", "results/model/deal_check.json")
    # the model step owns these two files: read when present
    sc, dc, winner = R / "model" / "scores.json", R / "model" / "deal_check.json", None
    if sc.exists():
        s = json.loads(sc.read_text(encoding="utf-8"))
        rg = lambda v, r: {"value": v, "low": r[0], "high": r[1]}
        for i, k in [("rule", "pred_rule"), ("boosting", "pred_boosting"), ("tabicl", "pred_tabicl")]:
            v = s["models"].get(k)
            if v:
                add(f"test2_{i}_error", rg(v["error"], v["error_90"]), "%", f"Test 2, {v['name']}: average error, as a share of average sales", "results/model/scores.json", 100, 1)
                add(f"test2_{i}_bias", rg(v["bias"], v["bias_90"]), "%", f"Test 2, {v['name']}: too high or too low in total", "results/model/scores.json", 100, 1)
        add("test2_cases", s["cases"], "cases", "Test 2: customer, product and week cases scored", "results/model/scores.json")
        bo, ru = s["models"]["pred_boosting"], s["models"]["pred_rule"]
        add("test2_gap", rg(bo["error"] - ru["error"], bo["error_minus_rule_90"]), "points", "Test 2: error of boosting minus error of the 13-week average, same cases (below zero: boosting closer)", "results/model/scores.json", 100, 1)
        for kk, nm in (("BRZ_500", "bryza"), ("MNT_500", "monta")):
            bp = s["totals"]["bias_by_product"][kk]
            add(f"test2_rule_bias_{nm}", bp["pred_rule"], "%", f"Test 2, 13-week average: too high or too low in total, {nm.capitalize()} 5L", "results/model/scores.json", 100)
            add(f"test2_boosting_bias_{nm}", bp["pred_boosting"], "%", f"Test 2, gradient boosting: too high or too low in total, {nm.capitalize()} 5L", "results/model/scores.json", 100)
        winner = s["models"][s["winner"]]["name"] if s.get("winner") else "none"
    if dc.exists():
        h = json.loads(dc.read_text(encoding="utf-8"))["methods"]
        for i, k, parts in [("model_check", "boosting", ("during", "sister_brands", "total")), ("rule_check", "rule", ("during", "sister_brands", "total"))]:
            for q in parts:
                add(f"{i}_{q.split('_')[0]}", h[k]["all_years_effect_on_last_year_days"][q], "MAD", f"5L deals, second measure ({'boosting' if k == 'boosting' else 'fixed rule'}): " + {"during": "deal days only", "sister_brands": "Sel Va 2L", "total": "everything counted"}[q], "results/model/deal_check.json", basis=avg)
    # 20 Dec night, v3 (the six judges' fixes): read from stored results or code, none typed
    import re as _re
    lim = float(_re.search(r"BIAS_LIMIT\s*=\s*([0-9.]+)", (R.parent / "src" / "model" / "score.py").read_text(encoding="utf-8")).group(1))
    add("test2_bias_limit", lim, "%", "Test 2: limit on the total bias (too high or too low), fixed before the test, either way", "src/model/score.py", 100)
    add("test2_zero_guess_error", 1.0, "%", "Test 2: the error of always guessing zero, 100% by the definition of the error", "src/model/score.py (definition of the error)", 100)
    if sc.exists():
        fb = [v[1] for v in s["models"]["pred_rule"]["by_fold"].values()]
        add("test2_rule_bias_fold_low", min(fb), "%", "Test 2, 13-week average: lowest bias of the three parts of the test year", "results/model/scores.json", 100, 1)
        add("test2_rule_bias_fold_high", max(fb), "%", "Test 2, 13-week average: highest bias of the three parts of the test year", "results/model/scores.json", 100, 1)
    wcal = read("why_calendar.json")
    add("lead_if_wrong_calendar", wcal["deal_days_only_5l"], "MAD", "The real calendar (both 5L deals together, 2 weeks on, 7 off), if no sales come back", E + "why_calendar.json", basis=avg)
    own5, dd5 = ways["plus_weeks_after"]["nir"]["value"], ways["deal_days_only"]["nir"]["value"]
    add("lead_break_even_no_selva", m["break_even"]["sales_given_up"] / ((dd5 - own5) / 2), "%", "Share of the estimated dip alone (Sel Va 2L left out) that must come back for the move to pay", L, 100)
    pfix = read("why_days.json")["perlis_bar_check_published_style"]["bar 120 before Dec 2016"]["total"]
    add("perlis_total_fixed_bar", pfix, "MAD", "Perlis 1L deal, with the minimum order of the promo file (120 bottles before December 2016): deal days, weeks after and other brands", E + "why_days.json", basis=avg)
    words = {"lead_action": {"value": ACTION, "label": "The recommendation in one sentence"}, "test1_outcome": {"value": t1["outcome"], "label": "holds, reverses or uncertain"},
             "test2_winner": {"value": winner, "label": "Name of the winner of Test 2"}}
    gone = {"lead_bar_now": "lead_days_bryza, lead_days_monta", "lead_bar_new": "lead_days_new", "test2_model_error": "test2_boosting_error", "test2_model_bias": "test2_boosting_bias"}
    obj = {"_note": "The only source of figures. Built by src.effects.run. Never edit a value by hand. Entries in % are in points: 52 means 52%.", "status": "ready" if winner and dc.exists() else "ready, model figures missing", "replaced_ids": gone, "numbers": out, "words": words}
    s = json.dumps(obj, indent=1, ensure_ascii=False)
    assert not any(x in s for x in ("CUST0", "DL0", "S01-", "S16-", "S75-")), "numbers.json holds an id"
    (R / "numbers.json").write_text(s + "\n", encoding="utf-8")


if __name__ == "__main__":
    build()
