"""The agreed format (ui/src/contract.ts), written as strict Python types. Used to check our answers, not to change them."""
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator

Verdict = Literal["modify", "extend", "end", "keep"]       # keep = not measured, or no reason to change it yet


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Range(Strict):
    value: float
    low: float
    high: float

    @model_validator(mode="after")
    def ordered(self):
        if not self.low <= self.value <= self.high:
            raise ValueError(f"not in order: {self.low} <= {self.value} <= {self.high}")
        return self


class Option(Strict):
    id: str
    label: str


class Period(Strict):
    from_: str
    to: str
    model_config = ConfigDict(alias_generator=lambda n: n.rstrip("_"))


class Meta(Strict):
    sample: bool
    period: Period
    segments: list[Option]
    brands: list[Option]
    promo_types: list[Option]
    lead_deal_id: str
    net_sales_year: float
    spend_year: float = None                                    # all discounts, listed deals or not


class Amount(Strict):
    value: float
    unit: str


class Deal(Strict):
    id: str
    name: str
    segment: str
    brands: list[str]
    promo_type: str
    no_code: bool
    offer: str
    bar: Optional[Amount]
    usual_order: Optional[Amount]
    spend: float
    sales: float
    orders: int
    accounts: int
    deal_days_share: Optional[float]
    happen_anyway: Optional[Range]
    nir: Optional[Range]
    kind: Literal["investment", "expense", "unclear"]
    verdict: Verdict
    evidence: Literal["strong", "medium", "weak"]
    action: str
    why: str
    overturn: str


class Week(Strict):
    week: str
    actual: float
    expected: float
    expected_low: float
    expected_high: float
    state: Literal["on", "off", "after"]


class View(Range):
    """One way of counting the same deal. Optional, for the lead."""
    id: Literal["days", "after", "sister"]
    label: str
    advice: str


class Plan(Range):
    """MAD a year against today. Optional, for the lead."""
    id: Literal["today", "half", "stop"]
    label: str
    deal_days_share: float
    advice: str


class Timeline(Strict):
    deal_id: str
    weeks: list[Week]
    during: Range
    after: Range
    sister_brands: Range
    total: Range
    model_explained: str
    typical_error: float
    views: list[View] = None                                    # absent for most deals, never null
    plans: list[Plan] = None


class OrderSize(Strict):
    size: float
    count: int


class BarOption(Strict):
    bar: float
    qualifying: int
    total: int
    discount_paid: float
    impact: Range
    break_even_drop: Optional[float]
    verdict: Verdict
    advice: str


class BarData(Strict):
    deal_id: str
    unit: str
    current: float
    usual: Optional[float]
    orders: list[OrderSize]
    options: list[BarOption]


class Comparison(Strict):
    label: str
    nir: Range
    decision: str


class Test1(Strict):
    recommendation: str
    alternative: str
    assumption: str
    comparisons: list[Comparison]
    outcome: Literal["holds", "reverses", "uncertain"]
    sentence: str


class Contender(Strict):
    name: str
    kind: Literal["rule", "model"]
    error: Range
    bias: float
    chosen: bool


class Test2(Strict):
    question: str
    cases: int
    contenders: list[Contender]
    sentence: str


class Check(Strict):
    title: str
    assumed: str
    found: str


class Trust(Strict):
    test1: Test1
    test2: Test2
    checks: list[Check]
    gaps: list[str]
    change_our_mind: list[str]


SHAPES = {"meta": TypeAdapter(Meta), "deals": TypeAdapter(list[Deal]), "timeline": TypeAdapter(Timeline),
          "bar": TypeAdapter(BarData), "trust": TypeAdapter(Trust)}
