// The exact data our server sends. DO NOT CHANGE: the real server is built from this same file.
// All money is MAD including 20% VAT, per year unless stated. null means "not known": show it as such, never as 0.

/** A number with its 90% range. Always show the range with the value. */
export interface Range { value: number; low: number; high: number }

export type Verdict = 'modify' | 'extend' | 'end' | 'keep'   // keep = not measured, or no reason to change it yet

export interface Option { id: string; label: string }
export interface Meta {
  sample: boolean                 // true = made-up numbers: show a clear notice on every screen
  period: { from: string; to: string }
  segments: Option[]; brands: Option[]; promo_types: Option[]
  lead_deal_id: string            // the recommendation of the pitch: open here first
  net_sales_year: number
  spend_year?: number             // all discounts, listed deals or not
}

export interface Deal {
  id: string; name: string
  segment: string; brands: string[]; promo_type: string   // ids from Meta
  no_code: boolean                // its discount has no promo code in the sales file
  offer: string                   // "13% off from 140 packs"
  bar: { value: number; unit: string } | null             // minimum order that unlocks the deal
  usual_order: { value: number; unit: string } | null     // what a customer buys with no deal
  spend: number                   // discounts given
  sales: number                   // net sales of the orders that used the deal
  orders: number; accounts: number
  deal_days_share: number | null  // 0 to 1
  happen_anyway: Range | null     // share of these orders that would happen without the deal, 0 to 1
  nir: Range | null               // net incremental revenue: what the deal really added
  kind: 'investment' | 'expense' | 'unclear'
  verdict: Verdict
  evidence: 'strong' | 'medium' | 'weak'
  action: string                  // one sentence a sales manager can act on
  why: string
  overturn: string                // what would change our mind
}

export interface Timeline {
  deal_id: string
  weeks: { week: string; actual: number; expected: number; expected_low: number; expected_high: number; state: 'on' | 'off' | 'after' }[]
  during: Range; after: Range; sister_brands: Range; total: Range   // total = the three added up
  model_explained: string         // two plain sentences
  typical_error: number           // 0.45 = wrong by 45% on average for one customer-week
  // Only for the lead deal. Absent for the others.
  views?: (Range & { id: 'days' | 'after' | 'sister'; label: string; advice: string })[]      // three ways of counting the same deal
  plans?: (Range & { id: 'today' | 'half' | 'stop'; label: string; deal_days_share: number; advice: string })[]   // MAD a year against today
}

export interface BarData {
  deal_id: string; unit: string
  current: number; usual: number | null
  orders: { size: number; count: number }[]               // how many orders of each size last year
  options: {                                              // one entry for each bar the user can pick
    bar: number
    qualifying: number; total: number                     // orders that still get the deal
    discount_paid: number
    impact: Range                                         // MAD a year against the current bar, before customers react
    break_even_drop: number | null                        // pays unless the affected orders shrink by more than this
    verdict: Verdict; advice: string
  }[]
}

export interface Trust {
  test1: {
    recommendation: string; alternative: string; assumption: string
    comparisons: { label: string; nir: Range; decision: string }[]
    outcome: 'holds' | 'reverses' | 'uncertain'; sentence: string
  }
  test2: {
    question: string; cases: number
    contenders: { name: string; kind: 'rule' | 'model'; error: Range; bias: number; chosen: boolean }[]
    sentence: string
  }
  checks: { title: string; assumed: string; found: string }[]
  gaps: string[]
  change_our_mind: string[]
}
