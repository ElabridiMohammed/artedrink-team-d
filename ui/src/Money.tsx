import type { Deal, Meta } from './contract'
import { limit, longDay, mad, pct, plural, rangeText, share, signed, useAddress } from './lib'
import { Choice, label, Products, RangeBar } from './parts'

const KIND = { investment: 'Investment', expense: 'Expense', unclear: 'Investment or expense: unclear' }
const VERDICT = { modify: 'Modify', extend: 'Extend', end: 'End', keep: 'Keep for now' }

export function Money({ meta, deals }: { meta: Meta; deals: Deal[] }) {
  const { params, set, link } = useAddress()
  const seg = params.get('segment') ?? '', brand = params.get('brand') ?? '', type = params.get('type') ?? '', hidden = params.get('code') === 'none'
  const shown = deals.filter(d => (!seg || d.segment === seg) && (!brand || d.brands.includes(brand)) && (!type || d.promo_type === type) && (!hidden || d.no_code)).sort((a, b) => Number(b.id === meta.lead_deal_id) - Number(a.id === meta.lead_deal_id) || b.spend - a.spend)
  const sum = (l: Deal[]) => l.reduce((s, d) => s + d.spend, 0), spend = sum(shown), noCode = sum(shown.filter(d => d.no_code)), measured = shown.filter(d => d.nir)
  const ranges = deals.flatMap(d => d.nir ? [d.nir.low, d.nir.high] : []), { max } = limit(ranges), most = Math.max(...deals.map(d => d.spend))
  const all = (l: { id: string; label: string }[]) => [{ id: '', label: 'All' }, ...l]
  return <>
    <section className="wrap filters">
      <Choice name="segment" legend="Customers" options={all(meta.segments)} value={seg} pick={v => set({ segment: v })} />
      <Choice name="brand" legend="Brand" options={all(meta.brands)} value={brand} pick={v => set({ brand: v })} />
      <Choice name="type" legend="Offer" options={all(meta.promo_types)} value={type} pick={v => set({ type: v })} />
      <label className="tick"><input type="checkbox" checked={hidden} onChange={e => set({ code: e.target.checked ? 'none' : null })} /> Only deals with no promo code</label>
    </section>
    {shown.length === 0 ? <section className="weigh"><div className="wrap empty"><h1>No deal matches these choices</h1><p>Remove one of them, or start again with every deal.</p>
      <button onClick={() => set({ segment: null, brand: null, type: null, code: null })}>Show every deal</button></div></section> : <>
      <section className="weigh totals"><div className="wrap" aria-live="polite">
        <h1>{shown.length === 1 ? 'This deal' : `These ${shown.length} deals`} gave away {mad(spend)} MAD in a year</h1>
        <p className="lead">That is {share(spend / meta.net_sales_year)} of all net sales. {measured.length === 0 ? 'We could not measure what any of it added.' : measured.length === shown.length ? 'We could measure what they added.' : `We could measure the effect of only ${measured.length} of them, which hold ${mad(sum(measured))} MAD of these discounts.`}{shown.length === deals.length && meta.spend_year && meta.spend_year > spend ? ` Offers not listed here gave away another ${mad(meta.spend_year - spend)} MAD.` : ''}</p>
        <div className="split" role="img" aria-label={`${mad(noCode)} MAD with no promo code, ${mad(spend - noCode)} MAD with one`}>
          {noCode > 0 && <i className="nocode" style={{ flexGrow: noCode }} />}{spend > noCode && <i className="coded" style={{ flexGrow: spend - noCode }} />}</div>
        <p className="split-key"><span><b>{mad(noCode)} MAD</b> with no promo code in the sales file ({pct(noCode / spend)}). Nobody can find them by code today.</span><span><b>{mad(spend - noCode)} MAD</b> with a code</span></p>
      </div></section>
      <section className="wrap">
        <div className="deal head" aria-hidden="true"><span>Deal</span><span>Discounts given, MAD</span><span>What it really adds, MAD a year</span><span>Advice</span></div>
        <ul className="deals">{shown.map(d => <li key={d.id} className={`deal ${d.id === meta.lead_deal_id ? 'lead-deal' : ''}`}>
          <div className="what"><Products deal={d} /><div><h2><a href={link('after', { deal: d.id, view: null, plan: null })}>{d.name}</a></h2>
            <p>{label(meta.segments, d.segment)}. {d.offer}</p></div></div>
          <div className="gave"><span className="cell">Discounts given, MAD</span><b>{mad(d.spend)}</b><i className={d.no_code ? 'nocode' : 'coded'} style={{ width: `${Math.max(1.5, d.spend / most * 100)}%` }} />{d.no_code && <span className="tagless">No promo code</span>}</div>
          <div className="adds"><span className="cell">What it really adds, MAD a year</span>{d.nir ? <><b>{signed(d.nir.value)}</b><RangeBar r={d.nir} max={max} min={Math.min(-max / 2, ...ranges)} /><p>90% range: {rangeText(d.nir)}</p></> : <b className="unknown">Not measured</b>}<p>{KIND[d.kind]}</p></div>
          <div className="todo"><span className="cell">Advice</span><p><b>{VERDICT[d.verdict]}.</b> {d.action}</p>{d.id === meta.lead_deal_id && <a className="button" href={link('after', { deal: d.id, view: null, plan: null })}>See our recommendation</a>}</div>
        </li>)}</ul>
        <p className="soft">Our recommendation comes first, then the deals by discounts given. From {longDay(meta.period.from)} to {longDay(meta.period.to)}. Amounts include VAT. The data has no costs, so nothing here is profit.</p>
      </section></>}
  </>
}
