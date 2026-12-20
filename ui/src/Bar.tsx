import { useRef } from 'react'
import { api } from './api'
import type { BarData, Deal, Meta } from './contract'
import { mad, pct, plural, rangeText, signed, useAddress, useLoad, useWidth } from './lib'
import { DealPicker, Failed, label, Wait } from './parts'

export function Bar({ meta, deals, deal }: { meta: Meta; deals: Deal[]; deal: Deal }) {
  const { set, link } = useAddress(), b = useLoad(deal.bar ? deal.id : null, () => api.bar(deal.id))
  return <>
    <section className="advice wrap">
      <div className="subject"><DealPicker meta={meta} deals={deals} deal={deal} pick={id => set({ deal: id, bar: null, view: null, plan: null })} /><p>{label(meta.segments, deal.segment)}. {deal.offer}.</p></div>
      <h1>What if the minimum order were different?</h1>
      <p className="whatif">This is a what-if, not our recommendation. For this deal we advise: {deal.action}</p>
    </section>
    {b.state === 'loading' ? <Wait what="the orders" /> : b.state === 'failed' ? <Failed what="The orders of this deal" retry={b.retry} />
      : b.state === 'none' || !b.data.options.length ? <section className="weigh"><div className="wrap empty"><h2>There is nothing to try here</h2>
        <p>{deal.bar ? 'We did not work out other minimum orders for this deal.' : 'This deal has no minimum order: every order gets the discount.'}</p>
        {deal.id !== meta.lead_deal_id && <p><a className="button" href={link('bar', { deal: null, bar: null })}>Try it on {deals.find(d => d.id === meta.lead_deal_id)?.name}</a></p>}</div></section>
      : <Try key={deal.id} d={b.data} deal={deal} />}
  </>
}

function Try({ d, deal }: { d: BarData; deal: Deal }) {
  const { params, set } = useAddress(), [ref, w] = useWidth(1200), svg = useRef<SVGSVGElement>(null)
  const asked = d.options.findIndex(o => o.bar === Number(params.get('bar'))), i = asked >= 0 ? asked : Math.max(0, d.options.findIndex(o => o.bar === d.current)), o = d.options[i]
  const pick = (k: number) => set({ bar: String(d.options[Math.max(0, Math.min(d.options.length - 1, k))].bar) })
  const orders = [...d.orders].sort((a, b) => a.size - b.size), n = orders.length, small = w < 600, top = 68, H = small ? 300 : 360, left = small ? 36 : 48
  const most = Math.max(...orders.map(x => x.count)), step = (w - left) / n, y = (c: number) => top + (H - top) * (1 - c / most)
  const place = (size: number) => { const k = orders.findIndex(x => x.size >= size); return left + (k < 0 ? n : k) * step }
  const drag = (clientX: number) => {
    const px = clientX - svg.current!.getBoundingClientRect().left
    pick(d.options.reduce((best, q, k) => Math.abs(place(q.bar) - px) < Math.abs(place(d.options[best].bar) - px) ? k : best, 0))
  }
  const bx = place(o.bar), flag = `${o.bar.toLocaleString('en-US')} ${d.unit}`, fw = flag.length * 11 + 28, fx = Math.min(w - fw, Math.max(0, bx - fw / 2)), every = Math.ceil(44 / step)
  return <>
    <section className="weigh"><div className="wrap">
      <div className="slider"><label htmlFor="bar">Move the minimum order</label>
        <button aria-label="Lower minimum" onClick={() => pick(i - 1)} disabled={i === 0}>Lower</button>
        <input id="bar" type="range" min={0} max={d.options.length - 1} step={1} value={i} onChange={e => pick(Number(e.target.value))} aria-valuetext={flag} />
        <button aria-label="Higher minimum" onClick={() => pick(i + 1)} disabled={i === d.options.length - 1}>Higher</button></div>
      <div ref={ref} className="chart"><svg ref={svg} className="orders" width={w} height={H + 60} role="img" aria-label={`${o.qualifying} of ${o.total} orders reach ${flag}`}
        onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); drag(e.clientX) }} onPointerMove={e => e.buttons && drag(e.clientX)}>
        <defs><pattern id="paid" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" className="s1" /><rect width="4" height="7" className="s2" /></pattern></defs>
        {[0, .5, 1].map(k => <g key={k}><path className="grid" d={`M${left} ${y(most * k)}H${w}`} /><text x={left - 8} y={y(most * k)} dy=".34em" textAnchor="end">{Math.round(most * k)}</text></g>)}
        {orders.map((q, k) => <rect key={q.size} className={q.size >= o.bar ? 'gets' : 'misses'} x={left + k * step + step * .1} width={step * .8} y={y(q.count)} height={H - y(q.count)}><title>{`${plural(q.count, 'order')} of ${q.size} ${d.unit}`}</title></rect>)}
        {orders.map((q, k) => k % every === 0 && <text key={q.size} x={left + (k + .5) * step} y={H + 22} textAnchor="middle">{q.size}</text>)}
        <text x={left} y={H + 50}>Order size in {d.unit}, smallest to largest</text>
        {d.usual !== null && <g className="usual"><path d={`M${place(d.usual)} ${top}V${H}`} /><text x={place(d.usual) + (d.usual < d.current ? -8 : 8)} y={top - 7} textAnchor={d.usual < d.current ? 'end' : 'start'}>Usual order {d.usual}</text></g>}
        {o.bar !== d.current && <g className="usual"><path d={`M${place(d.current)} ${top}V${H}`} /><text x={place(d.current) + (d.usual !== null && d.usual < d.current ? 8 : -8)} y={top - 7} textAnchor={d.usual !== null && d.usual < d.current ? 'start' : 'end'}>Today {d.current}</text></g>}
        <g className="thebar"><rect x={bx - 5} y={40} width="10" height={H - 36} /><rect x={fx} y={2} width={fw} height="40" /><text x={fx + fw / 2} y={23} dy=".34em" textAnchor="middle">{flag}</text></g>
      </svg></div>
      <ul className="key"><li><svg width="22" height="22" aria-hidden="true"><rect x="2" y="2" width="18" height="18" className="misses" /></svg>Below the minimum: full price</li><li><svg width="22" height="22" aria-hidden="true"><rect x="2" y="2" width="18" height="18" className="gets" /></svg>Gets the deal</li>{d.usual === null && <li>The usual order is not known for this deal.</li>}</ul>
    </div></section>
    <section className="wrap result" aria-live="polite">
      <div><h2>Orders that get the deal</h2><p className="mid">{o.qualifying.toLocaleString('en-US')} <small>of {o.total.toLocaleString('en-US')}</small></p></div>
      <div><h2>Discounts paid</h2><p className="mid">{mad(o.discount_paid)} <small>MAD a year</small></p></div>
      <div><h2>Before customers react</h2><p className="mid">{signed(o.impact.value)} <small>MAD a year</small></p>{o.bar !== d.current && <p>90% range: {rangeText(o.impact)}</p>}</div>
      <div><h2>Break-even</h2><p>{o.bar === d.current ? 'This is today’s minimum. Nothing changes.' : o.break_even_drop === null ? 'Not known for this minimum.' : `It stops paying if the affected orders shrink by more than ${pct(o.break_even_drop)}.`}</p></div>
      <p className="server">{o.advice}</p>
      <p>These figures are arithmetic on last year’s order sizes, so they can differ a little from the discounts invoiced. They leave out how customers would react, and we cannot predict that.</p>
    </section>
  </>
}
