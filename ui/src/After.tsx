import { useEffect } from 'react'
import { api } from './api'
import type { Deal, Meta, Range, Timeline } from './contract'
import { limit, longDay, mad, month, pct, plural, rangeText, signed, useAddress, useLoad, useWidth } from './lib'
import { Choice, DealPicker, Failed, label, RangeBar, sizesIn, Wait } from './parts'
import { Scale, type Item } from './Scale'

type Props = { meta: Meta; deals: Deal[]; deal: Deal }

export function After({ meta, deals, deal }: Props) {
  const { set } = useAddress()
  const t = useLoad(deal.nir ? deal.id : null, () => api.timeline(deal.id))
  return <>
    <section className="advice wrap">
      <div className="subject"><DealPicker meta={meta} deals={deals} deal={deal} pick={id => set({ deal: id, view: null, plan: null })} />
        <p>{label(meta.segments, deal.segment)}. {deal.offer}.</p></div>
      <h1>{deal.action}</h1>
    </section>
    {t.state === 'loading' ? <Wait what="this deal" /> : t.state === 'failed' ? <Failed what="This deal" retry={t.retry} />
      : t.state === 'none' ? deal.nir ? <Failed what="The weekly detail of this deal" retry={() => location.reload()} /> : <NotMeasured meta={meta} deals={deals} deal={deal} /> : <Measured key={deal.id} meta={meta} deal={deal} t={t.data} />}
  </>
}

function Measured({ meta, deal, t }: { meta: Meta; deal: Deal; t: Timeline }) {
  const { params, set } = useAddress(), views = t.views ?? []
  const i = Math.max(0, views.findIndex(v => v.id === params.get('view'))), view = views[i]
  const now: Range = view ?? t.total

  // The arrow keys also work when nothing is selected, so the person presenting needs no mouse.
  useEffect(() => {
    if (views.length < 2) return
    const key = (e: KeyboardEvent) => {
      const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]
      if (!d || e.altKey || e.metaKey || e.ctrlKey || (document.activeElement && document.activeElement !== document.body)) return
      set({ view: views[Math.min(views.length - 1, Math.max(0, i + d))].id })
    }
    addEventListener('keydown', key); return () => removeEventListener('keydown', key)
  }, [i, views, set])

  const sizes = sizesIn(deal.name), bare = (s: string) => s.replace(/^Plus (the )?/, ''), sister = views.find(v => v.id === 'sister')
  const items: Item[] = deal.brands.map((b, k) => { const brand = label(meta.brands, b), size = sizes[k] ?? sizes[0]; return { name: `${brand} ${size ?? ''}`.trim(), size: size ?? '1.5L', brand, counted: true } })
  const after = views.find(v => v.id === 'after')
  items.push({ name: after ? bare(after.label) : 'Weeks after', counted: !view || i >= 1 })
  if (sister) { const name = bare(sister.label), size = sizesIn(name)[0]; items.push({ name, size, brand: name.replace(size ?? '', '').trim(), counted: i >= 2 }) }
  else items.push({ name: 'Sister brands', size: '1.5L', counted: true })
  const rows: [string, Range, boolean][] = [['While the deal runs', t.during, true], [after ? `The ${bare(after.label)}` : 'The weeks after', t.after, !view || i >= 1], [sister ? bare(sister.label) : 'Sister brands', t.sister_brands, !view || i >= 2]]

  return <>
    <section className="weigh"><div className="wrap">
      {view ? <Choice name="view" className="switch" legend="What do you count?" value={view.id} pick={id => set({ view: id })} options={views.map(v => ({ id: v.id, label: v.label }))} />
        : <h2>What the deal adds in a year, everything counted</h2>}
      <div className="weigh-in">
        <Scale value={now} all={views.length ? views : [t.total]} items={items} />
        <div className="reading">
          <div aria-live="polite">
            <p className="figure">{signed(now.value)}</p>
            <p className="unit">Extra net sales, MAD a year</p>
            <p className="between">90% range: {rangeText(now)}</p>
            <p className="verdict">{view && <small>{i === views.length - 1 ? 'With everything counted: ' : 'If this is all you count: '}</small>}{view ? view.advice : now.low > 0 ? 'It adds sales' : now.high < 0 ? 'It takes sales away' : 'Cannot tell'}</p>
          </div>
          <table className="note"><caption>What is on the scale, MAD a year</caption><tbody>
            {rows.map(([name, r, on]) => <tr key={name} className={on ? '' : 'out'}><th scope="row">{name}</th><td><b>{signed(r.value)}</b><span>{on ? rangeText(r) : 'not counted'}</span></td></tr>)}
          </tbody></table>
        </div>
      </div>
      <p className="why">{deal.why}</p>
    </div></section>
    {t.plans && <Plans plans={t.plans} />}
    <Weeks t={t} />
    <section className="wrap close">
      <div><h2>How we estimate a normal week</h2><p>{t.model_explained}</p>
        <p>Typical error: {pct(t.typical_error)} for one customer in one week. Read the yearly total, never a single week.</p></div>
      <div><h2>What would change our mind</h2><p>{deal.overturn}</p></div>
    </section>
  </>
}

function Plans({ plans }: { plans: NonNullable<Timeline['plans']> }) {
  const { params, set } = useAddress()
  const plan = plans.find(p => p.id === (params.get('plan') ?? 'half')) ?? plans[0], today = plans.find(p => p.id === 'today')
  const { max } = limit(plans.flatMap(p => [p.low, p.high]))
  const days = (p: typeof plan) => { const k = today?.deal_days_share ? p.deal_days_share / today.deal_days_share : 1; return p.id === 'today' ? `A deal on ${pct(p.deal_days_share)} of days` : k === 0 ? 'No deal days' : Math.abs(k - .5) < .01 ? 'Half as many deal days' : `${pct(k)} of last year\u2019s deal days` }
  return <section className="wrap plans"><h2>Choose next year’s deal days</h2>
    <fieldset><legend className="hidden">Next year’s deal days</legend>
      {plans.map(p => <label key={p.id} className="plan"><input type="radio" name="plan" value={p.id} checked={p.id === plan.id} onChange={() => set({ plan: p.id })} />
        <span className="plan-name"><b>{p.label}</b><span>{days(p)}</span></span><RangeBar r={p} max={max} /></label>)}
      <p className="ends"><span>Less than today</span><span>Same</span><span>More than today</span></p>
    </fieldset>
    <div className="plan-result" aria-live="polite">
      {plan.id === 'today' ? <p className="figure">0</p> : <p className="figure">{signed(plan.value)}</p>}
      <p className="unit">MAD a year against today</p>
      {plan.id !== 'today' && <p className="between">90% range: {rangeText(plan)}</p>}
      <p className="plan-advice">{plan.advice}</p>
    </div>
  </section>
}

const NAMES = { on: 'Deal running', after: 'Just after a deal', off: 'Free week' } as const
function Weeks({ t }: { t: Timeline }) {
  const [ref, w] = useWidth(1200), n = t.weeks.length, count = (s: string) => t.weeks.filter(x => x.state === s).length
  if (!n) return null
  const free = count('off'), small = w < 600, H = small ? 250 : 320, left = small ? 46 : 64, top = 12, foot = 34
  const peak = Math.max(...t.weeks.flatMap(x => [x.actual, x.expected_high])), unit = 10 ** Math.floor(Math.log10(peak)), step = [.2, .5, 1, 2, 5].map(k => k * unit).find(s => peak / s <= 4)!
  const y = (v: number) => top + (H - top) * (1 - v / (peak * 1.02)), bw = (w - left) / n, x = (i: number) => left + i * bw
  const stair = (k: 'expected_low' | 'expected' | 'expected_high', back = false) => { const p = t.weeks.map((d, i) => [[x(i), y(d[k])], [x(i + 1), y(d[k])]]).flat(); return (back ? p.reverse() : p).map(q => q.map(v => v.toFixed(1)).join(' ')).join('L') }
  const grid = []; for (let v = 0; v <= peak; v += step) grid.push(v)
  return <section className="weeks"><div className="wrap">
    <h2>{free === 0 ? `Not one free week in ${n}` : `Only ${plural(free, 'free week')} in ${n}`}</h2>
    <p>{plural(count('on'), 'week')} had a deal running and {count('after')} came just after one. {free === 0 ? 'Last year has no normal week to compare with, so we use earlier years too.' : 'The free weeks show what customers buy with no deal.'}</p>
    <ul className="key">{(['on', 'after', 'off'] as const).map(s => <li key={s}><svg width="22" height="22" aria-hidden="true"><rect x="2" y="2" width="18" height="18" className={`wk ${s}`} /></svg>{NAMES[s]}: {count(s)}</li>)}
      <li><svg width="34" height="22" aria-hidden="true"><rect y="3" width="34" height="16" className="band" /><path d="M0 11H34" className="expected" /></svg>Expected with no deal, and its range</li></ul>
    <div ref={ref} className="chart"><svg width={w} height={H + foot} role="img" aria-label={`Net sales by week from ${longDay(t.weeks[0].week)}: ${count('on')} weeks with a deal, ${count('after')} just after, ${free} free`}>
      <defs><pattern id="after" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="7" height="7" className="h1" /><rect width="2.6" height="7" className="h2" /></pattern></defs>
      {grid.map(v => <g key={v}><path className="grid" d={`M${left} ${y(v)}H${w}`} /><text x={left - 8} y={y(v)} dy=".34em" textAnchor="end">{v.toLocaleString('en-US')}</text></g>)}
      <path className="band" d={`M${stair('expected_high')}L${stair('expected_low', true)}Z`} />
      {t.weeks.map((d, i) => <rect key={d.week} className={`wk ${d.state}`} x={x(i) + bw * .18} width={bw * .64} y={y(Math.max(0, d.actual))} height={Math.max(1, H - y(Math.max(0, d.actual)))}>
        <title>{`Week of ${longDay(d.week)}. ${NAMES[d.state]}. Sold ${mad(d.actual)} MAD, expected ${mad(d.expected)} (${mad(d.expected_low)} to ${mad(d.expected_high)})`}</title></rect>)}
      <path className="expected halo" d={`M${stair('expected')}`} /><path className="expected" d={`M${stair('expected')}`} />
      {t.weeks.map((d, i) => { const first = i === 0 || month(d.week) !== month(t.weeks[i - 1].week), m = Number(d.week.slice(5, 7)); return first && (!small || m % 3 === 0) && i < n - 1 ? <text key={d.week} x={x(i)} y={H + 24}>{month(d.week)}{m === 1 || i === 0 ? ` ${d.week.slice(0, 4)}` : ''}</text> : null })}
    </svg></div>
    <p className="soft">Net sales a week in MAD, VAT included.</p>
  </div></section>
}

function NotMeasured({ meta, deals, deal }: Props) {
  const { link } = useAddress(), lead = deals.find(d => d.id === meta.lead_deal_id), s = deal.deal_days_share
  return <section className="weigh"><div className="wrap empty">
    <h2>We could not measure what this deal adds</h2>
    <p>{s !== null && s >= .8 ? `It ran on ${s > .995 ? 'almost every day' : pct(s) + ' of days'} last year. There are almost no normal weeks to compare with.` : `${plural(deal.orders, 'order')} from ${plural(deal.accounts, 'account')} used it last year. That is not enough to compare with normal weeks.`}</p>
    <dl><div><dt>Discounts given</dt><dd>{mad(deal.spend)} MAD</dd></div><div><dt>Net sales on these orders</dt><dd>{mad(deal.sales)} MAD</dd></div><div><dt>What it adds</dt><dd>Not measured</dd></div></dl>
    <p>{deal.why}</p><p>What would change our mind: {deal.overturn}</p>
    {lead && lead.id !== deal.id && <p><a className="button" href={link('after', { deal: null, view: null, plan: null })}>Go to {lead.name}, our recommendation</a></p>}
  </div></section>
}
