import type { ReactNode } from 'react'
import type { Deal, Meta, Range } from './contract'
import { rangeText, signed } from './lib'

// ---- bottles at their true size next to each other (usual height and width in cm)
const CM: Record<string, [number, number]> = { '5L': [33, 17], '2L': [33, 10.5], '1.5L': [31, 8.8], '1L': [27, 8], '50cl': [21, 6.5], '33cl': [17, 6], '25cl': [15, 5.4] }
export const sizesIn = (text: string) => [...text.matchAll(/(\d+(?:\.\d+)?)\s?(cl|L)\b/g)].map(m => m[1] + m[2]).filter(s => CM[s])
export const sizeOf = (size: string, scale: number) => { const [h, w] = CM[size] ?? CM['1.5L']; return { h: h * scale, w: w * scale } }

/** One bottle, standing on (x, y). Dashed when it is there but not counted. */
export function Bottle({ size, x, y, scale, name, ghost }: { size: string; x: number; y: number; scale: number; name?: string; ghost?: boolean }) {
  const { h, w } = sizeOf(size, scale), big = size === '5L', neck = w * (big ? .24 : .36), cap = h * .06, top = y - h, r = w * .12
  const shoulder = top + h * (big ? .26 : .32), l = x - w / 2, right = x + w / 2
  const body = `M${x - neck / 2} ${top + cap} V${top + cap * 2} C${x - neck / 2} ${shoulder - h * .08} ${l} ${shoulder - h * .08} ${l} ${shoulder + h * .03} V${y - r} Q${l} ${y} ${l + r} ${y} H${right - r} Q${right} ${y} ${right} ${y - r} V${shoulder + h * .03} C${right} ${shoulder - h * .08} ${x + neck / 2} ${shoulder - h * .08} ${x + neck / 2} ${top + cap * 2} V${top + cap}Z`
  const line = scale > 2.5 ? 3 : 1.6
  return <g className={ghost ? 'bottle ghost' : 'bottle'} strokeWidth={line}>
    {big && <path className="handle" d={`M${x - neck * .9} ${top + cap * 2.4} q${neck * .9} ${-cap * 2.6} ${neck * 1.8} 0`} fill="none" />}
    <path className="plastic" d={body} />
    <rect className="cap" x={x - neck * .62} y={top} width={neck * 1.24} height={cap * 1.2} rx={1} />
    <rect className="label" x={l} y={y - h * .52} width={w} height={h * .27} />
    {name && <text x={x} y={y - h * .52 + h * .135} dy=".34em" textAnchor="middle">{name}</text>}
  </g>
}

/** The bottles a deal is about. A crate when the deal mixes products and names no size. */
export function Products({ deal }: { deal: Deal }) {
  const all = sizesIn(deal.name), sizes = all.length ? all : sizesIn(deal.offer.includes('excluded') ? '' : deal.offer), k = 1.75
  let x = 1
  const spots = sizes.map(size => { const { w } = sizeOf(size, k), at = x + w / 2; x += w + 5; return { size, at } })
  return <svg className="products" width="76" height="60" viewBox="0 0 76 60" aria-hidden="true">
    {spots.length ? spots.map((s, i) => <Bottle key={i} size={s.size} x={s.at + (76 - x + 4) / 2} y={59} scale={k} />)
      : <g className="crate"><rect x="8" y="22" width="60" height="36" /><path d="M8 34H68M8 46H68M28 22V58M48 22V58" /></g>}
  </svg>
}

// ---- one range, drawn the same way on every screen
export function RangeBar({ r, max, min = -max }: { r: Range; max: number; min?: number }) {
  const at = (v: number) => (Math.min(max, Math.max(min, v)) - min) / (max - min) * 100
  const zero = at(0), low = at(r.low), high = at(r.high)
  return <div className="range" role="img" aria-label={`${signed(r.value)} MAD, 90% range ${rangeText(r)}`}>
    <i className="track" />
    {low < zero && <i className="minus" style={{ left: `${low}%`, width: `${Math.min(high, zero) - low}%` }} />}
    {high > zero && <i className="plus" style={{ left: `${Math.max(low, zero)}%`, width: `${high - Math.max(low, zero)}%` }} />}
    <i className="zero" style={{ left: `${zero}%` }} />
    <i className="mark" style={{ left: `${at(r.value)}%` }} />
  </div>
}

export const label = (list: { id: string; label: string }[], id: string) => list.find(o => o.id === id)?.label ?? id

export function DealPicker({ meta, deals, deal, pick }: { meta: Meta; deals: Deal[]; deal: Deal; pick: (id: string) => void }) {
  return <label className="picker"><span>Deal</span>
    <select value={deal.id} onChange={e => pick(e.target.value)}>
      {meta.segments.map(s => <optgroup key={s.id} label={s.label}>
        {deals.filter(d => d.segment === s.id).map(d => <option key={d.id} value={d.id}>{d.name}{d.id === meta.lead_deal_id ? ' (our recommendation)' : ''}</option>)}
      </optgroup>)}
    </select></label>
}

export function Choice<T extends string>({ name, legend, options, value, pick, className = '' }:
  { name: string; legend: ReactNode; options: { id: T; label: ReactNode }[]; value: T; pick: (id: T) => void; className?: string }) {
  return <fieldset className={`choice ${className}`}><legend>{legend}</legend>
    <div className="positions">{options.map(o => <label key={o.id}>
      <input type="radio" name={name} value={o.id} checked={o.id === value} onChange={() => pick(o.id)} /><span>{o.label}</span></label>)}</div>
  </fieldset>
}

export const Wait = ({ what }: { what: string }) => <p className="wait" role="status">Loading {what}…</p>
export const Failed = ({ what, retry }: { what: string; retry: () => void }) => <div className="wait" role="alert">
  <p>{what} did not load. Check that the ArteDrink tool is still running in its terminal window, then try again.</p><button onClick={retry}>Try again</button></div>
