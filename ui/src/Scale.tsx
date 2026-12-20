import type { Range } from './contract'
import { limit, mad, rangeText, signed, useGlide } from './lib'
import { Bottle, sizeOf } from './parts'

export type Item = { name: string; size?: string; brand?: string; counted: boolean }

// A shop scale. What we count stands on the tray, the needle shows the value, the painted wedge shows its whole 90% range.
const CX = 340, CY = 478, WEDGE = 214, SWING = 80
const point = (deg: number, r: number) => { const a = (deg - 90) * Math.PI / 180; return [CX + r * Math.cos(a), CY + r * Math.sin(a)] as const }
const sector = (a: number, b: number, r: number) => { const [x1, y1] = point(a, r), [x2, y2] = point(b, r); return `M${CX} ${CY}L${x1} ${y1}A${r} ${r} 0 ${b - a > 180 ? 1 : 0} 1 ${x2} ${y2}Z` }

export function Scale({ value, all, items }: { value: Range; all: Range[]; items: Item[] }) {
  const { max, step } = limit(all.flatMap(r => [r.low, r.high])), now = useGlide(value)
  const turn = (v: number) => Math.max(-1, Math.min(1, v / max)) * SWING
  const ticks = []; for (let v = -max; v <= max + 1; v += step) ticks.push(Math.round(v))
  const low = turn(now.low), high = turn(now.high), slot = 620 / Math.max(items.length, 3), start = CX - slot * (items.length - 1) / 2
  return <svg className="scale" viewBox="0 0 680 540" role="img" aria-label={`Scale. ${signed(value.value)} MAD a year, 90% range ${rangeText(value)}`}>
    <defs><pattern id="stripes" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="12" height="12" className="s1" /><rect width="7" height="12" className="s2" /></pattern></defs>
    {items.map((it, i) => { const x = start + i * slot; return <g key={it.name}>
      {it.size ? <Bottle size={it.size} x={x} y={150} scale={4.2} name={sizeOf(it.size, 4.2).w > 60 ? it.brand : undefined} ghost={!it.counted} />
        : <g className={it.counted ? 'calendar' : 'calendar ghost'} strokeWidth="3"><rect x={x - 44} y={44} width="88" height="104" /><path d={`M${x - 44} 64H${x + 44}`} /><path className="thin" d={[78, 92, 106, 120, 134].map(y => `M${x - 34} ${y}H${x + 34}`).join('')} /><path d={`M${x - 22} 36V52M${x + 22} 36V52`} /></g>}
    </g> })}
    <path className="tray" d="M10 151H670V189H10Z" />
    {items.map((it, i) => <text key={it.name} className={it.counted ? 'shelf' : 'shelf off'} x={start + i * slot} y={177} textAnchor="middle">{it.name}</text>)}
    <path className="body" d="M300 189H380V222H300Z" />
    <path className="face" d={`M${CX - 268} ${CY + 8}V${CY}A268 268 0 0 1 ${CX + 268} ${CY}V${CY + 8}Z`} />
    {low < 0 && <path fill="url(#stripes)" className="wedge" d={sector(low, Math.min(high, 0), WEDGE)} />}
    {high > 0 && <path className="wedge plus" d={sector(Math.max(low, 0), high, WEDGE)} />}
    {ticks.map(v => { const a = turn(v), [x1, y1] = point(a, v ? 222 : 0), [x2, y2] = point(a, 234), [tx, ty] = point(a, 250)
      return <g key={v}><path className={v ? 'tick' : 'tick zero'} d={`M${x1} ${y1}L${x2} ${y2}`} />
        <text className="num" x={tx} y={ty} dy=".34em" textAnchor="middle" transform={`rotate(${a} ${tx} ${ty})`}>{v > 0 ? '+' : ''}{mad(v)}</text></g> })}
    <path className="needle" d={`M-9 0L-4 -226L0 -234L4 -226L9 0Z`} transform={`translate(${CX} ${CY}) rotate(${turn(now.value)})`} />
    <circle className="hub" cx={CX} cy={CY} r="20" />
    <path className="foot" d={`M50 ${CY + 8}H630V${CY + 54}H50Z`} />
    <text className="side" x={66} y={CY + 39}>Takes sales away</text><text className="side" x={614} y={CY + 39} textAnchor="end">Adds sales</text>
  </svg>
}
