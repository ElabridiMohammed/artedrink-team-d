import { useCallback, useEffect, useState, useSyncExternalStore } from 'react'
import type { Range } from './contract'

// ---- numbers: three figures are enough, the range says the rest
const round = (n: number) => { const a = Math.abs(n), step = a >= 99950 ? 1000 : a >= 1000 ? 100 : a >= 100 ? 10 : 1; return Math.round(n / step) * step }
export const mad = (n: number) => { const r = round(n); return (r < 0 ? '\u2212' : '') + Math.abs(r).toLocaleString('en-US') }
export const signed = (n: number) => (round(n) > 0 ? '+' : '') + mad(n)
export const rangeText = (r: Range) => `${signed(r.low)} to ${signed(r.high)}`
export const pct = (n: number) => `${Math.round(n * 100)}%`
export const share = (n: number) => n > 0 && n < .1 ? `${(n * 100).toFixed(1)}%` : pct(n)
export const plural = (n: number, one: string, many = one + 's') => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`
const day = (iso: string, o: Intl.DateTimeFormatOptions) => new Date(iso + 'T00:00:00Z').toLocaleDateString('en-GB', { timeZone: 'UTC', ...o })
export const longDay = (iso: string) => day(iso, { day: 'numeric', month: 'long', year: 'numeric' })
export const month = (iso: string) => day(iso, { month: 'short' })

/** A round limit for a scale around zero, and its step. */
export function limit(values: number[]) {
  const top = Math.max(1, ...values.map(Math.abs)) * 1.02, unit = 10 ** Math.floor(Math.log10(top))
  const [m, parts] = [[1, 2], [1.5, 3], [2, 2], [3, 3], [4, 2], [6, 3], [8, 2], [10, 2]].find(([k]) => k * unit >= top)!
  return { max: m * unit, step: m * unit / parts }
}

// ---- the address holds the screen and every choice, so a link or a reload brings back the same view
const listen = (f: () => void) => { addEventListener('hashchange', f); return () => removeEventListener('hashchange', f) }
export function useAddress() {
  const hash = useSyncExternalStore(listen, () => location.hash)
  const [path, query] = hash.replace(/^#\/?/, '').split('?')
  const params = new URLSearchParams(query)
  const link = useCallback((screen: string, change: Record<string, string | null> = {}) => {
    const p = new URLSearchParams(location.hash.split('?')[1])
    for (const [k, v] of Object.entries(change)) v ? p.set(k, v) : p.delete(k)
    return `#/${screen}${p.size ? '?' + p : ''}`
  }, [])
  const set = useCallback((change: Record<string, string | null>) => {
    const screen = location.hash.replace(/^#\/?/, '').split('?')[0] || 'after'
    history.replaceState(null, '', location.pathname + location.search + link(screen, change))
    dispatchEvent(new HashChangeEvent('hashchange'))
  }, [link])
  return { screen: path, params, link, set }
}

// ---- loading: "none" means the server has nothing for this deal, "failed" means it did not answer
export type Loaded<T> = { state: 'loading' } | { state: 'none' } | { state: 'failed'; retry: () => void } | { state: 'ready'; data: T }
export function useLoad<T>(key: string | null, load: () => Promise<T>): Loaded<T> {
  const [got, setGot] = useState<{ key: string; r: Loaded<T> }>(), [tries, setTries] = useState(0)
  useEffect(() => {
    if (key === null) return
    let live = true
    const put = (r: Loaded<T>) => { if (live) setGot({ key, r }) }
    load().then(data => put({ state: 'ready', data }), e => put(e instanceof TypeError || e instanceof SyntaxError
      ? { state: 'failed', retry: () => { setGot(undefined); setTries(n => n + 1) } } : { state: 'none' }))
    return () => { live = false }
  }, [key, tries])
  return key === null ? { state: 'none' } : got?.key === key ? got.r : { state: 'loading' }
}

export function useWidth(start = 900): [(e: Element | null) => void, number] {
  const [el, setEl] = useState<Element | null>(null), [w, setW] = useState(start)
  useEffect(() => {
    if (!el) return
    const o = new ResizeObserver(([e]) => setW(Math.max(280, Math.round(e.contentRect.width))))
    o.observe(el); return () => o.disconnect()
  }, [el])
  return [setEl, w]
}

/** Moves a range to its new place in under half a second. The whole range travels, never the value alone. */
export function useGlide(to: Range): Range {
  const [now, setNow] = useState(to)
  useEffect(() => {
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return setNow(to)
    const from = now, t0 = performance.now(); let id = 0
    const step = (t: number) => {
      const k = Math.min(1, Math.max(0, (t - t0) / 450)), e = 1 - (1 - k) ** 3, mix = (a: number, b: number) => a + (b - a) * e
      setNow({ low: mix(from.low, to.low), value: mix(from.value, to.value), high: mix(from.high, to.high) })
      if (k < 1) id = requestAnimationFrame(step)
    }
    id = requestAnimationFrame(step); return () => cancelAnimationFrame(id)
  }, [to.low, to.value, to.high])
  return now
}
