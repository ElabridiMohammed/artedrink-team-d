// Loads the data. In development, or with ?sample=1 in the address, it reads the made-up files.
// Otherwise it asks the real server. Screens never need to know which one. DO NOT CHANGE.
import type { BarData, Deal, Meta, Timeline, Trust } from './contract'

const sample = import.meta.env.DEV || new URLSearchParams(location.search).has('sample')

async function get<T>(path: string): Promise<T> {
  const r = await fetch(sample ? `./sample_data/${path}.json` : `./api/${path}`)
  if (!r.ok || !(r.headers.get('content-type') ?? '').includes('json')) throw new Error(`Could not load ${path}`)
  return r.json()
}

export const api = {
  meta: () => get<Meta>('meta'),
  deals: () => get<Deal[]>('deals'),                       // all deals: filter them in the page
  timeline: (id: string) => get<Timeline>(`timeline/${id}`), // 404 when a deal has none: show the empty state
  bar: (id: string) => get<BarData>(`bar/${id}`),            // 404 when a deal has none
  trust: () => get<Trust>('trust'),
}
