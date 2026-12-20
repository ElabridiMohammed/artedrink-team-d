import { StrictMode, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { After } from './After'
import { api } from './api'
import { Bar } from './Bar'
import { useAddress, useLoad } from './lib'
import { Money } from './Money'
import { Failed, Wait } from './parts'
import { Trust } from './Trust'
import './tokens.css'
import './styles.css'

const SCREENS = { money: 'Where the money goes', after: 'During and after', trust: 'Can you trust this?', bar: 'Set the bar' } as const

function App() {
  const { screen, params, link } = useAddress(), base = useLoad('base', () => Promise.all([api.meta(), api.deals()]))
  const on = (screen in SCREENS ? screen : 'after') as keyof typeof SCREENS
  useEffect(() => { document.title = `${SCREENS[on]} | ArteDrink promotions`; scrollTo(0, 0) }, [on])
  const ready = base.state === 'ready' ? base.data : null
  const deal = ready && (ready[1].find(d => d.id === params.get('deal')) ?? ready[1].find(d => d.id === ready[0].lead_deal_id) ?? ready[1][0])
  return <>
    <a className="skip" href="#main" onClick={e => { e.preventDefault(); document.getElementById('main')?.focus() }}>Skip to the content</a>
    <header><div className="wrap"><p className="brand">ArteDrink promotions</p>
      <nav aria-label="Screens">{Object.entries(SCREENS).map(([id, name]) => <a key={id} href={link(id)} aria-current={id === on ? 'page' : undefined}>{name}</a>)}</nav></div></header>
    {ready?.[0].sample && <p className="sample" role="note">Made-up numbers. This is a layout test, not ArteDrink’s results.</p>}
    <main id="main" tabIndex={-1}>
      {base.state === 'loading' ? <Wait what="the deals" /> : base.state === 'failed' ? <Failed what="The list of deals" retry={base.retry} />
        : !ready || !deal ? <div className="wait"><p>There are no stored results yet. Start the tool again with --rebuild to compute them.</p></div>
        : on === 'money' ? <Money meta={ready[0]} deals={ready[1]} /> : on === 'bar' ? <Bar meta={ready[0]} deals={ready[1]} deal={deal} />
        : on === 'trust' ? <Trust /> : <After meta={ready[0]} deals={ready[1]} deal={deal} />}
    </main></>
}
createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
