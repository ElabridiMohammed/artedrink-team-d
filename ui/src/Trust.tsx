import { api } from './api'
import { limit, pct, rangeText, signed, useLoad } from './lib'
import { Failed, RangeBar, Wait } from './parts'

const OUTCOME = { holds: 'It holds', reverses: 'It reverses', uncertain: 'Uncertain' }

export function Trust() {
  const t = useLoad('trust', api.trust)
  if (t.state === 'loading') return <Wait what="the tests" />
  if (t.state === 'failed') return <Failed what="The tests" retry={t.retry} />
  if (t.state === 'none') return <div className="wait"><p>The tests have no stored result yet.</p></div>
  const { test1: a, test2: b, checks, gaps, change_our_mind } = t.data
  const { max } = limit(a.comparisons.flatMap(c => [c.nir.low, c.nir.high]))
  const won = b.contenders.find(c => c.chosen), errs = b.contenders.flatMap(c => [c.error.low, c.error.high]), lo = Math.floor(Math.min(...errs) * 10 - .5) / 10, hi = Math.ceil(Math.max(...errs) * 10 + .5) / 10, at = (v: number) => (v - lo) / (hi - lo) * 100
  const bias = (x: number) => Math.abs(x) < .005 ? 'On target in total' : `${(Math.abs(x) * 100).toFixed(1)}% too ${x < 0 ? 'low' : 'high'} in total`
  return <>
    <section className="advice wrap"><h1>{a.outcome === 'uncertain' ? 'Our advice is clear. What it is worth is not proved yet' : 'What we tested before giving this advice'}</h1>
      <p className="whatif">Both tests, what we corrected in the data, and what we still do not know.</p></section>
    <section className="weigh"><div className="wrap test">
      <div><h2>Would another comparison change the recommendation?</h2><p className="verdict">{OUTCOME[a.outcome]}</p><p className="server">{a.sentence}</p></div>
      <div>
        <p><b>We recommend:</b> {a.recommendation}</p><p><b>The other explanation:</b> {a.alternative}</p><p><b>What we changed:</b> {a.assumption}</p>
        {a.comparisons.map(c => <div className="compare" key={c.label}><p>{c.label}</p><RangeBar r={c.nir} max={max} /><p><b>{signed(c.nir.value)} MAD a year</b>, {rangeText(c.nir)}. <b>{c.decision}</b></p></div>)}
      </div></div></section>
    <section className="wrap test">
      <div><h2>{b.question}</h2><p className="verdict">{!b.contenders.length ? 'Not run yet' : won ? won.kind === 'rule' ? 'No, the simple rule wins' : `Yes, ${won.name} wins` : 'Nobody wins'}</p><p className="server">{b.sentence}</p></div>
      {b.contenders.length > 0 && <div><p>Average error on the same {b.cases.toLocaleString('en-US')} cases. Further left is better. The line is the 90% range.</p>
        {b.contenders.map(c => <div className={`contender ${c.chosen ? 'won' : ''}`} key={c.name}><p><b>{c.name}</b>{c.chosen ? ', chosen' : ''}</p>
          <div className="dot" role="img" aria-label={`Error ${pct(c.error.value)}, range ${pct(c.error.low)} to ${pct(c.error.high)}`}><i className="line" style={{ left: `${at(c.error.low)}%`, width: `${at(c.error.high) - at(c.error.low)}%` }} /><i className="pt" style={{ left: `${at(c.error.value)}%` }} /></div>
          <p>{pct(c.error.value)} error, {pct(c.error.low)} to {pct(c.error.high)}. {bias(c.bias)}.</p></div>)}</div>}
    </section>
    <section className="weigh"><div className="wrap"><h2>What we checked in the data</h2>
      <table className="checks"><thead><tr><th scope="col">Check</th><th scope="col">What one would assume</th><th scope="col">What we found</th></tr></thead>
        <tbody>{checks.map(c => <tr key={c.title}><th scope="row">{c.title}</th><td data-head="What one would assume">{c.assumed}</td><td data-head="What we found">{c.found}</td></tr>)}</tbody></table></div></section>
    <section className="wrap close"><div><h2>What we do not know</h2><ul>{gaps.map(g => <li key={g}>{g}</li>)}</ul></div>
      <div><h2>What would change our mind</h2><ul>{change_our_mind.map(g => <li key={g}>{g}</li>)}</ul></div></section>
  </>
}
