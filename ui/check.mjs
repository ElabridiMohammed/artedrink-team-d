// Uses the running tool like a person would (mouse, touch, keyboard) and checks that the figures on the page follow the data.
//   node check.mjs http://127.0.0.1:8000/      Start the tool first: python run.py --no-browser. Needs Chrome or Edge.
import { spawn } from 'node:child_process'; import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import os from 'node:os'; import path from 'node:path'
const base = process.argv[2] ?? 'http://127.0.0.1:8000/', get = p => fetch(`${base}api/${p}`).then(r => r.ok ? r.json() : null)
const exe = [process.env.CHROME, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  'C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].find(p => p && existsSync(p))
if (!exe) { console.error('Chrome not found. Set CHROME=/path/to/chrome'); process.exit(1) }
const prof = mkdtempSync(path.join(os.tmpdir(), 'check-')), chrome = spawn(exe, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${prof}`, '--no-first-run', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] })
const port = await new Promise((ok, no) => { let t = ''; chrome.stderr.on('data', d => { t += d; const m = t.match(/ws:\/\/127\.0\.0\.1:(\d+)/); if (m) ok(m[1]) }); setTimeout(() => no(new Error('Chrome did not start')), 20000) })
const tab = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json(), ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(ok => ws.onopen = ok)
let id = 0, here = '', pass = 0, all = 0; const wait = new Map(), errors = new Set(), missing = new Set(), outside = new Set()
ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { wait.get(m.id)?.(m.result ?? m.error); wait.delete(m.id) }
  if (m.method === 'Runtime.exceptionThrown') errors.add(`${here}: ${m.params.exceptionDetails.exception?.description?.split('\n')[0]}`)
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.add(`${here}: ${m.params.args.map(a => a.value ?? a.description).join(' ').slice(0, 200)}`)
  if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') (m.params.entry.url?.includes('/api/bar/') ? missing : errors).add(`${here}: ${m.params.entry.text} ${m.params.entry.url ?? ''}`)
  if (m.method === 'Network.requestWillBeSent' && /^https?:/.test(m.params.request.url) && !m.params.request.url.startsWith(new URL(base).origin)) outside.add(m.params.request.url) }
const cmd = (method, params = {}) => new Promise((ok, no) => { const late = setTimeout(() => no(new Error(`the browser did not answer ${method} on ${here}: run the check again`)), 8000); wait.set(++id, r => { clearTimeout(late); ok(r) }); ws.send(JSON.stringify({ id, method, params })) })
process.on('uncaughtException', e => { console.error(`STOPPED  ${e.message}`); chrome.kill(); process.exit(1) })
const pause = ms => new Promise(r => setTimeout(r, ms)), js = async expression => (await cmd('Runtime.evaluate', { returnByValue: true, awaitPromise: true, expression })).result?.value
const open = async hash => { here = hash; await cmd('Page.navigate', { url: 'about:blank' }); await cmd('Page.navigate', { url: `${base}#/${hash}` }); await pause(500) }
const key = async k => { const code = { ArrowRight: 39, ArrowLeft: 37, ArrowDown: 40, ArrowUp: 38, Tab: 9, ' ': 32 }[k]; for (const type of ['rawKeyDown', 'keyUp']) await cmd('Input.dispatchKeyEvent', { type, key: k, code: k, windowsVirtualKeyCode: code }); await pause(80) }
const spot = sel => js(`(() => { const e = ${sel}; e.scrollIntoView({ block: 'center' }); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2, r.width, r.height] })()`)
const mouse = (type, x, y, buttons = 1) => cmd('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons, clickCount: 1 })
const click = async sel => { const [x, y] = await spot(sel); await mouse('mousePressed', x, y); await mouse('mouseReleased', x, y, 0); await pause(80) }
const tap = async sel => { const [x, y] = await spot(sel); await cmd('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [{ x, y }] }); await cmd('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] }); await pause(200) }
const check = (name, ok, seen = '') => { all++; if (ok) pass++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${ok ? '' : `   saw: ${JSON.stringify(seen)}`}`) }
const say = n => { const a = Math.abs(n), s = a >= 99950 ? 1000 : a >= 1000 ? 100 : a >= 100 ? 10 : 1, r = Math.round(n / s) * s; return (r < 0 ? '\u2212' : '') + Math.abs(r).toLocaleString('en-US') }, sign = n => (n > 0 ? '+' : '') + say(n)
for (const d of ['Page', 'Runtime', 'Network', 'Log']) await cmd(`${d}.enable`)
await cmd('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false })
const [meta, deals] = [await get('meta'), await get('deals')], lead = deals.find(d => d.id === meta.lead_deal_id), t = await get(`timeline/${lead.id}`)

// the recommendation, the switch, the plans
await open('')
check('opens on the lead, recommendation first', await js('document.querySelector("h1").innerText') === lead.action)
const reading = () => js('document.querySelector(".reading [aria-live]").innerText'), needle = () => js('document.querySelector(".needle").getAttribute("transform")')
const right = (v, text) => text.includes(sign(v.value)) && text.includes(`${sign(v.low)} to ${sign(v.high)}`) && text.includes(v.advice)
const seen = []
for (const [how, act] of [['as it opens', null], ['right arrow, nothing selected', () => key('ArrowRight')], ['right arrow again', () => key('ArrowRight')]]) { if (act) await act(); const v = t.views[seen.length], text = await reading(); await pause(550); seen.push(await needle()); check(`switch, ${how}: "${v.label}" gives value, range and advice at once`, right(v, text), text) }
check('the needle moves each time', new Set(seen).size === 3, seen)
await click('document.querySelectorAll(".switch label")[0]'); check('switch by mouse', right(t.views[0], await reading()), await reading())
await key('ArrowRight'); check('switch by arrow key once selected', right(t.views[1], await reading()), await reading())
await cmd('Emulation.setTouchEmulationEnabled', { enabled: true }); await tap('document.querySelectorAll(".switch label")[2]'); check('switch by touch', right(t.views[2], await reading()), await reading()); await cmd('Emulation.setTouchEmulationEnabled', { enabled: false })
for (const [i, p] of t.plans.entries()) { await click(`document.querySelectorAll(".plan")[${i}]`); const s = await js('document.querySelector(".plan-result").innerText'); check(`plan "${p.label}"`, s.includes(p.advice) && s.includes(p.id === 'today' ? '0' : sign(p.value)) && (p.id === 'today' || s.includes(`${sign(p.low)} to ${sign(p.high)}`)), s) }
await key('ArrowUp'); check('plans by arrow key', (await js('document.querySelector(".plan-result").innerText')).includes(t.plans[1].advice))
check('weeks drawn', await js('document.querySelectorAll(".weeks .chart rect.wk").length') === t.weeks.length)

// every filter against our own sum
await open('money')
const top = () => js('document.querySelector("h1").innerText + "|" + document.querySelector("main").innerText')
for (const [name, list, has] of [['segment', meta.segments, (d, o) => d.segment === o], ['brand', meta.brands, (d, o) => d.brands.includes(o)], ['type', meta.promo_types, (d, o) => d.promo_type === o]]) {
  const bad = []
  for (const o of list) { await click(`document.querySelector('input[name=${name}][value=${o.id}]')`); const l = deals.filter(d => has(d, o.id)), sum = l.reduce((s, d) => s + d.spend, 0), no = l.filter(d => d.no_code).reduce((s, d) => s + d.spend, 0), text = await top()
    if (l.length ? !(text.split('|')[0].includes(`${say(sum)} MAD`) && text.includes(`${say(no)} MAD with no promo code`) && await js('document.querySelectorAll(".deals > li").length') === l.length) : !text.includes('No deal matches')) bad.push([o.id, text.slice(0, 160)]) }
  check(`filter by ${name}: ${list.length} choices, total, no-code total and list all follow`, !bad.length, bad); await click(`document.querySelector('input[name=${name}][value=""]')`) }
await click('document.querySelector(".tick input")'); check('only deals with no promo code', await js('document.querySelectorAll(".deals > li").length') === deals.filter(d => d.no_code).length)
await open('money'); const text = await top(); check('unmeasured deals say so', (text.match(/Not measured/g) ?? []).length === deals.filter(d => !d.nir).length)

// the bar: keys, buttons, dragging
const bar = await get(`bar/${lead.id}`); await open('bar')
const follows = async o => { const s = await js('document.querySelector(".result").innerText'); return s.includes(o.advice) && s.includes(say(o.discount_paid)) && s.includes(o.qualifying.toLocaleString('en-US')) && (o.bar === bar.current || s.includes(`${sign(o.impact.low)} to ${sign(o.impact.high)}`)) }
const at = bar.options.findIndex(o => o.bar === bar.current); check('bar opens on today\u2019s minimum', await follows(bar.options[at]))
await js('document.getElementById("bar").focus()'); await key('ArrowRight'); check('bar by arrow key', await follows(bar.options[at + 1]))
const [x, y, w] = await spot('document.querySelector(".orders")'); await mouse('mousePressed', x, y); await mouse('mouseMoved', x - w / 2 + 60, y); await mouse('mouseReleased', x - w / 2 + 60, y, 0); await pause(100); check('bar by dragging', await follows(bar.options[0]), await js('location.hash'))

// a server that stops answering, and a person who asked for less motion
await cmd('Network.setBlockedURLs', { urls: ['*/api/timeline/*'] }); const before = errors.size; await open('after'); const [down] = [await js('document.querySelector("main").innerText')]; check('a lost connection says so and offers a retry', down.includes('did not load') && down.includes('Try again'), down)
await cmd('Network.setBlockedURLs', { urls: [] }); for (const e of [...errors].slice(before)) if (/ERR_BLOCKED|Failed to load/.test(e)) errors.delete(e)
await click('document.querySelector(".wait button")'); await pause(300); check('the retry brings the deal back', right(t.views[0], await reading()))
await cmd('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'reduce' }] }); await key('ArrowRight'); const n1 = await needle(); await pause(500); check('less motion: the needle jumps', n1 === await needle()); await cmd('Emulation.setEmulatedMedia', { features: [] })

// every deal on both screens, then small text and sideways scroll
let empty = 0; for (const d of deals) for (const s of ['after', 'bar']) { await open(`${s}?deal=${d.id}`); if (!(await js('document.querySelector("main h1")?.innerText'))) errors.add(`${s} ${d.id}: no heading`); if (await js('!!document.querySelector(".empty")')) empty++ }
console.log(`      ${deals.length * 2} deal pages opened, ${empty} of them show the empty state`)
const small = new Set(); for (const s of ['money', 'after', 'trust', 'bar']) { await open(s); for (const q of await js(`[...document.querySelectorAll('main *, header *')].filter(e => [...e.childNodes].some(n => n.nodeType === 3 && n.data.trim()) && getComputedStyle(e).display !== 'none' && !e.closest('title')).map(e => { const k = e.ownerSVGElement ? e.ownerSVGElement.getBoundingClientRect().width / (e.ownerSVGElement.viewBox.baseVal?.width || e.ownerSVGElement.getBoundingClientRect().width) : 1; return [parseFloat(getComputedStyle(e).fontSize) * k, e.textContent.trim().slice(0, 30)] }).filter(q => q[0] < 15.9).map(q => q.join(' '))`)) small.add(`${s}: ${q}`) }
check('no text under 16 px at 1440', !small.size, [...small].slice(0, 5))
check('no console error', !errors.size, [...errors]); check('nothing asked from the internet', !outside.size, [...outside])
if (missing.size) console.log(`NOTE  ${missing.size} deals have no bar data: the browser logs a 404 for each, the page shows its empty state`)
console.log(`\n${pass} of ${all} checks pass`); ws.close(); await new Promise(r => { chrome.once('exit', r); chrome.kill() }); try { rmSync(prof, { recursive: true, force: true, maxRetries: 5 }) } catch {} ; process.exit(pass < all ? 1 : 0)
