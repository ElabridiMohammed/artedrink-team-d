// Photographs the screens of a running tool, at three widths, and reports console errors, outside requests and sideways scroll.
//   node shots.mjs http://127.0.0.1:8000/ ../work/shots [only=after,money] [sample]
// Start the tool first: python run.py --no-browser. Needs Chrome or Edge.
import { spawn } from 'node:child_process'; import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'; import path from 'node:path'
const [base = 'http://127.0.0.1:8000/', out = '../work/shots', ...rest] = process.argv.slice(2), sample = rest.includes('sample'), only = rest.find(a => a.startsWith('only='))?.slice(5).split(',')
const exe = [process.env.CHROME, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  'C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', '/usr/bin/google-chrome', '/usr/bin/chromium'].find(p => p && existsSync(p))
if (!exe) { console.error('Chrome not found. Set CHROME=/path/to/chrome'); process.exit(1) }
const pages = Object.entries(sample ? { 'sample-money': 'money', 'sample-after': 'after', 'sample-after-negative': 'after?deal=b-5l', 'sample-after-none': 'after?deal=d-33', 'sample-after-wide': 'after?deal=e-free', 'sample-bar': 'bar', 'sample-trust': 'trust', 'sample-empty': 'money?segment=wholesale&brand=b4' }
  : { money: 'money', after: 'after', 'after-sister': 'after?view=sister&plan=half', bar: 'bar', trust: 'trust', 'money-wholesale': 'money?segment=wholesale', 'after-perlis': 'after?deal=wholesale-perlis-1l', 'after-none': 'after?deal=direct-basket', 'bar-20': 'bar?bar=20', 'bar-none': 'bar?deal=wholesale-vivra-33' }).filter(([n]) => !only || only.includes(n))
const prof = mkdtempSync(path.join(os.tmpdir(), 'shots-')), chrome = spawn(exe, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${prof}`, '--no-first-run', '--hide-scrollbars', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] })
const port = await new Promise((ok, no) => { let t = ''; chrome.stderr.on('data', d => { t += d; const m = t.match(/ws:\/\/127\.0\.0\.1:(\d+)/); if (m) ok(m[1]) }); setTimeout(() => no(new Error('Chrome did not start')), 20000) })
const errors = new Set(), outside = new Set(), wide = []; mkdirSync(out, { recursive: true })
await Promise.all([1440, 1024, 390].map(async w => {
  const tab = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json(), ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(ok => ws.onopen = ok)
  let id = 0, here = ''; const wait = new Map(); ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { wait.get(m.id)?.(m.result ?? {}); wait.delete(m.id) }
    if (m.method === 'Runtime.exceptionThrown') errors.add(`${here}: ${m.params.exceptionDetails.exception?.description?.split('\n')[0] ?? m.params.exceptionDetails.text}`)
    if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(m.params.type)) errors.add(`${here}: ${m.params.args.map(a => a.value ?? a.description).join(' ').slice(0, 200)}`)
    if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') errors.add(`${here}: ${m.params.entry.text} ${m.params.entry.url ?? ''}`)
    if (m.method === 'Network.requestWillBeSent' && /^https?:/.test(m.params.request.url) && !m.params.request.url.startsWith(new URL(base).origin)) outside.add(m.params.request.url) }
  const cmd = (method, params = {}) => new Promise(ok => { wait.set(++id, ok); ws.send(JSON.stringify({ id, method, params })) })
  for (const d of ['Page', 'Runtime', 'Network', 'Log']) await cmd(`${d}.enable`)
  const tall = w === 390 ? 844 : 900; await cmd('Emulation.setDeviceMetricsOverride', { width: w, height: tall, deviceScaleFactor: 1, mobile: w === 390 })
  for (const [name, hash] of pages) {
    here = `${name} ${w}`; await cmd('Page.navigate', { url: 'about:blank' }); await cmd('Page.navigate', { url: `${base}${sample ? '?sample=1' : ''}#/${hash}` }); await new Promise(r => setTimeout(r, 900))
    const size = (await cmd('Runtime.evaluate', { returnByValue: true, expression: '({w:document.documentElement.scrollWidth,h:document.documentElement.scrollHeight})' })).result.value
    if (size.w > w) wide.push(`${here}px is ${size.w}px wide`)
    for (const [kind, h] of [['', Math.min(size.h, 7000)], ['-first', tall]]) if (!kind || w === 1440) {
      const { data } = await cmd('Page.captureScreenshot', { format: 'png', captureBeyondViewport: !kind, clip: { x: 0, y: 0, width: w, height: h, scale: 1 } })
      writeFileSync(path.join(out, `${name}-${w}${kind}.png`), Buffer.from(data, 'base64')) } }
  ws.close()
}))
console.log(`${pages.length * 3} pages photographed in ${out}`, { errors: [...errors], outside: [...outside], wide })
await new Promise(r => { chrome.once('exit', r); chrome.kill() }); try { rmSync(prof, { recursive: true, force: true, maxRetries: 5 }) } catch {} ; process.exit(0)
