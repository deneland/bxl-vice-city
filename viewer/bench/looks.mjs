// Side-by-side screenshots of the looks (photo, watercolour at several wcVox) over fixed views and times,
// for judging a look by eye. Needs the dev server (npm run dev).
//
//   node bench/looks.mjs                         default views and variants, contact sheet via ImageMagick
//   node bench/looks.mjs --views street,rooftops --times 14,16.9 --backend webgpu
//
// Output: data/metrics/looks/<timestamp>/<view>-<time>-<variant>.png and sheet-<time>.jpg
import { chromium } from 'playwright-core';
import { mkdirSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '../..');
const args = process.argv.slice(2);
const opt = (name, def) => { const i = args.indexOf(`--${name}`); return i >= 0 ? args[i + 1] : def; };

const URL_BASE = opt('url', 'http://127.0.0.1:5173/');
const [W, H] = opt('size', '1280x800').split('x').map(Number);
const BACKEND = opt('backend', 'webgl');
const CHROME = opt('chrome', process.env.CHROME ?? '/usr/bin/google-chrome');
const VIEWS = opt('views', 'overview,rooftops,street,horizon').split(',');
const TIMES = opt('times', '14,16.9').split(',').map(Number);
// variant: name -> [look, wcVox]
const VARIANTS = (opt('variants', 'photo,wc0,wc50,wc100')).split(',').map((v) =>
  v === 'photo' ? { name: v, look: 'photo' } : { name: v, look: 'wc', vox: Number(v.slice(2)) / 100 });

const scen = JSON.parse(readFileSync(resolve(HERE, 'scenarios.json'), 'utf8')).scenarios;
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const OUT = resolve(ROOT, 'data/metrics/looks', stamp);
mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch({
  executablePath: CHROME, headless: true,
  args: ['--ignore-gpu-blocklist', '--use-angle=gl-egl', '--enable-unsafe-webgpu'],   // (headless + ANGLE Vulkan loses the context here)
});
const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') errors.push(`${m.type()}: ${m.text()}`); });
const q = ['telemetry=0', 'dynres=0', 'date=2026-11-04', 'weather=clear', 'sirens=0', `time=${TIMES[0]}`,
  BACKEND === 'webgl' ? 'backend=webgl' : ''].filter(Boolean).join('&');
await page.goto(`${URL_BASE}?${q}`);
await page.waitForFunction(() => window.__viewer, null, { timeout: 60000 });
await page.evaluate(async () => { await window.__viewer.ready; });
await page.evaluate(() => { document.body.classList.remove('debug', 'help'); });
const frames = (n) => page.evaluate((n) => new Promise((r) => { let i = 0; const f = () => (++i >= n ? r() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);

const shots = {};
for (const t of TIMES) {
  await page.evaluate((t) => window.__viewer.setTime(t), t);
  for (const vname of VIEWS) {
    const s = scen.find((x) => x.name === vname);
    await page.evaluate(async (view) => {
      const v = window.__viewer;
      v.setView(view);
      for (let i = 0; i < 3; i++) await new Promise((r) => requestAnimationFrame(r));
      await v.whenIdle?.();
      await new Promise((r) => setTimeout(r, 2500));
    }, s.view);
    for (const va of VARIANTS) {
      await page.evaluate((va) => {
        const v = window.__viewer;
        if (va.vox !== undefined) v.deferred.wc.vox.value = va.vox;
        v.setLook(va.look);
      }, va);
      await frames(20);
      await page.evaluate(() => window.__viewer.setView(window.__viewer.getView()));   // (a city redraw)
      await frames(10);
      const file = resolve(OUT, `${vname}-${t}-${va.name}.png`);
      await page.screenshot({ path: file });
      (shots[t] ??= []).push(file);
    }
  }
}
await browser.close();
for (const t of TIMES) {
  try {
    execFileSync('montage', [...shots[t], '-tile', `${VARIANTS.length}x`, '-geometry', `${Math.round(W / 2)}x${Math.round(H / 2)}+4+4`,
      '-quality', '88', resolve(OUT, `sheet-${t}.jpg`)]);
  } catch (e) { console.log('montage failed:', e.message); }
}
if (errors.length) console.log('page messages:\n' + [...new Set(errors)].slice(0, 20).join('\n'));
console.log(`looks: ${OUT}`);
