// Film a scanned HEIST match frame by frame on a virtual clock (how media/bump.mp4 was made).
//   1. On the VM: heist scan --brains DIR --matches 4000 > scan.jsonl   (best moments per match)
//                 heist story SEED --brains DIR                         (that match, event by event)
//   2. Here, with the game served on :8642 and playwright installed (npm i playwright):
//        node film.mjs PLAN.json       one shot -> out/f00000.jpg ...
//        node endcard.mjs LAST.jpg end.png 14,415
//   3. ffmpeg: concat the shots, crossfade into the card (see TODO.md, "Repo + clip").
//   The browser replays the scanned match exactly: the final scores are printed as a check.
// PLAN: { seed, crews, lineup, brains: dir, out: dir, w, h, every?: n (keep 1 frame in n),
//         from: sim seconds, to: sim seconds, shots: [{t, follow|x,y, zoom, cut?}] }
// The camera eases between shots; "follow" tracks a car (index), "x,y" holds a spot; zoom is
// a multiple of the fit-the-arena zoom. Frames go to out/f00000.png..., and out/log.json
// has each frame's sim time and scores (to cut and caption by).
import { chromium } from 'playwright';
import { mkdirSync, readFileSync, writeFileSync } from 'fs';

const plan = JSON.parse(readFileSync(process.argv[2], 'utf8'));
mkdirSync(plan.out, { recursive: true });
const brains = [0, 1, 2, 3].map((l) => readFileSync(`${plan.brains}/L${l}.f32`).toString('base64'));
const gen = readFileSync(`${plan.brains}/gen.txt`, 'utf8').trim();

const browser = await chromium.launch({ args: ['--use-gl=angle'] });
const page = await browser.newPage({ viewport: { width: plan.w ?? 1920, height: plan.h ?? 1080 }, deviceScaleFactor: 1 });
const errors = [];
page.on('pageerror', (e) => errors.push(`[pageerror] ${e.message}`));
page.on('console', (m) => m.type() === 'error' && errors.push(`[console] ${m.text()}`));
await page.addInitScript(() => {
  const realRaf = window.requestAnimationFrame.bind(window);
  const realNow = performance.now.bind(performance);
  let film = false;
  let vt = 0;
  let cbs = [];
  performance.now = () => (film ? vt : realNow());
  window.requestAnimationFrame = (cb) => {
    if (film) {
      cbs.push(cb);
      return 1;
    }
    return realRaf((t) => (film ? cbs.push(cb) : cb(t)));
  };
  window.__film = {
    on() {
      vt = realNow();
      film = true;
    },
    step(ms) {
      vt += ms;
      const c = cbs;
      cbs = [];
      for (const f of c) f(vt);
    },
  };
});
await page.goto(`http://127.0.0.1:8642/?v=${Date.now()}`);
await page.waitForFunction(() => document.body.classList.contains('ready'));
await page.waitForTimeout(600);
await page.evaluate(({ plan, brains, gen }) => {
  const dec = (b64) => {
    const bin = atob(b64);
    const u = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
    return new Float32Array(u.buffer);
  };
  window.__film.on();
  const { start, renderer } = window.bump;
  start('watch', {
    heist: true, crews: plan.crews, map: -1, seed: plan.seed,
    brains: plan.lineup.map((l) => ({ w: dec(brains[l]), tag: `G${gen}` })), ids: plan.lineup, label: 'clip',
  });
  renderer.film = true;
  // Shots: ease between consecutive ones (smoothstep over `ease` seconds after each shot's t).
  const shots = plan.shots ?? [];
  // A shot looks at the average of its targets: {car: i}, {vault: k, in: metres toward the middle}, {loot: i}, {x, y}.
  const at = (o, S) => {
    if (o.car != null && S[o.car]) {
      const s = S[o.car];
      return [s.x + s.vx * 0.25, s.y + s.vy * 0.25];
    }
    if (o.vault != null) {
      const v = renderer.heist.vaults[o.vault];
      const d = Math.hypot(v.mx, v.my) || 1;
      const k = 1 - (o.in ?? 0) / d;
      return [v.mx * k, v.my * k];
    }
    if (o.loot != null && renderer.heist.loot?.[o.loot]) {
      const l = renderer.heist.loot[o.loot];
      return [l.x, l.y];
    }
    return [o.x ?? 0, o.y ?? 0];
  };
  const spot = (sh, S, fit) => {
    const pts = (sh.look ?? [{ x: 0, y: 0 }]).map((o) => at(o, S));
    const x = pts.reduce((a, p) => a + p[0], 0) / pts.length;
    const y = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    return { x, y: y - 0.5, zoom: fit * (sh.zoom ?? 1) };
  };
  // Captions: an overlay the screenshots pick up.
  const cap = document.createElement('div');
  cap.id = 'film-cap';
  cap.style.cssText = 'position:fixed;left:64px;bottom:56px;z-index:99;pointer-events:none;font-family:ui-sans-serif,-apple-system,BlinkMacSystemFont,Inter,sans-serif;color:#fff;opacity:0;text-shadow:0 2px 18px rgba(0,0,0,0.85),0 1px 3px rgba(0,0,0,0.9)';
  cap.innerHTML = '<div id="film-t" style="font-weight:800;font-size:54px;letter-spacing:-0.5px;line-height:1.1"></div><div id="film-s" style="font-weight:600;font-size:25px;opacity:0.78;margin-top:8px"></div>';
  document.body.appendChild(cap);
  let wasCut = -1;
  renderer.director = shots.length
    ? (g, S, fit) => {
        const t = g.time;
        let i = 0;
        while (i + 1 < shots.length && shots[i + 1].t <= t) i++;
        const cur = spot(shots[i], S, fit);
        if (shots[i].cut && wasCut !== i) {
          wasCut = i;
          return { ...cur, cut: true };
        }
        const prev = i > 0 && !shots[i].cut ? spot(shots[i - 1], S, fit) : null;
        if (!prev) return cur;
        const u = Math.min(1, (t - shots[i].t) / (shots[i].ease ?? 1.2));
        const k = u * u * (3 - 2 * u);
        return { x: prev.x + (cur.x - prev.x) * k, y: prev.y + (cur.y - prev.y) * k, zoom: prev.zoom + (cur.zoom - prev.zoom) * k };
      }
    : null;
}, { plan, brains, gen });

const DT = 1000 / 60;
// Per frame: slow motion (by sim time) and the caption (fades by frames, so slow motion doesn't drag it).
const slow = plan.slow ?? [];
const caps = plan.captions ?? [];
let capOn = -1;
let capA = 0;
const direct = (t) => page.evaluate(({ t, slow, caps, capOn }) => {
  const g = window.bump.game;
  const sl = slow.find((s) => t >= s[0] && t < s[1]);
  g.speed = sl ? sl[2] : 1;
  const i = caps.findIndex((c) => t >= c.t0 && t < c.t1);
  if (i >= 0 && i !== capOn) {
    document.getElementById('film-t').textContent = caps[i].text;
    document.getElementById('film-s').textContent = caps[i].sub ?? '';
  }
  return i;
}, { t, slow, caps, capOn });
const fade = (a) => page.evaluate((a) => { document.getElementById('film-cap').style.opacity = String(a); }, a);
const state = () => page.evaluate(() => {
  const g = window.bump.game;
  return { t: g.time, over: g.over, scores: window.bump.renderer.heist.vaults.map((v) => v.score) };
});
// Fast-forward to just before the first frame (the camera settles on the way).
const speed = plan.ff ?? 6;
await page.evaluate((s) => { window.bump.game.speed = s; }, speed);
for (;;) {
  const s = await state();
  if (s.t >= plan.from - 0.6 || s.over) break;
  await page.evaluate((dt) => window.__film.step(dt), DT);
}
await page.evaluate(() => { window.bump.game.speed = 1; });
for (let i = 0; i < 36; i++) await page.evaluate((dt) => window.__film.step(dt), DT);

const log = [];
const every = plan.every ?? 1;
let n = 0;
let k = 0;
let overFrames = 0;
for (;;) {
  const s0 = await state();
  const ci = await direct(s0.t);
  if (ci >= 0 && ci !== capOn) {
    capOn = ci;
    capA = 0;
  }
  capA = ci >= 0 ? Math.min(1, capA + 1 / 12) : Math.max(0, capA - 1 / 12);
  if (ci < 0 && capA === 0) capOn = -1;
  await fade(capA * capA * (3 - 2 * capA));
  await page.evaluate((dt) => window.__film.step(dt), DT);
  const s = await state();
  // Stop at `to`, or `tail` seconds after the final whistle (watch mode restarts after 5 s).
  if (s.over) overFrames++;
  if (s.t > plan.to || overFrames > (plan.tail ?? 0) * 60) break;
  if (k++ % every === 0) {
    const name = `f${String(n++).padStart(5, '0')}.jpg`;
    await page.screenshot({ path: `${plan.out}/${name}`, type: 'jpeg', quality: 94 });
    log.push({ f: name, ...s });
  }
}
// Run the rest of the match (for the parity check against the scan).
await page.evaluate(() => { window.bump.game.speed = 8; });
for (let i = 0; i < 4000 && !(await state()).over; i++) await page.evaluate((dt) => window.__film.step(dt), DT);
const end = await state();
writeFileSync(`${plan.out}/log.json`, JSON.stringify({ end, frames: log }));
console.log(`frames ${n} · final scores ${JSON.stringify(end.scores)} · errors: ${errors.length ? errors.join('\n') : 'none'}`);
await browser.close();
