// Evolution panel: live run stats, trend charts, generation browser,
// highlight replays, and "play / watch the champions".

import { portrait } from './arms.js';
import { TRIBES, NOVA_TRIBE, NOVA_COLORS, CREWS, decodeWeights } from './sim.js';

// Runs on disk, by season. Season 1 (open arena, turbo only) is finished; season 2 is live.
const SEASONS = [
  { run: 's2', label: 'S2', blurb: 'Season 2 · obstacles, items, blasts, openings (finished at gen 21k; NOVA trains now)', done: true },
  { run: 'main', label: 'S1', blurb: 'Season 1 · open arena, turbo only (finished)' },
];
let RUN = 's2';

const METRICS = [
  { key: 'fit', label: 'Fitness', note: 'mean fitness per tribe. It is relative to opponents (who evolve too), so a flat line is normal', fmt: (v) => v.toFixed(0) },
  { key: 'bench_win', label: 'vs bots', note: "each tribe's champion alone against 9 scripted bots: win rate (10% = chance)", bench: 'win', fmt: (v) => `${Math.round(v * 100)}%` },
  { key: 'dmg', label: 'Damage', note: 'damage dealt per match', fmt: (v) => v.toFixed(0) },
  { key: 'kos', label: 'KOs', note: 'knockouts per car per match', fmt: (v) => v.toFixed(2) },
  { key: 'rear', label: 'Rear hits', note: 'share of damaging hits that land on the back (vs the side)', fmt: (v) => `${Math.round(v * 100)}%` },
  { key: 'turbo_pm', label: 'Turbo', note: 'turbos fired per minute alive', fmt: (v) => v.toFixed(1) },
  { key: 'clash_pm', label: 'Clashes', note: 'bumper-to-bumper clashes per minute alive', fmt: (v) => v.toFixed(2) },
  { key: 'speed', label: 'Speed', note: 'average speed (top speed 14, turbo ~24)', fmt: (v) => v.toFixed(1) },
  { key: 'surv', label: 'Survival', note: 'seconds alive per match', fmt: (v) => v.toFixed(0) },
  { key: 'mixed_win', label: 'Tribe wars', note: 'share of cross-tribe matches won by each tribe', fmt: (v) => `${Math.round(v * 100)}%` },
  { key: 'len', label: 'Match len', note: 'average match length in seconds (all tribes)', global: true, fmt: (v) => v.toFixed(0) },
  { key: 'bot_win', label: 'Bots win', note: 'in matches with scripted bots mixed in: how often a bot wins (falls as the population gets good)', global: true, s2: true, fmt: (v) => `${Math.round(v * 100)}%` },
  { key: 'hidden', label: 'Hiding', note: 'share of time no rival can see the car (obstacles block sight)', s2: true, fmt: (v) => `${Math.round(v * 100)}%` },
  { key: 'pick_pm', label: 'Pickups', note: 'pickups collected per minute alive', s2: true, fmt: (v) => v.toFixed(2) },
  { key: 'stuns', label: 'Stuns', note: 'stun-puck hits landed per match', s2: true, fmt: (v) => v.toFixed(2) },
  { key: 'blasts', label: 'Blasts', note: 'blasts used per match (2 available)', s2: true, fmt: (v) => v.toFixed(2) },
  { key: 'obst_pm', label: 'Crashes', note: 'hard hits on obstacles per minute alive (lower = better driving)', s2: true, fmt: (v) => v.toFixed(1) },
  { key: 'pushed', label: 'Push-outs', note: 'rivals pushed out through an opening, per car per match', s2: true, fmt: (v) => v.toFixed(3) },
  { key: 'fell', label: 'Falls', note: 'share of cars that fell out through an opening (lower = better edge control)', s2: true, fmt: (v) => `${(v * 100).toFixed(1)}%` },
  { key: 'heal', label: 'Repairs', note: 'hull repaired per match (kits + self-repair when left alone)', s2: true, fmt: (v) => v.toFixed(0) },
];

async function api(path) {
  const r = await fetch(`/api/${path}${path.includes('?') ? '&' : '?'}run=${RUN}`);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}

const fmtInt = (n) => Math.round(n).toLocaleString('en-US');
const fmtBig = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(0)}k` : `${n}`);
const fmtDur = (s) => {
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : `${m}m`;
};
const tribe = (t) => TRIBES[t % TRIBES.length];

export class EvoPanel {
  constructor(handlers) {
    this.h = handlers;
    this.el = document.getElementById('evo');
    this.chart = document.getElementById('evo-chart');
    this.metric = METRICS.find((m) => m.key === 'bench_win'); // fitness is relative, so it stays flat
    this.stats = null;
    this.gen = -1;
    this.genLine = null;
    this.hover = null;
    this.open_ = false;
    this.timer = null;

    const $ = (id) => document.getElementById(id);
    const grid = $('evo-metrics');
    const pick = (m) => {
      this.metric = m;
      this.syncChips();
      this.drawChart();
    };
    for (const m of METRICS) {
      const b = document.createElement('button');
      b.textContent = m.label;
      b.title = m.note;
      b.onclick = () => {
        pick(m);
        grid.classList.add('hidden');
        $('m-name').classList.remove('open');
        b.blur();
      };
      m.el = b;
      grid.appendChild(b);
    }
    const step = (d) => {
      const list = this.visibleMetrics();
      const k = list.indexOf(this.metric);
      pick(list[(k + d + list.length) % list.length]);
    };
    $('m-prev').onclick = (e) => {
      e.currentTarget.blur();
      step(-1);
    };
    $('m-next').onclick = (e) => {
      e.currentTarget.blur();
      step(1);
    };
    $('m-name').onclick = (e) => {
      e.currentTarget.blur();
      e.currentTarget.classList.toggle('open', grid.classList.toggle('hidden') === false);
    };
    this.syncChips();

    // Collapsible sections; which ones are shut is remembered.
    const shut = new Set(JSON.parse(localStorage.getItem('bump.evo.shut') ?? '[]'));
    for (const sec of this.el.querySelectorAll('.sec')) {
      sec.classList.toggle('shut', shut.has(sec.dataset.sec));
      sec.querySelector('h3').onclick = (e) => {
        if (e.target.closest('button')) return;
        const now = sec.classList.toggle('shut');
        if (now) shut.add(sec.dataset.sec);
        else shut.delete(sec.dataset.sec);
        localStorage.setItem('bump.evo.shut', JSON.stringify([...shut]));
        if (!now && sec.dataset.sec === 'trend') this.drawChart();
      };
    }

    $('evo-close').onclick = () => this.h.onClose();
    $('gen-prev').onclick = () => this.select(this.gen - 1);
    $('gen-next').onclick = () => this.select(this.gen + 1);
    $('gen-latest').onclick = () => this.select(this.stats?.latest ?? 0);
    $('gen-num').onchange = (e) => this.select(parseInt(e.target.value, 10) || 0);
    $('gen-slider').oninput = (e) => this.select(parseInt(e.target.value, 10) || 0, true);
    $('gen-slider').onchange = (e) => this.select(parseInt(e.target.value, 10) || 0);
    $('evo-random').onclick = () => this.playRandom();
    $('evo-play').onclick = () => this.champs('play');
    $('evo-watch').onclick = () => this.champs('watch');
    $('nova-watch').onclick = () => this.nova('watch');
    $('nova-play').onclick = () => this.nova('play');
    this.archive = localStorage.getItem('bump.evo.archive') === '1';
    this.syncArchive();
    $('arch-h').onclick = async (e) => {
      e.currentTarget.blur();
      this.archive = !this.archive;
      localStorage.setItem('bump.evo.archive', this.archive ? '1' : '0');
      this.syncArchive();
      if (this.archive) {
        await this.refresh();
        if (this.gen < 0 && this.stats) await this.select(this.stats.latest);
      }
    };
    $('hx-watch').onclick = () => this.heist('watch');
    $('hx-play').onclick = () => this.heist('play');
    this.hxPick = Number(localStorage.getItem('bump.hx.pick') ?? 0) || 0;
    for (const id of ['gen-prev', 'gen-next', 'gen-latest', 'evo-random', 'evo-play', 'evo-watch', 'evo-close', 'nova-watch', 'nova-play', 'hx-watch', 'hx-play']) {
      $(id).addEventListener('click', (e) => e.currentTarget.blur());
    }

    this.chart.addEventListener('mousemove', (e) => {
      this.hover = this.genAt(e.offsetX);
      this.drawChart();
    });
    this.chart.addEventListener('mouseleave', () => {
      this.hover = null;
      this.drawChart();
    });
    this.chart.addEventListener('click', (e) => {
      const g = this.genAt(e.offsetX);
      if (g != null) this.select(g);
    });
    addEventListener('resize', () => this.open_ && this.archive && this.drawChart());
  }

  syncArchive() {
    document.getElementById('arch-body').hidden = !this.archive;
    document.querySelector('.arch').classList.toggle('open', this.archive);
  }

  /** Is the evolution API reachable (i.e. served by tools/serve.py with a run)? */
  async probe() {
    try {
      const { runs } = await api('runs');
      this.seasons = SEASONS.filter((se) => runs.some((r) => r.name === se.run));
      if (!this.seasons.length) return false;
      RUN = this.seasons[0].run;
      this.info = await api('info');
      if (this.info.latest < 0 && this.seasons.length > 1) {
        RUN = this.seasons[1].run;
        this.info = await api('info');
      }
      this.renderSeasons();
      return this.info.latest >= 0;
    } catch {
      return false;
    }
  }

  renderSeasons() {
    const el = document.getElementById('evo-seasons');
    if (!el) return;
    el.innerHTML = '';
    for (const se of this.seasons ?? []) {
      const b = document.createElement('button');
      b.className = se.run === RUN ? 'on' : '';
      b.textContent = se.label;
      b.title = se.blurb;
      b.onclick = () => {
        b.blur();
        this.switchSeason(se.run);
      };
      el.appendChild(b);
    }
  }

  async switchSeason(run) {
    if (run === RUN) return;
    RUN = run;
    this.renderSeasons();
    this.info = await api('info');
    this.stats = null;
    this.gen = -1;
    this.genLine = null;
    if (this.metric.s2 && this.info.sim < 2) this.metric = METRICS.find((m) => m.key === 'bench_win');
    this.syncChips();
    await this.refresh();
    if (this.stats) await this.select(this.stats.latest);
    try {
      const { gen, cars } = await this.latestChamps();
      this.h.onWatch({ cars, label: `gen ${gen.toLocaleString('en-US')} champions`, sim: this.info.sim });
    } catch {}
  }

  isOpen() {
    return this.open_;
  }

  width() {
    return this.open_ && innerWidth > 820 ? this.el.offsetWidth + 10 : 0;
  }

  async open() {
    this.open_ = true;
    this.el.classList.remove('hidden');
    await this.refresh();
    if (this.archive && this.gen < 0 && this.stats) await this.select(this.stats.latest);
    clearInterval(this.timer);
    this.timer = setInterval(() => this.refresh(), 30000);
  }

  close() {
    this.open_ = false;
    this.el.classList.add('hidden');
    clearInterval(this.timer);
  }

  /** Temporarily hide (while playing) without forgetting state. */
  hide() {
    this.el.classList.add('hidden');
  }

  show() {
    if (this.open_) this.el.classList.remove('hidden');
  }

  async refresh() {
    this.refreshHeist();
    if (!this.archive) return;
    try {
      this.stats = await api('stats?max=600');
    } catch (e) {
      document.getElementById('evo-live').textContent = `can't load stats: ${e.message}`;
      return;
    }
    const s = this.stats;
    const mps = s.recent_secs > 0 ? s.recent_matches / s.recent_secs : 0;
    // Season 2 ended when NOVA took over the VM: no MLP season is live any more.
    const live = RUN === this.seasons?.[0]?.run && !this.seasons[0].done;
    const el = document.getElementById('evo-live');
    const rate = mps >= 1e3 ? `${(mps / 1e3).toFixed(1)}k` : fmtInt(mps);
    el.innerHTML = `<span class="dot${live ? '' : ' off'}"></span><b>G${fmtInt(s.latest)}</b> · ${live ? `${rate}/s` : 'done'}`;
    el.title = `${fmtInt(s.matches_total)} matches over ${fmtDur(s.elapsed)}${live ? ' · 32-core VM, synced every 5 min' : ' · finished'} · every match replays exactly`;
    const slider = document.getElementById('gen-slider');
    slider.max = s.latest;
    if (this.gen >= 0) slider.value = this.gen;
    this.drawTribes();
    this.drawChart();
    this.refreshNova();
  }

  async refreshNova() {
    try {
      const r = await fetch('/api/nova');
      if (!r.ok) throw new Error(r.statusText);
      this.novaInfo = await r.json();
    } catch {
      return;
    }
    const n = this.novaInfo;
    const b = n.boards.slice(-6);
    const avg = (k) => (b.length ? b.reduce((s, x) => s + x[k], 0) / b.length : NaN);
    const pct = (v) => (Number.isFinite(v) ? `${Math.round(v * 100)}%` : '–');
    const vsHeld = avg('wins_vs_heldout');
    const edge = avg('win') - avg('heldout');
    const vsStart = avg('wins_vs_g0');
    document.getElementById('nova-gen').textContent = n.latest ? `G${fmtInt(n.latest)}` : 'imitation';
    document.getElementById('nova-stats').innerHTML = [
      [pct(vsHeld), 'vs champs', 'share of the wins when NOVA meets a held-out gen-21k champion (50% = even). Last 6 league checks', vsHeld > 0.5],
      [Number.isFinite(edge) ? `${edge >= 0 ? '+' : ''}${Math.round(edge)}` : '–', 'rating', 'win rating minus the held-out champions\' mean (400 = 10:1 odds)', edge > 0],
      [pct(vsStart), 'vs its start', 'share of the wins against its own imitation-learned starting point (50% = no progress)', vsStart > 0.5],
    ].map(([v, l, t, up]) => `<div title="${t}"><b class="${up ? 'up' : ''}">${v}</b><span>${l}</span></div>`).join('');
    this.drawNovaChart();
  }

  drawNovaChart() {
    const cv = document.getElementById('nova-chart');
    const bs = this.novaInfo?.boards ?? [];
    const dpr = devicePixelRatio || 1;
    const w = cv.clientWidth;
    const h = cv.clientHeight;
    if (!w) return;
    cv.width = w * dpr;
    cv.height = h * dpr;
    const ctx = cv.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.fillStyle = 'rgba(255,255,255,.03)';
    ctx.fillRect(0, 0, w, h);
    const lo = 0.4;
    const hi = 0.6;
    const y = (v) => h - ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * h;
    ctx.strokeStyle = 'rgba(255,255,255,.18)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, y(0.5));
    ctx.lineTo(w, y(0.5));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#6c768a';
    ctx.font = '700 8px ui-monospace, monospace';
    ctx.fillText('EVEN', 3, y(0.5) - 3);
    if (bs.length < 2) {
      ctx.fillText(bs.length ? 'first league check done' : 'waiting for the first league check', 3, h - 4);
      return;
    }
    // Rolling mean over 5 checks (each is ~1,000 meetings, about ±1.5%).
    const sm = bs.map((_, i) => {
      const s = bs.slice(Math.max(0, i - 4), i + 1);
      return s.reduce((a, x) => a + x.wins_vs_heldout, 0) / s.length;
    });
    const g0 = bs[0].gen;
    const g1 = bs[bs.length - 1].gen;
    const x = (g) => ((g - g0) / Math.max(1, g1 - g0)) * (w - 2) + 1;
    ctx.strokeStyle = '#ff3fa4';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    bs.forEach((bd, i) => (i ? ctx.lineTo(x(bd.gen), y(sm[i])) : ctx.moveTo(x(bd.gen), y(sm[i]))));
    ctx.stroke();
    ctx.fillStyle = '#8f9ab0';
    ctx.textAlign = 'right';
    ctx.fillText(`${Math.round(sm[sm.length - 1] * 1000) / 10}%`, w - 3, 10);
    ctx.textAlign = 'left';
  }

  // ---------- HEIST crews (season 3) ----------

  async refreshHeist() {
    // The training server's live crews, else the frozen champions shipped with the page.
    const get = async (url) => {
      const r = await fetch(url);
      if (!r.ok) throw new Error(r.statusText);
      return r.json();
    };
    try {
      this.hx = await get(`/api/heist${this.hxRun ? `?run=${this.hxRun}` : ''}`);
    } catch {
      try {
        this.hx = this.hxFrozen ??= await get('champions/heist.json');
      } catch {
        return null;
      }
    }
    const h = this.hx;
    const $ = (id) => document.getElementById(id);
    const armed = h.run === 'arms';
    $('hx-runs').hidden = !(h.runs?.length > 1);
    for (const b of $('hx-runs').children) {
      b.classList.toggle('on', b.dataset.run === h.run);
      b.onclick = async () => {
        b.blur();
        this.hxRun = b.dataset.run;
        await this.refreshHeist();
        this.heist('watch');
      };
    }
    const rate = h.mps >= 1 ? ` · ${Math.round(h.mps)}/s` : '';
    const live = h.mps > 0;
    $('hx-live').innerHTML = h.lineages.length
      ? `<span class="dot${live ? '' : ' off'}"></span><b>${armed ? 'ARMS' : 'HEIST'} G${fmtInt(h.latest)}</b>${rate}`
      : 'HEIST · not started';
    $('hx-live').title = 'four crew lineages co-evolving on the 32-core VM, synced every 5 min';
    // Crew cards: recent banked loot per match (training matches), KOs and steals.
    const last = h.series.slice(-Math.max(1, Math.ceil(h.series.length / 20)));
    const mean = (l, k) => (last.length ? last.reduce((a, x) => a + (x.L[l]?.[k] ?? 0), 0) / last.length : 0);
    const board = h.boards[h.boards.length - 1];
    $('hx-crews').innerHTML = h.lineages
      .map((ln) => {
        const l = ln.id;
        const c = CREWS[l % CREWS.length];
        const vsBots = board?.L[l] ? ` · ${Math.round(board.L[l].bots * 100)}% vs bots` : '';
        // Remix: banked per map (last ~20 generations); the card names its best and worst map.
        const pm = (h.maps?.[l] ?? []).map((v, m) => ({ v, m })).filter((x) => x.v != null);
        pm.sort((a, b) => b.v - a.v);
        const nm = (m) => (h.map_names?.[m] ?? '').toUpperCase();
        const perMap = pm.length ? ` Per map: ${pm.map((x) => `${nm(x.m).toLowerCase()} ${x.v.toFixed(1)}`).join(', ')}.` : '';
        const tip = `${c.name}: one shared brain for all three cars. Banked ${mean(l, 'own').toFixed(2)}/match, ${mean(l, 'kos').toFixed(2)} KOs, ${mean(l, 'steals').toFixed(2)} steals, ${mean(l, 'copush').toFixed(1)} s co-pushing the Core${vsBots}.${perMap} Click to pick the crew you join.`;
        const best = pm.length > 1 ? `<span class="mp">▲ ${nm(pm[0].m)}</span><span class="mp lo">▼ ${nm(pm[pm.length - 1].m)}</span>` : '';
        return `<div class="hx-crew${l === this.hxPick ? ' on' : ''}" data-l="${l}" style="--c:${c.color}" title="${tip}"><i>${c.name}</i><b>${mean(l, 'own').toFixed(2)}</b><span>banked</span><span>${mean(l, 'kos').toFixed(1)} KO</span>${ln.bodies ? '' : best}</div>`;
      })
      .join('');
    for (const el of $('hx-crews').querySelectorAll('.hx-crew')) {
      el.onclick = () => {
        this.hxPick = Number(el.dataset.l);
        localStorage.setItem('bump.hx.pick', String(this.hxPick));
        this.refreshHeistPick();
      };
    }
    const sim = this.h.sim?.();
    const dressed = h.lineages.filter((ln) => ln.bodies);
    $('hx-kits').hidden = !dressed.length || !sim;
    $('hx-kits').innerHTML = dressed.map((ln) => `<canvas title="${CREWS[ln.id % CREWS.length].name}'s three bodies, arms at rest"></canvas>`).join('');
    if (sim && this.open_) dressed.forEach((ln, i) => portrait($('hx-kits').children[i], sim, ln.bodies, CREWS[ln.id % CREWS.length].color));
    // Stolen parts that earned their place.
    const st = (h.steals ?? []).slice().reverse();
    $('hx-steals').hidden = !st.length;
    $('hx-steals').innerHTML = st
      .map((s) => {
        const from = new Set(s.kit.flatMap((p) => p.filter((_, i) => i % 10 === 9)).filter((x) => x >= 0 && x !== s.L));
        const whose = [...from].map((x) => CREWS[x % CREWS.length].name).join(', ');
        return `<div style="--c:${CREWS[s.L % CREWS.length].color}"><em>G${fmtInt(s.gen)}</em><b>${CREWS[s.L % CREWS.length].name}</b> stole a part from ${whose || 'a rival'}</div>`;
      })
      .join('');
    this.refreshHeistPick();
    const disc = h.discoveries.slice().reverse();
    $('hx-disc').innerHTML = disc.length
      ? disc
          .map((d) => {
            if (d.lineage < 0) return `<li class="era" title="${d.desc}"><em>G${fmtInt(d.gen)}</em><span><b>REMIX</b>${d.desc}</span></li>`;
            const c = CREWS[d.lineage % CREWS.length];
            return `<li style="--c:${c.color}" title="${d.desc}"><em>G${fmtInt(d.gen)}</em><span><b>${c.name}</b>${d.title}</span></li>`;
          })
          .join('')
      : `<li class="none">Nothing yet. The crews started from random brains: watch for the first loot banked, the first raid, a guard at the door, two cars pushing the Core together, or a meaning for the roof lights.</li>`;
    this.drawHeistChart();
    return h;
  }

  refreshHeistPick() {
    const el = document.getElementById('hx-pick');
    const c = CREWS[this.hxPick % CREWS.length];
    el.textContent = c.name;
    el.style.color = '';
    for (const card of document.querySelectorAll('.hx-crew')) card.classList.toggle('on', Number(card.dataset.l) === this.hxPick);
  }

  drawHeistChart() {
    const cv = document.getElementById('hx-chart');
    const se = this.hx?.series ?? [];
    const dpr = devicePixelRatio || 1;
    const w = cv.clientWidth;
    const h = cv.clientHeight;
    if (!w) return;
    cv.width = w * dpr;
    cv.height = h * dpr;
    const ctx = cv.getContext('2d');
    ctx.scale(dpr, dpr);
    ctx.fillStyle = 'rgba(255,255,255,.03)';
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = '#6c768a';
    ctx.font = '700 8px ui-monospace, monospace';
    if (se.length < 2) {
      ctx.fillText('waiting for generations', 3, h - 4);
      return;
    }
    const nL = se[0].L.length;
    // Smooth over ~1/30 of the run so the trend reads through the match noise.
    const k = Math.max(1, Math.round(se.length / 30));
    const sm = (l) =>
      se.map((_, i) => {
        const s = se.slice(Math.max(0, i - k + 1), i + 1);
        return s.reduce((a, x) => a + x.L[l].own, 0) / s.length;
      });
    const lines = Array.from({ length: nL }, (_, l) => sm(l));
    const top = Math.max(0.5, ...lines.flat()) * 1.1;
    const g0 = se[0].gen;
    const g1 = se[se.length - 1].gen;
    const x = (g) => ((g - g0) / Math.max(1, g1 - g0)) * (w - 2) + 1;
    const y = (v) => h - 2 - (v / top) * (h - 12);
    for (let l = 0; l < nL; l++) {
      ctx.strokeStyle = CREWS[l % CREWS.length].color;
      ctx.lineWidth = 1.4;
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      lines[l].forEach((v, i) => (i ? ctx.lineTo(x(se[i].gen), y(v)) : ctx.moveTo(x(se[i].gen), y(v))));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    // Discoveries as ticks along the bottom.
    for (const d of this.hx.discoveries) {
      if (d.gen < g0) continue;
      if (d.lineage < 0) {
        // The remix: a dashed line across the chart where the rules changed.
        ctx.strokeStyle = 'rgba(255,211,110,0.55)';
        ctx.setLineDash([2, 2]);
        ctx.beginPath();
        ctx.moveTo(x(d.gen) + 0.5, 0);
        ctx.lineTo(x(d.gen) + 0.5, h);
        ctx.stroke();
        ctx.setLineDash([]);
        continue;
      }
      ctx.fillStyle = CREWS[d.lineage % CREWS.length].color;
      ctx.fillRect(x(d.gen) - 1, h - 5, 2, 5);
    }
    ctx.fillStyle = '#8f9ab0';
    ctx.fillText('LOOT BANKED / MATCH', 3, 9);
    ctx.textAlign = 'right';
    ctx.fillText(top.toFixed(1), w - 3, 9);
    ctx.textAlign = 'left';
  }

  /** Evolved crews: watch three lineages, or join the picked one. */
  async heist(kind) {
    try {
      const h = this.hx ?? (await this.refreshHeist());
      if (!h?.lineages?.length) throw new Error('no HEIST run synced yet');
      const ls = h.lineages.slice();
      for (let i = ls.length - 1; i > 0; i--) {
        const k = Math.floor(Math.random() * (i + 1));
        [ls[i], ls[k]] = [ls[k], ls[i]];
      }
      // Three crews, or (about a third of the time, as in training) all four lineages at once.
      const nc = ls.length >= 4 && Math.random() < 0.3 ? 4 : 3;
      let trio = ls.slice(0, nc);
      if (kind === 'play') {
        const me = h.lineages.find((l) => l.id === this.hxPick) ?? h.lineages[0];
        trio = [me, ...ls.filter((l) => l !== me).slice(0, nc - 1)];
      }
      const brains = trio.map((l) => ({ w: decodeWeights(l.w), tag: `G${l.gen}`, bodies: l.bodies }));
      const ids = trio.map((l) => l.id);
      const label = `HEIST crews · gen ${fmtInt(h.latest)} · ${trio.map((l) => CREWS[l.id % CREWS.length].name).join(' vs ')}`;
      this.h.onHeist({ kind, brains, ids, label });
    } catch (e) {
      alert(`Could not load the crews: ${e.message}`);
    }
  }

  /** NOVA against the gen-21k champions (season 2). */
  async nova(kind) {
    try {
      const n = this.novaInfo ?? (await (await fetch('/api/nova')).json());
      const r = await fetch('/api/champs?run=s2&top=2');
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.statusText);
      const w = decodeWeights(n.w);
      const nova = (k) => Array.from({ length: k }, (_, i) => ({ name: 'NOVA', tribe: NOVA_TRIBE, w, attn: true, color: NOVA_COLORS[i % NOVA_COLORS.length] }));
      const champs = j.champs.map((c) => ({ name: c.car.name, tribe: c.car.tribe, w: decodeWeights(c.car.w) }));
      const shuffle = (a) => {
        for (let i = a.length - 1; i > 0; i--) {
          const k = Math.floor(Math.random() * (i + 1));
          [a[i], a[k]] = [a[k], a[i]];
        }
        return a;
      };
      const best = (per) => champs.slice(0, 4 * per); // ranked: every tribe's #1, then every #2
      const cars = kind === 'play' ? shuffle([...nova(5), ...best(1)]) : shuffle([...nova(4), ...best(2)]);
      const label = `NOVA ${n.latest ? `gen ${fmtInt(n.gen)}` : '(imitation)'} vs gen ${fmtInt(j.gen)} champions`;
      if (kind === 'play') this.h.onPlay({ cars, label, sim: 2 });
      else this.h.onWatch({ cars, label, sim: 2 });
    } catch (e) {
      alert(`Could not load NOVA: ${e.message}`);
    }
  }

  drawTribes() {
    const s = this.stats;
    const el = document.getElementById('evo-tribes');
    const last = s.gens.length - 1;
    const bl = s.bench.gens.length - 1;
    const rows = s.islands.map((isl, i) => [isl.fit[last] ?? 0, isl.mixed_win[last] ?? 0, bl >= 0 ? s.bench.islands[i]?.win[bl] ?? 0 : 0]);
    const best = [0, 1, 2].map((c) => Math.max(...rows.map((r) => r[c])));
    el.innerHTML = rows
      .map((r, i) => {
        const t = tribe(i);
        const cell = (c, txt) => `<span class="num${rows.length > 1 && r[c] === best[c] ? ' lead' : ''}">${txt}</span>`;
        return `<div class="tribe" title="champion: ${s.names[i] ?? '?'}"><i style="--c:${t.color}"></i><b style="--c:${t.color}">${t.name}</b><span class="champ">${s.names[i] ?? ''}</span>${cell(0, r[0].toFixed(0))}${cell(1, `${Math.round(r[1] * 100)}%`)}${cell(2, `${Math.round(r[2] * 100)}%`)}</div>`;
      })
      .join('');
  }

  visibleMetrics() {
    const v2 = (this.info?.sim ?? 2) >= 2;
    return METRICS.filter((m) => !m.s2 || v2);
  }

  syncChips() {
    const vis = this.visibleMetrics();
    for (const m of METRICS) {
      m.el?.classList.toggle('on', m === this.metric);
      if (m.el) m.el.hidden = !vis.includes(m);
    }
    const n = document.getElementById('m-name');
    n.textContent = this.metric.label;
    n.title = `${this.metric.note} · click for all stats`;
  }

  series() {
    const s = this.stats;
    if (!s) return { xs: [], lines: [] };
    const m = this.metric;
    if (m.bench) {
      return { xs: s.bench.gens, lines: s.bench.islands.map((isl, i) => ({ color: tribe(i).color, ys: isl[m.bench] })) };
    }
    if (m.global) return { xs: s.gens, lines: [{ color: '#e8edf7', ys: s.global[m.key] }] };
    return { xs: s.gens, lines: s.islands.map((isl, i) => ({ color: tribe(i).color, ys: isl[m.key] })) };
  }

  chartBox() {
    const r = this.chart.getBoundingClientRect();
    return { w: r.width, h: r.height, l: 30, r: 4, t: 6, b: 14 };
  }

  genAt(px) {
    const { xs } = this.series();
    if (!xs.length) return null;
    const b = this.chartBox();
    const x0 = xs[0];
    const x1 = Math.max(xs[xs.length - 1], x0 + 1);
    const g = Math.round(x0 + ((px - b.l) / (b.w - b.l - b.r)) * (x1 - x0));
    return Math.max(0, Math.min(this.stats.latest, g));
  }

  drawChart() {
    const c = this.chart;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const b = this.chartBox();
    if (b.w < 10) return;
    c.width = Math.round(b.w * dpr);
    c.height = Math.round(b.h * dpr);
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, b.w, b.h);
    const { xs, lines } = this.series();
    if (xs.length < 1) {
      ctx.fillStyle = 'rgba(200,210,230,0.4)';
      ctx.font = '600 11px ui-sans-serif, -apple-system, sans-serif';
      ctx.fillText('no data yet', b.l, b.h / 2);
      return;
    }
    let lo = Infinity;
    let hi = -Infinity;
    for (const l of lines) for (const y of l.ys) {
      lo = Math.min(lo, y);
      hi = Math.max(hi, y);
    }
    if (hi - lo < 1e-6) {
      hi += 1;
      lo -= 1;
    }
    const pad = (hi - lo) * 0.08;
    lo -= pad;
    hi += pad;
    const x0 = xs[0];
    const x1 = Math.max(xs[xs.length - 1], x0 + 1);
    const X = (g) => b.l + ((g - x0) / (x1 - x0)) * (b.w - b.l - b.r);
    const Y = (v) => b.t + (1 - (v - lo) / (hi - lo)) * (b.h - b.t - b.b);

    ctx.font = '600 9px ui-monospace, Menlo, monospace';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (let k = 0; k <= 3; k++) {
      const v = lo + ((hi - lo) * k) / 3;
      const y = Y(v);
      ctx.strokeStyle = 'rgba(255,255,255,0.06)';
      ctx.beginPath();
      ctx.moveTo(b.l, y);
      ctx.lineTo(b.w - b.r, y);
      ctx.stroke();
      ctx.fillStyle = 'rgba(200,210,230,0.45)';
      ctx.fillText(this.metric.fmt(v), b.l - 5, y);
    }
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText(`G${fmtBig(x0)}`, b.l, b.h - 2);
    ctx.textAlign = 'right';
    ctx.fillText(`G${fmtBig(x1)}`, b.w - b.r, b.h - 2);

    ctx.lineJoin = 'round';
    ctx.lineWidth = 1.4;
    for (const l of lines) {
      ctx.strokeStyle = l.color;
      ctx.beginPath();
      l.ys.forEach((y, i) => (i ? ctx.lineTo(X(xs[i]), Y(y)) : ctx.moveTo(X(xs[i]), Y(y))));
      if (xs.length === 1) ctx.arc(X(xs[0]), Y(l.ys[0]), 2, 0, Math.PI * 2);
      ctx.stroke();
    }

    const mark = (g, style, dash) => {
      if (g == null || g < x0 || g > x1) return;
      ctx.strokeStyle = style;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ctx.moveTo(X(g), b.t);
      ctx.lineTo(X(g), b.h - b.b);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    mark(this.gen, 'rgba(255,255,255,0.55)', [3, 3]);
    if (this.hover != null) {
      mark(this.hover, 'rgba(255,255,255,0.25)', []);
      // Nearest sample values at the hovered generation.
      let j = 0;
      while (j < xs.length - 1 && xs[j + 1] <= this.hover) j++;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      const tx = Math.min(X(this.hover) + 6, b.w - 44);
      ctx.fillStyle = 'rgba(232,237,247,0.85)';
      ctx.fillText(`G${fmtInt(this.hover)}`, tx, b.t);
      lines.forEach((l, i) => {
        ctx.fillStyle = l.color;
        ctx.fillText(this.metric.fmt(l.ys[j]), tx, b.t + 11 + i * 10);
      });
    }
  }

  async select(g, quick = false) {
    if (!this.stats) return;
    g = Math.max(0, Math.min(this.stats.latest, g | 0));
    this.gen = g;
    document.getElementById('gen-num').value = g;
    document.getElementById('gen-slider').value = g;
    document.getElementById('gen-latest').classList.toggle('on', g === this.stats.latest);
    this.drawChart();
    if (quick) return;
    const hl = document.getElementById('evo-hl');
    hl.innerHTML = '<div class="muted">loading…</div>';
    try {
      this.genLine = await api(`gen?g=${g}`);
    } catch (e) {
      hl.innerHTML = `<div class="muted">${e.message}</div>`;
      return;
    }
    if (this.gen !== g) return;
    const L = this.genLine;
    hl.innerHTML = '';
    for (const m of L.hl) {
      const row = document.createElement('button');
      row.className = 'hl-row';
      const c = m.win_tribe >= 0 ? tribe(m.win_tribe).color : '#5b6478';
      const won = m.win_tribe >= 0 ? tribe(m.win_tribe).name : 'DRAW';
      const mins = `${Math.floor(m.len / 60)}:${String(Math.floor(m.len % 60)).padStart(2, '0')}`;
      row.title = `${m.n} cars · ${m.kos} KOs · ${mins}${m.mixed ? ' · tribe war' : ''} · ${m.win_tribe >= 0 ? `${won} won` : 'no winner'}`;
      row.innerHTML = `<span class="k">#${m.k}</span><span>${m.n}c ${m.kos}KO ${mins}${m.mixed ? '<em>WAR</em>' : ''}</span><span class="w" style="--c:${c}">${won}</span><i style="--c:${c}"></i>`;
      row.onclick = () => {
        row.blur();
        this.playMatch(g, m.k, `gen ${fmtInt(g)} · match #${m.k}${m.mixed ? ' · tribe war' : ''}`);
      };
      hl.appendChild(row);
    }
  }

  async playMatch(g, k, label) {
    try {
      const m = await api(`match?g=${g}&k=${k}`);
      const cars = m.cars.map((c) => (c.bot ? { bot: true } : { name: c.name, tribe: c.tribe, hof: c.hof, w: decodeWeights(c.w) }));
      this.h.onReplay({ seed: m.seed, cars, label: `${label} · replay`, sim: this.info.sim, rev: m.rev ?? 0 });
    } catch (e) {
      alert(`Could not load match: ${e.message}`);
    }
  }

  playRandom() {
    if (!this.genLine) return;
    const k = Math.floor(Math.random() * this.genLine.matches);
    this.playMatch(this.gen, k, `gen ${fmtInt(this.gen)} · match #${k}`);
  }

  async champs(kind) {
    try {
      const j = await api(`champs?g=${Math.max(0, this.gen)}&top=3`);
      const cars = j.champs.map((c) => ({ name: c.car.name, tribe: c.car.tribe, w: decodeWeights(c.car.w) }));
      const label = `gen ${fmtInt(j.gen)} champions`;
      if (kind === 'play') this.h.onPlay({ cars, label, sim: this.info.sim });
      else this.h.onWatch({ cars, label, sim: this.info.sim });
    } catch (e) {
      alert(`Could not load champions: ${e.message}`);
    }
  }

  /** Latest champions, for the panel's background brawl. */
  async latestChamps() {
    const j = await api('champs?top=3');
    return { gen: j.gen, sim: this.info.sim, cars: j.champs.map((c) => ({ name: c.car.name, tribe: c.car.tribe, w: decodeWeights(c.car.w) })) };
  }
}
