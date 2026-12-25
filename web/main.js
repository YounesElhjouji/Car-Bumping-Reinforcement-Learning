// Game loop: fixed 60 Hz sim steps, interpolated rendering, and the "juice"
// layer (hit-stop, slow-mo, shake) that reacts to sim events.
//
// Modes: attract (menu background), play, watch, replay (an exact replay of a
// match from the evolution run). Any mode can be populated with evolved brains.

import { loadSim, EV, EVENT_STRIDE, CAR_STRIDE, F, BRAINS, TRIBES, ITEM, CREWS, HEIST, MAPS } from './sim.js';
import { Renderer, carName } from './render.js';
import { Sfx } from './audio.js';
import { Input } from './input.js';
import { EvoPanel } from './evo.js';
import { setCrewIds, crewOf } from './heist.js';
import { Arms } from './arms.js';

const STEP = 1 / 60;
const hexRgb = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const YELLOW = hexRgb('#ffe14d');
const RED = [255, 70, 92];
const WHITE = [255, 255, 255];

const canvas = document.getElementById('game');
const menu = document.getElementById('menu');
const renderer = new Renderer(canvas);
const sfx = new Sfx();
const input = new Input();

// Season 2 is the live sim; season 1's frozen sim loads on demand for its replays.
const sims = {};
try {
  sims[2] = await loadSim('./sim.wasm');
} catch (e) {
  document.getElementById('loading').textContent = `failed to load sim: ${e.message}`;
  throw e;
}
async function ensureSim(v = 2) {
  if (!sims[v]) sims[v] = await loadSim(v === 1 ? './sim-v1.wasm' : './sim.wasm');
  return sims[v];
}
document.body.classList.add('ready');

let g = null;

// ---------- evolution panel ----------

const evo = new EvoPanel({
  sim: () => sims[2],
  onClose: () => closeEvo(),
  onReplay: async ({ seed, cars, label, sim, rev }) => {
    await ensureSim(sim);
    start('replay', { seed, cars, n: cars.length, label, from: 'evo', sim, rev });
  },
  onWatch: async ({ cars, label, sim }) => {
    await ensureSim(sim);
    start('watch', { cars, label, from: 'evo', sim });
  },
  onPlay: async ({ cars, label, sim }) => {
    await ensureSim(sim);
    evo.hide();
    start('play', { cars, label, from: 'evo', sim });
  },
  // Evolved HEIST crews: brains[k] (+ identity ids[k]) for slot k.
  onHeist: ({ kind, brains, ids, label }) => {
    // Three crews, or all four lineages at once (the remix plays both).
    if (kind === 'play') evo.hide();
    start(kind, { heist: true, brains, ids, label, from: 'evo', crews: brains.length });
  },
});
let evoAvailable = false;
Promise.all([evo.probe(), evo.refreshHeist()]).then(([ok, hx]) => {
  const live = !!hx?.lineages?.length;
  evoAvailable = ok || live;
  const btn = document.getElementById('btn-evo');
  btn.hidden = !evoAvailable;
  const gen = live ? hx.latest : evo.info?.latest;
  if (evoAvailable) document.getElementById('evo-gen-badge').textContent = live ? `crews · gen ${gen.toLocaleString('en-US')}` : `gen ${gen.toLocaleString('en-US')}`;
});

async function openEvo() {
  if (!evoAvailable) return;
  menu.classList.add('hidden');
  await evo.open();
  const hx = await evo.refreshHeist();
  if (hx?.lineages?.length) return evo.heist('watch');
  try {
    const { gen, cars, sim } = await evo.latestChamps();
    await ensureSim(sim);
    start('watch', { cars, label: `gen ${gen.toLocaleString('en-US')} champions`, from: 'evo', sim });
  } catch {
    renderer.insetRight = evo.width();
  }
}

function closeEvo() {
  evo.close();
  start('attract');
}

// ---------- game setup ----------

/**
 * opts.cars: evolved brains [{ name, tribe, w: Float32Array }]
 *   play:   you + 9 of them (cycled)   watch: 12 of them (cycled)   replay: exactly these, in order
 */
// HEIST map: -1 = whatever the seed picks, else an index into MAPS (kept across visits).
let mapPick = Number(localStorage.getItem('bump.map') ?? -1);
if (!(mapPick >= -1 && mapPick < MAPS.length)) mapPick = -1;
function showMap() {
  const el = document.getElementById('map-name');
  if (el) el.textContent = mapPick < 0 ? 'Random' : MAPS[mapPick].name.toLowerCase();
}
function nextMap() {
  mapPick = mapPick + 1 >= MAPS.length ? -1 : mapPick + 1;
  localStorage.setItem('bump.map', String(mapPick));
  showMap();
  sfx.unlock();
  sfx.pickup(ITEM.REPAIR, 0, 0.4);
}

function start(mode, opts = {}) {
  if (g) g.world.free();
  const player = mode === 'play';
  const seed = opts.seed ?? (Math.random() * 0xffffffff) >>> 0;
  const heist = opts.heist ?? mode === 'attract';
  const crews = opts.crews ?? 3;
  const per = opts.per ?? 3;
  const n = heist ? crews * per : opts.n ?? (player ? 10 : 12);
  const map = opts.map ?? mapPick;
  const world = heist ? sims[2].createHeist(seed, crews, per, player, map) : (sims[opts.sim ?? 2] ?? sims[2]).create(seed, n, player, opts.rev);

  let meta = null;
  setCrewIds(heist ? opts.ids : null);
  if (heist) {
    // Every seat is named by crew. opts.brains[k]: evolved weights for crew k (else its seats run the scripted crew bot).
    meta = [];
    for (let i = 0; i < n; i++) {
      const k = Math.floor(i / per);
      const crew = crewOf(k);
      const b = opts.brains?.[k];
      if (b && !(player && i === 0)) world.setHeist(i, b.w);
      if (b?.bodies) world.setBody(i, b.bodies[i % per]);
      const tag = b ? b.tag ?? 'EVO' : 'BOT';
      meta.push({ name: player && i === 0 ? 'YOU' : `${crew.name} ${(i % per) + 1}`, color: crew.color, crew: k, tag: player && i === 0 ? 'YOU' : tag, hx: !!b && !(player && i === 0) });
    }
  } else if (opts.cars?.length) {
    meta = [];
    const seats = world.cars();
    for (let i = 0; i < n; i++) {
      if (player && i === 0) {
        meta.push({ name: 'YOU', color: BRAINS[0].color });
        continue;
      }
      const c = mode === 'replay' ? opts.cars[i] : opts.cars[(i - (player ? 1 : 0)) % opts.cars.length];
      if (c.bot) {
        // A scripted bot the trainer mixed in: it keeps the brain the sim gave its seat.
        const b = BRAINS[seats[i * CAR_STRIDE + F.BRAIN] | 0] ?? BRAINS[1];
        meta.push({ name: `${b.name}·BOT`, color: '#8a93a6', bot: true });
        continue;
      }
      if (c.attn) world.setAttn(i, c.w);
      else world.setNet(i, c.w);
      meta.push({ name: c.name, color: c.color ?? TRIBES[c.tribe % TRIBES.length].color, tribe: c.tribe, attn: !!c.attn });
    }
    const total = {};
    const seen = {};
    for (const m of meta) total[m.name] = (total[m.name] ?? 0) + 1;
    for (const m of meta) {
      if (total[m.name] > 1) {
        seen[m.name] = (seen[m.name] ?? 0) + 1;
        m.name = `${m.name} ${seen[m.name]}`;
      }
    }
  }

  const curr = new Float32Array(world.cars());
  g = {
    mode, seed, world, n, curr, prev: curr.slice(), acc: 0, opts, meta,
    version: world.version, rev: world.rev ?? 0, shrinkEnd: world.version === 1 ? 80 : 90,
    label: opts.label, from: opts.from ?? 'menu',
    countdown: mode === 'attract' ? 0 : mode === 'play' ? 3.2 : 1.2,
    hitstop: 0, slowmo: 0, speed: 1,
    player: player ? 0 : -1,
    follow: player ? 0 : -1,
    followLostAt: -1,
    time: 0, arenaR: world.arenaR, arenaR0: world.arenaR0,
    arenaMin: Math.max(4.6, world.arenaR0 * 0.22),
    alive: world.alive, over: false, overT: 0, winner: -1,
    playerDead: false, place: 0,
    arms: world.arms().length ? new Arms((i) => crewOf(Math.floor(i / per))) : null,
    heist, viewR: heist ? HEIST.ARENA_R + 12.5 : undefined,
  };
  g.arms?.push(world.arms());
  if (g.from === 'evo' && mode !== 'play') evo.show();
  renderer.insetRight = g.from === 'evo' && mode !== 'play' ? evo.width() : 0;
  renderer.insetLeft = mode === 'attract' ? menuInset() : 0;
  renderer.reset(g);
  menu.classList.toggle('hidden', mode !== 'attract');
}

function restart() {
  // Replays keep their seed (same match); everything else gets a fresh one.
  const opts = { ...g.opts };
  if (g.mode !== 'replay') {
    delete opts.seed;
    delete opts.rev;
  }
  start(g.mode, opts);
}

function back() {
  if (g.from === 'evo') {
    if (g.mode === 'play' || g.mode === 'replay') {
      evo.show();
      openEvo();
    } else closeEvo();
  } else start('attract');
}

/** On wide screens the menu sits on the left and the arena shifts right. */
function menuInset() {
  return innerWidth > 980 ? Math.min(560, innerWidth * 0.4) : 0;
}

const colorOf = (i) => (i >= 0 ? renderer.V[i]?.rgb ?? WHITE : WHITE);

// ---------- events -> juice ----------

function onEvents(ev) {
  for (let k = 0; k < ev.length; k += EVENT_STRIDE) {
    const kind = ev[k];
    const a = ev[k + 1] | 0;
    const b = ev[k + 2] | 0;
    const x = ev[k + 3];
    const y = ev[k + 4];
    const nang = ev[k + 5];
    const closing = ev[k + 6];
    const dmg = ev[k + 7];
    const [pan, vol] = renderer.audioPos(x, y);
    const mine = g.player >= 0 && (a === g.player || b === g.player);
    const focus = mine || (g.follow >= 0 && (a === g.follow || b === g.follow));
    const watching = g.mode !== 'play' || g.playerDead;

    switch (kind) {
      case EV.RAM: {
        renderer.fxRam(g, a, b, x, y, nang, closing, dmg);
        sfx.ram(Math.min(1, closing / 24), pan, focus ? 1 : vol, dmg, g.curr[b * CAR_STRIDE + F.SHIELD] > 0);
        renderer.addTrauma(focus ? 0.14 + dmg / 110 : (dmg / 260) * (watching ? 1 : 0.5));
        if (dmg > 28 && (focus || (watching && dmg > 45))) g.hitstop = Math.max(g.hitstop, 0.035 + Math.min(0.07, dmg / 1400));
        if (mine && b === g.player && dmg > 20) renderer.screenFlash(RED, Math.min(0.6, dmg / 120));
        break;
      }
      case EV.CLASH: {
        renderer.fxClash(g, a, b, x, y, nang, closing);
        sfx.clash(Math.min(1, closing / 20), pan, focus ? 1 : vol, g.curr[a * CAR_STRIDE + F.SHIELD] > 0 || g.curr[b * CAR_STRIDE + F.SHIELD] > 0);
        renderer.addTrauma(focus ? 0.1 + closing / 90 : closing / 260);
        if (closing > 12 && focus) g.hitstop = Math.max(g.hitstop, 0.03);
        break;
      }
      case EV.SOFT:
        renderer.fxSoft(x, y, closing);
        sfx.soft(Math.min(1, closing / 12), pan, vol * 0.8);
        break;
      case EV.WALL:
        renderer.fxWall(g, a, x, y, nang, closing);
        sfx.wall(Math.min(1, closing / 14), pan, focus ? 0.9 : vol * 0.7);
        if (focus) renderer.addTrauma(closing / 140);
        break;
      case EV.KO: {
        if (g.heist) {
          // closing = 1: down a sinkhole (b = whoever shoved it there).
          const pit = closing === 1;
          renderer.fxKo(g, a, b, x, y, pit);
          if (pit) sfx.fall(pan, mine || focus ? 1 : Math.max(0.45, vol));
          else sfx.ko(pan, mine || focus ? 1 : Math.max(0.45, vol));
          renderer.addTrauma(mine || focus ? 0.6 : 0.25);
          g.hitstop = Math.max(g.hitstop, mine ? 0.1 : 0.05);
          if (a === g.player) {
            g.playerDead = true;
            renderer.screenFlash(RED, 0.8);
            renderer.showBanner(pit ? 'SUNK' : 'WRECKED', `${b >= 0 ? `${pit ? 'shoved in' : ''} by ${carName(g, b)} · ` : ''}back at your vault in a moment`, RED, 1.8);
          } else if (b === g.player && g.player >= 0) {
            renderer.screenFlash(YELLOW, 0.3);
            sfx.score();
            renderer.showBanner(pit ? 'IN THE HOLE' : 'WRECKED THEM', `${carName(g, a)} is out for a few seconds`, YELLOW, 1.2);
          }
          break;
        }
        const victim = a;
        const killer = b;
        const aliveAfter = g.world.alive;
        const fell = closing === 1;
        renderer.fxKo(g, victim, killer, x, y, fell);
        if (fell) sfx.fall(pan, mine || focus ? 1 : Math.max(0.45, vol));
        else sfx.ko(pan, mine || focus ? 1 : Math.max(0.45, vol));
        renderer.addTrauma(mine || focus ? 0.8 : 0.35);
        g.hitstop = Math.max(g.hitstop, mine ? 0.12 : 0.07);
        if (mine || aliveAfter <= 1) g.slowmo = 0.75;
        if (victim === g.player) {
          g.playerDead = true;
          g.place = aliveAfter + 1;
          renderer.screenFlash(RED, 0.9);
          sfx.lose();
          const by = killer >= 0 ? `by ${carName(g, killer)} · ` : '';
          renderer.showBanner(fell ? 'FELL OUT' : 'ELIMINATED', `#${g.place} of ${g.n} · ${fell && killer >= 0 ? `pushed by ${carName(g, killer)} · ` : by}R to go again`, RED, 0);
          g.follow = killer >= 0 ? killer : -1;
        } else if (killer === g.player && g.player >= 0) {
          renderer.screenFlash(YELLOW, 0.35);
          sfx.score();
          renderer.showBanner(fell ? 'PUSHED OUT' : 'KNOCKOUT', `${carName(g, victim)} is out`, YELLOW, 1.4);
        }
        break;
      }
      case EV.OBSTACLE:
        renderer.fxWall(g, a, x, y, nang, closing);
        sfx.block(Math.min(1, closing / 14), pan, focus ? 0.9 : vol * 0.7);
        if (focus) renderer.addTrauma(closing / 140);
        break;
      case EV.PICKUP:
        renderer.fxPickup(g, a, x, y, b, focus);
        sfx.pickup(b, pan, focus ? 0.9 : vol * 0.5);
        if (a === g.player && b === ITEM.REPAIR) renderer.screenFlash([86, 232, 146], 0.25);
        break;
      case EV.THROW:
        renderer.fxThrow(g, a, x, y, nang);
        sfx.zip(pan, focus ? 0.9 : vol * 0.6);
        break;
      case EV.PUCK:
        renderer.fxPuckHit(g, a, b, x, y, nang);
        if (b >= 0) {
          sfx.zap(pan, focus ? 1 : vol);
          if (focus) renderer.addTrauma(0.25);
          if (b === g.player) renderer.screenFlash([140, 215, 255], 0.45);
        } else sfx.fizzle(pan, focus ? 0.6 : vol * 0.4);
        break;
      case EV.SHIELD:
        renderer.fxShieldUp(g, a);
        sfx.shield(pan, focus ? 0.9 : vol * 0.6);
        break;
      case EV.BLOCK:
        renderer.fxBlock(g, a, x, y);
        sfx.shield(pan, focus ? 1 : vol * 0.7, true);
        break;
      case EV.BLAST: {
        renderer.fxBlast(g, a, x, y);
        sfx.blast(pan, focus ? 1 : Math.max(0.5, vol));
        renderer.addTrauma(focus ? 0.55 : 0.25);
        if (focus) {
          g.hitstop = Math.max(g.hitstop, 0.05);
          renderer.screenFlash([255, 244, 214], 0.3);
        }
        break;
      }
      case EV.DEPOSIT: {
        const crew = b;
        const value = dmg | 0;
        renderer.fxLoot(g, 'deposit', x, y, crew, value, a);
        const ours = g.player >= 0 && (g.curr[g.player * CAR_STRIDE + F.CREW] | 0) === crew;
        if (value < 0) {
          // The Hex went in: bad news for that vault.
          sfx.zap(pan, ours || focus ? 1 : vol * 0.8);
          const by = a >= 0 ? (g.curr[a * CAR_STRIDE + F.CREW] | 0) : -1;
          const planted = by >= 0 && by !== crew;
          renderer.showBanner(ours ? 'YOU GOT HEXED' : 'HEXED', `${planted ? `${crewOf(by).name} planted it on ` : ''}${crewOf(crew).name} · ${value}`, [255, 46, 92], 1.6);
          renderer.addTrauma(0.25);
          break;
        }
        sfx.pickup(ITEM.REPAIR, pan, ours || focus ? 1 : vol * 0.7);
        if (value > 1) {
          renderer.showBanner('CORE BANKED', `${crewOf(crew).name} +${value}`, renderer.heist.vaults[crew]?.rgb ?? WHITE, 1.6);
          renderer.addTrauma(0.3);
        } else if (ours) sfx.score();
        break;
      }
      case EV.STEAL: {
        const crew = b;
        const value = dmg | 0;
        renderer.fxLoot(g, 'steal', x, y, crew, value, a);
        sfx.zip(pan, focus ? 0.9 : vol * 0.7);
        const ours = g.player >= 0 && (g.curr[g.player * CAR_STRIDE + F.CREW] | 0) === crew;
        if (value < 0) renderer.showBanner('HEX THROWN OUT', `${crewOf(crew).name} +${-value}`, renderer.heist.vaults[crew]?.rgb ?? WHITE, 1.2);
        else if (ours) renderer.showBanner('ROBBED', `${a >= 0 ? carName(g, a) : 'someone'} took ${value} from your vault`, RED, 1.4);
        break;
      }
      case EV.DROP: {
        renderer.heist.onDrop(renderer, a, b === 1, x, y);
        if (b === 1) {
          renderer.showBanner('JACKPOT', 'a second Core just dropped · worth 5', [255, 206, 84], 1.8);
          sfx.score();
          renderer.addTrauma(0.3);
        }
        break;
      }
      case EV.SINK:
        renderer.heist.onSink(renderer, x, y, dmg);
        sfx.fall(pan, focus ? 0.7 : vol * 0.5);
        break;
      case EV.RESPAWN:
        renderer.fxRespawn(g, a, x, y);
        sfx.shield(pan, a === g.player ? 1 : vol * 0.5);
        if (a === g.player) g.playerDead = false;
        break;
      case EV.TURBO: {
        renderer.fxTurbo(g, a);
        const me = a === g.player;
        sfx.turbo(pan, me ? 0.9 : vol * 0.5);
        if (me) renderer.addTrauma(0.12);
        break;
      }
    }
  }
}

function onRoundOver() {
  if (g.mode === 'attract') return;
  if (g.heist) {
    const v = renderer.heist.vaults;
    const k = g.winner;
    const name = k >= 0 ? crewOf(k).name : 'NOBODY';
    const col = k >= 0 ? v[k].rgb : WHITE;
    const line = v.map((q) => `${crewOf(q.crew).name} ${q.score | 0}`).join(' · ');
    if (g.mode === 'play') {
      const mine = g.curr[g.player * CAR_STRIDE + F.CREW] | 0;
      if (k === mine) {
        renderer.showBanner('HEIST PULLED OFF', `${line} · R to go again`, YELLOW, 0);
        renderer.screenFlash(YELLOW, 0.5);
        sfx.win();
      } else {
        renderer.showBanner(k >= 0 ? `${name} TAKE IT` : 'DEAD HEAT', `${line} · R to go again`, col, 0);
        sfx.lose(0.8);
      }
    } else {
      renderer.showBanner(k >= 0 ? `${name} WIN` : 'DEAD HEAT', line, col, 4.5);
      sfx.win(0.45);
    }
    return;
  }
  const wName = g.winner >= 0 ? carName(g, g.winner) : 'NOBODY';
  const wCol = colorOf(g.winner);
  if (g.mode === 'play') {
    if (g.winner === g.player) {
      renderer.showBanner('VICTORY', `last car standing · ${g.curr[F.KOS] | 0} KOs · R to play again`, YELLOW, 0);
      renderer.screenFlash(YELLOW, 0.5);
      sfx.win();
    } else if (!g.playerDead) {
      renderer.showBanner('TIME', `${wName} wins on hull · R to play again`, wCol, 0);
      sfx.lose(0.8);
    }
  } else if (g.mode === 'watch') {
    renderer.showBanner(`${wName} WINS`, 'next match in a few seconds', wCol, 4.5);
    sfx.win(0.45);
  } else if (g.mode === 'replay') {
    const t = g.meta?.[g.winner]?.tribe;
    const sub = t != null ? `${TRIBES[t % TRIBES.length].name} · R to replay · Esc back to evolution` : 'R to replay';
    renderer.showBanner(`${wName} WINS`, sub, wCol, 0);
    sfx.win(0.45);
  }
}

// ---------- loop ----------

function handleKeys() {
  if (input.hit('KeyM')) {
    sfx.unlock();
    renderer.toast(sfx.toggleMute() ? 'sound off' : 'sound on');
  }
  if (g.mode === 'attract' && !evo.isOpen()) {
    if (input.hit('KeyN')) return nextMap();
    if (input.hit('Enter', 'NumpadEnter', 'Digit1', 'Space', 'KeyH')) return heist('play');
    if (input.hit('Digit2', 'KeyV', 'KeyJ')) return heist('watch');
    if (input.hit('Digit3', 'KeyE')) return openEvo();
    if (input.hit('KeyF')) return start('play');
    return;
  }
  if (input.hit('Escape')) return back();
  if (input.hit('KeyR')) return restart();
  if (input.hit('KeyV')) renderer.toast(renderer.vision.toggle() ? 'vision on · what the car senses' : 'vision off');
  if (g.mode === 'watch' || g.mode === 'replay') {
    if (input.hit('Digit1')) g.speed = 1;
    if (input.hit('Digit2')) g.speed = 2;
    if (input.hit('Digit3')) g.speed = 4;
    if (input.hit('KeyF')) g.follow = -1;
    if (input.hit('Tab')) cycleFollow();
  }
}

function cycleFollow() {
  for (let k = 1; k <= g.n; k++) {
    const i = (g.follow + k + g.n) % g.n;
    if (g.curr[i * CAR_STRIDE + F.ALIVE] > 0) {
      g.follow = i;
      return;
    }
  }
}

function tick(dt) {
  if (g.countdown > 0) {
    const before = Math.ceil(g.countdown);
    g.countdown -= dt;
    const after = Math.ceil(Math.max(0, g.countdown));
    if (after !== before && g.mode === 'play') {
      sfx.beep(after === 0);
      if (after === 0) renderer.showBanner('GO', '', YELLOW, 0.7);
    }
    return;
  }

  let simDt = dt;
  if (g.hitstop > 0) {
    g.hitstop -= dt;
    simDt = 0;
  } else if (g.slowmo > 0) {
    g.slowmo -= dt;
    simDt *= 0.3;
  }
  g.acc += simDt * g.speed;

  let steps = 0;
  const maxSteps = 4 * g.speed + 2;
  while (g.acc >= STEP) {
    g.prev.set(g.curr);
    if (g.player >= 0 && !g.playerDead) {
      const d = input.drive();
      if (g.heist) g.world.setInput(g.player, d.throttle, d.steer, d.turbo, false, d.blast, d.item);
      else g.world.setInput(g.player, d.throttle, d.steer, d.turbo, d.item, d.blast);
    }
    g.world.step();
    g.curr.set(g.world.cars());
    g.arms?.push(g.world.arms());
    if (g.heist) renderer.heist.step(g);
    onEvents(g.world.events());
    g.acc -= STEP;
    if (++steps >= maxSteps || g.hitstop > 0) {
      g.acc = Math.min(g.acc, STEP * 0.99);
      if (g.hitstop > 0) g.acc = 0;
      break;
    }
  }

  g.time = g.world.time;
  g.arenaR = g.world.arenaR;
  g.alive = g.world.alive;

  // HEIST cars respawn, so the camera keeps following a wrecked one.
  if (g.follow >= 0 && !g.heist && g.curr[g.follow * CAR_STRIDE + F.ALIVE] <= 0) {
    if (g.followLostAt < 0) g.followLostAt = performance.now();
    else if (performance.now() - g.followLostAt > 1200) {
      g.follow = -1;
      g.followLostAt = -1;
    }
  } else g.followLostAt = -1;

  if (!g.over && g.world.roundOver) {
    g.over = true;
    g.winner = g.world.winner;
    onRoundOver();
  }
  if (g.over) {
    g.overT += dt;
    if (g.mode === 'attract' && g.overT > 3) start('attract');
    else if (g.mode === 'watch' && g.overT > 5) restart();
  }
}

canvas.addEventListener('pointerdown', (e) => {
  sfx.unlock();
  if (!g || (g.mode !== 'watch' && g.mode !== 'replay')) return;
  const [wx, wy] = renderer.screenToWorld(e.clientX, e.clientY);
  let best = -1;
  let bestD = 9;
  for (let i = 0; i < g.n; i++) {
    const o = i * CAR_STRIDE;
    if (g.curr[o + F.ALIVE] <= 0) continue;
    const d = Math.hypot(g.curr[o] - wx, g.curr[o + 1] - wy);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  }
  g.follow = best;
});
addEventListener('keydown', () => sfx.unlock());
addEventListener('resize', () => {
  if (g && g.from === 'evo' && g.mode !== 'play') renderer.insetRight = evo.width();
  if (g && g.mode === 'attract') renderer.insetLeft = menuInset();
});
const btn = (id, fn) =>
  document.getElementById(id).addEventListener('click', (e) => {
    e.currentTarget.blur(); // so Space (turbo) can't re-click it
    sfx.unlock();
    fn();
  });
btn('btn-play', () => start('play'));
btn('btn-watch', () => start('watch'));
document.getElementById('btn-older').addEventListener('click', (e) => {
  const box = e.currentTarget.parentElement;
  const open = box.classList.toggle('open');
  document.getElementById('older-body').hidden = !open;
  e.currentTarget.blur();
});
btn('btn-evo', () => openEvo());
// The evolved crews drive whenever any are available; scripted crooks are only the fallback.
const heist = (kind) => (evo.hx?.lineages?.length ? evo.heist(kind) : start(kind, { heist: true }));
btn('btn-heist', () => heist('play'));
btn('btn-map', () => nextMap());
showMap();
btn('btn-heist-watch', () => heist('watch'));

start('attract');

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
  last = now;
  try {
    handleKeys();
    tick(dt);
    renderer.frame(g, g.countdown > 0 ? 1 : Math.min(1, g.acc / STEP), dt);
    sfx.tick(g, dt, renderer);
  } catch (e) {
    // A cosmetic bug must never freeze the game: report it and keep going.
    if (!frame.warned) console.error(e);
    frame.warned = true;
  }

  if (g.player >= 0 && !g.playerDead && g.countdown <= 0 && !g.over) {
    const o = g.player * CAR_STRIDE;
    sfx.engine(true, Math.hypot(g.curr[o + F.VX], g.curr[o + F.VY]), g.curr[o + F.THR], g.curr[o + F.TACT] > 0);
  } else sfx.engine(false, 0, 0, false);

  input.endFrame();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// Handy for debugging / future replay tooling.
window.bump = { get game() { return g; }, start, evo, renderer };
