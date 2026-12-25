// Canvas renderer. The sim runs at a fixed 60 Hz in flat 2D; everything here
// is cosmetic (interpolation, particles, shake, skid marks, fake 3D), so the
// "feel" can be tuned freely without ever touching determinism.
//
// False 3D: the camera is tilted. The ground plane is squashed vertically by
// TILT and a height z lifts a point up the screen by z * LIFT. Cars are stacks
// of horizontal slices (see car3d.js), drawn back-to-front.

import { F, CAR_STRIDE, BRAINS, CAR, ITEM, BLAST_R, TURBO_COST, BLASTS } from './sim.js';
import { Props, drawShield, drawStun, drawGem, arcsPath, glow, ITEM_COL, ITEM_NAME } from './props.js';
import { Vision } from './vision.js';
import { HeistView } from './heist.js';
import { CarSprite, makeShadow, SLICES, CAR_HEIGHT, PPU, TEX_W, TEX_H, OX, OY, PLOW_EDGE, N_SKINS } from './car3d.js';

const TAU = Math.PI * 2;
const H = CAR.HALF_SEG;
const R = CAR.RADIUS;
const FONT = 'ui-sans-serif, -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif';
const MONO = 'ui-monospace, SFMono-Regular, Menlo, monospace';
const SKID_PPU = 12;

const TILT = 0.8; // ground squash (cos of camera pitch)
const LIFT = 0.6; // screen lift per unit of height (sin of camera pitch)
const ZL = LIFT / TILT; // height -> world-y offset inside the squashed transform
const WALL_H = 0.85;
const SLAB = 2.4; // arena platform thickness
const RIM = 1.5; // platform rim beyond the starting arena radius

const hexRgb = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const lerp = (a, b, t) => a + (b - a) * t;
const rand = (lo, hi) => lo + Math.random() * (hi - lo);
const lerpAngle = (a, b, t) => {
  let d = (b - a) % TAU;
  if (d > Math.PI) d -= TAU;
  if (d < -Math.PI) d += TAU;
  return a + d * t;
};
const easeOutBack = (t) => {
  const c = 1.7;
  return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2);
};

const WHITE = [255, 255, 255];
/** Stun electricity: the puck in flight, its hits, and the loaded side ports. */
const ZAP = [140, 215, 255];
const HOT = [255, 244, 214];
const COOL = [125, 215, 255];
const DANGER = [255, 70, 92];
const BODY_DARK = [36, 42, 54];

const softCache = new Map();
/** A soft round blob (radial falloff) in the given colour, cached. */
function softSprite(c) {
  const key = `${c[0] | 0},${c[1] | 0},${c[2] | 0}`;
  let cv = softCache.get(key);
  if (cv) return cv;
  cv = document.createElement('canvas');
  cv.width = cv.height = 64;
  const x = cv.getContext('2d');
  const g = x.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, `rgba(${key},1)`);
  g.addColorStop(0.45, `rgba(${key},0.55)`);
  g.addColorStop(1, `rgba(${key},0)`);
  x.fillStyle = g;
  x.fillRect(0, 0, 64, 64);
  softCache.set(key, cv);
  return cv;
}
const FIRE = [[255, 80, 30], [255, 130, 45], [255, 180, 80], [255, 220, 150], [255, 244, 214]].map(softSprite);

export function carName(g, i) {
  return g.names?.[i] ?? BRAINS[0].name;
}

export class Renderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.cam = { x: 0, y: 0, zoom: 20 };
    this.trauma = 0;
    this.flash = 0;
    this.flashCol = WHITE;
    this.particles = [];
    this.rings = [];
    this.popups = [];
    this.feed = [];
    this.wallHits = [];
    this.wrecks = [];
    this.fallers = [];
    this.vision = new Vision();
    this.banner = null;
    this.toastMsg = null;
    this.V = [];
    this.S = [];
    this.pool = [];
    this.frameNo = 0;
    this.insetRight = 0;
    this.insetLeft = 0;
    this.shadow = makeShadow();
    this.props = new Props();
    this.heist = new HeistView();
    this.resize();
    addEventListener('resize', () => this.resize());
  }

  resize() {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.w = innerWidth;
    this.h = innerHeight;
    this.canvas.width = Math.round(this.w * this.dpr);
    this.canvas.height = Math.round(this.h * this.dpr);
    const v = document.createElement('canvas');
    v.width = 512;
    v.height = 512;
    const vc = v.getContext('2d');
    const grad = vc.createRadialGradient(256, 256, 150, 256, 256, 365);
    grad.addColorStop(0, 'rgba(0,0,0,0)');
    grad.addColorStop(1, 'rgba(0,0,0,0.62)');
    vc.fillStyle = grad;
    vc.fillRect(0, 0, 512, 512);
    this.vignette = v;
  }

  reset(g) {
    this.particles.length = 0;
    this.rings.length = 0;
    this.popups.length = 0;
    this.feed.length = 0;
    this.wallHits.length = 0;
    this.wrecks.length = 0;
    this.fallers.length = 0;
    this.banner = null;
    this.flash = 0;
    this.trauma = 0;

    const counts = {};
    const seen = {};
    g.names = [];
    for (let i = 0; i < g.n; i++) {
      const b = g.curr[i * CAR_STRIDE + F.BRAIN] | 0;
      counts[b] = (counts[b] ?? 0) + 1;
    }
    this.V = [];
    this.S = [];
    for (let i = 0; i < g.n; i++) {
      const b = g.curr[i * CAR_STRIDE + F.BRAIN] | 0;
      seen[b] = (seen[b] ?? 0) + 1;
      const meta = g.meta?.[i];
      g.names.push(meta ? meta.name : counts[b] > 1 ? `${BRAINS[b].name} ${seen[b]}` : BRAINS[b].name);
      const rgb = hexRgb(meta ? meta.color : BRAINS[b].color);
      // Wasteland rigs: HEIST crews are a mixed gang (each crew a different line-up of skins),
      // with seat numbers sprayed on; free-for-all cars just cycle through the skins.
      const per = g.heist ? g.world.per : 0;
      const skin = per ? ((i % per) + Math.floor(i / per)) % N_SKINS : i % N_SKINS;
      const opts = { player: i === g.player, nova: !!meta?.attn, num: per ? (i % per) + 1 : 0, skin };
      if (this.pool[i]) this.pool[i].reinit(rgb, opts);
      else this.pool[i] = new CarSprite(rgb, opts);
      this.V.push({
        rgb, sprite: this.pool[i], flash: 0, squash: 0, squashAng: 0, trail: [], wheels: null, lastDmg: -99, smokeAcc: 0, bump: 0,
        lx: 0, ly: 0, lvx: 0, lvy: 0, z: 0, vz: 0,
      });
      this.S.push({});
    }

    // Skid-mark layer: a world-space texture that slowly forgets.
    this.skidHalf = (g.viewR ?? g.arenaR0) + 2;
    const size = Math.ceil(this.skidHalf * 2 * SKID_PPU);
    if (!this.skid || this.skid.width !== size) {
      this.skid = document.createElement('canvas');
      this.skid.width = size;
      this.skid.height = size;
      this.skidCtx = this.skid.getContext('2d');
    }
    this.skidCtx.clearRect(0, 0, size, size);
    this.skidCtx.lineCap = 'round';

    this.props.reset(g);
    if (g.heist) {
      this.heist.reset(g);
      this.props.gaps = this.heist.gaps();
      this.heist.tintWalls(this.props.obst);
    }
    this.interp(g, 1);
    this.updateCamera(g, 0, true);
  }

  // ---------- helpers ----------

  get vw() {
    return Math.max(200, this.w - this.insetRight - this.insetLeft);
  }

  /** Screen x of the viewport centre. */
  get cx() {
    return this.insetLeft + this.vw / 2;
  }

  worldToScreen(x, y, z = 0) {
    const k = this.cam.zoom;
    return [(x - this.cam.x) * k + this.cx, ((y - this.cam.y) * TILT - z * LIFT) * k + this.h / 2];
  }

  /** Ground point under a screen position (z = height of the thing you're pointing at). */
  screenToWorld(sx, sy, z = 0.6) {
    const k = this.cam.zoom;
    return [(sx - this.cx) / k + this.cam.x, ((sy - this.h / 2) / k + z * LIFT) / TILT + this.cam.y];
  }

  /** [pan, volume] for a sound at world (x, y). */
  audioPos(x, y) {
    const pan = clamp(((x - this.cam.x) * this.cam.zoom) / (this.vw / 2), -1, 1);
    const d = Math.hypot(x - this.cam.x, y - this.cam.y);
    return [pan * 0.8, clamp(1.1 - d / 40, 0.12, 1)];
  }

  addTrauma(t) {
    this.trauma = Math.min(1, this.trauma + t);
  }

  showBanner(text, sub = '', col = WHITE, dur = 2.2) {
    this.banner = { text, sub, col, t: 0, dur };
  }

  toast(msg) {
    this.toastMsg = { msg, t: 0 };
  }

  pushFeed(g, killer, victim) {
    this.feed.unshift({ killer, victim, t: 0, g });
    if (this.feed.length > 5) this.feed.pop();
  }

  interp(g, alpha) {
    g.arms?.interp(alpha);
    const { prev, curr, n } = g;
    for (let i = 0; i < n; i++) {
      const o = i * CAR_STRIDE;
      const s = this.S[i];
      s.x = lerp(prev[o + F.X], curr[o + F.X], alpha);
      s.y = lerp(prev[o + F.Y], curr[o + F.Y], alpha);
      s.a = lerpAngle(prev[o + F.A], curr[o + F.A], alpha);
      s.vx = curr[o + F.VX];
      s.vy = curr[o + F.VY];
      s.w = curr[o + F.W];
      s.hp = curr[o + F.HP];
      s.alive = curr[o + F.ALIVE] > 0;
      s.tcd = curr[o + F.TCD];
      s.tact = curr[o + F.TACT];
      s.slip = curr[o + F.SLIP];
      s.spin = curr[o + F.SPIN];
      s.score = curr[o + F.SCORE];
      s.kos = curr[o + F.KOS];
      s.thr = curr[o + F.THR];
      s.energy = curr[o + F.ENERGY];
      s.item = curr[o + F.ITEM] | 0;
      s.shield = curr[o + F.SHIELD];
      s.stun = curr[o + F.STUN];
      s.regen = curr[o + F.REGEN] > 0;
      s.blasts = curr[o + F.BLASTS] | 0;
      s.reload = g.rev >= 2 && !g.heist ? curr[o + F.RELOAD] : 0;
      s.warm = g.heist ? curr[o + F.RELOAD] : 0;
      s.signal = g.heist ? curr[o + F.SIGNAL] : 0;
      // Rev 2: a loaded puck is the side shot, shown as ports on the flanks.
      s.side = g.rev >= 2 && s.item === ITEM.PUCK;
    }
  }

  updateCamera(g, dt, snap = false) {
    // HEIST: the vault garages stick out past the rim, so frame those too.
    const RV = g.viewR ?? g.arenaR + RIM;
    const span = 2 * RV + 2.5;
    // HEIST keeps a strip at the top for the scoreboard.
    const hudTop = g.heist ? 96 : 0;
    const fit = Math.min(this.vw / span, (this.h - hudTop) / (span * TILT + (SLAB + WALL_H) * LIFT));
    let tx = 0;
    let ty = ((SLAB - WALL_H) * ZL) / 2 - (hudTop / 2) / (fit * TILT);
    let tz = fit;
    // Overview: frame the cars that are still in it (big arenas make the full view tiny),
    // but never show more than the whole platform and never pan past its edge.
    let minx = Infinity, maxx = -Infinity, miny = Infinity, maxy = -Infinity;
    for (let i = 0; i < g.n; i++) {
      const s = this.S[i];
      if (!s.alive) continue;
      minx = Math.min(minx, s.x);
      maxx = Math.max(maxx, s.x);
      miny = Math.min(miny, s.y);
      maxy = Math.max(maxy, s.y);
    }
    if (minx <= maxx && !g.heist) {
      const m = 7;
      const bw = Math.max(maxx - minx + 2 * m, 30);
      const bh = Math.max(maxy - miny + 2 * m, 24);
      tz = Math.max(fit, Math.min(this.vw / bw, this.h / (bh * TILT + 2 * LIFT)));
      const R = RV;
      const hw = Math.max(0, R + 1 - this.vw / (2 * tz));
      const hh = Math.max(0, R + 1 - this.h / (2 * tz * TILT));
      tx = clamp((minx + maxx) / 2, -hw, hw);
      ty = clamp((miny + maxy) / 2, -hh, hh) + (tz <= fit * 1.001 ? ty : 0);
    }
    const f = g.follow;
    if (f >= 0 && this.S[f]?.alive) {
      const s = this.S[f];
      const sp = Math.hypot(s.vx, s.vy);
      tx = s.x + s.vx * 0.3;
      ty = s.y + s.vy * 0.3 - 0.5;
      tz = Math.max(fit, (Math.min(this.vw * 0.75, this.h) / (g.heist ? 44 : 28)) * (1 - (Math.min(sp, 26) / 26) * 0.14));
    }
    // A scripted camera (clip making): director(g, cars, fit) -> {x, y, zoom} or null.
    const d = this.director?.(g, this.S, fit);
    if (d) {
      tx = d.x;
      ty = d.y;
      tz = d.zoom;
      if (d.cut) snap = true;
    }
    if (snap) {
      this.cam.x = tx;
      this.cam.y = ty;
      this.cam.zoom = tz;
      return;
    }
    const k = 1 - Math.exp(-dt * 4.5);
    const kz = 1 - Math.exp(-dt * 2.2);
    this.cam.x += (tx - this.cam.x) * k;
    this.cam.y += (ty - this.cam.y) * k;
    this.cam.zoom += (tz - this.cam.zoom) * kz;
  }

  // ---------- effects (called from main on sim events) ----------
  // Particles live in 3D: (x, y) on the ground plane plus a height z.

  sparks(x, y, ang, spread, n, vmin, vmax, col, life = 0.35, size = 0.09, z = 0.45) {
    for (let i = 0; i < n; i++) {
      const a = ang + (Math.random() * 2 - 1) * spread;
      const v = rand(vmin, vmax);
      const l = life * rand(0.5, 1.3);
      this.particles.push({ k: 0, x, y, z, vx: Math.cos(a) * v, vy: Math.sin(a) * v, vz: rand(-1, 4 + v * 0.3), grav: 22, life: l, max: l, size: size * rand(0.6, 1.4), c: Math.random() < 0.55 ? HOT : col, drag: 5 });
    }
  }

  smoke(x, y, n, col, alpha, size, spread = 1.2, z = 0.5) {
    for (let i = 0; i < n; i++) {
      const a = Math.random() * TAU;
      const v = rand(0.3, spread * 2);
      const l = rand(0.6, 1.4);
      this.particles.push({ k: 1, x, y, z, vx: Math.cos(a) * v, vy: Math.sin(a) * v, vz: rand(0.6, 2), grav: 0, life: l, max: l, size: size * rand(0.6, 1.2), grow: size * 1.6, c: col, alpha, drag: 2 });
    }
  }

  debris(x, y, n, col, speed = 10, z = 0.5) {
    for (let i = 0; i < n; i++) {
      const a = Math.random() * TAU;
      const v = rand(speed * 0.3, speed);
      const l = rand(0.9, 2.0);
      this.particles.push({ k: 2, x, y, z, vx: Math.cos(a) * v, vy: Math.sin(a) * v, vz: rand(2, 6 + speed * 0.3), grav: 26, bounce: 0.35, life: l, max: l, size: rand(0.16, 0.42), rot: Math.random() * TAU, vr: rand(-14, 14), c: col, drag: 2.2 });
    }
  }

  flames(x, y, ang, n, speed = 7, z = 0.45, up = 1.5) {
    for (let i = 0; i < n; i++) {
      const a = ang + rand(-0.45, 0.45);
      const v = rand(speed * 0.4, speed);
      const l = rand(0.12, 0.32);
      this.particles.push({ k: 3, x, y, z, vx: Math.cos(a) * v, vy: Math.sin(a) * v, vz: rand(0, up), grav: 0, life: l, max: l, size: rand(0.25, 0.55), drag: 6 });
    }
  }

  ring(x, y, r0, r1, life, col, width = 0.14) {
    this.rings.push({ x, y, r0, r1, life, max: life, col, width });
  }

  popup(x, y, text, col, size = 18, life = 0.9, rise = 38) {
    this.popups.push({ x, y, text, col, size, life, max: life, rise });
  }

  /** Physical reaction of a body: lean/rock in direction (nx, ny), plus a hop. */
  shove(v, nx, ny, amount, hop = 0) {
    v.lvx += nx * amount;
    v.lvy += ny * amount;
    v.vz = Math.max(v.vz, hop);
  }

  /** Leave a dent + scorch on car i where world point (x, y) touched it. */
  dent(i, x, y, depth, burn) {
    const s = this.S[i];
    const v = this.V[i];
    if (!s || s.x === undefined) return;
    const dx = x - s.x;
    const dy = y - s.y;
    const c = Math.cos(s.a);
    const sn = Math.sin(s.a);
    v.sprite.hit(dx * c + dy * sn, -dx * sn + dy * c, depth, burn);
  }

  fxRam(g, a, b, x, y, nang, closing, dmg) {
    const va = this.V[a];
    const vb = this.V[b];
    const big = clamp(dmg / 80, 0, 1);
    const nx = Math.cos(nang);
    const ny = Math.sin(nang);
    this.sparks(x, y, nang, 1.1, 8 + Math.round(dmg * 0.7), 5, 12 + closing, va.rgb, 0.3 + big * 0.2);
    this.sparks(x, y, nang + Math.PI, 0.8, 3 + Math.round(dmg * 0.15), 3, 8, HOT, 0.25);
    this.ring(x, y, 0.3, 1.6 + dmg * 0.045, 0.32, HOT, 0.12 + big * 0.12);
    if (dmg > 0) {
      this.debris(x, y, 1 + Math.round(dmg / 22), vb.rgb, 6 + closing * 0.3);
      if (dmg > 25) this.debris(x, y, 1 + Math.round(dmg / 40), BODY_DARK, 5 + closing * 0.25);
      if (dmg > 30) this.smoke(x, y, 2 + Math.round(dmg / 20), [70, 74, 86], 0.25, 0.5, 1.2);
      vb.flash = 1;
      vb.lastDmg = g.time;
      this.dent(b, x, y, clamp(dmg / 240, 0.02, 0.24), 0.18 + big * 0.45);
      if (dmg >= 1) this.popup(x, y - 1, `-${Math.round(dmg)}`, mix(vb.rgb, WHITE, 0.35), 15 + big * 14);
    }
    this.shove(vb, nx, ny, 1.6 + closing * 0.22, dmg > 20 ? Math.min(3.2, dmg * 0.04) : 0);
    this.shove(va, -nx, -ny, 0.6 + closing * 0.08);
    vb.squash = Math.min(0.2, 0.05 + closing * 0.009);
    vb.squashAng = nang;
    va.squash = Math.min(0.12, closing * 0.005);
    va.squashAng = nang;
    va.bump = 1;
  }

  fxClash(g, a, b, x, y, nang, closing) {
    const s = clamp(closing / 18, 0, 1);
    const t = nang + Math.PI / 2;
    const nx = Math.cos(nang);
    const ny = Math.sin(nang);
    this.sparks(x, y, t, 0.5, 6 + Math.round(closing), 6, 10 + closing, [205, 235, 255], 0.3);
    this.sparks(x, y, t + Math.PI, 0.5, 6 + Math.round(closing), 6, 10 + closing, [205, 235, 255], 0.3);
    this.ring(x, y, 0.4, 1.4 + s * 2.2, 0.3, [205, 235, 255], 0.1 + s * 0.1);
    this.shove(this.V[a], -nx, -ny, 1 + closing * 0.16, closing > 12 ? 1.2 : 0);
    this.shove(this.V[b], nx, ny, 1 + closing * 0.16, closing > 12 ? 1.2 : 0);
    for (const i of [a, b]) {
      const v = this.V[i];
      v.flash = Math.max(v.flash, 0.35 + s * 0.3);
      v.squash = Math.min(0.16, closing * 0.008);
      v.squashAng = nang;
      v.bump = 1;
    }
    if (closing > 13) this.popup(x, y - 0.8, 'CLANG', [205, 235, 255], 13, 0.6, 26);
  }

  fxSoft(x, y, closing) {
    this.smoke(x, y, 3, [170, 180, 200], 0.1, 0.45, 0.8);
    this.sparks(x, y, Math.random() * TAU, Math.PI, 2 + Math.round(closing * 0.3), 2, 5, [190, 200, 220], 0.2, 0.06);
  }

  fxWall(g, a, x, y, nang, closing) {
    const s = clamp(closing / 14, 0, 1);
    const v = this.V[a];
    this.sparks(x, y, nang + Math.PI, 1.2, 4 + Math.round(closing * 0.8), 3, 7 + closing * 0.5, mix(COOL, WHITE, 0.4), 0.28, 0.09, 0.3);
    this.wallHits.push({ ang: nang, life: 0.5, max: 0.5, s });
    this.shove(v, -Math.cos(nang), -Math.sin(nang), 0.8 + closing * 0.15);
    if (closing > 9) this.dent(a, x, y, (closing - 9) * 0.005, 0.12);
    v.squash = Math.min(0.12, closing * 0.007);
    v.squashAng = nang;
  }

  fxKo(g, victim, killer, x, y, fell = false) {
    const v = this.V[victim];
    const s = this.S[victim];
    const pit = g.heist && fell ? this.heist.pitAt(x, y) : null;
    if (pit) {
      // Down a sinkhole: the car slides into the hole and drops out of sight.
      this.fallers.push({
        sprite: v.sprite, x: s.x ?? x, y: s.y ?? y, a: s.a ?? 0, va: (s.w ?? 0) * 0.5 + rand(-2, 2),
        vx: (pit.x - (s.x ?? x)) * 1.5, vy: (pit.y - (s.y ?? y)) * 1.5, z: 0, vz: 0.4, lx: 0, ly: 0, squash: 0, t: 0, alpha: 1,
        far: true, clip: pit,
      });
      this.ring(pit.x, pit.y, pit.r * 0.6, pit.r + 2.5, 0.5, [255, 128, 56], 0.18);
      this.sparks(x, y, -Math.PI / 2, 1.2, 14, 3, 9, mix(v.rgb, WHITE, 0.4), 0.35, 0.08, 0.3);
      this.popup(x, y - 1.6, 'SUNK', mix(v.rgb, WHITE, 0.25), 30, 1.1, 40);
      this.pushFeed(g, killer >= 0 ? killer : -1, victim);
      return;
    }
    if (fell) {
      // Out through an opening: the car slides off the edge and drops into the dark.
      this.fallers.push({
        sprite: v.sprite, x: s.x ?? x, y: s.y ?? y, a: s.a ?? 0, va: (s.w ?? 0) * 0.6 + rand(-1.5, 1.5),
        vx: s.vx ?? 0, vy: s.vy ?? 0, z: 0, vz: 1.2, lx: 0, ly: 0, squash: 0, t: 0, alpha: 1,
        far: Math.sin(Math.atan2(y, x)) < 0,
      });
      this.ring(x, y, 0.4, 3.2, 0.4, DANGER, 0.14);
      this.sparks(x, y, Math.atan2(y, x), 0.8, 16, 4, 12, mix(v.rgb, WHITE, 0.4), 0.35, 0.08, 0.3);
      this.popup(x, y - 1.6, 'OUT', mix(v.rgb, WHITE, 0.25), 30, 1.1, 40);
      this.pushFeed(g, killer >= 0 ? killer : -1, victim);
      return;
    }
    this.sparks(x, y, 0, Math.PI, 46, 6, 22, v.rgb, 0.55, 0.12, 0.7);
    this.debris(x, y, 18, v.rgb, 15);
    this.debris(x, y, 8, BODY_DARK, 12);
    this.smoke(x, y, 16, [60, 66, 80], 0.38, 1.0, 2.2, 1.0);
    for (let i = 0; i < 26; i++) this.flames(x, y, Math.random() * TAU, 1, 9, 0.6, 7);
    this.ring(x, y, 0.5, 7.5, 0.55, HOT, 0.3);
    this.ring(x, y, 0.2, 4.5, 0.4, v.rgb, 0.22);
    this.popup(x, y - 1.6, 'KO', mix(v.rgb, WHITE, 0.25), 34, 1.2, 46);

    // HEIST: the car is back at its vault in a few seconds, so it just blows apart.
    if (g.heist) {
      this.pushFeed(g, killer >= 0 ? killer : -1, victim);
      return;
    }
    // The car itself is launched and lands as a burning wreck.
    v.sprite.char();
    this.wrecks.push({
      sprite: v.sprite, x: s.x ?? x, y: s.y ?? y, a: s.a ?? 0, va: rand(-7, 7),
      vx: (s.vx ?? 0) * 0.4, vy: (s.vy ?? 0) * 0.4,
      z: 0, vz: 8.5, lx: rand(-0.3, 0.3), ly: rand(-0.3, 0.3), lvx: 0, lvy: 0, squash: 0, t: 0, smokeAcc: 0,
      landed: false, sink: 0, clip: false,
    });

    // Scorch decal on the floor.
    const sc = this.skidCtx;
    const px = (x + this.skidHalf) * SKID_PPU;
    const py = (y + this.skidHalf) * SKID_PPU;
    const gr = sc.createRadialGradient(px, py, 0, px, py, 1.9 * SKID_PPU);
    gr.addColorStop(0, 'rgba(4,4,6,0.5)');
    gr.addColorStop(0.55, 'rgba(4,4,6,0.22)');
    gr.addColorStop(1, 'rgba(4,4,6,0)');
    sc.fillStyle = gr;
    sc.beginPath();
    sc.arc(px, py, 1.9 * SKID_PPU, 0, TAU);
    sc.fill();
    sc.strokeStyle = css(mix(v.rgb, WHITE, 0.3), 0.16);
    sc.lineWidth = 0.08 * SKID_PPU;
    sc.beginPath();
    for (let k = 0; k < 9; k++) {
      const a = (k / 9) * TAU + Math.random() * 0.5;
      const r0 = rand(0.7, 1.1) * SKID_PPU;
      const r1 = rand(1.8, 2.8) * SKID_PPU;
      sc.moveTo(px + Math.cos(a) * r0, py + Math.sin(a) * r0);
      sc.lineTo(px + Math.cos(a) * r1, py + Math.sin(a) * r1);
    }
    sc.stroke();
    this.pushFeed(g, killer >= 0 ? killer : -1, victim);
  }

  /** HEIST: a knocked-out car is back at its vault, repaired. */
  fxRespawn(g, i, x, y) {
    const v = this.V[i];
    v.sprite.repair();
    v.flash = 1;
    v.z = 0.9;
    v.vz = 0;
    this.ring(x, y, 0.3, 3.4, 0.5, mix(v.rgb, WHITE, 0.3), 0.16);
    this.sparks(x, y, 0, Math.PI, 18, 3, 9, mix(v.rgb, WHITE, 0.5), 0.4, 0.08, 0.6);
  }

  /** HEIST: loot crossed into a vault (deposit) or out of one (steal). */
  fxLoot(g, kind, x, y, crew, value, thief) {
    const col = this.heist.vaults[crew]?.rgb ?? WHITE;
    const hex = value < 0;
    const v = Math.abs(value);
    if (kind === 'deposit') {
      const c = hex ? [255, 46, 92] : col;
      this.ring(x, y, 0.4, value > 1 || hex ? 6 : 3.2, 0.6, c, 0.2);
      this.sparks(x, y, 0, Math.PI, value > 1 || hex ? 40 : 16, 3, 10, mix(c, WHITE, 0.4), 0.5, 0.09, 0.8);
      this.popup(x, y - 1.4, hex ? `−${v}` : `+${v}`, mix(c, WHITE, 0.3), value > 1 || hex ? 34 : 24, 1.1, 44);
    } else {
      const tc = thief >= 0 ? this.V[thief]?.rgb ?? WHITE : WHITE;
      this.ring(x, y, 0.4, 3.6, 0.5, tc, 0.16);
      this.popup(x, y - 1.4, hex ? `+${v}` : `−${v}`, hex ? mix(col, WHITE, 0.3) : mix(col, [255, 70, 92], 0.5), 22, 1.0, 40);
    }
  }

  fxTurbo(g, i) {
    const s = this.S[i];
    const back = s.a + Math.PI;
    const rx = s.x + Math.cos(back) * (H + R);
    const ry = s.y + Math.sin(back) * (H + R);
    this.flames(rx, ry, back, 16, 9);
    this.ring(rx, ry, 0.3, 2.2, 0.25, [255, 190, 90], 0.12);
    this.shove(this.V[i], -Math.cos(s.a), -Math.sin(s.a), 2.2);
  }

  fxBlast(g, i, x, y) {
    const v = this.V[i];
    this.ring(x, y, 0.6, BLAST_R, 0.42, HOT, 0.45);
    this.ring(x, y, 0.3, BLAST_R * 0.85, 0.65, v.rgb, 0.3);
    this.ring(x, y, 0.2, BLAST_R * 1.25, 0.9, mix(v.rgb, WHITE, 0.5), 0.06);
    for (let k = 0; k < 28; k++) {
      const a = (k / 28) * TAU + rand(-0.1, 0.1);
      const sp = rand(9, 15);
      this.particles.push({ k: 1, x: x + Math.cos(a) * 1.2, y: y + Math.sin(a) * 1.2, z: 0.25, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, vz: rand(0, 0.8), grav: 0, life: 0.7, max: 0.7, size: 0.55, grow: 2.2, c: [96, 106, 128], alpha: 0.32, drag: 3.2 });
    }
    for (let k = 0; k < 22; k++) this.flames(x, y, Math.random() * TAU, 1, 12, 0.5, 2.5);
    this.sparks(x, y, 0, Math.PI, 30, 10, 26, mix(v.rgb, WHITE, 0.5), 0.4, 0.09, 0.6);
    this.particles.push({ k: 4, x, y, z: 0.6, vx: 0, vy: 0, vz: 0, grav: 0, drag: 0, life: 0.35, max: 0.35, size: BLAST_R * 0.9, c: mix(v.rgb, HOT, 0.6) });
    this.shove(v, 0, 0, 0, 3.5);
    this.popup(x, y - 1.4, 'BLAST', mix(v.rgb, WHITE, 0.35), 22, 0.9, 40);
    // Pressure ring burned into the floor.
    const sc = this.skidCtx;
    const px = (x + this.skidHalf) * SKID_PPU;
    const py = (y + this.skidHalf) * SKID_PPU;
    sc.strokeStyle = 'rgba(4,4,8,0.22)';
    sc.lineWidth = 0.5 * SKID_PPU;
    sc.beginPath();
    sc.arc(px, py, BLAST_R * 0.55 * SKID_PPU, 0, TAU);
    sc.stroke();
  }

  fxThrow(g, i, x, y, ang) {
    this.sparks(x, y, ang, 0.35, 10, 6, 16, [255, 226, 120], 0.22, 0.07, 0.45);
    this.ring(x, y, 0.1, 1.1, 0.18, [255, 226, 120], 0.1);
    this.shove(this.V[i], -Math.cos(ang), -Math.sin(ang), 0.8);
  }

  fxPuckHit(g, a, b, x, y, ang) {
    const c = [140, 215, 255];
    if (b < 0) {
      this.sparks(x, y, ang + Math.PI, 1.3, 14, 4, 12, [255, 226, 120], 0.25, 0.07, 0.45);
      return;
    }
    this.sparks(x, y, 0, Math.PI, 26, 5, 15, c, 0.4, 0.08, 0.7);
    this.sparks(x, y, ang, 0.6, 10, 6, 14, [255, 236, 140], 0.3, 0.08, 0.7);
    this.ring(x, y, 0.3, 3, 0.35, c, 0.18);
    this.V[b].flash = 1;
    this.shove(this.V[b], Math.cos(ang), Math.sin(ang), 1.6, 1.2);
    this.popup(x, y - 1.2, 'STUNNED', mix(c, WHITE, 0.3), 17, 0.9, 34);
  }

  fxBlock(g, i, x, y) {
    const c = ITEM_COL[ITEM.SHIELD];
    if (this.V[i]) this.V[i].shieldHit = 1;
    this.ring(x, y, 0.3, 2.4, 0.3, c, 0.2);
    this.sparks(x, y, 0, Math.PI, 18, 4, 12, mix(c, WHITE, 0.4), 0.3, 0.07, 0.7);
    this.popup(x, y - 1.2, 'BLOCKED', mix(c, WHITE, 0.3), 16, 0.8, 30);
  }

  fxShieldUp(g, i) {
    const s = this.S[i];
    this.ring(s.x, s.y, 0.5, 3.2, 0.4, ITEM_COL[ITEM.SHIELD], 0.16);
  }

  fxPickup(g, i, x, y, kind, focus) {
    const c = ITEM_COL[kind] ?? WHITE;
    this.ring(x, y, 0.3, 2.4, 0.35, c, 0.14);
    for (let k = 0; k < 12; k++) {
      this.particles.push({ k: 0, x: x + rand(-0.5, 0.5), y: y + rand(-0.5, 0.5), z: 0.6, vx: rand(-2, 2), vy: rand(-2, 2), vz: rand(3, 6), grav: 6, life: 0.5, max: 0.5, c: mix(c, WHITE, 0.3), size: 0.08, drag: 2 });
    }
    if (focus) this.popup(x, y - 1.2, kind === ITEM.REPAIR ? '+REPAIR' : ITEM_NAME[kind], mix(c, WHITE, 0.3), 15, 0.8, 30);
  }

  screenFlash(col, a) {
    this.flashCol = col;
    this.flash = Math.max(this.flash, a);
  }

  // ---------- per-frame ----------

  frame(g, alpha, dt) {
    this.frameNo++;
    const fxDt = g.hitstop > 0 ? 0 : dt * (g.slowmo > 0 ? 0.3 : 1) * (g.speed ?? 1);
    this.interp(g, alpha);
    this.updateCamera(g, dt);
    this.updateFx(g, fxDt, dt);
    const fi = g.player >= 0 && this.S[g.player]?.alive ? g.player : g.follow;
    this.props.update(this, g, alpha, fxDt, fi >= 0 && this.S[fi]?.alive ? this.S[fi] : null);
    if (g.heist) this.heist.update(this, g, alpha, dt, performance.now() / 1000);

    // Rebuild at most a couple of damaged car textures per frame.
    let builds = 0;
    for (const v of this.V) if (v.sprite.dirty && builds < 3) {
      v.sprite.build();
      builds++;
    }

    const ctx = this.ctx;
    const { w, h, dpr } = this;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, '#070a10');
    bg.addColorStop(1, '#030407');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const sh = this.trauma * this.trauma;
    const t = performance.now() / 1000;
    const sx = sh * 1.1 * (Math.sin(t * 47.3) + Math.sin(t * 31.1 + 1.3) * 0.5) / 1.5;
    const sy = sh * 1.1 * (Math.sin(t * 43.7 + 0.7) + Math.sin(t * 29.3 + 2.1) * 0.5) / 1.5;
    const sr = sh * 0.035 * Math.sin(t * 39.7);

    ctx.save();
    ctx.translate(this.cx, h / 2);
    ctx.rotate(sr);
    ctx.scale(this.cam.zoom, this.cam.zoom * TILT);
    ctx.translate(-this.cam.x + sx, -this.cam.y + sy);

    this.drawPlatform(ctx, g, t);
    if (g.heist) this.heist.drawVaults(ctx);
    this.drawFloor(ctx, g, t);
    if (!g.heist) this.props.drawOpenings(ctx, g, g.arenaR0 + RIM, SLAB * ZL, t);
    for (const f of this.fallers) if (f.far) this.drawFaller(ctx, f);
    this.drawWall(ctx, g, t, true);
    this.drawRings(ctx);
    this.drawGroundLights(ctx, g);
    this.drawTrails(ctx, g);
    this.props.drawGround(ctx);
    if (g.heist) this.heist.drawFloor(ctx, t);
    g.arms?.shadows(ctx);
    this.stackN = clamp(Math.ceil((CAR_HEIGHT * LIFT * this.cam.zoom * dpr) / 1.3), 16, 44);
    for (const wr of this.wrecks) this.drawSinkHole(ctx, wr);
    for (const wr of this.wrecks) if (wr.z >= 0) this.drawShadow(ctx, wr.x, wr.y, wr.a, wr.z, wr.alpha ?? 1);
    for (let i = 0; i < g.n; i++) if (this.S[i].alive) this.drawShadow(ctx, this.S[i].x, this.S[i].y, this.S[i].a, this.V[i].z, 1);
    if (g.player >= 0 && this.S[g.player].alive) this.drawPlayerHalo(ctx, this.S[g.player], t);
    if ((g.mode === 'watch' || g.mode === 'replay') && g.follow >= 0 && this.S[g.follow]?.alive) this.drawFollowHalo(ctx, this.S[g.follow], this.V[g.follow], t);

    // Back-to-front: larger y is nearer the camera.
    const order = [];
    for (let i = 0; i < g.n; i++) if (this.S[i].alive) order.push({ y: this.S[i].y, i });
    for (const wr of this.wrecks) order.push({ y: wr.y, wr });
    this.props.sortables(order);
    if (g.heist) this.heist.sortables(order);
    if (g.arms) g.arms.sortables(order);
    order.sort((p, q) => p.y - q.y);
    for (const o of order) {
      if (o.wr) this.drawWreck(ctx, o.wr);
      else if (o.arm) g.arms.draw(ctx, o.arm, this.V[o.arm.car], ZL);
      else if (o.ob) this.props.drawObstacle(ctx, o.ob, t);
      else if (o.pk) this.props.drawPickup(ctx, o.pk, t);
      else if (o.lt) this.heist.drawLoot(ctx, o.lt, t);
      else if (o.hz) this.heist.drawHazard(ctx, o.hz, t);
      else {
        const s = this.S[o.i];
        const v = this.V[o.i];
        if (s.shield > 0) drawShield(ctx, s, v, t, H, R, CAR_HEIGHT, 'back');
        this.drawCar(ctx, s, v, o.i === g.player, t);
        // A held item rides above the roof; a loaded side shot glows in the flanks.
        if (s.side) this.drawSidePorts(ctx, s, v, t, o.i);
        else if (s.item) drawGem(ctx, s.item, s.x + v.lx, s.y + v.ly, CAR_HEIGHT + v.z + 0.8 + 0.08 * Math.sin(t * 3 + o.i), 0.3, t * 2 + o.i);
        if (s.shield > 0) drawShield(ctx, s, v, t, H, R, CAR_HEIGHT, 'front');
        if (g.heist) this.heist.drawBeacon(ctx, s, v, s.signal, t);
      }
    }

    this.vision.draw(ctx, g, this.S, this.V, this.props.obst, t);
    this.drawParticles(ctx);
    this.props.drawPucks(ctx, (i) => this.V[i]?.rgb ?? WHITE);
    this.drawWall(ctx, g, t, false);
    for (const f of this.fallers) if (!f.far) this.drawFaller(ctx, f);
    ctx.restore();

    this.drawLabels(ctx, g);
    this.vision.overlay(ctx, g, (x, y, z) => this.worldToScreen(x, y, z), (i) => carName(g, i), (c, x, y, w, h, r) => this.glass(c, x, y, w, h, r), FONT, this.insetLeft, this.insetRight);
    this.drawPopups(ctx);
    ctx.drawImage(this.vignette, 0, 0, w, h);
    if (this.flash > 0.001) {
      ctx.fillStyle = css(this.flashCol, this.flash * 0.35);
      ctx.fillRect(0, 0, w, h);
    }
    this.drawHud(ctx, g, dt, t);
  }

  updateFx(g, fxDt, dt) {
    this.trauma = Math.max(0, this.trauma - dt * 1.5);
    this.flash = Math.max(0, this.flash - dt * 3);

    for (let i = 0; i < g.n; i++) {
      const s = this.S[i];
      const v = this.V[i];
      v.flash = Math.max(0, v.flash - dt * 7);
      if (v.shieldHit) v.shieldHit = Math.max(0, v.shieldHit - dt * 4);
      v.squash *= Math.exp(-dt * 14);
      v.bump = Math.max(0, v.bump - dt * 3);
      if (!s.alive) {
        v.trail.length = 0;
        v.wheels = null;
        continue;
      }
      v.sprite.setHp(s.hp);
      if (s.stun > 0) v.flash = Math.max(v.flash, 0.15 + Math.random() * 0.3);
      if (s.regen && fxDt > 0 && Math.random() < 0.25) {
        this.particles.push({ k: 0, x: s.x + rand(-1.2, 1.2), y: s.y + rand(-0.8, 0.8), z: 0.4, vx: 0, vy: 0, vz: rand(2, 3.5), grav: 0, life: 0.6, max: 0.6, c: [86, 232, 146], size: 0.09, drag: 0.5 });
      }
      const sp = Math.hypot(s.vx, s.vy);
      const c = Math.cos(s.a);
      const sn = Math.sin(s.a);

      // Body dynamics: roll outward in turns, pitch under throttle/turbo,
      // plus impulses from hits; a damped spring brings it back.
      if (fxDt > 0) {
        let tx = s.w * s.vy * 0.0042;
        let ty = -s.w * s.vx * 0.0042;
        const pitch = (s.tact > 0 ? -0.14 : 0) - s.thr * 0.045 * clamp(1 - sp / 16, 0.2, 1);
        tx += c * pitch;
        ty += sn * pitch;
        const m = Math.hypot(tx, ty);
        if (m > 0.24) {
          tx *= 0.24 / m;
          ty *= 0.24 / m;
        }
        v.lvx += (150 * (tx - v.lx) - 11 * v.lvx) * fxDt;
        v.lvy += (150 * (ty - v.ly) - 11 * v.lvy) * fxDt;
        v.lx += v.lvx * fxDt;
        v.ly += v.lvy * fxDt;
        const lm = Math.hypot(v.lx, v.ly);
        if (lm > 0.5) {
          v.lx *= 0.5 / lm;
          v.ly *= 0.5 / lm;
        }
        v.vz -= 30 * fxDt;
        v.z += v.vz * fxDt;
        if (v.z <= 0) {
          v.z = 0;
          v.vz = v.vz < -3 ? -v.vz * 0.3 : 0;
        }
      }

      // Trails: rear point while fast or boosting.
      const back = s.a + Math.PI;
      const rx = s.x + Math.cos(back) * (H + R * 0.7);
      const ry = s.y + Math.sin(back) * (H + R * 0.7);
      const strength = s.tact > 0 ? 1 : clamp((sp - 11) / 8, 0, 0.6);
      if (fxDt > 0) {
        v.trail.push({ x: rx, y: ry, s: strength });
        if (v.trail.length > 16) v.trail.shift();
      }
      // Turbo exhaust.
      if (s.tact > 0 && fxDt > 0 && Math.random() < 0.9) this.flames(rx, ry, back, 1, 5);
      // Damaged cars smoke from under the hood; badly damaged ones catch fire.
      if (s.hp < 50 && fxDt > 0) {
        v.smokeAcc += fxDt * (50 - s.hp) * 0.3;
        const hx = s.x + c * 0.9;
        const hy = s.y + sn * 0.9;
        while (v.smokeAcc > 1) {
          v.smokeAcc -= 1;
          const dark = s.hp < 25;
          this.particles.push({ k: 1, x: hx, y: hy, z: 0.9, vx: rand(-0.5, 0.5) - s.vx * 0.15, vy: rand(-0.5, 0.5) - s.vy * 0.15, vz: rand(1.2, 2.4), grav: 0, life: 1.1, max: 1.1, size: 0.3, grow: 1.4, c: dark ? [34, 34, 40] : [110, 116, 130], alpha: dark ? 0.4 : 0.26, drag: 1 });
          if (s.hp < 22 && Math.random() < 0.5) this.flames(hx, hy, Math.random() * TAU, 1, 1.5, 0.85, 3);
        }
      }
      // Skid marks from the rear wheels when sliding or spun out.
      const wx = -H * 0.9;
      const w1 = [s.x + c * wx - sn * 0.7, s.y + sn * wx + c * 0.7];
      const w2 = [s.x + c * wx + sn * 0.7, s.y + sn * wx - c * 0.7];
      const skidA = s.spin > 0 ? 0.3 : clamp((s.slip - 1.2) * 0.06, 0, 0.3);
      if (v.wheels && skidA > 0.01 && fxDt > 0) {
        this.skidLine(v.wheels[0], w1, v.rgb, skidA);
        this.skidLine(v.wheels[1], w2, v.rgb, skidA);
      }
      v.wheels = [w1, w2];
    }

    // Wrecks: ballistic flight, a bounce, then smoulder and fade.
    for (const wr of this.wrecks) {
      wr.t += fxDt;
      if (fxDt <= 0) continue;
      if (!wr.landed) {
        wr.vz -= 30 * fxDt;
        wr.z += wr.vz * fxDt;
      }
      if (!wr.landed && wr.z <= 0) {
        wr.z = 0;
        if (wr.vz < -4) {
          wr.vz = -wr.vz * 0.35;
          wr.va *= 0.5;
          this.smoke(wr.x, wr.y, 6, [60, 64, 74], 0.3, 0.7, 1.6, 0.2);
          this.debris(wr.x, wr.y, 3, BODY_DARK, 5);
          this.addTrauma(0.08);
        } else {
          wr.vz = 0;
          wr.landed = true;
        }
      }
      // Shortly after landing, the floor opens and swallows it.
      if (wr.landed) {
        wr.sink += fxDt;
        wr.vz = 0;
        const k = clamp((wr.sink - 0.35) / 0.9, 0, 1);
        wr.z = -k * k * (CAR_HEIGHT + 0.1);
        wr.clip = true;
      }
      const d = Math.exp(-(wr.z > 0 ? 0.5 : 6) * fxDt);
      wr.vx *= d;
      wr.vy *= d;
      wr.va *= wr.z > 0 ? 1 : d;
      wr.x += wr.vx * fxDt;
      wr.y += wr.vy * fxDt;
      wr.a += wr.va * fxDt;
      wr.lx *= Math.exp(-3 * fxDt);
      wr.ly *= Math.exp(-3 * fxDt);
      wr.alpha = 1;
      if (!wr.landed) {
        wr.smokeAcc += fxDt * (wr.landed ? 5 : 12);
        while (wr.smokeAcc > 1) {
          wr.smokeAcc -= 1;
          this.particles.push({ k: 1, x: wr.x + rand(-0.4, 0.4), y: wr.y + rand(-0.4, 0.4), z: wr.z + 0.4, vx: rand(-0.3, 0.3), vy: rand(-0.3, 0.3), vz: rand(1, 2), grav: 0, life: 1.1, max: 1.1, size: 0.32, grow: 1.4, c: [24, 24, 30], alpha: 0.22 * wr.alpha, drag: 1 });
          if (!wr.landed && Math.random() < 0.5) this.flames(wr.x, wr.y, Math.random() * TAU, 1, 1.2, wr.z + 0.6, 3);
        }
      }
    }
    this.wrecks = this.wrecks.filter((wr) => wr.z > -(CAR_HEIGHT + 0.05) && wr.t < 6);

    // Fallers: keep sliding out over the edge, then drop and tumble.
    for (const f of this.fallers) {
      if (fxDt <= 0) continue;
      f.t += fxDt;
      f.vz -= 26 * fxDt;
      f.z += f.vz * fxDt;
      f.x += f.vx * fxDt;
      f.y += f.vy * fxDt;
      f.a += f.va * fxDt;
      f.alpha = clamp(1 + f.z / (f.far ? 2.5 : 4), 0, 1);
    }
    this.fallers = this.fallers.filter((f) => f.alpha > 0.01);

    if (this.frameNo % 8 === 0 && this.skidCtx) {
      const sc = this.skidCtx;
      sc.globalCompositeOperation = 'destination-out';
      sc.fillStyle = 'rgba(0,0,0,0.05)';
      sc.fillRect(0, 0, this.skid.width, this.skid.height);
      sc.globalCompositeOperation = 'source-over';
    }

    const ps = this.particles;
    let j = 0;
    for (let i = 0; i < ps.length; i++) {
      const p = ps[i];
      p.life -= fxDt;
      if (p.life <= 0) continue;
      const d = Math.exp(-p.drag * fxDt);
      p.vx *= d;
      p.vy *= d;
      p.x += p.vx * fxDt;
      p.y += p.vy * fxDt;
      p.vz -= p.grav * fxDt;
      p.z += p.vz * fxDt;
      if (p.z < 0) {
        p.z = 0;
        if (p.bounce && p.vz < -1.5) {
          p.vz = -p.vz * p.bounce;
          p.vr *= 0.5;
        } else {
          p.vz = 0;
          p.vx *= 0.8;
          p.vy *= 0.8;
          if (p.k === 2) p.vr *= 0.7;
        }
      }
      if (p.k === 2) p.rot += p.vr * fxDt;
      if (p.k === 1) p.size += p.grow * fxDt;
      ps[j++] = p;
    }
    ps.length = j;
    if (ps.length > 2500) ps.splice(0, ps.length - 2500);

    for (const r of this.rings) r.life -= fxDt;
    this.rings = this.rings.filter((r) => r.life > 0);
    for (const p of this.popups) p.life -= dt;
    this.popups = this.popups.filter((p) => p.life > 0);
    for (const wh of this.wallHits) wh.life -= dt;
    this.wallHits = this.wallHits.filter((w) => w.life > 0);
    for (const f of this.feed) f.t += dt;
    this.feed = this.feed.filter((f) => f.t < 5);
    if (this.banner) {
      this.banner.t += dt;
      if (this.banner.dur > 0 && this.banner.t > this.banner.dur) this.banner = null;
    }
    if (this.toastMsg) {
      this.toastMsg.t += dt;
      if (this.toastMsg.t > 1.4) this.toastMsg = null;
    }
  }

  skidLine(p0, p1, rgb, a) {
    const sc = this.skidCtx;
    const o = this.skidHalf;
    sc.strokeStyle = css(mix(rgb, [20, 22, 28], 0.6), a * 0.9);
    sc.lineWidth = 0.24 * SKID_PPU;
    sc.beginPath();
    sc.moveTo((p0[0] + o) * SKID_PPU, (p0[1] + o) * SKID_PPU);
    sc.lineTo((p1[0] + o) * SKID_PPU, (p1[1] + o) * SKID_PPU);
    sc.stroke();
  }

  // ---------- world layers ----------

  /** The arena is a thick round slab floating in the dark. */
  drawPlatform(ctx, g, t) {
    const RP = g.arenaR0 + RIM;
    const dz = SLAB * ZL;
    // Underglow.
    const ug = ctx.createRadialGradient(0, dz + 1.5, RP * 0.6, 0, dz + 1.5, RP * 1.35);
    ug.addColorStop(0, 'rgba(70,120,255,0.10)');
    ug.addColorStop(1, 'rgba(70,120,255,0)');
    ctx.fillStyle = ug;
    ctx.beginPath();
    ctx.arc(0, dz + 1.5, RP * 1.35, 0, TAU);
    ctx.fill();
    // Slab side: the part of the lower disc not covered by the top.
    const side = ctx.createLinearGradient(0, RP - 2, 0, RP + dz);
    side.addColorStop(0, '#1a2130');
    side.addColorStop(0.25, '#121824');
    side.addColorStop(1, '#07090e');
    ctx.fillStyle = side;
    ctx.beginPath();
    ctx.arc(0, 0, RP, 0, Math.PI);
    ctx.arc(0, dz, RP, Math.PI, 0, true);
    ctx.closePath();
    ctx.fill();
    // Panel seams on the side.
    ctx.strokeStyle = 'rgba(255,255,255,0.035)';
    ctx.lineWidth = 0.06;
    ctx.beginPath();
    for (let k = 1; k < 24; k++) {
      const a = (k / 24) * Math.PI;
      const x = Math.cos(a) * RP;
      const y = Math.sin(a) * RP;
      ctx.moveTo(x, y);
      ctx.lineTo(x, y + dz);
    }
    ctx.stroke();
    // A strip of light around the slab.
    ctx.strokeStyle = 'rgba(125,215,255,0.16)';
    ctx.lineWidth = 0.09;
    ctx.beginPath();
    ctx.arc(0, dz * 0.35, RP, 0.02, Math.PI - 0.02);
    ctx.stroke();
    // Top deck (rim).
    const deck = ctx.createRadialGradient(0, 0, g.arenaR0, 0, 0, RP);
    deck.addColorStop(0, '#1b2230');
    deck.addColorStop(1, '#141a25');
    ctx.fillStyle = deck;
    ctx.beginPath();
    ctx.arc(0, 0, RP, 0, TAU);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.10)';
    ctx.lineWidth = 0.06;
    ctx.beginPath();
    ctx.arc(0, 0, RP - 0.03, 0, TAU);
    ctx.stroke();
    // Rim studs.
    ctx.fillStyle = 'rgba(125,215,255,0.22)';
    const n = Math.round(RP * 2.2);
    for (let k = 0; k < n; k++) {
      const a = (k / n) * TAU;
      ctx.beginPath();
      ctx.arc(Math.cos(a) * (RP - RIM * 0.45), Math.sin(a) * (RP - RIM * 0.45), 0.09, 0, TAU);
      ctx.fill();
    }
  }

  drawFloor(ctx, g, t) {
    const R0 = g.arenaR0;
    const Rc = g.arenaR;
    const RF = R0 + 0.35;
    const grad = ctx.createRadialGradient(-R0 * 0.25, -R0 * 0.35, 0, 0, 0, RF);
    grad.addColorStop(0, '#182131');
    grad.addColorStop(0.6, '#111824');
    grad.addColorStop(1, '#0c111a');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(0, 0, RF, 0, TAU);
    ctx.fill();

    ctx.save();
    ctx.beginPath();
    ctx.arc(0, 0, RF, 0, TAU);
    ctx.clip();
    // Floor plates.
    ctx.strokeStyle = 'rgba(150,185,255,0.055)';
    ctx.lineWidth = 0.05;
    ctx.beginPath();
    const step = 3;
    const lim = Math.ceil((RF + 1) / step) * step;
    for (let v = -lim; v <= lim; v += step) {
      ctx.moveTo(v, -lim);
      ctx.lineTo(v, lim);
      ctx.moveTo(-lim, v);
      ctx.lineTo(lim, v);
    }
    ctx.stroke();
    // Rivets at plate corners.
    ctx.fillStyle = 'rgba(150,185,255,0.07)';
    for (let x = -lim; x <= lim; x += step) {
      for (let y = -lim; y <= lim; y += step) {
        if (x * x + y * y > RF * RF) continue;
        ctx.fillRect(x - 0.07, y - 0.07, 0.14, 0.14);
      }
    }
    // Centre mark + where the walls will end up.
    ctx.strokeStyle = 'rgba(150,185,255,0.09)';
    ctx.lineWidth = 0.1;
    ctx.beginPath();
    ctx.arc(0, 0, 3, 0, TAU);
    ctx.stroke();
    if (!g.heist) {
      ctx.setLineDash([0.6, 0.6]);
      ctx.strokeStyle = 'rgba(255,70,92,0.08)';
      ctx.beginPath();
      ctx.arc(0, 0, g.arenaMin ?? R0 * 0.22, 0, TAU);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    if (Rc < R0 - 0.02) {
      ctx.beginPath();
      ctx.arc(0, 0, RF, 0, TAU);
      ctx.arc(0, 0, Rc, 0, TAU, true);
      ctx.fillStyle = 'rgba(255,45,70,0.075)';
      ctx.fill();
      ctx.save();
      ctx.clip();
      ctx.strokeStyle = 'rgba(255,70,92,0.1)';
      ctx.lineWidth = 0.16;
      ctx.beginPath();
      const off = (t * 1.2) % 1.6;
      for (let v = -2 * lim; v <= 2 * lim; v += 1.6) {
        ctx.moveTo(v + off, -lim);
        ctx.lineTo(v + off + 2 * lim, lim);
      }
      ctx.stroke();
      ctx.restore();
    }
    // Soft key light.
    ctx.globalCompositeOperation = 'lighter';
    const key = ctx.createRadialGradient(-R0 * 0.2, -R0 * 0.3, 0, -R0 * 0.2, -R0 * 0.3, R0 * 1.1);
    key.addColorStop(0, 'rgba(120,150,255,0.05)');
    key.addColorStop(1, 'rgba(120,150,255,0)');
    ctx.fillStyle = key;
    ctx.fillRect(-RF, -RF, RF * 2, RF * 2);
    ctx.globalCompositeOperation = 'source-over';
    ctx.restore();

    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.skid, -this.skidHalf, -this.skidHalf, this.skidHalf * 2, this.skidHalf * 2);
  }

  /** The closing wall is a glowing energy curtain. Far half behind the cars, near half in front. */
  drawWall(ctx, g, t, far) {
    const Rc = g.arenaR;
    const range = g.arenaR0 - (g.arenaMin ?? g.arenaR0 * 0.22);
    const heat = range > 0 ? clamp((g.arenaR0 - Rc) / range, 0, 1) : 0;
    const closing = heat > 0 && g.time < (g.shrinkEnd ?? 90);
    const pulse = closing ? 0.5 + 0.5 * Math.sin(t * 7) : 0;
    const col = heat > 0 ? mix(COOL, DANGER, 0.45 + 0.55 * heat) : COOL;
    const a0 = far ? Math.PI : 0;
    const a1 = far ? TAU : Math.PI;
    const k = far ? 1 : 0.6;
    const gaps = this.props.gaps;

    ctx.lineCap = 'butt';
    ctx.globalCompositeOperation = 'lighter';
    // Ground glow.
    for (const [lw, a] of [[1.6, 0.05], [0.7, 0.1]]) {
      ctx.strokeStyle = css(col, a * k * (1 + pulse * 0.6));
      ctx.lineWidth = lw;
      ctx.beginPath();
      arcsPath(ctx, gaps, 0, 0, Rc, a0, a1);
      ctx.stroke();
    }
    // Curtain: stacked bands fading upward.
    const N = 12;
    const hz = (WALL_H * ZL) / N;
    ctx.lineWidth = hz * 1.35;
    for (let i = 0; i < N; i++) {
      const f = i / N;
      ctx.strokeStyle = css(col, 0.16 * k * Math.pow(1 - f, 1.6) * (1 + pulse * 0.5));
      ctx.beginPath();
      arcsPath(ctx, gaps, 0, -(i + 0.5) * hz, Rc, a0, a1);
      ctx.stroke();
    }
    // Scanlines drifting up the curtain.
    const s = (t * 0.6) % 1;
    ctx.strokeStyle = css(mix(col, WHITE, 0.4), 0.18 * k * (1 - s));
    ctx.lineWidth = 0.05;
    ctx.beginPath();
    arcsPath(ctx, gaps, 0, -s * WALL_H * ZL, Rc, a0, a1);
    ctx.stroke();
    for (const wh of this.wallHits) {
      if ((Math.sin(wh.ang) < 0) !== far) continue;
      const q = wh.life / wh.max;
      const spread = 0.16 + 0.1 * wh.s;
      for (let i = 0; i < 6; i++) {
        ctx.strokeStyle = css(HOT, 0.55 * q * (0.4 + wh.s) * (1 - i / 6));
        ctx.lineWidth = hz * 2;
        ctx.beginPath();
        ctx.arc(0, -i * hz * 2, Rc, wh.ang - spread * (1 + (1 - q)), wh.ang + spread * (1 + (1 - q)));
        ctx.stroke();
      }
    }
    ctx.globalCompositeOperation = 'source-over';
    // Hard base and top edges.
    ctx.strokeStyle = css(mix(col, WHITE, 0.35), far ? 0.95 : 0.8);
    ctx.lineWidth = 0.14;
    ctx.beginPath();
    arcsPath(ctx, gaps, 0, 0, Rc, a0, a1);
    ctx.stroke();
    ctx.strokeStyle = css(mix(col, WHITE, 0.5), 0.35 * k);
    ctx.lineWidth = 0.05;
    ctx.beginPath();
    arcsPath(ctx, gaps, 0, -WALL_H * ZL, Rc, a0, a1);
    ctx.stroke();

    this.props.drawPosts(ctx, g, col, far, WALL_H);

    if (closing && !far) {
      ctx.setLineDash([0.5, 0.9]);
      ctx.lineDashOffset = -t * 2.5;
      ctx.strokeStyle = css(DANGER, 0.35 + pulse * 0.3);
      ctx.lineWidth = 0.12;
      ctx.beginPath();
      arcsPath(ctx, gaps, 0, 0, Rc + 0.75, 0, TAU);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  /** Headlight pools and brake glow on the floor. */
  drawGroundLights(ctx, g) {
    ctx.globalCompositeOperation = 'lighter';
    for (let i = 0; i < g.n; i++) {
      const s = this.S[i];
      if (!s.alive) continue;
      const v = this.V[i];
      ctx.save();
      ctx.translate(s.x, s.y);
      ctx.rotate(s.a);
      for (const k of [0, 1]) {
        if (!v.sprite.lights[k]) continue;
        const y = k === 0 ? -0.46 : 0.46;
        const x0 = H + R - 0.3;
        const gr = ctx.createLinearGradient(x0, 0, x0 + 6, 0);
        gr.addColorStop(0, 'rgba(255,240,205,0.11)');
        gr.addColorStop(1, 'rgba(255,240,205,0)');
        ctx.fillStyle = gr;
        ctx.beginPath();
        ctx.moveTo(x0, y - 0.15);
        ctx.lineTo(x0 + 6, y * 3.2 - 1.3);
        ctx.lineTo(x0 + 6, y * 3.2 + 1.3);
        ctx.lineTo(x0, y + 0.15);
        ctx.closePath();
        ctx.fill();
      }
      if (s.thr < -0.1) {
        const gr = ctx.createRadialGradient(-H - R, 0, 0, -H - R, 0, 1.6);
        gr.addColorStop(0, 'rgba(255,50,80,0.28)');
        gr.addColorStop(1, 'rgba(255,50,80,0)');
        ctx.fillStyle = gr;
        ctx.fillRect(-H - R - 1.6, -1.6, 3.2, 3.2);
      }
      ctx.restore();
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  drawTrails(ctx, g) {
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineCap = 'round';
    const lift = -0.35 * ZL;
    for (let i = 0; i < g.n; i++) {
      const v = this.V[i];
      const tr = v.trail;
      if (!this.S[i].alive || tr.length < 2) continue;
      for (let k = 1; k < tr.length; k++) {
        const p0 = tr[k - 1];
        const p1 = tr[k];
        const f = k / tr.length;
        const s = Math.min(p0.s, p1.s);
        if (s <= 0.01) continue;
        ctx.strokeStyle = css(mix(v.rgb, WHITE, 0.2), 0.3 * f * s);
        ctx.lineWidth = 0.2 + 0.9 * f * s;
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y + lift);
        ctx.lineTo(p1.x, p1.y + lift);
        ctx.stroke();
      }
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  drawShadow(ctx, x, y, a, z, alpha) {
    const sh = this.shadow;
    const spread = 1 + z * 0.12;
    ctx.save();
    ctx.globalAlpha = (0.9 * alpha) / (1 + z * 0.5);
    ctx.translate(x + 0.3 + z * 0.25, y + 0.35 + z * 0.3);
    ctx.rotate(a);
    ctx.scale(spread, spread);
    ctx.drawImage(sh.canvas, -sh.ox * sh.scale, -sh.oy * sh.scale, sh.canvas.width * sh.scale, sh.canvas.height * sh.scale);
    ctx.restore();
  }

  drawPlayerHalo(ctx, s, t) {
    ctx.save();
    ctx.translate(s.x, s.y);
    const ready = s.tcd <= 0.001;
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'rgba(255,225,77,0.09)';
    ctx.lineWidth = 0.16;
    ctx.beginPath();
    ctx.arc(0, 0, 2.6, 0, TAU);
    ctx.stroke();
    ctx.strokeStyle = ready ? `rgba(255,225,77,${0.45 + 0.25 * Math.sin(t * 6)})` : 'rgba(255,225,77,0.5)';
    ctx.lineWidth = 0.16;
    ctx.beginPath();
    ctx.arc(0, 0, 2.6, -Math.PI / 2, -Math.PI / 2 + TAU * (1 - s.tcd));
    ctx.stroke();
    ctx.restore();
  }

  drawFollowHalo(ctx, s, v, t) {
    ctx.save();
    ctx.translate(s.x, s.y);
    ctx.strokeStyle = css(v.rgb, 0.35 + 0.15 * Math.sin(t * 4));
    ctx.lineWidth = 0.12;
    ctx.setLineDash([0.4, 0.4]);
    ctx.lineDashOffset = t;
    ctx.beginPath();
    ctx.arc(0, 0, 2.8, 0, TAU);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  /**
   * Draw a car's slice stack. b: body state {lx, ly, z, squash, squashAng}.
   * Each slice gets its own transform: ground position, lifted by height,
   * shifted by the body lean (more at the top), squashed, rotated.
   */
  drawStack(ctx, sprite, x, y, a, b, from = 0, to = 1) {
    const base = ctx.getTransform();
    const { a: a0, b: b0, c: c0, d: d0, e: e0, f: f0 } = base;
    let l11 = Math.cos(a);
    let l21 = Math.sin(a);
    let l12 = -l21;
    let l22 = l11;
    if (b.squash > 0.002) {
      // R(sa) * S(1 - q, 1 + 0.55 q) * R(a - sa)
      const q = b.squash;
      const sa = b.squashAng;
      const cs = Math.cos(sa);
      const ss = Math.sin(sa);
      const kx = 1 - q;
      const ky = 1 + q * 0.55;
      const r = a - sa;
      const cr = Math.cos(r);
      const sr = Math.sin(r);
      // M1 = R(sa) * S
      const m11 = cs * kx;
      const m12 = -ss * ky;
      const m21 = ss * kx;
      const m22 = cs * ky;
      l11 = m11 * cr + m12 * sr;
      l12 = -m11 * sr + m12 * cr;
      l21 = m21 * cr + m22 * sr;
      l22 = -m21 * sr + m22 * cr;
    }
    const A = a0 * l11 + c0 * l21;
    const B = b0 * l11 + d0 * l21;
    const C = a0 * l12 + c0 * l22;
    const D = b0 * l12 + d0 * l22;
    const n = this.stackN;
    const dw = TEX_W / PPU;
    const dh = TEX_H / PPU;
    const ox = -OX / PPU;
    const oy = -OY / PPU;
    const img = sprite.atlas;
    const k0 = Math.floor(from * n);
    const k1 = Math.ceil(to * n);
    for (let k = k0; k < k1; k++) {
      const zl = ((k + 0.5) / n) * CAR_HEIGHT;
      const si = Math.min(SLICES - 1, ((zl / CAR_HEIGHT) * SLICES) | 0);
      const f = clamp((zl - 0.3) / 0.9, 0, 1);
      const tx = x + b.lx * f;
      if (b.clip && zl + b.z < 0) continue;
      const ty = y + b.ly * f - (zl + b.z) * ZL;
      ctx.setTransform(A, B, C, D, a0 * tx + c0 * ty + e0, b0 * tx + d0 * ty + f0);
      ctx.drawImage(img, 0, si * TEX_H, TEX_W, TEX_H, ox, oy, dw, dh);
    }
    ctx.setTransform(base);
  }

  /** Transform to car-local coordinates at height z (for flames etc). */
  localAt(ctx, s, v, z) {
    const f = clamp((z - 0.3) / 0.9, 0, 1);
    ctx.translate(s.x + v.lx * f, s.y + v.ly * f - (z + v.z) * ZL);
    ctx.rotate(s.a);
  }

  drawCar(ctx, s, v, isPlayer, t) {
    // Turbo flame sits behind the car: draw it before the body when the
    // car's rear points away from the camera, after it otherwise.
    const flameBehind = Math.sin(s.a) > 0;
    if (s.tact > 0 && flameBehind) this.drawFlame(ctx, s, v);
    this.drawStack(ctx, v.sprite, s.x, s.y, s.a, v);
    if (v.flash > 0.02) {
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = v.flash * 0.55;
      this.drawStack(ctx, v.sprite, s.x, s.y, s.a, v, 0.4, 1);
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
    }
    if (s.tact > 0 && !flameBehind) this.drawFlame(ctx, s, v);
    if (s.stun > 0) drawStun(ctx, s, v);

    // Bumper glow after a bump (the armour "rings").
    if (v.bump > 0.02) {
      ctx.save();
      this.localAt(ctx, s, v, 0.35);
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = css(mix(v.rgb, WHITE, 0.3), 0.7 * v.bump);
      ctx.lineWidth = 0.32;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (const [px, py] of PLOW_EDGE) ctx.lineTo(px + 0.08, py * 1.04);
      ctx.stroke();
      ctx.restore();
    }
    // Brake lights glow on the body.
    if (s.thr < -0.1) {
      const [tx, ty, tz] = v.sprite.tail;
      ctx.save();
      this.localAt(ctx, s, v, tz);
      ctx.globalCompositeOperation = 'lighter';
      ctx.fillStyle = 'rgba(255,60,90,0.6)';
      for (const y of [-ty, ty]) {
        ctx.beginPath();
        ctx.arc(tx + 0.05, y, 0.2, 0, TAU);
        ctx.fill();
      }
      ctx.restore();
    }
    // Spun out: dizzy stars orbit above the roof.
    if (s.spin > 0) {
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      for (let k = 0; k < 3; k++) {
        const a = t * 7 + (k * TAU) / 3;
        const px = s.x + v.lx + Math.cos(a) * 0.8;
        const py = s.y + v.ly + Math.sin(a) * 0.8 - (CAR_HEIGHT + 0.45 + v.z) * ZL;
        ctx.fillStyle = `rgba(255,236,150,${0.55 + 0.4 * Math.sin(a)})`;
        ctx.beginPath();
        for (let p = 0; p < 10; p++) {
          const r = p % 2 ? 0.08 : 0.2;
          const q = (p / 10) * TAU + t * 3;
          ctx.lineTo(px + Math.cos(q) * r, py + Math.sin(q) * r * TILT);
        }
        ctx.fill();
      }
      ctx.restore();
    }
  }

  drawFlame(ctx, s, v) {
    const k = clamp(s.tact / 0.45, 0, 1);
    const len = (1.2 + Math.random() * 0.8) * (0.4 + 0.6 * k);
    const bx = -H - R + 0.1;
    ctx.save();
    this.localAt(ctx, s, v, 0.4);
    ctx.globalCompositeOperation = 'lighter';
    const fg = ctx.createLinearGradient(bx, 0, bx - len, 0);
    fg.addColorStop(0, 'rgba(255,245,215,0.95)');
    fg.addColorStop(0.35, 'rgba(255,170,60,0.75)');
    fg.addColorStop(1, 'rgba(255,80,30,0)');
    ctx.fillStyle = fg;
    ctx.beginPath();
    ctx.moveTo(bx, -0.45);
    ctx.quadraticCurveTo(bx - len * 0.5, -0.32, bx - len, 0);
    ctx.quadraticCurveTo(bx - len * 0.5, 0.32, bx, 0.45);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  drawWreck(ctx, wr) {
    this.drawStack(ctx, wr.sprite, wr.x, wr.y, wr.a, wr);
  }

  /** The floor hatch a wreck sinks through: opens under it, closes after. */
  /** Rev 2: the loaded side shot, a charged port mid-flank on each side (camera-facing ones only). */
  drawSidePorts(ctx, s, v, t, i) {
    const cx = s.x + v.lx;
    const cy = s.y + v.ly;
    const fx = Math.cos(s.a);
    const fy = Math.sin(s.a);
    const z = CAR_HEIGHT * 0.52 + v.z;
    const col = ZAP;
    const pulse = 0.75 + 0.25 * Math.sin(t * 7 + i * 1.3);
    for (const k of [1, -1]) {
      const nx = -fy * k;
      const ny = fx * k;
      if (ny < -0.3) continue; // that side faces away; the body hides it
      const px = cx + nx * (R + 0.03);
      const py = cy + ny * (R + 0.03) - z * ZL;
      const face = Math.min(1, 0.45 + ny);
      const gr = ctx.createRadialGradient(px, py, 0, px, py, 0.6);
      gr.addColorStop(0, css(col, 0.7 * pulse * face));
      gr.addColorStop(1, css(col, 0));
      ctx.fillStyle = gr;
      ctx.beginPath();
      ctx.arc(px, py, 0.6, 0, TAU);
      ctx.fill();
      // The port: a dark socket with a hot core, squashed along the body.
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(Math.atan2(fy * TILT, fx));
      ctx.fillStyle = 'rgba(10,12,18,0.85)';
      ctx.beginPath();
      ctx.ellipse(0, 0, 0.26, 0.13 + 0.05 * face, 0, 0, TAU);
      ctx.fill();
      ctx.fillStyle = css(mix(col, WHITE, 0.55), 0.8 + 0.2 * pulse);
      ctx.beginPath();
      ctx.ellipse(0, 0, 0.15, 0.07 + 0.04 * face, 0, 0, TAU);
      ctx.fill();
      ctx.restore();
    }
  }

  drawSinkHole(ctx, wr) {
    if (!wr.landed) return;
    const open = clamp(wr.sink / 0.3, 0, 1) * clamp((1.6 - wr.sink) / 0.3, 0, 1);
    if (open <= 0) return;
    ctx.save();
    ctx.translate(wr.x, wr.y);
    ctx.rotate(wr.a);
    ctx.beginPath();
    ctx.roundRect(-(H + R + 0.15) * open, -(R + 0.15) * open, 2 * (H + R + 0.15) * open, 2 * (R + 0.15) * open, (R + 0.15) * open);
    ctx.fillStyle = '#020306';
    ctx.fill();
    ctx.strokeStyle = 'rgba(150,185,255,0.25)';
    ctx.lineWidth = 0.06;
    ctx.stroke();
    ctx.restore();
  }

  drawFaller(ctx, f) {
    if (f.alpha <= 0) return;
    ctx.globalAlpha = f.alpha;
    if (f.clip && f.z < 0.2) {
      // Into a sinkhole: only what is inside the hole's mouth shows.
      ctx.save();
      ctx.beginPath();
      ctx.arc(f.clip.x, f.clip.y, f.clip.r, 0, TAU);
      ctx.clip();
      this.drawStack(ctx, f.sprite, f.x, f.y, f.a, f);
      ctx.restore();
    } else this.drawStack(ctx, f.sprite, f.x, f.y, f.a, f);
    ctx.globalAlpha = 1;
  }

  drawParticles(ctx) {
    const ps = this.particles;
    // Normal blend: smoke + debris.
    for (const p of ps) {
      const f = p.life / p.max;
      const py = p.y - p.z * ZL;
      if (p.k === 1) {
        const r = p.size * 1.5;
        ctx.globalAlpha = p.alpha * f * 1.4;
        ctx.drawImage(softSprite(p.c), p.x - r, py - r, r * 2, r * 2);
        ctx.globalAlpha = 1;
      } else if (p.k === 2) {
        // Ground contact shadow, then the chunk.
        if (p.z > 0.05) {
          ctx.fillStyle = `rgba(0,0,0,${0.25 * Math.min(1, f * 2)})`;
          ctx.fillRect(p.x - p.size / 2, p.y - p.size / 4, p.size, p.size / 2);
        }
        ctx.save();
        ctx.translate(p.x, py);
        ctx.rotate(p.rot);
        ctx.fillStyle = css(p.c, Math.min(1, f * 2));
        ctx.fillRect(-p.size / 2, -p.size / 4, p.size, p.size / 2);
        ctx.fillStyle = `rgba(255,255,255,${0.25 * Math.min(1, f * 2)})`;
        ctx.fillRect(-p.size / 2, -p.size / 4, p.size, p.size / 8);
        ctx.restore();
      }
    }
    // Additive: sparks + flames.
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineCap = 'round';
    for (const p of ps) {
      const f = p.life / p.max;
      const py = p.y - p.z * ZL;
      if (p.k === 0) {
        ctx.strokeStyle = css(p.c, f);
        ctx.lineWidth = p.size;
        ctx.beginPath();
        ctx.moveTo(p.x, py);
        ctx.lineTo(p.x - p.vx * 0.035, py - (p.vy - p.vz * ZL) * 0.035);
        ctx.stroke();
      } else if (p.k === 4) {
        // Blast flash: a quick bright dome.
        const r = p.size * (1.15 - 0.5 * f);
        ctx.globalAlpha = f * 0.8;
        ctx.drawImage(glow(p.c), p.x - r, py - r, r * 2, r * 2);
        ctx.globalAlpha = 1;
      } else if (p.k === 3) {
        const r = p.size * (0.5 + 0.9 * f);
        ctx.globalAlpha = Math.min(1, f * 1.2);
        ctx.drawImage(FIRE[Math.min(4, (f * 5) | 0)], p.x - r, py - r, r * 2, r * 2);
        ctx.globalAlpha = 1;
      }
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  drawRings(ctx) {
    ctx.globalCompositeOperation = 'lighter';
    for (const r of this.rings) {
      const k = 1 - r.life / r.max;
      const e = 1 - Math.pow(1 - k, 3);
      ctx.strokeStyle = css(r.col, (1 - k) * 0.85);
      ctx.lineWidth = r.width * (1 - k * 0.6);
      ctx.beginPath();
      ctx.arc(r.x, r.y, lerp(r.r0, r.r1, e), 0, TAU);
      ctx.stroke();
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  // ---------- screen space ----------

  drawLabels(ctx, g) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < g.n; i++) {
      const s = this.S[i];
      if (!s.alive) continue;
      const v = this.V[i];
      const [x, y0] = this.worldToScreen(s.x + v.lx, s.y + v.ly, CAR_HEIGHT + v.z);
      const y = y0 - R * TILT * this.cam.zoom - (s.item && !s.side ? 30 : 16);
      const me = i === g.player;
      const focus = me || i === g.follow;
      ctx.font = `${focus ? 750 : 650} ${me ? 11 : 10}px ${FONT}`;
      ctx.letterSpacing = '1.5px';
      ctx.lineWidth = 3;
      ctx.strokeStyle = 'rgba(0,0,0,0.45)';
      ctx.strokeText(carName(g, i), x, y);
      ctx.fillStyle = css(me ? WHITE : mix(v.rgb, WHITE, 0.3), focus ? 0.95 : 0.7);
      ctx.fillText(carName(g, i), x, y);
      ctx.letterSpacing = '0px';
      // The blast tank: two pips beside the name, lit when loaded; the first fills as it warms up.
      if (g.heist) {
        const px = x + ctx.measureText(carName(g, i)).width / 2 + 9 + carName(g, i).length * 0.75;
        for (let k = 0; k < 2; k++) {
          const full = s.blasts > k ? 1 : k === 0 ? s.warm : 0;
          ctx.beginPath();
          ctx.arc(px + k * 8, y - 0.5, 2.6, 0, TAU);
          ctx.fillStyle = 'rgba(0,0,0,0.5)';
          ctx.fill();
          ctx.strokeStyle = 'rgba(220,228,245,0.35)';
          ctx.lineWidth = 0.8;
          ctx.stroke();
          if (full <= 0) continue;
          ctx.fillStyle = full >= 1 ? '#fff3cf' : 'rgba(220,228,245,0.4)';
          ctx.beginPath();
          ctx.moveTo(px + k * 8, y - 0.5);
          ctx.arc(px + k * 8, y - 0.5, 2.6, -Math.PI / 2, -Math.PI / 2 + TAU * full);
          ctx.fill();
        }
      }
      // Health: a slim bar under the name, shown once the car has taken damage.
      if (s.hp < 99.5 && i !== g.player) {
        const bw = 26;
        const hp = clamp(s.hp / 100, 0, 1);
        const recent = g.time - v.lastDmg < 0.3;
        const low = s.hp < 35;
        ctx.fillStyle = 'rgba(6,8,14,0.6)';
        ctx.beginPath();
        ctx.roundRect(x - bw / 2 - 1.5, y + 7.5, bw + 3, 5, 2.5);
        ctx.fill();
        ctx.fillStyle = recent ? '#ffffff' : low ? css(DANGER, 0.8 + 0.2 * Math.sin(g.time * 10)) : css(mix(v.rgb, WHITE, 0.25), 0.95);
        ctx.beginPath();
        ctx.roundRect(x - bw / 2, y + 9, Math.max(2, bw * hp), 2, 1);
        ctx.fill();
      }
    }
  }

  drawPopups(ctx) {
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const p of this.popups) {
      const age = p.max - p.life;
      const [x, y] = this.worldToScreen(p.x, p.y, 1.6);
      const sc = age < 0.18 ? easeOutBack(age / 0.18) : 1;
      const a = clamp(p.life / (p.max * 0.4), 0, 1);
      ctx.save();
      ctx.translate(x, y - (age / p.max) * p.rise);
      ctx.scale(sc, sc);
      ctx.font = `900 ${p.size}px ${FONT}`;
      ctx.lineWidth = 4;
      ctx.strokeStyle = `rgba(0,0,0,${0.55 * a})`;
      ctx.strokeText(p.text, 0, 0);
      ctx.fillStyle = css(p.col, a);
      ctx.fillText(p.text, 0, 0);
      ctx.restore();
    }
  }

  drawPlayerPanel(ctx, g, t, w, h, pad) {
    const s = this.S[g.player];
    const v = this.V[g.player];
    const v2 = g.version !== 1;
    const H0 = 68;
    const cy = h - pad - H0 / 2 + 4;
    const blocks = [142, 124, ...(v2 ? [46, 46] : []), 64];
    const gap = 18;
    const total = blocks.reduce((p, q) => p + q, 0) + gap * (blocks.length - 1);
    let x = w / 2 - total / 2;
    this.glass(ctx, x - 18, cy - H0 / 2, total + 36, H0, 20);
    const small = (text, x0, y0, col, align = 'left') => {
      ctx.textAlign = align;
      ctx.textBaseline = 'middle';
      ctx.font = `700 9px ${FONT}`;
      ctx.letterSpacing = '2px';
      ctx.fillStyle = col;
      ctx.fillText(text, x0, y0);
      ctx.letterSpacing = '0px';
    };
    const keycap = (label, x0, y0) => {
      ctx.font = `800 9px ${FONT}`;
      const kw = Math.max(14, ctx.measureText(label).width + 8);
      ctx.fillStyle = 'rgba(255,255,255,0.1)';
      ctx.beginPath();
      ctx.roundRect(x0, y0 - 7, kw, 14, 4);
      ctx.fill();
      ctx.fillStyle = 'rgba(232,237,247,0.8)';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, x0 + kw / 2, y0 + 0.5);
      return kw;
    };

    // Hull dial.
    const hp = clamp(s.hp / 100, 0, 1);
    const recent = g.time - v.lastDmg < 0.25;
    const hcol = recent ? WHITE : s.hp < 35 ? DANGER : s.hp < 50 ? [255, 166, 77] : [255, 225, 77];
    const dx = x + 25;
    const rr = 21;
    ctx.lineCap = 'round';
    ctx.lineWidth = 5;
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.beginPath();
    ctx.arc(dx, cy, rr, Math.PI * 0.75, Math.PI * 2.25);
    ctx.stroke();
    if (hp > 0) {
      ctx.strokeStyle = css(hcol, s.hp < 35 ? 0.75 + 0.25 * Math.sin(t * 9) : 1);
      ctx.beginPath();
      ctx.arc(dx, cy, rr, Math.PI * 0.75, Math.PI * (0.75 + 1.5 * hp));
      ctx.stroke();
    }
    ctx.lineCap = 'butt';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `800 16px ${MONO}`;
    ctx.fillStyle = '#eef2fa';
    ctx.fillText(`${Math.ceil(Math.max(0, s.hp))}`, dx, cy + 1);
    const status = s.regen ? ['REPAIRING', 'rgba(86,232,146,0.95)'] : s.hp < 35 ? ['AXLE BENT', css(DANGER, 0.9)] : s.hp < 50 ? ['LOSING POWER', 'rgba(255,166,77,0.9)'] : ['', ''];
    small('HULL', x + 58, cy - (status[0] ? 8 : 0), 'rgba(220,228,245,0.55)');
    if (status[0]) small(status[0], x + 58, cy + 8, status[1]);
    x += blocks[0] + gap;

    // Boost: 10 cells, 4 per boost.
    const fuel = v2 ? clamp(s.energy, 0, 1) : 1 - s.tcd;
    const shots = v2 ? Math.floor(s.energy / TURBO_COST + 1e-4) : s.tcd <= 0.001 ? 1 : 0;
    small('BOOST', x, cy - 14, shots ? '#ffc36b' : 'rgba(220,228,245,0.45)');
    keycap('SPACE', x + 48, cy - 14);
    const cells = v2 ? 10 : 8;
    const per = v2 ? Math.round(TURBO_COST * 10) : 8;
    let cx0 = x;
    for (let k = 0; k < cells; k++) {
      const filled = clamp(fuel * cells - k, 0, 1);
      const group = Math.floor(k / per);
      const ready = group < shots;
      ctx.beginPath();
      ctx.moveTo(cx0 + 3, cy + 2);
      ctx.lineTo(cx0 + 11, cy + 2);
      ctx.lineTo(cx0 + 8, cy + 16);
      ctx.lineTo(cx0, cy + 16);
      ctx.closePath();
      ctx.fillStyle = 'rgba(255,255,255,0.07)';
      ctx.fill();
      if (filled > 0) {
        ctx.fillStyle = ready ? `rgba(255,190,90,${0.85 + 0.15 * Math.sin(t * 8)})` : `rgba(255,190,90,${0.35 * filled})`;
        ctx.fill();
      }
      cx0 += 11 + ((k + 1) % per === 0 ? 6 : 1.5);
    }
    x += blocks[1] + gap;

    if (v2) {
      // Item key-cap: the gem itself, turning.
      const kx = x;
      const ky = cy - 23;
      ctx.fillStyle = s.item ? css(ITEM_COL[s.item], 0.1) : 'rgba(255,255,255,0.03)';
      ctx.strokeStyle = s.item ? css(ITEM_COL[s.item], 0.55) : 'rgba(255,255,255,0.12)';
      ctx.lineWidth = 1.2;
      if (!s.item) ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.roundRect(kx, ky, 46, 46, 12);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
      if (s.item) {
        ctx.save();
        ctx.translate(kx + 23, ky + 27);
        ctx.scale(11, 11 * TILT);
        drawGem(ctx, s.item, 0, 0, 0, 1, t * 1.6);
        ctx.restore();
      }
      if (s.side) {
        // Side shot: arrows out of both flanks.
        ctx.strokeStyle = css(ZAP, 0.9);
        ctx.lineWidth = 1.6;
        ctx.lineCap = 'round';
        ctx.beginPath();
        for (const [ax, d] of [[kx + 7, -1], [kx + 39, 1]]) {
          ctx.moveTo(ax - 2.5 * d, ky + 21);
          ctx.lineTo(ax + 1.5 * d, ky + 25);
          ctx.lineTo(ax - 2.5 * d, ky + 29);
        }
        ctx.stroke();
        ctx.lineCap = 'butt';
      } else if (!s.item && g.rev >= 2) {
        // Reloading: a sweep that fills as the next side shot charges.
        const pc = ZAP;
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = 'rgba(255,255,255,0.08)';
        ctx.beginPath();
        ctx.arc(kx + 23, ky + 25, 11, 0, TAU);
        ctx.stroke();
        ctx.strokeStyle = css(pc, 0.75);
        ctx.beginPath();
        ctx.arc(kx + 23, ky + 25, 11, -Math.PI / 2, -Math.PI / 2 + TAU * s.reload);
        ctx.stroke();
      }
      keycap('E', kx - 5, ky + 2);
      x += blocks[2] + gap;

      // Blast key-cap: a burst, and one pip per charge left.
      const bx = x;
      const on = s.blasts > 0;
      ctx.fillStyle = on ? 'rgba(255,170,90,0.1)' : 'rgba(255,255,255,0.03)';
      ctx.strokeStyle = on ? 'rgba(255,170,90,0.5)' : 'rgba(255,255,255,0.1)';
      ctx.beginPath();
      ctx.roundRect(bx, ky, 46, 46, 12);
      ctx.fill();
      ctx.stroke();
      const ix = bx + 23;
      const iy = ky + 20;
      ctx.strokeStyle = on ? '#ffd9a0' : 'rgba(220,228,245,0.25)';
      ctx.lineWidth = 2;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.arc(ix, iy, 4.5, 0, TAU);
      for (let k = 0; k < 8; k++) {
        const a = (k / 8) * TAU;
        ctx.moveTo(ix + Math.cos(a) * 8, iy + Math.sin(a) * 8);
        ctx.lineTo(ix + Math.cos(a) * 12, iy + Math.sin(a) * 12);
      }
      ctx.stroke();
      ctx.lineCap = 'butt';
      for (let k = 0; k < BLASTS; k++) {
        ctx.fillStyle = k < s.blasts ? '#ffb070' : 'rgba(220,228,245,0.18)';
        ctx.beginPath();
        ctx.arc(ix - 5 + k * 10, ky + 38, 3, 0, TAU);
        ctx.fill();
      }
      keycap('Q', bx - 5, ky + 2);
      x += blocks[3] + gap;
    }

    // Score.
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.font = `800 15px ${MONO}`;
    ctx.fillStyle = '#eef2fa';
    ctx.fillText(`${s.kos | 0}`, x, cy - 8);
    ctx.fillText(`${Math.round(s.score - (s.kos | 0) * 50)}`, x, cy + 12);
    small('KO', x + 30, cy - 8, 'rgba(220,228,245,0.5)');
    small('DMG', x + 30, cy + 12, 'rgba(220,228,245,0.5)');
  }

  /** HEIST: your hull, boost and blast, small, bottom centre. */
  drawHeistPanel(ctx, g, t, w, h, pad) {
    const o = g.player * CAR_STRIDE;
    const c = g.curr;
    const back = c[o + F.RESPAWN];
    const W0 = 250;
    const H0 = 46;
    const x = w / 2 - W0 / 2;
    const y = h - pad - H0 - 6;
    this.glass(ctx, x, y, W0, H0, 14);
    ctx.textBaseline = 'middle';
    if (g.playerDead || c[o + F.ALIVE] <= 0) {
      ctx.textAlign = 'center';
      ctx.font = `800 13px ${FONT}`;
      ctx.letterSpacing = '2px';
      ctx.fillStyle = 'rgba(255,120,130,0.9)';
      ctx.fillText(`WRECKED · BACK IN ${Math.max(0, back).toFixed(1)}s`, w / 2, y + H0 / 2);
      ctx.letterSpacing = '0px';
      return;
    }
    const bar = (bx, label, frac, col) => {
      ctx.textAlign = 'left';
      ctx.font = `700 8px ${FONT}`;
      ctx.letterSpacing = '2px';
      ctx.fillStyle = 'rgba(200,210,230,0.55)';
      ctx.fillText(label, bx, y + 14);
      ctx.letterSpacing = '0px';
      ctx.fillStyle = 'rgba(255,255,255,0.08)';
      ctx.beginPath();
      ctx.roundRect(bx, y + 24, 64, 8, 4);
      ctx.fill();
      ctx.fillStyle = css(col, 0.95);
      ctx.beginPath();
      ctx.roundRect(bx, y + 24, Math.max(4, 64 * clamp(frac, 0, 1)), 8, 4);
      ctx.fill();
    };
    const hp = c[o + F.HP];
    bar(x + 14, 'HULL', hp / 100, hp < 35 ? DANGER : [255, 225, 77]);
    bar(x + 92, 'BOOST', c[o + F.ENERGY], [125, 215, 255]);
    ctx.textAlign = 'left';
    ctx.font = `700 8px ${FONT}`;
    ctx.letterSpacing = '2px';
    ctx.fillStyle = 'rgba(200,210,230,0.55)';
    ctx.fillText('BLAST', x + 172, y + 14);
    ctx.letterSpacing = '0px';
    ctx.font = `900 16px ${FONT}`;
    ctx.fillStyle = c[o + F.BLASTS] > 0 ? '#ffe9b0' : 'rgba(255,255,255,0.2)';
    ctx.fillText(c[o + F.BLASTS] > 0 ? 'Q ●' : 'Q ○', x + 172, y + 30);
    const sig = c[o + F.SIGNAL];
    ctx.fillStyle = sig > 0.5 ? 'rgba(130,240,255,1)' : 'rgba(255,255,255,0.15)';
    ctx.beginPath();
    ctx.arc(x + W0 - 22, y + H0 / 2, 6, 0, TAU);
    ctx.fill();
  }

  glass(ctx, x, y, w, h, r = 12) {
    ctx.fillStyle = 'rgba(12,16,24,0.62)';
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.07)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  drawHud(ctx, g, dt, t) {
    const w = this.vw;
    const { h } = this;
    const pad = 22;
    if (g.mode === 'attract') return;

    if (g.heist) this.heist.drawHud(ctx, g, this, t, FONT);
    // Timer + survivors.
    else {
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const closingNow = g.arenaR < g.arenaR0 - 0.01 && g.time < (g.shrinkEnd ?? 90);
    this.glass(ctx, pad - 12, pad - 12, 150, closingNow ? 82 : 66, 14);
    const secs = Math.max(0, g.time);
    const mm = Math.floor(secs / 60);
    const ss = Math.floor(secs % 60).toString().padStart(2, '0');
    ctx.font = `800 26px ${FONT}`;
    ctx.fillStyle = '#e8edf7';
    ctx.fillText(`${mm}:${ss}`, pad, pad - 2);
    ctx.font = `700 11px ${FONT}`;
    ctx.letterSpacing = '2px';
    ctx.fillStyle = 'rgba(200,210,230,0.6)';
    ctx.fillText(`${g.alive} / ${g.n} LEFT`, pad, pad + 30);
    const closing = g.arenaR < g.arenaR0 - 0.01 && g.time < (g.shrinkEnd ?? 90);
    if (closing) {
      ctx.fillStyle = css(DANGER, 0.55 + 0.45 * Math.sin(t * 7));
      ctx.fillText('ARENA CLOSING', pad, pad + 48);
    }
    ctx.letterSpacing = '0px';
    }

    // Kill feed.
    ctx.textAlign = 'right';
    ctx.font = `700 12px ${FONT}`;
    let fy = pad;
    for (const f of this.feed) {
      const a = clamp((5 - f.t) / 0.6, 0, 1) * clamp(f.t / 0.12, 0, 1);
      let x = w - pad;
      const vName = carName(g, f.victim);
      ctx.letterSpacing = '1px';
      const kName = f.killer >= 0 ? carName(g, f.killer) : '';
      const fw = ctx.measureText(vName).width + (kName ? ctx.measureText(kName).width + 24 : 16) + 22;
      ctx.globalAlpha = a;
      this.glass(ctx, x - fw + 10, fy - 7, fw, 26, 13);
      ctx.globalAlpha = 1;
      ctx.letterSpacing = '1px';
      ctx.fillStyle = css(this.V[f.victim].rgb, a);
      ctx.fillText(vName, x, fy);
      x -= ctx.measureText(vName).width + 8;
      ctx.fillStyle = `rgba(255,255,255,${0.5 * a})`;
      ctx.fillText(f.killer >= 0 ? '▸' : '✕', x, fy);
      x -= 16;
      if (f.killer >= 0) {
        ctx.fillStyle = css(this.V[f.killer].rgb, a);
        ctx.fillText(carName(g, f.killer), x, fy);
      }
      ctx.letterSpacing = '0px';
      fy += 32;
    }

    // Player panel: hull dial · boost cells · item and blast key-caps · score.
    if (g.player >= 0 && !g.playerDead && !g.heist) this.drawPlayerPanel(ctx, g, t, w, h, pad);
    if (g.heist && g.player >= 0) this.drawHeistPanel(ctx, g, t, w, h, pad);

    // Footer hints (not in a clip).
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.font = `600 11px ${FONT}`;
    ctx.fillStyle = 'rgba(200,210,230,0.32)';
    const back = g.from === 'evo' ? 'Esc evolution' : 'Esc menu';
    const hint = g.mode === 'replay'
      ? `${g.label ?? ''} · ${g.speed}× (1 2 3) · click a car to follow · V vision · F overview · R replay again · ${back}`
      : g.mode === 'watch'
        ? `${g.label ? g.label + ' · ' : ''}seed ${g.seed} · ${g.speed}× (1 2 3) · click a car to follow · V vision · F overview · R new match · ${back}`
        : g.heist
          ? `${g.label ? g.label + ' · ' : ''}WASD drive · Space turbo · Q blast · hold E roof light · R restart · M mute · ${back}`
          : `${g.label ? g.label + ' · ' : ''}${g.version !== 1 ? `WASD drive · Space turbo · E ${g.rev >= 2 ? 'side shot' : 'item'} · Q blast · ` : ''}V vision · R restart · M mute · ${back}`;
    if (!this.film) ctx.fillText(hint, pad, h - 10);

    // Countdown.
    if (g.countdown > 0) {
      const n = Math.ceil(g.countdown);
      const frac = g.countdown - Math.floor(g.countdown);
      const k = 1 - frac;
      const sc = 1 + 0.35 * Math.max(0, 1 - k * 4);
      ctx.save();
      ctx.translate(w / 2, h / 2 - 40);
      ctx.scale(sc, sc);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.font = `900 120px ${FONT}`;
      ctx.fillStyle = `rgba(255,255,255,${0.9 * (1 - k * 0.6)})`;
      ctx.fillText(String(n), 0, 0);
      ctx.restore();
      if (g.mode === 'play') {
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.font = `600 14px ${FONT}`;
        ctx.fillStyle = 'rgba(220,228,245,0.75)';
        ctx.fillText(g.heist ? 'Push loot into your vault. It only counts while it stays there.' : 'Your bumper is armour. Their sides and backs are not.', w / 2, h / 2 + 50);
        if (g.heist) {
          ctx.font = `600 12px ${FONT}`;
          ctx.fillStyle = 'rgba(220,228,245,0.5)';
          ctx.fillText('Gold gems: one car shoves them  ·  the violet Core needs two  ·  raid their vaults', w / 2, h / 2 + 74);
        } else if (g.version !== 1) {
          ctx.font = `600 12px ${FONT}`;
          ctx.fillStyle = 'rgba(220,228,245,0.5)';
          ctx.fillText('Space turbo  ·  E use item  ·  Q blast everyone away (twice per match)', w / 2, h / 2 + 74);
        }
      }
    }

    // Banner.
    if (this.banner) {
      const b = this.banner;
      const inK = clamp(b.t / 0.22, 0, 1);
      const outK = b.dur > 0 ? clamp((b.dur - b.t) / 0.4, 0, 1) : 1;
      const a = Math.min(inK, outK);
      const sc = 0.85 + 0.15 * easeOutBack(inK);
      ctx.save();
      ctx.translate(w / 2, h * 0.34);
      ctx.scale(sc, sc);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.font = `900 64px ${FONT}`;
      ctx.letterSpacing = '4px';
      ctx.lineWidth = 8;
      ctx.strokeStyle = `rgba(0,0,0,${0.35 * a})`;
      ctx.strokeText(b.text, 0, 0);
      ctx.fillStyle = css(b.col, a);
      ctx.fillText(b.text, 0, 0);
      ctx.letterSpacing = '0px';
      if (b.sub) {
        ctx.font = `600 15px ${FONT}`;
        ctx.fillStyle = `rgba(220,228,245,${0.8 * a})`;
        ctx.fillText(b.sub, 0, 52);
      }
      ctx.restore();
    }

    if (this.toastMsg) {
      const a = clamp((1.4 - this.toastMsg.t) / 0.3, 0, 1);
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.font = `700 12px ${FONT}`;
      ctx.fillStyle = `rgba(255,255,255,${0.7 * a})`;
      ctx.fillText(this.toastMsg.msg, w / 2, h - 60);
    }
  }
}
