// "False 3D" cars: each car is a stack of horizontal slices (sprite stacking).
// Drawn bottom-up with a small vertical offset per slice under a tilted camera,
// they read as solid little 3D cars, while the game itself stays purely 2D.
//
// Wasteland rigs: every car is welded together from scrap in one of a few
// skins (a rat-rod coupe, a dune buggy, a pickup with its bed full of junk, an
// armoured wagon), all wearing the same steel ram, and painted in their crew's
// colour. Flat, clean shapes with an ink outline, then rust and primer on top:
// a scrapyard, drawn neatly. Round things are round from the side too: a
// wheel's slices shrink towards its crown.
//
// Colour is kept for meaning: the crew's paint is the only hue on a car;
// everything else (cargo, ram, lamps, rust) stays in steel, greys and muted
// browns, so stripes or patterns that signal something can be added later.
//
// Damage is persistent and physical: hits dent the body outline where they
// land, scorch and scratch the paint, crack the glass and smash the lights.

import { CAR } from './sim.js';

export const PPU = 56; // texture pixels per world unit
export const CAR_HEIGHT = 1.2;
export const SLICES = 22;
const DZ = CAR_HEIGHT / SLICES;

const H = CAR.HALF_SEG;
const R = CAR.RADIUS;
const MARGIN = 0.5;
export const TEX_W = Math.ceil((2 * (H + R) + 2 * MARGIN) * PPU);
export const TEX_H = Math.ceil((2 * R + 2 * MARGIN) * PPU);
export const OX = TEX_W / 2;
export const OY = TEX_H / 2;

const N_OUT = 80; // body outline samples (dent resolution)
const TAU = Math.PI * 2;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const scale = (c, k) => [c[0] * k, c[1] * k, c[2] * k];

// Scrapyard palette.
const WHITE = [255, 255, 255];
const RUST = [118, 78, 56];
const RUST_D = [66, 46, 36];
const PRIMER = [128, 124, 114];
const STEEL = [158, 164, 174];
const GUN = [62, 66, 76];
const TYRE = [27, 26, 29];
const CHROME = [226, 231, 238];
const SAND = [222, 200, 160];
const DUST = [150, 128, 98];
const LEATHER = [112, 80, 54];
const GLASS = [16, 22, 32];
const LAMP = [255, 240, 196];
const INK = 'rgba(14,10,8,0.8)';
const DRUMS = [[82, 84, 88], [100, 96, 90], [66, 68, 72], [114, 110, 102]];
const CAN = [86, 88, 92];

function mulberry(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function roundRect(ctx, x0, y0, x1, y1, r) {
  ctx.beginPath();
  ctx.roundRect(x0, y0, x1 - x0, y1 - y0, Math.max(0, Math.min(r, (x1 - x0) / 2, (y1 - y0) / 2)));
}

function stadiumPath(ctx, h, r) {
  ctx.beginPath();
  ctx.arc(h, 0, r, -Math.PI / 2, Math.PI / 2);
  ctx.arc(-h, 0, r, Math.PI / 2, Math.PI * 1.5);
  ctx.closePath();
}

/**
 * A body outline from control points down the right side, nose to tail
 * (car-local: x forward, y right): mirrored, smoothed (Catmull-Rom), resampled
 * evenly to N_OUT points, each [x, y, outward normal x, y].
 */
function outline(ctrl) {
  const ring = [...ctrl, ...ctrl.slice(1, -1).reverse().map(([x, y]) => [x, -y])];
  const n = ring.length;
  const dense = [];
  for (let i = 0; i < n; i++) {
    const p0 = ring[(i - 1 + n) % n];
    const p1 = ring[i];
    const p2 = ring[(i + 1) % n];
    const p3 = ring[(i + 2) % n];
    for (let k = 0; k < 24; k++) {
      const t = k / 24;
      const t2 = t * t;
      const t3 = t2 * t;
      const f = (a, b, c, d) => 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
      dense.push([f(p0[0], p1[0], p2[0], p3[0]), f(p0[1], p1[1], p2[1], p3[1])]);
    }
  }
  const acc = [0];
  for (let i = 1; i <= dense.length; i++) {
    const a = dense[i - 1];
    const b = dense[i % dense.length];
    acc.push(acc[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1]));
  }
  const L = acc[acc.length - 1];
  const pts = [];
  let j = 0;
  for (let i = 0; i < N_OUT; i++) {
    const want = (i / N_OUT) * L;
    while (acc[j + 1] < want) j++;
    const a = dense[j];
    const b = dense[(j + 1) % dense.length];
    const u = (want - acc[j]) / Math.max(1e-9, acc[j + 1] - acc[j]);
    pts.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]);
  }
  return pts.map((q, i) => {
    const a = pts[(i - 1 + N_OUT) % N_OUT];
    const b = pts[(i + 1) % N_OUT];
    let nx = b[1] - a[1];
    let ny = -(b[0] - a[0]);
    const l = Math.hypot(nx, ny) || 1;
    nx /= l;
    ny /= l;
    if (nx * q[0] + ny * q[1] < 0) {
      nx = -nx;
      ny = -ny;
    }
    return [q[0], q[1], nx, ny];
  });
}

// The ram: a welded steel plate over the nose (the part that deals damage),
// with three spikes. Every rig wears one. Outer (leading) edge and inner edge.
export const PLOW_EDGE = [[1.0, -1.02], [1.45, -0.86], [1.82, -0.42], [1.9, 0], [1.82, 0.42], [1.45, 0.86], [1.0, 1.02]];
const PLOW_INNER = [[0.84, -0.8], [1.18, -0.66], [1.48, -0.3], [1.54, 0], [1.48, 0.3], [1.18, 0.66], [0.84, 0.8]];
// Spikes: base point, direction, length, half-width.
const SPIKES = [
  [1.88, 0, 1, 0, 0.34, 0.17],
  [1.66, -0.62, 0.78, -0.63, 0.26, 0.14],
  [1.66, 0.62, 0.78, 0.63, 0.26, 0.14],
];
function plowPath(ctx) {
  ctx.beginPath();
  for (const [x, y] of PLOW_EDGE) ctx.lineTo(x, y);
  for (let i = PLOW_INNER.length - 1; i >= 0; i--) ctx.lineTo(PLOW_INNER[i][0], PLOW_INNER[i][1]);
  ctx.closePath();
}
function spikesPath(ctx, k = 1) {
  ctx.beginPath();
  for (const [x, y, dx, dy, len, w] of SPIKES) {
    const px = -dy;
    const py = dx;
    ctx.moveTo(x - dx * 0.1 + px * w * k, y - dy * 0.1 + py * w * k);
    ctx.lineTo(x + dx * len * k, y + dy * len * k);
    ctx.lineTo(x - dx * 0.1 - px * w * k, y - dy * 0.1 - py * w * k);
    ctx.closePath();
  }
}

/**
 * The rigs. Per skin: hull control points, the hull's height band, the ram's,
 * wheels [x, y, radius, half width] (mirrored), headlight [x, y], tail light
 * [x, y, z], the antenna tip [x, y, z] (HEIST's roof light rides on it), the
 * stencilled number [x, y], and the slice layers bottom to top.
 */
const SKINS = [
  {
    name: 'rat rod',
    ctrl: [[1.42, 0], [1.36, 0.38], [1.18, 0.62], [0.8, 0.74], [0.3, 0.72], [-0.4, 0.76], [-1.0, 0.86], [-1.46, 0.76], [-1.66, 0.42], [-1.7, 0]],
    head: [1.1, 0.4],
    tail: [-1.66, 0.5, 0.5],
    mast: [-1.5, 0.56, 1.16],
    num: [-0.42, 0],
    wheels: [[0.92, 0.8, 0.3, 0.17], [-1.0, 0.82, 0.35, 0.2]],
    cab: { x0: -1.0, x1: 0.1, y: 0.6, r: 0.2, rake: 0.36, back: 0.14, tuck: 0.12, glass: [0.06, 0.72], mode: 'glass' },
    spare: [-1.34, 0, 0.3],
    layers: [
      { id: 'tyres', z0: 0, z1: 0.7 },
      { id: 'pipes', z0: 0.18, z1: 0.36 },
      { id: 'hull', z0: 0.24, z1: 0.58 },
      { id: 'ram', z0: 0.08, z1: 0.62 },
      { id: 'motor', z0: 0.5, z1: 0.82 },
      { id: 'spareTyre', z0: 0.58, z1: 0.7 },
      { id: 'cab', z0: 0.58, z1: 0.92 },
      { id: 'antenna', z0: 0.58, z1: 1.16 },
    ],
  },
  {
    name: 'buggy',
    ctrl: [[1.3, 0], [1.24, 0.3], [0.95, 0.46], [0.4, 0.5], [-0.6, 0.56], [-1.3, 0.56], [-1.6, 0.42], [-1.66, 0]],
    head: [1.04, 0.26],
    tail: [-1.64, 0.36, 0.34],
    mast: [-1.56, 0.42, 1.18],
    num: [0.66, 0],
    wheels: [[0.92, 0.72, 0.3, 0.15], [-1.05, 0.76, 0.42, 0.24]],
    layers: [
      { id: 'tyres', z0: 0, z1: 0.84 },
      { id: 'hull', z0: 0.22, z1: 0.38 },
      { id: 'ram', z0: 0.08, z1: 0.52 },
      { id: 'nerf', z0: 0.34, z1: 0.46 },
      { id: 'engine', z0: 0.36, z1: 0.98 },
      { id: 'driver', z0: 0.36, z1: 1.02 },
      { id: 'cage', z0: 0.36, z1: 1.12 },
      { id: 'antenna', z0: 0.38, z1: 1.18 },
    ],
  },
  {
    name: 'pickup',
    ctrl: [[1.42, 0], [1.38, 0.42], [1.22, 0.68], [0.9, 0.8], [0.2, 0.8], [-1.62, 0.82], [-1.72, 0.66], [-1.74, 0]],
    head: [1.12, 0.46],
    tail: [-1.72, 0.56, 0.56],
    mast: [-0.36, -0.6, 1.18],
    num: [0.02, 0],
    wheels: [[0.95, 0.8, 0.32, 0.18], [-1.05, 0.8, 0.32, 0.18]],
    cab: { x0: -0.46, x1: 0.44, y: 0.68, r: 0.12, rake: 0.28, back: 0.02, tuck: 0.06, glass: [0.08, 0.72], mode: 'glass', bars: true, lightbar: true },
    bed: { x0: -1.64, x1: -0.54, y: 0.7 },
    layers: [
      { id: 'tyres', z0: 0, z1: 0.66 },
      { id: 'hull', z0: 0.28, z1: 0.62 },
      { id: 'ram', z0: 0.1, z1: 0.66 },
      { id: 'scoop', z0: 0.6, z1: 0.7 },
      { id: 'bedWalls', z0: 0.62, z1: 0.78 },
      { id: 'cargo', z0: 0.62, z1: 1.0 },
      { id: 'cab', z0: 0.62, z1: 1.0 },
      { id: 'antenna', z0: 0.62, z1: 1.18 },
    ],
  },
  {
    name: 'wagon',
    ctrl: [[1.4, 0], [1.36, 0.48], [1.15, 0.74], [0.7, 0.82], [-1.55, 0.84], [-1.7, 0.7], [-1.72, 0]],
    head: [1.1, 0.46],
    tail: [-1.7, 0.56, 0.52],
    mast: [-1.46, 0.56, 1.18],
    num: [-0.08, 0],
    wheels: [[0.92, 0.8, 0.3, 0.18], [-1.02, 0.8, 0.32, 0.18]],
    cab: { x0: -1.58, x1: 0.34, y: 0.74, r: 0.1, rake: 0.32, back: 0.06, tuck: 0.08, glass: [0.34, 0.52], mode: 'plate', spikes: true },
    layers: [
      { id: 'tyres', z0: 0, z1: 0.66 },
      { id: 'hull', z0: 0.26, z1: 0.6 },
      { id: 'ram', z0: 0.1, z1: 0.64 },
      { id: 'cab', z0: 0.6, z1: 1.0 },
      { id: 'rack', z0: 1.0, z1: 1.16 },
      { id: 'antenna', z0: 0.6, z1: 1.18 },
    ],
  },
];
for (const s of SKINS) s.out = outline(s.ctrl);
export const SKIN_NAMES = SKINS.map((s) => s.name);
export const N_SKINS = SKINS.length;

export class CarSprite {
  constructor(rgb, opts) {
    // One atlas per car: slice i lives in rows [i*TEX_H, (i+1)*TEX_H).
    this.atlas = document.createElement('canvas');
    this.atlas.width = TEX_W;
    this.atlas.height = TEX_H * SLICES;
    this.reinit(rgb, opts);
  }

  /**
   * opts: player (white helmet / roof flash), nova (the attention-brain livery),
   * num (stencilled seat number, 0 for none), skin (index into SKINS).
   */
  reinit(rgb, opts = {}) {
    const { player = false, nova = false, num = 0, skin = 0 } = opts;
    this.opts = { player, nova, num, skin };
    this.rgb = rgb;
    /** Body paint: the crew colour, sun-baked and dusty (accents keep the vivid one). */
    this.paint = mix(rgb, [124, 104, 82], 0.2);
    this.player = player;
    this.nova = nova;
    this.num = num;
    this.sk = SKINS[((skin % N_SKINS) + N_SKINS) % N_SKINS];
    this.out = this.sk.out;
    /** Antenna tip [x, y, z] and tail light [x, y, z], car-local, for the renderer. */
    this.mast = this.sk.mast;
    this.tail = this.sk.tail;
    this.wear = this.makeWear(rgb, skin, num);
    this.repair();
  }

  /** Back to a fresh (but still rusty) rig: HEIST respawns. */
  repair() {
    this.charred = false;
    this.dent = new Float32Array(N_OUT);
    this.scorch = [];
    this.scratch = [];
    this.lights = [true, true];
    this.crack = 0; // 0..3
    this.dirty = true;
  }

  /** Rust, primer patches, cargo colours: fixed per car, so each rig is its own. */
  makeWear(rgb, skin, num) {
    const rnd = mulberry(((rgb[0] * 73856093) ^ (rgb[1] * 19349663) ^ (rgb[2] * 83492791) ^ (skin * 2654435761) ^ (num * 40503)) >>> 0);
    const rust = [];
    for (let i = 0; i < 6; i++) rust.push([(rnd() * N_OUT) | 0, 0.14 + rnd() * 0.22, 0.35 + rnd() * 0.4]);
    const patches = [];
    for (let i = 0; i < 2; i++) {
      const front = i === 0;
      const x = front ? 0.55 + rnd() * 0.45 : -1.45 + rnd() * 0.35;
      const y = (rnd() - 0.5) * 0.8;
      patches.push([x, y, 0.22 + rnd() * 0.22, 0.16 + rnd() * 0.16, rnd() < 0.5 ? PRIMER : mix(RUST, PRIMER, 0.35), rnd() * 0.5 - 0.25]);
    }
    const drums = [0, 1].map(() => DRUMS[(rnd() * DRUMS.length) | 0]);
    return { rust, patches, drums, flip: rnd() < 0.5 ? 1 : -1 };
  }

  /** A colour as this car wears it (burnt out: nearly black). */
  cc(c, a = 1) {
    return css(this.charred ? mix(c, [28, 26, 28], 0.75) : c, a);
  }

  /** Burnt-out wreck look. */
  char() {
    this.charred = true;
    this.lights = [false, false];
    this.crack = 3;
    for (let i = 0; i < 5; i++) {
      const o = this.out[(Math.random() * N_OUT) | 0];
      this.scorch.push({ x: o[0] * 0.6, y: o[1] * 0.6, r: 0.5 + Math.random() * 0.5, a: 0.6 });
    }
    for (let i = 0; i < N_OUT; i++) this.dent[i] = Math.min(0.34, this.dent[i] + Math.random() * 0.06);
    this.dirty = true;
  }

  /** Record a hit at car-local (lx, ly). depth in world units (~0.02..0.3). */
  hit(lx, ly, depth, burn) {
    let best = 0;
    let bd = Infinity;
    for (let i = 0; i < N_OUT; i++) {
      const p = this.out[i];
      const d = (p[0] - lx) ** 2 + (p[1] - ly) ** 2;
      if (d < bd) {
        bd = d;
        best = i;
      }
    }
    const spread = 4 + Math.round(depth * 20);
    for (let k = -spread; k <= spread; k++) {
      const j = (best + k + N_OUT) % N_OUT;
      const f = Math.cos(((k / (spread + 1)) * Math.PI) / 2) ** 2;
      this.dent[j] = Math.min(0.34, this.dent[j] + depth * f);
    }
    const p = this.out[best];
    const px = p[0] - p[2] * 0.25;
    const py = p[1] - p[3] * 0.25;
    this.scorch.push({ x: px, y: py, r: 0.3 + depth * 2.2, a: clamp(burn, 0.15, 0.6) });
    if (this.scorch.length > 14) this.scorch.shift();
    const n = 2 + Math.round(depth * 14);
    for (let i = 0; i < n; i++) {
      const a = Math.random() * TAU;
      const l = 0.15 + Math.random() * (0.25 + depth * 1.5);
      const x0 = px + (Math.random() - 0.5) * 0.4;
      const y0 = py + (Math.random() - 0.5) * 0.4;
      this.scratch.push([x0, y0, x0 + Math.cos(a) * l, y0 + Math.sin(a) * l]);
    }
    if (this.scratch.length > 60) this.scratch.splice(0, this.scratch.length - 60);
    if (px > 0.6 && depth > 0.06) this.lights[py < 0 ? 0 : 1] = false;
    this.dirty = true;
  }

  setHp(hp) {
    const c = hp > 70 ? 0 : hp > 45 ? 1 : hp > 22 ? 2 : 3;
    if (c !== this.crack) {
      this.crack = c;
      this.dirty = true;
    }
  }

  build() {
    this.dirty = false;
    const ctx = this.atlas.getContext('2d');
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, TEX_W, TEX_H * SLICES);
    for (let i = 0; i < SLICES; i++) {
      ctx.setTransform(PPU, 0, 0, PPU, OX, OY + i * TEX_H);
      ctx.save();
      ctx.beginPath();
      ctx.rect(-OX / PPU, -OY / PPU, TEX_W / PPU, TEX_H / PPU);
      ctx.clip();
      const z = (i + 0.5) * DZ;
      for (const L of this.sk.layers) {
        if (z < L.z0 || z >= L.z1) continue;
        const top = z + DZ >= L.z1;
        const t = (z - L.z0) / (L.z1 - L.z0);
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        this[L.id](ctx, z, t, top);
      }
      ctx.restore();
    }
  }

  // ---- shared parts ----

  hullPath(ctx, inset = 0) {
    ctx.beginPath();
    for (let i = 0; i < N_OUT; i++) {
      const [x, y, nx, ny] = this.out[i];
      const d = this.dent[i] + inset;
      const px = x - nx * d;
      const py = y - ny * d;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  }

  /** Side colour of a painted mass at fraction t of its height: dark seam at the foot, a lit shoulder. */
  side(c, t) {
    if (t < 0.12) return scale(c, 0.3);
    let col = scale(c, 0.48 + 0.34 * t);
    if (t > 0.8) col = mix(col, WHITE, 0.12);
    return col;
  }

  /** Fill the current path as a lit top surface. */
  lid(ctx, c, x0 = 1.5, x1 = -1.7) {
    const g = ctx.createLinearGradient(x0, -0.9, x1, 0.9);
    g.addColorStop(0, this.cc(mix(c, WHITE, 0.22)));
    g.addColorStop(0.5, this.cc(c));
    g.addColorStop(1, this.cc(scale(c, 0.74)));
    ctx.fillStyle = g;
    ctx.fill();
  }

  ink(ctx, w = 0.05) {
    ctx.strokeStyle = INK;
    ctx.lineWidth = w;
    ctx.stroke();
  }

  /** Spray-painted seat number. */
  stencil(ctx, x, y) {
    if (!this.num || this.charred) return;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(Math.PI / 2);
    ctx.scale(0.01, 0.01);
    ctx.font = "900 40px Impact, 'Arial Black', ui-sans-serif, sans-serif";
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const p = this.paint;
    const light = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] > 150;
    ctx.lineJoin = 'round';
    ctx.lineWidth = 7;
    ctx.strokeStyle = light ? 'rgba(255,244,220,0.5)' : 'rgba(10,8,6,0.55)';
    ctx.strokeText(String(this.num), 0, 2);
    ctx.fillStyle = this.player ? 'rgba(255,255,255,0.95)' : light ? 'rgba(28,20,14,0.9)' : css(SAND, 0.95);
    ctx.fillText(String(this.num), 0, 2);
    ctx.restore();
  }

  lamp(ctx, x, y, r, on, col = LAMP) {
    ctx.beginPath();
    ctx.arc(x, y, r + 0.035, 0, TAU);
    ctx.fillStyle = this.cc(CHROME);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, r, 0, TAU);
    ctx.fillStyle = on ? css(col) : '#25252a';
    ctx.fill();
    if (!on) {
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.lineWidth = 0.02;
      ctx.beginPath();
      ctx.moveTo(x - r * 0.7, y - r * 0.6);
      ctx.lineTo(x + r * 0.6, y + r * 0.7);
      ctx.stroke();
    }
  }

  /** Round wheels: each slice is the tyre's chord at that height; rims on the outer faces. */
  tyres(ctx, z) {
    const rim = STEEL;
    for (const [x, y0, rw, hw] of this.sk.wheels) {
      if (z >= 2 * rw) continue;
      const d = z - rw;
      const l = Math.sqrt(Math.max(0, rw * rw - d * d));
      if (l < 0.03) continue;
      const lit = clamp(z / (2 * rw), 0, 1);
      for (const y of [y0, -y0]) {
        ctx.fillStyle = this.cc(mix(scale(TYRE, 0.55), [70, 68, 72], lit * lit));
        roundRect(ctx, x - l, y - hw, x + l, y + hw, Math.min(0.07, l * 0.5));
        ctx.fill();
        const rh = rw * 0.58;
        if (Math.abs(d) < rh) {
          const rl = Math.sqrt(rh * rh - d * d);
          const outer = y > 0 ? y + hw - 0.07 : y - hw;
          ctx.fillStyle = Math.abs(d) < rh * 0.36 ? this.cc(scale(GUN, 0.7)) : this.cc(mix(rim, WHITE, 0.1 * lit));
          ctx.fillRect(x - rl, outer, 2 * rl, 0.07);
        }
        if (z + DZ >= 2 * rw) {
          // Chunky tread blocks on the crown.
          ctx.fillStyle = 'rgba(0,0,0,0.5)';
          for (let k = -2; k <= 2; k++) {
            const xx = x + k * l * 0.38;
            ctx.fillRect(xx - 0.03, y - hw + 0.03, 0.06, hw * 0.8);
            ctx.fillRect(xx - 0.03 + l * 0.19, y + 0.03, 0.06, hw * 0.8);
          }
        }
      }
    }
  }

  hull(ctx, z, t, top) {
    const c = this.paint;
    this.hullPath(ctx);
    if (!top) {
      // Flanks: paint over dusty rockers, a dark seam at the foot; rust climbs the sides at the rust spots.
      const col = t < 0.12 ? scale(RUST_D, 0.6) : t < 0.32 ? mix(scale(c, 0.55), DUST, 0.5) : this.side(c, t);
      ctx.fillStyle = this.cc(col);
      ctx.fill();
      if (t >= 0.12 && t < 0.75 && !this.charred) {
        ctx.save();
        this.hullPath(ctx);
        ctx.clip();
        for (const [i, r, a] of this.wear.rust) {
          const [x, y] = this.out[i];
          const rr = r * 1.3 * (1 - t * 0.8);
          ctx.fillStyle = css(mix(RUST, RUST_D, t), a * 0.9);
          ctx.beginPath();
          ctx.arc(x, y, rr, 0, TAU);
          ctx.fill();
        }
        ctx.restore();
      }
      return;
    }
    this.lid(ctx, c);
    ctx.save();
    this.hullPath(ctx);
    ctx.clip();
    this.weather(ctx);
    ctx.restore();
    this.deck(ctx);
    this.hullPath(ctx);
    this.ink(ctx);
    this.hullPath(ctx, 0.06);
    ctx.strokeStyle = 'rgba(255,255,255,0.16)';
    ctx.lineWidth = 0.025;
    ctx.stroke();
  }

  /** Paint wear on the hull's top: rust, primer patches, livery, scorch and scratches. */
  weather(ctx) {
    const W = this.wear;
    for (const [i, r, a] of W.rust) {
      const [x, y, nx, ny] = this.out[i];
      const cx = x - nx * r * 0.3;
      const cy = y - ny * r * 0.3;
      const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
      g.addColorStop(0, css(RUST, a));
      g.addColorStop(0.55, css(RUST, a * 0.55));
      g.addColorStop(1, css(RUST, 0));
      ctx.fillStyle = g;
      ctx.fillRect(cx - r, cy - r, 2 * r, 2 * r);
    }
    const dg = ctx.createLinearGradient(-1.8, 0, -0.5, 0);
    dg.addColorStop(0, css(DUST, 0.45));
    dg.addColorStop(1, css(DUST, 0));
    ctx.fillStyle = dg;
    ctx.fillRect(-1.8, -1, 1.3, 2);
    if (this.nova) this.novaBand(ctx, -1.8, 1.6, true);
    for (const [x, y, w, h, col, rot] of W.patches) {
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(rot);
      ctx.fillStyle = css(col);
      ctx.fillRect(-w / 2, -h / 2, w, h);
      ctx.strokeStyle = 'rgba(14,10,8,0.5)';
      ctx.lineWidth = 0.025;
      ctx.strokeRect(-w / 2, -h / 2, w, h);
      ctx.fillStyle = 'rgba(230,230,225,0.7)';
      for (const [px, py] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        ctx.beginPath();
        ctx.arc(px * (w / 2 - 0.045), py * (h / 2 - 0.045), 0.022, 0, TAU);
        ctx.fill();
      }
      ctx.restore();
    }
    for (const s of this.scorch) {
      const sg = ctx.createRadialGradient(s.x, s.y, 0, s.x, s.y, s.r);
      sg.addColorStop(0, `rgba(12,10,10,${s.a})`);
      sg.addColorStop(0.6, `rgba(20,16,14,${s.a * 0.5})`);
      sg.addColorStop(1, 'rgba(20,16,14,0)');
      ctx.fillStyle = sg;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r, 0, TAU);
      ctx.fill();
    }
    ctx.strokeStyle = 'rgba(225,230,240,0.55)';
    ctx.lineWidth = 0.022;
    ctx.beginPath();
    for (const [x0, y0, x1, y1] of this.scratch) {
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
    }
    ctx.stroke();
  }

  /** Per-skin details on the hull's top: lights, the hood hole, the bed floor. */
  deck(ctx) {
    const sk = this.sk;
    const [hx, hy] = sk.head;
    this.lamp(ctx, hx, -hy, 0.085, this.lights[0]);
    this.lamp(ctx, hx, hy, 0.085, this.lights[1]);
    const [tx, ty] = sk.tail;
    ctx.fillStyle = this.charred ? '#2a1a1c' : '#ff3b5c';
    for (const y of [-ty, ty]) {
      roundRect(ctx, tx, y - 0.12, tx + 0.1, y + 0.12, 0.03);
      ctx.fill();
    }
    if (sk.name === 'rat rod') {
      // The engine sticks up through a hole cut in the hood.
      roundRect(ctx, 0.3, -0.32, 0.96, 0.32, 0.08);
      ctx.fillStyle = '#07080b';
      ctx.fill();
      this.ink(ctx, 0.035);
    } else if (sk.name === 'pickup') {
      const b = sk.bed;
      roundRect(ctx, b.x0, -b.y, b.x1, b.y, 0.05);
      ctx.fillStyle = this.cc(scale(GUN, 0.6));
      ctx.fill();
      ctx.strokeStyle = 'rgba(0,0,0,0.4)';
      ctx.lineWidth = 0.04;
      ctx.beginPath();
      for (let y = -0.5; y <= 0.5; y += 0.25) {
        ctx.moveTo(b.x0 + 0.06, y);
        ctx.lineTo(b.x1 - 0.06, y);
      }
      ctx.stroke();
    } else if (sk.name === 'buggy') {
      // Floor pan: a dark tub; the number goes on the nose.
      roundRect(ctx, -0.86, -0.42, 0.42, 0.42, 0.14);
      ctx.fillStyle = this.cc(scale(GUN, 0.55));
      ctx.fill();
      this.stencil(ctx, sk.num[0], sk.num[1]);
    }
  }

  ram(ctx, z, t, top) {
    const k = this.charred ? 0.45 : 1;
    // Spikes: a band of steel blades, mid-height.
    if (t > 0.18 && t < 0.62) {
      const m = 1 - Math.abs(t - 0.4) / 0.22;
      spikesPath(ctx, 0.75 + 0.25 * m);
      ctx.fillStyle = css(scale(mix([70, 76, 86], [206, 210, 216], m), k));
      ctx.fill();
    }
    plowPath(ctx);
    if (!top) {
      ctx.fillStyle = css(scale(t < 0.3 ? mix(GUN, RUST_D, 0.5) : mix(scale(GUN, 0.5), GUN, t), k));
      ctx.fill();
      return;
    }
    const g = ctx.createLinearGradient(0.85, 0, 1.9, 0);
    g.addColorStop(0, css(scale(mix(GUN, RUST, 0.25), k)));
    g.addColorStop(1, css(scale(STEEL, 0.72 * k)));
    ctx.fillStyle = g;
    ctx.fill();
    ctx.save();
    plowPath(ctx);
    ctx.clip();
    // Dark hazard stripes, and rust bleeding from the welds.
    ctx.fillStyle = css(scale(GUN, 0.62 * k), 0.9);
    for (let i = -6; i < 6; i++) {
      ctx.beginPath();
      const y = i * 0.34;
      ctx.moveTo(1.0, y);
      ctx.lineTo(1.0, y + 0.17);
      ctx.lineTo(2.0, y + 0.17 + 0.5);
      ctx.lineTo(2.0, y + 0.5);
      ctx.closePath();
      ctx.fill();
    }
    const rg = ctx.createLinearGradient(0.84, 0, 1.3, 0);
    rg.addColorStop(0, css(RUST, 0.55 * k));
    rg.addColorStop(1, css(RUST, 0));
    ctx.fillStyle = rg;
    ctx.fillRect(0.8, -1.1, 0.6, 2.2);
    ctx.restore();
    plowPath(ctx);
    this.ink(ctx, 0.045);
    if (this.charred) return;
    // Worn bright leading edge.
    ctx.lineJoin = 'miter';
    ctx.lineCap = 'butt';
    ctx.lineWidth = 0.055;
    ctx.strokeStyle = 'rgba(236,238,242,0.85)';
    ctx.beginPath();
    for (const [x, y] of PLOW_EDGE) ctx.lineTo(x * 0.985, y * 0.985);
    ctx.stroke();
    // Bolts.
    ctx.fillStyle = 'rgba(210,214,222,0.9)';
    for (const [x, y] of [[0.98, -0.86], [0.98, 0.86], [1.62, -0.5], [1.62, 0.5], [1.4, 0]]) {
      ctx.beginPath();
      ctx.arc(x, y, 0.045, 0, TAU);
      ctx.fill();
    }
  }

  /** A whip antenna; HEIST's roof light rides on its tip. */
  antenna(ctx, z, t, top) {
    const [x, y] = this.sk.mast;
    ctx.beginPath();
    ctx.arc(x, y, top ? 0.05 : 0.025, 0, TAU);
    ctx.fillStyle = top ? this.cc(CHROME) : this.cc(mix([40, 42, 48], [130, 134, 142], t));
    ctx.fill();
  }

  /** Cabin: a raked windscreen, dark glass between pillars (or armour with a vision slit), a painted roof. */
  cab(ctx, z, t, top) {
    const cb = this.sk.cab;
    const x1 = cb.x1 - cb.rake * t;
    const x0 = cb.x0 + cb.back * t;
    const y = cb.y - cb.tuck * t;
    roundRect(ctx, x0, -y, x1, y, cb.r);
    const band = t > cb.glass[0] && t < cb.glass[1];
    const c = this.paint;
    if (!top) {
      if (cb.mode === 'plate') {
        // Welded steel plates over the windows; one dark slit to see out of.
        ctx.fillStyle = this.cc(band ? [10, 10, 12] : mix(this.side(c, t), GUN, 0.45));
        ctx.fill();
        return;
      }
      if (!band) {
        ctx.fillStyle = this.cc(this.side(c, t));
        ctx.fill();
        return;
      }
      ctx.fillStyle = this.cc(mix(GLASS, [70, 92, 118], 0.15 + 0.35 * t));
      ctx.fill();
      // Pillars at the corners.
      ctx.fillStyle = this.cc(this.side(c, 0.6));
      const p = 0.11;
      for (const [px, py] of [[x1 - p, -y], [x1 - p, y - p], [x0, -y], [x0, y - p]]) ctx.fillRect(px, py, p, p);
      if (cb.bars) {
        // Steel bars welded over the windscreen.
        ctx.fillStyle = this.cc(STEEL);
        for (let k = -2; k <= 2; k++) ctx.fillRect(x1 - 0.06, k * 0.24 - 0.025, 0.07, 0.05);
      }
      if (this.crack > 0) {
        ctx.strokeStyle = 'rgba(235,242,255,0.8)';
        ctx.lineWidth = 0.02;
        ctx.beginPath();
        for (let k = 0; k < this.crack * 2; k++) {
          const yy = (((k * 0.37 + 0.2) % 1) - 0.5) * 1.1;
          ctx.moveTo(x1, yy);
          ctx.lineTo(x1 - 0.1, yy + (k % 2 ? 0.08 : -0.08));
        }
        ctx.stroke();
      }
      return;
    }
    // Roof.
    this.lid(ctx, cb.mode === 'plate' ? mix(c, GUN, 0.15) : c, x1, x0);
    ctx.save();
    roundRect(ctx, x0, -y, x1, y, cb.r);
    ctx.clip();
    if (this.nova) this.novaBand(ctx, x0 - 0.1, x1 + 0.1, false);
    if (cb.mode === 'plate') {
      // Plate seams.
      ctx.strokeStyle = 'rgba(14,10,8,0.4)';
      ctx.lineWidth = 0.025;
      ctx.beginPath();
      for (const sx of [-1.0, -0.45]) {
        ctx.moveTo(sx, -y);
        ctx.lineTo(sx, y);
      }
      ctx.stroke();
    }
    ctx.restore();
    this.stencil(ctx, this.sk.num[0], this.sk.num[1]);
    roundRect(ctx, x0, -y, x1, y, cb.r);
    this.ink(ctx);
    if (cb.lightbar) {
      // Scavenged spotlights along the front of the roof.
      for (const ly of [-0.36, 0, 0.36]) this.lamp(ctx, x1 - 0.1, ly, 0.065, !this.charred);
    }
    if (cb.spikes) {
      // A row of welded spikes down each roof edge.
      ctx.fillStyle = this.cc(STEEL);
      ctx.beginPath();
      for (let sx = x0 + 0.2; sx < x1 - 0.1; sx += 0.32) {
        for (const s of [-1, 1]) {
          ctx.moveTo(sx - 0.07, s * (y - 0.02));
          ctx.lineTo(sx, s * (y + 0.16));
          ctx.lineTo(sx + 0.07, s * (y - 0.02));
        }
      }
      ctx.fill();
    }
    if (this.player) {
      ctx.fillStyle = 'rgba(255,255,255,0.9)';
      roundRect(ctx, x0 + 0.1, -0.06, x0 + 0.3, 0.06, 0.03);
      ctx.fill();
    }
  }

  // ---- rat rod ----

  /** Side pipes along both sills. */
  pipes(ctx, z) {
    const r = 0.08;
    const d = z - 0.27;
    if (Math.abs(d) >= r) return;
    const w = Math.sqrt(r * r - d * d);
    const lit = (d + r) / (2 * r);
    ctx.fillStyle = this.cc(mix(scale(CHROME, 0.4), CHROME, lit));
    for (const s of [-1, 1]) {
      roundRect(ctx, -0.55, s * 0.88 - w, 0.45, s * 0.88 + w, w);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(-0.56, s * 0.88, w * 1.3, 0, TAU);
      ctx.fill();
    }
    if (lit > 0.85) {
      ctx.fillStyle = '#0b0b0d';
      for (const s of [-1, 1]) {
        ctx.beginPath();
        ctx.arc(-0.6, s * 0.88, 0.045, 0, TAU);
        ctx.fill();
      }
    }
  }

  /** The engine: block, valve covers, and a big round air cleaner. */
  motor(ctx, z, t, top) {
    if (z < 0.7) {
      roundRect(ctx, 0.36, -0.26, 0.9, 0.26, 0.06);
      ctx.fillStyle = this.cc(this.side(GUN, t * 1.6));
      ctx.fill();
      if (z + DZ >= 0.7) {
        ctx.fillStyle = this.cc(CHROME);
        roundRect(ctx, 0.4, -0.24, 0.86, -0.12, 0.04);
        ctx.fill();
        roundRect(ctx, 0.4, 0.12, 0.86, 0.24, 0.04);
        ctx.fill();
      }
      return;
    }
    ctx.beginPath();
    ctx.arc(0.63, 0, 0.21, 0, TAU);
    if (!top) {
      ctx.fillStyle = this.cc(mix(scale(CHROME, 0.45), CHROME, (z - 0.7) / 0.12));
      ctx.fill();
      return;
    }
    const g = ctx.createRadialGradient(0.58, -0.06, 0.02, 0.63, 0, 0.21);
    g.addColorStop(0, this.cc(WHITE));
    g.addColorStop(1, this.cc(scale(CHROME, 0.7)));
    ctx.fillStyle = g;
    ctx.fill();
    this.ink(ctx, 0.035);
    ctx.beginPath();
    ctx.arc(0.63, 0, 0.06, 0, TAU);
    ctx.fillStyle = this.cc(GUN);
    ctx.fill();
  }

  /** A spare tyre lying flat on the trunk. */
  spareTyre(ctx, z, t, top) {
    const [x, y, ro] = this.sk.spare;
    this.flatTyre(ctx, x, y, ro, t, top);
  }

  flatTyre(ctx, x, y, ro, t, top) {
    ctx.beginPath();
    ctx.arc(x, y, ro, 0, TAU);
    ctx.fillStyle = this.cc(top ? [52, 50, 54] : mix(scale(TYRE, 0.6), TYRE, t));
    ctx.fill();
    if (!top) return;
    ctx.strokeStyle = 'rgba(0,0,0,0.55)';
    ctx.lineWidth = 0.04;
    ctx.beginPath();
    for (let k = 0; k < 12; k++) {
      const a = (k / 12) * TAU;
      ctx.moveTo(x + Math.cos(a) * ro * 0.72, y + Math.sin(a) * ro * 0.72);
      ctx.lineTo(x + Math.cos(a) * ro * 0.96, y + Math.sin(a) * ro * 0.96);
    }
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, ro * 0.5, 0, TAU);
    ctx.fillStyle = this.cc(STEEL);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(x, y, ro * 0.18, 0, TAU);
    ctx.fillStyle = this.cc(GUN);
    ctx.fill();
    // A rusty strap holding it down.
    ctx.strokeStyle = this.cc(RUST_D);
    ctx.lineWidth = 0.06;
    ctx.beginPath();
    ctx.moveTo(x - ro - 0.04, y + 0.05);
    ctx.lineTo(x + ro + 0.04, y - 0.05);
    ctx.stroke();
  }

  // ---- buggy ----

  /** Nerf bars: steel tubes down both sides. */
  nerf(ctx, z) {
    const d = z - 0.4;
    if (Math.abs(d) >= 0.06) return;
    const w = Math.sqrt(0.0036 - d * d);
    ctx.strokeStyle = this.cc(mix(STEEL, d > 0 ? WHITE : GUN, 0.25));
    ctx.lineWidth = 2 * w;
    ctx.beginPath();
    for (const s of [-1, 1]) {
      ctx.moveTo(0.55, s * 0.48);
      ctx.lineTo(0.35, s * 0.62);
      ctx.lineTo(-0.66, s * 0.62);
      ctx.lineTo(-0.82, s * 0.52);
    }
    ctx.stroke();
  }

  /** Rear engine with air filters and two stacks pointing at the sky. */
  engine(ctx, z, t, top) {
    if (z < 0.66) {
      roundRect(ctx, -1.52, -0.3, -0.84, 0.3, 0.08);
      ctx.fillStyle = this.cc(this.side(GUN, (z - 0.36) / 0.3));
      ctx.fill();
      if (z + DZ >= 0.66) {
        ctx.strokeStyle = this.cc(scale(GUN, 0.55));
        ctx.lineWidth = 0.035;
        ctx.beginPath();
        for (let x = -1.46; x < -0.9; x += 0.09) {
          ctx.moveTo(x, -0.24);
          ctx.lineTo(x, 0.24);
        }
        ctx.stroke();
        roundRect(ctx, -1.52, -0.3, -0.84, 0.3, 0.08);
        this.ink(ctx, 0.035);
      }
    } else if (z < 0.8) {
      for (const s of [-1, 1]) {
        ctx.beginPath();
        ctx.arc(-1.0, s * 0.17, 0.1, 0, TAU);
        ctx.fillStyle = this.cc(z + DZ >= 0.8 ? CHROME : scale(CHROME, 0.55));
        ctx.fill();
      }
    }
    // Stacks.
    if (z >= 0.5) {
      const u = (z - 0.5) / 0.48;
      const x = -1.4 - 0.16 * u;
      const tip = z + DZ >= 0.98;
      for (const s of [-1, 1]) {
        ctx.beginPath();
        ctx.arc(x, s * 0.2, 0.055, 0, TAU);
        ctx.fillStyle = this.cc(tip ? [20, 18, 18] : mix(scale(CHROME, 0.5), CHROME, u));
        ctx.fill();
        if (tip) {
          ctx.strokeStyle = this.cc(CHROME);
          ctx.lineWidth = 0.025;
          ctx.stroke();
        }
      }
    }
  }

  /** The driver: seat, a leather jacket, arms on the wheel, a helmet with goggles and a crest. */
  driver(ctx, z, t, top) {
    if (this.charred) return;
    const x = -0.34;
    if (z < 0.74) {
      roundRect(ctx, x - 0.36, -0.26, x - 0.24, 0.26, 0.05);
      ctx.fillStyle = this.cc(scale(LEATHER, z + DZ >= 0.74 ? 0.55 : 0.35));
      ctx.fill();
    }
    if (z < 0.66) {
      ctx.beginPath();
      ctx.ellipse(x - 0.06, 0, 0.16, 0.25, 0, 0, TAU);
      ctx.fillStyle = this.cc(this.side(LEATHER, (z - 0.36) / 0.3));
      ctx.fill();
    }
    if (z > 0.56 && z < 0.68) {
      ctx.strokeStyle = this.cc(LEATHER);
      ctx.lineWidth = 0.08;
      ctx.beginPath();
      for (const s of [-1, 1]) {
        ctx.moveTo(x, s * 0.2);
        ctx.lineTo(x + 0.3, s * 0.13);
      }
      ctx.stroke();
      ctx.strokeStyle = '#141418';
      ctx.lineWidth = 0.04;
      ctx.beginPath();
      ctx.ellipse(x + 0.34, 0, 0.06, 0.15, 0, 0, TAU);
      ctx.stroke();
    }
    // Helmet: a sphere sliced into discs.
    const hz = 0.82;
    const hr = 0.19;
    const d = z - hz;
    const rr = hr * hr - d * d;
    if (rr <= 0.0004) return;
    const r = Math.sqrt(rr);
    const shell = this.player ? [240, 242, 248] : SAND;
    ctx.beginPath();
    ctx.arc(x, 0, r, 0, TAU);
    ctx.fillStyle = this.cc(scale(shell, 0.55 + 0.45 * clamp((d + hr) / (2 * hr), 0, 1)));
    ctx.fill();
    if (d > -0.05 && d < 0.07) {
      // Goggles.
      ctx.beginPath();
      ctx.arc(x, 0, r, -0.9, 0.9);
      ctx.closePath();
      ctx.fillStyle = '#0d1016';
      ctx.fill();
      ctx.fillStyle = 'rgba(230,236,244,0.6)';
      for (const s of [-1, 1]) {
        ctx.beginPath();
        ctx.arc(x + r * 0.86, s * r * 0.36, 0.03, 0, TAU);
        ctx.fill();
      }
    }
    if (d > hr - 0.09) {
      // A dark crest, front to back.
      ctx.fillStyle = this.cc(GUN);
      ctx.fillRect(x - r, -0.04, 2 * r, 0.08);
    }
  }

  /** Roll cage in the crew's colour, with a light bar across the front hoop. */
  cage(ctx, z, t, top) {
    const zt = 1.06;
    const u = clamp((z - 0.36) / (zt - 0.36), 0, 1);
    const fx = 0.3 - 0.32 * u;
    const rx = -0.74;
    const y = 0.5 - 0.06 * u;
    if (z < zt) {
      ctx.fillStyle = this.cc(this.side(this.paint, 0.3 + 0.6 * u));
      for (const [px, py] of [[fx, -y], [fx, y], [rx, -y], [rx, y]]) {
        ctx.beginPath();
        ctx.arc(px, py, 0.05, 0, TAU);
        ctx.fill();
      }
      return;
    }
    const path = () => {
      ctx.beginPath();
      ctx.moveTo(fx, -y);
      ctx.lineTo(fx, y);
      ctx.lineTo(rx, y);
      ctx.lineTo(rx, -y);
      ctx.closePath();
      ctx.moveTo(fx, -y);
      ctx.lineTo(rx, y);
    };
    path();
    ctx.strokeStyle = INK;
    ctx.lineWidth = 0.14;
    ctx.stroke();
    path();
    ctx.strokeStyle = this.cc(top ? mix(this.paint, WHITE, 0.12) : scale(this.paint, 0.8));
    ctx.lineWidth = 0.085;
    ctx.stroke();
    if (top) for (const ly of [-0.27, -0.09, 0.09, 0.27]) this.lamp(ctx, fx + 0.02, ly, 0.05, !this.charred);
  }

  // ---- pickup ----

  scoop(ctx, z, t, top) {
    roundRect(ctx, 0.56, -0.17, 1.02, 0.17, 0.05);
    ctx.fillStyle = this.cc(top ? mix(this.paint, WHITE, 0.1) : this.side(this.paint, t));
    ctx.fill();
    if (!top) return;
    this.ink(ctx, 0.035);
    roundRect(ctx, 0.92, -0.12, 1.0, 0.12, 0.02);
    ctx.fillStyle = '#07080b';
    ctx.fill();
  }

  bedWalls(ctx, z, t, top) {
    const b = this.sk.bed;
    roundRect(ctx, b.x0, -b.y, b.x1, b.y, 0.06);
    ctx.strokeStyle = top ? INK : this.cc(this.side(this.paint, 0.4 + 0.5 * t));
    ctx.lineWidth = top ? 0.13 : 0.09;
    ctx.stroke();
    if (!top) return;
    roundRect(ctx, b.x0, -b.y, b.x1, b.y, 0.06);
    ctx.strokeStyle = this.cc(mix(this.paint, WHITE, 0.15));
    ctx.lineWidth = 0.07;
    ctx.stroke();
  }

  /** Junk in the bed: two oil drums, a jerry can, a spare. */
  cargo(ctx, z) {
    const [c0, c1] = this.wear.drums;
    const zz = z - 0.62;
    for (const [x, y, c] of [[-0.82, 0.34, c0], [-0.84, -0.3, c1]]) {
      if (zz > 0.36) continue;
      const tip = zz + DZ >= 0.36;
      ctx.beginPath();
      ctx.arc(x, y, 0.2, 0, TAU);
      const rib = Math.abs(zz - 0.12) < 0.03 || Math.abs(zz - 0.24) < 0.03;
      ctx.fillStyle = this.cc(tip ? mix(c, WHITE, 0.12) : scale(c, rib ? 0.95 : 0.55 + 0.3 * (zz / 0.36)));
      ctx.fill();
      if (tip) {
        this.ink(ctx, 0.035);
        ctx.beginPath();
        ctx.arc(x, y, 0.15, 0, TAU);
        ctx.strokeStyle = 'rgba(0,0,0,0.3)';
        ctx.lineWidth = 0.02;
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(x + 0.08, y - 0.06, 0.03, 0, TAU);
        ctx.fillStyle = 'rgba(20,16,12,0.7)';
        ctx.fill();
      }
    }
    if (zz < 0.24) {
      const tip = zz + DZ >= 0.24;
      roundRect(ctx, -1.46, 0.22, -1.16, 0.52, 0.04);
      ctx.fillStyle = this.cc(tip ? CAN : scale(CAN, 0.5 + 0.4 * (zz / 0.24)));
      ctx.fill();
      if (tip) {
        this.ink(ctx, 0.03);
        ctx.fillStyle = this.cc(STEEL);
        ctx.fillRect(-1.24, 0.24, 0.06, 0.08);
      }
    }
    if (zz < 0.12) this.flatTyre(ctx, -1.28, -0.3, 0.27, zz / 0.12, zz + DZ >= 0.12);
  }

  // ---- wagon ----

  /** Roof rack with two jerry cans. */
  rack(ctx, z, t, top) {
    const zz = z - 1.0;
    if (zz < 0.05) {
      roundRect(ctx, -1.42, -0.56, -0.12, 0.56, 0.05);
      ctx.strokeStyle = this.cc(STEEL);
      ctx.lineWidth = 0.05;
      ctx.stroke();
      ctx.beginPath();
      for (const x of [-1.1, -0.77, -0.44]) {
        ctx.moveTo(x, -0.56);
        ctx.lineTo(x, 0.56);
      }
      ctx.stroke();
    }
    const can = CAN;
    for (const y of [-0.27, 0.27]) {
      roundRect(ctx, -1.32, y - 0.17, -0.98, y + 0.17, 0.04);
      ctx.fillStyle = this.cc(top ? can : scale(can, 0.5 + 0.4 * t));
      ctx.fill();
      if (top) {
        this.ink(ctx, 0.03);
        ctx.fillStyle = this.cc(STEEL);
        ctx.fillRect(-1.08, y - 0.04, 0.08, 0.08);
      }
    }
  }

  /** NOVA band from x0 to x1 (car-local, x forward): reads on any body colour. */
  novaBand(ctx, x0, x1, chevrons) {
    const k = this.charred ? 0.35 : 1;
    const hw = 0.2;
    ctx.fillStyle = `rgba(12,10,20,${0.84 * k})`;
    ctx.fillRect(x0, -hw, x1 - x0, 2 * hw);
    ctx.fillStyle = `rgba(255,63,164,${0.95 * k})`;
    ctx.fillRect(x0, -hw - 0.05, x1 - x0, 0.045);
    ctx.fillRect(x0, hw + 0.005, x1 - x0, 0.045);
    if (!chevrons) return;
    ctx.strokeStyle = `rgba(255,214,236,${0.9 * k})`;
    ctx.lineWidth = 0.065;
    ctx.lineJoin = 'miter';
    ctx.beginPath();
    for (const x of [0.42, 0.68, 0.94, -1.22, -1.48]) {
      ctx.moveTo(x - 0.13, -0.13);
      ctx.lineTo(x, 0);
      ctx.lineTo(x - 0.13, 0.13);
    }
    ctx.stroke();
  }
}

/** Soft ground shadow for a car, drawn once and shared. */
export function makeShadow() {
  const pad = 0.8;
  const w = Math.ceil((2 * (H + R) + 2 * pad) * PPU * 0.5);
  const h = Math.ceil((2 * R + 2 * pad) * PPU * 0.5);
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  const k = PPU * 0.5;
  ctx.shadowColor = 'rgba(0,0,0,0.75)';
  ctx.shadowBlur = 0.35 * k;
  ctx.shadowOffsetX = 10000;
  ctx.setTransform(k, 0, 0, k, w / 2 - 10000, h / 2);
  ctx.fillStyle = '#000';
  stadiumPath(ctx, H + 0.02, R + 0.04);
  ctx.fill();
  return { canvas: c, ox: w / 2, oy: h / 2, scale: 1 / k };
}
