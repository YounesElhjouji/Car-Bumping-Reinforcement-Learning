// Season 2 scenery and gadgets, drawn in the renderer's tilted world space:
// extruded obstacles (that sink when the closing wall reaches them), openings
// in the wall, floating item gems, stun pucks, shield bubbles and stun arcs.
// Purely cosmetic.

import { ITEM, PICKUP_STRIDE, PUCK_STRIDE, OBST_STRIDE } from './sim.js';

const TAU = Math.PI * 2;
const TILT = 0.8;
const LIFT = 0.6;
const ZL = LIFT / TILT;
export const OBST_H = 1.5;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const easeOutBack = (t) => 1 + 2.7 * Math.pow(t - 1, 3) + 1.7 * Math.pow(t - 1, 2);

export const ITEM_COL = {
  [ITEM.PUCK]: [255, 200, 56],
  [ITEM.SHIELD]: [90, 200, 255],
  [ITEM.REPAIR]: [80, 228, 140],
};
export const ITEM_NAME = { [ITEM.PUCK]: 'STUN PUCK', [ITEM.SHIELD]: 'SHIELD', [ITEM.REPAIR]: 'REPAIR' };
const SHIELD_COL = ITEM_COL[ITEM.SHIELD];
const DANGER = [255, 70, 92];
const COOL = [125, 215, 255];
const WHITE = [255, 255, 255];

const glowCache = new Map();
/** Soft round glow sprite (for additive blending). */
export function glow(c) {
  const key = c.join(',');
  let s = glowCache.get(key);
  if (s) return s;
  s = document.createElement('canvas');
  s.width = s.height = 64;
  const x = s.getContext('2d');
  const gr = x.createRadialGradient(32, 32, 0, 32, 32, 32);
  gr.addColorStop(0, css(c, 1));
  gr.addColorStop(0.35, css(c, 0.45));
  gr.addColorStop(1, css(c, 0));
  x.fillStyle = gr;
  x.fillRect(0, 0, 64, 64);
  glowCache.set(key, s);
  return s;
}

// ---------- tiny flat-shaded meshes (the item gems) ----------

function prism(outline, depth) {
  // Extrude a 2D outline (u, w) in the x-z plane along y: a standing badge.
  const n = outline.length;
  const v = [];
  for (const s of [1, -1]) for (const [u, w] of outline) v.push([u, s * depth, w]);
  const front = [...Array(n).keys()];
  const faces = [front, front.map((i) => n + i).reverse()];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    faces.push([i, j, n + j, n + i]);
  }
  return { v, f: faces };
}
const MESHES = {
  // Stun puck: an energy crystal.
  [ITEM.PUCK]: {
    v: [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1.45], [0, 0, -1.45]],
    f: [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]],
  },
  // Shield: a standing hexagonal badge.
  [ITEM.SHIELD]: prism([...Array(6).keys()].map((k) => [Math.cos((k * Math.PI) / 3 + Math.PI / 6) * 1.1, Math.sin((k * Math.PI) / 3 + Math.PI / 6) * 1.1]), 0.3),
  // Repair: a standing cross.
  [ITEM.REPAIR]: prism([[0.36, 1.05], [0.36, 0.36], [1.05, 0.36], [1.05, -0.36], [0.36, -0.36], [0.36, -1.05], [-0.36, -1.05], [-0.36, -0.36], [-1.05, -0.36], [-1.05, 0.36], [-0.36, 0.36], [-0.36, 1.05]], 0.3),
};
const LIGHT = (() => {
  const l = [-0.45, -0.4, 0.8];
  const m = Math.hypot(...l);
  return l.map((x) => x / m);
})();

/**
 * A gem at ground (x, y), height z, size s, turned by yaw. Works in world space
 * (inside the tilted transform) and in screen space (with scale(k, k * TILT)).
 */
export function drawGem(ctx, kind, x, y, z, s, yaw, alpha = 1) {
  const mesh = MESHES[kind];
  if (!mesh) return;
  drawMesh(ctx, mesh, ITEM_COL[kind], x, y, z, s, yaw, alpha);
}

/** Any star-shaped mesh { v: [[x, y, z]], f: [[i, j, k, ...]] }, flat-shaded in colour `col`. */
export function drawMesh(ctx, mesh, col, x, y, z, s, yaw, alpha = 1) {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const P = mesh.v.map(([a, b, c]) => [a * cy - b * sy, a * sy + b * cy, c]);
  const faces = [];
  for (const f of mesh.f) {
    let mx = 0;
    let my = 0;
    let mz = 0;
    for (const i of f) {
      mx += P[i][0];
      my += P[i][1];
      mz += P[i][2];
    }
    mx /= f.length;
    my /= f.length;
    mz /= f.length;
    const [a, b, c] = [P[f[0]], P[f[1]], P[f[2]]];
    const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const nl = Math.hypot(...n) || 1;
    n = n.map((q) => q / nl);
    // These shapes are star-shaped around the origin, so outward = away from it.
    if (n[0] * mx + n[1] * my + n[2] * mz < 0) n = n.map((q) => -q);
    // Towards the camera is (0, 0.6, 0.8): skip faces turned away.
    if (n[1] * 0.6 + n[2] * 0.8 <= 0.01) continue;
    const lit = Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
    faces.push({ f, depth: my * 0.6 + mz * 0.8, lit });
  }
  faces.sort((p, q) => p.depth - q.depth);
  const dark = mix(col, [10, 14, 24], 0.55);
  const bright = mix(col, WHITE, 0.6);
  ctx.globalAlpha = alpha;
  ctx.lineJoin = 'round';
  ctx.lineWidth = 0.05 * s;
  for (const { f, lit } of faces) {
    ctx.beginPath();
    for (const i of f) ctx.lineTo(x + P[i][0] * s, y + P[i][1] * s - (z + P[i][2] * s) * ZL);
    ctx.closePath();
    const c = lit > 0.75 ? mix(col, bright, (lit - 0.75) * 3) : mix(dark, col, lit / 0.75);
    ctx.fillStyle = css(c);
    ctx.fill();
    ctx.strokeStyle = css(mix(c, WHITE, 0.25), 0.6);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

// ---------- geometry helpers ----------

function capsulePath(ctx, ax, ay, bx, by, r) {
  ctx.beginPath();
  const dx = bx - ax;
  const dy = by - ay;
  if (dx * dx + dy * dy < 1e-6) {
    ctx.arc(ax, ay, r, 0, TAU);
    return;
  }
  const th = Math.atan2(dy, dx);
  ctx.arc(bx, by, r, th - Math.PI / 2, th + Math.PI / 2);
  ctx.arc(ax, ay, r, th + Math.PI / 2, th + Math.PI * 1.5);
  ctx.closePath();
}

/**
 * A piece's outline at lift dz with radius rr: its two long edges plus round caps
 * only where the wall really ends (no seams at joints). frontOnly keeps the part
 * facing the camera (for lines drawn over the side face).
 */
function outlinePath(ctx, o, dz, rr, frontOnly = false) {
  const ax = o.ax;
  const ay = o.ay - dz;
  const bx = o.bx;
  const by = o.by - dz;
  ctx.beginPath();
  const arcPts = (cx, cy, a0, a1) => {
    let pen = false;
    for (let k = 0; k <= 16; k++) {
      const a = a0 + ((a1 - a0) * k) / 16;
      if (frontOnly && Math.sin(a) < -0.02) {
        pen = false;
        continue;
      }
      const x = cx + Math.cos(a) * rr;
      const y = cy + Math.sin(a) * rr;
      if (pen) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      pen = true;
    }
  };
  if (o.pillar) {
    arcPts(ax, ay, 0, TAU);
    return;
  }
  const th = Math.atan2(by - ay, bx - ax);
  const nx = -Math.sin(th);
  const ny = Math.cos(th);
  for (const sg of [1, -1]) {
    if (frontOnly && sg * ny < -0.02) continue;
    ctx.moveTo(ax + nx * rr * sg, ay + ny * rr * sg);
    ctx.lineTo(bx + nx * rr * sg, by + ny * rr * sg);
  }
  if (o.capA) arcPts(ax, ay, th + Math.PI / 2, th + Math.PI * 1.5);
  if (o.capB) arcPts(bx, by, th - Math.PI / 2, th + Math.PI / 2);
}

/**
 * Fill a piece's capsule at lift dz, radius rr: a butt-ended band plus a round
 * end wherever the piece owns that end (real ends, and joints it draws first).
 */
function spineFill(ctx, o, dz, rr, style) {
  ctx.fillStyle = style;
  ctx.strokeStyle = style;
  if (!o.pillar) {
    ctx.beginPath();
    ctx.moveTo(o.ax, o.ay - dz);
    ctx.lineTo(o.bx, o.by - dz);
    ctx.lineCap = 'butt';
    ctx.lineWidth = rr * 2;
    ctx.stroke();
  }
  ctx.beginPath();
  if (o.roundA || o.pillar) {
    ctx.moveTo(o.ax + rr, o.ay - dz);
    ctx.arc(o.ax, o.ay - dz, rr, 0, TAU);
  }
  if ((o.roundB || o.pillar) && !o.pillar) {
    ctx.moveTo(o.bx + rr, o.by - dz);
    ctx.arc(o.bx, o.by - dz, rr, 0, TAU);
  }
  ctx.fill();
}

/** Convex hull (monotone chain) of a few points. */
function hull(pts) {
  pts.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [];
  for (const p of pts) {
    while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop();
    lo.push(p);
  }
  const up = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop();
    up.push(p);
  }
  lo.pop();
  up.pop();
  return lo.concat(up);
}

/** Sub-arcs of [a0, a1] that are not inside any opening. */
export function solidArcs(gaps, a0, a1) {
  let segs = [[a0, a1]];
  for (const g of gaps) {
    for (const k of [-1, 0, 1]) {
      const lo = g.a - g.h + k * TAU;
      const hi = g.a + g.h + k * TAU;
      const next = [];
      for (const [s, e] of segs) {
        if (hi <= s || lo >= e) next.push([s, e]);
        else {
          if (lo > s) next.push([s, lo]);
          if (hi < e) next.push([hi, e]);
        }
      }
      segs = next;
    }
  }
  return segs;
}

/** Add circle arcs (cx, cy, r) over [a0, a1] minus the openings to the current path. */
export function arcsPath(ctx, gaps, cx, cy, r, a0, a1) {
  for (const [s, e] of gaps.length ? solidArcs(gaps, a0, a1) : [[a0, a1]]) {
    ctx.moveTo(cx + Math.cos(s) * r, cy + Math.sin(s) * r);
    ctx.arc(cx, cy, r, s, e);
  }
}

export class Props {
  constructor() {
    this.obst = [];
    this.gaps = [];
    this.pickups = [];
    this.pucks = [];
    this.seen = new Set();
  }

  reset(g) {
    const ob = g.world.obstacles();
    this.obst = [];
    for (let k = 0; k < ob.length; k += OBST_STRIDE) {
      const o = { ax: ob[k], ay: ob[k + 1], bx: ob[k + 2], by: ob[k + 3], r: ob[k + 4], reach: ob[k + 5] };
      o.h = OBST_H;
      o.ghost = 1;
      o.warn = 0;
      o.y = (o.ay + o.by) / 2;
      o.pillar = Math.hypot(o.bx - o.ax, o.by - o.ay) < 1e-3;
      this.obst.push(o);
    }
    // Long walls are chains of short pieces (for depth sorting). Find the joints so a
    // chain draws as one continuous wall: caps only at its real ends, one shared gradient.
    const near = (x0, y0, x1, y1) => Math.abs(x0 - x1) < 1e-3 && Math.abs(y0 - y1) < 1e-3;
    const root = this.obst.map((_, i) => i);
    const find = (i) => (root[i] === i ? i : (root[i] = find(root[i])));
    this.obst.forEach((o, i) => {
      o.capA = true;
      o.capB = true;
      o.roundA = true;
      o.roundB = true;
      if (o.pillar) return;
      this.obst.forEach((q, j) => {
        if (i === j || q.pillar) return;
        const ja = near(o.ax, o.ay, q.ax, q.ay) || near(o.ax, o.ay, q.bx, q.by);
        const jb = near(o.bx, o.by, q.ax, q.ay) || near(o.bx, o.by, q.bx, q.by);
        const first = o.y < q.y || (o.y === q.y && i < j);
        if (ja) {
          o.capA = false;
          o.roundA = first;
        }
        if (jb) {
          o.capB = false;
          o.roundB = first;
        }
        if (ja || jb) root[find(i)] = find(j);
      });
    });
    const ext = new Map();
    this.obst.forEach((o, i) => {
      const k = find(i);
      const e = ext.get(k) ?? { xL: Infinity, xR: -Infinity, yT: Infinity };
      e.xL = Math.min(e.xL, o.ax - o.r, o.bx - o.r);
      e.xR = Math.max(e.xR, o.ax + o.r, o.bx + o.r);
      e.yT = Math.min(e.yT, o.ay - o.r, o.by - o.r);
      ext.set(k, e);
    });
    this.obst.forEach((o, i) => (o.chain = ext.get(find(i))));
    const gp = g.world.gaps();
    this.gaps = [];
    for (let k = 0; k < gp.length; k += 2) this.gaps.push({ a: gp[k], h: gp[k + 1] });
    this.pickups = [];
    this.pucks = [];
    this.seen.clear();
  }

  /** Per-frame: sink obstacles the wall has reached, fade ones hiding the focus car, read pickups and pucks. */
  update(r, g, alpha, dt, focus) {
    const R = g.arenaR;
    for (const o of this.obst) {
      const active = o.reach <= R - 0.6;
      o.h += ((active ? OBST_H : 0) - o.h) * (1 - Math.exp(-(active ? 10 : 3.5) * dt));
      o.warn = active ? clamp(1 - (R - 0.6 - o.reach) / 4, 0, 1) * (g.arenaR < g.arenaR0 - 0.01 ? 1 : 0) : 0;
      let ghost = 1;
      if (focus && o.h > 0.2) {
        // Closest point of the obstacle to the focus car; fade if the car is just behind it.
        const dx = o.bx - o.ax;
        const dy = o.by - o.ay;
        const l2 = dx * dx + dy * dy;
        const t = l2 > 1e-6 ? clamp(((focus.x - o.ax) * dx + (focus.y - o.ay) * dy) / l2, 0, 1) : 0;
        const qx = o.ax + dx * t;
        const qy = o.ay + dy * t;
        const behind = qy - focus.y;
        if (behind > -0.4 && behind < o.r + o.h * ZL + 1.6 && Math.abs(focus.x - qx) < o.r + 1.8) ghost = 0.38;
      }
      o.ghost += (ghost - o.ghost) * (1 - Math.exp(-10 * dt));
    }

    const pk = g.world.pickups();
    this.pickups.length = 0;
    const live = new Set();
    for (let k = 0; k < pk.length; k += PICKUP_STRIDE) {
      const p = { x: pk[k], y: pk[k + 1], kind: pk[k + 2] | 0, age: pk[k + 3] };
      const key = `${p.x.toFixed(2)},${p.y.toFixed(2)}`;
      live.add(key);
      if (!this.seen.has(key)) {
        this.seen.add(key);
        r.ring(p.x, p.y, 0.2, 2.2, 0.5, ITEM_COL[p.kind] ?? WHITE, 0.1);
      }
      this.pickups.push(p);
    }
    for (const k of this.seen) if (!live.has(k)) this.seen.delete(k);

    const pu = g.world.pucks();
    this.pucks.length = 0;
    const back = (1 - alpha) / 60;
    for (let k = 0; k < pu.length; k += PUCK_STRIDE) {
      const vx = pu[k + 2];
      const vy = pu[k + 3];
      const p = { x: pu[k] - vx * back, y: pu[k + 1] - vy * back, vx, vy, owner: pu[k + 4] | 0 };
      this.pucks.push(p);
      if (dt > 0 && Math.random() < 0.7) {
        r.particles.push({ k: 0, x: p.x, y: p.y, z: 0.45, vx: -vx * 0.1 + (Math.random() - 0.5) * 3, vy: -vy * 0.1 + (Math.random() - 0.5) * 3, vz: Math.random() * 2, grav: 8, life: 0.25, max: 0.25, c: [255, 226, 120], size: 0.06, drag: 4 });
      }
    }
  }

  /**
   * Openings: past the wall, inside an opening, the floor is gone. Cut it out
   * (and the slab edge below it on the near side), with a lit lip at the drop.
   */
  drawOpenings(ctx, g, RP, slabDz, t) {
    if (!this.gaps.length) return;
    const R = g.arenaR;
    for (const gp of this.gaps) {
      const s = gp.a - gp.h;
      const e = gp.a + gp.h;
      ctx.beginPath();
      ctx.arc(0, 0, R, s, e);
      ctx.arc(0, 0, RP + 0.05, e, s, true);
      ctx.closePath();
      const vg = ctx.createRadialGradient(0, 0, R, 0, 0, RP + 1);
      vg.addColorStop(0, '#020306');
      vg.addColorStop(1, '#05070c');
      ctx.fillStyle = vg;
      ctx.fill();
      // Near side: the slab's front face under the cut is gone too.
      for (const off of [-TAU, 0, TAU]) {
        const a = Math.max(s + off, 0.001);
        const b = Math.min(e + off, Math.PI - 0.001);
        if (b <= a) continue;
        ctx.beginPath();
        ctx.arc(0, 0, RP + 0.05, a, b);
        ctx.arc(0, slabDz + 0.05, RP + 0.05, b, a, true);
        ctx.closePath();
        ctx.fillStyle = '#04060a';
        ctx.fill();
      }
      // Cut faces down the sides of the opening.
      ctx.strokeStyle = 'rgba(14,19,29,1)';
      ctx.lineWidth = 0.35;
      ctx.beginPath();
      for (const a of [s, e]) {
        ctx.moveTo(Math.cos(a) * R, Math.sin(a) * R);
        ctx.lineTo(Math.cos(a) * (RP + 0.05), Math.sin(a) * (RP + 0.05));
      }
      ctx.stroke();
      // Warning lip at the drop.
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = css(DANGER, 0.2 + 0.08 * Math.sin(t * 3));
      ctx.lineWidth = 0.5;
      ctx.beginPath();
      ctx.arc(0, 0, R - 0.25, s, e);
      ctx.stroke();
      ctx.strokeStyle = css(mix(DANGER, WHITE, 0.3), 0.55);
      ctx.lineWidth = 0.07;
      ctx.beginPath();
      ctx.arc(0, 0, R, s, e);
      ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
      // Chevrons on the floor just inside, pointing out.
      ctx.fillStyle = css(DANGER, 0.13);
      const n = Math.max(1, Math.floor((2 * gp.h * R) / 1.4));
      for (let i = 0; i < n; i++) {
        const a = s + ((i + 0.5) / n) * (e - s);
        const cx = Math.cos(a);
        const cy = Math.sin(a);
        const r0 = R - 1.6;
        ctx.beginPath();
        ctx.moveTo(cx * (r0 + 0.9), cy * (r0 + 0.9));
        ctx.lineTo(cx * r0 - cy * 0.45, cy * r0 + cx * 0.45);
        ctx.lineTo(cx * (r0 + 0.25) - cy * 0.45, cy * (r0 + 0.25) + cx * 0.45);
        ctx.lineTo(cx * (r0 + 1.15), cy * (r0 + 1.15));
        ctx.lineTo(cx * (r0 + 0.25) + cy * 0.45, cy * (r0 + 0.25) - cx * 0.45);
        ctx.lineTo(cx * r0 + cy * 0.45, cy * r0 - cx * 0.45);
        ctx.closePath();
        ctx.fill();
      }
    }
  }

  /** The posts either side of each opening, for one half of the wall. */
  drawPosts(ctx, g, col, far, wallH) {
    const R = g.arenaR;
    for (const gp of this.gaps) {
      for (const a of [gp.a - gp.h, gp.a + gp.h]) {
        if ((Math.sin(a) < 0) !== far) continue;
        const x = Math.cos(a) * R;
        const y = Math.sin(a) * R;
        const h = (wallH + 0.35) * ZL;
        const r = 0.3;
        const side = ctx.createLinearGradient(x - r, 0, x + r, 0);
        side.addColorStop(0, '#1a2232');
        side.addColorStop(0.4, '#4a5774');
        side.addColorStop(1, '#141a26');
        ctx.fillStyle = side;
        ctx.beginPath();
        ctx.ellipse(x, y, r, r, 0, 0, Math.PI);
        ctx.lineTo(x - r, y - h);
        ctx.ellipse(x, y - h, r, r, 0, Math.PI, TAU);
        ctx.closePath();
        ctx.fill();
        ctx.globalCompositeOperation = 'lighter';
        ctx.fillStyle = css(mix(col, WHITE, 0.4), 0.95);
        ctx.beginPath();
        ctx.ellipse(x, y - h, r, r, 0, 0, TAU);
        ctx.fill();
        ctx.drawImage(glow(col), x - 1.1, y - h - 1.1, 2.2, 2.2);
        ctx.globalCompositeOperation = 'source-over';
      }
    }
  }

  /** Ground pass: contact shadows and the plates left by sunk obstacles. */
  drawGround(ctx) {
    for (const o of this.obst) {
      const k = o.h / OBST_H;
      if (k < 0.98) {
        capsulePath(ctx, o.ax, o.ay, o.bx, o.by, o.r);
        ctx.strokeStyle = `rgba(150,185,255,${0.1 * (1 - k)})`;
        ctx.lineWidth = 0.08;
        ctx.stroke();
      }
      if (k < 0.02) continue;
      ctx.fillStyle = `rgba(0,0,0,${0.18 * k})`;
      capsulePath(ctx, o.ax + 0.3 * k, o.ay + 0.6 * k, o.bx + 0.3 * k, o.by + 0.6 * k, o.r + 0.3);
      ctx.fill();
      ctx.fillStyle = `rgba(0,0,0,${0.32 * k})`;
      capsulePath(ctx, o.ax, o.ay, o.bx, o.by, o.r + 0.1);
      ctx.fill();
    }
  }

  /** Things that need depth sorting with the cars. */
  sortables(out) {
    for (const o of this.obst) if (o.h > 0.02) out.push({ y: o.y, ob: o });
    for (const p of this.pickups) out.push({ y: p.y, pk: p });
  }

  drawObstacle(ctx, o, t) {
    const h = o.h;
    const d = h * ZL;
    const r = o.r;
    const c = o.chain;
    ctx.globalAlpha = o.ghost;
    // Sides: the hull of the base and top capsules (stroking a polygon with a
    // round join of width 2r dilates it by exactly r, in the squashed space).
    const th = Math.atan2(o.by - o.ay, o.bx - o.ax);
    const nx = -Math.sin(th) * r;
    const ny = Math.cos(th) * r;
    // Curved-surface shading across the whole wall, lit from the upper left.
    const side = ctx.createLinearGradient(c.xL, 0, c.xR, 0);
    side.addColorStop(0, '#1b2231');
    side.addColorStop(0.25, '#3e4b66');
    side.addColorStop(0.6, '#2b3448');
    side.addColorStop(1, '#131925');
    ctx.fillStyle = side;
    ctx.strokeStyle = side;
    if (!o.pillar) {
      const pts = hull([
        [o.ax + nx, o.ay + ny], [o.ax - nx, o.ay - ny], [o.bx + nx, o.by + ny], [o.bx - nx, o.by - ny],
        [o.ax + nx, o.ay + ny - d], [o.ax - nx, o.ay - ny - d], [o.bx + nx, o.by + ny - d], [o.bx - nx, o.by - ny - d],
      ]);
      ctx.beginPath();
      for (const [x, y] of pts) ctx.lineTo(x, y);
      ctx.closePath();
      ctx.fill();
    }
    ctx.lineCap = 'round';
    ctx.lineWidth = r * 2;
    ctx.beginPath();
    if (o.roundA || o.pillar) {
      ctx.moveTo(o.ax, o.ay);
      ctx.lineTo(o.ax, o.ay - d - 1e-4);
    }
    if (o.roundB && !o.pillar) {
      ctx.moveTo(o.bx, o.by);
      ctx.lineTo(o.bx, o.by - d - 1e-4);
    }
    ctx.stroke();
    ctx.lineCap = 'butt';
    // Accent band low on the front of the side.
    if (h > 0.3) {
      ctx.globalCompositeOperation = 'lighter';
      outlinePath(ctx, o, 0.22 * ZL, r + 0.01, true);
      ctx.strokeStyle = css(o.warn > 0 ? DANGER : o.tint ?? COOL, o.warn > 0 ? 0.2 + 0.4 * o.warn : o.tint ? 0.4 : 0.16);
      ctx.lineWidth = 0.06;
      ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
    }
    // Top face, rim highlight, inset panel and its light inlay.
    const top = ctx.createLinearGradient(c.xL, c.yT - d, c.xR, c.yT - d + 4);
    top.addColorStop(0, '#5d6b88');
    top.addColorStop(1, '#3d4963');
    spineFill(ctx, o, d, r, top);
    outlinePath(ctx, o, d, r - 0.02);
    ctx.strokeStyle = 'rgba(255,255,255,0.3)';
    ctx.lineWidth = 0.045;
    ctx.stroke();
    const ri = Math.max(0.08, r - 0.24);
    spineFill(ctx, o, d, ri, '#262f42');
    ctx.globalCompositeOperation = 'lighter';
    const warn = o.warn > 0 ? o.warn * (0.6 + 0.4 * Math.sin(t * 12)) : 0;
    outlinePath(ctx, o, d, ri);
    ctx.strokeStyle = warn > 0 ? css(DANGER, 0.3 + 0.6 * warn) : css(o.tint ?? COOL, o.tint ? 0.75 : 0.3);
    ctx.lineWidth = 0.045;
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
  }

  drawPickup(ctx, p, t) {
    const col = ITEM_COL[p.kind] ?? WHITE;
    const pop = Math.max(0.01, p.age < 0.35 ? easeOutBack(p.age / 0.35) : 1);
    const z = 0.85 + 0.12 * Math.sin(t * 2.4 + p.x);
    // Pool of light on the floor, and a soft contact shadow.
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = 0.3 * pop;
    ctx.drawImage(glow(col), p.x - 1.3, p.y - 1.3, 2.6, 2.6);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = 'rgba(0,0,0,0.28)';
    ctx.beginPath();
    ctx.arc(p.x, p.y, 0.38 * pop, 0, TAU);
    ctx.fill();
    // Halo behind the gem.
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = 0.45 * pop;
    ctx.drawImage(glow(col), p.x - 0.9, p.y - z * ZL - 0.9, 1.8, 1.8);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
    drawGem(ctx, p.kind, p.x, p.y, z, 0.42 * pop, t * 1.6 + p.y);
  }

  /** Additive pass (after the cars): the pucks themselves. */
  drawPucks(ctx, colorOf) {
    if (!this.pucks.length) return;
    ctx.globalCompositeOperation = 'lighter';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const p of this.pucks) {
      const sp = Math.hypot(p.vx, p.vy) || 1;
      const ux = p.vx / sp;
      const uy = p.vy / sp;
      const y = p.y - 0.55 * ZL;
      const tail = 3.2;
      const c = colorOf(p.owner);
      // Trail in the thrower's colour.
      const gr = ctx.createLinearGradient(p.x, y, p.x - ux * tail, y - uy * tail);
      gr.addColorStop(0, 'rgba(200,235,255,0.8)');
      gr.addColorStop(0.35, css(c, 0.4));
      gr.addColorStop(1, css(c, 0));
      ctx.strokeStyle = gr;
      ctx.lineWidth = 0.42;
      ctx.beginPath();
      ctx.moveTo(p.x, y);
      ctx.lineTo(p.x - ux * tail, y - uy * tail);
      ctx.stroke();
      // Glow on the floor below, so you can read where it is.
      ctx.drawImage(glow([120, 200, 255]), p.x - 1.1, p.y - 0.7, 2.2, 1.4);
      // The charged orb.
      ctx.drawImage(glow([150, 215, 255]), p.x - 1.4, y - 1.4, 2.8, 2.8);
      ctx.fillStyle = '#f2fbff';
      ctx.beginPath();
      ctx.arc(p.x, y, 0.24, 0, TAU);
      ctx.fill();
      // Crackle.
      ctx.strokeStyle = 'rgba(190,230,255,0.9)';
      ctx.lineWidth = 0.07;
      for (let k = 0; k < 3; k++) {
        let ang = Math.random() * TAU;
        let x = p.x + Math.cos(ang) * 0.2;
        let yy = y + Math.sin(ang) * 0.2;
        ctx.beginPath();
        ctx.moveTo(x, yy);
        for (let j = 0; j < 3; j++) {
          ang += (Math.random() - 0.5) * 1.4;
          x += Math.cos(ang) * 0.28;
          yy += Math.sin(ang) * 0.28;
          ctx.lineTo(x, yy);
        }
        ctx.stroke();
      }
    }
    ctx.globalCompositeOperation = 'source-over';
  }
}

/**
 * Shield: a cut-crystal shell that hugs the car's shape. A low-poly mesh built
 * around the car's footprint (rounded-rectangle rings at four heights, each
 * offset half a step from the last so the sides break into diamond facets),
 * flat-shaded like the pickup gems. Drawn in two passes: the far facets before
 * the car, the near ones after it, so the car sits inside the crystal.
 */
const SHELL_N = 10;
let shellMesh = null;
function shell(H, R, carH) {
  if (shellMesh) return shellMesh;
  const ring = (k, sc, z, half) => {
    const th = ((k + (half ? 0.5 : 0)) / SHELL_N) * TAU;
    const c = Math.cos(th);
    const si = Math.sin(th);
    const ax = c > 0 ? 2.3 : H + R + 0.32; // the front clears the spiked ram
    const ay = R + 0.34;
    const p = 0.55; // superellipse: a rounded rectangle
    return [Math.sign(c) * Math.abs(c) ** p * ax * sc, Math.sign(si) * Math.abs(si) ** p * ay * sc, z];
  };
  const levels = [
    [0.82, 0.04, false],
    [1.0, 0.55, true],
    [0.86, carH + 0.12, false],
    [0.52, carH + 0.42, true],
  ];
  const v = [];
  for (const [sc, z, half] of levels) for (let k = 0; k < SHELL_N; k++) v.push(ring(k, sc, z, half));
  const f = [];
  const at = (l, k) => l * SHELL_N + (((k % SHELL_N) + SHELL_N) % SHELL_N);
  for (let l = 0; l < levels.length - 1; l++) {
    // Zig-zag between a ring and the next (offset by half a step either way).
    const up = levels[l + 1][2];
    for (let k = 0; k < SHELL_N; k++) {
      if (up) {
        f.push([at(l, k), at(l, k + 1), at(l + 1, k)]);
        f.push([at(l + 1, k), at(l, k + 1), at(l + 1, k + 1)]);
      } else {
        f.push([at(l, k), at(l + 1, k + 1), at(l + 1, k)]);
        f.push([at(l, k), at(l, k + 1), at(l + 1, k + 1)]);
      }
    }
  }
  // Table on top.
  f.push([...Array(SHELL_N).keys()].map((k) => at(levels.length - 1, k)));
  shellMesh = { v, f, cz: carH * 0.5 };
  return shellMesh;
}

export function drawShield(ctx, s, v, t, H, R, carH, pass = 'front') {
  const mesh = shell(H, R, carH);
  const left = s.shield;
  const hit = v.shieldHit ?? 0;
  const flick = left < 1 ? (Math.sin(t * 30) > 0 ? 1 : 0.3) : 1;
  const born = clamp((4 - left) / 0.22, 0, 1);
  const a = flick * clamp(left * 3, 0, 1) * (0.4 + 0.6 * born);
  if (a <= 0.01) return;
  const grow = 1 + 0.25 * (1 - born) * (1 - born) + 0.05 * hit;
  const ca = Math.cos(s.a);
  const sa = Math.sin(s.a);
  const ox = s.x + v.lx;
  const oy = s.y + v.ly;
  const oz = v.z;
  const P = mesh.v.map(([x, y, z]) => [ox + (x * ca - y * sa) * grow, oy + (x * sa + y * ca) * grow, oz + (z - mesh.cz) * grow + mesh.cz]);
  const C = [ox, oy, oz + mesh.cz];
  const back = pass === 'back';
  const faces = [];
  for (const f of mesh.f) {
    let mx = 0;
    let my = 0;
    let mz = 0;
    for (const i of f) {
      mx += P[i][0];
      my += P[i][1];
      mz += P[i][2];
    }
    mx /= f.length;
    my /= f.length;
    mz /= f.length;
    const [p0, p1, p2] = [P[f[0]], P[f[1]], P[f[2]]];
    const u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    const w = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const nl = Math.hypot(...n) || 1;
    n = n.map((q) => q / nl);
    if (n[0] * (mx - C[0]) + n[1] * (my - C[1]) + n[2] * (mz - C[2]) < 0) n = n.map((q) => -q);
    const facing = n[1] * 0.6 + n[2] * 0.8;
    if (back ? facing > 0 : facing <= 0) continue;
    const lit = Math.max(0, n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
    faces.push({ f, depth: my * 0.6 + mz * 0.8, lit, facing: Math.abs(facing) });
  }
  faces.sort((p, q) => p.depth - q.depth);
  const col = SHIELD_COL;
  const ice = mix(col, WHITE, 0.55);
  ctx.save();
  ctx.lineJoin = 'round';
  for (const { f, lit, facing } of faces) {
    ctx.beginPath();
    for (const i of f) ctx.lineTo(P[i][0], P[i][1] - P[i][2] * ZL);
    ctx.closePath();
    // Fresnel: facets seen edge-on are denser; lit facets go bright.
    const dens = (back ? 0.14 : 0.2) + 0.38 * (1 - facing) + 0.25 * hit;
    ctx.globalCompositeOperation = 'source-over';
    ctx.fillStyle = css(mix(mix(col, [12, 20, 40], 0.35), ice, lit), dens * a);
    ctx.fill();
    ctx.globalCompositeOperation = 'lighter';
    if (!back && lit > 0.7) {
      ctx.fillStyle = `rgba(255,255,255,${(lit - 0.7) * 1.6 * a})`;
      ctx.fill();
    }
    ctx.strokeStyle = css(ice, (back ? 0.12 : 0.34 + 0.5 * hit) * a);
    ctx.lineWidth = back ? 0.02 : 0.035;
    ctx.stroke();
  }
  // Glints on the crown that come and go.
  if (!back) {
    ctx.globalCompositeOperation = 'lighter';
    const top = 2 * SHELL_N;
    for (let k = 0; k < 3; k++) {
      const i = top + ((Math.floor(t * 1.3 + k * 4.7) * 5 + k * 3) % SHELL_N);
      const tw = Math.sin((t * 1.3 + k * 4.7) * Math.PI) ** 2;
      const [x, y, z] = P[i];
      const sz = 0.35 * tw;
      ctx.strokeStyle = `rgba(255,255,255,${0.9 * tw * a})`;
      ctx.lineWidth = 0.05;
      ctx.beginPath();
      ctx.moveTo(x - sz, y - z * ZL);
      ctx.lineTo(x + sz, y - z * ZL);
      ctx.moveTo(x, y - z * ZL - sz);
      ctx.lineTo(x, y - z * ZL + sz);
      ctx.stroke();
    }
  }
  ctx.restore();
}

/** Crackling arcs on a stunned car. */
export function drawStun(ctx, s, v) {
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const cx = s.x + v.lx;
  const cy = s.y + v.ly;
  for (let k = 0; k < 3; k++) {
    const a0 = Math.random() * TAU;
    const len = 1.2 + Math.random() * 1.4;
    ctx.strokeStyle = k === 0 ? 'rgba(255,236,140,0.9)' : 'rgba(140,215,255,0.8)';
    ctx.lineWidth = k === 0 ? 0.07 : 0.05;
    ctx.beginPath();
    for (let j = 0; j <= 6; j++) {
      const a = a0 + (j / 6) * len;
      const rr = 1.5 + (Math.random() - 0.5) * 0.5;
      const z = 0.5 + Math.random() * 0.7 + v.z;
      ctx.lineTo(cx + Math.cos(a) * rr, cy + Math.sin(a) * rr * 0.75 - z * ZL);
    }
    ctx.stroke();
  }
  ctx.drawImage(glow([140, 215, 255]), cx - 1.8, cy - 1.8 - (0.8 + v.z) * ZL, 3.6, 3.6);
  ctx.restore();
}
