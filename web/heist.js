// HEIST (season 3) on top of the season-2 renderer: vault garages set into the
// rim, the loot (gold gems and the violet Core), roof lights, and the crew
// scoreboard. Drawn in the renderer's tilted world space. Purely cosmetic.

import { F, CAR_STRIDE, LOOT_STRIDE, VAULT_STRIDE, CREWS, HEIST, HAZARD_STRIDE, MAPS } from './sim.js';
import { glow, drawMesh } from './props.js';

const TAU = Math.PI * 2;
const TILT = 0.8;
const LIFT = 0.6;
const ZL = LIFT / TILT;
const SLAB = 2.4;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const hexRgb = (h) => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const WHITE = [255, 255, 255];
export const GOLD = [255, 206, 84];
export const CORE = [196, 120, 255];
const LIGHT_ON = [130, 240, 255];
const LIGHT_NEG = [255, 140, 70];
/** Remix: the Hex, bumpers, the pit rims, the keep's walls, the turnstile's paint. */
export const HEX = [255, 46, 92];
const HEX_BODY = [96, 10, 34];
const BUMP = [255, 84, 214];
const PIT_RIM = [255, 128, 56];
const KEEP = [214, 172, 92];
const STRIPE = [255, 196, 60];
const BAR_H = 0.95;
const lerpAngle = (a, b, t) => {
  let d = b - a;
  while (d > Math.PI) d -= TAU;
  while (d < -Math.PI) d += TAU;
  return a + d * t;
};

// Slot k of a match plays as crew identity ids[k] (an evolved lineage keeps its name and colour).
let ids = null;
export const setCrewIds = (a) => {
  ids = a ?? null;
};
export const crewOf = (k) => CREWS[(ids?.[k] ?? k) % CREWS.length];
export const crewRgb = (k) => hexRgb(crewOf(k).color);
export const crewName = (k) => crewOf(k).name;

// A standing six-sided crystal, and a twenty-faced orb.
const CRYSTAL = (() => {
  const v = [];
  for (let k = 0; k < 6; k++) v.push([Math.cos((k * TAU) / 6), Math.sin((k * TAU) / 6), 0]);
  v.push([0, 0, 1.7], [0, 0, -1.0]);
  const f = [];
  for (let k = 0; k < 6; k++) {
    const j = (k + 1) % 6;
    f.push([k, j, 6], [j, k, 7]);
  }
  return { v, f };
})();
const ORB = (() => {
  const p = (1 + Math.sqrt(5)) / 2;
  const raw = [[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p], [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]];
  const m = Math.hypot(1, p);
  const v = raw.map((q) => q.map((x) => x / m));
  const f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  return { v, f };
})();

// The Hex: a stellated octahedron (spiky, and nothing like the gems).
const SHARD = (() => {
  const v = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const f = [];
  for (const sx of [1, -1]) {
    for (const sy of [1, -1]) {
      for (const sz of [1, -1]) {
        const X = sx > 0 ? 0 : 1;
        const Y = sy > 0 ? 2 : 3;
        const Z = sz > 0 ? 4 : 5;
        const s = v.length;
        v.push([sx * 0.95, sy * 0.95, sz * 0.95]);
        f.push([X, Y, s], [Y, Z, s], [Z, X, s]);
      }
    }
  }
  return { v, f };
})();

export class HeistView {
  reset(g) {
    const w = g.world;
    const vb = w.vaults();
    this.vaults = [];
    for (let k = 0; k < vb.length; k += VAULT_STRIDE) {
      const a = vb[k + 4];
      this.vaults.push({
        mx: vb[k], my: vb[k + 1], ix: vb[k + 2], iy: vb[k + 3], a, room: vb[k + 5], width: vb[k + 6], mouth: vb[k + 7],
        score: vb[k + 8], crew: vb[k + 9] | 0, rgb: crewRgb(vb[k + 9] | 0),
        ux: Math.cos(a), uy: Math.sin(a), shown: 0, pop: 0,
      });
    }
    this.curr = new Float32Array(w.loot());
    this.prev = this.curr.slice();
    this.loot = [];
    this.born = new Map();
    this.time = w.heistTime;
    this.map = w.map ?? 0;
    this.pits = [];
    this.bumpers = [];
    this.turn = null;
    this.pieces = [];
    this.jackpot = -1;
    this.readHazards(w.hazards(), true);
  }

  /** Hazards from the sim: pits and bumpers are fixed (bumpers flash), the turnstile turns. */
  readHazards(hb, first) {
    let bi = 0;
    for (let k = 0; k < hb.length; k += HAZARD_STRIDE) {
      const kind = hb[k] | 0;
      if (kind === 1) {
        if (first) this.pits.push({ x: hb[k + 1], y: hb[k + 2], r: hb[k + 3] });
      } else if (kind === 2) {
        if (!this.turn) this.turn = { x: hb[k + 1], y: hb[k + 2], a: hb[k + 3], pa: hb[k + 3], ang: hb[k + 3], half: hb[k + 4], r: hb[k + 5] };
        else {
          this.turn.pa = this.turn.a;
          this.turn.a = hb[k + 3];
        }
      } else if (kind === 3) {
        if (first) this.bumpers.push({ x: hb[k + 1], y: hb[k + 2], r: hb[k + 3], flash: 0, shown: 0, ob: null });
        else if (this.bumpers[bi]) this.bumpers[bi].flash = hb[k + 4];
        bi++;
      }
    }
  }

  /** The pit a point is over (for the fall animation), or null. */
  pitAt(x, y) {
    for (const p of this.pits) if (Math.hypot(x - p.x, y - p.y) < p.r + 0.6) return p;
    return null;
  }

  /** A piece of loot appeared: the Jackpot (big beam) or a re-drop after a sinkhole. */
  onDrop(r, i, jackpot, x, y) {
    if (jackpot) {
      this.jackpot = i;
      r.ring(x, y, 0.5, 9, 0.9, GOLD, 0.3);
      r.ring(x, y, 0.3, 5, 0.6, CORE, 0.2);
    } else {
      r.ring(x, y, 0.3, 2.4, 0.45, mix(GOLD, WHITE, 0.4), 0.1);
    }
  }

  onSink(r, x, y, value) {
    r.ring(x, y, 0.3, 3, 0.5, PIT_RIM, 0.14);
    r.popup(x, y - 1.2, value < 0 ? 'HEX SUNK' : 'SUNK', mix(PIT_RIM, WHITE, 0.3), 20, 0.9, 30);
  }

  /** The rim is open across each vault: these are the wall's gaps ({a, h} like props.gaps). */
  gaps() {
    const hw = 4.5;
    const h = Math.atan2(hw, Math.sqrt(HEIST.ARENA_R * HEIST.ARENA_R - hw * hw));
    return this.vaults.map((v) => ({ a: v.a, h }));
  }

  /** Tag the vault walls with their crew's colour. */
  tintWalls(obst) {
    for (const o of obst) {
      const mx = (o.ax + o.bx) / 2;
      const my = (o.ay + o.by) / 2;
      // Remix props: bumpers glow (and flash), the fortress keep is gilded.
      const bm = o.pillar ? this.bumpers.find((b) => Math.hypot(b.x - o.ax, b.y - o.ay) < 1e-3) : null;
      if (bm) {
        bm.ob = o;
        o.tint = BUMP;
        continue;
      }
      if (this.map === 3 && !o.pillar && Math.abs(Math.hypot(mx, my) - 11.5) < 1) {
        o.tint = KEEP;
        continue;
      }
      if (Math.hypot(mx, my) < HEIST.ARENA_R - 1) continue;
      let best = null;
      let bd = Infinity;
      for (const v of this.vaults) {
        const d = Math.hypot(mx - v.ix, my - v.iy);
        if (d < bd) {
          bd = d;
          best = v;
        }
      }
      if (best && bd < 9) o.tint = best.rgb;
    }
  }

  /** After each sim step. */
  step(g) {
    const cur = g.world.loot();
    this.prev = this.curr.length === cur.length ? this.curr : new Float32Array(cur);
    this.curr = new Float32Array(cur);
    if (this.prev.length < this.curr.length) {
      // New loot: it has no past position, so it starts where it is.
      const p = new Float32Array(this.curr);
      p.set(this.prev.subarray(0, Math.min(this.prev.length, p.length)));
      this.prev = p;
    }
    this.readHazards(g.world.hazards(), false);
    const vb = g.world.vaults();
    for (let k = 0, i = 0; k < vb.length; k += VAULT_STRIDE, i++) this.vaults[i].score = vb[k + 8];
  }

  /** Per frame: interpolated loot, animated scores. */
  update(r, g, alpha, dt, t) {
    const c = this.curr;
    const p = this.prev;
    this.loot.length = 0;
    if (this.turn) this.turn.ang = lerpAngle(this.turn.pa, this.turn.a, alpha);
    for (const b of this.bumpers) {
      if (b.flash > b.shown + 0.5) r.ring(b.x, b.y, b.r, b.r + 3.2, 0.35, BUMP, 0.12);
      b.shown = b.flash;
      if (b.ob) b.ob.tint = mix(BUMP, WHITE, b.flash * 0.8);
    }
    for (let k = 0, i = 0; k < c.length; k += LOOT_STRIDE, i++) {
      // A jump (a re-drop after a sinkhole) is a teleport, not a slide.
      const jump = Math.abs(c[k] - p[k]) + Math.abs(c[k + 1] - p[k + 1]) > 3;
      const x = jump ? c[k] : p[k] + (c[k] - p[k]) * alpha;
      const y = jump ? c[k + 1] : p[k + 1] + (c[k + 1] - p[k + 1]) * alpha;
      const key = i;
      if (!this.born.has(key)) {
        this.born.set(key, t);
        if (g.time > 0.5) r.ring(x, y, 0.3, 2.6, 0.55, GOLD, 0.12);
      }
      this.loot.push({
        i, x, y, vx: c[k + 2], vy: c[k + 3], r: c[k + 4], value: c[k + 5] | 0, vault: c[k + 6] | 0, crew: c[k + 7] | 0,
        age: t - this.born.get(key),
      });
    }
    for (const v of this.vaults) {
      if (v.shown !== v.score) {
        v.pop = 1;
        v.shown = v.score;
      }
      v.pop = Math.max(0, v.pop - dt * 2.2);
    }
  }

  sortables(out) {
    for (const l of this.loot) out.push({ y: l.y, lt: l });
    // The turnstile, in short pieces so cars sort in front of and behind it.
    if (this.turn) {
      const n = 7;
      for (let bar = 0; bar < 2; bar++) {
        const a = this.turn.ang + bar * (Math.PI / 2);
        const ux = Math.cos(a) * this.turn.half;
        const uy = Math.sin(a) * this.turn.half;
        for (let k = 0; k < 2 * n; k++) {
          const t0 = k / n - 1;
          const t1 = (k + 1) / n - 1;
          const { x, y } = this.turn;
          const hz = { bar: true, ax: x + ux * t0, ay: y + uy * t0, bx: x + ux * t1, by: y + uy * t1, end: k === 0 ? -1 : k === 2 * n - 1 ? 1 : 0 };
          out.push({ y: (hz.ay + hz.by) / 2, hz });
        }
      }
    }
    for (const b of this.bumpers) out.push({ y: b.y + 0.001, hz: { bump: b } });
  }

  // ---------- remix hazards ----------

  /** Floor pass (under everything): sinkholes, and the turnstile's sweep. */
  drawFloor(ctx, t) {
    for (const p of this.pits) {
      // The slope: a dark apron that fades into the floor.
      const out = p.r + 1.3;
      const ap = ctx.createRadialGradient(p.x, p.y, p.r * 0.9, p.x, p.y, out);
      ap.addColorStop(0, 'rgba(0,0,0,0.75)');
      ap.addColorStop(0.55, 'rgba(10,6,4,0.35)');
      ap.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = ap;
      ctx.beginPath();
      ctx.arc(p.x, p.y, out, 0, TAU);
      ctx.fill();
      // The hole: its far wall shows above, the bottom is black.
      ctx.save();
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, TAU);
      ctx.clip();
      const wall = ctx.createLinearGradient(0, p.y - p.r, 0, p.y + p.r);
      wall.addColorStop(0, '#3a2a22');
      wall.addColorStop(0.5, '#120c0a');
      wall.addColorStop(1, '#040304');
      ctx.fillStyle = wall;
      ctx.fillRect(p.x - p.r, p.y - p.r, p.r * 2, p.r * 2);
      ctx.fillStyle = '#010102';
      ctx.beginPath();
      ctx.arc(p.x, p.y + 1.7, p.r, 0, TAU);
      ctx.fill();
      // Faint embers deep down.
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = 0.18 + 0.06 * Math.sin(t * 1.3 + p.x);
      ctx.drawImage(glow(PIT_RIM), p.x - p.r * 0.7, p.y + 0.2 - p.r * 0.5, p.r * 1.4, p.r);
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
      ctx.restore();
      // A hazard rim, dashed and breathing.
      ctx.globalCompositeOperation = 'lighter';
      ctx.strokeStyle = css(PIT_RIM, 0.45 + 0.15 * Math.sin(t * 2.4 + p.y));
      ctx.lineWidth = 0.13;
      ctx.setLineDash([0.55, 0.4]);
      ctx.lineDashOffset = -t * 0.6;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r + 0.12, 0, TAU);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = css(PIT_RIM, 0.12);
      ctx.lineWidth = 0.06;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r + 1.1, 0, TAU);
      ctx.stroke();
      ctx.globalCompositeOperation = 'source-over';
    }
    if (this.turn) {
      // Where the bars sweep: a faint ring, and motion arcs trailing each arm.
      const R = this.turn.half;
      ctx.strokeStyle = css(STRIPE, 0.08);
      ctx.lineWidth = 0.08;
      ctx.setLineDash([0.8, 0.8]);
      ctx.beginPath();
      ctx.arc(this.turn.x, this.turn.y, R + 0.5, 0, TAU);
      ctx.stroke();
      ctx.setLineDash([]);
      const dir = Math.sign(lerpAngle(this.turn.pa, this.turn.a, 1) - this.turn.pa) || 1;
      ctx.globalCompositeOperation = 'lighter';
      for (let k = 0; k < 4; k++) {
        const a = this.turn.ang + (k * Math.PI) / 2;
        for (let j = 1; j <= 3; j++) {
          ctx.strokeStyle = css(STRIPE, 0.05 * (4 - j));
          ctx.lineWidth = 0.35;
          ctx.beginPath();
          ctx.arc(this.turn.x, this.turn.y, R * (0.45 + 0.17 * j), a - dir * 0.32, a - dir * 0.04, dir < 0);
          ctx.stroke();
        }
      }
      ctx.globalCompositeOperation = 'source-over';
    }
  }

  drawHazard(ctx, hz, t) {
    if (hz.bump) return this.drawBumperCap(ctx, hz.bump, t);
    // A turnstile piece: a raised rail, black and yellow on top.
    const r = this.turn.r;
    const d = BAR_H * ZL;
    const cap = (z) => {
      ctx.beginPath();
      const a = Math.atan2(hz.by - hz.ay, hz.bx - hz.ax);
      const nx = -Math.sin(a) * r;
      const ny = Math.cos(a) * r;
      ctx.moveTo(hz.ax + nx, hz.ay + ny - z);
      ctx.lineTo(hz.bx + nx, hz.by + ny - z);
      ctx.arc(hz.bx, hz.by - z, r, a + Math.PI / 2, a - Math.PI / 2, true);
      ctx.lineTo(hz.ax - nx, hz.ay - ny - z);
      ctx.arc(hz.ax, hz.ay - z, r, a - Math.PI / 2, a + Math.PI / 2, true);
      ctx.closePath();
    };
    ctx.fillStyle = 'rgba(0,0,0,0.3)';
    cap(-0.25);
    ctx.fill();
    for (let k = 0; k < 5; k++) {
      ctx.fillStyle = k < 4 ? '#1c1812' : '#2c2518';
      cap((d * k) / 5);
      ctx.fill();
    }
    ctx.save();
    cap(d);
    ctx.fillStyle = '#16130e';
    ctx.fill();
    ctx.clip();
    ctx.strokeStyle = css(STRIPE, 0.92);
    ctx.lineWidth = 0.32;
    ctx.beginPath();
    const len = Math.hypot(hz.bx - hz.ax, hz.by - hz.ay);
    const ux = (hz.bx - hz.ax) / len;
    const uy = (hz.by - hz.ay) / len;
    for (let s = -1; s < len + 1; s += 0.75) {
      const x0 = hz.ax + ux * s;
      const y0 = hz.ay + uy * s - d;
      ctx.moveTo(x0 - uy * r * 1.5 - ux * 0.5, y0 + ux * r * 1.5 - uy * 0.5);
      ctx.lineTo(x0 + uy * r * 1.5 + ux * 0.5, y0 - ux * r * 1.5 + uy * 0.5);
    }
    ctx.stroke();
    ctx.restore();
    ctx.globalCompositeOperation = 'lighter';
    ctx.strokeStyle = css(STRIPE, 0.35);
    ctx.lineWidth = 0.04;
    cap(d);
    ctx.stroke();
    if (hz.end) {
      // Warning lights on the tips.
      const x = hz.end > 0 ? hz.bx : hz.ax;
      const y = (hz.end > 0 ? hz.by : hz.ay) - d - 0.1;
      ctx.globalAlpha = 0.55 + 0.45 * Math.sin(t * 9);
      ctx.drawImage(glow([255, 90, 60]), x - 0.9, y - 0.9, 1.8, 1.8);
      ctx.globalAlpha = 1;
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  /** On top of a bumper's pillar: a glowing ring cap that flares when it fires. */
  drawBumperCap(ctx, b, t) {
    const z = 1.5 * ZL;
    const f = b.flash;
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = 0.35 + 0.65 * f;
    const gs = b.r * (2.2 + 1.8 * f);
    ctx.drawImage(glow(mix(BUMP, WHITE, f * 0.5)), b.x - gs, b.y - z - gs, gs * 2, gs * 2);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = css(mix(BUMP, WHITE, 0.3 + 0.5 * f), 0.8);
    ctx.lineWidth = 0.1 + 0.1 * f;
    ctx.beginPath();
    ctx.arc(b.x, b.y - z, b.r * (0.7 + 0.08 * Math.sin(t * 5 + b.x)), 0, TAU);
    ctx.stroke();
    // A floor ring around the base.
    ctx.strokeStyle = css(BUMP, 0.18 + 0.4 * f);
    ctx.lineWidth = 0.08;
    ctx.beginPath();
    ctx.arc(b.x, b.y, b.r + 0.45 + 0.4 * f, 0, TAU);
    ctx.stroke();
    ctx.globalCompositeOperation = 'source-over';
  }

  // ---------- vaults ----------

  /**
   * Vault slabs and floors (keyholes: the funnel through the rim, then a round room),
   * drawn over the platform and under the arena floor's edge.
   */
  drawVaults(ctx) {
    const dz = SLAB * ZL;
    for (const v of this.vaults) {
      const P = (rad, lat) => [v.ux * rad - v.uy * lat, v.uy * rad + v.ux * lat];
      const th = HEIST.ARENA_R + HEIST.FUNNEL;
      const hw = v.width / 2 + 0.9;
      const mw = v.mouth / 2 + 0.9;
      const neck = [P(27.5, -hw), P(th, -mw), P(th + 1.5, -mw), P(th + 1.5, mw), P(th, mw), P(27.5, hw)];
      const rr = v.room + 0.9;
      // Both pieces wind the same way, so one fill is their union.
      const shape = (oy) => {
        ctx.beginPath();
        for (const [x, y] of neck) ctx.lineTo(x, y + oy);
        ctx.closePath();
        ctx.moveTo(v.ix + rr, v.iy + oy);
        ctx.arc(v.ix, v.iy + oy, rr, 0, TAU);
      };
      // Extruded slab: the shape swept down (dark), then the top.
      ctx.fillStyle = '#0a0d14';
      for (let k = 12; k >= 1; k--) {
        shape((dz * k) / 12);
        ctx.fill();
      }
      ctx.fillStyle = '#121824';
      shape(0);
      ctx.fill();
      ctx.save();
      shape(0);
      ctx.clip();
      // Floor: the crew's light pooled in the room.
      const gl = ctx.createRadialGradient(v.ix, v.iy, 0, v.ix, v.iy, rr + 1);
      gl.addColorStop(0, css(v.rgb, 0.2 + 0.1 * v.pop));
      gl.addColorStop(1, css(v.rgb, 0.02));
      ctx.fillStyle = gl;
      ctx.fillRect(v.ix - 12, v.iy - 12, 24, 24);
      // Plate seams: rings round the room.
      ctx.strokeStyle = 'rgba(150,185,255,0.06)';
      ctx.lineWidth = 0.05;
      ctx.beginPath();
      for (const r of [1.6, 3.1]) {
        ctx.moveTo(v.ix + r, v.iy);
        ctx.arc(v.ix, v.iy, r, 0, TAU);
      }
      ctx.stroke();
      ctx.restore();
      // Hazard stripes across the throat.
      ctx.save();
      ctx.beginPath();
      const band = [P(th - 0.35, -v.mouth / 2), P(th + 0.35, -v.mouth / 2), P(th + 0.35, v.mouth / 2), P(th - 0.35, v.mouth / 2)];
      for (const [x, y] of band) ctx.lineTo(x, y);
      ctx.closePath();
      ctx.clip();
      ctx.strokeStyle = css(v.rgb, 0.55);
      ctx.lineWidth = 0.28;
      ctx.beginPath();
      for (let lat = -v.mouth / 2 - 1; lat < v.mouth / 2 + 1; lat += 0.7) {
        const [x0, y0] = P(th - 0.5, lat);
        const [x1, y1] = P(th + 0.5, lat + 0.6);
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
      }
      ctx.stroke();
      ctx.restore();
      // The crew's name painted on the floor, reading from the mouth.
      ctx.save();
      ctx.translate(v.ix, v.iy);
      ctx.rotate(v.a + Math.PI / 2);
      ctx.scale(0.03, 0.03);
      ctx.font = '900 34px ui-sans-serif, -apple-system, "Inter", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.letterSpacing = '6px';
      ctx.fillStyle = css(v.rgb, 0.22);
      ctx.fillText(crewName(v.crew), 0, 0);
      ctx.letterSpacing = '0px';
      ctx.restore();
    }
  }

  // ---------- loot ----------

  drawLoot(ctx, l, t) {
    if (l.value < 0) return this.drawHex(ctx, l, t);
    const heavy = l.value > 1;
    const jack = heavy && l.i === this.jackpot;
    const col = heavy ? (jack ? mix(GOLD, CORE, 0.25) : CORE) : GOLD;
    const home = l.vault >= 0 ? crewRgb(l.vault) : null;
    const pop = l.age < 0.4 ? clamp(l.age / 0.4, 0.05, 1) : 1;
    const speed = Math.hypot(l.vx, l.vy);
    // Shadow and floor glow (the vault's colour once it's banked).
    ctx.fillStyle = 'rgba(0,0,0,0.35)';
    ctx.beginPath();
    ctx.ellipse(l.x + 0.15, l.y + 0.25, l.r * 0.95 * pop, l.r * 0.95 * pop, 0, 0, TAU);
    ctx.fill();
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = (home ? 0.55 : 0.3) * pop;
    const gr = l.r * (home ? 3.2 : 2.4);
    ctx.drawImage(glow(home ?? col), l.x - gr, l.y - gr, gr * 2, gr * 2);
    ctx.globalAlpha = 1;
    if (home) {
      ctx.strokeStyle = css(home, 0.5 + 0.2 * Math.sin(t * 4 + l.i));
      ctx.lineWidth = 0.08;
      ctx.beginPath();
      ctx.ellipse(l.x, l.y, l.r + 0.35, l.r + 0.35, 0, 0, TAU);
      ctx.stroke();
    }
    ctx.globalCompositeOperation = 'source-over';
    if (heavy) {
      // The Core: a faceted orb with a slow orbiting ring.
      const z = 1.35 + 0.06 * Math.sin(t * 1.7);
      const s = 1.2 * pop;
      this.ring(ctx, l, z, s * 1.45, t, col, 'back');
      drawMesh(ctx, ORB, col, l.x, l.y, z, s, t * 0.4 + l.i);
      ctx.globalCompositeOperation = 'lighter';
      ctx.globalAlpha = 0.5 + 0.15 * Math.sin(t * 3);
      ctx.drawImage(glow(mix(col, WHITE, 0.5)), l.x - 1.1, l.y - z * ZL - 1.1, 2.2, 2.2);
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
      this.ring(ctx, l, z, s * 1.45, t, col, 'front');
    } else {
      const z = 0.55 + 0.1 * Math.sin(t * 2.6 + l.i * 1.7) + Math.min(0.3, speed * 0.03);
      drawMesh(ctx, CRYSTAL, col, l.x, l.y, z, 0.5 * pop, t * 1.3 + l.i);
    }
  }

  /** The Hex: a dark spiked shard in a red haze. Worth -3 to whoever's vault it ends up in. */
  drawHex(ctx, l, t) {
    const home = l.vault >= 0 ? crewRgb(l.vault) : null;
    const pop = l.age < 0.4 ? clamp(l.age / 0.4, 0.05, 1) : 1;
    const beat = 0.5 + 0.5 * Math.sin(t * 3.1 + l.i);
    ctx.fillStyle = 'rgba(0,0,0,0.4)';
    ctx.beginPath();
    ctx.ellipse(l.x + 0.15, l.y + 0.25, l.r * pop, l.r * pop, 0, 0, TAU);
    ctx.fill();
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = (0.35 + 0.25 * beat) * pop;
    const gr = l.r * (2.6 + 0.6 * beat);
    ctx.drawImage(glow(HEX), l.x - gr, l.y - gr, gr * 2, gr * 2);
    ctx.globalAlpha = 1;
    // A slow ring of warning ticks on the floor (in the owner's colour once it's in a vault).
    ctx.strokeStyle = css(home ?? HEX, 0.5);
    ctx.lineWidth = 0.07;
    ctx.setLineDash([0.25, 0.3]);
    ctx.lineDashOffset = t * 0.8;
    ctx.beginPath();
    ctx.ellipse(l.x, l.y, l.r + 0.45, l.r + 0.45, 0, 0, TAU);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalCompositeOperation = 'source-over';
    const z = 0.75 + 0.08 * Math.sin(t * 2.2 + l.i);
    drawMesh(ctx, SHARD, HEX_BODY, l.x, l.y, z, 0.62 * pop, t * 0.9 + l.i);
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = 0.5 + 0.3 * beat;
    ctx.drawImage(glow(HEX), l.x - 0.45, l.y - z * ZL - 0.45, 0.9, 0.9);
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = 'source-over';
  }

  ring(ctx, l, z, rr, t, col, pass) {
    // A tilted ring around the orb: draw its far half before the orb, near half after.
    const tilt = 0.35;
    const spin = t * 0.9 + l.i;
    ctx.save();
    ctx.globalCompositeOperation = 'lighter';
    ctx.strokeStyle = css(mix(col, WHITE, 0.35), pass === 'back' ? 0.35 : 0.75);
    ctx.lineWidth = 0.07;
    ctx.beginPath();
    const a0 = pass === 'back' ? Math.PI : 0;
    for (let k = 0; k <= 24; k++) {
      const a = a0 + (k / 24) * Math.PI;
      const px = Math.cos(a + spin) * rr;
      const py = Math.sin(a + spin) * rr * 0.35;
      const pz = Math.sin(a + spin) * rr * tilt;
      ctx.lineTo(l.x + px, l.y + py - (z + pz) * ZL);
    }
    ctx.stroke();
    ctx.restore();
  }

  // ---------- cars ----------

  /** The roof light: whatever it means is up to the crew. */
  drawBeacon(ctx, s, v, sig, t) {
    const a = Math.abs(sig);
    if (a < 0.08) return;
    const col = sig > 0 ? LIGHT_ON : LIGHT_NEG;
    // On the tip of the rig's whip antenna.
    const [mx, my, mz] = v.sprite.mast;
    const c = Math.cos(s.a);
    const sn = Math.sin(s.a);
    const x = s.x + v.lx + c * mx - sn * my;
    const y = s.y + v.ly + sn * mx + c * my - (mz + v.z + 0.04) * ZL;
    ctx.globalCompositeOperation = 'lighter';
    ctx.globalAlpha = 0.3 + 0.45 * a;
    const gs = 0.45 + 0.75 * a;
    ctx.drawImage(glow(col), x - gs, y - gs, gs * 2, gs * 2);
    ctx.globalAlpha = 1;
    ctx.fillStyle = css(mix(col, WHITE, 0.6), 0.95);
    ctx.beginPath();
    ctx.ellipse(x, y, 0.13, 0.11, 0, 0, TAU);
    ctx.fill();
    if (a > 0.6) {
      // A slow ping off the tip (a light that means something should be seen).
      const q = (t * 1.2) % 1;
      ctx.strokeStyle = css(col, 0.28 * (1 - q));
      ctx.lineWidth = 0.05;
      ctx.beginPath();
      ctx.ellipse(x, y, 0.2 + q * 0.9, (0.2 + q * 0.9) * 0.8, 0, 0, TAU);
      ctx.stroke();
    }
    ctx.globalCompositeOperation = 'source-over';
  }

  // ---------- HUD ----------

  drawHud(ctx, g, r, t, font) {
    const cx = r.cx;
    const left = Math.max(0, this.time - g.time);
    const mm = Math.floor(left / 60);
    const ss = Math.floor(left % 60).toString().padStart(2, '0');
    const best = Math.max(...this.vaults.map((v) => v.score));
    const leaders = this.vaults.filter((v) => v.score === best && best > 0).length;
    const cardW = 118;
    const gap = 10;
    const total = this.vaults.length * cardW + (this.vaults.length - 1) * gap;
    let x = cx - total / 2;
    const y = 16;
    ctx.textBaseline = 'middle';
    // Clock.
    const hurry = left < 10 && !g.over;
    ctx.textAlign = 'center';
    ctx.font = `800 24px ${font}`;
    ctx.fillStyle = hurry ? `rgba(255,${120 + 80 * Math.sin(t * 8)},110,1)` : '#e8edf7';
    ctx.fillText(`${mm}:${ss}`, cx, y + 12);
    ctx.font = `700 9px ${font}`;
    ctx.letterSpacing = '2px';
    ctx.fillStyle = 'rgba(200,210,230,0.55)';
    const mapName = MAPS[this.map]?.name ?? 'HEIST';
    const toJack = 30 - g.time;
    const sub = toJack > 0 && toJack <= 6 && !g.over ? `JACKPOT DROPS IN ${Math.ceil(toJack)}` : `${mapName} · MOST LOOT BANKED WINS`;
    if (sub.startsWith('JACKPOT')) ctx.fillStyle = css(GOLD, 0.7 + 0.3 * Math.sin(t * 10));
    ctx.fillText(sub, cx, y + 33);
    ctx.letterSpacing = '0px';
    // Title card for the map, while the match gets going.
    const card = g.time < 3.5 ? 1 : clamp(1 - (g.time - 3.5) / 0.8, 0, 1);
    if (card > 0 && MAPS[this.map]) {
      const m = MAPS[this.map];
      const ty = y + 122;
      ctx.globalAlpha = card;
      ctx.font = `900 30px ${font}`;
      ctx.letterSpacing = '8px';
      ctx.fillStyle = '#f3f6fc';
      ctx.fillText(m.name, cx + 4, ty);
      ctx.letterSpacing = '1px';
      ctx.font = `600 12px ${font}`;
      ctx.fillStyle = 'rgba(210,218,235,0.75)';
      ctx.fillText(`${m.hint} · the red Hex is worth −3 · a Jackpot Core drops at 0:30`, cx, ty + 26);
      ctx.letterSpacing = '0px';
      ctx.globalAlpha = 1;
    }
    const cy = y + 62;
    for (const v of this.vaults) {
      const lead = v.score === best && best > 0;
      r.glass(ctx, x, cy - 20, cardW, 40, 12);
      ctx.fillStyle = css(v.rgb, 0.9);
      ctx.beginPath();
      ctx.roundRect(x + 8, cy - 11, 5, 22, 3);
      ctx.fill();
      ctx.textAlign = 'left';
      ctx.font = `800 11px ${font}`;
      ctx.letterSpacing = '1.5px';
      const mine = g.player >= 0 && (g.curr[g.player * CAR_STRIDE + F.CREW] | 0) === v.crew;
      ctx.fillStyle = css(mix(v.rgb, WHITE, 0.35), 1);
      ctx.fillText(crewName(v.crew), x + 20, cy - 5);
      ctx.font = `700 8px ${font}`;
      ctx.fillStyle = 'rgba(200,210,230,0.5)';
      ctx.fillText(mine ? 'YOUR CREW' : lead ? (leaders > 1 ? 'TIED' : 'LEADING') : 'VAULT', x + 20, cy + 9);
      ctx.letterSpacing = '0px';
      ctx.textAlign = 'right';
      const sc = 1 + 0.45 * v.pop;
      ctx.save();
      ctx.translate(x + cardW - 12, cy + 1);
      ctx.scale(sc, sc);
      ctx.font = `900 22px ${font}`;
      ctx.fillStyle = lead ? '#ffffff' : 'rgba(232,237,247,0.75)';
      ctx.fillText(String(v.score | 0), 0, 0);
      ctx.restore();
      x += cardW + gap;
    }
  }
}
