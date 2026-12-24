// "What this car sees": draws one car's perception straight from its brain's
// input vector (World.features), so the overlay is exactly what the network gets:
//   - fog outside its sight (range SIGHT; obstacles cast shadows, which is how
//     cars hide from each other),
//   - its 8 depth rays (walls and obstacles, range 16),
//   - the up-to-4 rivals it tracks (red when that rival's ram points at it),
//   - the nearest pickup it can see, and the nearest point of an opening.
// Attention brains (NOVA, evolved HEIST crews) instead show what they weighed:
// a beam to every car, loot piece and vault they paid attention to in their last decision.

import { SENSE, ITEM } from './sim.js';
import { ITEM_COL, ITEM_NAME } from './props.js';
import { crewRgb, crewName, GOLD, CORE } from './heist.js';

const TAU = Math.PI * 2;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const css = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const DANGER = [255, 70, 92];
const COOL = [150, 220, 255];
const WHITE = [255, 255, 255];
const NOVA = [255, 63, 164];

const { N_SELF, N_RAYS, RAY_RANGE, K, PER_ENEMY, SIGHT } = SENSE;
const E0 = N_SELF + N_RAYS;
const P0 = E0 + K * PER_ENEMY;
const G0 = P0 + SENSE.N_PICKUP;

/** Distance along unit ray (ox,oy)+(dx,dy)t to a circle, entering from outside (Infinity if missed). */
function rayCircle(ox, oy, dx, dy, cx, cy, r) {
  const fx = ox - cx;
  const fy = oy - cy;
  const b = fx * dx + fy * dy;
  const c = fx * fx + fy * fy - r * r;
  if (c < 0) return 0;
  const disc = b * b - c;
  if (disc < 0) return Infinity;
  const t = -b - Math.sqrt(disc);
  return t >= 0 ? t : Infinity;
}

/** Distance along a ray to segment p-q (Infinity if missed). */
function raySeg(ox, oy, dx, dy, px, py, qx, qy) {
  const ex = qx - px;
  const ey = qy - py;
  const den = dx * ey - dy * ex;
  if (Math.abs(den) < 1e-9) return Infinity;
  const wx = px - ox;
  const wy = py - oy;
  const t = (wx * ey - wy * ex) / den;
  const s = (wx * dy - wy * dx) / den;
  return t >= 0 && s >= 0 && s <= 1 ? t : Infinity;
}

function rayCapsule(ox, oy, dx, dy, o) {
  let t = Math.min(rayCircle(ox, oy, dx, dy, o.ax, o.ay, o.r), rayCircle(ox, oy, dx, dy, o.bx, o.by, o.r));
  const lx = o.bx - o.ax;
  const ly = o.by - o.ay;
  const l = Math.hypot(lx, ly);
  if (l > 1e-4) {
    const nx = (-ly / l) * o.r;
    const ny = (lx / l) * o.r;
    t = Math.min(t, raySeg(ox, oy, dx, dy, o.ax + nx, o.ay + ny, o.bx + nx, o.by + ny));
    t = Math.min(t, raySeg(ox, oy, dx, dy, o.ax - nx, o.ay - ny, o.bx - nx, o.by - ny));
  }
  return t;
}

export class Vision {
  constructor() {
    this.on = localStorage.getItem('bump.vision') === '1';
    this.res = null;
  }

  toggle() {
    this.on = !this.on;
    localStorage.setItem('bump.vision', this.on ? '1' : '0');
    return this.on;
  }

  /** Which car to show: the followed car, else the player's own. */
  target(g, S) {
    if (g.follow >= 0 && S[g.follow]?.alive) return g.follow;
    if (g.player >= 0 && S[g.player]?.alive) return g.player;
    return -1;
  }

  /** Visibility polygon around (px, py): sight range, clipped by obstacles and the wall. */
  polygon(px, py, obst, arenaR) {
    const obs = obst.filter((o) => o.reach <= arenaR - 0.6 && Math.hypot((o.ax + o.bx) / 2 - px, (o.ay + o.by) / 2 - py) < SIGHT + 8);
    const angles = [];
    for (let k = 0; k < 360; k++) angles.push((k / 360) * TAU);
    for (const o of obs) {
      for (const [cx, cy] of [[o.ax, o.ay], [o.bx, o.by]]) {
        const dx = cx - px;
        const dy = cy - py;
        const d = Math.hypot(dx, dy);
        if (d <= o.r || d > SIGHT + o.r) continue;
        const base = Math.atan2(dy, dx);
        const w = Math.asin(o.r / d);
        for (const e of [-1e-3, 1e-3]) angles.push(base - w + e, base + w + e);
      }
    }
    for (let k = 0; k < angles.length; k++) angles[k] = ((angles[k] % TAU) + TAU) % TAU;
    angles.sort((a, b) => a - b);
    const pts = [];
    const Rw = arenaR + 0.6;
    for (const a of angles) {
      const dx = Math.cos(a);
      const dy = Math.sin(a);
      const b = px * dx + py * dy;
      const c = px * px + py * py - Rw * Rw;
      let t = Math.min(SIGHT, Math.max(0, -b + Math.sqrt(Math.max(0, b * b - c))));
      for (const o of obs) t = Math.min(t, rayCapsule(px, py, dx, dy, o));
      pts.push([px + dx * t, py + dy * t]);
    }
    return pts;
  }

  /** World-space pass (inside the tilted camera transform), after the cars. */
  draw(ctx, g, S, V, obst, t) {
    this.res = null;
    if (!this.on) return;
    const i = this.target(g, S);
    if (i < 0) return;
    const x = g.world.features?.(i);
    if (!x) return;
    const s = S[i];
    const v = V[i];
    const px = s.x;
    const py = s.y;
    const fx = Math.cos(s.a);
    const fy = Math.sin(s.a);
    // Car frame: forward f, and r = perp(f) as in the sim.
    const rx = -fy;
    const ry = fx;
    const rel = (uf, ur, d) => [px + (fx * uf + rx * ur) * d, py + (fy * uf + ry * ur) * d];
    const col = mix(v.rgb, WHITE, 0.35);

    // Fog of war.
    const poly = this.polygon(px, py, obst, g.arenaR);
    ctx.save();
    ctx.beginPath();
    ctx.rect(-400, -400, 800, 800);
    ctx.moveTo(poly[0][0], poly[0][1]);
    for (const [qx, qy] of poly) ctx.lineTo(qx, qy);
    ctx.closePath();
    ctx.fillStyle = 'rgba(2,4,10,0.58)';
    ctx.fill('evenodd');
    ctx.beginPath();
    for (const [qx, qy] of poly) ctx.lineTo(qx, qy);
    ctx.closePath();
    ctx.strokeStyle = css(col, 0.3);
    ctx.lineWidth = 0.06;
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.lineCap = 'round';
    // Depth rays: 1 = touching, 0 = clear for RAY_RANGE.
    for (let k = 0; k < N_RAYS; k++) {
      const a = (k / N_RAYS) * TAU;
      const dx = fx * Math.cos(a) + rx * Math.sin(a);
      const dy = fy * Math.cos(a) + ry * Math.sin(a);
      const near = clamp(x[N_SELF + k], 0, 1);
      const len = (1 - near) * RAY_RANGE;
      const c = mix(COOL, DANGER, near * near);
      const hit = near > 0.001;
      const gr = ctx.createLinearGradient(px, py, px + dx * len, py + dy * len);
      gr.addColorStop(0, css(c, 0.05));
      gr.addColorStop(1, css(c, hit ? 0.55 + 0.4 * near : 0));
      ctx.strokeStyle = gr;
      ctx.lineWidth = 0.07;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + dx * len, py + dy * len);
      ctx.stroke();
      if (hit) {
        ctx.strokeStyle = css(c, 0.9);
        ctx.lineWidth = 0.1;
        ctx.beginPath();
        ctx.moveTo(px + dx * len - dy * 0.45, py + dy * len + dx * 0.45);
        ctx.lineTo(px + dx * len + dy * 0.45, py + dy * len - dx * 0.45);
        ctx.stroke();
      }
    }

    const labels = [];
    const tracked = [];
    // NOVA (attention brain): it sees every rival, puck and pickup in sight and weighs
    // them; beams show where its attention went in its last decision.
    const hx = !!g.heist;
    const foc = g.meta?.[i]?.attn || g.meta?.[i]?.hx ? g.world.focus?.(i) : null;
    const lootBuf = hx ? g.world.loot() : null;
    const heavy = (id) => !!lootBuf && lootBuf[id * 8 + 5] > 1;
    let att = null;
    if (foc) {
      let sum = 0;
      const items = [];
      for (let k = 0; k < foc.length; k += 5) {
        items.push({ kind: foc[k], id: foc[k + 1], a: foc[k + 2], x: foc[k + 3], y: foc[k + 4] });
        sum += foc[k + 2];
      }
      items.sort((p, q) => p.a - q.a);
      ctx.setLineDash([]);
      for (const it of items) {
        if (it.kind === 0) tracked.push(it.id);
        if (it.a < 0.015) continue;
        const c = hx
          ? it.kind === 0 && S[it.id]
            ? mix(V[it.id].rgb, WHITE, 0.2)
            : it.kind === 1
              ? heavy(it.id) ? CORE : GOLD
              : crewRgb(it.id)
          : it.kind === 0 && S[it.id]
            ? mix(NOVA, V[it.id].rgb, 0.25)
            : NOVA;
        const gr = ctx.createLinearGradient(px, py, it.x, it.y);
        gr.addColorStop(0, css(c, 0.1));
        gr.addColorStop(1, css(c, 0.25 + 0.75 * Math.sqrt(it.a)));
        ctx.strokeStyle = gr;
        ctx.lineWidth = 0.05 + 0.55 * it.a;
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(it.x, it.y);
        ctx.stroke();
        ctx.strokeStyle = css(c, 0.3 + 0.7 * Math.sqrt(it.a));
        ctx.lineWidth = 0.06 + 0.3 * it.a;
        ctx.beginPath();
        const ring = it.kind === 0 ? 1.9 : hx ? (it.kind === 1 ? (heavy(it.id) ? 2.1 : 1.1) : 2.8) : 1.0;
        ctx.arc(it.x, it.y, ring + 0.12 * Math.sin(t * 6), 0, TAU);
        ctx.stroke();
        if (it.a >= 0.1) labels.push({ x: it.x + 2, y: it.y - 2, text: `${Math.round(it.a * 100)}%`, c: mix(c, WHITE, 0.35) });
      }
      const top = items[items.length - 1];
      const seen = (k) => items.filter((q) => q.kind === k).length;
      att = { top: top && top.a >= 0.05 ? top : null, none: Math.max(0, 1 - sum), cars: seen(0), loot: seen(1) };
    }

    // Rivals it tracks (nearest 4 it can see), matched back to the actual cars.
    ctx.setLineDash([0.5, 0.35]);
    ctx.lineDashOffset = -t * 2;
    for (let k = 0; k < (foc || hx ? 0 : K); k++) {
      const b = E0 + k * PER_ENEMY;
      if (x[b] < 0.5) continue;
      const [ex, ey] = rel(x[b + 2], x[b + 3], x[b + 1] * 20);
      let j = -1;
      let best = 9;
      for (let q = 0; q < g.n; q++) {
        if (q === i || !S[q].alive) continue;
        const d2 = (S[q].x - ex) ** 2 + (S[q].y - ey) ** 2;
        if (d2 < best) {
          best = d2;
          j = q;
        }
      }
      const tx = j >= 0 ? S[j].x : ex;
      const ty = j >= 0 ? S[j].y : ey;
      const threat = x[b + 8] > 0.75;
      const c = threat ? DANGER : j >= 0 ? mix(V[j].rgb, WHITE, 0.3) : WHITE;
      ctx.strokeStyle = css(c, 0.75);
      ctx.lineWidth = 0.08;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(tx, ty);
      ctx.stroke();
      // Corner brackets around it.
      ctx.save();
      ctx.setLineDash([]);
      ctx.lineWidth = 0.12;
      const h = 2.3;
      const l = 0.8;
      ctx.beginPath();
      for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        ctx.moveTo(tx + sx * h, ty + sy * h - sy * l);
        ctx.lineTo(tx + sx * h, ty + sy * h);
        ctx.lineTo(tx + sx * h - sx * l, ty + sy * h);
      }
      ctx.stroke();
      ctx.restore();
      labels.push({ x: tx + 2.3, y: ty - 2.3, text: `${k + 1}${threat ? ' · AIMING' : ''}`, c });
      tracked.push(j);
    }

    // Nearest visible pickup.
    let pickup = null;
    if (x[P0] > 0.5) {
      const kind = x[P0 + 4] > 0.5 ? ITEM.PUCK : x[P0 + 5] > 0.5 ? ITEM.SHIELD : ITEM.REPAIR;
      const dist = x[P0 + 1] * 20;
      const [qx, qy] = rel(x[P0 + 2], x[P0 + 3], dist);
      const c = ITEM_COL[kind] ?? WHITE;
      ctx.strokeStyle = css(c, 0.7);
      ctx.lineWidth = 0.07;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(qx, qy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(qx, qy, 1.1 + 0.15 * Math.sin(t * 5), 0, TAU);
      ctx.stroke();
      ctx.setLineDash([0.5, 0.35]);
      pickup = { kind, dist };
    }

    // Nearest point of an opening on the wall.
    let gap = null;
    if (x[G0] > 0.5 && x[G0 + 1] < 2.999) {
      const dist = x[G0 + 1] * 20;
      const [qx, qy] = rel(x[G0 + 2], x[G0 + 3], dist);
      ctx.strokeStyle = css(DANGER, 0.6);
      ctx.lineWidth = 0.07;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(qx, qy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineWidth = 0.12;
      ctx.beginPath();
      ctx.moveTo(qx - 0.6, qy - 0.6);
      ctx.lineTo(qx + 0.6, qy + 0.6);
      ctx.moveTo(qx + 0.6, qy - 0.6);
      ctx.lineTo(qx - 0.6, qy + 0.6);
      ctx.stroke();
      gap = { dist };
    }
    ctx.restore();
    this.res = { i, rivals: tracked.length, pickup, gap, labels, att, hx, heavy };
  }

  /** Screen-space pass: slot labels and the caption. */
  overlay(ctx, g, toScreen, name, glass, font, insetL = 0, insetR = 0) {
    if (!this.on) return;
    const full = ctx.canvas.width / (window.devicePixelRatio || 1);
    // Centre on the arena view (left of the evolution panel), below the kill feed when crowded.
    const cx = insetL + (full - insetL - insetR) / 2;
    ctx.save();
    ctx.textBaseline = 'middle';
    if (this.res) {
      ctx.font = `750 10px ${font}`;
      ctx.letterSpacing = '1px';
      ctx.textAlign = 'left';
      for (const l of this.res.labels) {
        const [sx, sy] = toScreen(l.x, l.y, 0);
        ctx.fillStyle = 'rgba(4,6,12,0.7)';
        const tw = ctx.measureText(l.text).width;
        ctx.beginPath();
        ctx.roundRect(sx - 3, sy - 8, tw + 8, 16, 5);
        ctx.fill();
        ctx.fillStyle = css(l.c, 0.95);
        ctx.fillText(l.text, sx + 1, sy + 0.5);
      }
    }
    const r = this.res;
    const focusText = (a) => {
      if (!a.top) return `attention on nothing (${Math.round(a.none * 100)}%)`;
      const what =
        a.top.kind === 0
          ? name(a.top.id)
          : r.hx
            ? a.top.kind === 1
              ? r.heavy(a.top.id) ? 'the Core' : 'a gem'
              : `the ${crewName(a.top.id)} vault`
            : a.top.kind === 1
              ? 'a puck'
              : 'a pickup';
      return `focus ${what} ${Math.round(a.top.a * 100)}%`;
    };
    const who = r ? (r.i === g.player ? 'you see' : `${name(r.i)} sees`) : '';
    const parts = r?.hx
      ? r.att
        ? [`${who} ${r.att.cars} car${r.att.cars === 1 ? '' : 's'} · ${r.att.loot} loot`, focusText(r.att)]
        : [r.i === g.player ? 'you' : `${name(r.i)} · scripted crew bot`]
      : r
      ? [
          `${r.i === g.player ? 'you see' : `${name(r.i)} sees`} ${r.rivals} rival${r.rivals === 1 ? '' : 's'}`,
          ...(r.att
            ? [focusText(r.att)]
            : [
                r.pickup ? `${ITEM_NAME[r.pickup.kind] ?? 'pickup'} ${Math.round(r.pickup.dist)}m` : 'no pickup in sight',
                r.gap ? `opening ${Math.round(r.gap.dist)}m` : 'no opening',
              ]),
        ]
      : [g.mode === 'play' ? 'vision: your car is out' : 'click a car to see what it sees'];
    const text = `VISION  ·  ${parts.join('  ·  ')}`;
    ctx.font = `700 11px ${font}`;
    ctx.letterSpacing = '1.5px';
    const tw = ctx.measureText(text).width;
    const bx = cx - tw / 2 - 16;
    // HEIST keeps its clock and crew cards at the top: sit below them.
    const by = g.heist ? 172 : 16;
    glass(ctx, bx, by, tw + 32, 30, 15);
    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(232,240,252,0.9)';
    ctx.fillText(text, cx, by + 15.5);
    ctx.letterSpacing = '0px';
    ctx.restore();
  }
}
