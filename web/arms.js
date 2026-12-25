// The cars' arms (jointed beams, sim/src/rig.rs) in the tilted view: a dark flank with a lit
// top, bolted on at bumper height. Scrap neutrals only; the one colour an arm can wear is a
// thin band, on a part that another crew invented.

import { ARM_STRIDE, CAR_STRIDE, CREWS, F } from './sim.js';

const Z0 = 0.2;
const Z1 = 0.56;
const INK = '#14110f';
const SIDE = ['#4b5058', '#1c1b1d', '#4a443c', '#8b9097'];
const TOP = ['#8d939c', '#38363a', '#7d756a', '#d9dde2'];
const lerp = (a, b, t) => a + (b - a) * t;

/** A crew's three cars from above, as the sim builds them: hull in crew paint, arms at rest. */
export function portrait(cv, sim, kit, color) {
  const world = sim.createHeist(1, 3, 3, false, 0);
  kit.forEach((parts, i) => world.setBody(i, parts));
  const cars = world.cars();
  const arms = Float32Array.from(world.arms());
  const dpr = devicePixelRatio || 1;
  const w = cv.clientWidth || 132;
  const h = cv.clientHeight || 44;
  cv.width = w * dpr;
  cv.height = h * dpr;
  const ctx = cv.getContext('2d');
  const k = Math.min((w / 3) / 7.4, h / 7.4);
  const view = new Arms(() => null);
  for (let i = 0; i < 3; i++) {
    const [x, y, a] = [cars[i * CAR_STRIDE + F.X], cars[i * CAR_STRIDE + F.Y], cars[i * CAR_STRIDE + F.A]];
    ctx.setTransform(k * dpr, 0, 0, k * dpr, ((i + 0.5) * w * dpr) / 3, (h * dpr) / 2);
    ctx.fillStyle = color;
    ctx.strokeStyle = INK;
    ctx.lineWidth = 0.14;
    ctx.beginPath();
    ctx.roundRect(-1.75, -0.95, 3.5, 1.9, [0.55, 0.85, 0.85, 0.55]);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = '#10161f';
    ctx.fillRect(0.3, -0.5, 0.4, 1);
    ctx.rotate(-a);
    ctx.translate(-x, -y);
    view.push(arms);
    for (const q of view.interp(1)) if (q.car === i) view.draw(ctx, q, null, 0);
  }
  world.free();
}

export class Arms {
  /** crewOfCar(i): the CREWS entry that car i drives for. */
  constructor(crewOfCar) {
    this.crewOfCar = crewOfCar;
    this.prev = new Float32Array(0);
    this.curr = new Float32Array(0);
    this.list = [];
  }

  /** After every sim tick. */
  push(buf) {
    this.prev = this.curr;
    this.curr = Float32Array.from(buf);
  }

  /** Beams for this frame, between the last two ticks. */
  interp(alpha) {
    const { prev: p, curr: c } = this;
    const same = p.length === c.length;
    this.list.length = 0;
    for (let o = 0; o < c.length; o += ARM_STRIDE) {
      // A car that was just rebuilt jumps; don't sweep its arms across the arena.
      const k = same && p[o] === c[o] && Math.abs(p[o + 1] - c[o + 1]) + Math.abs(p[o + 2] - c[o + 2]) < 3 ? alpha : 1;
      const q = k === 1 ? c : p;
      const x0 = lerp(q[o + 1], c[o + 1], k), y0 = lerp(q[o + 2], c[o + 2], k);
      const x1 = lerp(q[o + 3], c[o + 3], k), y1 = lerp(q[o + 4], c[o + 4], k);
      this.list.push({ car: c[o] | 0, x0, y0, x1, y1, len: Math.hypot(x1 - x0, y1 - y0), dir: Math.atan2(y1 - y0, x1 - x0), skin: c[o + 5] | 0, joint: c[o + 6] | 0, on: c[o + 7] > 0, from: c[o + 8] | 0, r: c[o + 9] });
    }
    return this.list;
  }

  sortables(order) {
    for (const arm of this.list) order.push({ y: (arm.y0 + arm.y1) / 2, arm });
  }

  shadows(ctx) {
    ctx.save();
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'rgba(0,0,0,0.3)';
    for (const q of this.list) {
      ctx.lineWidth = 2 * q.r + 0.06;
      ctx.beginPath();
      ctx.moveTo(q.x0 + 0.2, q.y0 + 0.24);
      ctx.lineTo(q.x1 + 0.2, q.y1 + 0.24);
      ctx.stroke();
    }
    ctx.restore();
  }

  /** v: the car's body state (its lean and hop), zl: height -> world y. */
  draw(ctx, q, v, zl) {
    const { len: L, r } = q;
    const at = (z) => {
      const f = Math.max(0, Math.min(1, (z - 0.3) / 0.9));
      ctx.translate(q.x0 + (v?.lx ?? 0) * f, q.y0 + (v?.ly ?? 0) * f - (z + (v?.z ?? 0)) * zl);
      ctx.rotate(q.dir);
    };
    const bar = (grow = 0) => {
      ctx.beginPath();
      ctx.roundRect(-r - grow, -r - grow, L + 2 * r + 2 * grow, 2 * (r + grow), r + grow);
    };
    // Flank: a few slices, the lowest inked.
    for (let k = 0; k < 5; k++) {
      ctx.save();
      at(lerp(Z0, Z1, k / 5));
      ctx.fillStyle = k === 0 ? INK : SIDE[q.skin];
      bar(k === 0 ? 0.05 : 0.015);
      ctx.fill();
      ctx.restore();
    }
    ctx.save();
    at(Z1);
    if (q.skin === 2) {
      // Barbs: teeth that let things slide in and not out.
      ctx.fillStyle = '#b9b2a4';
      ctx.strokeStyle = INK;
      ctx.lineWidth = 0.05;
      for (const s of [1, -1]) {
        ctx.beginPath();
        for (let t = 0.28; t < L - 0.02; t += 0.3) {
          ctx.moveTo(t + 0.27, s * 0.12);
          ctx.lineTo(t - 0.06, s * 0.36);
          ctx.lineTo(t, s * 0.12);
        }
        ctx.fill();
        ctx.stroke();
      }
    }
    bar();
    ctx.fillStyle = TOP[q.skin];
    ctx.fill();
    ctx.save();
    ctx.clip();
    if (q.skin === 1) {
      ctx.strokeStyle = '#59565c';
      ctx.lineWidth = 0.07;
      ctx.beginPath();
      for (let t = 0; t < L + 0.2; t += 0.2) {
        ctx.moveTo(t, -r);
        ctx.lineTo(t + 0.1, 0);
        ctx.lineTo(t, r);
      }
      ctx.stroke();
    } else if (q.skin === 3) {
      ctx.fillStyle = 'rgba(255,255,255,0.7)';
      ctx.fillRect(0, -r * 0.65, L, r * 0.4);
    } else if (q.skin === 0) {
      ctx.fillStyle = '#5c626b';
      for (let t = 0.3; t < L; t += 0.36) {
        ctx.beginPath();
        ctx.arc(t, 0, 0.05, 0, 7);
        ctx.fill();
      }
      ctx.fillStyle = 'rgba(255,255,255,0.2)';
      ctx.fillRect(-r, -r, L + 2 * r, 0.09);
    }
    if (q.from >= 0 && CREWS[q.from % CREWS.length] !== this.crewOfCar(q.car)) {
      ctx.fillStyle = CREWS[q.from % CREWS.length].color;
      ctx.fillRect(L * 0.4, -r, 0.4, 2 * r);
    }
    ctx.restore();
    ctx.strokeStyle = INK;
    ctx.lineWidth = 0.055;
    bar();
    ctx.stroke();
    // The joint: a welded plate, a motor's gear, or a sprung pin (lit while it is thrown).
    ctx.lineWidth = 0.05;
    if (q.joint === 0) {
      ctx.fillStyle = '#6b6258';
      ctx.fillRect(-0.17, -0.17, 0.34, 0.34);
      ctx.strokeRect(-0.17, -0.17, 0.34, 0.34);
    } else if (q.joint === 1) {
      ctx.fillStyle = '#c9cdd3';
      ctx.beginPath();
      for (let i = 0; i < 16; i++) {
        const k = i % 2 ? 0.2 : 0.28;
        const a = (i / 16) * 2 * Math.PI;
        ctx.lineTo(Math.cos(a) * k, Math.sin(a) * k);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = q.on ? '#fff6dc' : INK;
      ctx.beginPath();
      ctx.arc(0, 0, 0.09, 0, 7);
      ctx.fill();
    } else {
      ctx.fillStyle = '#efe9dc';
      ctx.beginPath();
      ctx.arc(0, 0, 0.24, 0, 7);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = q.on ? '#ffffff' : INK;
      ctx.beginPath();
      ctx.arc(0, 0, 0.1, 0, 7);
      ctx.fill();
    }
    ctx.restore();
  }
}
