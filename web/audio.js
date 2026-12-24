// Sound for BUMP, season 2. Everything is synthesized; there are no audio files.
//
// The arena is a dark, polished night stage, so the palette is weighty and tactile
// rather than chiptune: steel ram plates that clank and ring, rubbery body thuds,
// dense posts that "dunk", an energy-curtain perimeter that buzzes when you hit it,
// electric motors, and a big dark space around it all (a generated convolution reverb).
//
// One-shots are rendered once, in plain JS, into AudioBuffers (modal metal partials,
// filtered noise, granular crunch, crackle) and played back with a random variant,
// pitch and level per hit, so the runtime cost of a hit is a few buffer sources.
// Engines, the closing-wall hum, the stun puck's orb hum and the shield bubble are
// live oscillators. Everything ends in glue compressor -> limiter -> soft clip, so a
// pile-up of hits can't clip.

import { CAR_STRIDE, F, OBST_STRIDE, PICKUP_STRIDE, PUCK_STRIDE, TURBO_COST } from './sim.js';

const SR = 48000; // sample-bank rate; the browser resamples if the device differs
const TAU = Math.PI * 2;
const VOL = 0.6; // master level when not muted
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const fin = (v, d = 0) => (Number.isFinite(v) ? v : d);
const len = (sec) => Math.ceil(sec * SR);
const mono = (sec) => new Float32Array(len(sec));
/** Random pitch/level jitter around 1 so repeated hits never sound machine-gunned. */
const J = (k = 0.04) => 1 + (Math.random() * 2 - 1) * k;

// ---------- tiny offline DSP kit (used once, to render the sample bank) ----------

function rng(seed) {
  let s = seed | 0 || 0x2545f491;
  const r = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 2147483648 - 1; // [-1, 1)
  };
  r.u = () => (r() + 1) * 0.5; // [0, 1)
  return r;
}

function seedOf(name, v) {
  let h = 2166136261;
  for (let i = 0; i < name.length; i++) h = Math.imul(h ^ name.charCodeAt(i), 16777619);
  return (h ^ Math.imul(v + 1, 0x9e3779b1)) | 0;
}

/** Topology-preserving state-variable filter: lp / bp (unity peak) / hp, stable under sweeps. */
class SVF {
  constructor(fc = 1000, q = 0.707) {
    this.ic1 = this.ic2 = this.lp = this.bp = this.hp = 0;
    this.set(fc, q);
  }
  set(fc, q = this.q) {
    this.q = q;
    const g = Math.tan((Math.PI * clamp(fc, 10, SR * 0.45)) / SR);
    this.k = 1 / q;
    this.a1 = 1 / (1 + g * (g + this.k));
    this.a2 = g * this.a1;
    this.a3 = g * this.a2;
    return this;
  }
  run(v0) {
    const v3 = v0 - this.ic2;
    const v1 = this.a1 * this.ic1 + this.a2 * v3;
    const v2 = this.ic2 + this.a2 * this.ic1 + this.a3 * v3;
    this.ic1 = 2 * v1 - this.ic1;
    this.ic2 = 2 * v2 - this.ic2;
    this.lp = v2;
    this.bp = v1 * this.k;
    this.hp = v0 - this.k * v1 - v2;
    return v2;
  }
}

/** Band-limited (polyBLEP) sawtooth at phase ph in [0, 1) with per-sample increment dt. */
function saw(ph, dt) {
  let v = 2 * ph - 1;
  if (ph < dt) {
    const x = ph / dt;
    v -= x + x - x * x - 1;
  } else if (ph > 1 - dt) {
    const x = (ph - 1) / dt;
    v -= x * x + x + x + 1;
  }
  return v;
}

/** Pitched body thump: a sine falling from f0 toward f1, soft-clipped for weight. */
function thud(d, t0, f0, f1, ptau, tau, amp, drive = 1) {
  const i0 = len(t0);
  const n = Math.min(d.length - i0, len(tau * 8));
  const k = amp / Math.tanh(drive);
  let ph = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    ph += (f1 + (f0 - f1) * Math.exp(-t / ptau)) / SR;
    const env = Math.min(1, t / 0.0015) * Math.exp(-t / tau);
    d[i0 + i] += Math.tanh(drive * Math.sin(TAU * ph) * env) * k;
  }
}

/** A struck mode: an exponentially decaying sine (recursive oscillator, no sin() per sample). */
function mode(d, t0, f, amp, tau, phase = 0) {
  if (f <= 0 || f >= SR * 0.45) return;
  const w = (TAU * f) / SR;
  const c2 = 2 * Math.cos(w);
  let y1 = Math.sin(phase - w);
  let y2 = Math.sin(phase - 2 * w);
  const dec = Math.exp(-1 / (tau * SR));
  const i0 = len(t0);
  const n = Math.min(d.length - i0, len(tau * 9.2));
  let a = amp;
  for (let i = 0; i < n; i++) {
    const y = c2 * y1 - y2;
    y2 = y1;
    y1 = y;
    d[i0 + i] += y * a;
    a *= dec;
  }
}

/** Filtered noise with attack/decay and an optional exponential cutoff sweep fc -> fc1. */
function burst(d, r, o) {
  const { t0 = 0, dur, amp = 1, type = 'lp', fc, fc1 = fc, q = 0.707, atk = 0, tau = dur } = o;
  const f = new SVF(fc, q);
  const i0 = len(t0);
  const n = Math.min(d.length - i0, len(dur));
  const sweep = fc1 !== fc;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    if (sweep && (i & 31) === 0) f.set(fc * Math.pow(fc1 / fc, t / dur), q);
    f.run(r());
    const y = type === 'lp' ? f.lp : type === 'bp' ? f.bp : f.hp;
    const env = (atk > 0 ? Math.min(1, t / atk) : 1) * Math.exp(-t / tau) * Math.min(1, (dur - t) / 0.004);
    d[i0 + i] += y * env * amp;
  }
}

/** Sparse random clicks through a bandpass: sparks, fire, electric crackle (rate in clicks/s). */
function crackle(d, r, o) {
  const { t0 = 0, dur, rate, tau, amp = 1, fc = 3000, q = 1.5 } = o;
  const f = new SVF(fc, q);
  const i0 = len(t0);
  const n = Math.min(d.length - i0, len(dur));
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    f.run(r.u() < (rate * Math.exp(-t / tau)) / SR ? r() * 6 : 0);
    d[i0 + i] += f.bp * amp * Math.min(1, (dur - t) / 0.01);
  }
}

/** FM bell / blip note. */
function fm(d, t0, f, ratio, index, itau, tau, amp) {
  const i0 = len(t0);
  const n = Math.min(d.length - i0, len(tau * 8));
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const m = index * Math.exp(-t / itau) * Math.sin(TAU * f * ratio * t);
    d[i0 + i] += Math.sin(TAU * f * t + m) * amp * Math.min(1, t / 0.002) * Math.exp(-t / tau);
  }
}

/** A small electric servo: a buzzy saw gliding f0 -> f1 through a lowpass, swelling in and out. */
function servo(d, t0, dur, f0, f1, amp) {
  const lp = new SVF(1100, 1.4);
  const i0 = len(t0);
  const n = Math.min(d.length - i0, len(dur));
  let ph = 0;
  for (let i = 0; i < n; i++) {
    const u = i / n;
    const dt = (f0 + (f1 - f0) * u) / SR;
    ph += dt;
    ph -= Math.floor(ph);
    lp.run(saw(ph, dt));
    d[i0 + i] += lp.lp * amp * Math.pow(Math.sin(Math.PI * u), 0.6);
  }
}

/** Three detuned band-limited saws through a closing lowpass: a synth stab. */
function stab(d, t0, f, tau, amp, cut = 3800) {
  const det = [1, 1.0045, 0.9955];
  const ph = [0.1, 0.4, 0.7];
  const lp = new SVF(cut, 0.9);
  const i0 = len(t0);
  const n = Math.min(d.length - i0, len(tau * 7 + 0.05));
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    if ((i & 31) === 0) lp.set(700 + cut * Math.exp(-t / (tau * 1.2 + 0.05)), 0.9);
    let s = 0;
    for (let k = 0; k < 3; k++) {
      const dt = (f * det[k]) / SR;
      ph[k] += dt;
      if (ph[k] >= 1) ph[k] -= 1;
      s += saw(ph[k], dt);
    }
    lp.run(s / 3);
    d[i0 + i] += lp.lp * amp * Math.min(1, t / 0.006) * Math.exp(-t / tau);
  }
}

/** Normalize to a common peak, scrub non-finite samples, and fade the tail so nothing clicks. */
function finish(chans, peak = 0.9) {
  let m = 0;
  for (const c of chans) {
    for (let i = 0; i < c.length; i++) {
      const v = c[i];
      if (!Number.isFinite(v)) c[i] = 0;
      else if (v > m) m = v;
      else if (-v > m) m = -v;
    }
  }
  const k = m > 0 ? peak / m : 0;
  const fade = Math.min(len(0.012), chans[0].length);
  for (const c of chans) {
    for (let i = 0; i < c.length; i++) c[i] *= k;
    for (let i = 0; i < fade; i++) c[c.length - 1 - i] *= i / fade;
  }
}

// ---------- the sample bank: name -> [variants, generator(rng) -> Float32Array | [L, R]] ----------
// Ordered roughly by how soon a match needs them (the bank fills in the background).

const GEN = {
  beep: [1, (r) => {
    const d = mono(0.3);
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      const env = Math.min(1, t / 0.003) * Math.exp(-t / 0.075);
      d[i] = (Math.sin(TAU * 660 * t) + 0.22 * Math.sin(TAU * 1320 * t) + 0.08 * Math.sin(TAU * 1980 * t)) * env;
    }
    burst(d, r, { dur: 0.004, amp: 0.25, type: 'hp', fc: 3000, tau: 0.001 });
    return d;
  }],
  go: [1, (r) => {
    const d = mono(1.0);
    for (const [f, a] of [[880, 0.5], [1318.5, 0.32], [1760, 0.22], [440, 0.3]]) fm(d, 0, f, 1, 0.6, 0.05, 0.32, a);
    thud(d, 0, 110, 55, 0.04, 0.12, 0.5, 1.3);
    burst(d, r, { dur: 0.5, amp: 0.5, type: 'bp', fc: 900, fc1: 6000, q: 1.2, atk: 0.02, tau: 0.15 });
    return d;
  }],
  // Body weight of a hit: a falling sine, a dull noise thud, a tactile click.
  thump: [3, (r) => {
    const d = mono(0.5);
    thud(d, 0, 150 + 25 * r(), 45 + 5 * r(), 0.035, 0.13, 1, 1.8);
    burst(d, r, { dur: 0.07, amp: 1.2, type: 'lp', fc: 3200, fc1: 450, q: 0.8, tau: 0.022 });
    burst(d, r, { dur: 0.006, amp: 0.3, type: 'hp', fc: 2500, tau: 0.0015 });
    return d;
  }],
  // The steel ram plate: inharmonic plate modes, each with a slightly detuned twin for the
  // shimmer of real metal, two short high modes for the spikes, and a bright strike.
  clank: [4, (r) => {
    const d = mono(1.2);
    const f0 = 300 + 60 * r();
    const R = [1, 1.47, 1.93, 2.61, 3.12, 3.89, 4.53, 5.67, 6.84, 8.1];
    for (let k = 0; k < R.length; k++) {
      const f = f0 * R[k] * (1 + 0.025 * r());
      const a = Math.pow(0.8, k) * (0.75 + 0.25 * r());
      const tau = (0.75 / (1 + 0.55 * k)) * (1 + 0.2 * r());
      mode(d, 0, f, a, tau);
      mode(d, 0, f * 1.0021 + 0.7, a * 0.55, tau * 0.85);
    }
    mode(d, 0, 5200 + 500 * r(), 0.12, 0.05);
    mode(d, 0, 7400 + 600 * r(), 0.08, 0.03);
    burst(d, r, { dur: 0.016, amp: 2.5, type: 'bp', fc: 4200, q: 1.1, tau: 0.003 });
    burst(d, r, { dur: 0.005, amp: 0.8, type: 'hp', fc: 1500, tau: 0.001 });
    return d;
  }],
  // Bodywork giving way: a granular crumple of short resonant noise grains.
  crunch: [3, (r) => {
    const d = mono(0.4);
    const f = new SVF();
    for (let k = 0; k < 30; k++) {
      const t0 = r.u() ** 2 * 0.24;
      const n = len(0.002 + 0.014 * r.u());
      const i0 = len(t0);
      const amp = (1 - t0 / 0.26) * (0.4 + 0.6 * r.u());
      f.set(600 + 3800 * r.u(), 2 + 5 * r.u());
      for (let i = 0; i < n && i0 + i < d.length; i++) {
        f.run(r());
        d[i0 + i] += f.bp * Math.sin((Math.PI * i) / n) * amp;
      }
    }
    burst(d, r, { dur: 0.3, amp: 1.2, type: 'lp', fc: 1800, fc1: 300, q: 0.7, atk: 0.002, tau: 0.07 });
    return d;
  }],
  // Side / rear contact: rubber bumper and panels, no ring.
  soft: [3, (r) => {
    const d = mono(0.35);
    thud(d, 0, 108 + 12 * r(), 52, 0.05, 0.085, 1, 1.3);
    mode(d, 0.002, 165 + 18 * r(), 0.3, 0.05);
    burst(d, r, { dur: 0.09, amp: 2, type: 'lp', fc: 700, fc1: 260, q: 0.9, atk: 0.003, tau: 0.025 });
    return d;
  }],
  // The perimeter is an energy curtain: a bassy "bwum", a gated electric buzz, a falling FM shimmer.
  field: [2, (r) => {
    const d = mono(0.7);
    thud(d, 0, 92, 46, 0.04, 0.11, 0.55, 1.4);
    const bp = new SVF(2300, 1.6);
    const fz = 112 + 10 * r();
    let ph = 0, gate = 1, gs = 1, hold = 0, p1 = 0, p2 = 0;
    for (let i = 0; i < len(0.45); i++) {
      const t = i / SR;
      ph += fz / SR;
      ph -= Math.floor(ph);
      if (--hold <= 0) {
        gate = r.u() < 0.7 ? 1 : 0.1;
        hold = len(0.004 + 0.014 * r.u());
      }
      gs += (gate - gs) * 0.05;
      bp.run(saw(ph, fz / SR) * gs + 0.25 * r());
      p1 += (500 + 420 * Math.exp(-t / 0.05)) / SR;
      p2 += 57 / SR;
      const zhum = Math.sin(TAU * p1 + 2.2 * Math.exp(-t / 0.12) * Math.sin(TAU * p2));
      d[i] += Math.min(1, t / 0.002) * (bp.bp * 4 * Math.exp(-t / 0.09) + zhum * 0.4 * Math.exp(-t / 0.16));
    }
    burst(d, r, { dur: 0.06, amp: 0.3, type: 'hp', fc: 7000, tau: 0.012 });
    return d;
  }],
  // Capsule obstacle (dense composite on a steel core): a heavy, short "dunk", little ring.
  post: [3, (r) => {
    const d = mono(0.55);
    thud(d, 0, 125 + 15 * r(), 40, 0.03, 0.14, 1, 1.7);
    const f0 = 165 + 20 * r();
    for (const [k, a, tau] of [[1, 0.55, 0.16], [2.17, 0.38, 0.09], [3.62, 0.24, 0.06], [5.1, 0.15, 0.035], [7.3, 0.1, 0.025]]) {
      mode(d, 0, f0 * k * (1 + 0.02 * r()), a, tau);
    }
    burst(d, r, { dur: 0.014, amp: 1.2, type: 'lp', fc: 3800, tau: 0.003 });
    return d;
  }],
  turbo: [2, (r) => {
    const d = mono(0.85);
    let ph = 0;
    for (let i = 0; i < len(0.25); i++) {
      const t = i / SR;
      ph += (50 + 85 * (1 - Math.exp(-t / 0.05))) / SR;
      d[i] += Math.tanh(1.8 * Math.sin(TAU * ph)) * 0.6 * Math.min(1, t / 0.004) * Math.exp(-t / 0.09);
    }
    const bp = new SVF(500, 1.1);
    let p2 = 0;
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      if ((i & 31) === 0) bp.set(420 + 2700 * (1 - Math.exp(-t / 0.09)) * Math.exp(-t / 0.55), 1.1);
      bp.run(r());
      p2 += (720 + 950 * (1 - Math.exp(-t / 0.08))) / SR;
      d[i] += bp.bp * 1.6 * Math.min(1, t / 0.012) * Math.exp(-t / 0.26);
      d[i] += Math.sin(TAU * p2) * 0.07 * Math.min(1, t / 0.02) * Math.exp(-t / 0.22);
    }
    crackle(d, r, { t0: 0.03, dur: 0.35, rate: 40, tau: 0.15, amp: 0.5, fc: 1400, q: 2 });
    return d;
  }],
  // Stun puck leaving the car: an FM sweep that starts buzzy and ends as a clean orb tone.
  zip: [2, (r) => {
    const d = mono(0.45);
    let pc = 0, pm = 0;
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      const fc = 360 + 1900 * (1 - Math.exp(-t / 0.06));
      pc += fc / SR;
      pm += (fc * 0.5) / SR;
      const I = 2.6 * Math.exp(-t / 0.07) + 0.25;
      d[i] += Math.sin(TAU * pc + I * Math.sin(TAU * pm)) * 0.6 * Math.min(1, t / 0.004) * Math.exp(-t / 0.11);
      d[i] += Math.sin(TAU * 1650 * t) * 0.06 * (0.5 + 0.5 * Math.sin(TAU * 31 * t)) * Math.min(1, t / 0.05) * Math.exp(-t / 0.16);
    }
    burst(d, r, { dur: 0.2, amp: 0.8, type: 'bp', fc: 1200, fc1: 6500, q: 2, atk: 0.005, tau: 0.06 });
    return d;
  }],
  // Puck hits a car: a crack, a falling "tsew", then a stuttering arc buzz and sparks.
  zap: [2, (r) => {
    const d = mono(1.3);
    burst(d, r, { dur: 0.012, amp: 0.35, type: 'hp', fc: 1200, tau: 0.003 });
    let p = 0;
    for (let i = 0; i < len(0.12); i++) {
      const t = i / SR;
      p += (700 + 2200 * Math.exp(-t / 0.025)) / SR;
      d[i] += Math.sin(TAU * p) * 0.25 * Math.exp(-t / 0.04);
    }
    const bp = new SVF(1900, 0.9);
    let a1 = 0, a2 = 0, gate = 1, gs = 1, hold = 0;
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      a1 += 97 / SR;
      a1 -= Math.floor(a1);
      a2 += 146.5 / SR;
      a2 -= Math.floor(a2);
      if (--hold <= 0) {
        gate = r.u() < 0.35 + 0.5 * Math.exp(-t / 0.3) ? 1 : 0;
        hold = len(0.006 + 0.03 * r.u());
      }
      gs += (gate - gs) * 0.02;
      const s = saw(a1, 97 / SR) + 0.7 * saw(a2, 146.5 / SR);
      bp.run(s);
      d[i] += (bp.bp * 1.6 + s * 0.2) * gs * Math.min(1, t / 0.004) * Math.exp(-t / 0.42);
    }
    crackle(d, r, { dur: 1.25, rate: 180, tau: 0.35, amp: 0.45, fc: 4200, q: 1.2 });
    return d;
  }],
  pickPuck: [1, (r) => {
    const d = mono(0.4);
    fm(d, 0, 1318.5, 2, 1.4, 0.04, 0.09, 0.5);
    fm(d, 0.065, 1975.5, 2, 1.4, 0.04, 0.12, 0.5);
    const lp = new SVF(1400, 1);
    let ph = 0;
    for (let i = 0; i < len(0.25); i++) {
      const t = i / SR;
      ph += 165 / SR;
      ph -= Math.floor(ph);
      lp.run(saw(ph, 165 / SR));
      d[i] += lp.lp * 0.3 * Math.min(1, t / 0.003) * Math.exp(-t / 0.06);
    }
    return d;
  }],
  pickShield: [1, (r) => {
    const d = mono(0.7);
    for (const [t0, f] of [[0, 1046.5], [0.05, 1568]]) {
      for (const [k, a, tau] of [[1, 0.5, 0.32], [2.76, 0.18, 0.15], [5.4, 0.08, 0.06]]) {
        mode(d, t0, f * k, a, tau);
        mode(d, t0, f * k + 2.5, a * 0.5, tau);
      }
    }
    burst(d, r, { dur: 0.2, amp: 0.15, type: 'hp', fc: 6000, atk: 0.01, tau: 0.06 });
    return d;
  }],
  // Repair kit: a wrench ratchet, then a warm rising fifth.
  pickRepair: [1, (r) => {
    const d = mono(0.7);
    for (const t0 of [0, 0.042, 0.084]) {
      mode(d, t0, 2300, 0.35, 0.01);
      mode(d, t0, 3450, 0.22, 0.007);
      burst(d, r, { t0, dur: 0.005, amp: 0.4, type: 'hp', fc: 2000, tau: 0.0012 });
    }
    for (const [t0, f] of [[0.11, 523.25], [0.18, 783.99]]) {
      const i0 = len(t0);
      for (let i = 0; i < d.length - i0; i++) {
        const t = i / SR;
        const p = TAU * f * t;
        d[i0 + i] += (Math.sin(p) + 0.25 * Math.sin(2 * p) + 0.1 * Math.sin(3 * p)) * 0.4 * Math.min(1, t / 0.008) * Math.exp(-t / 0.2);
      }
    }
    return d;
  }],
  // A pickup materializing on the floor.
  spawn: [1, (r) => {
    const d = mono(0.5);
    let pc = 0;
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      pc += (650 + 650 * (1 - Math.exp(-t / 0.08))) / SR;
      d[i] += Math.sin(TAU * pc + 0.6 * Math.sin(TAU * pc * 3.5)) * 0.5 * Math.min(1, t / 0.05) * Math.exp(-t / 0.14);
    }
    burst(d, r, { dur: 0.3, amp: 0.25, type: 'hp', fc: 5000, atk: 0.06, tau: 0.08 });
    return d;
  }],
  // Shield up: an inflating low "whomp" under a glassy shimmer that rises an octave.
  shieldUp: [1, (r) => {
    const d = mono(1.1);
    thud(d, 0, 70, 150, 0.08, 0.17, 0.55, 1.2);
    const R = [1, 2, 2.76, 3.98, 5.4];
    const A = [1, 0.5, 0.4, 0.25, 0.16];
    const ph = new Float64Array(5);
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      const base = 520 * (2 - Math.exp(-t / 0.12));
      const env = Math.min(1, t / 0.04) * Math.exp(-t / 0.33);
      const trem = 1 - 0.4 * (0.5 + 0.5 * Math.sin(TAU * 17 * t)) * Math.exp(-t / 0.45);
      let s = 0;
      for (let k = 0; k < 5; k++) {
        ph[k] += (base * R[k]) / SR;
        s += Math.sin(TAU * ph[k]) * A[k];
      }
      d[i] += s * 0.22 * env * trem;
    }
    burst(d, r, { dur: 0.5, amp: 0.25, type: 'hp', fc: 5000, atk: 0.08, tau: 0.15 });
    return d;
  }],
  // Shield takes a hit: struck glass partials, a falling ring-modulated energy sweep, a soft
  // absorbed "thoom" and a bright "tsing".
  shieldBlock: [2, (r) => {
    const d = mono(1.0);
    const f0 = 1180 + 120 * r();
    for (const [k, a, tau] of [[1, 1, 0.55], [2.32, 0.6, 0.32], [4.25, 0.4, 0.18], [6.63, 0.25, 0.1], [9.38, 0.12, 0.06]]) {
      mode(d, 0, f0 * k, a * 0.5, tau);
      mode(d, 0, f0 * k + 3.1, a * 0.3, tau * 0.9);
    }
    let p = 0;
    for (let i = 0; i < len(0.3); i++) {
      const t = i / SR;
      p += (240 + 1300 * Math.exp(-t / 0.045)) / SR;
      d[i] += Math.sin(TAU * p) * (0.6 + 0.4 * Math.sin(TAU * 43 * t)) * 0.45 * Math.exp(-t / 0.11);
    }
    thud(d, 0, 140, 72, 0.04, 0.1, 0.45, 1.2);
    burst(d, r, { dur: 0.04, amp: 0.5, type: 'hp', fc: 7500, tau: 0.01 });
    return d;
  }],
  // The bubble running out: a glassy shimmer that sags and pops.
  shieldDown: [1, (r) => {
    const d = mono(0.6);
    let p0 = 0, p1 = 0, p2 = 0;
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      const base = 1040 * (0.5 + 0.5 * Math.exp(-t / 0.12));
      p0 += base / SR;
      p1 += (base * 2.76) / SR;
      p2 += (base * 5.4) / SR;
      const env = Math.min(1, t / 0.01) * Math.exp(-t / 0.16) * (1 - 0.5 * (0.5 + 0.5 * Math.sin(TAU * 23 * t)));
      d[i] = (Math.sin(TAU * p0) + 0.4 * Math.sin(TAU * p1) + 0.2 * Math.sin(TAU * p2)) * 0.3 * env;
    }
    burst(d, r, { dur: 0.03, amp: 0.6, type: 'bp', fc: 3000, q: 1.5, tau: 0.008 });
    return d;
  }],
  // KO: fireball body, burning crackle, a crack on top and a saturated sub boom underneath.
  boom: [2, (r) => {
    const sub = mono(1.9);
    thud(sub, 0, 85, 30, 0.12, 0.42, 0.9, 2.2);
    return [0, 1].map(() => {
      const d = sub.slice();
      burst(d, r, { dur: 1.8, amp: 1.6, type: 'lp', fc: 5500, fc1: 140, q: 0.6, atk: 0.002, tau: 0.38 });
      crackle(d, r, { dur: 1.7, rate: 240, tau: 0.5, amp: 0.6, fc: 2600, q: 1.4 });
      burst(d, r, { dur: 0.012, amp: 0.5, type: 'hp', fc: 800, tau: 0.0025 });
      return d;
    });
  }],
  // The floor hatch under a wreck: latch clacks, servo, pneumatic hiss ...
  hatchOpen: [1, (r) => {
    const d = mono(0.7);
    for (const [t0, f, a] of [[0, 1900, 1], [0.055, 1300, 0.8]]) {
      mode(d, t0, f, 0.45 * a, 0.018);
      mode(d, t0, f * 1.47, 0.3 * a, 0.012);
      mode(d, t0, f * 2.3, 0.18 * a, 0.008);
      burst(d, r, { t0, dur: 0.006, amp: 0.55 * a, type: 'hp', fc: 1500, tau: 0.0015 });
    }
    servo(d, 0.04, 0.46, 150, 270, 0.25);
    burst(d, r, { t0: 0.03, dur: 0.55, amp: 0.4, type: 'hp', fc: 3500, atk: 0.01, tau: 0.16 });
    return d;
  }],
  // ... a geared lift lowering it ...
  sinkRumble: [1, (r) => {
    const d = mono(1.1);
    const lp = new SVF(240, 1.2);
    const nz = new SVF(320, 0.7);
    let p1 = 0, p2 = 0;
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      p1 += 47 / SR;
      p1 -= Math.floor(p1);
      p2 += 48.6 / SR;
      p2 -= Math.floor(p2);
      lp.run((saw(p1, 47 / SR) + saw(p2, 48.6 / SR)) * (0.65 + 0.35 * Math.sin(TAU * 15 * t)));
      nz.run(r());
      d[i] = (lp.lp * 0.6 + nz.lp * 2.5) * Math.min(1, t / 0.12) * Math.min(1, (1.1 - t) / 0.35);
    }
    return d;
  }],
  // ... and the hatch shutting.
  hatchClose: [1, (r) => {
    const d = mono(0.55);
    servo(d, 0, 0.22, 260, 150, 0.25);
    thud(d, 0.2, 130, 50, 0.025, 0.08, 0.9, 1.5);
    mode(d, 0.2, 620, 0.3, 0.04);
    mode(d, 0.2, 1540, 0.18, 0.025);
    burst(d, r, { t0: 0.2, dur: 0.006, amp: 0.55, type: 'hp', fc: 1200, tau: 0.0015 });
    return d;
  }],
  // Off the edge: a short scrape on the lip, then a falling whoosh, a low descending tone and a
  // sub drop. Played through a closing filter into more and more reverb (see fall()).
  fall: [1, (r) => {
    const scr = mono(0.45);
    const b1 = new SVF(1350, 14), b2 = new SVF(2450, 16), b3 = new SVF(3900, 18);
    let grit = 0;
    for (let i = 0; i < scr.length; i++) {
      const t = i / SR;
      grit += (r.u() - grit) * 0.02;
      const x = r() * (0.3 + grit * 1.4);
      b1.run(x);
      b2.run(x);
      b3.run(x);
      scr[i] = (4 * (b1.bp + 0.8 * b2.bp + 0.6 * b3.bp) + 0.2 * x) * Math.min(1, t / 0.008) * Math.exp(-t / 0.12);
    }
    thud(scr, 0.015, 120, 48, 0.03, 0.09, 0.5, 1.4);
    return [0, 1].map((c) => {
      const d = mono(2.8);
      const bp = new SVF(2000, 1.4);
      let p1 = 0, p2 = 0, p3 = 0;
      for (let i = 0; i < d.length; i++) {
        const t = i / SR;
        if ((i & 31) === 0) bp.set(170 + 2100 * Math.exp(-t / 0.6), 1.4);
        bp.run(r());
        const whoosh = bp.bp * 1.4 * Math.min(1, t / 0.18) * Math.exp(-Math.max(0, t - 0.2) / 0.75);
        const ft = 60 + 460 * Math.exp(-t / 0.75);
        p1 += (ft * (1 + 0.004 * Math.sin(TAU * 5.3 * t))) / SR;
        p2 += (ft * 1.0075) / SR;
        const tone = (Math.sin(TAU * p1) + Math.sin(TAU * p2)) * 0.07 * Math.min(1, t / 0.1) * Math.exp(-t / 0.9);
        p3 += (28 + 70 * Math.exp(-t / 0.9)) / SR;
        const sub = Math.sin(TAU * p3) * 0.45 * Math.min(1, t / 0.15) * Math.exp(-t / 1.1);
        d[i] = whoosh + tone + sub + (i < scr.length ? scr[i] * (c ? 0.85 : 1) : 0);
      }
      return d;
    });
  }],
  // Blast: a saturated sub whoomp (so laptop speakers still get it), a punch, then an air rush
  // that peaks a touch later on one side than the other, and a long low rumble.
  blast: [1, (r) => {
    const core = mono(2.6);
    thud(core, 0, 88, 26, 0.11, 0.6, 1, 2.4);
    burst(core, r, { dur: 0.6, amp: 1.6, type: 'lp', fc: 1700, fc1: 110, q: 0.7, atk: 0.002, tau: 0.17 });
    return [0, 1].map((c) => {
      const d = core.slice();
      const bp = new SVF(800, 0.9);
      const lp = new SVF(160, 0.7);
      const tp = 0.085 + 0.02 * c;
      for (let i = 0; i < d.length; i++) {
        const t = i / SR;
        if ((i & 31) === 0) bp.set(550 + 3000 * (t / tp) * Math.exp(1 - t / tp), 0.9);
        bp.run(r());
        lp.run(r());
        d[i] += bp.bp * 1.6 * Math.min(1, t / 0.02) * Math.exp(-t / 0.45);
        d[i] += lp.lp * 2.2 * Math.min(1, t / 0.06) * Math.exp(-t / 0.9);
      }
      burst(d, r, { dur: 1.2, amp: 0.12, type: 'hp', fc: 6000, atk: 0.03, tau: 0.35 });
      return d;
    });
  }],
  // A post sinking into the floor as the closing wall reaches it: hiss, hydraulic groan, seat.
  sink: [1, (r) => {
    const d = mono(1.4);
    burst(d, r, { dur: 0.5, amp: 0.35, type: 'hp', fc: 2500, atk: 0.01, tau: 0.15 });
    const lp = new SVF(300, 1.5);
    let ph = 0;
    for (let i = 0; i < len(1.1); i++) {
      const t = i / SR;
      const dt = (40 + 24 * Math.exp(-t / 0.5)) / SR;
      ph += dt;
      ph -= Math.floor(ph);
      lp.run(saw(ph, dt) * (0.7 + 0.3 * Math.sin(TAU * 11 * t)));
      d[i] += lp.lp * 0.7 * Math.min(1, t / 0.08) * Math.min(1, (1.1 - t) / 0.25);
    }
    thud(d, 1.0, 100, 38, 0.03, 0.12, 0.8, 1.6);
    mode(d, 1.0, 480, 0.2, 0.05);
    return d;
  }],
  // The wall starts closing: a clunk and two falling synth pulses over a low swell.
  alarm: [1, (r) => {
    const d = mono(1.7);
    thud(d, 0, 95, 40, 0.03, 0.12, 0.5, 1.5);
    for (const [t0, f] of [[0, 220], [0.3, 165]]) {
      const lp = new SVF(2500, 3.5);
      const ph = [0, 0.33, 0.66];
      const det = [1, 1.006, 0.994];
      for (let i = len(t0); i < len(t0 + 0.32); i++) {
        const t = i / SR - t0;
        if ((i & 31) === 0) lp.set(450 + 2400 * Math.exp(-t / 0.09), 3.5);
        let s = 0;
        for (let k = 0; k < 3; k++) {
          const dt = (f * det[k]) / SR;
          ph[k] += dt;
          ph[k] -= Math.floor(ph[k]);
          s += saw(ph[k], dt);
        }
        lp.run(s / 3);
        d[i] += lp.lp * 0.55 * Math.min(1, t / 0.008) * (t < 0.2 ? 1 : Math.exp(-(t - 0.2) / 0.035));
      }
    }
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      d[i] += Math.sin(TAU * 55 * t) * 0.3 * Math.min(1, t / 0.2) * Math.exp(-t / 0.6);
    }
    return d;
  }],
  win: [1, (r) => {
    const d = mono(2.4);
    [[0, 440], [0.085, 554.37], [0.17, 659.26], [0.255, 880]].forEach(([t0, f], k) => stab(d, t0, f, k === 3 ? 0.9 : 0.22, 0.3));
    mode(d, 0.255, 1760, 0.16, 0.7);
    mode(d, 0.255, 1760 * 2.76, 0.05, 0.25);
    mode(d, 0.3, 2637, 0.09, 0.5);
    thud(d, 0.255, 100, 45, 0.05, 0.25, 0.45, 1.5);
    return d;
  }],
  // Power-down: a saw sagging in pitch as its filter closes, over a low minor dyad.
  lose: [1, (r) => {
    const d = mono(2.2);
    const lp = new SVF(1600, 1.8);
    let ph = 0;
    for (let i = 0; i < d.length; i++) {
      const t = i / SR;
      const dt = (45 + 175 * Math.exp(-t / 0.55)) / SR;
      ph += dt;
      if (ph >= 1) ph -= 1;
      if ((i & 31) === 0) lp.set(180 + 1500 * Math.exp(-t / 0.45), 1.8);
      lp.run(saw(ph, dt));
      d[i] += lp.lp * 0.6 * Math.min(1, t / 0.01) * Math.exp(-t / 0.8);
    }
    for (const [f, a] of [[220, 0.22], [261.63, 0.18]]) {
      let p = 0;
      for (let i = 0; i < d.length; i++) {
        const t = i / SR;
        p += (f * (1 - 0.03 * (1 - Math.exp(-t / 0.6)))) / SR;
        d[i] += (Math.sin(TAU * p) + 0.3 * Math.sin(2 * TAU * p)) * a * Math.min(1, t / 0.03) * Math.exp(-t / 0.9);
      }
    }
    thud(d, 0, 90, 35, 0.06, 0.3, 0.55, 1.8);
    return d;
  }],
  score: [1, (r) => {
    const d = mono(0.6);
    fm(d, 0, 1318.5, 2, 1.2, 0.03, 0.1, 0.4);
    fm(d, 0.07, 1760, 2, 1.2, 0.03, 0.22, 0.45);
    mode(d, 0.07, 3520, 0.08, 0.15);
    return d;
  }],
  charged: [1, (r) => {
    const d = mono(0.25);
    mode(d, 0, 1760, 0.5, 0.045);
    mode(d, 0.035, 2637, 0.4, 0.06);
    return d;
  }],
  // A stun puck dying against a wall or post.
  fizzle: [2, (r) => {
    const d = mono(0.3);
    crackle(d, r, { dur: 0.22, rate: 300, tau: 0.06, amp: 0.7, fc: 3500, q: 1.2 });
    let p = 0;
    for (let i = 0; i < len(0.12); i++) {
      const t = i / SR;
      p += (300 + 600 * Math.exp(-t / 0.03)) / SR;
      d[i] += Math.sin(TAU * p) * 0.3 * Math.exp(-t / 0.05);
    }
    burst(d, r, { dur: 0.08, amp: 0.3, type: 'hp', fc: 2500, tau: 0.03 });
    return d;
  }],
};

// KO wreck timeline, in effects-clock seconds after the KO (matches render.js's wreck:
// launched at 8.5 u/s against 30 u/s² gravity, one bounce, then the hatch: open 0-0.3 s,
// sink 0.35-1.25 s, close 1.3-1.6 s after it settles).
const WRECK = { land: 0.55, bounce: 0.76, open: 0.78, sink: 1.12, close: 2.07 };
// A car that fell out drops out of sight in ~0.7 s; the far-below impact comes later.
const FALL_IMPACT = 1.9;

export class Sfx {
  constructor() {
    this.ctx = null;
    this.muted = false;
    this.lastAt = {};
    this.bank = {};
    this.voices = 0;
    this.pending = [];
    this.fxNow = 0;
    this.clockOn = false;
    this.g = null;
    this.st = null;
    this.lvl = -1;
    this.stunned = 0;
    this.warned = false;
  }

  unlock() {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') this.ctx.resume();
      return;
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    this.init(new AC());
    // Don't leave engines droning in a background tab.
    document.addEventListener('visibilitychange', () => {
      if (!this.ctx) return;
      if (document.hidden) {
        if (this.ctx.state === 'running') {
          this.ctx.suspend();
          this.autoSuspended = true;
        }
      } else if (this.autoSuspended) {
        this.autoSuspended = false;
        this.ctx.resume();
      }
    });
    this.prefetch();
  }

  /** Build the graph on a context (an OfflineAudioContext works too). */
  init(ctx) {
    this.ctx = ctx;
    // Master: mute gain -> glue compressor -> makeup -> limiter -> soft clip.
    this.master = this.gain(this.muted ? 0 : VOL);
    const glue = ctx.createDynamicsCompressor();
    glue.threshold.value = -14;
    glue.knee.value = 8;
    glue.ratio.value = 2.5;
    glue.attack.value = 0.006;
    glue.release.value = 0.18;
    const lim = ctx.createDynamicsCompressor();
    lim.threshold.value = -3;
    lim.knee.value = 0;
    lim.ratio.value = 20;
    lim.attack.value = 0.0015;
    lim.release.value = 0.1;
    const clip = ctx.createWaveShaper();
    const curve = new Float32Array(2049);
    for (let i = 0; i < curve.length; i++) {
      const x = (i / (curve.length - 1)) * 2 - 1;
      const a = Math.abs(x);
      curve[i] = Math.sign(x) * (a < 0.7 ? a : 0.7 + 0.3 * Math.tanh((a - 0.7) / 0.3));
    }
    clip.curve = curve;
    clip.oversample = '2x';
    this.master.connect(glue).connect(this.gain(1.5)).connect(lim).connect(clip).connect(ctx.destination);
    this.output = clip;

    this.mix = this.gain(1);
    this.mix.connect(this.master);
    this.sfxBus = this.gain(1); // one-shot hits (quieter when fast-forwarding)
    this.sfxBus.connect(this.mix);
    this.ui = this.gain(1); // countdown, stingers
    this.ui.connect(this.mix);
    this.bed = this.gain(1); // engines and hums: ducked under big hits
    this.bedLvl = this.gain(1);
    this.bed.connect(this.bedLvl).connect(this.mix);

    // A big dark space: short pre-delay, a few early reflections, a tail whose highs die first.
    this.verbIn = this.gain(1);
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 220;
    const conv = ctx.createConvolver();
    conv.buffer = this.impulse();
    this.verbIn.connect(hp).connect(conv).connect(this.gain(0.9)).connect(this.mix);

    const n = ctx.sampleRate * 2;
    this.noise = ctx.createBuffer(1, n, ctx.sampleRate);
    const d = this.noise.getChannelData(0);
    for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1;

    this.buildEngine();
    this.buildAmbient();
    this.buildField();
    this.buildOrb();
    this.buildBubble();
    this.buildGrind();
  }

  toggleMute() {
    this.muted = !this.muted;
    if (this.master) this.master.gain.setTargetAtTime(this.muted ? 0 : VOL, this.ctx.currentTime, 0.02);
    return this.muted;
  }

  ready() {
    return this.ctx && this.ctx.state === 'running' && !this.muted;
  }

  limit(key, ms) {
    const now = performance.now();
    if (now - (this.lastAt[key] ?? 0) < ms) return false;
    this.lastAt[key] = now;
    return true;
  }

  // ---------- plumbing ----------

  gain(v = 1) {
    const g = this.ctx.createGain();
    g.gain.value = v;
    return g;
  }

  osc(type, f) {
    const o = this.ctx.createOscillator();
    o.type = type;
    o.frequency.value = f;
    o.start();
    return o;
  }

  filter(type, f, q = 0.707) {
    const b = this.ctx.createBiquadFilter();
    b.type = type;
    b.frequency.value = f;
    b.Q.value = q;
    return b;
  }

  noiseLoop() {
    const s = this.ctx.createBufferSource();
    s.buffer = this.noise;
    s.loop = true;
    s.start();
    return s;
  }

  impulse() {
    const ctx = this.ctx;
    const sr = ctx.sampleRate;
    const n = Math.floor(sr * 2);
    const b = ctx.createBuffer(2, n, sr);
    for (let c = 0; c < 2; c++) {
      const d = b.getChannelData(c);
      const r = rng(77 + c);
      const pre = Math.floor(0.014 * sr);
      let lp = 0;
      for (let i = pre; i < n; i++) {
        const t = (i - pre) / sr;
        lp += (r() - lp) * (1 - Math.exp((-TAU * (500 + 7500 * Math.exp(-t / 0.3))) / sr));
        d[i] = lp * Math.exp(-t / 0.36) * Math.min(1, t / 0.015);
      }
      for (let k = 0; k < 7; k++) {
        const at = pre + Math.floor((0.006 + 0.06 * r.u()) * sr);
        d[at] += (0.6 - k * 0.07) * (r() > 0 ? 1 : -1);
      }
    }
    return b;
  }

  /** The rendered buffer for a sound (variant v, or a random one), rendering it on first use. */
  sample(name, v = -1) {
    const spec = GEN[name];
    if (!spec) return null;
    if (v < 0 || v >= spec[0]) v = (Math.random() * spec[0]) | 0;
    const set = (this.bank[name] ??= []);
    if (!set[v]) {
      const out = spec[1](rng(seedOf(name, v)));
      const ch = out instanceof Float32Array ? [out] : out;
      finish(ch);
      const b = this.ctx.createBuffer(ch.length, ch[0].length, SR);
      ch.forEach((c, i) => b.copyToChannel(c, i));
      set[v] = b;
    }
    return set[v];
  }

  /** Render the rest of the bank in small slices so the first hits never wait. */
  prefetch() {
    const todo = [];
    for (const name in GEN) for (let v = 0; v < GEN[name][0]; v++) todo.push([name, v]);
    const step = () => {
      if (!this.ctx) return;
      const t0 = performance.now();
      while (todo.length && performance.now() - t0 < 6) {
        const [n, v] = todo.shift();
        this.sample(n, v);
      }
      if (todo.length) setTimeout(step, 20);
    };
    setTimeout(step, 30);
  }

  /**
   * A one-shot voice: gain -> (distance lowpass) -> pan -> bus, plus a reverb send. Far sounds
   * (low vol) come out duller and wetter. Returns the voice input, or null when too busy.
   * prio: 0 incidental, 1 normal, 2 always.
   */
  out(pan, vol, wet = 0.12, dur = 1, prio = 1, dest = this.sfxBus) {
    if (!(vol > 0.005)) return null;
    if (this.voices > (prio === 0 ? 18 : prio === 1 ? 32 : 72)) return null;
    const ctx = this.ctx;
    vol = Math.min(vol, 1.5);
    const far = clamp(1.05 - vol, 0, 0.9);
    const g = this.gain(vol);
    const p = ctx.createStereoPanner();
    p.pan.value = clamp(fin(pan), -0.9, 0.9);
    let tail = g;
    if (far > 0.2) {
      tail = this.filter('lowpass', 1600 + 17000 * (1 - far) ** 2.5, 0.5);
      g.connect(tail);
    }
    tail.connect(p);
    p.connect(dest);
    let s = null;
    if (wet > 0) {
      s = this.gain(wet * (1 + far * 1.8));
      p.connect(s);
      s.connect(this.verbIn);
    }
    this.voices++;
    setTimeout(() => {
      this.voices--;
      g.disconnect();
      if (tail !== g) tail.disconnect();
      p.disconnect();
      s?.disconnect();
    }, (dur + 0.4) * 1000);
    return g;
  }

  /** Play a bank sound into a voice. lp: optional lowpass cutoff (softer hits are duller). */
  play(name, dest, t, gain = 1, rate = 1, lp = 0, v = -1) {
    if (!dest || !(gain > 0.002)) return null;
    const ctx = this.ctx;
    const src = ctx.createBufferSource();
    src.buffer = this.sample(name, v);
    src.playbackRate.value = fin(rate, 1);
    let node = src;
    if (lp > 0 && lp < 15000) {
      node = this.filter('lowpass', lp, 0.5);
      src.connect(node);
    }
    node.connect(this.gain(gain)).connect(dest);
    src.start(t);
    return src;
  }

  /** Duck the engine/hum bed under a big moment. */
  duck(depth = 0.4, rel = 0.5) {
    const p = this.bed.gain;
    const t = this.ctx.currentTime;
    if (p.cancelAndHoldAtTime) p.cancelAndHoldAtTime(t);
    else p.cancelScheduledValues(t);
    p.setTargetAtTime(depth, t, 0.012);
    p.setTargetAtTime(1, t + 0.1, rel / 3);
  }

  /** Run fn(time) after `delay` seconds of the game's effects clock (follows hit-stop, slow-mo, speed). */
  later(delay, fn) {
    if (!this.clockOn) fn(this.ctx.currentTime + delay);
    else if (this.pending.length < 64) this.pending.push({ at: this.fxNow + delay, fn });
  }

  /** How far ahead of now a sound was scheduled (so its voice isn't torn down before it plays). */
  lead(t) {
    return Math.max(0, fin(t) - this.ctx.currentTime);
  }

  // Legacy building blocks (kept for anything that still calls them directly).

  bus(pan, gain) {
    return this.out(pan, gain, 0.12, 2, 2) ?? this.gain(0);
  }

  thump(dest, t, f0, f1, dur, gain) {
    const o = this.ctx.createOscillator();
    o.type = 'sine';
    o.frequency.setValueAtTime(f0, t);
    o.frequency.exponentialRampToValueAtTime(f1, t + dur);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(gain, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(dest);
    o.start(t);
    o.stop(t + dur + 0.05);
  }

  hiss(dest, t, dur, gain, type, f0, f1, q = 1) {
    const s = this.ctx.createBufferSource();
    s.buffer = this.noise;
    const f = this.ctx.createBiquadFilter();
    f.type = type;
    f.frequency.setValueAtTime(f0, t);
    f.frequency.exponentialRampToValueAtTime(f1, t + dur);
    f.Q.value = q;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(gain, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    s.connect(f).connect(g).connect(dest);
    s.start(t, Math.random() * 0.5);
    s.stop(t + dur + 0.05);
  }

  ping(dest, t, freq, dur, gain, type = 'triangle') {
    const o = this.ctx.createOscillator();
    o.type = type;
    o.frequency.setValueAtTime(freq, t);
    o.frequency.exponentialRampToValueAtTime(freq * 0.92, t + dur);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(gain, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    o.connect(g).connect(dest);
    o.start(t);
    o.stop(t + dur + 0.05);
  }

  // ---------- impacts ----------

  /**
   * Ram plate into bodywork. s: 0..1 impact strength; dmg: damage dealt (bodywork crunch);
   * shielded: the victim's bubble took it (glassy deflection instead of metal).
   */
  ram(s, pan, vol, dmg = 0, shielded = false) {
    if (!this.ready()) return;
    s = clamp(fin(s), 0, 1);
    // Most RAM events are a plate leaning on a car (pushing), not an impact: that's a grind.
    if (s < 0.09 && !(dmg > 0)) return this.grind(pan, vol, s / 0.09);
    if (!this.limit('ram', 35)) return;
    const o = this.out(pan, vol, 0.14, 1.3, 1);
    if (!o) return;
    const t = this.ctx.currentTime;
    this.play('thump', o, t, (0.2 + 0.8 * s ** 0.6) * (shielded ? 0.6 : 1), (1.12 - 0.28 * s) * J());
    if (shielded) {
      this.play('shieldBlock', o, t, 0.3 + 0.4 * s, (0.9 + 0.2 * s) * J());
      return;
    }
    this.play('clank', o, t, 0.12 + 0.55 * s ** 1.3, 0.92 * J(0.05), 2200 + 14000 * s * s);
    const crunch = Math.max(s - 0.35, fin(dmg) / 45);
    if (crunch > 0.05) this.play('crunch', o, t + 0.004, 0.25 + 0.55 * crunch, J(0.06));
  }

  /** A plate pushing into bodywork: a strained metal scrape kept alive by the stream of weak contacts. */
  grind(pan, vol, k = 1) {
    if (!this.ready() || !this.grindV) return;
    const v = this.grindV;
    const t = this.ctx.currentTime;
    const lvl = clamp(fin(vol), 0, 1) * (0.13 + 0.14 * clamp(k, 0, 1));
    if (lvl < v.lvl * 0.6 && t < v.until) return; // a louder push is already sounding
    v.lvl = lvl;
    v.until = t + 0.12;
    const p = v.out.gain;
    if (p.cancelAndHoldAtTime) p.cancelAndHoldAtTime(t);
    else p.cancelScheduledValues(t);
    p.setTargetAtTime(lvl, t, 0.03);
    p.setTargetAtTime(0, t + 0.1, 0.06);
    v.pan.pan.setTargetAtTime(clamp(fin(pan), -0.9, 0.9), t, 0.03);
  }

  /** Head-on, plate against plate: the loudest hit. Two clanks a few ms apart, a sub under it. */
  clash(s, pan, vol, shielded = false) {
    if (!this.ready() || !this.limit('clash', 40)) return;
    s = clamp(fin(s), 0, 1);
    const o = this.out(pan, vol, 0.18, 1.4, 1);
    if (!o) return;
    const t = this.ctx.currentTime;
    const lp = 3000 + 15000 * s;
    const v = (Math.random() * 4) | 0;
    this.play('thump', o, t, 0.75 + 0.25 * s, (1 - 0.25 * s) * J());
    this.play('thump', o, t, 0.4 * s, 0.62 * J());
    this.play('clank', o, t, 0.35 + 0.5 * s, 1.04 * J(0.04), lp, v);
    this.play('clank', o, t + 0.006 + 0.006 * Math.random(), 0.25 + 0.4 * s, 0.93 * J(0.03), lp, (v + 1 + ((Math.random() * 3) | 0)) % 4);
    if (s > 0.5) this.play('crunch', o, t, (s - 0.5) * 0.8, 1.1 * J());
    if (shielded) this.play('shieldBlock', o, t, 0.45, J());
  }

  /** Side/rear contact: rubber and panels, dull. */
  soft(s, pan, vol) {
    if (!this.ready() || !this.limit('soft', 60)) return;
    s = clamp(fin(s), 0, 1);
    const o = this.out(pan, vol, 0.08, 0.5, 0);
    this.play('soft', o, this.ctx.currentTime, 0.3 + 0.6 * s, J(0.08), 2500 + 6000 * s);
  }

  /** Bouncing off the perimeter's energy curtain. */
  wall(s, pan, vol) {
    if (!this.ready() || !this.limit('wall', 70)) return;
    s = clamp(fin(s), 0, 1);
    const o = this.out(pan, vol, 0.12, 0.8, 0);
    this.play('field', o, this.ctx.currentTime, 0.45 + 0.75 * s, J(0.06), 3000 + 12000 * s);
  }

  /** Car meets a capsule post: a dense, heavy knock. */
  block(s, pan, vol) {
    if (!this.ready() || !this.limit('block', 60)) return;
    s = clamp(fin(s), 0, 1);
    const o = this.out(pan, vol, 0.12, 0.7, 0);
    this.play('post', o, this.ctx.currentTime, 0.35 + 0.6 * s, (1.08 - 0.16 * s) * J(), 2500 + 12000 * s);
  }

  // ---------- knockouts ----------

  /** KO: crunch and fireball now; the wreck's landing and the floor hatch follow on the effects clock. */
  ko(pan, vol) {
    if (!this.ready()) return;
    const o = this.out(pan, vol, 0.22, 2, 2);
    const t = this.ctx.currentTime;
    this.duck(0.3, 0.6);
    this.play('boom', o, t, 0.9, J(0.05));
    this.play('crunch', o, t, 0.75, 0.82 * J());
    this.play('clank', o, t, 0.4, 0.68 * J(), 5000);
    this.play('thump', o, t, 0.8, 0.7 * J());
    this.later(WRECK.land, (at) => this.land(pan, vol, 1, at));
    this.later(WRECK.bounce, (at) => this.land(pan, vol, 0.35, at));
    this.later(WRECK.open, (at) => this.hatch(0, pan, vol, at));
    this.later(WRECK.sink, (at) => this.hatch(1, pan, vol, at));
    this.later(WRECK.close, (at) => this.hatch(2, pan, vol, at));
  }

  /** A wreck hitting the floor (k: 0..1, how hard). */
  land(pan, vol, k = 1, t = this.ctx?.currentTime) {
    if (!this.ready()) return;
    const o = this.out(pan, vol, 0.16, 0.8 + this.lead(t), 1);
    this.play('thump', o, t, 0.75 * k, 0.78 * J());
    this.play('post', o, t, 0.5 * k, 0.72 * J(), 4000);
    this.play('crunch', o, t + 0.01, 0.45 * k, 1.15 * J());
  }

  /** The KO floor hatch. stage 0: opens, 1: the wreck sinks, 2: it shuts. */
  hatch(stage, pan, vol, t = this.ctx?.currentTime) {
    if (!this.ready()) return;
    const name = ['hatchOpen', 'sinkRumble', 'hatchClose'][stage] ?? 'hatchClose';
    this.play(name, this.out(pan, vol, 0.14, 1.2 + this.lead(t), 0), t, 0.42, J(0.03));
  }

  /**
   * Off the edge into the void: scrape on the lip, then the whole sound darkens, thins and
   * sinks into the reverb as it drops, and much later a small, dark impact far below.
   */
  fall(pan, vol) {
    if (!this.ready() || this.voices > 72) return;
    const ctx = this.ctx;
    const t = ctx.currentTime;
    vol = clamp(fin(vol, 1), 0, 1.2);
    pan = clamp(fin(pan), -0.9, 0.9);
    this.duck(0.5, 0.8);
    const src = ctx.createBufferSource();
    src.buffer = this.sample('fall');
    const lp = this.filter('lowpass', 16000, 0.6);
    lp.frequency.setValueAtTime(16000, t + 0.25);
    lp.frequency.exponentialRampToValueAtTime(380, t + 2.2);
    const g = this.gain(vol * 0.85);
    g.gain.setValueAtTime(vol * 0.85, t + 0.3);
    g.gain.linearRampToValueAtTime(vol * 0.3, t + 2.4);
    const p = ctx.createStereoPanner();
    p.pan.value = pan;
    p.pan.setValueAtTime(pan, t + 0.3);
    p.pan.linearRampToValueAtTime(pan * 0.4, t + 2);
    const s = this.gain(0.15);
    s.gain.setValueAtTime(0.15, t + 0.2);
    s.gain.linearRampToValueAtTime(0.9, t + 1.8);
    src.connect(lp).connect(g).connect(p).connect(this.sfxBus);
    p.connect(s).connect(this.verbIn);
    src.start(t);
    this.voices++;
    setTimeout(() => {
      this.voices--;
      g.disconnect();
      p.disconnect();
      s.disconnect();
    }, 3300);
    this.later(FALL_IMPACT, (at) => {
      if (!this.ready()) return;
      const o = this.out(pan * 0.4, vol * 0.5, 1.4, 2.2 + this.lead(at), 2);
      this.play('thump', o, at, 0.9, 0.55 * J(), 320);
      this.play('crunch', o, at + 0.01, 0.6, 0.5 * J(), 900);
    });
  }

  // ---------- abilities ----------

  turbo(pan, vol) {
    if (!this.ready() || !this.limit('turbo', 50)) return;
    const o = this.out(pan, vol, 0.1, 0.9, 1);
    this.play('turbo', o, this.ctx.currentTime, 0.8, J(0.06));
  }

  /** Emergency blast: sub whoomp, punch, air rush, rumble. */
  blast(pan, vol) {
    if (!this.ready()) return;
    const o = this.out(pan, vol, 0.24, 2.7, 2);
    this.duck(0.25, 0.9);
    this.play('blast', o, this.ctx.currentTime, 1.15, J(0.03));
  }

  /** Stun puck leaving the car. */
  zip(pan, vol) {
    if (!this.ready() || !this.limit('zip', 60)) return;
    const o = this.out(pan, vol, 0.12, 0.5, 1);
    this.play('zip', o, this.ctx.currentTime, 0.5, J(0.05));
  }

  /** Puck lands on a car: crack, arc buzz, sparks. */
  zap(pan, vol) {
    if (!this.ready() || !this.limit('zap', 50)) return;
    const o = this.out(pan, vol, 0.14, 1.4, 1);
    this.play('zap', o, this.ctx.currentTime, 1, J(0.05));
  }

  /** A puck dying against a wall or post. */
  fizzle(pan, vol) {
    if (!this.ready() || !this.limit('fizzle', 60)) return;
    const o = this.out(pan, vol, 0.1, 0.4, 0);
    this.play('fizzle', o, this.ctx.currentTime, 0.55, J(0.06));
  }

  /** Picked something up (ITEM: 1 puck, 2 shield, 3 repair). */
  pickup(kind, pan, vol) {
    if (!this.ready() || !this.limit('pickup', 60)) return;
    const o = this.out(pan, vol, 0.14, 0.8, 1);
    this.play(kind === 3 ? 'pickRepair' : kind === 2 ? 'pickShield' : 'pickPuck', o, this.ctx.currentTime, 0.6);
  }

  /** A pickup appearing on the floor. */
  spawn(kind, pan, vol) {
    if (!this.ready() || !this.limit('spawn', 120)) return;
    const o = this.out(pan, vol, 0.2, 0.6, 0);
    this.play('spawn', o, this.ctx.currentTime, 0.35, kind === 3 ? 0.8 : kind === 2 ? 1.12 : 1);
  }

  /** Shield up (or, with block, the bubble taking a hit: a glassy energy deflection). */
  shield(pan, vol, block = false) {
    if (!this.ready() || !this.limit('shield', 60)) return;
    const o = this.out(pan, vol, 0.2, 1.1, 1);
    this.play(block ? 'shieldBlock' : 'shieldUp', o, this.ctx.currentTime, block ? 0.8 : 0.75, J(0.03));
  }

  /** The bubble running out. */
  shieldDown(pan, vol) {
    if (!this.ready() || !this.limit('shieldDown', 200)) return;
    const o = this.out(pan, vol, 0.18, 0.7, 1);
    this.play('shieldDown', o, this.ctx.currentTime, 0.45);
  }

  /** A post sinking into the floor as the closing wall reaches it. */
  sink(pan, vol) {
    if (!this.ready() || !this.limit('sink', 150)) return;
    const o = this.out(pan, vol, 0.18, 1.5, 0);
    this.play('sink', o, this.ctx.currentTime, 0.6, J(0.05));
  }

  // ---------- UI ----------

  beep(go) {
    if (!this.ready()) return;
    const o = this.out(0, 1, 0.1, 1.1, 2, this.ui);
    this.play(go ? 'go' : 'beep', o, this.ctx.currentTime, go ? 0.8 : 0.38);
  }

  /** Round won (vol < 1 for "someone else won"). */
  win(vol = 1) {
    if (!this.ready()) return;
    this.duck(0.5, 1);
    this.play('win', this.out(0, 1, 0.2, 2.5, 2, this.ui), this.ctx.currentTime, 0.8 * vol);
  }

  /** You're out. */
  lose(vol = 1) {
    if (!this.ready()) return;
    this.play('lose', this.out(0, 1, 0.2, 2.3, 2, this.ui), this.ctx.currentTime, 0.75 * vol);
  }

  /** You knocked someone out. */
  score() {
    if (!this.ready()) return;
    this.play('score', this.out(0, 1, 0.15, 0.7, 2, this.ui), this.ctx.currentTime + 0.05, 0.32);
  }

  /** Your turbo has a full burst again. */
  charged() {
    if (!this.ready() || !this.limit('charged', 400)) return;
    this.play('charged', this.out(0, 1, 0.1, 0.3, 1, this.ui), this.ctx.currentTime, 0.12);
  }

  /** The arena wall starts closing. */
  alarm() {
    if (!this.ready()) return;
    this.play('alarm', this.out(0, 1, 0.25, 1.8, 2, this.ui), this.ctx.currentTime, 0.6);
  }

  // ---------- continuous: engines and hums ----------

  /** Your car: an electric motor (triangle + sub saw through a lowpass), a whine and floor noise. */
  buildEngine() {
    const e = (this.eng = {});
    e.out = this.gain(0);
    e.out.connect(this.bed);
    e.filt = this.filter('lowpass', 300, 1.6);
    e.filt.connect(e.out);
    e.mot = this.osc('triangle', 50);
    e.mot.connect(this.gain(0.7)).connect(e.filt);
    e.hum = this.osc('sawtooth', 25);
    e.hum.connect(this.gain(0.35)).connect(e.filt);
    e.whine = this.osc('sine', 400);
    e.whineG = this.gain(0);
    e.whine.connect(e.whineG).connect(e.out);
    e.roadBP = this.filter('bandpass', 400, 0.8);
    e.roadG = this.gain(0);
    this.noiseLoop().connect(e.roadBP).connect(e.roadG).connect(e.out);
    // Old names, kept for anything poking at them.
    this.engA = e.mot;
    this.engB = e.hum;
    this.engFilter = e.filt;
    this.engGain = e.out;
  }

  /** Continuous engine for the player car; on=false fades it out. */
  engine(on, speed, throttle, turbo) {
    if (!this.ctx || !this.eng) return;
    const e = this.eng;
    const t = this.ctx.currentTime;
    const sp = clamp(fin(speed), 0, 40);
    const thr = Math.abs(fin(throttle));
    const k = Math.min(1, sp / 13);
    const f = 44 + sp * 5.4 + (turbo ? 26 : 0);
    e.mot.frequency.setTargetAtTime(f, t, 0.05);
    e.hum.frequency.setTargetAtTime(f * 0.5, t, 0.05);
    e.whine.frequency.setTargetAtTime(360 + sp * 64 + (turbo ? 380 : 0), t, 0.07);
    e.filt.frequency.setTargetAtTime(240 + sp * 55 + thr * 380 + (turbo ? 1300 : 0), t, 0.06);
    e.roadBP.frequency.setTargetAtTime(300 + sp * 60, t, 0.1);
    on = on && !this.muted;
    let g = on ? 0.07 + thr * 0.04 + (turbo ? 0.04 : 0) : 0;
    if (on && this.stunned > 0) g *= 0.15 + 0.5 * Math.random(); // stunned: the motor sputters
    e.out.gain.setTargetAtTime(g, t, on ? 0.06 : 0.12);
    e.whineG.gain.setTargetAtTime(on ? (0.08 + 0.22 * thr) * (0.2 + 0.8 * k) : 0, t, 0.08);
    e.roadG.gain.setTargetAtTime(on ? 1.2 * k : 0, t, 0.1);
  }

  /** Three engine voices shared by the nearest other cars. */
  buildAmbient() {
    this.amb = [];
    this.picks = [];
    for (let k = 0; k < 3; k++) {
      const v = { car: -1, pick: null };
      v.out = this.gain(0);
      v.pan = this.ctx.createStereoPanner();
      v.filt = this.filter('lowpass', 300, 1.2);
      v.a = this.osc('triangle', 50);
      v.b = this.osc('sawtooth', 25);
      v.a.connect(v.filt);
      v.b.connect(this.gain(0.3)).connect(v.filt);
      v.filt.connect(v.out).connect(v.pan).connect(this.bed);
      this.amb.push(v);
      this.picks.push({ i: -1, pan: 0, vol: 0, taken: false });
    }
  }

  /** The closing wall: two detuned saws through a resonant lowpass pulsing with the curtain's glow. */
  buildField() {
    const f = (this.fieldV = {});
    f.out = this.gain(0);
    f.out.connect(this.bed);
    const trem = this.gain(0.7);
    trem.connect(f.out);
    const filt = this.filter('lowpass', 260, 5);
    filt.connect(trem);
    for (const [fq, p] of [[55, -0.6], [82.6, 0.6]]) {
      const pn = this.ctx.createStereoPanner();
      pn.pan.value = p;
      this.osc('sawtooth', fq).connect(pn).connect(filt);
    }
    const lfo = this.osc('sine', 7 / TAU); // render.js pulses the curtain with sin(7t)
    lfo.connect(this.gain(150)).connect(filt.frequency);
    lfo.connect(this.gain(0.3)).connect(trem.gain);
    this.noiseLoop().connect(this.filter('highpass', 5500)).connect(this.gain(0.06)).connect(trem);
  }

  /** The stun puck in flight: an electric orb hum that follows the nearest puck. */
  buildOrb() {
    const o = (this.orbV = {});
    o.out = this.gain(0);
    o.pan = this.ctx.createStereoPanner();
    o.out.connect(o.pan).connect(this.bed);
    const amp = this.gain(0.6);
    amp.connect(o.out);
    this.osc('sine', 1320).connect(amp);
    this.osc('sawtooth', 110).connect(this.filter('bandpass', 2200, 3)).connect(this.gain(0.5)).connect(amp);
    this.osc('triangle', 26).connect(this.gain(0.35)).connect(amp.gain);
  }

  /** A faint glassy hum while your (or the followed car's) shield is up. */
  buildBubble() {
    const b = (this.bubV = {});
    b.out = this.gain(0);
    b.out.connect(this.bed);
    for (const [f, a] of [[1046.5, 0.5], [1050.2, 0.5], [523.25, 0.4], [1568, 0.15]]) this.osc('sine', f).connect(this.gain(a)).connect(b.out);
  }

  /** Pushing: resonant noise (plate on panel) over a low strained groan, with a slight judder. */
  buildGrind() {
    const v = (this.grindV = { lvl: 0, until: 0 });
    v.out = this.gain(0);
    v.pan = this.ctx.createStereoPanner();
    v.out.connect(v.pan).connect(this.sfxBus);
    const trem = this.gain(0.75);
    trem.connect(v.out);
    this.osc('triangle', 11).connect(this.gain(0.25)).connect(trem.gain);
    const n = this.noiseLoop();
    n.connect(this.filter('bandpass', 1150, 7)).connect(this.gain(4)).connect(trem);
    n.connect(this.filter('bandpass', 2650, 9)).connect(this.gain(3)).connect(trem);
    this.osc('sawtooth', 52).connect(this.filter('lowpass', 180, 2)).connect(this.gain(0.35)).connect(trem);
  }

  /**
   * Per frame, after rendering: runs the effects clock (KO/fall follow-ups), the other cars'
   * engines, the closing wall, sinking posts, pickups appearing, the puck's hum and the focus
   * car's shield/turbo cues. `view` is the renderer (for audioPos).
   */
  tick(g, dt, view) {
    if (!this.ctx || !g) return;
    try {
      this.clockOn = true;
      if (g !== this.g) this.newMatch(g);
      // Same clock render.js animates effects with (wrecks, fallers).
      this.fxNow += g.hitstop > 0 ? 0 : fin(dt) * (g.slowmo > 0 ? 0.3 : 1) * (g.speed ?? 1);
      if (this.pending.length) {
        const now = this.ctx.currentTime;
        const due = this.pending.filter((p) => p.at <= this.fxNow);
        if (due.length) {
          this.pending = this.pending.filter((p) => p.at > this.fxNow);
          for (const p of due) p.fn(now);
        }
      }
      const t = this.ctx.currentTime;
      const live = this.ready() && !!view?.audioPos;
      // Fast-forward gets busy, so hits sit back a little; so does the menu's attract match.
      const lvl = (g.mode === 'attract' ? 0.55 : 1) * Math.pow(Math.max(1, g.speed ?? 1), -0.35);
      if (Math.abs(lvl - this.lvl) > 0.01) {
        this.lvl = lvl;
        this.sfxBus.gain.setTargetAtTime(lvl, t, 0.15);
        this.bedLvl.gain.setTargetAtTime(g.mode === 'attract' ? 0.5 : 1, t, 0.3);
      }
      this.arena(g, view, t, live);
      this.ambient(g, view, t, live);
      this.cues(g, view, t, live);
    } catch (e) {
      if (!this.warned) console.warn('sfx.tick', e);
      this.warned = true;
    }
  }

  newMatch(g) {
    this.g = g;
    this.pending.length = 0;
    this.st = { closing: false, obst: null, seen: new Set(), fc: -2, shield: 0, energy: 1 };
    for (const v of this.amb) v.car = -1;
  }

  arena(g, view, t, live) {
    const st = this.st;
    const R = g.arenaR;
    const R0 = g.arenaR0 || R;
    const range = R0 - (g.arenaMin ?? R0 * 0.22);
    const heat = range > 0 ? clamp((R0 - R) / range, 0, 1) : 0;
    const closing = heat > 0 && !g.over && g.time < (g.shrinkEnd ?? 90);
    if (closing && !st.closing && live && g.mode !== 'attract') this.alarm();
    st.closing = closing;
    this.fieldV.out.gain.setTargetAtTime(closing && live ? 0.05 + 0.09 * heat : 0, t, closing ? 0.5 : 0.25);

    const w = g.world;
    // Posts the closing wall reaches sink into the floor (same rule as props.js).
    const ob = w?.obstacles?.();
    if (ob && ob.length) {
      const m = (ob.length / OBST_STRIDE) | 0;
      const fresh = !st.obst || st.obst.length !== m;
      if (fresh) st.obst = new Uint8Array(m);
      for (let k = 0; k < m; k++) {
        const o = k * OBST_STRIDE;
        const on = ob[o + 5] <= R - 0.6 ? 1 : 0;
        if (!fresh && live && st.obst[k] && !on) {
          const [pan, vol] = view.audioPos((ob[o] + ob[o + 2]) / 2, (ob[o + 1] + ob[o + 3]) / 2);
          this.sink(pan, vol * 0.8);
        }
        st.obst[k] = on;
      }
    }
    // Pickups appearing.
    const pk = w?.pickups?.();
    if (pk) {
      for (let k = 0; k + 3 < pk.length; k += PICKUP_STRIDE) {
        const key = Math.round(pk[k] * 100) * 100003 + Math.round(pk[k + 1] * 100);
        if (st.seen.has(key)) continue;
        st.seen.add(key);
        if (live && pk[k + 3] < 0.5) {
          const [pan, vol] = view.audioPos(pk[k], pk[k + 1]);
          this.spawn(pk[k + 2] | 0, pan, vol * 0.6);
        }
      }
    }
    // The loudest puck in flight hums.
    const pu = w?.pucks?.();
    let best = 0;
    let bp = 0;
    if (live && pu) {
      for (let k = 0; k + 1 < pu.length; k += PUCK_STRIDE) {
        const [pan, vol] = view.audioPos(pu[k], pu[k + 1]);
        if (vol > best) {
          best = vol;
          bp = pan;
        }
      }
    }
    this.orbV.out.gain.setTargetAtTime(0.05 * best * best, t, 0.03);
    if (best > 0) this.orbV.pan.pan.setTargetAtTime(clamp(fin(bp), -0.9, 0.9), t, 0.03);
  }

  ambient(g, view, t, live) {
    const c = g.curr;
    const n = g.n | 0;
    const me = g.player >= 0 && !g.playerDead ? g.player : -1;
    const picks = this.picks;
    for (const p of picks) {
      p.i = -1;
      p.vol = 0;
      p.taken = false;
    }
    // The three loudest (nearest) running cars, not counting your own.
    if (live && c) {
      for (let i = 0; i < n; i++) {
        const o = i * CAR_STRIDE;
        if (i === me || !(c[o + F.ALIVE] > 0)) continue;
        const [pan, vol] = view.audioPos(c[o + F.X], c[o + F.Y]);
        let k = picks.length - 1;
        if (!(vol > picks[k].vol)) continue;
        while (k > 0 && vol > picks[k - 1].vol) {
          picks[k].i = picks[k - 1].i;
          picks[k].vol = picks[k - 1].vol;
          picks[k].pan = picks[k - 1].pan;
          k--;
        }
        picks[k].i = i;
        picks[k].vol = vol;
        picks[k].pan = pan;
      }
    }
    // Voices stay on the cars they already follow; free ones take the rest.
    for (const v of this.amb) {
      v.pick = picks.find((p) => p.i >= 0 && !p.taken && p.i === v.car) ?? null;
      if (v.pick) v.pick.taken = true;
    }
    for (const v of this.amb) {
      if (!v.pick) {
        v.pick = picks.find((p) => p.i >= 0 && !p.taken) ?? null;
        if (v.pick) v.pick.taken = true;
      }
      const p = v.pick;
      if (!p) {
        v.out.gain.setTargetAtTime(0, t, 0.15);
        v.car = -1;
        continue;
      }
      const o = p.i * CAR_STRIDE;
      const sp = clamp(fin(Math.hypot(c[o + F.VX], c[o + F.VY])), 0, 40);
      const thr = Math.abs(fin(c[o + F.THR]));
      const tb = c[o + F.TACT] > 0;
      const fresh = v.car !== p.i;
      v.car = p.i;
      const tc = fresh ? 0.01 : 0.06;
      const f = (40 + sp * 5 + (tb ? 22 : 0)) * (0.94 + ((p.i * 0.37) % 1) * 0.12); // each car its own pitch
      v.a.frequency.setTargetAtTime(f, t, tc);
      v.b.frequency.setTargetAtTime(f * 0.5, t, tc);
      v.filt.frequency.setTargetAtTime(200 + sp * 45 + thr * 240 + (tb ? 900 : 0), t, 0.08);
      v.pan.pan.setTargetAtTime(clamp(fin(p.pan), -0.9, 0.9), t, fresh ? 0.01 : 0.08);
      const stun = c[o + F.STUN] > 0 ? 0.25 + 0.4 * Math.random() : 1;
      const lvl = 0.06 * p.vol * p.vol * (0.3 + 0.7 * Math.min(1, sp / 12)) * stun * (p.i === g.follow ? 1.4 : 1);
      v.out.gain.setTargetAtTime(fin(lvl), t, 0.1);
    }
  }

  cues(g, view, t, live) {
    const st = this.st;
    const c = g.curr;
    const fc = g.player >= 0 && !g.playerDead ? g.player : g.follow ?? -1;
    let shield = 0;
    let stun = 0;
    let energy = 1;
    let pan = 0;
    if (c && fc >= 0 && fc < g.n) {
      const o = fc * CAR_STRIDE;
      if (c[o + F.ALIVE] > 0) {
        shield = c[o + F.SHIELD];
        stun = c[o + F.STUN];
        energy = c[o + F.ENERGY];
        if (live) pan = view.audioPos(c[o + F.X], c[o + F.Y])[0];
      }
    }
    const same = fc === st.fc;
    // The bubble ran out on its own (a block already made its own sound).
    if (live && same && st.shield > 0 && !(shield > 0) && !g.over && performance.now() - (this.lastAt.shield ?? 0) > 250) this.shieldDown(pan, 0.8);
    if (live && same && fc === g.player && g.mode === 'play' && st.energy < TURBO_COST && energy >= TURBO_COST) this.charged();
    st.fc = fc;
    st.shield = shield;
    st.energy = energy;
    this.stunned = fc === g.player ? stun : 0;
    // Faint hum while the bubble is up, flickering as it runs out.
    const bub = live && shield > 0 ? 0.014 * (shield < 0.8 ? 0.5 + 0.5 * Math.sin(this.fxNow * 40) : 1) : 0;
    this.bubV.out.gain.setTargetAtTime(fin(bub), t, 0.05);
  }
}
