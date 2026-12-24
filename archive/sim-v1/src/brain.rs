//! Evolvable driver: a small MLP (60 -> 24 -> 16 -> 7) with 4 recurrent memory
//! cells, so a brain can learn timing (feints, saving turbo) and not just reflexes.
//!
//! Determinism: fixed summation order, softsign activation (no transcendental),
//! Rust never fuses mul+add. Native and WASM compute bit-identical outputs.

use crate::math::*;
use crate::rng::Rng;
use crate::world::{Input, ROUND_MAX, TURBO_COOLDOWN, World};

pub const K_ENEMIES: usize = 4;
pub const PER_ENEMY: usize = 11;
pub const N_SELF: usize = 12;
pub const N_MEM: usize = 4;
pub const N_IN: usize = N_SELF + K_ENEMIES * PER_ENEMY + N_MEM;
pub const H1: usize = 24;
pub const H2: usize = 16;
pub const N_OUT: usize = 3 + N_MEM;
pub const N_PARAMS: usize = N_IN * H1 + H1 + H1 * H2 + H2 + H2 * N_OUT + N_OUT;
/// Brains decide at 30 Hz (staggered across cars); the sim runs at 60 Hz.
pub const THINK_EVERY: u32 = 2;
/// Index of the throttle output bias: gen-0 brains start with a nudge to drive forward.
const THROTTLE_BIAS: usize = N_PARAMS - N_OUT;

#[derive(Clone, Debug)]
pub struct NetBrain {
    pub w: Vec<f32>,
    pub mem: [f32; N_MEM],
    pub last: Input,
}

impl NetBrain {
    pub fn new(w: Vec<f32>) -> Self {
        assert_eq!(w.len(), N_PARAMS, "genome has wrong length");
        NetBrain { w, mem: [0.0; N_MEM], last: Input::default() }
    }

    pub fn think(&mut self, world: &World, i: usize) -> Input {
        if world.tick % THINK_EVERY != (i as u32) % THINK_EVERY {
            return self.last;
        }
        let mut x = [0f32; N_IN];
        features(world, i, &self.mem, &mut x);
        let out = forward(&self.w, &x);
        self.mem.copy_from_slice(&out[3..3 + N_MEM]);
        self.last = Input { throttle: out[0], steer: out[1], turbo: out[2] > 0.3 };
        self.last
    }
}

#[inline]
fn act(x: f32) -> f32 {
    x / (1.0 + x.abs())
}

/// Dot product with four independent accumulators in a fixed order.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n4 = a.len() / 4 * 4;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut k = 0;
    while k < n4 {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
        k += 4;
    }
    let mut t = (s0 + s1) + (s2 + s3);
    while k < a.len() {
        t += a[k] * b[k];
        k += 1;
    }
    t
}

fn layer(w: &[f32], x: &[f32], out: &mut [f32]) -> usize {
    let ni = x.len();
    let no = out.len();
    let (wm, rest) = w.split_at(ni * no);
    for o in 0..no {
        out[o] = act(dot(&wm[o * ni..(o + 1) * ni], x) + rest[o]);
    }
    ni * no + no
}

pub fn forward(w: &[f32], x: &[f32; N_IN]) -> [f32; N_OUT] {
    let mut h1 = [0f32; H1];
    let mut h2 = [0f32; H2];
    let mut o = [0f32; N_OUT];
    let mut off = layer(w, x, &mut h1);
    off += layer(&w[off..], &h1, &mut h2);
    layer(&w[off..], &h2, &mut o);
    o
}

/// What a brain sees, all in its own frame of reference.
pub fn features(w: &World, i: usize, mem: &[f32; N_MEM], x: &mut [f32; N_IN]) {
    let me = &w.cars[i];
    let f = me.fwd();
    let r = f.perp();
    x[0] = me.vel.dot(f) / 15.0;
    x[1] = me.vel.dot(r) / 10.0;
    x[2] = me.omega / 4.0;
    x[3] = if me.turbo_cd <= 0.0 { 1.0 } else { -me.turbo_cd / TURBO_COOLDOWN };
    x[4] = if me.turbo_time > 0.0 { 1.0 } else { 0.0 };
    x[5] = me.hp / 100.0;
    x[6] = (me.spin_out * 2.0).min(1.5);
    let pr = me.pos.len();
    x[7] = ((w.arena_r - pr) / 10.0).clamp(0.0, 2.5);
    if pr > 1e-3 {
        let o = me.pos * (1.0 / pr);
        x[8] = o.dot(f);
        x[9] = o.dot(r);
    }
    x[10] = (1.0 - w.arena_r / w.arena_r0) * 2.0;
    x[11] = w.time / ROUND_MAX;

    // K nearest living rivals, nearest first (ties: lower index first).
    let mut near = [(f32::INFINITY, usize::MAX); K_ENEMIES];
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive {
            continue;
        }
        let d2 = (c.pos - me.pos).len2();
        if d2 < near[K_ENEMIES - 1].0 {
            let mut k = K_ENEMIES - 1;
            near[k] = (d2, j);
            while k > 0 && near[k].0 < near[k - 1].0 {
                near.swap(k, k - 1);
                k -= 1;
            }
        }
    }
    for (k, &(d2, j)) in near.iter().enumerate() {
        if j == usize::MAX {
            continue;
        }
        let base = N_SELF + k * PER_ENEMY;
        let c = &w.cars[j];
        let d = c.pos - me.pos;
        let dist = d2.sqrt().max(1e-3);
        let u = d * (1.0 / dist);
        let cf = c.fwd();
        let rv = c.vel - me.vel;
        x[base] = 1.0;
        x[base + 1] = dist / 20.0;
        x[base + 2] = u.dot(f);
        x[base + 3] = u.dot(r);
        x[base + 4] = cf.dot(f);
        x[base + 5] = cf.dot(r);
        x[base + 6] = rv.dot(f) / 15.0;
        x[base + 7] = rv.dot(r) / 15.0;
        x[base + 8] = -cf.dot(u); // 1.0 = their bumper is pointed straight at me
        x[base + 9] = c.hp / 100.0;
        x[base + 10] = if c.turbo_cd <= 0.0 { 1.0 } else { 0.0 };
    }
    x[N_SELF + K_ENEMIES * PER_ENEMY..].copy_from_slice(mem);
}

/// Standard normal via Box-Muller on libm (deterministic everywhere).
pub fn gauss(rng: &mut Rng) -> f32 {
    let u1 = rng.f32().max(1e-7);
    let u2 = rng.f32();
    libm::sqrtf(-2.0 * libm::logf(u1)) * cos(core::f32::consts::TAU * u2)
}

/// A fresh random brain: scaled Gaussian weights, zero biases, slight urge to drive.
pub fn random_genome(seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed, 0xB4A1);
    let mut w = Vec::with_capacity(N_PARAMS);
    for (ni, no) in [(N_IN, H1), (H1, H2), (H2, N_OUT)] {
        let scale = 1.0 / libm::sqrtf(ni as f32);
        for _ in 0..ni * no {
            w.push(gauss(&mut rng) * scale);
        }
        w.extend(core::iter::repeat_n(0.0, no));
    }
    w[THROTTLE_BIAS] = 0.6;
    w
}

/// Child = parent + sigma * N(0, 1) on every weight, from a recorded seed.
pub fn mutate(parent: &[f32], seed: u64, sigma: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed, 0xA11CE);
    parent.iter().map(|&p| p + sigma * gauss(&mut rng)).collect()
}
