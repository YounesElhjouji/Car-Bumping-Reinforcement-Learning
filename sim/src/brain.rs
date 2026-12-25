//! Evolvable driver: a small MLP (95 -> 32 -> 16 -> 9) with 4 recurrent memory
//! cells, so a brain can learn timing (feints, saving turbo) and not just reflexes.
//!
//! Senses (season 2): its own state, 8 depth rays (walls and obstacles), the 4
//! nearest enemies it can actually see (obstacles block sight), the nearest
//! visible pickup and the nearest opening in the wall (a way to fall out, or to
//! push someone out). Outputs: throttle, steer, turbo, use item, blast, memory.
//!
//! Determinism: fixed summation order, softsign activation (no transcendental),
//! Rust never fuses mul+add. Native and WASM compute bit-identical outputs.

use crate::math::*;
use crate::rng::Rng;
use crate::world::{BLASTS, Car, Input, ITEM_PUCK, ITEM_SHIELD, REGEN_DELAY, ROUND_MAX, SIGHT, TURBO_COST, World};

pub const K_ENEMIES: usize = 4;
pub const PER_ENEMY: usize = 14;
pub const N_SELF: usize = 18;
pub const N_RAYS: usize = 8;
pub const RAY_RANGE: f32 = 16.0;
pub const N_PICKUP: usize = 7;
/// Nearest opening in the wall: present, distance, direction (fwd, right).
pub const N_GAP: usize = 4;
pub const N_MEM: usize = 4;
pub const N_IN: usize = N_SELF + N_RAYS + K_ENEMIES * PER_ENEMY + N_PICKUP + N_GAP + N_MEM;
pub const H1: usize = 32;
pub const H2: usize = 16;
pub const N_ACT: usize = 5;
pub const N_OUT: usize = N_ACT + N_MEM;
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
        self.mem.copy_from_slice(&out[N_ACT..N_ACT + N_MEM]);
        self.last = Input { throttle: out[0], steer: out[1], turbo: out[2] > 0.3, use_item: out[3] > 0.3, blast: out[4] > 0.6, signal: 0.0, sw: [false; 2] };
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
    self_feats(w, i, &mut x[..N_SELF]);
    ray_feats(w, i, &mut x[N_SELF..N_SELF + N_RAYS]);

    // K nearest living rivals it can see, nearest first (ties: lower index first).
    let me = &w.cars[i];
    let mut near = [(f32::INFINITY, usize::MAX); K_ENEMIES];
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive {
            continue;
        }
        let d2 = (c.pos - me.pos).len2();
        if d2 >= near[K_ENEMIES - 1].0 || d2 > SIGHT * SIGHT || !w.los(me.pos, c.pos) {
            continue;
        }
        let mut k = K_ENEMIES - 1;
        near[k] = (d2, j);
        while k > 0 && near[k].0 < near[k - 1].0 {
            near.swap(k, k - 1);
            k -= 1;
        }
    }
    let e0 = N_SELF + N_RAYS;
    for (k, &(d2, j)) in near.iter().enumerate() {
        if j == usize::MAX {
            continue;
        }
        let base = e0 + k * PER_ENEMY;
        enemy_feats(me, &w.cars[j], d2, &mut x[base..base + PER_ENEMY]);
    }

    // Nearest pickup in sight.
    let p0 = e0 + K_ENEMIES * PER_ENEMY;
    let mut best = (f32::INFINITY, usize::MAX);
    for (k, p) in w.pickups.iter().enumerate() {
        let d2 = (p.pos - me.pos).len2();
        if d2 < best.0 && d2 < SIGHT * SIGHT && w.los(me.pos, p.pos) {
            best = (d2, k);
        }
    }
    if best.1 != usize::MAX {
        let p = &w.pickups[best.1];
        let f = me.fwd();
        let r = f.perp();
        let d = p.pos - me.pos;
        let dist = best.0.sqrt().max(1e-3);
        let u = d * (1.0 / dist);
        x[p0] = 1.0;
        x[p0 + 1] = dist / 20.0;
        x[p0 + 2] = u.dot(f);
        x[p0 + 3] = u.dot(r);
        x[p0 + 3 + p.kind as usize] = 1.0;
    }

    let g0 = p0 + N_PICKUP;
    gap_feats(w, i, &mut x[g0..g0 + N_GAP]);
    x[N_IN - N_MEM..].copy_from_slice(mem);
}

/// Own state: N_SELF values.
pub fn self_feats(w: &World, i: usize, x: &mut [f32]) {
    let me = &w.cars[i];
    let f = me.fwd();
    let r = f.perp();
    x[0] = me.vel.dot(f) / 15.0;
    x[1] = me.vel.dot(r) / 10.0;
    x[2] = me.omega / 4.0;
    x[3] = me.energy;
    x[4] = if me.turbo_time > 0.0 { 1.0 } else { 0.0 };
    x[5] = me.hp / 100.0;
    x[6] = (me.spin_out * 2.0).min(1.5);
    x[7] = if me.stun > 0.0 { 1.0 } else { 0.0 };
    x[8] = if me.shield > 0.0 { 1.0 } else { 0.0 };
    x[9] = if me.item == ITEM_PUCK { 1.0 } else { 0.0 };
    x[10] = if me.item == ITEM_SHIELD { 1.0 } else { 0.0 };
    x[11] = me.blasts as f32 / BLASTS as f32;
    x[12] = (me.since_hit / REGEN_DELAY).min(1.5);
    let pr = me.pos.len();
    x[13] = ((w.arena_r - pr) / 10.0).clamp(0.0, 2.5);
    if pr > 1e-3 {
        let o = me.pos * (1.0 / pr);
        x[14] = o.dot(f);
        x[15] = o.dot(r);
    }
    x[16] = (1.0 - w.arena_r / w.arena_r0) * 2.0;
    x[17] = w.time / ROUND_MAX;
}

/// Depth rays at 45° steps around the car: 1 = touching, 0 = clear for RAY_RANGE.
pub fn ray_feats(w: &World, i: usize, x: &mut [f32]) {
    let me = &w.cars[i];
    let f = me.fwd();
    let r = f.perp();
    for k in 0..N_RAYS {
        let a = k as f32 * (core::f32::consts::TAU / N_RAYS as f32);
        let d = f * cos(a) + r * sin(a);
        x[k] = 1.0 - w.ray(me.pos, d, RAY_RANGE) / RAY_RANGE;
    }
}

/// One rival `c` as seen from `me` (d2 = squared distance): PER_ENEMY values.
pub fn enemy_feats(me: &Car, c: &Car, d2: f32, x: &mut [f32]) {
    let f = me.fwd();
    let r = f.perp();
    let d = c.pos - me.pos;
    let dist = d2.sqrt().max(1e-3);
    let u = d * (1.0 / dist);
    let cf = c.fwd();
    let rv = c.vel - me.vel;
    x[0] = 1.0;
    x[1] = dist / 20.0;
    x[2] = u.dot(f);
    x[3] = u.dot(r);
    x[4] = cf.dot(f);
    x[5] = cf.dot(r);
    x[6] = rv.dot(f) / 15.0;
    x[7] = rv.dot(r) / 15.0;
    x[8] = -cf.dot(u); // 1.0 = their bumper is pointed straight at me
    x[9] = c.hp / 100.0;
    x[10] = if c.energy >= TURBO_COST { 1.0 } else { 0.0 };
    x[11] = if c.item == ITEM_PUCK { 1.0 } else if c.item == ITEM_SHIELD { -1.0 } else { 0.0 };
    x[12] = if c.shield > 0.0 { 1.0 } else if c.stun > 0.0 { -1.0 } else { 0.0 };
    x[13] = c.blasts as f32 / BLASTS as f32;
}

/// Nearest opening: the middle of its doorway on the (current) wall. N_GAP values.
pub fn gap_feats(w: &World, i: usize, x: &mut [f32]) {
    let me = &w.cars[i];
    let f = me.fwd();
    let r = f.perp();
    let mut bestg = (f32::INFINITY, V2::ZERO);
    let my_a = me.pos.angle();
    for g in &w.gaps {
        // Rev 0: the middle of the doorway. Rev 1+: its nearest point (openings are wide).
        let a = if w.rev == 0 { g.angle } else { g.angle + wrap_angle(my_a - g.angle).clamp(-g.half, g.half) };
        let c = V2::from_angle(a) * w.arena_r;
        let d2 = (c - me.pos).len2();
        if d2 < bestg.0 {
            bestg = (d2, c);
        }
    }
    if bestg.0.is_finite() {
        let d = bestg.1 - me.pos;
        let dist = bestg.0.sqrt().max(1e-3);
        let u = d * (1.0 / dist);
        x[0] = 1.0;
        x[1] = (dist / 20.0).min(3.0);
        x[2] = u.dot(f);
        x[3] = u.dot(r);
    }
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
    w[THROTTLE_BIAS + 4] = -1.0; // blasts are precious: start reluctant
    w
}

/// Child = parent + sigma * N(0, 1) on every weight, from a recorded seed.
pub fn mutate(parent: &[f32], seed: u64, sigma: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed, 0xA11CE);
    parent.iter().map(|&p| p + sigma * gauss(&mut rng)).collect()
}
