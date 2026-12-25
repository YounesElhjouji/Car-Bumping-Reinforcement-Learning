//! HEIST crew brain: entity attention + GRU memory, like attn.rs, but its world
//! is crews, loot and vaults.
//!
//!   ego (self, seat, clock, score, own vault, 8 rays) ─ embed ─┬─ query ─┐
//!   cars (crewmate or which rival crew, roof light, carrying?) ┐ │         │
//!   loot (value, where it sits, am I behind it?)               ├─ embed ── keys, values ─ attention ─┐
//!   vaults (whose, how much is banked)                         ┘                                     │
//!   [ego embedding, attention 2×16] ─ mix 64 ─ GRU 64 ─ throttle, steer, turbo, blast, roof light
//!
//! The roof light is an output with no built-in meaning: crewmates (and rivals)
//! see it as one number per car. Whatever it comes to mean, evolution decided.
//! Arms (rig.rs) came later. A brain may carry a tail of extra weights (N_ARMS in all): what its
//! own body looks like now and with each switch thrown, what its arms are touching, how other cars
//! are armed, and two outputs that throw the switches. A tail of zeros changes nothing, so every
//! older brain is also an arm-aware one that ignores its arms.
//! Same determinism rules as attn.rs (fixed summation order, libm math).

use crate::attn::{dot, linear, matvec, sigmoid};
use crate::brain::{N_RAYS, ray_feats};
use crate::heist::{ARENA_R, TIME};
use crate::math::*;
use crate::rig::reach8;
use crate::rng::Rng;
use crate::world::{Input, SIGHT, TURBO_COST, World};

pub const D: usize = 24;
pub const HEADS: usize = 2;
pub const DK: usize = 12;
pub const DV: usize = 16;
pub const HID: usize = 64;
pub const N_ACT: usize = 5;

pub const N_EGO: usize = 22 + N_RAYS; // 30
pub const N_HCAR: usize = 15;
pub const N_HLOOT: usize = 11;
pub const N_HVAULT: usize = 9;
pub const N_FEAT: usize = 15;
pub const MAX_CARS: usize = 15;
pub const MAX_LOOT: usize = crate::heist::MAX_LOOT;
pub const MAX_VAULTS: usize = crate::heist::MAX_CREWS;
pub const MAX_TOK: usize = MAX_CARS + MAX_LOOT + MAX_VAULTS;

const fn lin(i: usize, o: usize) -> usize {
    i * o + o
}
const O_EGO: usize = 0;
const O_CAR: usize = O_EGO + lin(N_EGO, D);
const O_LOOT: usize = O_CAR + lin(N_HCAR, D);
const O_VAULT: usize = O_LOOT + lin(N_HLOOT, D);
const O_Q: usize = O_VAULT + lin(N_HVAULT, D);
const O_K: usize = O_Q + HEADS * DK * D;
const O_V: usize = O_K + HEADS * DK * D;
const O_MIX: usize = O_V + HEADS * DV * D;
const N_MIX_IN: usize = D + HEADS * DV;
const O_GRU: usize = O_MIX + lin(N_MIX_IN, HID);
const O_OUT: usize = O_GRU + 2 * 3 * HID * HID + 2 * 3 * HID;
pub const N_PARAMS: usize = O_OUT + lin(HID, N_ACT);

/// The arm tail: own body -> ego embedding, other bodies -> car embedding, memory -> switches.
pub const X_EGO: usize = 47;
pub const X_CAR: usize = 6;
const T_EGO: usize = 0;
const T_CAR: usize = T_EGO + X_EGO * D;
const T_OUT: usize = T_CAR + X_CAR * D;
pub const N_TAIL: usize = T_OUT + lin(HID, 2);
pub const N_ARMS: usize = N_PARAMS + N_TAIL;

/// Any brain with an arm tail: zeros, and switches that lean towards off.
pub fn grow(mut w: Vec<f32>) -> Vec<f32> {
    if w.len() == N_PARAMS {
        w.resize(N_ARMS, 0.0);
        w[N_ARMS - 2] = -0.2;
        w[N_ARMS - 1] = -0.2;
    }
    w
}

/// 15 Hz, staggered across cars.
pub const THINK_EVERY: u32 = 4;

#[derive(Clone, Debug)]
pub struct HBrain {
    pub w: Vec<f32>,
    pub h: [f32; HID],
    pub last: Input,
    /// Attention of the last decision (kind 0 car / 1 loot / 2 vault, id, weight), for overlays.
    pub focus: Vec<(u8, u16, f32)>,
}

#[derive(Clone)]
pub struct Obs {
    pub ego: [f32; N_EGO],
    pub n_tok: usize,
    pub kind: [u8; MAX_TOK],
    pub id: [u16; MAX_TOK],
    pub feat: [[f32; N_FEAT]; MAX_TOK],
    /// Bodies: this car's, and each car token's. Only filled for brains with an arm tail.
    pub body: [f32; X_EGO],
    pub armed: [[f32; X_CAR]; MAX_CARS],
}

impl Default for Obs {
    fn default() -> Self {
        Obs { ego: [0.0; N_EGO], n_tok: 0, kind: [0; MAX_TOK], id: [0; MAX_TOK], feat: [[0.0; N_FEAT]; MAX_TOK], body: [0.0; X_EGO], armed: [[0.0; X_CAR]; MAX_CARS] }
    }
}

impl HBrain {
    pub fn new(w: Vec<f32>) -> Self {
        assert!(w.len() == N_PARAMS || w.len() == N_ARMS, "heist genome has wrong length");
        HBrain { w, h: [0.0; HID], last: Input::default(), focus: Vec::new() }
    }

    pub fn think(&mut self, world: &World, i: usize) -> Input {
        if world.tick % THINK_EVERY != (i as u32) % THINK_EVERY {
            return self.last;
        }
        let mut obs = Obs::default();
        observe(world, i, &mut obs);
        let tail = self.w.len() == N_ARMS && world.rig.is_some();
        if tail {
            observe_arms(world, i, &mut obs);
        }
        let out = self.forward(&obs, tail);
        let sw = if tail {
            let mut s = [0f32; 2];
            linear(&self.w[N_PARAMS + T_OUT..], &self.h, &mut s, false);
            [s[0] > 0.0, s[1] > 0.0]
        } else {
            [false; 2]
        };
        self.last = Input { throttle: tanh(out[0]), steer: tanh(out[1]), turbo: out[2] > 0.0, use_item: false, blast: out[3] > 0.0, signal: tanh(out[4]), sw };
        self.last
    }

    pub fn forward(&mut self, obs: &Obs, tail: bool) -> [f32; N_ACT] {
        let w = &self.w;
        let mut ego = [0f32; D];
        linear(&w[O_EGO..O_CAR], &obs.ego, &mut ego, !tail);
        if tail {
            add_tanh(&w[N_PARAMS + T_EGO..N_PARAMS + T_CAR], &obs.body, &mut ego);
        }
        let n = obs.n_tok;
        let mut emb = [[0f32; D]; MAX_TOK];
        for t in 0..n {
            let f = &obs.feat[t];
            match obs.kind[t] {
                0 => {
                    linear(&w[O_CAR..O_LOOT], &f[..N_HCAR], &mut emb[t], !tail);
                    if tail {
                        add_tanh(&w[N_PARAMS + T_CAR..N_PARAMS + T_OUT], &obs.armed[t], &mut emb[t]);
                    }
                }
                1 => linear(&w[O_LOOT..O_VAULT], &f[..N_HLOOT], &mut emb[t], true),
                _ => linear(&w[O_VAULT..O_Q], &f[..N_HVAULT], &mut emb[t], true),
            }
        }
        let mut ctx = [0f32; HEADS * DV];
        let scale = 1.0 / (DK as f32).sqrt();
        self.focus.clear();
        let mut avg = [0f32; MAX_TOK];
        for hd in 0..HEADS {
            let mut q = [0f32; DK];
            matvec(&w[O_Q + hd * DK * D..O_Q + (hd + 1) * DK * D], &ego, &mut q);
            let mut score = [0f32; MAX_TOK + 1];
            let mut vals = [[0f32; DV]; MAX_TOK];
            let mut mx = 0.0f32;
            for t in 0..n {
                let mut k = [0f32; DK];
                matvec(&w[O_K + hd * DK * D..O_K + (hd + 1) * DK * D], &emb[t], &mut k);
                matvec(&w[O_V + hd * DV * D..O_V + (hd + 1) * DV * D], &emb[t], &mut vals[t]);
                let s = dot(&q, &k) * scale;
                score[t + 1] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut z = exp(0.0 - mx);
            for t in 0..n {
                let e = exp(score[t + 1] - mx);
                score[t + 1] = e;
                z += e;
            }
            let inv = 1.0 / z;
            for t in 0..n {
                let a = score[t + 1] * inv;
                avg[t] += a * (1.0 / HEADS as f32);
                for v in 0..DV {
                    ctx[hd * DV + v] += a * vals[t][v];
                }
            }
        }
        for t in 0..n {
            self.focus.push((obs.kind[t], obs.id[t], avg[t]));
        }
        let mut xin = [0f32; N_MIX_IN];
        xin[..D].copy_from_slice(&ego);
        xin[D..].copy_from_slice(&ctx);
        let mut mix = [0f32; HID];
        linear(&w[O_MIX..O_GRU], &xin, &mut mix, true);
        let wih = &w[O_GRU..O_GRU + 3 * HID * HID];
        let whh = &w[O_GRU + 3 * HID * HID..O_GRU + 6 * HID * HID];
        let bih = &w[O_GRU + 6 * HID * HID..O_GRU + 6 * HID * HID + 3 * HID];
        let bhh = &w[O_GRU + 6 * HID * HID + 3 * HID..O_OUT];
        let mut gi = [0f32; 3 * HID];
        let mut gh = [0f32; 3 * HID];
        matvec(wih, &mix, &mut gi);
        matvec(whh, &self.h, &mut gh);
        let mut hn = [0f32; HID];
        for k in 0..HID {
            let r = sigmoid((gi[k] + bih[k]) + (gh[k] + bhh[k]));
            let zg = sigmoid((gi[HID + k] + bih[HID + k]) + (gh[HID + k] + bhh[HID + k]));
            let nn = tanh((gi[2 * HID + k] + bih[2 * HID + k]) + r * (gh[2 * HID + k] + bhh[2 * HID + k]));
            hn[k] = (1.0 - zg) * nn + zg * self.h[k];
        }
        self.h = hn;
        let mut out = [0f32; N_ACT];
        linear(&w[O_OUT..], &self.h, &mut out, false);
        out
    }
}

/// y = tanh(y + M x).
fn add_tanh(m: &[f32], x: &[f32], y: &mut [f32]) {
    let mut e = [0f32; D];
    matvec(m, x, &mut e);
    for (a, b) in y.iter_mut().zip(&e) {
        *a = tanh(*a + b);
    }
}

/// Own body and everyone else's, as far as an arm-aware brain sees them (after `observe`).
fn observe_arms(w: &World, i: usize, o: &mut Obs) {
    let r = w.rig.as_ref().unwrap();
    let (b, p) = (&r.rbs[i], &r.plans[i]);
    let e = &mut o.body;
    let now = reach8(b);
    for k in 0..8 {
        e[k] = now[k] / 3.0;
        e[8 + k] = p.rest[k] / 3.0;
        e[16 + k] = p.one[k] / 3.0;
        e[24 + k] = p.two[k] / 3.0;
    }
    if let Some(g) = &b.g {
        // Each switch: have one, thrown, and how far the arms on it have really got.
        let mut far = [(0.0f32, 0.0f32); 2];
        for q in &b.beams {
            let x = &g.genes[q.gene as usize];
            if x.joint == crate::body::Joint::Weld {
                continue;
            }
            match x.trig {
                crate::body::Trig::Brain(c) => {
                    let c = c as usize & 1;
                    let span = x.b - x.a;
                    far[c].0 += if span.abs() > 0.05 { ((q.theta - x.a) / span).clamp(-0.5, 1.5) } else { 0.0 };
                    far[c].1 += 1.0;
                }
                crate::body::Trig::Touch => {
                    if q.on {
                        e[39] = 1.0;
                    }
                }
            }
        }
        for c in 0..2 {
            e[32 + 3 * c] = p.has[c] as u8 as f32;
            e[33 + 3 * c] = b.drive.sw[c] as u8 as f32;
            e[34 + 3 * c] = far[c].0 / far[c].1.max(1.0);
        }
    }
    e[38] = p.reflex as u8 as f32;
    let me = &w.cars[i];
    e[40] = me.mass - 1.0;
    e[41] = me.lite - 1.0;
    e[42] = (r.on_loot[i] != 0) as u8 as f32;
    e[43] = (r.on_car[i] != 0) as u8 as f32;
    for k in 0..3 {
        e[44 + k] = p.skins[k] / 5.0;
    }
    for t in 0..o.n_tok {
        if o.kind[t] != 0 {
            break;
        }
        let j = o.id[t] as usize;
        let x = &mut o.armed[t];
        let s = reach8(&r.rbs[j]);
        x[0] = s[0].max(s[1]).max(s[7]) / 3.0;
        x[1] = s[2] / 3.0;
        x[2] = s[4].max(s[3]).max(s[5]) / 3.0;
        x[3] = s[6] / 3.0;
        x[4] = (r.on_car[j] >> i & 1) as f32;
        x[5] = w.cars[j].mass - 1.0;
    }
}

pub fn observe(w: &World, i: usize, o: &mut Obs) {
    let h = w.heist.as_ref().expect("heist brain outside a heist");
    let me = &w.cars[i];
    let f = me.fwd();
    let r = f.perp();
    let k = me.crew as usize;
    let nk = h.crews;
    let rel = |c: usize| (c + nk - k) % nk;
    let home = &h.vaults[k];
    let own = home.score as f32;
    let rival = h.vaults.iter().filter(|v| v.crew as usize != k).map(|v| v.score).max().unwrap_or(0) as f32;
    let polar = |p: V2| {
        let d = p - me.pos;
        let dist = d.len().max(1e-3);
        let u = d * (1.0 / dist);
        (dist, u.dot(f), u.dot(r))
    };
    let e = &mut o.ego;
    e[0] = me.vel.dot(f) / 15.0;
    e[1] = me.vel.dot(r) / 15.0;
    e[2] = me.omega / 4.0;
    e[3] = me.hp / 100.0;
    e[4] = me.energy;
    e[5] = if me.energy >= TURBO_COST && me.turbo_cd <= 0.0 { 1.0 } else { 0.0 };
    e[6] = me.blasts as f32;
    e[7] = if me.spin_out > 0.0 { 1.0 } else { 0.0 };
    e[8] = 1.0 - w.time / TIME;
    e[9] = own / 10.0;
    e[10] = (own - rival) / 10.0;
    e[11] = if home.contains(me.pos, 0.0) { 1.0 } else { 0.0 };
    e[12] = if h.vaults.iter().any(|v| v.crew as usize != k && v.contains(me.pos, 0.0)) { 1.0 } else { 0.0 };
    let (d, a, b) = polar(home.mouth);
    e[13] = d / ARENA_R;
    e[14] = a;
    e[15] = b;
    let (d, a, b) = polar(home.inner);
    e[16] = d / ARENA_R;
    e[17] = a;
    e[18] = b;
    ray_feats(w, i, &mut e[19..19 + N_RAYS]);
    // Seat in the crew (the crew shares one brain; this is how roles can differ).
    e[19 + N_RAYS + (i % h.per).min(2)] = 1.0;

    // Every car in sight, in seat order.
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive || o.n_tok >= MAX_CARS {
            continue;
        }
        let d2 = (c.pos - me.pos).len2();
        if d2 > SIGHT * SIGHT || !w.los(me.pos, c.pos) {
            continue;
        }
        let (dist, a, b) = polar(c.pos);
        let u = (c.pos - me.pos) * (1.0 / dist);
        let cf = c.fwd();
        let rv = c.vel - me.vel;
        let t = o.n_tok;
        let x = &mut o.feat[t];
        x[0] = dist / 20.0;
        x[1] = a;
        x[2] = b;
        x[3] = cf.dot(f);
        x[4] = cf.dot(r);
        x[5] = rv.dot(f) / 15.0;
        x[6] = rv.dot(r) / 15.0;
        x[7] = -cf.dot(u);
        x[8] = c.hp / 100.0;
        x[9 + rel(c.crew as usize)] = 1.0;
        x[13] = c.signal;
        x[14] = if h.loot.iter().any(|l| l.touchers & (1 << j) != 0) { 1.0 } else { 0.0 };
        o.kind[t] = 0;
        o.id[t] = j as u16;
        o.n_tok += 1;
    }
    // Loot in sight (vault walls hide what's banked from outside, except through the mouth).
    let n_cars = o.n_tok;
    for (li, l) in h.loot.iter().enumerate() {
        if o.n_tok >= n_cars + MAX_LOOT {
            break;
        }
        let d2 = (l.pos - me.pos).len2();
        if d2 > SIGHT * SIGHT || !w.los(me.pos, l.pos) {
            continue;
        }
        let (dist, a, b) = polar(l.pos);
        let u = (l.pos - me.pos) * (1.0 / dist);
        let rv = l.vel - me.vel;
        let lm = home.mouth - l.pos;
        let t = o.n_tok;
        let x = &mut o.feat[t];
        x[0] = dist / 20.0;
        x[1] = a;
        x[2] = b;
        x[3] = rv.dot(f) / 15.0;
        x[4] = rv.dot(r) / 15.0;
        x[5] = l.value as f32 / 5.0;
        x[6] = if l.vault == k as i8 { 1.0 } else { 0.0 };
        x[7] = if l.vault >= 0 && l.vault != k as i8 { 1.0 } else { 0.0 };
        x[8] = lm.len() / ARENA_R;
        x[9] = u.dot(lm.norm_or(u)); // 1 = it sits between me and my vault
        x[10] = if l.touchers & (1 << i) != 0 { 1.0 } else { 0.0 };
        o.kind[t] = 1;
        o.id[t] = li as u16;
        o.n_tok += 1;
    }
    // Every vault (their locations and scores are common knowledge).
    for v in &h.vaults {
        let (dist, a, b) = polar(v.mouth);
        let t = o.n_tok;
        let x = &mut o.feat[t];
        x[0] = dist / ARENA_R;
        x[1] = a;
        x[2] = b;
        x[3] = (v.inner - me.pos).len() / ARENA_R;
        x[4 + rel(v.crew as usize)] = 1.0;
        x[8] = v.score as f32 / 10.0;
        o.kind[t] = 2;
        o.id[t] = v.crew as u16;
        o.n_tok += 1;
    }
}

/// Untrained weights (fan-in scaled Gaussian): the starting point of a crew.
pub fn random_weights(seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed, 0x4e15);
    let mut w = vec![0f32; N_PARAMS];
    let blocks: [(usize, usize, usize); 10] = [
        (O_EGO, N_EGO, D),
        (O_CAR, N_HCAR, D),
        (O_LOOT, N_HLOOT, D),
        (O_VAULT, N_HVAULT, D),
        (O_Q, D, HEADS * DK),
        (O_K, D, HEADS * DK),
        (O_V, D, HEADS * DV),
        (O_MIX, N_MIX_IN, HID),
        (O_GRU, HID, 6 * HID),
        (O_OUT, HID, N_ACT),
    ];
    for (off, ni, no) in blocks {
        let s = 1.0 / (ni as f32).sqrt();
        for k in 0..ni * no {
            w[off + k] = crate::brain::gauss(&mut rng) * s;
        }
    }
    w[N_PARAMS - N_ACT] = 0.5; // a nudge to drive forward
    w
}
