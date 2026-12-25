//! Next-generation driver: entity attention + GRU memory (~32k parameters).
//!
//! Where the MLP sees the 4 nearest rivals through fixed slots, this brain sees
//! every rival in sight, every puck in flight and the visible pickups as a set of
//! tokens. One query from the car's own state attends over them (2 heads, plus a
//! "nothing" slot so it can ignore everyone), and a GRU carries memory across
//! decisions (who already blasted, who is busy fighting someone else, ...).
//!
//!   ego (self 18 + rays 8 + opening 4) ─ embed ─┬─ query ─┐
//!   rivals / pucks / pickups ─ embed (per type) ─┴ keys, values ─ attention ─┐
//!   [ego embedding, attention 2×16] ─ mix 64 ─ GRU 64 ─ throttle, steer, turbo, item, blast
//!
//! The layout mirrors PyTorch (nn.Linear weights as [out][in], nn.GRU gate order
//! r, z, n) so weights trained there load unchanged. Determinism: fixed
//! summation order, no fused multiply-add, and every exp/tanh goes through libm,
//! so native and WASM produce bit-identical decisions.

use crate::brain::{N_GAP, N_RAYS, N_SELF, PER_ENEMY, enemy_feats, gap_feats, ray_feats, self_feats};
use crate::math::*;
use crate::rng::Rng;
use crate::world::{Input, PUCK_SPEED, SIGHT, World};

pub const D: usize = 24; // token embedding
pub const HEADS: usize = 2;
pub const DK: usize = 12; // query/key per head
pub const DV: usize = 16; // value per head
pub const HID: usize = 64; // mix layer and GRU state
pub const N_ACT: usize = 5;

pub const N_EGO: usize = N_SELF + N_RAYS + N_GAP; // 30
pub const N_CAR: usize = PER_ENEMY; // 14
pub const N_PUCK: usize = 7;
pub const N_PICK: usize = 6;
pub const MAX_CARS: usize = 11;
pub const MAX_PUCKS: usize = 6;
pub const MAX_PICKS: usize = 3;
pub const MAX_TOK: usize = MAX_CARS + MAX_PUCKS + MAX_PICKS;

const fn lin(i: usize, o: usize) -> usize {
    i * o + o
}
// Parameter blocks, in order.
const O_EGO: usize = 0;
const O_CAR: usize = O_EGO + lin(N_EGO, D);
const O_PUCK: usize = O_CAR + lin(N_CAR, D);
const O_PICK: usize = O_PUCK + lin(N_PUCK, D);
const O_Q: usize = O_PICK + lin(N_PICK, D); // [HEADS*DK][D], no bias
const O_K: usize = O_Q + HEADS * DK * D;
const O_V: usize = O_K + HEADS * DK * D; // [HEADS*DV][D], no bias
const O_MIX: usize = O_V + HEADS * DV * D;
const N_MIX_IN: usize = D + HEADS * DV;
const O_GRU: usize = O_MIX + lin(N_MIX_IN, HID); // W_ih [3H][H], W_hh [3H][H], b_ih [3H], b_hh [3H]
const O_OUT: usize = O_GRU + 2 * 3 * HID * HID + 2 * 3 * HID;
pub const N_PARAMS: usize = O_OUT + lin(HID, N_ACT);

/// Decide every this many ticks (staggered across cars): 15 Hz. Half the MLP's
/// rate, which keeps a lobby of these brains affordable on CPU (and in the browser).
pub const THINK_EVERY: u32 = 4;

#[derive(Clone, Debug)]
pub struct AttnBrain {
    pub w: Vec<f32>,
    pub h: [f32; HID],
    pub last: Input,
    pub every: u32,
    /// Attention weights of the last decision (head-averaged, per token), for overlays.
    pub focus: Vec<(u8, u16, f32)>,
}

impl AttnBrain {
    pub fn new(w: Vec<f32>) -> Self {
        assert_eq!(w.len(), N_PARAMS, "attention genome has wrong length");
        AttnBrain { w, h: [0.0; HID], last: Input::default(), every: THINK_EVERY, focus: Vec::new() }
    }

    pub fn think(&mut self, world: &World, i: usize) -> Input {
        if world.tick % self.every != (i as u32) % self.every {
            return self.last;
        }
        let mut obs = Obs::default();
        observe(world, i, &mut obs);
        let out = self.forward(&obs);
        self.last = Input { throttle: tanh(out[0]), steer: tanh(out[1]), turbo: out[2] > 0.0, use_item: out[3] > 0.0, blast: out[4] > 0.0, signal: 0.0, sw: [false; 2] };
        self.last
    }

    /// One decision: updates the GRU state and returns the 5 raw action outputs.
    pub fn forward(&mut self, obs: &Obs) -> [f32; N_ACT] {
        let w = &self.w;
        let mut ego = [0f32; D];
        linear(&w[O_EGO..O_CAR], &obs.ego, &mut ego, true);

        // Embed every token with its type's layer.
        let n = obs.n_tok;
        let mut emb = [[0f32; D]; MAX_TOK];
        for t in 0..n {
            let (kind, f) = (obs.kind[t], &obs.feat[t]);
            match kind {
                0 => linear(&w[O_CAR..O_PUCK], &f[..N_CAR], &mut emb[t], true),
                1 => linear(&w[O_PUCK..O_PICK], &f[..N_PUCK], &mut emb[t], true),
                _ => linear(&w[O_PICK..O_Q], &f[..N_PICK], &mut emb[t], true),
            }
        }

        // Attention from the ego query; slot 0 is "nothing" (score 0, value 0).
        let mut ctx = [0f32; HEADS * DV];
        let scale = 1.0 / (DK as f32).sqrt();
        self.focus.clear();
        let mut avg = [0f32; MAX_TOK];
        for hd in 0..HEADS {
            let mut q = [0f32; DK];
            matvec(&w[O_Q + hd * DK * D..O_Q + (hd + 1) * DK * D], &ego, &mut q);
            let mut score = [0f32; MAX_TOK + 1];
            let mut vals = [[0f32; DV]; MAX_TOK];
            let mut mx = 0.0f32; // the null slot's score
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
            score[0] = z;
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

        // GRU (PyTorch semantics).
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

/// What the brain senses at one decision.
#[derive(Clone)]
pub struct Obs {
    pub ego: [f32; N_EGO],
    pub n_tok: usize,
    /// 0 = rival car, 1 = puck, 2 = pickup.
    pub kind: [u8; MAX_TOK],
    /// Car index / puck slot / pickup slot, for overlays.
    pub id: [u16; MAX_TOK],
    pub feat: [[f32; N_CAR]; MAX_TOK],
}

impl Default for Obs {
    fn default() -> Self {
        Obs { ego: [0.0; N_EGO], n_tok: 0, kind: [0; MAX_TOK], id: [0; MAX_TOK], feat: [[0.0; N_CAR]; MAX_TOK] }
    }
}

pub fn observe(w: &World, i: usize, o: &mut Obs) {
    self_feats(w, i, &mut o.ego[..N_SELF]);
    ray_feats(w, i, &mut o.ego[N_SELF..N_SELF + N_RAYS]);
    gap_feats(w, i, &mut o.ego[N_SELF + N_RAYS..]);
    let me = &w.cars[i];
    let f = me.fwd();
    let r = f.perp();

    // Every rival in sight, in seat order.
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive {
            continue;
        }
        let d2 = (c.pos - me.pos).len2();
        if d2 > SIGHT * SIGHT || !w.los(me.pos, c.pos) {
            continue;
        }
        let t = o.n_tok;
        o.kind[t] = 0;
        o.id[t] = j as u16;
        enemy_feats(me, c, d2, &mut o.feat[t]);
        o.n_tok += 1;
    }

    // Pucks in flight, nearest first (they fly through sight lines: no LOS test).
    let mut pk: [(f32, usize); MAX_PUCKS] = [(f32::INFINITY, usize::MAX); MAX_PUCKS];
    for (k, p) in w.pucks.iter().enumerate() {
        let d2 = (p.pos - me.pos).len2();
        if d2 > SIGHT * SIGHT || d2 >= pk[MAX_PUCKS - 1].0 {
            continue;
        }
        let mut s = MAX_PUCKS - 1;
        pk[s] = (d2, k);
        while s > 0 && pk[s].0 < pk[s - 1].0 {
            pk.swap(s, s - 1);
            s -= 1;
        }
    }
    for &(d2, k) in &pk {
        if k == usize::MAX {
            break;
        }
        let p = &w.pucks[k];
        let dist = d2.sqrt().max(1e-3);
        let u = (p.pos - me.pos) * (1.0 / dist);
        let rv = p.vel - me.vel;
        let t = o.n_tok;
        o.kind[t] = 1;
        o.id[t] = k as u16;
        o.feat[t][..N_PUCK].copy_from_slice(&[dist / 20.0, u.dot(f), u.dot(r), rv.dot(f) / PUCK_SPEED, rv.dot(r) / PUCK_SPEED, if p.owner == i { 1.0 } else { 0.0 }, 1.0]);
        o.n_tok += 1;
    }

    // Visible pickups, nearest first.
    let mut pc: [(f32, usize); MAX_PICKS] = [(f32::INFINITY, usize::MAX); MAX_PICKS];
    for (k, p) in w.pickups.iter().enumerate() {
        let d2 = (p.pos - me.pos).len2();
        if d2 > SIGHT * SIGHT || d2 >= pc[MAX_PICKS - 1].0 || !w.los(me.pos, p.pos) {
            continue;
        }
        let mut s = MAX_PICKS - 1;
        pc[s] = (d2, k);
        while s > 0 && pc[s].0 < pc[s - 1].0 {
            pc.swap(s, s - 1);
            s -= 1;
        }
    }
    for &(d2, k) in &pc {
        if k == usize::MAX {
            break;
        }
        let p = &w.pickups[k];
        let dist = d2.sqrt().max(1e-3);
        let u = (p.pos - me.pos) * (1.0 / dist);
        let t = o.n_tok;
        o.kind[t] = 2;
        o.id[t] = k as u16;
        o.feat[t][..N_PICK].copy_from_slice(&[dist / 20.0, u.dot(f), u.dot(r), 0.0, 0.0, 0.0]);
        o.feat[t][2 + p.kind as usize] = 1.0;
        o.n_tok += 1;
    }
}

#[inline]
pub(crate) fn act(x: f32) -> f32 {
    x / (1.0 + x.abs())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(0.0 - x))
}

/// Dot product with four independent accumulators in a fixed order.
#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n4 = a.len() / 4 * 4;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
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

/// out = W x (W stored [out][in]).
#[inline]
pub(crate) fn matvec(wm: &[f32], x: &[f32], out: &mut [f32]) {
    let ni = x.len();
    for (o, y) in out.iter_mut().enumerate() {
        *y = dot(&wm[o * ni..(o + 1) * ni], x);
    }
}

/// out = act?(W x + b), W [out][in] followed by b [out].
#[inline]
pub(crate) fn linear(w: &[f32], x: &[f32], out: &mut [f32], activate: bool) {
    let ni = x.len();
    let no = out.len();
    matvec(&w[..ni * no], x, out);
    for o in 0..no {
        let v = out[o] + w[ni * no + o];
        out[o] = if activate { act(v) } else { v };
    }
}

/// Untrained weights (fan-in scaled Gaussian), for benchmarks and parity tests.
pub fn random_weights(seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed, 0xa77e);
    let mut w = vec![0f32; N_PARAMS];
    let blocks: [(usize, usize, usize, bool); 10] = [
        (O_EGO, N_EGO, D, true),
        (O_CAR, N_CAR, D, true),
        (O_PUCK, N_PUCK, D, true),
        (O_PICK, N_PICK, D, true),
        (O_Q, D, HEADS * DK, false),
        (O_K, D, HEADS * DK, false),
        (O_V, D, HEADS * DV, false),
        (O_MIX, N_MIX_IN, HID, true),
        (O_GRU, HID, 6 * HID, false), // W_ih and W_hh together; biases stay 0
        (O_OUT, HID, N_ACT, true),
    ];
    for (off, ni, no, _bias) in blocks {
        let s = 1.0 / (ni as f32).sqrt();
        for k in 0..ni * no {
            w[off + k] = crate::brain::gauss(&mut rng) * s;
        }
    }
    // A nudge to drive forward, like gen-0 MLPs.
    w[N_PARAMS - N_ACT] = 0.5;
    w
}
