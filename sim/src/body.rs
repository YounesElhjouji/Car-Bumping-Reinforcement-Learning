//! Modular bodies: a hull plus a small tree of jointed beams.
//!
//! One primitive makes everything. A beam is a capsule welded or hinged to the hull (or to
//! the tip of another beam), with a length, a surface and TWO angles: where it rests and
//! where it goes when switched. A plough, a scoop, a hook, a claw, a spear, a barbed trap
//! and a flank guard are all the same part with different numbers, and one joint can turn
//! one of them into another mid-match. Nothing is priced: every metre of beam has mass, so
//! the cost of a part is that the car is slower, turns worse and may not fit its own vault.
//!
//! Contacts are solved together (sequential impulses), so shapes can really catch, wedge
//! and drag each other. Same maths kit as the rest of the sim: bit-identical in WASM.

use crate::math::*;
use crate::rng::Rng;
use crate::world::{DT, DRAG_LIN, DRAG_QUAD, ENGINE, BRAKE, REVERSE, GRIP_HEIST, INERTIA, PIVOT_TURN, TURN_RATE};
use core::f32::consts::PI;

pub const MAX_GENES: usize = 5;
/// Half thickness of a beam.
pub const BEAM_R: f32 = 0.17;
const HULL_AREA: f32 = 5.875; // the plain car (0.8, 0.95)
/// Most torque a joint can put out (an engine pushes with 26 at 1 m), and how fast it swings.
const T_MOTOR: f32 = 42.0;
const T_SNAP: f32 = 30.0;
const T_COCK: f32 = 8.0;
const MOTOR_W: f32 = 6.0;
const SNAP_W: f32 = 24.0;
const COCK_W: f32 = 1.4;
/// How heavy beams are: the one balance knob between nimble plain cars and well-armed slow ones.
const DENS: f32 = 0.6;
/// How far past its two angles a joint can be bent before it hits its stop.
const STOP: f32 = 0.25;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Joint {
    Weld,
    /// Driven both ways at a steady speed; strong.
    Motor,
    /// A sprung trap: slams to B, cranks slowly back to A.
    Snap,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Skin {
    Steel,
    Rubber,
    /// Teeth leaning to the root: things slide in along it, not back out.
    Barb,
    Slick,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Trig {
    Brain(u8),
    /// A reflex: anything touching the part (or what it carries) fires it.
    Touch,
}

#[derive(Clone, Copy, Debug)]
pub struct Gene {
    /// -1: on the hull; else on the tip of that earlier gene's beam.
    pub root: i8,
    /// Where on the hull: 0 = nose, PI = tail (mirrored genes go on both sides).
    pub at: f32,
    pub len: f32,
    /// Rest and switched angles, from the hull's outward normal (or the parent beam's line).
    pub a: f32,
    pub b: f32,
    pub joint: Joint,
    pub skin: Skin,
    pub trig: Trig,
    pub mirror: bool,
    /// The crew that invented it (-1: nobody yet). A stolen part keeps its inventor.
    pub from: i8,
}
#[derive(Clone, Debug)]
pub struct Genome {
    pub half: f32,
    pub r: f32,
    pub genes: Vec<Gene>,
}

#[derive(Clone, Copy, Debug)]
pub struct Beam {
    pub gene: u8,
    pub parent: i8,
    pub pivot: V2,
    pub base: f32,
    pub side: f32,
    pub theta: f32,
    pub on: bool,
    pub since: f32,
    /// Joint speed relative to its root (turning sense of the world), inverse inertia about
    /// the pivot (0 = welded), and this tick's motor: wanted speed, torque limit, impulse so far.
    pub w: f32,
    pub ii: f32,
    pub want: f32,
    pub tq: f32,
    pub jm: f32,
    /// Ends, in the hull's frame.
    pub p0: V2,
    pub p1: V2,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Drive {
    pub throttle: f32,
    pub steer: f32,
    pub sw: [bool; 2],
}

/// Anything that moves or stands: a car, a piece of loot, a wall (inv mass 0).
#[derive(Clone, Debug)]
pub struct Rb {
    pub pos: V2,
    pub vel: V2,
    pub ang: f32,
    pub w: f32,
    pub im: f32,
    pub ii: f32,
    pub g: Option<Genome>,
    pub beams: Vec<Beam>,
    pub fixed: Vec<(V2, V2, f32)>,
    /// Loot: ground friction. 0 for cars.
    pub fr: f32,
    pub drive: Drive,
    pub dealt: f32,
    pub taken: f32,
    pub reach: f32,
    /// Seconds until this car can be hurt again (one blow is one blow).
    pub hurt: f32,
}

fn rot(p: V2, a: f32) -> V2 {
    let (s, c) = (sin(a), cos(a));
    V2::new(p.x * c - p.y * s, p.x * s + p.y * c)
}

/// Point on a stadium's rim, and its outward normal, `at` round from the nose.
fn rim(half: f32, r: f32, at: f32) -> (V2, f32) {
    let d = V2::from_angle(at);
    // Walk the outline by direction: caps at both ends, flat flanks between.
    let k = (half + r) * d.x;
    if k.abs() <= half && d.y != 0.0 {
        return (V2::new(k, r * d.y.signum()), if d.y > 0.0 { PI * 0.5 } else { -PI * 0.5 });
    }
    let cx = half * d.x.signum();
    let y = (d.y * r).clamp(-r, r);
    let x = cx + (r * r - y * y).max(0.0).sqrt() * d.x.signum();
    let p = V2::new(x, y);
    (p, (p - V2::new(cx, 0.0)).angle())
}

impl Genome {
    /// As plain numbers (ten per part), for files and the browser; and back.
    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.genes.len() * 10);
        for x in &self.genes {
            let trig = match x.trig { Trig::Touch => -1.0, Trig::Brain(c) => c as f32 };
            v.extend_from_slice(&[x.root as f32, x.at, x.len, x.a, x.b, x.joint as u8 as f32, x.skin as u8 as f32, trig, x.mirror as u8 as f32, x.from as f32]);
        }
        v
    }

    pub fn from_f32(v: &[f32]) -> Genome {
        let mut g = Genome::plain();
        for (i, q) in v.chunks_exact(10).take(MAX_GENES).enumerate() {
            g.genes.push(Gene {
                root: (q[0] as i32).clamp(-1, i as i32 - 1) as i8,
                at: q[1].clamp(0.0, PI),
                len: q[2].clamp(0.2, 3.0),
                a: q[3].clamp(-2.6, 2.6),
                b: q[4].clamp(-2.6, 2.6),
                joint: [Joint::Weld, Joint::Motor, Joint::Snap][(q[5] as usize).min(2)],
                skin: [Skin::Steel, Skin::Rubber, Skin::Barb, Skin::Slick][(q[6] as usize).min(3)],
                trig: if q[7] < 0.0 { Trig::Touch } else { Trig::Brain(q[7] as u8 & 1) },
                mirror: q[8] > 0.5,
                from: q[9].clamp(-1.0, 100.0) as i8,
            });
        }
        g
    }

    pub fn plain() -> Genome {
        Genome { half: 0.8, r: 0.95, genes: vec![] }
    }

    pub fn random(rng: &mut Rng) -> Genome {
        let n = 1 + rng.below(4) as usize;
        let mut g = Genome { half: rng.range(0.45, 1.3), r: rng.range(0.7, 1.15), genes: vec![] };
        for i in 0..n.min(MAX_GENES) {
            g.genes.push(Genome::random_gene(rng, i));
        }
        g
    }

    fn random_gene(rng: &mut Rng, i: usize) -> Gene {
        Gene {
            root: if i > 0 && rng.f32() < 0.5 { rng.below(i as u32) as i8 } else { -1 },
            at: PI * { let u = rng.f32(); u * u.sqrt() },
            len: rng.range(0.5, 2.4),
            a: rng.range(-1.9, 1.9),
            b: rng.range(-1.9, 1.9),
            joint: [Joint::Weld, Joint::Motor, Joint::Motor, Joint::Snap][rng.below(4) as usize],
            skin: [Skin::Steel, Skin::Rubber, Skin::Barb, Skin::Slick][rng.below(4) as usize],
            trig: [Trig::Brain(0), Trig::Brain(1), Trig::Touch][rng.below(3) as usize],
            mirror: rng.f32() < 0.7,
            from: -1,
        }
    }

    /// Cut part `i` off, with everything growing on it.
    pub fn cut(&mut self, i: usize) {
        let n = self.genes.len();
        let mut gone = vec![false; n];
        gone[i] = true;
        for k in (i + 1)..n {
            gone[k] = self.genes[k].root >= 0 && gone[self.genes[k].root as usize];
        }
        let mut to = vec![-1i8; n];
        let mut out = vec![];
        for k in 0..n {
            if !gone[k] {
                to[k] = out.len() as i8;
                let mut g = self.genes[k];
                if g.root >= 0 {
                    g.root = to[g.root as usize];
                }
                out.push(g);
            }
        }
        self.genes = out;
    }

    /// Take part `i` of another body, whole (with what grows on it), and weld it on here.
    pub fn graft(&mut self, from: &Genome, i: usize) {
        let mut to = vec![-1i8; from.genes.len()];
        for k in i..from.genes.len() {
            let mut g = from.genes[k];
            if k != i && (g.root < 0 || to[g.root as usize] < 0) {
                continue;
            }
            if self.genes.len() >= MAX_GENES {
                return;
            }
            g.root = if k == i { -1 } else { to[g.root as usize] };
            to[k] = self.genes.len() as i8;
            self.genes.push(g);
        }
    }

    /// One heritable change: usually a nudge, sometimes a new part, a lost one, a doubled one or a swapped fitting.
    pub fn mutate(&self, rng: &mut Rng) -> Genome {
        let mut g = self.clone();
        let n = g.genes.len();
        let nudge = |rng: &mut Rng, x: f32, s: f32, lo: f32, hi: f32| (x + s * (rng.f32() + rng.f32() - 1.0)).clamp(lo, hi);
        let u = rng.f32();
        if n == 0 || (u < 0.12 && n < MAX_GENES) {
            g.genes.push(Genome::random_gene(rng, n));
        } else if u < 0.2 {
            g.cut(rng.below(n as u32) as usize);
        } else if u < 0.27 && n < MAX_GENES {
            // Doubled: a copy a little further round, free to drift.
            let mut x = g.genes[rng.below(n as u32) as usize];
            x.at = nudge(rng, x.at, 1.2, 0.0, PI);
            g.genes.push(x);
        } else if u < 0.45 {
            let i = rng.below(n as u32) as usize;
            let y = Genome::random_gene(rng, i);
            let x = &mut g.genes[i];
            match rng.below(5) {
                0 => x.joint = y.joint,
                1 => x.skin = y.skin,
                2 => x.trig = y.trig,
                3 => x.mirror = !x.mirror,
                _ => core::mem::swap(&mut x.a, &mut x.b),
            }
        } else {
            g.half = nudge(rng, g.half, 0.12, 0.45, 1.3);
            g.r = nudge(rng, g.r, 0.06, 0.7, 1.15);
            for x in &mut g.genes {
                x.at = nudge(rng, x.at, 0.25, 0.0, PI);
                x.len = nudge(rng, x.len, 0.3, 0.4, 2.6);
                x.a = nudge(rng, x.a, 0.35, -2.4, 2.4);
                x.b = nudge(rng, x.b, 0.35, -2.4, 2.4);
            }
        }
        g
    }

    /// The same body with every joint welded at its rest angle.
    pub fn frozen(&self) -> Genome {
        let mut g = self.clone();
        for x in &mut g.genes {
            x.joint = Joint::Weld;
            x.b = x.a;
        }
        g
    }

    /// The same hull, no parts.
    pub fn bare(&self) -> Genome {
        Genome { half: self.half, r: self.r, genes: vec![] }
    }

    pub fn build(&self, pos: V2, ang: f32) -> Rb {
        let mut beams: Vec<Beam> = Vec::new();
        // index of each gene's beams: [right side/only, left side]
        let mut ix: Vec<[i8; 2]> = Vec::new();
        for (gi, x) in self.genes.iter().enumerate() {
            let mut mine = [-1i8; 2];
            let mk = |parent: i8, pivot: V2, base: f32, side: f32| Beam {
                gene: gi as u8, parent, pivot, base, side, theta: x.a, on: false, since: 9.0, w: 0.0, ii: 0.0, want: 0.0, tq: 0.0, jm: 0.0,
                p0: V2::ZERO, p1: V2::ZERO,
            };
            if x.root < 0 {
                let (p, nrm) = rim(self.half, self.r, x.at);
                mine[0] = beams.len() as i8;
                beams.push(mk(-1, p, nrm, 1.0));
                if x.mirror {
                    mine[1] = beams.len() as i8;
                    beams.push(mk(-1, V2::new(p.x, -p.y), -nrm, -1.0));
                }
            } else {
                // A child grows on every copy of its parent; one mirrored on a single parent forks.
                let par = ix[x.root as usize];
                for (s, &pi) in par.iter().enumerate() {
                    if pi >= 0 {
                        let side = beams[pi as usize].side;
                        mine[s] = beams.len() as i8;
                        beams.push(mk(pi, V2::ZERO, 0.0, side));
                    }
                }
                if x.mirror && par[1] < 0 {
                    mine[1] = beams.len() as i8;
                    beams.push(mk(par[0], V2::ZERO, 0.0, -1.0));
                }
            }
            ix.push(mine);
        }
        let mut rb = Rb {
            pos, vel: V2::ZERO, ang, w: 0.0, im: 1.0, ii: 1.0 / INERTIA, g: Some(self.clone()), beams, fixed: vec![],
            fr: 0.0, drive: Drive::default(), dealt: 0.0, taken: 0.0, reach: self.half + self.r, hurt: 0.0,
        };
        rb.pose();
        rb.weigh();
        rb
    }

    pub fn beam_metres(&self) -> f32 {
        self.build(V2::ZERO, 0.0).beams.iter().map(|b| self.genes[b.gene as usize].len).sum()
    }
}

fn dens(s: Skin) -> f32 {
    DENS * match s {
        Skin::Steel => 0.11,
        Skin::Rubber => 0.08,
        Skin::Barb => 0.10,
        Skin::Slick => 0.09,
    }
}

impl Rb {
    pub fn loot(pos: V2, r: f32, mass: f32, fr: f32) -> Rb {
        Rb {
            pos, vel: V2::ZERO, ang: 0.0, w: 0.0, im: 1.0 / mass, ii: 0.0, g: None, beams: vec![],
            fixed: vec![(V2::ZERO, V2::ZERO, r)], fr, drive: Drive::default(), dealt: 0.0, taken: 0.0, reach: r, hurt: 0.0,
        }
    }
    pub fn walls(segs: &[(V2, V2, f32)]) -> Rb {
        let mut w = Rb::loot(V2::ZERO, 0.1, 1.0, 0.0);
        w.im = 0.0;
        w.fixed = segs.to_vec();
        w.reach = 1e6;
        w
    }
    pub fn fwd(&self) -> V2 {
        V2::from_angle(self.ang)
    }
    pub fn is_car(&self) -> bool {
        self.g.is_some()
    }

    /// Where every beam is for the joints' current angles (hull frame).
    fn pose(&mut self) {
        let Some(g) = &self.g else { return };
        let mut line = [0f32; 16];
        for k in 0..self.beams.len() {
            let b = self.beams[k];
            let (p0, base) = if b.parent < 0 { (b.pivot, b.base) } else { (self.beams[b.parent as usize].p1, line[b.parent as usize]) };
            line[k] = base + b.side * b.theta;
            let p1 = p0 + V2::from_angle(line[k]) * g.genes[b.gene as usize].len;
            self.beams[k].p0 = p0;
            self.beams[k].p1 = p1;
        }
        self.reach = self.beams.iter().map(|b| b.p1.len()).fold(g.half + g.r, f32::max) + BEAM_R;
    }

    /// Mass and turning inertia in the current pose.
    fn weigh(&mut self) {
        let Some(g) = &self.g else { return };
        let area = 4.0 * g.half * g.r + PI * g.r * g.r;
        let hull = 0.25 + 0.75 * area / HULL_AREA;
        let mut m = hull;
        let l = g.half + g.r;
        let mut i = INERTIA * hull * (l * l + g.r * g.r) / (1.75 * 1.75 + 0.95 * 0.95);
        for b in &self.beams {
            let x = &g.genes[b.gene as usize];
            let bm = x.len * dens(x.skin) + if x.joint == Joint::Weld { 0.0 } else { 0.05 };
            m += bm;
            i += bm * (((b.p0 + b.p1) * 0.5).len2() + x.len * x.len / 12.0);
        }
        self.im = 1.0 / m;
        self.ii = 1.0 / i;
        // Each joint swings its own beam and everything hanging off it.
        for k in 0..self.beams.len() {
            if g.genes[self.beams[k].gene as usize].joint == Joint::Weld {
                continue;
            }
            let pv = self.beams[k].p0;
            let mut arm = 0.03;
            for q in k..self.beams.len() {
                let mut up = q as i8;
                while up > k as i8 {
                    up = self.beams[up as usize].parent;
                }
                if up == k as i8 {
                    let (b, x) = (&self.beams[q], &g.genes[self.beams[q].gene as usize]);
                    arm += x.len * dens(x.skin) * (((b.p0 + b.p1) * 0.5 - pv).len2() + x.len * x.len / 12.0);
                }
            }
            self.beams[k].ii = 1.0 / arm;
        }
    }

    /// Joints: move with last tick's speed, then decide what the motor wants next.
    pub(crate) fn joints(&mut self) {
        let Some(g) = self.g.take() else { return };
        for b in &mut self.beams {
            let x = &g.genes[b.gene as usize];
            b.since += DT;
            b.jm = 0.0;
            if x.joint == Joint::Weld {
                continue;
            }
            b.theta += b.side * b.w * DT;
            b.on = match x.trig {
                Trig::Brain(c) => self.drive.sw[c as usize & 1],
                Trig::Touch => b.since < 2.5,
            };
            let goal = if b.on { x.b } else { x.a };
            let (w, tq) = match x.joint {
                Joint::Snap if b.on => (SNAP_W, T_SNAP),
                Joint::Snap => (COCK_W, T_COCK),
                _ => (MOTOR_W, T_MOTOR),
            };
            b.want = b.side * ((goal - b.theta) * 0.4 / DT).clamp(-w, w);
            b.tq = tq * DT;
        }
        self.g = Some(g);
        self.pose();
        self.weigh();
    }

    /// One pass over the joints: the motor pushes up to its torque, stops are hard.
    fn motors(&mut self) {
        let Some(g) = &self.g else { return };
        for b in &mut self.beams {
            if b.ii == 0.0 {
                continue;
            }
            let x = &g.genes[b.gene as usize];
            let k = b.ii + self.ii;
            let jm = (b.jm + (b.want - b.w) / k).clamp(-b.tq, b.tq);
            let mut l = jm - b.jm;
            b.jm = jm;
            let (lo, hi) = (x.a.min(x.b) - STOP, x.a.max(x.b) + STOP);
            let th = b.side * (b.w + l * k);
            if (b.theta <= lo && th < 0.0) || (b.theta >= hi && th > 0.0) {
                l -= b.side * th / k;
            }
            b.w += l * b.ii;
            self.w -= l * self.ii;
        }
    }

    /// Speed of the material point `p` (world) of beam `k` (-1: the hull).
    pub(crate) fn at(&self, k: i8, p: V2) -> V2 {
        let mut v = self.vel + wcross(self.w, p - self.pos);
        let mut k = k;
        while k >= 0 {
            let b = &self.beams[k as usize];
            if b.ii > 0.0 {
                v += wcross(b.w, p - self.pos - rot(b.p0, self.ang));
            }
            k = b.parent;
        }
        v
    }

    /// How easily that point moves along `d`.
    pub(crate) fn give(&self, k: i8, p: V2, d: V2) -> f32 {
        let c = (p - self.pos).cross(d);
        let mut m = self.im + c * c * self.ii;
        let mut k = k;
        while k >= 0 {
            let b = &self.beams[k as usize];
            if b.ii > 0.0 {
                let c = (p - self.pos - rot(b.p0, self.ang)).cross(d);
                m += c * c * b.ii;
            }
            k = b.parent;
        }
        m
    }

    fn hit(&mut self, k: i8, p: V2, j: V2) {
        self.vel += j * self.im;
        self.w += (p - self.pos).cross(j) * self.ii;
        let (pos, ang) = (self.pos, self.ang);
        let mut k = k;
        while k >= 0 {
            let b = &mut self.beams[k as usize];
            if b.ii > 0.0 {
                b.w += (p - pos - rot(b.p0, ang)).cross(j) * b.ii;
            }
            k = b.parent;
        }
    }

    fn drive(&mut self) {
        let Some(g) = &self.g else {
            let s = self.vel.len();
            if s > 0.0 && self.im > 0.0 {
                self.vel -= self.vel * (0.3 * DT);
                let s = self.vel.len();
                let dv = self.fr * DT;
                self.vel = if s <= dv { V2::ZERO } else { self.vel * ((s - dv) / s) };
            }
            return;
        };
        let (th, st) = (self.drive.throttle.clamp(-1.0, 1.0), self.drive.steer.clamp(-1.0, 1.0));
        let f = self.fwd();
        let r = f.perp();
        let vf = self.vel.dot(f);
        // The engine is the same in every car: mass is what a part costs.
        let force = if th > 0.0 { if vf < -0.5 { BRAKE } else { ENGINE } } else if vf > 0.5 { BRAKE } else { REVERSE } * th.abs() * th.signum();
        self.vel += f * (force * self.im * DT);
        let sp = self.vel.len();
        self.vel -= self.vel * ((DRAG_LIN + DRAG_QUAD * sp * (g.r / 0.95)) * DT);
        let (vf, vl) = (self.vel.dot(f), self.vel.dot(r));
        let dv = GRIP_HEIST * DT;
        let nvl = if vl.abs() <= dv { 0.0 } else { vl - dv * vl.signum() };
        self.vel = f * vf + r * nvl;
        let light = (self.ii * INERTIA).min(1.6);
        let mut turn = PIVOT_TURN + (TURN_RATE - PIVOT_TURN) * (vf.abs() / 5.0).min(1.0);
        turn *= (0.35 + 0.65 * light).min(1.15);
        if vf.abs() > 11.0 {
            turn *= (1.0 - (vf.abs() - 11.0) * 0.035).max(0.55);
        }
        let want = st * turn * if vf < -0.5 { -1.0 } else { 1.0 };
        self.w += (want - self.w) * (1.0 - exp(-16.0 * light * DT));
    }

    pub(crate) fn shapes(&self, owner: usize, out: &mut Vec<Shape>) {
        let at = |p: V2| self.pos + rot(p, self.ang);
        if let Some(g) = &self.g {
            let h = V2::new(g.half, 0.0);
            out.push(Shape { owner, beam: -1, a: at(-h), b: at(h), r: g.r, skin: Skin::Steel });
            for (k, b) in self.beams.iter().enumerate() {
                let x = &g.genes[b.gene as usize];
                out.push(Shape {
                    owner, beam: k as i8, a: at(b.p0), b: at(b.p1), r: BEAM_R, skin: x.skin,
                });
            }
        } else {
            for &(a, b, r) in &self.fixed {
                out.push(Shape { owner, beam: -1, a: at(a), b: at(b), r, skin: if self.im > 0.0 { Skin::Rubber } else { Skin::Steel } });
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub owner: usize,
    pub beam: i8,
    pub a: V2,
    pub b: V2,
    pub r: f32,
    pub skin: Skin,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Contact {
    pub s: usize,
    pub t: usize,
    pub n: V2,
    pub p: V2,
    pub pen: f32,
    pub jn: f32,
    pub jt: f32,
    /// Friction limits along +t and -t (barbs make them differ).
    pub mu: [f32; 2],
    pub bounce: f32,
    pub closing: f32,
    /// Bare hulls: bit 0, s was hit on its front bumper; bit 1, o was.
    pub nose: u8,
}

fn mu_of(s: Skin) -> f32 {
    match s {
        Skin::Steel => 0.35,
        Skin::Rubber => 1.0,
        Skin::Barb => 0.6,
        Skin::Slick => 0.03,
    }
}

/// Friction on the far body pushed along `t` (unit) and along `-t`, for contact surfaces s (near) and o (far).
pub(crate) fn friction(s: &Shape, o: &Shape, t: V2) -> [f32; 2] {
    let base = (mu_of(s.skin) * mu_of(o.skin)).sqrt();
    let mut mu = [base, base];
    for (q, sign) in [(s, 1.0f32), (o, -1.0)] {
        let other = if sign > 0.0 { o } else { s };
        if q.skin == Skin::Barb && q.beam >= 0 && other.skin != Skin::Slick {
            // Pushing the other body toward the root is easy to resist; toward the tip it slides.
            let along = (q.b - q.a).norm_or(V2::new(1.0, 0.0)).dot(t) * sign;
            let grab = |toward_tip: f32| if toward_tip > 0.0 { 0.08 } else { 1.8 * toward_tip.abs() + 0.08 };
            mu = [grab(along), grab(-along)];
        }
    }
    mu
}

/// Solve every contact and joint together (sequential impulses), then ease overlaps apart.
pub(crate) fn settle(rbs: &mut [Rb], sh: &[Shape], cs: &mut [Contact], iters: usize) {
    for it in 0..iters {
        for b in rbs.iter_mut() {
            b.motors();
        }
        for c in cs.iter_mut() {
            let ((a, ka), (b, kb)) = ((sh[c.s].owner, sh[c.s].beam), (sh[c.t].owner, sh[c.t].beam));
            let (lo, hi) = rbs.split_at_mut(a.max(b));
            let (ba, bb) = if a < b { (&mut lo[a], &mut hi[0]) } else { (&mut hi[0], &mut lo[b]) };
            let t = c.n.perp();
            let kn = ba.give(ka, c.p, c.n) + bb.give(kb, c.p, c.n);
            let kt = ba.give(ka, c.p, t) + bb.give(kb, c.p, t);
            let l = -((bb.at(kb, c.p) - ba.at(ka, c.p)).dot(c.n) - c.bounce) / kn;
            let jn = (c.jn + l).max(0.0);
            let j = c.n * (jn - c.jn);
            ba.hit(ka, c.p, -j);
            bb.hit(kb, c.p, j);
            c.jn = jn;
            let l = -(bb.at(kb, c.p) - ba.at(ka, c.p)).dot(t) / kt;
            let jt = (c.jt + l).clamp(-c.mu[1] * jn, c.mu[0] * jn);
            let j = t * (jt - c.jt);
            ba.hit(ka, c.p, -j);
            bb.hit(kb, c.p, j);
            c.jt = jt;
            if it < 3 {
                // Ease overlaps apart (positions only, turning included).
                let (ra, rb) = ((c.p - ba.pos).cross(c.n), (c.p - bb.pos).cross(c.n));
                let k = ba.im + bb.im + ra * ra * ba.ii + rb * rb * bb.ii;
                let d = (c.pen - 0.01).max(0.0) * 0.3 / k;
                if d > 0.0 {
                    ba.pos -= c.n * (d * ba.im);
                    ba.ang -= ra * d * ba.ii;
                    bb.pos += c.n * (d * bb.im);
                    bb.ang += rb * d * bb.ii;
                    c.pen -= d * k;
                }
            }
        }
    }
}

/// Which way two overlapping capsules push each other: normal from s to o, the point between, the overlap.
pub(crate) fn meet(s: &Shape, o: &Shape, apart: V2) -> Option<(V2, V2, f32)> {
    let (cp, cq) = closest_seg_seg_safe(s.a, s.b, o.a, o.b);
    let d = cq - cp;
    let rr = s.r + o.r;
    if d.len2() >= rr * rr {
        return None;
    }
    let dist = d.len();
    let n = if dist > 1e-4 { d * (1.0 / dist) } else { apart.norm_or(V2::new(1.0, 0.0)) };
    Some((n, cp + n * (s.r - (rr - dist) * 0.5), rr - dist))
}

#[derive(Clone, Debug, Default)]
pub struct Lab {
    pub rbs: Vec<Rb>,
    pub t: f32,
    /// Pairs in touch this tick (owner indices, low first).
    pub touching: Vec<(usize, usize)>,
}

impl Lab {
    pub fn step(&mut self) {
        self.t += DT;
        for b in &mut self.rbs {
            b.hurt = (b.hurt - DT).max(0.0);
            b.joints();
            b.drive();
        }
        for b in &mut self.rbs {
            if b.im > 0.0 {
                b.pos += b.vel * DT;
                b.ang = wrap_angle(b.ang + b.w * DT);
            }
        }
        let mut sh: Vec<Shape> = Vec::with_capacity(64);
        for (i, b) in self.rbs.iter().enumerate() {
            b.shapes(i, &mut sh);
        }
        let mut cs: Vec<Contact> = Vec::new();
        self.touching.clear();
        for i in 0..sh.len() {
            for j in (i + 1)..sh.len() {
                let (s, o) = (&sh[i], &sh[j]);
                if s.owner == o.owner {
                    continue;
                }
                let (bs, bo) = (&self.rbs[s.owner], &self.rbs[o.owner]);
                if bs.im + bo.im == 0.0 || (bs.reach + bo.reach < 1e5 && (bs.pos - bo.pos).len2() > (bs.reach + bo.reach) * (bs.reach + bo.reach)) {
                    continue;
                }
                let Some((n, p, pen)) = meet(s, o, bo.pos - bs.pos) else { continue };
                let rel = bo.at(o.beam, p) - bs.at(s.beam, p);
                let vn = rel.dot(n);
                let soft = s.beam >= 0 || o.beam >= 0;
                let bounce = if vn < -3.0 { -vn * if soft { 0.1 } else { 0.35 } } else { 0.0 };
                if !self.touching.contains(&(s.owner, o.owner)) {
                    self.touching.push((s.owner, o.owner));
                }
                cs.push(Contact { nose: 0, s: i, t: j, n, p, pen, jn: 0.0, jt: 0.0, mu: friction(s, o, n.perp()), bounce, closing: -vn });
            }
        }
        settle(&mut self.rbs, &sh, &mut cs, 10);
        // What the contacts did to joints and hulls.
        for c in &cs {
            for (me, ot) in [(c.s, c.t), (c.t, c.s)] {
                let (o, bi) = (sh[me].owner, sh[me].beam);
                let mut k = bi;
                while k >= 0 {
                    let b = &mut self.rbs[o].beams[k as usize];
                    b.since = 0.0;
                    k = b.parent;
                }
                // Damage: a beam's end, or a hull's nose, driven into a bare hull. A beam in the way takes the blow.
                if bi >= 0 || !self.rbs[o].is_car() || !self.rbs[sh[ot].owner].is_car() {
                    continue;
                }
                let (q, at) = (&sh[ot], c.p);
                let att = &self.rbs[q.owner];
                let sharp = if q.beam >= 0 {
                    let d = (q.b - q.a).norm_or(V2::new(1.0, 0.0));
                    let end = (at - q.b).len() < 0.3 && (at - q.b).dot(d) > 0.02;
                    if !end { 0.0 } else if q.skin == Skin::Rubber { 0.3 } else { 1.5 }
                } else if (at - att.pos).dot(att.fwd()) > att.g.as_ref().map_or(0.0, |g| g.half + 0.5 * g.r) {
                    1.0
                } else {
                    0.0
                };
                // A fast but light arm hurts only as much as the blow it lands.
                let dmg = ((c.closing - 3.0).max(0.0) * 4.4).min(c.jn * 6.0).min(30.0) * sharp;
                if dmg <= 0.0 || self.rbs[o].hurt > 0.0 {
                    continue;
                }
                self.rbs[o].hurt = 0.25;
                self.rbs[o].taken += dmg;
                self.rbs[sh[ot].owner].dealt += dmg;
            }
        }
    }
}


/// A bit-exact fingerprint of 20 seconds of nine random bodies brawling: native and WASM must agree.
pub fn selftest(seed: u32) -> u32 {
    let mut rng = Rng::new(seed as u64, 77);
    let mut lab = Lab::default();
    for i in 0..9 {
        let a = i as f32 * 0.698;
        lab.rbs.push(Genome::random(&mut rng).build(V2::from_angle(a) * 12.0, a + PI));
    }
    for i in 0..12 {
        lab.rbs.push(Rb::loot(V2::from_angle(i as f32 * 0.52) * 6.0, 0.7, 0.6, 4.5));
    }
    let w: Vec<(V2, V2, f32)> = (0..24).map(|i| (V2::from_angle(i as f32 * 0.2618) * 18.0, V2::from_angle((i + 1) as f32 * 0.2618) * 18.0, 0.45)).collect();
    lab.rbs.push(Rb::walls(&w));
    let mut h = 0x811c_9dc5u32;
    for t in 0..1200 {
        if t % 20 == 0 {
            for i in 0..9 {
                lab.rbs[i].drive = Drive { throttle: rng.f32() * 2.0 - 1.0, steer: rng.f32() * 2.0 - 1.0, sw: [rng.f32() < 0.5, rng.f32() < 0.5]};
            }
        }
        lab.step();
        for b in &lab.rbs {
            for v in [b.pos.x, b.pos.y, b.vel.x, b.vel.y, b.ang, b.w, b.reach, b.taken].into_iter().chain(b.beams.iter().map(|q| q.theta)) {
                h = (h ^ v.to_bits()).wrapping_mul(0x0100_0193);
            }
        }
    }
    h
}
