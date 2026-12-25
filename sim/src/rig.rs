//! Arms in the real game. In a HEIST match with bodies, every car carries a `body::Rb`: the
//! plain hull (one chassis for everyone) plus its jointed beams. The car is still driven by
//! `world::drive`; what changes is contact. Cars, arms, loot, walls and the turnstile are
//! solved together, so things can be scooped, hooked, clamped, wedged and dragged. Bare hulls
//! keep the bounce, friction and damage rules of the armless game.

use crate::arena::Obstacle;
use crate::body::{BEAM_R, Contact, Genome, Joint, Rb, Shape, Skin, Trig, friction, meet, settle};
use crate::heist::Heist;
use crate::math::*;
use crate::world::*;

/// Where a body reaches, as eight numbers: how far past the hull it sticks out toward the
/// nose, front right, right, ... (metres).
pub type Reach8 = [f32; 8];

/// What an arm-aware brain knows about a body, fixed at build time.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// Reach with nothing switched, with the first switch on, with the second on.
    pub rest: Reach8,
    pub one: Reach8,
    pub two: Reach8,
    pub has: [bool; 2],
    pub reflex: bool,
    /// Metres of barbed, rubber and slick beam.
    pub skins: [f32; 3],
}

#[derive(Clone, Debug, Default)]
pub struct Rig {
    pub n: usize,
    /// Cars 0..n, then the scenery, the turnstile, and the loot.
    pub rbs: Vec<Rb>,
    pub plans: Vec<Plan>,
    /// Bit j: this car's arms touch car j / (second mask) piece of loot j, this tick.
    pub on_car: Vec<u32>,
    pub on_loot: Vec<u32>,
    sh: Vec<Shape>,
    cs: Vec<Contact>,
}

/// Which of the eight sectors a hull-frame point lies in (0 = nose, 2 = right, 4 = tail).
fn sector(p: V2) -> usize {
    const T: f32 = 0.414_213_57; // tan 22.5
    let (x, y) = (p.x.abs(), p.y.abs());
    let q = if y < T * x { 0 } else if x < T * y { 2 } else { 1 };
    match (p.x >= 0.0, p.y >= 0.0) {
        (true, true) => q,
        (false, true) => 4 - q,
        (false, false) => 4 + q,
        (true, false) => (8 - q) % 8,
    }
}

pub fn reach8(b: &Rb) -> Reach8 {
    let mut r = [0f32; 8];
    for q in &b.beams {
        for t in [0.34f32, 0.67, 1.0] {
            let p = q.p0 + (q.p1 - q.p0) * t;
            let past = (p - closest_pt_seg(p, V2::new(-HALF_SEG, 0.0), V2::new(HALF_SEG, 0.0))).len() - RADIUS;
            let s = sector(p);
            r[s] = r[s].max(past);
        }
    }
    r
}

fn plan(g: &Genome) -> Plan {
    let at = |on: [bool; 2]| {
        let mut x = g.clone();
        for q in &mut x.genes {
            if let Trig::Brain(c) = q.trig
                && q.joint != Joint::Weld
                && on[c as usize & 1]
            {
                q.a = q.b;
            }
        }
        reach8(&x.build(V2::ZERO, 0.0))
    };
    let mut p = Plan { rest: at([false; 2]), one: at([true, false]), two: at([false, true]), ..Default::default() };
    for q in &g.genes {
        match q.trig {
            _ if q.joint == Joint::Weld => {}
            Trig::Brain(c) => p.has[c as usize & 1] = true,
            Trig::Touch => p.reflex = true,
        }
        let m = q.len * if q.mirror { 2.0 } else { 1.0 };
        match q.skin {
            Skin::Barb => p.skins[0] += m,
            Skin::Rubber => p.skins[1] += m,
            Skin::Slick => p.skins[2] += m,
            Skin::Steel => {}
        }
    }
    p
}

/// A body as numbers for comparing bodies: its reach at rest and with each switch, its skins, its weight.
pub fn looks(g: &Genome) -> Vec<f32> {
    let p = plan(g);
    let mut v: Vec<f32> = p.rest.iter().chain(&p.one).chain(&p.two).copied().collect();
    v.extend(p.skins.iter().map(|x| x * 0.5));
    v.push(g.beam_metres() * 0.5);
    v
}

impl World {
    /// Give car `i` a body. The first call turns the match into one with arms (every other
    /// car gets the bare hull).
    pub fn set_body(&mut self, i: usize, g: &Genome) {
        let n = self.cars.len();
        if self.rig.is_none() {
            let mut r = Rig { n, ..Default::default() };
            for c in &self.cars {
                r.rbs.push(Genome::plain().build(c.pos, c.angle));
                r.plans.push(Plan::default());
            }
            r.rbs.push(Rb::walls(&[]));
            r.rbs.push(Rb::walls(&[]));
            r.on_car = vec![0; n];
            r.on_loot = vec![0; n];
            self.rig = Some(Box::new(r));
            // Room for arms on the grid: the middle car of each crew starts further out.
            if let Some(h) = &self.heist {
                for k in 0..h.crews {
                    if h.per >= 3 {
                        self.cars[k * h.per + 1].pos -= h.vaults[k].u * 4.6;
                    }
                }
            }
        }
        let g = Genome { half: HALF_SEG, r: RADIUS, genes: g.genes.clone() };
        let r = self.rig.as_mut().unwrap();
        r.rbs[i] = g.build(self.cars[i].pos, self.cars[i].angle);
        r.plans[i] = plan(&g);
        let b = &r.rbs[i];
        self.cars[i].mass = 1.0 / b.im;
        self.cars[i].lite = (b.ii * INERTIA).min(1.6);
        if self.render_enabled {
            self.write_buffers();
        }
    }
}

fn two<T>(v: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    let (lo, hi) = v.split_at_mut(a.max(b));
    if a < b { (&mut lo[a], &mut hi[0]) } else { (&mut hi[0], &mut lo[b]) }
}

impl Rig {
    /// Back from the dead: arms folded.
    pub fn reset(&mut self, i: usize) {
        if let Some(g) = self.rbs[i].g.clone() {
            self.rbs[i] = g.build(V2::ZERO, 0.0);
        }
    }

    /// Start of the tick: joints move, and the car gets heavier or handier with its pose.
    pub fn flex(&mut self, cars: &mut [Car]) {
        for (b, c) in self.rbs.iter_mut().zip(cars) {
            if !c.alive {
                continue;
            }
            if c.stun <= 0.0 {
                b.drive.sw = c.input.sw;
            }
            b.hurt = (b.hurt - DT).max(0.0);
            if b.beams.is_empty() {
                continue;
            }
            b.joints();
            c.mass = 1.0 / b.im;
            c.lite = (b.ii * INERTIA).min(1.6);
        }
    }

    /// All contacts of the tick: replaces car-car, car-loot, loot-loot, turnstile and wall hits.
    pub fn contacts(&mut self, cars: &mut [Car], h: &mut Heist, obstacles: &[Obstacle], arena_r: f32, time: f32, events: &mut Vec<Event>) {
        let n = self.n;
        let (wall, turn, l0) = (n, n + 1, n + 2);
        for l in h.loot.iter().skip(self.rbs.len() - l0) {
            self.rbs.push(Rb::loot(l.pos, l.r, l.mass, l.fr));
        }
        for (b, c) in self.rbs.iter_mut().zip(cars.iter()) {
            (b.pos, b.vel, b.ang, b.w) = (c.pos, c.vel, c.angle, c.omega);
        }
        for (b, l) in self.rbs[l0..].iter_mut().zip(&h.loot) {
            (b.pos, b.vel) = (l.pos, l.vel);
        }
        if let Some(t) = &h.turnstile {
            (self.rbs[turn].pos, self.rbs[turn].w) = (t.hub, t.omega);
        }

        self.sh.clear();
        self.cs.clear();
        let mut who: Vec<(usize, usize, usize)> = Vec::with_capacity(n + h.loot.len()); // owner, shapes from..to
        for i in (0..n).filter(|&i| cars[i].alive).chain(l0..self.rbs.len()) {
            let from = self.sh.len();
            self.rbs[i].shapes(i, &mut self.sh);
            who.push((i, from, self.sh.len()));
        }

        // Movers against movers.
        for x in 0..who.len() {
            let (a, a0, a1) = who[x];
            for &(b, b0, b1) in &who[x + 1..] {
                let (ba, bb) = (&self.rbs[a], &self.rbs[b]);
                let rr = ba.reach + bb.reach;
                if (bb.pos - ba.pos).len2() > rr * rr {
                    continue;
                }
                for i in a0..a1 {
                    for j in b0..b1 {
                        let (s, o) = (&self.sh[i], &self.sh[j]);
                        let Some((nrm, p, pen)) = meet(s, o, bb.pos - ba.pos) else { continue };
                        let closing = -(bb.at(o.beam, p) - ba.at(s.beam, p)).dot(nrm);
                        let mut nose = 0;
                        let (e, mu) = if s.beam >= 0 || o.beam >= 0 {
                            (if closing > 3.0 { 0.1 } else { 0.0 }, friction(s, o, nrm.perp()))
                        } else if a >= l0 {
                            (0.4, [0.0; 2])
                        } else if b >= l0 {
                            let f = cars[a].fwd();
                            (if (p - ba.pos).dot(f) > FRONT_ZONE && nrm.dot(f) > 0.5 { 0.5 } else { 0.2 }, [0.4; 2])
                        } else {
                            // Nose or flank? Judged with the overlap taken out, as `collide` does.
                            let out = nrm * ((pen - 0.005).max(0.0) * 0.5);
                            let front = |c: &Car, q: V2| (p - q).dot(c.fwd()) > FRONT_ZONE;
                            nose = front(&cars[a], ba.pos - out) as u8 | (front(&cars[b], bb.pos + out) as u8) << 1;
                            (match nose { 3 => E_CLASH, 0 => E_SOFT, _ => E_RAM }, [FRICTION; 2])
                        };
                        let mut bounce = if closing > 0.5 { closing * e } else { 0.0 };
                        if nose == 3 && closing > 0.0 {
                            // A little extra "boing", so that even slow head-on meetings come apart.
                            bounce = closing * e + 1.2 * (ba.give(-1, p, nrm) + bb.give(-1, p, nrm));
                        }
                        self.cs.push(Contact { nose, s: i, t: j, n: nrm, p, pen, jn: 0.0, jt: 0.0, mu, bounce, closing });
                    }
                }
            }
        }
        // Movers against scenery. A wall's shape joins the list only where something touches it.
        let bars = h.turnstile.as_ref().map(|t| t.bars());
        for &(a, a0, a1) in &who {
            let (pos, reach) = (self.rbs[a].pos, self.rbs[a].reach);
            let loot = a >= l0;
            let mut hit = |rig: &mut Rig, i: usize, other: Shape, nrm: V2, p: V2, pen: f32, e: f32| {
                let s = rig.sh[i];
                let still = rig.rbs[other.owner].at(-1, p);
                let closing = -(still - rig.rbs[a].at(s.beam, p)).dot(nrm);
                let (e, mu) = if s.beam >= 0 { (0.0, friction(&s, &other, nrm.perp())) } else { (e, [0.0; 2]) };
                let bounce = if closing > 0.5 { closing * e } else { 0.0 };
                let t = rig.sh.len();
                rig.sh.push(other);
                rig.cs.push(Contact { nose: 0, s: i, t, n: nrm, p, pen, jn: 0.0, jt: 0.0, mu, bounce, closing });
                if s.beam < 0 && !loot && other.owner == wall && closing > 2.5 {
                    cars[a].stats.obstacles += 1;
                    events.push(Event { kind: EventKind::Obstacle, a: a as i32, b: -1, pos: p, normal: nrm.angle(), closing, damage: 0.0 });
                }
            };
            for o in obstacles {
                if pos.x + reach < o.lo.x || pos.x - reach > o.hi.x || pos.y + reach < o.lo.y || pos.y - reach > o.hi.y {
                    continue;
                }
                let other = Shape { owner: wall, beam: -1, a: o.a, b: o.b, r: o.r, skin: Skin::Steel };
                for i in a0..a1 {
                    if let Some((nrm, p, pen)) = meet(&self.sh[i], &other, (o.a + o.b) * 0.5 - pos) {
                        hit(self, i, other, nrm, p, pen, if loot { 0.4 } else { E_WALL });
                    }
                }
            }
            if let Some(bars) = &bars {
                for &(p0, p1) in bars {
                    let other = Shape { owner: turn, beam: -1, a: p0, b: p1, r: crate::heist::BAR_R, skin: Skin::Steel };
                    for i in a0..a1 {
                        if let Some((nrm, p, pen)) = meet(&self.sh[i], &other, (p0 + p1) * 0.5 - pos) {
                            hit(self, i, other, nrm, p, pen, 0.5);
                        }
                    }
                }
            }
            if pos.len() + reach > arena_r {
                for i in a0..a1 {
                    let s = self.sh[i];
                    for (k, end) in [s.a, s.b].into_iter().enumerate() {
                        let d = end.len();
                        if d + s.r <= arena_r || (k == 1 && s.a == s.b) || h.gaps.iter().any(|g| g.contains(end.angle())) || d > arena_r + 1.5 {
                            continue;
                        }
                        let nrm = end * (1.0 / d);
                        let p = nrm * arena_r;
                        let other = Shape { owner: wall, beam: -1, a: p, b: p, r: 0.0, skin: Skin::Steel };
                        hit(self, i, other, nrm, p, d + s.r - arena_r, if loot { 0.4 } else { E_WALL });
                    }
                }
            }
        }

        settle(&mut self.rbs, &self.sh, &mut self.cs, 10);

        for (b, c) in self.rbs.iter().zip(cars.iter_mut()) {
            if c.alive {
                (c.pos, c.vel, c.angle, c.omega) = (b.pos, b.vel, wrap_angle(b.ang), b.w);
            }
        }
        for (b, l) in self.rbs[l0..].iter().zip(h.loot.iter_mut()) {
            (l.pos, l.vel) = (b.pos, b.vel);
        }

        // What the contacts meant: who touched what, blows, sparks.
        self.on_car.fill(0);
        self.on_loot.fill(0);
        for ci in 0..self.cs.len() {
            let c = &self.cs[ci];
            let (s, o) = (self.sh[c.s], self.sh[c.t]);
            for q in [s, o] {
                let mut k = q.beam;
                while k >= 0 {
                    let b = &mut self.rbs[q.owner].beams[k as usize];
                    b.since = 0.0;
                    k = b.parent;
                }
            }
            if s.owner >= n {
                continue;
            }
            let a = s.owner;
            if o.owner >= l0 {
                let l = &mut h.loot[o.owner - l0];
                l.touchers |= 1 << a;
                l.touch_car = a as i16;
                l.touch_crew = cars[a].crew as i8;
                if s.beam >= 0 {
                    self.on_loot[a] |= 1 << (o.owner - l0);
                }
                continue;
            }
            let b = o.owner;
            if b >= n {
                continue;
            }
            let (nrm, p, closing, jn, nose) = (c.n, c.p, c.closing, c.jn, c.nose);
            if s.beam >= 0 {
                self.on_car[a] |= 1 << b;
            }
            if o.beam >= 0 {
                self.on_car[b] |= 1 << a;
            }
            let friendly = cars[a].crew == cars[b].crew;
            let grace = time < GRACE;
            let (ca, cb) = two(cars, a, b);
            ca.last_touch = b as i32;
            ca.touch_t = time;
            cb.last_touch = a as i32;
            cb.touch_t = time;
            if closing <= 0.0 {
                continue;
            }
            if s.beam < 0 && o.beam < 0 {
                match (nose & 1 != 0, nose & 2 != 0) {
                    (true, true) => {
                        let x = (closing * 0.02).min(0.35);
                        ca.spin_out = ca.spin_out.max(x);
                        cb.spin_out = cb.spin_out.max(x);
                        if closing > 4.0 {
                            ca.stats.clashes += 1;
                            cb.stats.clashes += 1;
                        }
                        if closing > 1.0 {
                            events.push(Event { kind: EventKind::Clash, a: a as i32, b: b as i32, pos: p, normal: nrm.angle(), closing, damage: 0.0 });
                        }
                    }
                    (true, false) if !friendly => ram(ca, cb, a, b, nrm, p, closing, grace, events),
                    (false, true) if !friendly => ram(cb, ca, b, a, -nrm, p, closing, grace, events),
                    _ => {
                        if closing > 2.0 {
                            events.push(Event { kind: EventKind::Soft, a: a as i32, b: b as i32, pos: p, normal: nrm.angle(), closing, damage: 0.0 });
                        }
                    }
                }
                continue;
            }
            // An arm's end driven into a bare hull hurts; an arm in the way takes the blow.
            let (arm, att, vic, toward) = match (s.beam >= 0, o.beam >= 0) {
                (true, false) => (s, a, b, nrm),
                (false, true) => (o, b, a, -nrm),
                _ => {
                    if closing > 3.0 {
                        events.push(Event { kind: EventKind::Soft, a: a as i32, b: b as i32, pos: p, normal: nrm.angle(), closing, damage: 0.0 });
                    }
                    continue;
                }
            };
            let d = (arm.b - arm.a).norm_or(V2::new(1.0, 0.0));
            let tip = (p - arm.b).len() < 0.3 && (p - arm.b).dot(d) > 0.02;
            let sharp = if !tip || friendly { 0.0 } else if arm.skin == Skin::Rubber { 0.3 } else { 1.5 };
            let dmg = ((closing - DMG_THRESHOLD).max(0.0) * DMG_SCALE * sharp).min(jn * 6.0).min(30.0);
            if dmg > 0.0 && self.rbs[vic].hurt <= 0.0 {
                self.rbs[vic].hurt = 0.25;
                let (x, y) = two(cars, att, vic);
                wound(x, y, att, vic, toward, p, closing, dmg, grace, events);
            } else if closing > 3.0 {
                events.push(Event { kind: EventKind::Soft, a: att as i32, b: vic as i32, pos: p, normal: toward.angle(), closing, damage: 0.0 });
            }
        }
    }

    /// For the viewer: every beam as car, x0, y0, x1, y1, skin, joint, switched, inventor.
    pub fn write(&self, cars: &[Car], out: &mut Vec<f32>) {
        out.clear();
        for (i, (b, c)) in self.rbs.iter().zip(cars).enumerate() {
            let Some(g) = &b.g else { continue };
            if !c.alive {
                continue;
            }
            let (sn, cs) = (sin(c.angle), cos(c.angle));
            let at = |p: V2| c.pos + V2::new(p.x * cs - p.y * sn, p.x * sn + p.y * cs);
            for q in &b.beams {
                let x = &g.genes[q.gene as usize];
                let (p0, p1) = (at(q.p0), at(q.p1));
                out.extend_from_slice(&[i as f32, p0.x, p0.y, p1.x, p1.y, x.skin as u8 as f32, x.joint as u8 as f32, q.on as u8 as f32, x.from as f32, BEAM_R]);
            }
        }
    }
}

pub const ARM_STRIDE: usize = 10;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Two bare hulls must hit each other as they do in a match without arms.
    #[test]
    fn bare_hulls_hit_like_the_old_rules() {
        let mut rng = Rng::new(5, 5);
        let mut f = |a: f32, b: f32| a + (b - a) * rng.f32();
        let (mut n, mut hits) = (0, [0usize; 2]);
        let mut worst = [0f32; 4];
        let mut dmg = [0f32; 2];
        for _ in 0..4000 {
            let mut w = World::new_heist_on(1, 3, 3, false, 0);
            let mut h = w.heist.take().unwrap();
            h.loot.clear();
            h.turnstile = None;
            for (i, c) in w.cars.iter_mut().enumerate() {
                c.alive = i == 0 || i == 3;
            }
            let (pa, aa) = (V2::ZERO, f(-3.0, 3.0));
            let ab = f(-3.0, 3.0);
            let pb = V2::from_angle(f(-3.0, 3.0)) * f(1.6, 3.4);
            for (i, p, a) in [(0, pa, aa), (3, pb, ab)] {
                let c = &mut w.cars[i];
                (c.pos, c.angle, c.omega) = (p, a, f(-2.0, 2.0));
                c.vel = V2::new(f(-9.0, 9.0), f(-9.0, 9.0));
            }
            w.set_body(0, &Genome::plain());
            let mut r = w.rig.take().unwrap();
            let mut old = w.cars.clone();
            let (mut e0, mut e1) = (vec![], vec![]);
            let (x, y) = two(&mut old, 0, 3);
            if !collide(x, y, 0, 3, false, false, &mut e0) {
                continue;
            }
            r.contacts(&mut w.cars, &mut h, &[], 1000.0, 100.0, &mut e1);
            n += 1;
            hits[0] += (old[0].stats.taken + old[3].stats.taken > 0.0) as usize;
            hits[1] += (w.cars[0].stats.taken + w.cars[3].stats.taken > 0.0) as usize;
            dmg[0] += old[0].stats.taken + old[3].stats.taken;
            dmg[1] += w.cars[0].stats.taken + w.cars[3].stats.taken;
            for i in [0, 3] {
                worst[0] = worst[0].max((old[i].vel - w.cars[i].vel).len());
                worst[1] = worst[1].max((old[i].omega - w.cars[i].omega).abs());
                worst[2] = worst[2].max((old[i].pos - w.cars[i].pos).len());
                worst[3] = worst[3].max((old[i].stats.taken - w.cars[i].stats.taken).abs());
            }
        }
        println!("{n} touches, damaging {hits:?}, damage {dmg:?}, worst gap: speed {:.2} spin {:.2} place {:.2} damage {:.1}", worst[0], worst[1], worst[2], worst[3]);
        assert!(n > 2000 && hits[0].abs_diff(hits[1]) * 50 < hits[0]);
        assert!((dmg[0] - dmg[1]).abs() < 0.02 * dmg[0]);
    }
}
