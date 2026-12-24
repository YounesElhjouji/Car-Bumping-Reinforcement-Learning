//! The arena: cars, physics, damage rules, round flow.
//!
//! Everything here is deterministic: same seed + same per-tick inputs gives the
//! same match, bit for bit, natively and in WebAssembly. That is what lets the
//! browser replay any match from just (seed, brains, inputs).

use crate::bots::{self, BotMem};
use crate::brain::NetBrain;
use crate::math::*;
use crate::rng::Rng;
use core::f32::consts::{PI, TAU};

pub const DT: f32 = 1.0 / 60.0;

// Car shape: a capsule (stadium). Segment half-length + radius.
pub const HALF_SEG: f32 = 0.8;
pub const RADIUS: f32 = 0.95;
pub const MASS: f32 = 1.0;
pub const INERTIA: f32 = 1.4;

// Handling.
pub const ENGINE: f32 = 26.0;
pub const BRAKE: f32 = 34.0;
pub const REVERSE: f32 = 13.0;
pub const DRAG_LIN: f32 = 0.6;
pub const DRAG_QUAD: f32 = 0.09;
pub const GRIP: f32 = 42.0;
pub const TURN_RATE: f32 = 3.7;
pub const PIVOT_TURN: f32 = 1.9;

// Turbo.
pub const TURBO_IMPULSE: f32 = 9.0;
pub const TURBO_ACCEL: f32 = 32.0;
pub const TURBO_TIME: f32 = 0.45;
pub const TURBO_COOLDOWN: f32 = 2.6;

// Combat.
pub const MAX_HP: f32 = 100.0;
pub const DMG_THRESHOLD: f32 = 3.0;
pub const DMG_SCALE: f32 = 4.4;
pub const KO_BONUS: f32 = 50.0;
/// Contact counts as "bumper" when it lands within ~60° of dead ahead on the front cap.
pub const FRONT_ZONE: f32 = HALF_SEG + 0.5 * RADIUS;
pub const E_CLASH: f32 = 0.9;
pub const E_RAM: f32 = 0.3;
pub const E_SOFT: f32 = 0.45;
pub const E_WALL: f32 = 0.55;
pub const FRICTION: f32 = 0.25;

// Round flow.
pub const AREA_PER_CAR: f32 = 150.0;
pub const SHRINK_START: f32 = 35.0;
pub const SHRINK_END: f32 = 80.0;
pub const ROUND_MAX: f32 = 110.0;

pub const CAR_STRIDE: usize = 16;
pub const EVENT_STRIDE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Brain {
    Player = 0,
    Rammer = 1,
    Hunter = 2,
    Flanker = 3,
    Counter = 4,
    Wanderer = 5,
    /// Evolved neural brain (see brain.rs).
    Net = 6,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    pub throttle: f32,
    pub steer: f32,
    pub turbo: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EventKind {
    /// a = attacker (bumper), b = victim (weak side). Deals damage.
    Ram = 1,
    /// Bumper meets bumper: big bounce, no damage.
    Clash = 2,
    /// Side meets side.
    Soft = 3,
    Wall = 4,
    /// a = victim, b = killer (-1 if none).
    Ko = 5,
    Turbo = 6,
}

#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub kind: EventKind,
    pub a: i32,
    pub b: i32,
    pub pos: V2,
    /// Direction of the contact normal (from a towards b), radians.
    pub normal: f32,
    pub closing: f32,
    pub damage: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Car {
    pub pos: V2,
    pub vel: V2,
    pub angle: f32,
    pub omega: f32,
    pub hp: f32,
    pub alive: bool,
    pub turbo_cd: f32,
    pub turbo_time: f32,
    pub spin_out: f32,
    pub slip: f32,
    pub score: f32,
    pub kos: u32,
    pub damage_dealt: f32,
    pub last_hit_by: i32,
    pub brain: Brain,
    pub input: Input,
    pub mem: BotMem,
    pub stats: CarStats,
}

/// Per-car behaviour counters: fitness inputs and the raw material for "what evolved" charts.
#[derive(Clone, Copy, Debug, Default)]
pub struct CarStats {
    pub hits: u32,
    pub side_hits: u32,
    pub rear_hits: u32,
    pub taken: f32,
    pub clashes: u32,
    pub walls: u32,
    pub turbos: u32,
    pub dist: f32,
    pub reverse_ticks: u32,
    pub alive_ticks: u32,
    /// Finishing place for cars knocked out (n = first out); 0 while alive.
    pub place: u32,
}

impl Car {
    #[inline]
    pub fn fwd(&self) -> V2 {
        V2::from_angle(self.angle)
    }
}

pub struct World {
    pub cars: Vec<Car>,
    pub time: f32,
    pub tick: u32,
    pub arena_r0: f32,
    pub arena_min: f32,
    pub arena_r: f32,
    pub round_over: bool,
    pub winner: i32,
    pub events: Vec<Event>,
    /// Neural brains, indexed by car (Some only when that car's brain is Net).
    pub nets: Vec<Option<NetBrain>>,
    /// When false, skip filling the flat buffers below (headless training).
    pub render_enabled: bool,
    pub render: Vec<f32>,
    pub event_buf: Vec<f32>,
}

impl World {
    pub fn new(seed: u64, n: usize, with_player: bool) -> Self {
        let mut rng = Rng::new(seed, 7);
        let arena_r0 = (n as f32 * AREA_PER_CAR / PI).sqrt().max(14.0);
        let roster = [Brain::Rammer, Brain::Hunter, Brain::Flanker, Brain::Counter, Brain::Wanderer];
        let offset = rng.below(roster.len() as u32) as usize;
        let mut cars = Vec::with_capacity(n);
        for i in 0..n {
            // Car 0 spawns at the bottom of the screen (screen y points down).
            let a = PI * 0.5 + i as f32 / n as f32 * TAU + if i == 0 { 0.0 } else { rng.range(-0.08, 0.08) };
            let pos = V2::from_angle(a) * (arena_r0 * 0.68);
            let angle = wrap_angle(a + PI + if i == 0 && with_player { 0.0 } else { rng.range(-0.35, 0.35) });
            let brain = if with_player && i == 0 { Brain::Player } else { roster[(i + offset) % roster.len()] };
            cars.push(Car {
                pos,
                vel: V2::ZERO,
                angle,
                omega: 0.0,
                hp: MAX_HP,
                alive: true,
                turbo_cd: 0.0,
                turbo_time: 0.0,
                spin_out: 0.0,
                slip: 0.0,
                score: 0.0,
                kos: 0,
                damage_dealt: 0.0,
                last_hit_by: -1,
                brain,
                input: Input::default(),
                mem: BotMem::new(seed, i as u64),
                stats: CarStats::default(),
            });
        }
        let mut w = World {
            cars,
            time: 0.0,
            tick: 0,
            arena_r0,
            arena_min: (arena_r0 * 0.22).max(4.6),
            arena_r: arena_r0,
            round_over: false,
            winner: -1,
            events: Vec::with_capacity(64),
            nets: vec![None; n],
            render_enabled: true,
            render: Vec::with_capacity(n * CAR_STRIDE),
            event_buf: Vec::with_capacity(64 * EVENT_STRIDE),
        };
        w.write_buffers();
        w
    }

    /// Hand car `i` to an evolved brain.
    pub fn set_net(&mut self, i: usize, weights: Vec<f32>) {
        self.cars[i].brain = Brain::Net;
        self.nets[i] = Some(NetBrain::new(weights));
        if self.render_enabled {
            self.write_buffers();
        }
    }

    pub fn alive_count(&self) -> usize {
        self.cars.iter().filter(|c| c.alive).count()
    }

    pub fn step(&mut self) {
        self.events.clear();
        self.tick += 1;
        self.time += DT;

        // Arena: hold, then shrink (smoothstep) to force a finish.
        let t = ((self.time - SHRINK_START) / (SHRINK_END - SHRINK_START)).clamp(0.0, 1.0);
        let ease = t * t * (3.0 - 2.0 * t);
        self.arena_r = self.arena_r0 + (self.arena_min - self.arena_r0) * ease;

        // Brains decide (reading the world as it stood at the start of the tick).
        let n = self.cars.len();
        for i in 0..n {
            if !self.cars[i].alive {
                continue;
            }
            match self.cars[i].brain {
                Brain::Player => {}
                Brain::Net => {
                    if let Some(mut net) = self.nets[i].take() {
                        let input = net.think(self, i);
                        self.nets[i] = Some(net);
                        self.cars[i].input = input;
                    }
                }
                _ => {
                    let mut mem = self.cars[i].mem;
                    let input = bots::think(self, i, &mut mem);
                    let c = &mut self.cars[i];
                    c.mem = mem;
                    c.input = input;
                }
            }
        }

        for i in 0..n {
            if self.cars[i].alive {
                drive(&mut self.cars[i], i, &mut self.events);
            }
        }

        // Car vs car, fixed pair order.
        let reach = 2.0 * (HALF_SEG + RADIUS);
        for i in 0..n {
            for j in (i + 1)..n {
                if !self.cars[i].alive || !self.cars[j].alive {
                    continue;
                }
                if (self.cars[j].pos - self.cars[i].pos).len2() > reach * reach {
                    continue;
                }
                let (lo, hi) = self.cars.split_at_mut(j);
                collide(&mut lo[i], &mut hi[0], i, j, &mut self.events);
            }
        }

        let r = self.arena_r;
        for i in 0..n {
            if self.cars[i].alive {
                wall(&mut self.cars[i], i, r, &mut self.events);
            }
        }

        // Knockouts.
        let mut alive_now = self.alive_count() as u32;
        for i in 0..n {
            if self.cars[i].alive && self.cars[i].hp <= 0.0 {
                let killer = self.cars[i].last_hit_by;
                let c = &mut self.cars[i];
                c.alive = false;
                c.hp = 0.0;
                c.stats.place = alive_now;
                alive_now -= 1;
                let pos = c.pos;
                if killer >= 0 && (killer as usize) < n {
                    let k = &mut self.cars[killer as usize];
                    k.kos += 1;
                    k.score += KO_BONUS;
                }
                self.events.push(Event { kind: EventKind::Ko, a: i as i32, b: killer, pos, normal: 0.0, closing: 0.0, damage: 0.0 });
            }
        }

        if !self.round_over {
            let alive = self.alive_count();
            if alive <= 1 {
                self.round_over = true;
                self.winner = self.cars.iter().position(|c| c.alive).map(|p| p as i32).unwrap_or(-1);
            } else if self.time >= ROUND_MAX {
                self.round_over = true;
                let mut best = -1i32;
                let mut best_hp = -1.0f32;
                for (i, c) in self.cars.iter().enumerate() {
                    if c.alive && c.hp > best_hp {
                        best_hp = c.hp;
                        best = i as i32;
                    }
                }
                self.winner = best;
            }
        }

        if self.render_enabled {
            self.write_buffers();
        }
    }

    fn write_buffers(&mut self) {
        self.render.clear();
        for c in &self.cars {
            self.render.extend_from_slice(&[
                c.pos.x,
                c.pos.y,
                c.angle,
                c.vel.x,
                c.vel.y,
                c.omega,
                c.hp,
                if c.alive { 1.0 } else { 0.0 },
                c.turbo_cd / TURBO_COOLDOWN,
                c.turbo_time,
                c.slip,
                c.spin_out,
                c.score,
                c.kos as f32,
                c.brain as u8 as f32,
                c.input.throttle,
            ]);
        }
        self.event_buf.clear();
        for e in &self.events {
            self.event_buf.extend_from_slice(&[
                e.kind as u8 as f32,
                e.a as f32,
                e.b as f32,
                e.pos.x,
                e.pos.y,
                e.normal,
                e.closing,
                e.damage,
            ]);
        }
    }

    /// FNV-1a over the full physical state: two worlds with equal hashes played the same match.
    pub fn hash(&self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        fnv(&mut h, self.tick);
        for c in &self.cars {
            for v in [c.pos.x, c.pos.y, c.vel.x, c.vel.y, c.angle, c.omega, c.hp, c.score] {
                fnv(&mut h, v.to_bits());
            }
            fnv(&mut h, c.alive as u32);
        }
        h
    }
}

#[inline]
fn fnv(h: &mut u32, x: u32) {
    for b in x.to_le_bytes() {
        *h ^= b as u32;
        *h = h.wrapping_mul(0x0100_0193);
    }
}

fn drive(c: &mut Car, i: usize, events: &mut Vec<Event>) {
    let throttle = c.input.throttle.clamp(-1.0, 1.0);
    let steer = c.input.steer.clamp(-1.0, 1.0);
    c.turbo_cd = (c.turbo_cd - DT).max(0.0);
    c.turbo_time = (c.turbo_time - DT).max(0.0);
    c.spin_out = (c.spin_out - DT).max(0.0);

    let f = c.fwd();
    let r = f.perp();

    if c.input.turbo && c.turbo_cd <= 0.0 && c.spin_out <= 0.15 {
        c.turbo_cd = TURBO_COOLDOWN;
        c.turbo_time = TURBO_TIME;
        c.vel += f * TURBO_IMPULSE;
        c.stats.turbos += 1;
        events.push(Event { kind: EventKind::Turbo, a: i as i32, b: -1, pos: c.pos, normal: c.angle, closing: 0.0, damage: 0.0 });
    }

    let vf = c.vel.dot(f);
    let mut acc = 0.0;
    if throttle > 0.0 {
        acc = if vf < -0.5 { BRAKE } else { ENGINE } * throttle;
    } else if throttle < 0.0 {
        acc = if vf > 0.5 { -BRAKE } else { -REVERSE } * -throttle;
    }
    if c.turbo_time > 0.0 {
        acc += TURBO_ACCEL;
    }
    c.vel += f * (acc * DT);

    let sp = c.vel.len();
    c.vel -= c.vel * ((DRAG_LIN + DRAG_QUAD * sp) * DT);

    // Tyre grip: kill sideways velocity up to a limit; beyond it the car slides.
    let grip = if c.spin_out > 0.0 { GRIP * 0.3 } else { GRIP };
    let vf = c.vel.dot(f);
    let vl = c.vel.dot(r);
    let max_dv = grip * DT;
    let nvl = if vl.abs() <= max_dv { 0.0 } else { vl - max_dv * vl.signum() };
    c.slip = nvl.abs();
    c.vel = f * vf + r * nvl;

    // Steering: bumper cars can pivot in place; reverse flips the wheel.
    let speed_t = (vf.abs() / 5.0).min(1.0);
    let mut turn = PIVOT_TURN + (TURN_RATE - PIVOT_TURN) * speed_t;
    if vf.abs() > 11.0 {
        turn *= (1.0 - (vf.abs() - 11.0) * 0.035).max(0.55);
    }
    let dir = if vf < -0.5 { -1.0 } else { 1.0 };
    let target_w = steer * turn * dir;
    let k = if c.spin_out > 0.0 { 2.2 } else { 16.0 };
    c.omega += (target_w - c.omega) * (1.0 - exp(-k * DT));

    c.pos += c.vel * DT;
    c.angle = wrap_angle(c.angle + c.omega * DT);
    c.stats.alive_ticks += 1;
    c.stats.dist += c.vel.len() * DT;
    if vf < -0.5 {
        c.stats.reverse_ticks += 1;
    }
}

fn collide(a: &mut Car, b: &mut Car, ia: usize, ib: usize, events: &mut Vec<Event>) {
    let fa = a.fwd();
    let fb = b.fwd();
    let (ca, cb) = closest_seg_seg(a.pos - fa * HALF_SEG, a.pos + fa * HALF_SEG, b.pos - fb * HALF_SEG, b.pos + fb * HALF_SEG);
    let dv = cb - ca;
    let rr = 2.0 * RADIUS;
    let dist2 = dv.len2();
    if dist2 >= rr * rr {
        return;
    }
    let dist = dist2.sqrt();
    let n = if dist > 1e-5 { dv * (1.0 / dist) } else { (b.pos - a.pos).norm_or(V2::new(1.0, 0.0)) };
    let pen = rr - dist;
    let p = ca + n * (RADIUS - pen * 0.5);

    let corr = n * ((pen - 0.005).max(0.0) * 0.5);
    a.pos -= corr;
    b.pos += corr;

    let ra = p - a.pos;
    let rb = p - b.pos;
    let a_front = ra.dot(fa) > FRONT_ZONE;
    let b_front = rb.dot(fb) > FRONT_ZONE;

    let va = a.vel + wcross(a.omega, ra);
    let vb = b.vel + wcross(b.omega, rb);
    let rel = vb - va;
    let vn = rel.dot(n);
    if vn >= 0.0 {
        return;
    }
    let closing = -vn;

    let (kind, e) = match (a_front, b_front) {
        (true, true) => (EventKind::Clash, E_CLASH),
        (true, false) | (false, true) => (EventKind::Ram, E_RAM),
        (false, false) => (EventKind::Soft, E_SOFT),
    };

    let ran = ra.cross(n);
    let rbn = rb.cross(n);
    let inv = 2.0 / MASS + ran * ran / INERTIA + rbn * rbn / INERTIA;
    let mut j = -(1.0 + e) * vn / inv;
    if kind == EventKind::Clash {
        j += 1.2; // a little extra "boing" so even slow clashes separate
    }
    let imp = n * j;
    a.vel -= imp * (1.0 / MASS);
    a.omega -= ra.cross(imp) / INERTIA;
    b.vel += imp * (1.0 / MASS);
    b.omega += rb.cross(imp) / INERTIA;

    // Coulomb friction along the contact tangent: this is what makes glancing hits spin cars.
    let t = rel - n * vn;
    let tl = t.len();
    if tl > 1e-4 {
        let td = t * (1.0 / tl);
        let rat = ra.cross(td);
        let rbt = rb.cross(td);
        let invt = 2.0 / MASS + rat * rat / INERTIA + rbt * rbt / INERTIA;
        let jt = (tl / invt).min(FRICTION * j);
        let timp = td * jt;
        a.vel += timp * (1.0 / MASS);
        a.omega += ra.cross(timp) / INERTIA;
        b.vel -= timp * (1.0 / MASS);
        b.omega -= rb.cross(timp) / INERTIA;
    }

    match kind {
        EventKind::Ram => {
            if a_front {
                ram(a, b, ia, ib, n, p, closing, events);
            } else {
                ram(b, a, ib, ia, -n, p, closing, events);
            }
        }
        EventKind::Clash => {
            let s = (closing * 0.02).min(0.35);
            a.spin_out = a.spin_out.max(s);
            b.spin_out = b.spin_out.max(s);
            if closing > 4.0 {
                a.stats.clashes += 1;
                b.stats.clashes += 1;
            }
            if closing > 1.0 {
                events.push(Event { kind, a: ia as i32, b: ib as i32, pos: p, normal: n.angle(), closing, damage: 0.0 });
            }
        }
        _ => {
            if closing > 2.0 {
                events.push(Event { kind, a: ia as i32, b: ib as i32, pos: p, normal: n.angle(), closing, damage: 0.0 });
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ram(att: &mut Car, vic: &mut Car, ai: usize, vi: usize, n_av: V2, p: V2, closing: f32, events: &mut Vec<Event>) {
    let align = 0.35 + 0.65 * att.fwd().dot(n_av).clamp(0.0, 1.0);
    let dmg = (closing - DMG_THRESHOLD).max(0.0) * DMG_SCALE * align;
    if dmg > 0.0 {
        vic.hp -= dmg;
        vic.stats.taken += dmg;
        att.stats.hits += 1;
        if (p - vic.pos).dot(vic.fwd()) < -HALF_SEG * 0.3 {
            att.stats.rear_hits += 1;
        } else {
            att.stats.side_hits += 1;
        }
        vic.last_hit_by = ai as i32;
        vic.spin_out = vic.spin_out.max((closing * 0.045).min(0.9));
        att.score += dmg;
        att.damage_dealt += dmg;
    }
    if closing > 1.0 {
        events.push(Event { kind: EventKind::Ram, a: ai as i32, b: vi as i32, pos: p, normal: n_av.angle(), closing, damage: dmg });
    }
}

fn wall(c: &mut Car, i: usize, arena_r: f32, events: &mut Vec<Event>) {
    let f = c.fwd();
    for side in [1.0f32, -1.0] {
        let off = f * (HALF_SEG * side);
        let end = c.pos + off;
        let dist = end.len();
        if dist + RADIUS <= arena_r {
            continue;
        }
        let n = end.norm_or(V2::new(1.0, 0.0)); // outward
        let pen = dist + RADIUS - arena_r;
        c.pos -= n * pen;
        let r = off + n * RADIUS;
        let v = c.vel + wcross(c.omega, r);
        let vn = v.dot(n);
        if vn <= 0.0 {
            continue;
        }
        let rn = r.cross(n);
        let inv = 1.0 / MASS + rn * rn / INERTIA;
        let j = -(1.0 + E_WALL) * vn / inv;
        let imp = n * j;
        c.vel += imp * (1.0 / MASS);
        c.omega += r.cross(imp) / INERTIA;
        if vn > 2.5 {
            c.stats.walls += 1;
            events.push(Event { kind: EventKind::Wall, a: i as i32, b: -1, pos: end + n * RADIUS, normal: n.angle(), closing: vn, damage: 0.0 });
        }
    }
}
