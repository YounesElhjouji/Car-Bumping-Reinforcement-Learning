//! Hand-written, deterministic bot personalities. These are placeholders for
//! evolved brains, and good sparring partners to tune the game feel against.

use crate::math::*;
use crate::rng::Rng;
use crate::world::{Brain, Car, DT, Input, World};
use core::f32::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct BotMem {
    pub rng: Rng,
    pub target: i32,
    pub retarget: f32,
    pub wander: V2,
    pub wander_t: f32,
    pub side: f32,
    pub aim_bias: f32,
    pub wobble: f32,
    pub wobble_t: f32,
    pub aggression: f32,
}

impl BotMem {
    pub fn new(seed: u64, idx: u64) -> Self {
        let mut rng = Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15, idx + 101);
        let side = if rng.f32() < 0.5 { -1.0 } else { 1.0 };
        BotMem {
            aim_bias: rng.range(-0.05, 0.05),
            aggression: rng.range(0.5, 1.0),
            side,
            target: -1,
            retarget: 0.0,
            wander: V2::ZERO,
            wander_t: 0.0,
            wobble: 0.0,
            wobble_t: 0.0,
            rng,
        }
    }
}

struct Plan {
    dir: V2,
    throttle: f32,
    /// Fire turbo once the heading error drops below `tol`.
    strike: bool,
    tol: f32,
}

impl Plan {
    fn go(dir: V2, throttle: f32) -> Self {
        Plan { dir, throttle, strike: false, tol: 0.0 }
    }
    fn strike(dir: V2, tol: f32) -> Self {
        Plan { dir, throttle: 1.0, strike: true, tol }
    }
}

pub fn think(w: &World, i: usize, m: &mut BotMem) -> Input {
    m.retarget -= DT;
    m.wander_t -= DT;
    m.wobble_t -= DT;
    if m.wobble_t <= 0.0 {
        m.wobble = m.rng.range(-0.1, 0.1);
        m.wobble_t = m.rng.range(0.25, 0.7);
    }
    let plan = match w.cars[i].brain {
        Brain::Player | Brain::Net => return Input::default(),
        Brain::Rammer => rammer(w, i, m),
        Brain::Hunter => hunter(w, i, m),
        Brain::Flanker => flanker(w, i, m),
        Brain::Counter => counter(w, i, m),
        Brain::Wanderer => wanderer(w, i, m),
    };
    finalize(w, &w.cars[i], m, plan)
}

fn finalize(w: &World, me: &Car, m: &BotMem, p: Plan) -> Input {
    let dir = avoid_walls(w, me, p.dir);
    let wobble = if p.strike { m.wobble * 0.4 } else { m.wobble };
    let heading = dir.angle() + m.aim_bias + wobble;
    let err = wrap_angle(heading - me.angle);
    let mut steer = (err * 2.8).clamp(-1.0, 1.0);
    if me.vel.dot(me.fwd()) < -0.5 {
        steer = -steer;
    }
    let mut throttle = p.throttle;
    if err.abs() > 2.0 && throttle > 0.3 {
        throttle = 0.3;
    }
    let turbo = p.strike && err.abs() < p.tol && me.turbo_cd <= 0.0;
    Input { throttle, steer, turbo }
}

fn avoid_walls(w: &World, me: &Car, dir: V2) -> V2 {
    let look = me.pos + me.vel * 0.45;
    let r = look.len();
    let margin = 3.2;
    let lim = w.arena_r - margin;
    if r <= lim {
        return dir;
    }
    let over = ((r - lim) / margin).min(1.5);
    let inward = (-look).norm_or(V2::ZERO);
    (dir.norm_or(inward) + inward * (over * 1.6)).norm_or(inward)
}

fn pick_target(w: &World, i: usize, m: &mut BotMem, cost: impl Fn(&Car, &Car) -> f32) -> Option<usize> {
    if m.target >= 0 && m.retarget > 0.0 {
        let t = m.target as usize;
        if t < w.cars.len() && t != i && w.cars[t].alive {
            return Some(t);
        }
    }
    let me = &w.cars[i];
    let mut best = None;
    let mut best_c = f32::INFINITY;
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive {
            continue;
        }
        let k = cost(me, c);
        if k < best_c {
            best_c = k;
            best = Some(j);
        }
    }
    m.target = best.map(|b| b as i32).unwrap_or(-1);
    m.retarget = m.rng.range(1.0, 2.4);
    if m.rng.f32() < 0.25 {
        m.side = -m.side;
    }
    best
}

fn nearest(a: &Car, b: &Car) -> f32 {
    (b.pos - a.pos).len()
}

/// The enemy most urgently charging at us, if any: (index, distance).
fn threat(w: &World, i: usize) -> Option<(usize, f32)> {
    let me = &w.cars[i];
    let mut best = None;
    let mut best_u = 0.0;
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive {
            continue;
        }
        let d = me.pos - c.pos;
        let dist = d.len();
        if !(1e-3..=11.0).contains(&dist) {
            continue;
        }
        let dir = d * (1.0 / dist);
        let aim = c.fwd().dot(dir);
        let closing = (c.vel - me.vel).dot(dir);
        if aim > 0.88 && closing > 3.0 {
            let u = closing / dist;
            if u > best_u {
                best_u = u;
                best = Some((j, dist));
            }
        }
    }
    best
}

fn lead_point(me: &Car, t: &Car) -> V2 {
    let dist = (t.pos - me.pos).len();
    t.pos + t.vel * (dist / 20.0).min(0.7)
}

fn idle(me: &Car) -> Plan {
    Plan::go(-me.pos, 0.4)
}

/// Charges the nearest car and turbos when lined up. Simple, loud, often clashes.
fn rammer(w: &World, i: usize, m: &mut BotMem) -> Plan {
    let me = &w.cars[i];
    let Some(j) = pick_target(w, i, m, nearest) else { return idle(me) };
    let t = &w.cars[j];
    let dist = (t.pos - me.pos).len();
    let reach = 7.0 + 6.0 * m.aggression;
    Plan { dir: lead_point(me, t) - me.pos, throttle: 1.0, strike: dist < reach && dist > 2.2, tol: 0.14 }
}

/// Prefers targets not facing it, slides around bumpers, strikes from behind.
fn hunter(w: &World, i: usize, m: &mut BotMem) -> Plan {
    let me = &w.cars[i];
    if let Some((k, _)) = threat(w, i)
        && k as i32 != m.target
    {
        // Something is charging us: turn our own bumper to it.
        return Plan::go(w.cars[k].pos - me.pos, 0.55);
    }
    let Some(j) = pick_target(w, i, m, |a, b| {
        let d = a.pos - b.pos;
        let dist = d.len().max(0.01);
        let facing = b.fwd().dot(d * (1.0 / dist)).max(0.0);
        dist + 9.0 * facing
    }) else {
        return idle(me);
    };
    let t = &w.cars[j];
    let tf = t.fwd();
    let d = me.pos - t.pos;
    let dist = d.len().max(0.01);
    let rel = d * (1.0 / dist);
    let in_front = tf.dot(rel);
    if in_front > 0.35 && dist < 10.0 {
        let s = if tf.perp().dot(rel) >= 0.0 { 1.0 } else { -1.0 };
        return Plan::go(tf.perp() * s - tf * 0.35, 0.95);
    }
    if dist < 7.0 {
        return Plan::strike(lead_point(me, t) - me.pos, 0.18);
    }
    let back = t.pos - tf * (2.0 + dist * 0.2) + t.vel * (dist / 20.0).min(0.7);
    Plan::go(back - me.pos, 1.0)
}

/// Orbits its target and dives in when a flank opens up.
fn flanker(w: &World, i: usize, m: &mut BotMem) -> Plan {
    let me = &w.cars[i];
    let Some(j) = pick_target(w, i, m, nearest) else { return idle(me) };
    let t = &w.cars[j];
    let tf = t.fwd();
    let d = me.pos - t.pos;
    let dist = d.len().max(0.01);
    let rel = d * (1.0 / dist);
    let along = tf.dot(rel);
    if dist < 9.5 && (along.abs() < 0.4 || along < -0.4) {
        return Plan::strike(lead_point(me, t) - me.pos, 0.22);
    }
    let orbit_r = 7.0;
    let tangent = rel.perp() * m.side;
    let radial = rel * ((orbit_r - dist) * 0.35);
    Plan::go(tangent + radial, if dist > 14.0 { 1.0 } else { 0.85 })
}

/// Sits still with its bumper towards the nearest car; punishes exposed flanks.
fn counter(w: &World, i: usize, m: &mut BotMem) -> Plan {
    let me = &w.cars[i];
    let Some(j) = pick_target(w, i, m, nearest) else { return idle(me) };
    let t = &w.cars[j];
    let d = me.pos - t.pos;
    let dist = d.len().max(0.01);
    let facing_me = t.fwd().dot(d * (1.0 / dist));
    // Patience runs out as the arena closes in.
    let patience = if w.time > 55.0 { 0.95 } else { 0.5 };
    if dist < 8.5 && facing_me < patience {
        return Plan::strike(lead_point(me, t) - me.pos, 0.2);
    }
    let home = me.pos.norm_or(V2::new(1.0, 0.0)) * (w.arena_r * 0.45);
    let to_home = home - me.pos;
    let to_t = t.pos - me.pos;
    if to_home.len() > 4.0 && dist > 7.0 {
        Plan::go(to_home, 0.55)
    } else if dist < 4.5 && facing_me > 0.7 {
        Plan::go(to_t, -0.7)
    } else {
        Plan::go(to_t, 0.0)
    }
}

/// Drifts around, dodges sideways when charged, rams whatever wanders in front.
fn wanderer(w: &World, i: usize, m: &mut BotMem) -> Plan {
    let me = &w.cars[i];
    if let Some((k, dist)) = threat(w, i)
        && dist < 7.0
    {
        let away = (me.pos - w.cars[k].pos).perp() * m.side;
        return Plan { dir: away, throttle: 1.0, strike: m.aggression > 0.7, tol: 0.6 };
    }
    let f = me.fwd();
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive {
            continue;
        }
        let d = c.pos - me.pos;
        let dist = d.len();
        if dist > 1.0 && dist < 7.0 && f.dot(d * (1.0 / dist)) > 0.93 {
            return Plan::strike(d, 0.2);
        }
    }
    if m.wander_t <= 0.0 || (m.wander - me.pos).len() < 3.0 {
        let a = m.rng.range(-PI, PI);
        let r = w.arena_r * m.rng.range(0.1, 0.7);
        m.wander = V2::from_angle(a) * r;
        m.wander_t = m.rng.range(1.5, 3.5);
    }
    Plan::go(m.wander - me.pos, 0.8)
}
