//! Procedural arenas. Size and obstacle layout are drawn from the match seed,
//! so every match is a different map and a replay needs nothing but the seed.
//!
//! Layouts have k-fold rotational symmetry (fair for every spawn, and they look
//! designed). Obstacles are capsules: a segment plus a radius (a pillar is a
//! zero-length capsule). Long walls are chains of short capsules so the
//! renderer can depth-sort them.

use crate::math::*;
use crate::rng::Rng;
use crate::world::{HALF_SEG, RADIUS};
use core::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug)]
pub struct Obstacle {
    pub a: V2,
    pub b: V2,
    pub r: f32,
    /// Farthest extent from the arena centre. Once the closing wall gets near
    /// this, the obstacle sinks into the floor and stops existing.
    pub reach: f32,
    pub lo: V2,
    pub hi: V2,
    pub active: bool,
}

impl Obstacle {
    pub fn new(a: V2, b: V2, r: f32) -> Self {
        let reach = a.len().max(b.len()) + r;
        let lo = V2::new(a.x.min(b.x) - r, a.y.min(b.y) - r);
        let hi = V2::new(a.x.max(b.x) + r, a.y.max(b.y) + r);
        Obstacle { a, b, r, reach, lo, hi, active: true }
    }

    /// Distance from point `p` to the obstacle's surface (negative inside).
    pub fn dist(&self, p: V2) -> f32 {
        (p - closest_pt_seg(p, self.a, self.b)).len() - self.r
    }
}

/// An opening in the arena wall. Angles are fixed, so openings narrow as the
/// arena closes (and are too narrow to fit a car by the end).
#[derive(Clone, Copy, Debug)]
pub struct Gap {
    pub angle: f32,
    /// Half-width, radians.
    pub half: f32,
}

impl Gap {
    /// Is a point at polar angle `a` inside the opening?
    #[inline]
    pub fn contains(&self, a: f32) -> bool {
        wrap_angle(a - self.angle).abs() < self.half
    }
}

pub struct Arena {
    pub r0: f32,
    pub layout: u8,
    pub obstacles: Vec<Obstacle>,
    pub gaps: Vec<Gap>,
}

pub const LAYOUTS: [&str; 6] = ["open", "pillars", "bunkers", "spokes", "scatter", "ring"];
const MAX_PIECE: f32 = 2.8;

fn rot(v: V2, a: f32) -> V2 {
    let (s, c) = (sin(a), cos(a));
    V2::new(v.x * c - v.y * s, v.x * s + v.y * c)
}

/// A wall from p to q, cut into pieces no longer than MAX_PIECE.
fn wall(out: &mut Vec<Obstacle>, p: V2, q: V2, r: f32) {
    let len = (q - p).len();
    let n = (len / MAX_PIECE).ceil().max(1.0) as usize;
    for k in 0..n {
        let a = p + (q - p) * (k as f32 / n as f32);
        let b = p + (q - p) * ((k + 1) as f32 / n as f32);
        out.push(Obstacle::new(a, b, r));
    }
}

fn pillar(out: &mut Vec<Obstacle>, p: V2, r: f32) {
    out.push(Obstacle::new(p, p, r));
}

/// `rev` selects the arena revision. Revisions only ever change what comes after
/// the obstacles, so every revision shares its obstacle layout with the others,
/// and old matches (rev 0) replay bit-for-bit.
pub fn generate(seed: u64, n: usize, rev: u8) -> Arena {
    let mut rng = Rng::new(seed, 0xA4E4A);
    let area = rng.range(170.0, 400.0);
    let r0 = (n as f32 * area / PI).sqrt().max(16.0);
    let layout = if rng.f32() < 0.12 { 0 } else { 1 + rng.below(5) as u8 };
    let k = 3 + rng.below(4) as usize;
    let sector = TAU / k as f32;
    let phase = rng.range(0.0, TAU);

    // One sector's worth, around angle 0; replicated k times below.
    let mut proto: Vec<Obstacle> = Vec::new();
    let mut centre: Vec<Obstacle> = Vec::new();
    match layout {
        1 => {
            // Pillar rings.
            let pr = rng.range(0.9, 1.8);
            pillar(&mut proto, V2::new(r0 * rng.range(0.3, 0.52), 0.0), pr);
            if rng.f32() < 0.6 {
                pillar(&mut proto, V2::from_angle(sector * 0.5) * (r0 * rng.range(0.58, 0.7)), pr * rng.range(0.6, 1.0));
            }
            if rng.f32() < 0.5 {
                pillar(&mut centre, V2::ZERO, rng.range(1.5, 2.8));
            }
        }
        2 => {
            // Bunkers: U-shaped shelters, opening inward or outward.
            let rr = r0 * rng.range(0.42, 0.6);
            let w = rng.range(2.0, 3.2);
            let d = rng.range(1.8, 2.8) * if rng.f32() < 0.5 { 1.0 } else { -1.0 };
            let t = 0.45;
            wall(&mut proto, V2::new(rr + d, -w), V2::new(rr + d, w), t);
            wall(&mut proto, V2::new(rr, -w), V2::new(rr + d, -w), t);
            wall(&mut proto, V2::new(rr, w), V2::new(rr + d, w), t);
            if rng.f32() < 0.4 {
                pillar(&mut centre, V2::ZERO, rng.range(1.2, 2.2));
            }
        }
        3 => {
            // Spokes: radial walls, sometimes with a gap to slip through.
            let r_in = r0 * rng.range(0.16, 0.28);
            let r_out = r0 * rng.range(0.48, 0.66);
            let t = rng.range(0.4, 0.6);
            if rng.f32() < 0.5 {
                let mid = (r_in + r_out) * 0.5;
                wall(&mut proto, V2::new(r_in, 0.0), V2::new(mid - 1.4, 0.0), t);
                wall(&mut proto, V2::new(mid + 1.4, 0.0), V2::new(r_out, 0.0), t);
            } else {
                wall(&mut proto, V2::new(r_in, 0.0), V2::new(r_out, 0.0), t);
            }
        }
        4 => {
            // Scatter: a few random pieces per sector.
            let m = 2 + rng.below(2);
            for _ in 0..m {
                let a = rng.range(0.0, sector);
                let p = V2::from_angle(a) * (r0 * rng.range(0.18, 0.66));
                if rng.f32() < 0.5 {
                    pillar(&mut proto, p, rng.range(0.7, 1.5));
                } else {
                    let o = V2::from_angle(rng.range(0.0, PI)) * rng.range(1.0, 2.2);
                    wall(&mut proto, p - o, p + o, rng.range(0.4, 0.6));
                }
            }
        }
        5 => {
            // Broken ring: arcs with k gaps.
            let rr = r0 * rng.range(0.36, 0.52);
            let gap = rng.range(0.25, 0.5) * sector;
            let t = 0.5;
            let span = sector - gap;
            let pieces = ((rr * span) / MAX_PIECE).ceil().max(1.0) as usize;
            for s in 0..pieces {
                let a0 = gap * 0.5 + span * s as f32 / pieces as f32;
                let a1 = gap * 0.5 + span * (s + 1) as f32 / pieces as f32;
                proto.push(Obstacle::new(V2::from_angle(a0) * rr, V2::from_angle(a1) * rr, t));
            }
            if rng.f32() < 0.5 {
                pillar(&mut centre, V2::ZERO, rng.range(1.2, 2.0));
            }
        }
        _ => {}
    }

    let mut obstacles = Vec::new();
    for j in 0..k {
        let a = phase + sector * j as f32;
        for o in &proto {
            obstacles.push(Obstacle::new(rot(o.a, a), rot(o.b, a), o.r));
        }
    }
    obstacles.extend(centre);
    // Keep a clear lane around the outer edge.
    obstacles.retain(|o| o.reach < r0 - 3.0);

    // Openings in the wall. Drive out (all of you) and you fall off the platform.
    let mut gaps = Vec::new();
    if rev == 0 {
        // Rev 0: none in about a quarter of arenas, else 2-4 narrow ones, evenly spaced.
        let roll = rng.f32();
        let ng = if roll < 0.25 { 0 } else { 2 + rng.below(3) as usize };
        if ng > 0 {
            let width = rng.range(6.0, 8.5); // arc length at full size
            let gphase = rng.range(0.0, TAU);
            for j in 0..ng {
                gaps.push(Gap { angle: wrap_angle(gphase + TAU * j as f32 / ng as f32), half: 0.5 * width / r0 });
            }
        }
    } else {
        // Rev 1: much more open. A few arenas stay closed; most have 2-5 openings
        // covering 22-45% of the rim; "islands" are 50-65% open.
        let roll = rng.f32();
        if roll >= 0.08 {
            let ng = 2 + rng.below(4) as usize;
            let open = if roll < 0.23 { rng.range(0.5, 0.65) } else { rng.range(0.22, 0.45) };
            let gphase = rng.range(0.0, TAU);
            for j in 0..ng {
                gaps.push(Gap { angle: wrap_angle(gphase + TAU * j as f32 / ng as f32), half: open * PI / ng as f32 });
            }
        }
    }
    Arena { r0, layout, obstacles, gaps }
}

/// Is a car at `pos` facing `angle` clear of every obstacle (with `margin` to spare)?
pub fn clear(obstacles: &[Obstacle], pos: V2, angle: f32, margin: f32) -> bool {
    let f = V2::from_angle(angle) * HALF_SEG;
    obstacles.iter().all(|o| {
        let (p, q) = closest_seg_seg_safe(pos - f, pos + f, o.a, o.b);
        (p - q).len() > RADIUS + o.r + margin
    })
}

/// Spawn spots on a ring, nudged off any obstacle. Car 0 spawns at the bottom of the screen.
pub fn spawns(arena: &Arena, n: usize, rng: &mut Rng, keep_car0: bool) -> Vec<(V2, f32)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base = PI * 0.5 + i as f32 / n as f32 * TAU + if i == 0 { 0.0 } else { rng.range(-0.08, 0.08) };
        let jitter = if i == 0 && keep_car0 { 0.0 } else { rng.range(-0.35, 0.35) };
        let mut chosen = None;
        'search: for rf in [0.68f32, 0.6, 0.76, 0.52, 0.84, 0.44] {
            for da in [0.0f32, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3] {
                let a = base + da;
                let pos = V2::from_angle(a) * (arena.r0 * rf);
                let angle = wrap_angle(a + PI + jitter);
                if clear(&arena.obstacles, pos, angle, 0.6) {
                    chosen = Some((pos, angle));
                    break 'search;
                }
            }
        }
        out.push(chosen.unwrap_or_else(|| (V2::from_angle(base) * (arena.r0 * 0.68), wrap_angle(base + PI))));
    }
    out
}
