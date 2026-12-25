//! HEIST (season 3): crews of bumper cars push loot into their own vaults.
//!
//! Each crew owns a vault: a garage set into the arena's rim, reached through
//! one narrow mouth (a gap in the wall). The play area itself stays a circle.
//! Gems are light (one car shoves them anywhere); the Core is heavy (one car
//! crawls with it, two crewmates pushing together make it fly). Loot only
//! counts while it sits inside a vault, so anything banked can be stolen back
//! out. Rammed-out cars respawn inside their own vault after a few seconds.
//! The clock is fixed; the crew with the most loot banked at the end wins.
//!
//! Nothing here is scripted into the evolved crews: raiding, guarding,
//! plugging a mouth, co-pushing the Core and what the roof lights mean are all
//! for evolution to find. `CrewStats` counts them so the viewer can show when
//! each one first appears.
//!
//! The remix (season 3.5) keeps all of that and adds, per match:
//!   a map from a pool (classic vaults, a turnstile sweeping the middle,
//!   sinkholes that swallow cars and loot, a walled keep with shared gates,
//!   pinball bumpers that kick), the Hex (cursed loot worth -3: plant it on a
//!   rival), a Jackpot (a second Core dropped at half time), and sometimes a
//!   fourth crew. The brains' senses are unchanged: pits, bars and bumpers show
//!   on the depth rays, and the Hex is loot with a negative value.

use crate::arena::{Gap, Obstacle};
use crate::bots::BotMem;
use crate::math::*;
use crate::rng::Rng;
use crate::world::*;
use core::f32::consts::{PI, TAU};

pub const ARENA_R: f32 = 30.0;
/// Match length, seconds.
pub const TIME: f32 = 60.0;
/// Vaults are keyholes: a funnel through a gap in the arena wall (WIDTH wide at the
/// rim), narrowing to a throat MOUTH wide, FUNNEL beyond it, opening into a round
/// room (wall radius ROOM_R) whose wall starts at the throat's edges.
pub const WIDTH: f32 = 9.0;
pub const MOUTH: f32 = 5.0;
pub const FUNNEL: f32 = 1.6;
pub const ROOM_R: f32 = 5.5;
pub const WALL_R: f32 = 0.45;
pub const RESPAWN: f32 = 4.0;
/// An empty tank warms up one blast in this long: at kickoff, after a respawn, after the last one is spent.
pub const BLAST_WARMUP: f32 = 15.0;
/// Bringing loot home loads a blast at once, up to this many in the tank.
pub const BLAST_TANK: u32 = 2;
/// A heist blast throws cars this hard and leaves rivals stunned for this long (crewmates are only pushed).
pub const BLAST_PUSH: f32 = 26.0;
pub const BLAST_STUN: f32 = 1.2;
/// Blasting takes everything the car has: the engine cuts out for this long (so a blast at
/// nothing costs you the race).
pub const BLAST_STALL: f32 = 0.7;
/// A new gem appears near the centre this often (up to MAX_LOOT pieces).
pub const SPAWN_EVERY: f32 = 8.0;
pub const MAX_LOOT: usize = 14;
pub const MAX_CREWS: usize = 4;
pub const MAX_PER: usize = 4;

/// Loot kinds: radius, mass, ground friction (m/s² of deceleration), value.
pub const GEM: (f32, f32, f32, i32) = (0.7, 0.6, 4.5, 1);
pub const CORE: (f32, f32, f32, i32) = (1.55, 4.0, 6.0, 5);
/// Cursed: counts against whoever's vault it ends up in.
pub const HEX: (f32, f32, f32, i32) = (0.8, 0.9, 4.5, -3);
/// The Jackpot (a second Core) drops at this time.
pub const JACKPOT_AT: f32 = 30.0;
const LOOT_DRAG: f32 = 0.3;
const E_LOOT_CAR: f32 = 0.2;
/// The front bumper is springier: hit loot square at speed and it flies (a shot).
const E_LOOT_BUMPER: f32 = 0.5;
/// Rubber on loot: what lets a car steer a gem it is pushing.
const MU_LOOT: f32 = 0.4;
const E_LOOT: f32 = 0.4;
pub const LOOT_STRIDE: usize = 8;
pub const VAULT_STRIDE: usize = 10;
pub const HAZARD_STRIDE: usize = 6;

/// The map pool. Classic is the original arena (with its three pillar layouts).
pub const MAPS: [&str; 5] = ["classic", "turnstile", "sinkholes", "fortress", "pinball"];
pub const MAP_CLASSIC: u8 = 0;
pub const MAP_TURNSTILE: u8 = 1;
pub const MAP_SINKHOLES: u8 = 2;
pub const MAP_FORTRESS: u8 = 3;
pub const MAP_PINBALL: u8 = 4;
/// A car falls once its centre is this far inside a pit's rim; loot once it is
/// mostly over the hole. Around the rim the floor slopes in (PIT_EDGE wide).
const PIT_FALL: f32 = 0.35;
const PIT_EDGE: f32 = 1.2;
const PIT_PULL: f32 = 7.0;
/// Bumpers fire whatever touches them off at this speed (heavy loot slower).
const KICK_CAR: f32 = 9.0;
const KICK_LOOT: f32 = 8.0;
/// Turnstile: a cross of two bars, this long from the hub, turning this fast (rad/s),
/// changing direction every TURN_FLIP seconds.
const BAR_HALF: f32 = 10.5;
pub(crate) const BAR_R: f32 = 0.5;
const BAR_W: f32 = 0.6;
const TURN_FLIP: f32 = 20.0;
const E_BAR: f32 = 0.5;
/// Fortress: the keep's wall radius and the width of its gates.
const KEEP_R: f32 = 11.5;
const GATE: f32 = 5.4;

#[derive(Clone, Copy, Debug)]
pub struct Pit {
    pub pos: V2,
    pub r: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Bumper {
    /// Index into the world's obstacles (it is a pillar there: rays and sight see it).
    pub obstacle: usize,
    pub pos: V2,
    pub r: f32,
    /// 1 on a kick, fading (viewer only).
    pub flash: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Turnstile {
    /// The hub (off the arena centre: the sweep is lopsided).
    pub hub: V2,
    pub angle: f32,
    pub omega: f32,
}

impl Turnstile {
    /// The two bars, crossing at the hub.
    pub fn bars(&self) -> [(V2, V2); 2] {
        let a = V2::from_angle(self.angle) * BAR_HALF;
        let b = a.perp();
        [(self.hub - a, self.hub + a), (self.hub - b, self.hub + b)]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Loot {
    pub pos: V2,
    pub vel: V2,
    pub r: f32,
    pub mass: f32,
    pub fr: f32,
    pub value: i32,
    pub heavy: bool,
    /// The half-time Jackpot drop.
    pub jackpot: bool,
    /// Vault (crew) it sits in, or -1.
    pub vault: i8,
    /// Last car to touch it, and that car's crew (-1: nobody yet).
    pub touch_car: i16,
    pub touch_crew: i8,
    /// Cars touching it this tick (bit per car).
    pub touchers: u32,
    /// Where it was at the last sample (for crediting pushes).
    pub last: V2,
    /// Crews this piece has already loaded a blast for (bit per crew): pushing it out and in again earns nothing.
    pub paid: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct Vault {
    pub crew: u8,
    /// Outward (towards the arena wall) and along the wall.
    pub u: V2,
    pub v: V2,
    pub angle: f32,
    /// Centre of the throat (the narrowest point of the mouth), and of the round room.
    pub mouth: V2,
    pub inner: V2,
    pub score: i32,
}

impl Vault {
    /// Is point `p` inside the vault: past the rim by `margin`, and in the funnel or
    /// `margin` in from the room's wall?
    pub fn contains(&self, p: V2, margin: f32) -> bool {
        let a = p.dot(self.u);
        if a <= ARENA_R + margin {
            return false;
        }
        if a < ARENA_R + FUNNEL {
            return p.dot(self.v).abs() < WIDTH * 0.5 - margin;
        }
        (p - self.inner).len() < ROOM_R - margin
    }
}

/// What each crew did in a match: the trainer's fitness inputs and the viewer's
/// "discoveries" (values are loot points; *_ticks count 60 Hz ticks).
#[derive(Clone, Copy, Debug, Default)]
pub struct CrewStats {
    /// Loot it pushed into its own vault / into someone else's.
    pub deposits: u32,
    pub gifts: u32,
    /// Loot it pushed out of a rival's vault, and loot rivals took out of its own.
    pub steals: u32,
    pub lost: u32,
    pub kos: u32,
    pub deaths: u32,
    /// The Core moving with two or more of the crew touching it.
    pub copush_ticks: u32,
    /// Its vault mouth blocked by its own loot / by one of its own cars sitting in it.
    pub plug_loot_ticks: u32,
    pub plug_car_ticks: u32,
    /// Car-ticks inside rival vaults, and inside its own while a rival is near.
    pub raid_ticks: u32,
    pub guard_ticks: u32,
    /// Car-ticks touching loot; roof light while doing that, and otherwise.
    pub carry_ticks: u32,
    pub sig_carry: f32,
    pub free_ticks: u32,
    pub sig_free: f32,
    pub sig_abs: f32,
    /// Value-weighted metres the crew pushed loot toward the back of its own vault
    /// (minus metres pushed away), counted only while one of its cars touches it.
    pub push: f32,
    /// Integral of banked score over time (score-seconds).
    pub banked: f32,
    pub blasts: u32,
    /// The Hex: pushed into a rival's vault / thrown back out of its own / let into its own.
    pub hexed: u32,
    pub purged: u32,
    pub self_hex: u32,
    /// Rivals it shoved into a sinkhole, and its own cars that fell in.
    pub pit_kos: u32,
    pub falls: u32,
    /// Loot it pushed into a pit (its own pushes only), and bumper kicks it caused on loot.
    pub sunk: u32,
    pub kicks: u32,
}

pub struct Heist {
    pub crews: usize,
    pub per: usize,
    pub vaults: Vec<Vault>,
    pub loot: Vec<Loot>,
    /// Seconds until each knocked-out car returns (0 while alive).
    pub respawn: Vec<f32>,
    /// Seconds until an empty tank has warmed up a blast (it only runs while the tank is empty).
    pub recharge: Vec<f32>,
    pub next_spawn: f32,
    pub stats: Vec<CrewStats>,
    pub winner: i32,
    /// The rim is open across each vault (side walls and lips take over there).
    pub gaps: Vec<Gap>,
    /// Which map (index into MAPS), and its hazards.
    pub map: u8,
    pub pits: Vec<Pit>,
    pub bumpers: Vec<Bumper>,
    pub turnstile: Option<Turnstile>,
    pub jackpot_done: bool,
    rng: Rng,
}

fn chain(a: V2, b: V2, r: f32, out: &mut Vec<Obstacle>) {
    // Long walls are chains of short capsules (the renderer depth-sorts pieces).
    let n = ((b - a).len() / 1.8).ceil().max(1.0) as usize;
    for k in 0..n {
        let p = a + (b - a) * (k as f32 / n as f32);
        let q = a + (b - a) * ((k + 1) as f32 / n as f32);
        out.push(Obstacle::new(p, q, r));
    }
}

fn new_loot(pos: V2, kind: (f32, f32, f32, i32)) -> Loot {
    Loot { pos, vel: V2::ZERO, r: kind.0, mass: kind.1, fr: kind.2, value: kind.3, heavy: kind.1 > 2.0, jackpot: false, vault: -1, touch_car: -1, touch_crew: -1, touchers: 0, last: pos, paid: 0 }
}

/// Points along an arc (radius r, from angle a0 to a1), as wall capsules.
fn arc(r: f32, a0: f32, a1: f32, out: &mut Vec<Obstacle>) {
    let n = ((a1 - a0).abs() * r / 1.7).ceil().max(1.0) as usize;
    for k in 0..n {
        let p = V2::from_angle(a0 + (a1 - a0) * (k as f32 / n as f32)) * r;
        let q = V2::from_angle(a0 + (a1 - a0) * ((k + 1) as f32 / n as f32)) * r;
        out.push(Obstacle::new(p, q, WALL_R));
    }
}

/// Half width of the clear lane kept in front of every vault mouth (the road home).
const LANE: f32 = 3.0;

/// A spot for a prop of radius `r`, d0..d1 from the centre: clear of the lanes in front
/// of the vault mouths, and `gap` clear of everything placed so far (which it then joins).
/// None when it can't find one.
fn scatter(sc: &mut Rng, placed: &mut Vec<(V2, f32)>, lanes: &[(V2, V2)], r: f32, d0: f32, d1: f32, gap: f32) -> Option<V2> {
    for _ in 0..48 {
        let p = V2::from_angle(sc.f32() * TAU) * (d0 + (d1 - d0) * sc.f32());
        let lane_ok = lanes.iter().all(|&(a, b)| (p - closest_pt_seg(p, a, b)).len() > r + LANE);
        if lane_ok && placed.iter().all(|&(q, qr)| (p - q).len() > r + qr + gap) {
            placed.push((p, r));
            return Some(p);
        }
    }
    None
}

impl Heist {
    /// Where car `slot` (0.. within its crew) of crew `k` comes back to life: inside its vault, facing out.
    pub fn respawn_spot(&self, k: usize, slot: usize, cars: &[Car], room: f32) -> (V2, f32) {
        // Back in the arena in front of the crew's own vault, facing the middle: never inside
        // the room (that's where the loot is). The first free spot down the road home (kept
        // clear of props) wins.
        let v = &self.vaults[k];
        let gap = if self.per > 1 { (4.8 / (self.per as f32 - 1.0)).min(2.4) } else { 0.0 };
        let t = (slot as f32 - (self.per as f32 - 1.0) * 0.5) * gap;
        let at = |d: f32| v.u * (ARENA_R - d) + v.v * t;
        for d in [4.0f32, 6.5, 9.0, 11.5] {
            let p = at(d);
            if cars.iter().all(|c| !c.alive || (c.pos - p).len() > room) && self.loot.iter().all(|l| (l.pos - p).len() > l.r + 1.8) {
                return (p, wrap_angle(v.angle + PI));
            }
        }
        (at(4.0), wrap_angle(v.angle + PI))
    }

    pub fn write_buffers(&self, loot: &mut Vec<f32>, vaults: &mut Vec<f32>, hazards: &mut Vec<f32>) {
        hazards.clear();
        for p in &self.pits {
            hazards.extend_from_slice(&[1.0, p.pos.x, p.pos.y, p.r, 0.0, 0.0]);
        }
        if let Some(t) = &self.turnstile {
            hazards.extend_from_slice(&[2.0, t.hub.x, t.hub.y, t.angle, BAR_HALF, BAR_R]);
        }
        for b in &self.bumpers {
            hazards.extend_from_slice(&[3.0, b.pos.x, b.pos.y, b.r, b.flash, 0.0]);
        }
        loot.clear();
        for l in &self.loot {
            loot.extend_from_slice(&[l.pos.x, l.pos.y, l.vel.x, l.vel.y, l.r, l.value as f32, l.vault as f32, l.touch_crew as f32]);
        }
        vaults.clear();
        for v in &self.vaults {
            vaults.extend_from_slice(&[v.mouth.x, v.mouth.y, v.inner.x, v.inner.y, v.angle, ROOM_R, WIDTH, MOUTH, v.score as f32, v.crew as f32]);
        }
    }

    /// Fitness inputs: how close loot outside any vault sits to crew `k`'s mouth (0..1 per point of value).
    pub fn closeness(&self, k: usize) -> f32 {
        let m = self.vaults[k].mouth;
        self.loot.iter().filter(|l| l.vault < 0).map(|l| l.value as f32 * (1.0 - (l.pos - m).len() / (2.0 * ARENA_R)).max(0.0)).sum()
    }
}

impl World {
    /// A HEIST match: `crews` crews of `per` cars, scripted crew bots in every seat
    /// (hand seats to evolved brains with `set_heist`). Seat i is crew i / per.
    /// The map comes from the seed.
    pub fn new_heist(seed: u64, crews: usize, per: usize, with_player: bool) -> World {
        Self::new_heist_on(seed, crews, per, with_player, -1)
    }

    /// As new_heist, on a given map (index into MAPS; negative: the seed picks).
    pub fn new_heist_on(seed: u64, crews: usize, per: usize, with_player: bool, force_map: i32) -> World {
        let crews = crews.clamp(2, MAX_CREWS);
        let per = per.clamp(1, MAX_PER);
        let n = crews * per;
        let mut w = World::new(seed, n, with_player, ARENA_REV);
        let mut rng = Rng::new(seed, 0x4e15);
        let off = rng.f32() * TAU;
        let layout = rng.below(3) as u8;
        let roll = rng.f32();
        let picked = if roll < 0.28 { MAP_CLASSIC } else { (1 + ((roll - 0.28) / 0.18) as u8).min(MAP_PINBALL) };
        let map = if force_map >= 0 && (force_map as usize) < MAPS.len() { force_map as u8 } else { picked };
        let hex_a = rng.f32() * TAU;
        let mut place = Rng::new(seed, 0x9e15);

        let mut obstacles = Vec::new();
        let mut vaults = Vec::new();
        let mut gaps = Vec::new();
        let ri = ARENA_R;
        let hw = WIDTH * 0.5;
        // Where the rim meets the side walls and the mouth's edges.
        let rim = |lat: f32| (ARENA_R * ARENA_R - lat * lat).sqrt();
        // No two wedges of the arena alike: the vaults sit at uneven spacing round the rim,
        // and the props are scattered per seed (their own stream, so the draws above keep their places).
        let mut sc = Rng::new(seed, 0x5ca7);
        let jit = if crews >= 4 { 0.22 } else { 0.32 };
        let angles: Vec<f32> = (0..crews).map(|k| wrap_angle(off + TAU * k as f32 / crews as f32 + (sc.f32() * 2.0 - 1.0) * jit)).collect();
        for k in 0..crews {
            let angle = angles[k];
            let u = V2::from_angle(angle);
            let v = u.perp();
            let at = |rad: f32, tan: f32| u * rad + v * tan;
            for s in [-1.0f32, 1.0] {
                // The funnel lips: from the rim (a stub inside it so nothing slips between) in to the throat.
                chain(at(rim(hw) - 0.4, s * hw), at(rim(hw), s * hw), WALL_R, &mut obstacles);
                chain(at(rim(hw), s * hw), at(ri + FUNNEL, s * MOUTH * 0.5), WALL_R, &mut obstacles);
            }
            // The round room: its wall runs from one edge of the throat, round the back, to the other.
            let throat = ri + FUNNEL;
            let reach = (ROOM_R * ROOM_R - MOUTH * MOUTH * 0.25).sqrt();
            let centre = u * (throat + reach);
            let a0 = PI - atan2(MOUTH * 0.5, reach);
            let n = ((2.0 * a0) * ROOM_R / 1.6).ceil() as usize;
            let on = |a: f32| centre + u * (cos(a) * ROOM_R) + v * (sin(a) * ROOM_R);
            for i in 0..n {
                let p = on(-a0 + 2.0 * a0 * i as f32 / n as f32);
                let q = on(-a0 + 2.0 * a0 * (i + 1) as f32 / n as f32);
                obstacles.push(Obstacle::new(p, q, WALL_R));
            }
            gaps.push(Gap { angle, half: atan2(hw, rim(hw)) });
            vaults.push(Vault { crew: k as u8, u, v, angle, mouth: u * throat, inner: centre, score: 0 });
        }
        // Angles halfway between neighbouring vaults (k + 0.5).
        let between = |k: usize| {
            let a = angles[k % crews];
            let mut d = wrap_angle(angles[(k + 1) % crews] - a);
            if d <= 0.0 {
                d += TAU;
            }
            a + d * 0.5
        };
        // The road home from each mouth stays clear.
        let lanes: Vec<(V2, V2)> = angles
            .iter()
            .map(|&a| {
                let u = V2::from_angle(a);
                (u * (ARENA_R - 1.0), u * (ARENA_R - 13.0))
            })
            .collect();
        let gem_spots: Vec<V2> = (0..crews).flat_map(|k| [-1.0f32, 1.0].map(|s| V2::from_angle(between(k) + s * 0.38) * 7.5)).collect();
        let mut placed: Vec<(V2, f32)> = Vec::new();
        let mut pits = Vec::new();
        let mut bumpers = Vec::new();
        let mut turnstile = None;
        let mut core_at = V2::ZERO;
        let mut hex_at = V2::from_angle(hex_a) * 10.0;
        match map {
            MAP_TURNSTILE => {
                // The hub sits off the middle; the Core starts by it, nearer the middle.
                let hub = V2::from_angle(sc.f32() * TAU) * (3.0 + 3.5 * sc.f32());
                obstacles.push(Obstacle::new(hub, hub, 1.3));
                turnstile = Some(Turnstile { hub, angle: off + 0.4, omega: BAR_W });
                let toward = (hub * -1.0).angle() + sc.f32() - 0.5;
                core_at = hub + V2::from_angle(toward) * 5.5;
                hex_at = V2::from_angle(hex_a) * 13.5;
                // A pillar or two out beyond the sweep.
                placed.push((hub, BAR_HALF + BAR_R));
                for _ in 0..1 + sc.below(2) {
                    let r = 1.0 + 0.6 * sc.f32();
                    if let Some(p) = scatter(&mut sc, &mut placed, &lanes, r, 13.0, 23.0, 2.0) {
                        obstacles.push(Obstacle::new(p, p, r));
                    }
                }
            }
            MAP_SINKHOLES => {
                // Pits of all sizes, scattered; never on a road home.
                placed.push((V2::ZERO, CORE.0 + 1.5));
                for g in &gem_spots {
                    placed.push((*g, GEM.0 + 0.4));
                }
                for _ in 0..crews + 1 + sc.below(3) as usize {
                    let r = 1.6 + 1.4 * sc.f32();
                    if let Some(p) = scatter(&mut sc, &mut placed, &lanes, r + PIT_EDGE, 6.0, 22.0, 1.8) {
                        pits.push(Pit { pos: p, r });
                    }
                }
                hex_at = V2::from_angle(hex_a) * 4.0;
            }
            MAP_FORTRESS => {
                // A walled keep holding all the loot. A gate between each pair of neighbours,
                // at uneven angles and widths, and sometimes a narrow extra one.
                let mut gates: Vec<(f32, f32)> =
                    (0..crews).map(|k| (between(k) + (sc.f32() * 2.0 - 1.0) * 0.3, GATE * (0.85 + 0.4 * sc.f32()) * 0.5 / KEEP_R)).collect();
                if sc.f32() < 0.5 {
                    let k = sc.below(crews as u32) as usize;
                    let (a, _) = gates[k];
                    let mut d = wrap_angle(gates[(k + 1) % crews].0 - a);
                    if d <= 0.0 {
                        d += TAU;
                    }
                    gates.push((a + d * 0.5, GATE * 0.4 / KEEP_R));
                }
                let g0 = gates[0].0;
                let mut gates: Vec<(f32, f32)> = gates
                    .iter()
                    .map(|&(a, h)| {
                        let mut r = wrap_angle(a - g0);
                        if r < 0.0 {
                            r += TAU;
                        }
                        (g0 + r, h)
                    })
                    .collect();
                gates.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(core::cmp::Ordering::Equal));
                for i in 0..gates.len() {
                    let (a, ha) = gates[i];
                    let (b, hb) = if i + 1 < gates.len() { gates[i + 1] } else { (gates[0].0 + TAU, gates[0].1) };
                    if b - hb > a + ha + 0.1 {
                        arc(KEEP_R, a + ha, b - hb, &mut obstacles);
                    }
                }
                hex_at = V2::from_angle(hex_a) * 5.0;
                placed.push((V2::ZERO, KEEP_R + 1.5));
                for _ in 0..1 + sc.below(2) {
                    let r = 1.0 + 0.6 * sc.f32();
                    if let Some(p) = scatter(&mut sc, &mut placed, &lanes, r, 15.0, 23.0, 2.0) {
                        obstacles.push(Obstacle::new(p, p, r));
                    }
                }
            }
            MAP_PINBALL => {
                // Kicking bumpers of a few sizes, scattered (one near the middle).
                let mut add = |p: V2, r: f32, obstacles: &mut Vec<Obstacle>| {
                    bumpers.push(Bumper { obstacle: obstacles.len(), pos: p, r, flash: 0.0 });
                    obstacles.push(Obstacle::new(p, p, r));
                };
                core_at = V2::from_angle(between(0)) * 4.4;
                placed.push((core_at, CORE.0 + 0.6));
                for g in &gem_spots {
                    placed.push((*g, GEM.0 + 0.4));
                }
                for i in 0..5 + sc.below(4) as usize {
                    let r = if i < 3 { 1.3 + 0.4 * sc.f32() } else { 0.8 + 0.3 * sc.f32() };
                    let (d0, d1) = if i == 0 { (0.0, 5.0) } else { (6.0, 22.0) };
                    if let Some(p) = scatter(&mut sc, &mut placed, &lanes, r, d0, d1, 2.6) {
                        add(p, r, &mut obstacles);
                    }
                }
            }
            _ => {
                // Classic: scattered cover (more of it in layouts 1 and 2, with a scrap wall or
                // two), and in layout 2 a big pillar near the middle the Core starts beside.
                if layout == 2 {
                    let p = V2::from_angle(sc.f32() * TAU) * (1.5 + 2.0 * sc.f32());
                    obstacles.push(Obstacle::new(p, p, 1.6));
                    core_at = p + (p * -1.0).norm_or(V2::new(1.0, 0.0)) * 4.2;
                    placed.push((p, 1.6));
                }
                placed.push((core_at, CORE.0 + 0.6));
                for g in &gem_spots {
                    placed.push((*g, GEM.0 + 0.4));
                }
                for _ in 0..[2u32, 4, 3][layout as usize] + sc.below(2) {
                    let r = 0.9 + 0.8 * sc.f32();
                    if let Some(p) = scatter(&mut sc, &mut placed, &lanes, r, 9.0, 23.0, 2.4) {
                        obstacles.push(Obstacle::new(p, p, r));
                    }
                }
                if layout >= 1 {
                    for _ in 0..1 + sc.below(2) {
                        let len = 3.0 + 2.5 * sc.f32();
                        if let Some(p) = scatter(&mut sc, &mut placed, &lanes, len * 0.5 + 0.5, 10.0, 21.0, 2.4) {
                            let d = V2::from_angle(sc.f32() * PI) * (len * 0.5);
                            obstacles.push(Obstacle::new(p - d, p + d, 0.5));
                        }
                    }
                }
            }
        }

        let mut loot = Vec::new();
        loot.push(new_loot(core_at, CORE));
        for g in &gem_spots {
            loot.push(new_loot(*g, GEM));
        }
        // The Hex: nudged clear of anything it landed on.
        for _ in 0..12 {
            let clear = loot.iter().all(|l: &Loot| (l.pos - hex_at).len() > l.r + HEX.0 + 0.6)
                && obstacles.iter().all(|o| o.dist(hex_at) > HEX.0 + 0.6)
                && pits.iter().all(|p: &Pit| (p.pos - hex_at).len() > p.r + PIT_EDGE + HEX.0);
            if clear {
                break;
            }
            hex_at = V2::from_angle(place.f32() * TAU) * hex_at.len().max(3.0);
        }
        loot.push(new_loot(hex_at, HEX));

        let mut h = Heist {
            crews,
            per,
            vaults,
            loot,
            respawn: vec![0.0; n],
            recharge: vec![BLAST_WARMUP; n],
            next_spawn: SPAWN_EVERY,
            stats: vec![CrewStats::default(); crews],
            winner: -1,
            gaps,
            map,
            pits,
            bumpers,
            turnstile,
            jackpot_done: false,
            rng,
        };
        for i in 0..n {
            let (k, slot) = (i / per, i % per);
            let vt = h.vaults[k];
            let t = (slot as f32 - (per as f32 - 1.0) * 0.5) * 2.6;
            let c = &mut w.cars[i];
            c.pos = vt.u * (ri - 4.0) + vt.v * t;
            c.angle = wrap_angle(vt.angle + PI);
            c.crew = k as u8;
            c.reload = 1e9; // no side shot in a heist
            c.blasts = 0;
            if !(with_player && i == 0) {
                c.brain = Brain::Crook;
            }
            c.mem = BotMem::new(seed, i as u64);
        }
        h.recount(&mut w.events, &mut w.cars, true);
        w.arena_r0 = ARENA_R;
        w.arena_r = ARENA_R;
        w.arena_min = ARENA_R;
        w.layout = 10 + layout;
        w.obstacles = obstacles;
        w.gaps.clear();
        w.obst_buf.clear();
        for o in &w.obstacles {
            // Reach 0: nothing here ever sinks (the arena doesn't close in a heist).
            w.obst_buf.extend_from_slice(&[o.a.x, o.a.y, o.b.x, o.b.y, o.r, 0.0]);
        }
        w.gap_buf.clear();
        w.heist = Some(Box::new(h));
        w.write_buffers();
        w
    }

    /// Hand car `i` to an evolved HEIST brain.
    pub fn set_heist(&mut self, i: usize, weights: Vec<f32>) {
        self.cars[i].brain = Brain::Heist;
        self.hbrains[i] = Some(crate::hattn::HBrain::new(weights));
        if self.render_enabled {
            self.write_buffers();
        }
    }

    pub(crate) fn step_heist(&mut self) {
        self.events.clear();
        if self.round_over {
            let lim = self.arena_r - RADIUS;
            for c in &mut self.cars {
                if !c.alive {
                    continue;
                }
                c.vel = c.vel * 0.93;
                c.omega *= 0.9;
                c.pos = c.pos + c.vel * DT;
                c.angle += c.omega * DT;
                let r = c.pos.len();
                if r > lim && r > 1e-3 {
                    c.pos = c.pos * (lim / r);
                    c.vel = c.vel * 0.5;
                }
                c.turbo_time = 0.0;
                c.slip = 0.0;
                c.input = Input::default();
            }
            if let Some(h) = self.heist.as_mut() {
                for l in &mut h.loot {
                    l.vel = l.vel * 0.9;
                    l.pos += l.vel * DT;
                }
            }
            if self.render_enabled {
                self.write_buffers();
            }
            return;
        }
        self.tick += 1;
        self.time += DT;
        let n = self.cars.len();

        // Respawns and new loot.
        {
            let h = self.heist.as_mut().unwrap();
            for i in 0..n {
                // An empty tank warms up a blast.
                if self.cars[i].alive && self.cars[i].blasts == 0 {
                    h.recharge[i] -= DT;
                    if h.recharge[i] <= 0.0 {
                        h.recharge[i] = BLAST_WARMUP;
                        self.cars[i].blasts = 1;
                    }
                }
                if self.cars[i].alive || h.respawn[i] <= 0.0 {
                    continue;
                }
                h.respawn[i] -= DT;
                if h.respawn[i] <= 0.0 {
                    h.respawn[i] = 0.0;
                    let (pos, angle) = h.respawn_spot(self.cars[i].crew as usize, i % h.per, &self.cars, if self.rig.is_some() { 4.2 } else { 2.8 });
                    let c = &mut self.cars[i];
                    c.pos = pos;
                    c.angle = angle;
                    c.vel = V2::ZERO;
                    c.omega = 0.0;
                    c.hp = MAX_HP;
                    c.alive = true;
                    c.spin_out = 0.0;
                    c.stun = 0.0;
                    c.slip = 0.0;
                    c.since_hit = 0.0;
                    c.energy = TURBO_START;
                    c.last_hit_by = -1;
                    c.last_touch = -1;
                    c.blasts = 0;
                    if let Some(r) = self.rig.as_mut() {
                        r.reset(i);
                    }
                    h.recharge[i] = BLAST_WARMUP;
                    self.events.push(Event { kind: EventKind::Respawn, a: i as i32, b: -1, pos, normal: angle, closing: 0.0, damage: 0.0 });
                }
            }
            if !h.jackpot_done && self.time >= JACKPOT_AT {
                h.jackpot_done = true;
                if h.loot.len() < MAX_LOOT {
                    let p = h.free_spot(&self.cars, &self.obstacles, CORE.0).unwrap_or(V2::ZERO);
                    let mut l = new_loot(p, CORE);
                    l.jackpot = true;
                    h.loot.push(l);
                    self.events.push(Event { kind: EventKind::Drop, a: h.loot.len() as i32 - 1, b: 1, pos: p, normal: 0.0, closing: 0.0, damage: CORE.3 as f32 });
                }
            }
            if self.time >= h.next_spawn {
                h.next_spawn += SPAWN_EVERY;
                if h.loot.len() < MAX_LOOT
                    && let Some(p) = h.free_spot(&self.cars, &self.obstacles, GEM.0)
                {
                    h.loot.push(new_loot(p, GEM));
                }
            }
            if let Some(t) = h.turnstile.as_mut() {
                // Turns one way, eases through a stop, turns back.
                t.omega = BAR_W * (2.5 * cos(PI * self.time / TURN_FLIP)).clamp(-1.0, 1.0);
                t.angle = wrap_angle(t.angle + t.omega * DT);
            }
            for b in h.bumpers.iter_mut() {
                b.flash = (b.flash - DT * 3.0).max(0.0);
            }
        }

        // Brains decide on the world as it stood at the start of the tick.
        for i in 0..n {
            if !self.cars[i].alive {
                continue;
            }
            match self.cars[i].brain {
                Brain::Player => {}
                Brain::Heist => {
                    if let Some(mut b) = self.hbrains[i].take() {
                        let input = b.think(self, i);
                        self.hbrains[i] = Some(b);
                        self.cars[i].input = input;
                    }
                }
                _ => {
                    let mut mem = self.cars[i].mem;
                    let input = crook_think(self, i, &mut mem);
                    let c = &mut self.cars[i];
                    c.mem = mem;
                    c.input = input;
                }
            }
        }

        if let Some(r) = self.rig.as_mut() {
            r.flex(&mut self.cars);
        }
        let time = self.time;
        for i in 0..n {
            if self.cars[i].alive {
                drive(&mut self.cars[i], i, time, false, true, &mut self.events, &mut self.pucks);
            }
        }
        let mut h = self.heist.take().unwrap();
        for i in 0..n {
            let c = &self.cars[i];
            if c.alive && c.input.blast && c.blasts > 0 && c.blast_cd <= 0.0 && c.stun <= 0.0 {
                let (pos, crew) = (c.pos, c.crew);
                self.blast(i, BLAST_PUSH, BLAST_STUN);
                self.cars[i].stun = self.cars[i].stun.max(BLAST_STALL);
                h.recharge[i] = BLAST_WARMUP;
                h.stats[crew as usize].blasts += 1;
                // The blast shoves loot too (heavy loot less).
                for l in &mut h.loot {
                    let d = l.pos - pos;
                    let dist = d.len();
                    if dist > BLAST_R {
                        continue;
                    }
                    let k = 1.0 - dist / BLAST_R;
                    l.vel += d.norm_or(V2::new(1.0, 0.0)) * (BLAST_IMPULSE * 0.6 * (0.35 + 0.65 * k) / l.mass);
                    l.touch_car = i as i16;
                    l.touch_crew = crew as i8;
                }
            }
        }

        // Loot slides and slows (drag plus ground friction).
        for l in &mut h.loot {
            l.vel -= l.vel * (LOOT_DRAG * DT);
            let s = l.vel.len();
            let dv = l.fr * DT;
            l.vel = if s <= dv { V2::ZERO } else { l.vel * ((s - dv) / s) };
            l.pos += l.vel * DT;
            l.touchers = 0;
        }

        if let Some(r) = self.rig.as_mut() {
            r.contacts(&mut self.cars, &mut h, &self.obstacles, self.arena_r, self.time, &mut self.events);
        } else {
            self.bare_contacts(&mut h);
        }

        // Bumpers kick, sinkholes pull and swallow.
        let mut fell = [false; MAX_CREWS * MAX_PER];
        h.hazards(&mut self.cars, &self.obstacles, &mut fell, &mut self.events);

        h.recount(&mut self.events, &mut self.cars, false);
        h.sample(&self.cars);

        // Knockouts (wrecked, or down a sinkhole): out for RESPAWN seconds, then back in front of the vault.
        for i in 0..n {
            if !self.cars[i].alive || (self.cars[i].hp > 0.0 && !fell[i]) {
                continue;
            }
            let c = &self.cars[i];
            let rival = |j: i32| j >= 0 && (j as usize) < n && self.cars[j as usize].crew != c.crew;
            // A fall is credited to the rival who last touched (or hit) the car, if recent.
            let killer = if !fell[i] {
                c.last_hit_by
            } else if rival(c.last_touch) && self.time - c.touch_t < CREDIT_TIME {
                c.last_touch
            } else if rival(c.last_hit_by) && self.time - c.touch_t < CREDIT_TIME {
                c.last_hit_by
            } else {
                -1
            };
            let c = &mut self.cars[i];
            c.alive = false;
            c.hp = 0.0;
            let (pos, crew) = (c.pos, c.crew as usize);
            h.respawn[i] = RESPAWN;
            h.stats[crew].deaths += 1;
            if fell[i] {
                h.stats[crew].falls += 1;
            }
            if killer >= 0 && (killer as usize) < n {
                let k = &mut self.cars[killer as usize];
                k.kos += 1;
                k.score += KO_BONUS;
                h.stats[k.crew as usize].kos += 1;
                if fell[i] {
                    h.stats[k.crew as usize].pit_kos += 1;
                }
            }
            self.events.push(Event { kind: EventKind::Ko, a: i as i32, b: killer, pos, normal: pos.angle(), closing: if fell[i] { 1.0 } else { 0.0 }, damage: 0.0 });
        }

        if self.time >= TIME {
            self.round_over = true;
            let best = h.vaults.iter().map(|v| v.score).max().unwrap_or(0);
            let leaders: Vec<usize> = (0..h.crews).filter(|&k| h.vaults[k].score == best).collect();
            h.winner = if best > 0 && leaders.len() == 1 { leaders[0] as i32 } else { -1 };
            self.winner = h.winner;
        }
        self.heist = Some(h);
        if self.render_enabled {
            self.write_buffers();
        }
    }
}

impl World {
    /// Contacts of a match without arms, pair by pair.
    fn bare_contacts(&mut self, h: &mut Heist) {
        let n = self.cars.len();
        // Car vs car (crewmates bounce but never damage each other).
        let reach = 2.0 * (HALF_SEG + RADIUS);
        for i in 0..n {
            for j in (i + 1)..n {
                if !self.cars[i].alive || !self.cars[j].alive {
                    continue;
                }
                if (self.cars[j].pos - self.cars[i].pos).len2() > reach * reach {
                    continue;
                }
                let friendly = self.cars[i].crew == self.cars[j].crew;
                let (lo, hi) = self.cars.split_at_mut(j);
                let (a, b) = (&mut lo[i], &mut hi[0]);
                if collide(a, b, i, j, self.time < GRACE, friendly, &mut self.events) {
                    a.last_touch = j as i32;
                    a.touch_t = self.time;
                    b.last_touch = i as i32;
                    b.touch_t = self.time;
                }
            }
        }

        // Car vs loot: the car is a capsule, loot a disc; mass-weighted push.
        for i in 0..n {
            if !self.cars[i].alive {
                continue;
            }
            for l in &mut h.loot {
                if push_loot(&mut self.cars[i], l) {
                    l.touchers |= 1 << i;
                    l.touch_car = i as i16;
                    l.touch_crew = self.cars[i].crew as i8;
                }
            }
        }
        // Loot vs loot.
        let m = h.loot.len();
        for a in 0..m {
            for b in (a + 1)..m {
                let (lo, hi) = h.loot.split_at_mut(b);
                bump_loot(&mut lo[a], &mut hi[0]);
            }
        }
        // The turnstile's bars: they move and nothing stops them (scenery below still has the last word).
        if let Some(t) = h.turnstile {
            for (a, b) in t.bars() {
                for i in 0..n {
                    if self.cars[i].alive {
                        bar_car(&mut self.cars[i], a, b, t.hub, t.omega);
                    }
                }
                for l in &mut h.loot {
                    bar_loot(l, a, b, t.hub, t.omega);
                }
            }
        }
        // Scenery: obstacles and the round wall, for cars and loot.
        let r = self.arena_r;
        for i in 0..n {
            if !self.cars[i].alive {
                continue;
            }
            for (oi, o) in self.obstacles.iter().enumerate() {
                obstacle_hit(&mut self.cars[i], i, o, oi, &mut self.events);
            }
            wall(&mut self.cars[i], i, r, &h.gaps, &mut self.events);
        }
        for l in &mut h.loot {
            for o in &self.obstacles {
                loot_obstacle(l, o);
            }
            let d = l.pos.len();
            if d + l.r > r && !h.gaps.iter().any(|g| g.contains(l.pos.angle())) {
                let nrm = l.pos.norm_or(V2::new(1.0, 0.0));
                l.pos = nrm * (r - l.r);
                let vn = l.vel.dot(nrm);
                if vn > 0.0 {
                    l.vel -= nrm * ((1.0 + E_LOOT) * vn);
                }
            }
        }
    }
}

impl Heist {
    /// A free spot near the middle for new loot of radius r (none after a few tries).
    fn free_spot(&mut self, cars: &[Car], obstacles: &[Obstacle], r: f32) -> Option<V2> {
        for _ in 0..8 {
            let p = V2::from_angle(self.rng.f32() * TAU) * (2.5 + 6.0 * self.rng.f32());
            let free = self.loot.iter().all(|l| (l.pos - p).len() > l.r + r + 0.8)
                && cars.iter().all(|c| !c.alive || (c.pos - p).len() > 2.8)
                && obstacles.iter().all(|o| o.dist(p) > r + 0.5)
                && self.pits.iter().all(|q| (q.pos - p).len() > q.r + PIT_EDGE + r);
            if free {
                return Some(p);
            }
        }
        None
    }

    /// Bumpers and sinkholes, for cars and loot. Cars that fall are flagged in `fell`.
    fn hazards(&mut self, cars: &mut [Car], obstacles: &[Obstacle], fell: &mut [bool], events: &mut Vec<Event>) {
        let n = cars.len();
        for bi in 0..self.bumpers.len() {
            let bm = self.bumpers[bi];
            for (i, c) in cars.iter_mut().enumerate() {
                if !c.alive {
                    continue;
                }
                let f = c.fwd() * HALF_SEG;
                let cp = closest_pt_seg(bm.pos, c.pos - f, c.pos + f);
                let d = cp - bm.pos;
                let reach = bm.r + RADIUS + 0.06;
                if d.len2() > reach * reach {
                    continue;
                }
                let nrm = d.norm_or((c.pos - bm.pos).norm_or(V2::new(1.0, 0.0)));
                let vn = c.vel.dot(nrm);
                if vn < KICK_CAR {
                    c.vel += nrm * (KICK_CAR - vn);
                    self.bumpers[bi].flash = 1.0;
                    events.push(Event { kind: EventKind::Obstacle, a: i as i32, b: bm.obstacle as i32, pos: bm.pos + nrm * bm.r, normal: (-nrm).angle(), closing: KICK_CAR, damage: 0.0 });
                }
            }
            for l in &mut self.loot {
                let d = l.pos - bm.pos;
                let reach = bm.r + l.r + 0.06;
                if d.len2() > reach * reach {
                    continue;
                }
                let nrm = d.norm_or(V2::new(1.0, 0.0));
                let kick = KICK_LOOT / l.mass.sqrt().max(1.0);
                let vn = l.vel.dot(nrm);
                if vn < kick {
                    l.vel += nrm * (kick - vn);
                    self.bumpers[bi].flash = 1.0;
                    if l.touch_crew >= 0 {
                        self.stats[l.touch_crew as usize].kicks += 1;
                    }
                }
            }
        }
        if self.pits.is_empty() {
            return;
        }
        for pi in 0..self.pits.len() {
            let pit = self.pits[pi];
            let inner = pit.r - PIT_FALL;
            let outer = pit.r + PIT_EDGE;
            for i in 0..n {
                let c = &mut cars[i];
                if !c.alive || fell[i] {
                    continue;
                }
                let d = c.pos - pit.pos;
                let dist = d.len();
                if dist < inner {
                    fell[i] = true;
                } else if dist < outer {
                    let k = 1.0 - (dist - inner) / (outer - inner);
                    c.vel -= d.norm_or(V2::new(1.0, 0.0)) * (PIT_PULL * k * DT);
                }
            }
        }
        for li in 0..self.loot.len() {
            let mut sunk = false;
            for pit in &self.pits {
                let l = &mut self.loot[li];
                let d = l.pos - pit.pos;
                let dist = d.len();
                if dist < pit.r - l.r * 0.4 {
                    sunk = true;
                    break;
                }
                let inner = pit.r - l.r * 0.4;
                let outer = pit.r + PIT_EDGE;
                if dist < outer {
                    let k = 1.0 - (dist - inner) / (outer - inner);
                    l.vel -= d.norm_or(V2::new(1.0, 0.0)) * (PIT_PULL * k * DT);
                }
            }
            if !sunk {
                continue;
            }
            // Gone down the hole: it turns up again near the middle.
            let (at, value, crew) = (self.loot[li].pos, self.loot[li].value, self.loot[li].touch_crew);
            if crew >= 0 {
                self.stats[crew as usize].sunk += 1;
            }
            events.push(Event { kind: EventKind::Sink, a: li as i32, b: crew as i32, pos: at, normal: 0.0, closing: 0.0, damage: value as f32 });
            let p = self.free_spot(cars, obstacles, self.loot[li].r).unwrap_or(V2::ZERO);
            let l = &mut self.loot[li];
            l.pos = p;
            l.last = p;
            l.vel = V2::ZERO;
            l.touch_car = -1;
            l.touch_crew = -1;
            events.push(Event { kind: EventKind::Drop, a: li as i32, b: 0, pos: p, normal: 0.0, closing: 0.0, damage: value as f32 });
        }
    }

    /// Which vault each piece of loot sits in; scores; deposit and steal events.
    fn recount(&mut self, events: &mut Vec<Event>, cars: &mut [Car], quiet: bool) {
        for v in &mut self.vaults {
            v.score = 0;
        }
        for l in &mut self.loot {
            // Hysteresis: in once well inside, out once clear of the walls.
            let mut now = -1i8;
            for v in &self.vaults {
                let inside = if l.vault == v.crew as i8 { v.contains(l.pos, -l.r) } else { v.contains(l.pos, l.r * 0.5) };
                if inside {
                    now = v.crew as i8;
                    break;
                }
            }
            if now != l.vault && !quiet {
                let who = l.touch_car as i32;
                let tc = l.touch_crew;
                let good = l.value > 0;
                let v = l.value.unsigned_abs();
                if l.vault >= 0 {
                    let from = l.vault as usize;
                    if good {
                        if tc >= 0 && tc as usize != from {
                            self.stats[tc as usize].steals += v;
                        }
                        self.stats[from].lost += v;
                    } else if tc == from as i8 {
                        self.stats[from].purged += 1;
                    }
                    events.push(Event { kind: EventKind::Steal, a: who, b: from as i32, pos: l.pos, normal: 0.0, closing: 0.0, damage: l.value as f32 });
                }
                if now >= 0 {
                    if !good {
                        if tc == now {
                            self.stats[now as usize].self_hex += 1;
                        } else if tc >= 0 {
                            self.stats[tc as usize].hexed += 1;
                        }
                    } else if tc == now {
                        self.stats[now as usize].deposits += v;
                        if who >= 0 {
                            let c = &mut cars[who as usize];
                            c.score += 10.0 * l.value as f32;
                            if c.alive && l.paid >> now & 1 == 0 {
                                l.paid |= 1 << now;
                                c.blasts = (c.blasts + 1).min(BLAST_TANK);
                            }
                        }
                    } else if tc >= 0 {
                        self.stats[tc as usize].gifts += v;
                    }
                    events.push(Event { kind: EventKind::Deposit, a: who, b: now as i32, pos: l.pos, normal: 0.0, closing: 0.0, damage: l.value as f32 });
                }
            }
            l.vault = now;
            if now >= 0 {
                self.vaults[now as usize].score += l.value;
            }
        }
    }

    /// How far car `i`'s empty tank has warmed up, 0..1 (0 when it holds a blast).
    pub fn warm(&self, i: usize, c: &Car) -> f32 {
        if c.blasts == 0 { (1.0 - self.recharge[i] / BLAST_WARMUP).clamp(0.0, 1.0) } else { 0.0 }
    }

    /// Per-tick behaviour counters (bookkeeping only; nothing here steers the cars).
    fn sample(&mut self, cars: &[Car]) {
        for k in 0..self.crews {
            self.stats[k].banked += self.vaults[k].score as f32 * DT;
        }
        for l in self.loot.iter_mut() {
            if l.touchers != 0 {
                for k in 0..self.crews {
                    if (0..cars.len()).any(|i| l.touchers & (1 << i) != 0 && cars[i].crew as usize == k) {
                        let goal = self.vaults[k].inner;
                        let gain = (l.last - goal).len() - (l.pos - goal).len();
                        self.stats[k].push += l.value as f32 * gain.clamp(-0.5, 0.5);
                    }
                }
            }
            l.last = l.pos;
        }
        for l in &self.loot {
            if !l.heavy || l.vel.len() < 0.8 {
                continue;
            }
            for k in 0..self.crews {
                let mates = (0..cars.len()).filter(|&i| l.touchers & (1 << i) != 0 && cars[i].crew as usize == k).count();
                if mates >= 2 {
                    self.stats[k].copush_ticks += 1;
                }
            }
        }
        for k in 0..self.crews {
            let v = self.vaults[k];
            // Loot sitting in the doorway itself.
            if self.loot.iter().any(|l| (l.pos.dot(v.u) - (ARENA_R + FUNNEL)).abs() < l.r + 0.3 && l.pos.dot(v.v).abs() < MOUTH * 0.5) {
                self.stats[k].plug_loot_ticks += 1;
            }
            if cars.iter().any(|c| c.alive && c.crew as usize == k && (c.pos - v.mouth).len() < 1.6 && c.vel.len() < 1.5) {
                self.stats[k].plug_car_ticks += 1;
            }
        }
        for (i, c) in cars.iter().enumerate() {
            if !c.alive {
                continue;
            }
            let k = c.crew as usize;
            let s = &mut self.stats[k];
            for v in &self.vaults {
                if v.contains(c.pos, 0.0) {
                    if v.crew as usize != k {
                        s.raid_ticks += 1;
                    } else if cars.iter().any(|e| e.alive && e.crew as usize != k && (e.pos - v.mouth).len() < 8.0) {
                        s.guard_ticks += 1;
                    }
                }
            }
            let carrying = self.loot.iter().any(|l| l.touchers & (1 << i) != 0);
            s.sig_abs += c.signal.abs();
            if carrying {
                s.carry_ticks += 1;
                s.sig_carry += c.signal;
            } else {
                s.free_ticks += 1;
                s.sig_free += c.signal;
            }
        }
    }
}

/// Car (capsule) against loot (disc). Returns true if they touch.
fn push_loot(c: &mut Car, l: &mut Loot) -> bool {
    let f = c.fwd() * HALF_SEG;
    let reach = HALF_SEG + RADIUS + l.r;
    if (l.pos - c.pos).len2() > reach * reach {
        return false;
    }
    let cp = closest_pt_seg(l.pos, c.pos - f, c.pos + f);
    let d = l.pos - cp;
    let rr = RADIUS + l.r;
    let dist2 = d.len2();
    if dist2 >= rr * rr {
        return false;
    }
    let dist = dist2.sqrt();
    let nrm = if dist > 1e-5 { d * (1.0 / dist) } else { (l.pos - c.pos).norm_or(c.fwd()) };
    let pen = rr - dist;
    let (ic, il) = (1.0 / MASS, 1.0 / l.mass);
    c.pos -= nrm * (pen * ic / (ic + il));
    l.pos += nrm * (pen * il / (ic + il));
    let p = cp + nrm * RADIUS;
    let ra = p - c.pos;
    let vc = c.vel + wcross(c.omega, ra);
    let rel = l.vel - vc;
    let vn = rel.dot(nrm);
    if vn < 0.0 {
        // Square on the front bumper (the capsule's front cap, facing ahead) is a shot.
        let front = (cp - c.pos).dot(c.fwd()) > HALF_SEG - 1e-3 && nrm.dot(c.fwd()) > 0.5;
        let e = if front { E_LOOT_BUMPER } else { E_LOOT_CAR };
        let rn = ra.cross(nrm);
        let j = -(1.0 + e) * vn / (ic + rn * rn / INERTIA + il);
        let imp = nrm * j;
        c.vel -= imp * ic;
        c.omega -= ra.cross(imp) / INERTIA;
        l.vel += imp * il;
        // Friction along the contact: the loot is dragged with the bumper instead of squirting off.
        let t = rel - nrm * vn;
        let tl = t.len();
        if tl > 1e-4 {
            let td = t * (1.0 / tl);
            let rt = ra.cross(td);
            let jt = (tl / (ic + rt * rt / INERTIA + il)).min(MU_LOOT * j);
            let timp = td * jt;
            l.vel -= timp * il;
            c.vel += timp * ic;
            c.omega += ra.cross(timp) / INERTIA;
        }
    }
    true
}

/// Car against a turnstile bar a-b turning at omega about the hub.
fn bar_car(c: &mut Car, a: V2, b: V2, hub: V2, omega: f32) {
    let f = c.fwd() * HALF_SEG;
    let (cp, op) = closest_seg_seg_safe(c.pos - f, c.pos + f, a, b);
    let d = cp - op;
    let rr = RADIUS + BAR_R;
    let dist2 = d.len2();
    if dist2 >= rr * rr {
        return;
    }
    let dist = dist2.sqrt();
    let n = if dist > 1e-5 { d * (1.0 / dist) } else { (c.pos - op).norm_or(V2::new(1.0, 0.0)) };
    c.pos += n * (rr - dist);
    let p = op + n * BAR_R;
    let r = p - c.pos;
    let v = c.vel + wcross(c.omega, r) - wcross(omega, p - hub);
    let vn = v.dot(n);
    if vn >= 0.0 {
        return;
    }
    let rn = r.cross(n);
    let inv = 1.0 / MASS + rn * rn / INERTIA;
    let imp = n * (-(1.0 + E_BAR) * vn / inv);
    c.vel += imp * (1.0 / MASS);
    c.omega += r.cross(imp) / INERTIA;
}

fn bar_loot(l: &mut Loot, a: V2, b: V2, hub: V2, omega: f32) {
    let cp = closest_pt_seg(l.pos, a, b);
    let d = l.pos - cp;
    let rr = l.r + BAR_R;
    let dist2 = d.len2();
    if dist2 >= rr * rr {
        return;
    }
    let dist = dist2.sqrt();
    let nrm = if dist > 1e-5 { d * (1.0 / dist) } else { (b - a).norm_or(V2::new(1.0, 0.0)).perp() * if omega >= 0.0 { 1.0 } else { -1.0 } };
    l.pos += nrm * (rr - dist);
    let vn = (l.vel - wcross(omega, cp + nrm * BAR_R - hub)).dot(nrm);
    if vn < 0.0 {
        l.vel -= nrm * ((1.0 + E_BAR) * vn);
    }
}

fn bump_loot(a: &mut Loot, b: &mut Loot) {
    let d = b.pos - a.pos;
    let rr = a.r + b.r;
    let dist2 = d.len2();
    if dist2 >= rr * rr {
        return;
    }
    let dist = dist2.sqrt();
    let nrm = if dist > 1e-5 { d * (1.0 / dist) } else { V2::new(1.0, 0.0) };
    let (ia, ib) = (1.0 / a.mass, 1.0 / b.mass);
    let pen = rr - dist;
    a.pos -= nrm * (pen * ia / (ia + ib));
    b.pos += nrm * (pen * ib / (ia + ib));
    let vn = (b.vel - a.vel).dot(nrm);
    if vn < 0.0 {
        let j = -(1.0 + E_LOOT) * vn / (ia + ib);
        a.vel -= nrm * (j * ia);
        b.vel += nrm * (j * ib);
    }
}

fn loot_obstacle(l: &mut Loot, o: &Obstacle) {
    if l.pos.x + l.r < o.lo.x || l.pos.x - l.r > o.hi.x || l.pos.y + l.r < o.lo.y || l.pos.y - l.r > o.hi.y {
        return;
    }
    let cp = closest_pt_seg(l.pos, o.a, o.b);
    let d = l.pos - cp;
    let rr = l.r + o.r;
    let dist2 = d.len2();
    if dist2 >= rr * rr {
        return;
    }
    let dist = dist2.sqrt();
    let nrm = if dist > 1e-5 { d * (1.0 / dist) } else { l.pos.norm_or(V2::new(1.0, 0.0)) * -1.0 };
    l.pos += nrm * (rr - dist);
    let vn = l.vel.dot(nrm);
    if vn < 0.0 {
        l.vel -= nrm * ((1.0 + E_LOOT) * vn);
    }
}

// ---------------------------------------------------------------- scripted crew bot

/// A plain, readable crew bot: the first two cars of a crew push the best loot
/// home (the second goes for the Core), the third guards the vault and rams
/// raiders. A baseline to beat and a sparring partner, not a target to copy.
pub fn crook_think(w: &World, i: usize, m: &mut BotMem) -> Input {
    let me = &w.cars[i];
    // Unstick: pressing on but going nowhere for a while → back off with the wheel flipped.
    if m.wander_t < 0.0 {
        m.wander_t += DT;
        let mut inp = crook_plan(w, i, m);
        inp.throttle = -0.8;
        inp.steer = -inp.steer;
        inp.turbo = false;
        return inp;
    }
    let inp = crook_plan(w, i, m);
    // Trying to move or turn, but neither moving nor turning.
    let trying = inp.throttle > 0.3 || inp.steer.abs() > 0.5;
    if trying && me.vel.len() < 0.8 && me.omega.abs() < 0.6 {
        m.wander_t += DT;
        if m.wander_t > 0.8 {
            m.wander_t = -0.5;
        }
    } else {
        m.wander_t = 0.0;
    }
    inp
}

fn crook_plan(w: &World, i: usize, m: &mut BotMem) -> Input {
    let h = w.heist.as_ref().unwrap();
    let me = &w.cars[i];
    let k = me.crew as usize;
    let home = h.vaults[k];
    let slot = i % h.per;
    m.retarget -= DT;

    // The guard: rams any rival near the vault mouth, otherwise waits beside it (out of the way).
    if slot == 2 {
        let raider = w
            .cars
            .iter()
            .enumerate()
            .filter(|(_, c)| c.alive && c.crew as usize != k && ((c.pos - home.mouth).len() < 9.0 || home.contains(c.pos, -1.0)))
            .min_by(|a, b| (a.1.pos - me.pos).len2().total_cmp(&(b.1.pos - me.pos).len2()));
        if let Some((_, e)) = raider {
            let lead = e.pos + e.vel * 0.25;
            return steer_to(w, me, lead, 1.0, (lead - me.pos).len() < 6.0, -1.0);
        }
        let post = home.mouth - home.u * 3.0 + home.v * (3.4 * m.side);
        let d = (post - me.pos).len();
        if d > 1.2 {
            return steer_to(w, me, post, (d / 4.0).min(1.0), false, -1.0);
        }
        let face = home.mouth - home.u * 10.0;
        let mut inp = steer_to(w, me, face, 0.0, false, -1.0);
        inp.throttle = 0.0;
        return inp;
    }

    // Pushers keep a target (loot not yet home) until it stops making progress.
    m.ban_t -= DT;
    if m.ban_t <= 0.0 {
        m.ban = -1;
    }
    // Loot counts as home once it's well inside (not left in the doorway).
    let home_safe = |l: &Loot| l.vault == k as i8 && l.pos.dot(home.u) > ARENA_R + FUNNEL + 1.6;
    let valid = |t: i32| t >= 0 && (t as usize) < h.loot.len() && !home_safe(&h.loot[t as usize]) && t != m.ban;
    // A crewmate lit up and pushing the Core nearby: go help.
    let mut help = -1i32;
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive || c.crew as usize != k || c.signal < 0.5 {
            continue;
        }
        if let Some(li) = h.loot.iter().position(|l| l.heavy && l.touchers & (1 << j) != 0)
            && (h.loot[li].pos - me.pos).len() < 16.0
            && li as i32 != m.ban
        {
            help = li as i32;
        }
    }
    if help >= 0 && m.target != help {
        m.target = help;
        m.retarget = 1.5;
        m.stuck_t = 0.0;
        m.prog = f32::MAX;
    }
    if m.retarget <= 0.0 || !valid(m.target) {
        let mut best = -1i32;
        let mut best_s = f32::NEG_INFINITY;
        for (li, l) in h.loot.iter().enumerate() {
            if !valid(li as i32) || l.value <= 0 {
                continue;
            }
            let dist = (l.pos - me.pos).len() + (l.pos - home.mouth).len() * 0.5;
            let mut s = l.value as f32 * if l.heavy { if slot == 1 { 1.2 } else { 0.1 } } else { 1.0 } / (dist + 4.0);
            if l.vault >= 0 && l.vault != k as i8 {
                s *= 0.5; // raiding is slower
            } else if l.vault == k as i8 {
                s *= 2.0; // tidy it in, it's right there
            }
            if li as i32 == m.target {
                s *= 1.3; // stick with it
            }
            if s > best_s {
                best_s = s;
                best = li as i32;
            }
        }
        if best != m.target {
            m.stuck_t = 0.0;
            m.prog = f32::MAX;
        }
        m.target = best;
        m.retarget = 1.0;
    }
    if m.target < 0 {
        return steer_to(w, me, home.mouth - home.u * 4.0, 0.6, false, 0.0);
    }
    let li = m.target as usize;
    let l = h.loot[li];

    // Somebody else's car on my loot: ram it off.
    let thief = w
        .cars
        .iter()
        .filter(|c| c.alive && c.crew as usize != k && (c.pos - l.pos).len() < l.r + 3.0 && (c.pos - me.pos).len() < 9.0)
        .min_by(|a, b| (a.pos - me.pos).len2().total_cmp(&(b.pos - me.pos).len2()));
    if let Some(e) = thief
        && me.hp > 30.0
    {
        let lead = e.pos + e.vel * 0.2;
        return steer_to(w, me, lead, 1.0, true, 0.0);
    }

    // Where it should go next: out of a rival vault through its mouth, along the
    // rim if it's pinned there, lined up in front of my mouth, through it, then deep inside.
    let ri = ARENA_R;
    let lat = l.pos.dot(home.v);
    let rad = l.pos.dot(home.u);
    let off_rim = wrap_angle(home.angle - l.pos.angle());
    let pinned = l.vault < 0 && l.pos.len() > ARENA_R - l.r - 1.9 && off_rim.abs() > 0.19;
    let past = rad > ri + FUNNEL - 0.4 && lat.abs() < WIDTH * 0.5;
    let beside = !l.heavy && rad > ri - 2.5 && lat.abs() < 6.0;
    let gd = if l.vault >= 0 {
        let rv = &h.vaults[l.vault as usize];
        (rv.mouth - rv.u * 3.0 - l.pos).norm_or(rv.u * -1.0)
    } else if past {
        (home.inner + home.u * 1.5 - l.pos).norm_or(home.u)
    } else if beside {
        // Right beside the mouth: shove it in on the diagonal.
        (home.mouth + home.u * 2.0 - l.pos).norm_or(home.u)
    } else if pinned {
        // Along the rim, out of reach from behind: slide it along the wall toward the mouth.
        let t = l.pos.norm_or(home.u).perp();
        if off_rim > 0.0 { t } else { t * -1.0 }
    } else if lat.abs() > if l.heavy { 0.35 } else { 1.1 } && rad > ri - if l.heavy { 9.0 } else { 5.0 } {
        // Close but off to the side: line it up in front of the mouth first.
        (home.mouth - home.u * if l.heavy { 5.0 } else { 3.5 } - l.pos).norm_or(home.u)
    } else {
        (home.mouth + home.u * 1.0 - l.pos).norm_or(home.u)
    };
    let perp = gd.perp();
    // Two on the Core push side by side.
    let off = if l.heavy { if slot == 1 { 0.95 } else { -0.95 } } else { 0.0 };
    let anchor = l.pos + perp * off;
    let stand = l.r + RADIUS + HALF_SEG + 0.3;
    let behind = anchor - gd * stand;

    // Progress check: car closing on its spot plus loot closing on the goal.
    let pot = (behind - me.pos).len() + 2.0 * (home.mouth - l.pos).len();
    m.stuck_t += DT;
    if m.stuck_t > 2.5 {
        if pot > m.prog - 2.0 {
            m.ban = li as i32;
            m.ban_t = 4.0;
            m.retarget = 0.0;
        }
        m.prog = pot;
        m.stuck_t = 0.0;
    }

    // In the loot's frame: how far behind it I am, and how far off the push line.
    let rel = me.pos - anchor;
    let back = -rel.dot(gd);
    let side_off = rel.dot(perp);
    let sig = if l.heavy { 1.0 } else { 0.0 };
    let at_spot = (behind - me.pos).len() < 1.4;
    if back > stand - 1.2 && side_off.abs() < if at_spot { 1.2 } else { 0.8 } {
        // Lined up: push through the loot's centre, steering back onto the line.
        let aim = anchor + gd * 2.5 - perp * (side_off * 1.5);
        let to_goal = if pinned { 9.0 } else { (home.mouth - l.pos).len() };
        let thr = if l.heavy { 1.0 } else { (to_goal / 10.0).clamp(0.5, 0.9) };
        m.wobble_t = 1.0;
        return steer_avoid(w, me, aim, thr, sig, li as i32);
    }
    // Get behind it. If it's in the way, swing round its side first.
    let path = behind - me.pos;
    let t = ((anchor - me.pos).dot(path) / path.len2().max(1e-4)).clamp(0.0, 1.0);
    let blocked = !past && (me.pos + path * t - anchor).len() < l.r + RADIUS + 0.6 && back < stand - 0.5;
    let s = if side_off.abs() > 0.2 { side_off.signum() } else { m.side };
    // A detour point has to be somewhere a car can actually be.
    let reachable = |p: V2| p.len() < ARENA_R - 1.2 || h.vaults.iter().any(|v| v.contains(p, 1.4));
    let via = if blocked {
        let a = anchor + perp * (s * (l.r + 2.4)) - gd * 0.8;
        let b = anchor - perp * (s * (l.r + 2.4)) - gd * 0.8;
        if reachable(a) { a } else if reachable(b) { b } else { behind }
    } else {
        behind
    };
    let dist = (via - me.pos).len();
    let near = ((anchor - me.pos).len() - stand).max(0.0);
    let thr = (dist / 3.0).clamp(0.4, 1.0).min((near / 4.0).max(0.4));
    m.wobble_t = if blocked { 2.0 } else { 3.0 };
    steer_avoid(w, me, via, thr, sig, li as i32)
}

/// steer_to, but swerving round loot (other than `keep`) and cars in the way.
fn steer_avoid(w: &World, me: &Car, target: V2, throttle: f32, signal: f32, keep: i32) -> Input {
    let h = w.heist.as_ref().unwrap();
    let dir = (target - me.pos).norm_or(me.fwd());
    let span = (target - me.pos).len().min(6.0);
    let mut push = 0.0f32;
    let mut dodge = |p: V2, r: f32| {
        let d = p - me.pos;
        let along = d.dot(dir);
        if along <= 0.0 || along > span {
            return;
        }
        let lat = d.cross(dir); // + : obstacle on the right of the path
        let clear = r + RADIUS + 0.5;
        if lat.abs() < clear {
            let k = (1.0 - lat.abs() / clear) * (1.0 - along / (span + 1.0));
            push += if lat >= 0.0 { k } else { -k };
        }
    };
    for (li, l) in h.loot.iter().enumerate() {
        if li as i32 != keep {
            dodge(l.pos, l.r);
        }
    }
    for c in &w.cars {
        if c.alive && !core::ptr::eq(c, me) {
            dodge(c.pos, HALF_SEG);
        }
    }
    let t = if push != 0.0 { me.pos + (dir + dir.perp() * (push.clamp(-1.0, 1.0) * 1.4)).norm_or(dir) * span.max(2.0) } else { target };
    steer_to(w, me, t, throttle, false, signal)
}

fn steer_to(w: &World, me: &Car, target: V2, throttle: f32, ram: bool, signal: f32) -> Input {
    let f = me.fwd();
    let mut dir = (target - me.pos).norm_or(f);
    // Feel ahead for walls and pillars (unless the target is nearer); veer toward the clearer side.
    let tdist = (target - me.pos).len();
    if !ram && tdist > 3.5 && w.ray(me.pos, f, 4.0) < 3.0 {
        let r = f.perp();
        let left = w.ray(me.pos, (f + r).norm_or(r), 5.0);
        let right = w.ray(me.pos, (f - r).norm_or(r), 5.0);
        dir = (dir + if left > right { r } else { r * -1.0 } * 1.2).norm_or(dir);
    }
    let err = atan2(f.cross(dir), f.dot(dir));
    let steer = (err * 2.6).clamp(-1.0, 1.0);
    // Bumper cars pivot in place, and reversing flips the wheel: turn first, then go.
    let thr = if err.abs() > 1.2 { 0.0 } else if err.abs() > 0.6 { throttle * 0.4 } else { throttle };
    let turbo = ram && err.abs() < 0.2 && me.energy >= TURBO_COST;
    Input { throttle: thr, steer, turbo, use_item: false, blast: false, signal, sw: [false; 2] }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet() -> World {
        let mut w = World::new_heist_on(3, 3, 3, false, 0);
        w.render_enabled = false;
        w
    }

    /// Blast at a car `d` metres away, then let everyone coast: how far it is thrown, and its stun.
    fn throw(rival: bool, d: f32, push: f32, stun: f32) -> (f32, f32) {
        let mut w = quiet();
        let j = if rival { 3 } else { 1 };
        w.cars[0].pos = V2::ZERO;
        w.cars[0].blasts = 1;
        w.cars[j].pos = V2::new(d, 0.0);
        w.cars[j].angle = 1.0;
        for (i, c) in w.cars.iter_mut().enumerate() {
            c.vel = V2::ZERO;
            c.alive = i == 0 || i == j;
        }
        w.blast(0, push, stun);
        let hit = w.cars[j].stun;
        let mut far = 0f32;
        for _ in 0..150 {
            let mut c = w.cars[j];
            c.input = Input::default();
            drive(&mut c, j, 1.0, false, true, &mut w.events, &mut w.pucks);
            w.cars[j] = c;
            far = far.max(c.pos.x - d);
        }
        (far, hit)
    }

    #[test]
    fn blasts_throw_farther_and_stun_rivals_only() {
        for d in [2.5, 4.0, 6.0] {
            let (old, _) = throw(true, d, BLAST_IMPULSE, 0.0);
            let (new, stun) = throw(true, d, BLAST_PUSH, BLAST_STUN);
            println!("rival at {d} m: thrown {old:.1} m before, {new:.1} m now, stunned {stun:.1} s");
            assert!(new > 1.4 * old && stun == BLAST_STUN);
            let (mate, stun) = throw(false, d, BLAST_PUSH, BLAST_STUN);
            println!("  crewmate thrown {mate:.1} m, stunned {stun:.1} s");
            assert!(mate > 1.0 && stun == 0.0);
        }
    }

    #[test]
    fn the_tank_starts_empty_and_warms_up_one_blast() {
        let mut w = quiet();
        assert!(w.cars.iter().all(|c| c.blasts == 0));
        // Hold everyone still and unarmed gems out of reach: only the timer can load a blast.
        w.heist.as_mut().unwrap().loot.clear();
        let mut first = 0.0;
        for _ in 0..(20.0 / DT) as usize {
            w.step();
            w.heist.as_mut().unwrap().loot.clear();
            if first == 0.0 && w.cars.iter().any(|c| c.blasts > 0) {
                first = w.time;
            }
            assert!(w.cars.iter().all(|c| c.blasts <= 1));
        }
        println!("first blast at {first:.2} s");
        assert!((first - BLAST_WARMUP).abs() < 0.1);
    }

    #[test]
    fn a_gem_brought_home_loads_a_blast_once() {
        let mut w = quiet();
        let mut h = w.heist.take().unwrap();
        let (home, away) = (h.vaults[0].inner, V2::ZERO);
        h.loot.truncate(0);
        for _ in 0..3 {
            let mut l = new_loot(away, (0.6, 0.5, 2.0, 1));
            (l.touch_car, l.touch_crew) = (1, 0);
            h.loot.push(l);
        }
        let mut ev = vec![];
        h.recount(&mut ev, &mut w.cars, true);
        let mut carry = |h: &mut Heist, k: usize, to: V2, cars: &mut [Car]| {
            h.loot[k].pos = to;
            h.recount(&mut ev, cars, false);
            cars[1].blasts
        };
        assert_eq!(carry(&mut h, 0, home, &mut w.cars), 1);
        assert_eq!(carry(&mut h, 0, away, &mut w.cars), 1);
        assert_eq!(carry(&mut h, 0, home, &mut w.cars), 1, "the same gem must not pay twice");
        assert_eq!(carry(&mut h, 1, home, &mut w.cars), 2);
        assert_eq!(carry(&mut h, 2, home, &mut w.cars), 2, "two is the most a tank holds");
        // A rival that steals it and brings it home is paid for it too.
        (h.loot[0].touch_car, h.loot[0].touch_crew) = (4, 1);
        let den = h.vaults[1].inner;
        carry(&mut h, 0, den, &mut w.cars);
        assert_eq!(w.cars[4].blasts, 1);
        assert_eq!(w.cars[0].blasts, 0);
    }
}
