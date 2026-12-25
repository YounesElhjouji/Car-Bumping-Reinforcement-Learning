//! The arena: cars, physics, damage rules, items, round flow.
//!
//! Everything here is deterministic: same seed + same per-tick inputs gives the
//! same match, bit for bit, natively and in WebAssembly. That is what lets the
//! browser replay any match from just (seed, brains, inputs).
//!
//! Season 2 adds: procedural arenas with obstacles (which block sight), a turbo
//! meter, wear (a damaged car loses power and pulls to one side) and slow
//! self-repair when left alone, pickups (stun puck, shield, repair kit), and
//! two emergency blasts per car.

use crate::arena::{self, Gap, Obstacle};
use crate::bots::{self, BotMem};
use crate::attn::AttnBrain;
use crate::brain::NetBrain;
use crate::math::*;
use crate::rng::Rng;
use core::f32::consts::PI;

pub const DT: f32 = 1.0 / 60.0;
pub const SIM_VERSION: u32 = 2;
/// Latest rules revision. Runs record from which generation each revision
/// applies, so every match replays exactly.
///   1: wide openings in the wall (see `arena::generate`).
///   2: side shot: the stun puck fires out of the flank facing the nearest
///      rival, and an empty item slot reloads a puck by itself.
pub const ARENA_REV: u8 = 2;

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
/// HEIST handling (season 3.5): looser tyres, and a powerslide (brake while
/// steering at speed: the rear lets go, the nose whips round, speed is kept).
/// The free-for-all seasons keep the handling above, so their replays hold.
pub const GRIP_HEIST: f32 = 32.0;
const SLIDE_GRIP: f32 = 0.3;
const SLIDE_TURN: f32 = 1.35;
const SLIDE_BRAKE: f32 = 0.3;

// Turbo: a meter that charges slowly, and faster when you deal damage.
pub const TURBO_IMPULSE: f32 = 9.0;
pub const TURBO_ACCEL: f32 = 32.0;
pub const TURBO_TIME: f32 = 0.45;
pub const TURBO_COST: f32 = 0.4;
pub const TURBO_CHARGE: f32 = 0.085;
pub const TURBO_PER_DMG: f32 = 0.006;
pub const TURBO_GAP: f32 = 0.6;
/// Start nearly empty: the first boost comes ~3.5 s in, so nobody is rammed off the spawn.
pub const TURBO_START: f32 = 0.1;

// Combat.
pub const MAX_HP: f32 = 100.0;
pub const DMG_THRESHOLD: f32 = 3.0;
pub const DMG_SCALE: f32 = 4.4;
pub const KO_BONUS: f32 = 50.0;
/// No single hit does more than this: a full-health car always takes at least three.
pub const MAX_HIT: f32 = 45.0;
/// Opening seconds in which bumps push but deal no damage.
pub const GRACE: f32 = 2.0;
/// Contact counts as "bumper" when it lands within ~60° of dead ahead on the front cap.
pub const FRONT_ZONE: f32 = HALF_SEG + 0.5 * RADIUS;
pub const E_CLASH: f32 = 0.9;
pub const E_RAM: f32 = 0.3;
pub const E_SOFT: f32 = 0.45;
pub const E_WALL: f32 = 0.55;
pub const FRICTION: f32 = 0.25;

// Wear and repair.
pub const LIMP_HP: f32 = 50.0;
pub const BENT_HP: f32 = 35.0;
pub const REGEN_DELAY: f32 = 5.0;
pub const REGEN_RATE: f32 = 3.0;
pub const REGEN_CAP: f32 = 60.0;

// Items.
pub const ITEM_PUCK: u8 = 1;
pub const ITEM_SHIELD: u8 = 2;
pub const ITEM_REPAIR: u8 = 3;
pub const PICKUP_R: f32 = 0.6;
pub const PUCK_R: f32 = 0.35;
pub const PUCK_SPEED: f32 = 28.0;
pub const PUCK_LIFE: f32 = 1.1;
pub const PUCK_DMG: f32 = 6.0;
pub const STUN_TIME: f32 = 1.6;
/// Rev 2: an empty item slot refills with a puck after this long.
pub const PUCK_RELOAD: f32 = 8.0;
/// Rev 2: how far off straight-sideways a side shot may aim (radians, ~17°).
pub const SIDE_CONE: f32 = 0.3;
/// Rev 2: side shots are a close-quarters weapon (about 14 m of flight).
pub const SIDE_LIFE: f32 = 0.5;
pub const SHIELD_TIME: f32 = 4.0;
pub const SHIELD_FACTOR: f32 = 0.25;
pub const REPAIR_HP: f32 = 35.0;

// Blast: two per car per match. Pure knockback, no damage.
pub const BLASTS: u32 = 2;
pub const BLAST_R: f32 = 6.5;
pub const BLAST_IMPULSE: f32 = 17.0;
/// Minimum gap between a car's two blasts, so holding the button can't spend both at once.
pub const BLAST_GAP: f32 = 2.0;

// Perception.
pub const SIGHT: f32 = 34.0;

// Round flow.
pub const SHRINK_START: f32 = 35.0;
pub const SHRINK_END: f32 = 90.0;
pub const ROUND_MAX: f32 = 120.0;

pub const CAR_STRIDE: usize = 28;
pub const EVENT_STRIDE: usize = 8;
pub const OBST_STRIDE: usize = 6;
pub const PICKUP_STRIDE: usize = 4;
pub const PUCK_STRIDE: usize = 5;
pub const GAP_STRIDE: usize = 2;
/// The posts either side of an opening.
pub const POST_R: f32 = 0.3;
/// A car that falls out is credited to whoever touched it last, if that was this recent.
pub const CREDIT_TIME: f32 = 4.0;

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
    /// Entity-attention + GRU brain (see attn.rs).
    Attn = 7,
    /// HEIST: scripted crew bot (see heist.rs).
    Crook = 8,
    /// HEIST: evolved crew brain (see hattn.rs).
    Heist = 9,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    pub throttle: f32,
    pub steer: f32,
    pub turbo: bool,
    pub use_item: bool,
    pub blast: bool,
    /// HEIST: the roof light, -1..1 (crewmates and rivals can see it).
    pub signal: f32,
    /// The two switches that swing the arms (bodies only).
    pub sw: [bool; 2],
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
    /// a = victim, b = killer (-1 if none). closing = 1 if it fell out through an opening.
    Ko = 5,
    Turbo = 6,
    /// a = car, b = obstacle index.
    Obstacle = 7,
    /// a = car, b = item kind.
    Pickup = 8,
    /// a = thrower.
    Throw = 9,
    /// a = thrower, b = car stunned (-1: the puck hit scenery).
    PuckHit = 10,
    /// a = car.
    Shield = 11,
    /// A shield ate a puck. a = shielded car, b = thrower.
    Block = 12,
    /// a = car. closing = number of cars pushed.
    Blast = 13,
    /// HEIST: loot entered a vault. a = last car to touch it, b = vault's crew, damage = value.
    Deposit = 14,
    /// HEIST: loot left a vault. a = last car to touch it, b = vault's crew, damage = value.
    Steal = 15,
    /// HEIST: a knocked-out car is back, in its vault. a = car.
    Respawn = 16,
    /// HEIST: loot appeared. a = loot index, b = 1 for the Jackpot (0: a re-drop after a sinkhole), damage = value.
    Drop = 17,
    /// HEIST: loot fell into a sinkhole. a = loot index, b = crew that last pushed it (-1), damage = value.
    Sink = 18,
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
    /// Minimum gap between turbos.
    pub turbo_cd: f32,
    pub turbo_time: f32,
    pub energy: f32,
    pub spin_out: f32,
    pub slip: f32,
    pub stun: f32,
    pub shield: f32,
    pub item: u8,
    pub blasts: u32,
    pub blast_cd: f32,
    /// Rev 2: time until the empty item slot reloads a puck.
    pub reload: f32,
    /// Rev 2: where this tick's side shot goes, if one is fired.
    pub shot: V2,
    pub since_hit: f32,
    pub regen: bool,
    /// Which way a bent axle pulls (+1 / -1).
    pub pull: f32,
    pub score: f32,
    pub kos: u32,
    pub damage_dealt: f32,
    pub last_hit_by: i32,
    /// Last car to touch this one (any bump, blast or puck) and when.
    pub last_touch: i32,
    pub touch_t: f32,
    pub brain: Brain,
    pub input: Input,
    pub mem: BotMem,
    pub stats: CarStats,
    /// HEIST: crew index (0 in free-for-all) and the roof light as last set.
    pub crew: u8,
    pub signal: f32,
    /// Arms (rig.rs): total mass, and how handy the car is with them (1 and 1 for a bare hull).
    pub mass: f32,
    pub lite: f32,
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
    pub obstacles: u32,
    pub turbos: u32,
    pub dist: f32,
    pub reverse_ticks: u32,
    pub alive_ticks: u32,
    pub pickups: u32,
    pub items_used: u32,
    pub stuns: u32,
    pub blocked: u32,
    pub blasts: u32,
    /// Fell out through an opening (victim) / pushed someone out (credited).
    pub fell: u32,
    pub pushed_out: u32,
    pub healed: f32,
    /// Sampled every 15 ticks: how often no living enemy could see this car.
    pub hidden: u32,
    pub samples: u32,
    /// Finishing place for cars knocked out (n = first out); 0 while alive.
    pub place: u32,
    /// Behaviour descriptors (bookkeeping only; never read by the sim).
    /// Damaging hits on a car someone else had damaged in the last 1.5 s.
    pub third_party: u32,
    /// Pucks fired; ticks spent shielded; sum of match times at each blast.
    pub shots: u32,
    pub shield_ticks: u32,
    pub blast_time: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Pickup {
    pub pos: V2,
    pub kind: u8,
    pub age: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Puck {
    pub pos: V2,
    pub vel: V2,
    pub owner: usize,
    pub life: f32,
}

impl Car {
    #[inline]
    pub fn fwd(&self) -> V2 {
        V2::from_angle(self.angle)
    }
}

/// Imitation data (see bin/distill.rs): what chosen cars sensed at each decision
/// of the attention brain, next to what their teacher did there.
pub struct Recorder {
    /// Record on the attention brain's decision ticks (tick % every == car % every).
    pub every: u32,
    pub cars: Vec<bool>,
    /// Teachers riding along in student-driven seats (DAgger): they think every
    /// tick on the student's situation, and their decisions become the labels.
    pub shadow: Vec<Option<NetBrain>>,
    pub traj: Vec<Vec<(crate::attn::Obs, Input)>>,
}

impl Recorder {
    pub fn new(n: usize, every: u32) -> Self {
        Recorder { every, cars: vec![true; n], shadow: vec![None; n], traj: vec![Vec::new(); n] }
    }
}

pub struct World {
    pub cars: Vec<Car>,
    pub time: f32,
    pub tick: u32,
    pub arena_r0: f32,
    pub arena_min: f32,
    pub arena_r: f32,
    pub layout: u8,
    /// Arena revision this world was built with.
    pub rev: u8,
    pub obstacles: Vec<Obstacle>,
    pub gaps: Vec<Gap>,
    pub pickups: Vec<Pickup>,
    pub pucks: Vec<Puck>,
    rng: Rng,
    next_pickup: f32,
    pub round_over: bool,
    pub winner: i32,
    pub events: Vec<Event>,
    /// Neural brains, indexed by car (Some only when that car's brain is Net).
    pub nets: Vec<Option<NetBrain>>,
    pub attn: Vec<Option<AttnBrain>>,
    pub rec: Option<Box<Recorder>>,
    /// HEIST mode state (None in free-for-all) and its evolved brains.
    pub heist: Option<Box<crate::heist::Heist>>,
    pub hbrains: Vec<Option<crate::hattn::HBrain>>,
    /// Arms (None: a match without them, with the original contact rules).
    pub rig: Option<Box<crate::rig::Rig>>,
    /// When false, skip filling the flat buffers below (headless training).
    pub render_enabled: bool,
    pub render: Vec<f32>,
    pub event_buf: Vec<f32>,
    pub obst_buf: Vec<f32>,
    pub pickup_buf: Vec<f32>,
    pub puck_buf: Vec<f32>,
    pub gap_buf: Vec<f32>,
    pub loot_buf: Vec<f32>,
    pub vault_buf: Vec<f32>,
    pub hazard_buf: Vec<f32>,
    pub arm_buf: Vec<f32>,
}

impl World {
    pub fn new(seed: u64, n: usize, with_player: bool, rev: u8) -> Self {
        let arena = arena::generate(seed, n, rev);
        let mut rng = Rng::new(seed, 7);
        let roster = [Brain::Rammer, Brain::Hunter, Brain::Flanker, Brain::Counter, Brain::Wanderer];
        let offset = rng.below(roster.len() as u32) as usize;
        let spots = arena::spawns(&arena, n, &mut rng, with_player);
        let mut cars = Vec::with_capacity(n);
        for (i, &(pos, angle)) in spots.iter().enumerate() {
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
                energy: TURBO_START,
                spin_out: 0.0,
                slip: 0.0,
                stun: 0.0,
                shield: 0.0,
                item: 0,
                blasts: BLASTS,
                blast_cd: 0.0,
                reload: 4.0,
                shot: V2::ZERO,
                since_hit: 0.0,
                regen: false,
                pull: if rng.f32() < 0.5 { -1.0 } else { 1.0 },
                score: 0.0,
                kos: 0,
                damage_dealt: 0.0,
                last_hit_by: -1,
                last_touch: -1,
                touch_t: -99.0,
                brain,
                input: Input::default(),
                mem: BotMem::new(seed, i as u64),
                stats: CarStats::default(),
                crew: 0,
                signal: 0.0,
                mass: 1.0,
                lite: 1.0,
            });
        }
        let r0 = arena.r0;
        let mut w = World {
            cars,
            time: 0.0,
            tick: 0,
            arena_r0: r0,
            arena_min: (r0 * 0.22).max(4.6),
            arena_r: r0,
            layout: arena.layout,
            rev,
            obstacles: arena.obstacles,
            gaps: arena.gaps,
            pickups: Vec::new(),
            pucks: Vec::new(),
            rng: Rng::new(seed, 0x9AC5),
            next_pickup: 2.5,
            round_over: false,
            winner: -1,
            events: Vec::with_capacity(64),
            nets: vec![None; n],
            attn: vec![None; n],
            rec: None,
            heist: None,
            hbrains: vec![None; n],
            rig: None,
            render_enabled: true,
            render: Vec::with_capacity(n * CAR_STRIDE),
            event_buf: Vec::with_capacity(64 * EVENT_STRIDE),
            obst_buf: Vec::new(),
            pickup_buf: Vec::new(),
            puck_buf: Vec::new(),
            gap_buf: Vec::new(),
            loot_buf: Vec::new(),
            vault_buf: Vec::new(),
            hazard_buf: Vec::new(),
            arm_buf: Vec::new(),
        };
        for g in &w.gaps {
            w.gap_buf.extend_from_slice(&[g.angle, g.half]);
        }
        for o in &w.obstacles {
            w.obst_buf.extend_from_slice(&[o.a.x, o.a.y, o.b.x, o.b.y, o.r, o.reach]);
        }
        w.write_buffers();
        w
    }

    /// Hand car `i` to an attention brain (weights laid out as attn::N_PARAMS).
    pub fn set_attn(&mut self, i: usize, weights: Vec<f32>) {
        self.cars[i].brain = Brain::Attn;
        self.attn[i] = Some(AttnBrain::new(weights));
        if self.render_enabled {
            self.write_buffers();
        }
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

    /// Clear line of sight between two points (only obstacles block sight).
    pub fn los(&self, p: V2, q: V2) -> bool {
        let lo = V2::new(p.x.min(q.x), p.y.min(q.y));
        let hi = V2::new(p.x.max(q.x), p.y.max(q.y));
        for o in &self.obstacles {
            if !o.active || o.hi.x < lo.x || o.lo.x > hi.x || o.hi.y < lo.y || o.lo.y > hi.y {
                continue;
            }
            let (a, b) = closest_seg_seg_safe(p, q, o.a, o.b);
            if (a - b).len2() < o.r * o.r {
                return false;
            }
        }
        true
    }

    /// Can car i see car j?
    pub fn sees(&self, i: usize, j: usize) -> bool {
        let (a, b) = (self.cars[i].pos, self.cars[j].pos);
        (b - a).len2() < SIGHT * SIGHT && self.los(a, b)
    }

    /// Free distance along unit ray (o, d) to the arena wall or an obstacle, capped at `range`.
    pub fn ray(&self, o: V2, d: V2, range: f32) -> f32 {
        let mut t = range;
        let b = o.dot(d);
        let disc = b * b - (o.len2() - self.arena_r * self.arena_r);
        // HEIST: rays leave through the vault openings in the rim, and from inside a vault see only its walls.
        let open = |tw: f32| match &self.heist {
            Some(h) => o.len2() > self.arena_r * self.arena_r || h.gaps.iter().any(|g| g.contains((o + d * tw).angle())),
            None => false,
        };
        if disc >= 0.0 {
            let tw = -b + disc.sqrt();
            if tw < t && !open(tw) {
                t = tw.max(0.0);
            }
        }
        if let Some(h) = &self.heist {
            // HEIST hazards: rays see sinkholes (from outside) and the turnstile's bars.
            for p in &h.pits {
                if (o - p.pos).len2() > p.r * p.r
                    && let Some(x) = ray_circle(o, d, p.pos, p.r)
                    && x < t
                {
                    t = x;
                }
            }
            if let Some(ts) = &h.turnstile {
                for (a, b) in ts.bars() {
                    if let Some(x) = ray_capsule(o, d, a, b, 0.5)
                        && x < t
                    {
                        t = x;
                    }
                }
            }
        }
        for ob in &self.obstacles {
            if !ob.active {
                continue;
            }
            let e = o + d * t;
            if ob.hi.x < o.x.min(e.x) || ob.lo.x > o.x.max(e.x) || ob.hi.y < o.y.min(e.y) || ob.lo.y > o.y.max(e.y) {
                continue;
            }
            if let Some(x) = ray_capsule(o, d, ob.a, ob.b, ob.r)
                && x < t
            {
                t = x;
            }
        }
        t
    }

    pub fn step(&mut self) {
        if self.heist.is_some() {
            self.step_heist();
            return;
        }
        self.events.clear();
        if self.round_over {
            // The round is decided: nobody drives or takes damage and the clock
            // stops; cars just coast to a halt (only the viewer steps this far,
            // training and replay hashes stop at the moment the round ends).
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
            if self.render_enabled {
                self.write_buffers();
            }
            return;
        }
        self.tick += 1;
        self.time += DT;

        // Arena: hold, then shrink (smoothstep) to force a finish. Obstacles in
        // the closing wall's way sink; pickups beyond it vanish.
        let t = ((self.time - SHRINK_START) / (SHRINK_END - SHRINK_START)).clamp(0.0, 1.0);
        let ease = t * t * (3.0 - 2.0 * t);
        self.arena_r = self.arena_r0 + (self.arena_min - self.arena_r0) * ease;
        let r = self.arena_r;
        for o in &mut self.obstacles {
            if o.active && o.reach > r - 0.6 {
                o.active = false;
            }
        }
        self.pickups.retain(|p| p.pos.len() < r - 1.0);
        for p in &mut self.pickups {
            p.age += DT;
        }
        self.spawn_pickup();

        // Brains decide (reading the world as it stood at the start of the tick).
        let n = self.cars.len();
        let mut rec = self.rec.take();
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
                Brain::Attn => {
                    if let Some(mut net) = self.attn[i].take() {
                        let input = net.think(self, i);
                        self.attn[i] = Some(net);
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
            if let Some(r) = rec.as_mut()
                && r.cars[i]
            {
                let label = match r.shadow[i].as_mut() {
                    Some(t) => Some(t.think(self, i)),
                    None if self.cars[i].brain == Brain::Net => Some(self.cars[i].input),
                    None => None,
                };
                if let Some(label) = label
                    && self.tick % r.every == (i as u32) % r.every
                {
                    let mut o = crate::attn::Obs::default();
                    crate::attn::observe(self, i, &mut o);
                    r.traj[i].push((o, label));
                }
            }
        }
        self.rec = rec;

        let time = self.time;
        let side_shot = self.rev >= 2;
        if side_shot {
            for i in 0..n {
                let c = &self.cars[i];
                if c.alive && c.input.use_item && c.item == ITEM_PUCK && c.stun <= 0.0 {
                    self.cars[i].shot = self.side_dir(i);
                }
            }
        }
        for i in 0..n {
            if self.cars[i].alive {
                drive(&mut self.cars[i], i, time, side_shot, false, &mut self.events, &mut self.pucks);
            }
        }
        for i in 0..n {
            let c = &self.cars[i];
            if c.alive && c.input.blast && c.blasts > 0 && c.blast_cd <= 0.0 && c.stun <= 0.0 {
                self.blast(i, BLAST_IMPULSE, 0.0);
            }
        }
        self.update_pucks();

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
                let (a, b) = (&mut lo[i], &mut hi[0]);
                if collide(a, b, i, j, self.time < GRACE, false, &mut self.events) {
                    a.last_touch = j as i32;
                    a.touch_t = self.time;
                    b.last_touch = i as i32;
                    b.touch_t = self.time;
                }
            }
        }

        for i in 0..n {
            if !self.cars[i].alive {
                continue;
            }
            for (oi, o) in self.obstacles.iter().enumerate() {
                if o.active {
                    obstacle_hit(&mut self.cars[i], i, o, oi, &mut self.events);
                }
            }
            wall(&mut self.cars[i], i, r, &self.gaps, &mut self.events);
            for g in &self.gaps {
                for side in [-1.0f32, 1.0] {
                    let p = V2::from_angle(g.angle + side * g.half) * r;
                    obstacle_hit(&mut self.cars[i], i, &Obstacle::new(p, p, POST_R), usize::MAX, &mut self.events);
                }
            }
        }

        self.collect_pickups();
        if self.tick % 15 == 0 {
            self.sample_hidden();
        }

        // Knockouts.
        let mut alive_now = self.alive_count() as u32;
        for i in 0..n {
            let fell = self.cars[i].alive && self.cars[i].hp > 0.0 && !self.gaps.is_empty() && {
                let c = &self.cars[i];
                let f = c.fwd() * HALF_SEG;
                closest_pt_seg(V2::ZERO, c.pos - f, c.pos + f).len() - RADIUS > self.arena_r
            };
            if self.cars[i].alive && (self.cars[i].hp <= 0.0 || fell) {
                let c = &self.cars[i];
                let killer = if !fell {
                    c.last_hit_by
                } else if c.last_touch >= 0 && self.time - c.touch_t < CREDIT_TIME {
                    c.last_touch
                } else {
                    -1
                };
                let c = &mut self.cars[i];
                c.alive = false;
                c.hp = 0.0;
                c.stats.place = alive_now;
                alive_now -= 1;
                let pos = c.pos;
                if fell {
                    c.stats.fell += 1;
                }
                if killer >= 0 && (killer as usize) < n {
                    let k = &mut self.cars[killer as usize];
                    k.kos += 1;
                    k.score += KO_BONUS;
                    if fell {
                        k.stats.pushed_out += 1;
                    }
                }
                let ang = pos.angle();
                self.events.push(Event { kind: EventKind::Ko, a: i as i32, b: killer, pos, normal: ang, closing: if fell { 1.0 } else { 0.0 }, damage: 0.0 });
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

    fn spawn_pickup(&mut self) {
        if self.time < self.next_pickup {
            return;
        }
        self.next_pickup = self.time + self.rng.range(3.0, 5.5);
        let max = 2 + self.cars.len() / 5;
        if self.pickups.len() >= max {
            return;
        }
        let roll = self.rng.f32();
        let kind = if roll < 0.42 {
            ITEM_PUCK
        } else if roll < 0.72 {
            ITEM_SHIELD
        } else {
            ITEM_REPAIR
        };
        let lim = (self.arena_r - 2.5).max(1.0) * 0.85;
        for _ in 0..10 {
            let a = self.rng.range(-PI, PI);
            let rr = lim * self.rng.f32().sqrt();
            let p = V2::from_angle(a) * rr;
            let ok = self.obstacles.iter().all(|o| !o.active || o.dist(p) > 1.4)
                && self.cars.iter().all(|c| !c.alive || (c.pos - p).len2() > 3.0 * 3.0)
                && self.pickups.iter().all(|q| (q.pos - p).len2() > 4.0 * 4.0);
            if ok {
                self.pickups.push(Pickup { pos: p, kind, age: 0.0 });
                return;
            }
        }
    }

    /// Rev 2 side shot: out of the flank facing the nearest rival, aimed where it
    /// will be when the puck arrives, but never more than SIDE_CONE off square.
    fn side_dir(&self, i: usize) -> V2 {
        let me = &self.cars[i];
        let r = me.fwd().perp();
        let mut best: Option<(f32, usize)> = None;
        for (j, c) in self.cars.iter().enumerate() {
            if j == i || !c.alive {
                continue;
            }
            let d2 = (c.pos - me.pos).len2();
            if best.is_none_or(|b| d2 < b.0) {
                best = Some((d2, j));
            }
        }
        let Some((_, j)) = best else { return r };
        let c = &self.cars[j];
        let t = (c.pos - me.pos).len() / PUCK_SPEED;
        let to = c.pos + c.vel * t - me.pos;
        let side = if to.dot(r) >= 0.0 { r } else { -r };
        let a = side.angle();
        V2::from_angle(a + wrap_angle(to.angle() - a).clamp(-SIDE_CONE, SIDE_CONE))
    }

    fn collect_pickups(&mut self) {
        let side_shot = self.rev >= 2;
        let mut k = 0;
        while k < self.pickups.len() {
            let p = self.pickups[k];
            let mut taken = false;
            for (i, c) in self.cars.iter_mut().enumerate() {
                if !c.alive {
                    continue;
                }
                let f = c.fwd() * HALF_SEG;
                let d = (p.pos - closest_pt_seg(p.pos, c.pos - f, c.pos + f)).len();
                if d > RADIUS + PICKUP_R {
                    continue;
                }
                match p.kind {
                    ITEM_REPAIR => {
                        let h = REPAIR_HP.min(MAX_HP - c.hp);
                        c.hp += h;
                        c.stats.healed += h;
                    }
                    // Rev 2: a shield replaces a loaded puck (the puck reloads after).
                    ITEM_SHIELD if side_shot && c.item == ITEM_PUCK => c.item = ITEM_SHIELD,
                    _ if c.item == 0 => c.item = p.kind,
                    _ => continue,
                }
                c.stats.pickups += 1;
                self.events.push(Event { kind: EventKind::Pickup, a: i as i32, b: p.kind as i32, pos: p.pos, normal: 0.0, closing: 0.0, damage: 0.0 });
                taken = true;
                break;
            }
            if taken {
                self.pickups.remove(k);
            } else {
                k += 1;
            }
        }
    }

    /// Car `i` blasts everyone near it away: pushed by up to `impulse`, and rivals stunned for `stun` seconds.
    pub(crate) fn blast(&mut self, i: usize, impulse: f32, stun: f32) {
        let me = self.cars[i];
        self.cars[i].blasts -= 1;
        self.cars[i].blast_cd = BLAST_GAP;
        self.cars[i].stats.blasts += 1;
        self.cars[i].stats.blast_time += self.time;
        let mut pushed = 0;
        for (j, c) in self.cars.iter_mut().enumerate() {
            if j == i || !c.alive {
                continue;
            }
            let d = c.pos - me.pos;
            let dist = d.len();
            if dist > BLAST_R {
                continue;
            }
            let k = 1.0 - dist / BLAST_R;
            let dir = d.norm_or(me.fwd());
            c.vel += dir * (impulse * (0.35 + 0.65 * k));
            if stun > 0.0 && c.crew != me.crew {
                c.stun = c.stun.max(stun);
            }
            c.omega += if dir.cross(c.fwd()) > 0.0 { 3.0 } else { -3.0 } * k;
            c.spin_out = c.spin_out.max(0.25 + 0.35 * k);
            c.last_touch = i as i32;
            c.touch_t = self.time;
            pushed += 1;
        }
        self.pucks.retain(|p| (p.pos - me.pos).len2() > BLAST_R * BLAST_R);
        self.events.push(Event { kind: EventKind::Blast, a: i as i32, b: -1, pos: me.pos, normal: 0.0, closing: pushed as f32, damage: 0.0 });
    }

    fn update_pucks(&mut self) {
        let mut k = 0;
        while k < self.pucks.len() {
            let mut p = self.pucks[k];
            p.life -= DT;
            let p0 = p.pos;
            p.pos += p.vel * DT;
            let mut dead = p.life <= 0.0;
            if !dead {
                for o in &self.obstacles {
                    if !o.active {
                        continue;
                    }
                    let (a, b) = closest_seg_seg_safe(p0, p.pos, o.a, o.b);
                    if (a - b).len2() < (o.r + PUCK_R) * (o.r + PUCK_R) {
                        dead = true;
                        break;
                    }
                }
                if dead || p.pos.len() + PUCK_R > self.arena_r {
                    dead = true;
                    self.events.push(Event { kind: EventKind::PuckHit, a: p.owner as i32, b: -1, pos: p.pos, normal: p.vel.angle(), closing: 0.0, damage: 0.0 });
                }
            }
            if !dead {
                for j in 0..self.cars.len() {
                    let c = &self.cars[j];
                    if j == p.owner || !c.alive {
                        continue;
                    }
                    let f = c.fwd() * HALF_SEG;
                    let (a, b) = closest_seg_seg_safe(p0, p.pos, c.pos - f, c.pos + f);
                    if (a - b).len2() >= (RADIUS + PUCK_R) * (RADIUS + PUCK_R) {
                        continue;
                    }
                    dead = true;
                    let hit_pos = b + (a - b).norm_or(V2::ZERO) * RADIUS;
                    let c = &mut self.cars[j];
                    if c.shield > 0.0 {
                        c.shield = 0.0;
                        c.stats.blocked += 1;
                        self.events.push(Event { kind: EventKind::Block, a: j as i32, b: p.owner as i32, pos: hit_pos, normal: p.vel.angle(), closing: 0.0, damage: 0.0 });
                    } else {
                        c.stun = STUN_TIME;
                        c.hp -= PUCK_DMG;
                        c.stats.taken += PUCK_DMG;
                        c.since_hit = 0.0;
                        c.last_hit_by = p.owner as i32;
                        c.last_touch = p.owner as i32;
                        c.touch_t = self.time;
                        c.vel += p.vel * 0.12;
                        let o = &mut self.cars[p.owner];
                        o.score += PUCK_DMG;
                        o.damage_dealt += PUCK_DMG;
                        o.energy = (o.energy + PUCK_DMG * TURBO_PER_DMG).min(1.0);
                        o.stats.stuns += 1;
                        self.events.push(Event { kind: EventKind::PuckHit, a: p.owner as i32, b: j as i32, pos: hit_pos, normal: p.vel.angle(), closing: 0.0, damage: PUCK_DMG });
                    }
                    break;
                }
            }
            if dead {
                self.pucks.remove(k);
            } else {
                self.pucks[k] = p;
                k += 1;
            }
        }
    }

    fn sample_hidden(&mut self) {
        let n = self.cars.len();
        for i in 0..n {
            if !self.cars[i].alive {
                continue;
            }
            let seen = (0..n).any(|j| j != i && self.cars[j].alive && self.sees(j, i));
            let s = &mut self.cars[i].stats;
            s.samples += 1;
            if !seen {
                s.hidden += 1;
            }
        }
    }

    pub(crate) fn write_buffers(&mut self) {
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
                ((TURBO_COST - c.energy) / TURBO_COST).clamp(0.0, 1.0),
                c.turbo_time,
                c.slip,
                c.spin_out,
                c.score,
                c.kos as f32,
                c.brain as u8 as f32,
                c.input.throttle,
                c.energy,
                c.item as f32,
                c.shield,
                c.stun,
                if c.regen { 1.0 } else { 0.0 },
                c.blasts as f32,
                if c.hp < BENT_HP { c.pull * (BENT_HP - c.hp) / BENT_HP } else { 0.0 },
                c.since_hit,
                if self.rev >= 2 && c.item == 0 && self.heist.is_none() { (1.0 - c.reload / PUCK_RELOAD).clamp(0.0, 1.0) } else { 0.0 },
                c.crew as f32,
                c.signal,
                0.0,
            ]);
        }
        if let Some(h) = &self.heist {
            for (i, &t) in h.respawn.iter().enumerate() {
                self.render[i * CAR_STRIDE + CAR_STRIDE - 1] = t;
                self.render[i * CAR_STRIDE + 24] = h.warm(i, &self.cars[i]);
            }
            h.write_buffers(&mut self.loot_buf, &mut self.vault_buf, &mut self.hazard_buf);
        }
        if let Some(r) = &self.rig {
            r.write(&self.cars, &mut self.arm_buf);
        }
        self.event_buf.clear();
        for e in &self.events {
            self.event_buf.extend_from_slice(&[e.kind as u8 as f32, e.a as f32, e.b as f32, e.pos.x, e.pos.y, e.normal, e.closing, e.damage]);
        }
        self.pickup_buf.clear();
        for p in &self.pickups {
            self.pickup_buf.extend_from_slice(&[p.pos.x, p.pos.y, p.kind as f32, p.age]);
        }
        self.puck_buf.clear();
        for p in &self.pucks {
            self.puck_buf.extend_from_slice(&[p.pos.x, p.pos.y, p.vel.x, p.vel.y, p.owner as f32]);
        }
    }

    /// FNV-1a over the full physical state: two worlds with equal hashes played the same match.
    pub fn hash(&self) -> u32 {
        let mut h: u32 = 0x811c_9dc5;
        fnv(&mut h, self.tick);
        for c in &self.cars {
            for v in [c.pos.x, c.pos.y, c.vel.x, c.vel.y, c.angle, c.omega, c.hp, c.score, c.energy, c.stun, c.shield, c.blast_cd] {
                fnv(&mut h, v.to_bits());
            }
            fnv(&mut h, c.alive as u32 | (c.item as u32) << 1 | c.blasts << 4);
        }
        for p in &self.pickups {
            fnv(&mut h, p.pos.x.to_bits());
            fnv(&mut h, p.kind as u32);
        }
        for p in &self.pucks {
            fnv(&mut h, p.pos.x.to_bits());
            fnv(&mut h, p.pos.y.to_bits());
        }
        if let Some(hs) = &self.heist {
            for l in &hs.loot {
                for v in [l.pos.x, l.pos.y, l.vel.x, l.vel.y] {
                    fnv(&mut h, v.to_bits());
                }
                fnv(&mut h, l.vault as u32);
            }
            for c in &self.cars {
                fnv(&mut h, c.signal.to_bits());
            }
            for v in &hs.vaults {
                fnv(&mut h, v.score as u32);
            }
        }
        if let Some(r) = &self.rig {
            for q in r.rbs.iter().flat_map(|b| &b.beams) {
                fnv(&mut h, q.theta.to_bits());
                fnv(&mut h, q.w.to_bits());
            }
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

pub(crate) fn drive(c: &mut Car, i: usize, time: f32, side_shot: bool, heist: bool, events: &mut Vec<Event>, pucks: &mut Vec<Puck>) {
    let stunned = c.stun > 0.0;
    c.signal = c.input.signal.clamp(-1.0, 1.0);
    let (throttle, mut steer) = if stunned { (0.0, 0.0) } else { (c.input.throttle.clamp(-1.0, 1.0), c.input.steer.clamp(-1.0, 1.0)) };
    c.turbo_cd = (c.turbo_cd - DT).max(0.0);
    c.turbo_time = (c.turbo_time - DT).max(0.0);
    c.spin_out = (c.spin_out - DT).max(0.0);
    c.stun = (c.stun - DT).max(0.0);
    c.shield = (c.shield - DT).max(0.0);
    if c.shield > 0.0 {
        c.stats.shield_ticks += 1;
    }
    c.blast_cd = (c.blast_cd - DT).max(0.0);
    c.energy = (c.energy + TURBO_CHARGE * DT).min(1.0);

    // Wear: a battered car loses power, and a bent axle pulls it to one side.
    let power = if c.hp < LIMP_HP { 0.7 + 0.3 * (c.hp / LIMP_HP).max(0.0) } else { 1.0 };
    let mut grip_k = 1.0;
    if c.hp < BENT_HP {
        let sev = (BENT_HP - c.hp) / BENT_HP;
        steer = (steer + c.pull * sev * 0.35 + 0.12 * sev * sin(time * 6.0 + i as f32 * 1.7)).clamp(-1.0, 1.0);
        grip_k = 1.0 - 0.15 * sev;
    }

    // Left alone long enough, a car slowly patches itself up (to a point).
    c.since_hit += DT;
    c.regen = false;
    if c.since_hit > REGEN_DELAY && c.hp < REGEN_CAP {
        let h = (REGEN_RATE * DT).min(REGEN_CAP - c.hp);
        c.hp += h;
        c.stats.healed += h;
        c.regen = true;
    }

    let f = c.fwd();
    let r = f.perp();

    if c.input.turbo && !stunned && c.turbo_cd <= 0.0 && c.energy >= TURBO_COST && c.spin_out <= 0.15 {
        c.energy -= TURBO_COST;
        c.turbo_cd = TURBO_GAP;
        c.turbo_time = TURBO_TIME;
        c.vel += f * (TURBO_IMPULSE * power / c.mass);
        c.stats.turbos += 1;
        events.push(Event { kind: EventKind::Turbo, a: i as i32, b: -1, pos: c.pos, normal: c.angle, closing: 0.0, damage: 0.0 });
    }

    if c.input.use_item && !stunned && c.item != 0 {
        match c.item {
            ITEM_PUCK if side_shot => {
                // Square to the body, the muzzle sits just outside the side;
                // angled shots start a little further out so they clear it.
                let d = c.shot;
                let pos = c.pos + d * ((RADIUS + PUCK_R + 0.15) / d.dot(r).abs().max(0.8));
                pucks.push(Puck { pos, vel: d * PUCK_SPEED, owner: i, life: SIDE_LIFE });
                c.stats.shots += 1;
                events.push(Event { kind: EventKind::Throw, a: i as i32, b: -1, pos, normal: d.angle(), closing: 0.0, damage: 0.0 });
            }
            ITEM_PUCK => {
                let pos = c.pos + f * (HALF_SEG + RADIUS + PUCK_R + 0.1);
                let vel = f * (PUCK_SPEED + c.vel.dot(f).max(0.0));
                pucks.push(Puck { pos, vel, owner: i, life: PUCK_LIFE });
                c.stats.shots += 1;
                events.push(Event { kind: EventKind::Throw, a: i as i32, b: -1, pos, normal: c.angle, closing: 0.0, damage: 0.0 });
            }
            _ => {
                c.shield = SHIELD_TIME;
                events.push(Event { kind: EventKind::Shield, a: i as i32, b: -1, pos: c.pos, normal: 0.0, closing: 0.0, damage: 0.0 });
            }
        }
        c.item = 0;
        c.stats.items_used += 1;
        c.reload = PUCK_RELOAD;
    }
    if side_shot && c.item == 0 {
        c.reload -= DT;
        if c.reload <= 0.0 {
            c.item = ITEM_PUCK;
        }
    }

    let vf = c.vel.dot(f);
    // HEIST powerslide: braking while steering hard at speed.
    let slide = heist && !stunned && throttle < -0.2 && vf > 3.0 && steer.abs() > 0.25;
    let mut acc = 0.0;
    if throttle > 0.0 {
        acc = if vf < -0.5 { BRAKE } else { ENGINE * power } * throttle;
    } else if throttle < 0.0 {
        let brake = if slide { BRAKE * SLIDE_BRAKE } else { BRAKE };
        acc = if vf > 0.5 { -brake } else { -REVERSE * power } * -throttle;
    }
    if c.turbo_time > 0.0 {
        acc += TURBO_ACCEL * power;
    }
    c.vel += f * (acc / c.mass * DT);

    let sp = c.vel.len();
    c.vel -= c.vel * ((DRAG_LIN + DRAG_QUAD * sp) * DT);

    // Tyre grip: kill sideways velocity up to a limit; beyond it the car slides.
    let base = if heist { GRIP_HEIST } else { GRIP };
    let grip = if c.spin_out > 0.0 || stunned { base * 0.3 } else if slide { base * SLIDE_GRIP } else { base * grip_k };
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
    if slide {
        turn *= SLIDE_TURN;
    }
    if c.lite != 1.0 {
        turn *= (0.35 + 0.65 * c.lite).min(1.15);
    }
    let dir = if vf < -0.5 { -1.0 } else { 1.0 };
    let target_w = steer * turn * dir;
    let k = if c.spin_out > 0.0 || stunned { 2.2 } else { 16.0 };
    c.omega += (target_w - c.omega) * (1.0 - exp(-k * c.lite * DT));

    c.pos += c.vel * DT;
    c.angle = wrap_angle(c.angle + c.omega * DT);
    c.stats.alive_ticks += 1;
    c.stats.dist += c.vel.len() * DT;
    if vf < -0.5 {
        c.stats.reverse_ticks += 1;
    }
}

/// Returns true if the two cars touched.
/// `friendly`: same crew (HEIST): they still bounce, but a ram deals no damage.
pub(crate) fn collide(a: &mut Car, b: &mut Car, ia: usize, ib: usize, grace: bool, friendly: bool, events: &mut Vec<Event>) -> bool {
    let fa = a.fwd();
    let fb = b.fwd();
    let (ca, cb) = closest_seg_seg(a.pos - fa * HALF_SEG, a.pos + fa * HALF_SEG, b.pos - fb * HALF_SEG, b.pos + fb * HALF_SEG);
    let dv = cb - ca;
    let rr = 2.0 * RADIUS;
    let dist2 = dv.len2();
    if dist2 >= rr * rr {
        return false;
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
        return true;
    }
    let closing = -vn;

    let (kind, e) = match (a_front, b_front) {
        (true, true) => (EventKind::Clash, E_CLASH),
        (true, false) | (false, true) => (EventKind::Ram, E_RAM),
        (false, false) => (EventKind::Soft, E_SOFT),
    };
    let kind = if friendly && kind == EventKind::Ram { EventKind::Soft } else { kind };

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
                ram(a, b, ia, ib, n, p, closing, grace, events);
            } else {
                ram(b, a, ib, ia, -n, p, closing, grace, events);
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
    true
}

pub(crate) fn ram(att: &mut Car, vic: &mut Car, ai: usize, vi: usize, n_av: V2, p: V2, closing: f32, grace: bool, events: &mut Vec<Event>) {
    let align = 0.35 + 0.65 * att.fwd().dot(n_av).clamp(0.0, 1.0);
    let dmg = ((closing - DMG_THRESHOLD).max(0.0) * DMG_SCALE * align).min(MAX_HIT);
    wound(att, vic, ai, vi, n_av, p, closing, dmg, grace, events);
}

/// A blow of `dmg` from `att` lands on `vic`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn wound(att: &mut Car, vic: &mut Car, ai: usize, vi: usize, n_av: V2, p: V2, closing: f32, mut dmg: f32, grace: bool, events: &mut Vec<Event>) {
    if vic.shield > 0.0 {
        dmg *= SHIELD_FACTOR;
    }
    if grace {
        dmg = 0.0;
    }
    if dmg > 0.0 {
        if vic.last_hit_by >= 0 && vic.last_hit_by != ai as i32 && vic.since_hit < 1.5 {
            att.stats.third_party += 1;
        }
        vic.hp -= dmg;
        vic.stats.taken += dmg;
        vic.since_hit = 0.0;
        att.stats.hits += 1;
        if (p - vic.pos).dot(vic.fwd()) < -HALF_SEG * 0.3 {
            att.stats.rear_hits += 1;
        } else {
            att.stats.side_hits += 1;
        }
        vic.last_hit_by = ai as i32;
        let spin = (closing * 0.045).min(0.9);
        vic.spin_out = vic.spin_out.max(if vic.shield > 0.0 { spin * 0.3 } else { spin });
        att.score += dmg;
        att.damage_dealt += dmg;
        att.energy = (att.energy + dmg * TURBO_PER_DMG).min(1.0);
    }
    if closing > 1.0 {
        events.push(Event { kind: EventKind::Ram, a: ai as i32, b: vi as i32, pos: p, normal: n_av.angle(), closing, damage: dmg });
    }
}

pub(crate) fn obstacle_hit(c: &mut Car, i: usize, o: &Obstacle, oi: usize, events: &mut Vec<Event>) {
    let reach = HALF_SEG + RADIUS + o.r;
    if c.pos.x + reach < o.lo.x + o.r || c.pos.x - reach > o.hi.x - o.r || c.pos.y + reach < o.lo.y + o.r || c.pos.y - reach > o.hi.y - o.r {
        return;
    }
    let f = c.fwd() * HALF_SEG;
    let (cp, op) = closest_seg_seg_safe(c.pos - f, c.pos + f, o.a, o.b);
    let d = cp - op;
    let rr = RADIUS + o.r;
    let dist2 = d.len2();
    if dist2 >= rr * rr {
        return;
    }
    let dist = dist2.sqrt();
    let n = if dist > 1e-5 { d * (1.0 / dist) } else { (c.pos - op).norm_or(V2::new(1.0, 0.0)) };
    c.pos += n * (rr - dist);
    let p = op + n * o.r;
    let r = p - c.pos;
    let v = c.vel + wcross(c.omega, r);
    let vn = v.dot(n);
    if vn >= 0.0 {
        return;
    }
    let rn = r.cross(n);
    let inv = 1.0 / MASS + rn * rn / INERTIA;
    let imp = n * (-(1.0 + E_WALL) * vn / inv);
    c.vel += imp * (1.0 / MASS);
    c.omega += r.cross(imp) / INERTIA;
    if -vn > 2.5 {
        c.stats.obstacles += 1;
        events.push(Event { kind: EventKind::Obstacle, a: i as i32, b: oi as i32, pos: p, normal: (-n).angle(), closing: -vn, damage: 0.0 });
    }
}

pub(crate) fn wall(c: &mut Car, i: usize, arena_r: f32, gaps: &[Gap], events: &mut Vec<Event>) {
    let f = c.fwd();
    for side in [1.0f32, -1.0] {
        let off = f * (HALF_SEG * side);
        let end = c.pos + off;
        let dist = end.len();
        if dist + RADIUS <= arena_r || gaps.iter().any(|g| g.contains(end.angle())) {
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
