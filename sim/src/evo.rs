//! Neuroevolution of arena brains.
//!
//! * Island model: a few tribes evolve mostly on their own (their own arms
//!   races), meet in cross-tribe matches, and swap a migrant now and then.
//! * Hall of fame: past champions get mixed into matches so tribes can't
//!   forget how to beat old strategies.
//! * Everything is deterministic: the matches of generation G are a pure
//!   function of (run seed, G, population, hall of fame), and every genome is
//!   stored as (parent, mutation seed, sigma), about 28 bytes. So any match
//!   ever played can be rebuilt and replayed exactly, in the browser.

use crate::brain::{self, N_PARAMS};
use crate::rng::Rng;
use crate::world::{CarStats, DT, World};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub const NONE: u64 = u64::MAX;
pub const TRIBES: [&str; 6] = ["EMBER", "TIDE", "MOSS", "VIOLET", "GOLD", "FROST"];

pub fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn mix3(a: u64, b: u64, c: u64) -> u64 {
    splitmix(splitmix(splitmix(a) ^ b) ^ c)
}

pub fn make_id(generation: u32, serial: u32) -> u64 {
    ((generation as u64) << 24) | serial as u64
}

pub fn birth_gen(id: u64) -> u32 {
    (id >> 24) as u32
}

/// A pronounceable, stable name for a genome, e.g. "KAVORI".
pub fn genome_name(id: u64) -> String {
    const C: &[u8] = b"BDFGKLMNPRSTVZ";
    const V: &[u8] = b"AEIOU";
    let mut h = splitmix(id ^ 0x5EED);
    let mut s = String::new();
    for _ in 0..3 {
        s.push(C[(h % C.len() as u64) as usize] as char);
        h /= C.len() as u64;
        s.push(V[(h % V.len() as u64) as usize] as char);
        h /= V.len() as u64;
    }
    s
}

// ---------------------------------------------------------------- config

#[derive(Clone, Debug)]
pub struct Config {
    pub run_seed: u64,
    pub islands: usize,
    pub island_size: usize,
    pub matches_per_genome: usize,
    pub sizes: Vec<usize>,
    pub mixed_frac: f32,
    pub hof_frac: f32,
    pub hof_recent: usize,
    pub elite_frac: f32,
    pub parent_frac: f32,
    pub tournament: usize,
    pub sigma0: f32,
    pub tau: f32,
    pub sigma_min: f32,
    pub sigma_max: f32,
    pub snapshot_every: u32,
    pub hof_every: u32,
    pub migrate_every: u32,
    pub bench_every: u32,
    pub bench_matches: usize,
    /// Share of matches that include 2-3 scripted bots (a moving target the population must beat).
    pub bot_frac: f32,
    /// Generation from which each arena revision >= 1 applies (rev 0 before the first).
    pub arena_revs: Vec<u32>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            run_seed: 1,
            islands: 4,
            island_size: 512,
            matches_per_genome: 16,
            sizes: vec![8, 10, 12],
            mixed_frac: 0.12,
            hof_frac: 0.15,
            hof_recent: 32,
            elite_frac: 0.06,
            parent_frac: 0.4,
            tournament: 4,
            sigma0: 0.05,
            tau: 0.25,
            sigma_min: 0.015,
            sigma_max: 0.3,
            snapshot_every: 200,
            hof_every: 25,
            migrate_every: 50,
            bench_every: 50,
            bench_matches: 48,
            bot_frac: 0.2,
            arena_revs: (1..=crate::world::ARENA_REV as u32).map(|_| 0).collect(),
        }
    }
}

impl Config {
    /// Arena revision used by the matches of generation `g`.
    pub fn arena_rev(&self, g: u32) -> u8 {
        self.arena_revs.iter().filter(|&&from| from <= g).count() as u8
    }

    pub fn to_text(&self) -> String {
        let sizes: Vec<String> = self.sizes.iter().map(|s| s.to_string()).collect();
        format!(
            "sim={}\nn_params={}\nrun_seed={}\nislands={}\nisland_size={}\nmatches_per_genome={}\nsizes={}\nmixed_frac={}\nhof_frac={}\nhof_recent={}\nelite_frac={}\nparent_frac={}\ntournament={}\nsigma0={}\ntau={}\nsigma_min={}\nsigma_max={}\nsnapshot_every={}\nhof_every={}\nmigrate_every={}\nbench_every={}\nbench_matches={}\nbot_frac={}\narena_revs={}\n",
            crate::world::SIM_VERSION,
            N_PARAMS,
            self.run_seed,
            self.islands,
            self.island_size,
            self.matches_per_genome,
            sizes.join(","),
            self.mixed_frac,
            self.hof_frac,
            self.hof_recent,
            self.elite_frac,
            self.parent_frac,
            self.tournament,
            self.sigma0,
            self.tau,
            self.sigma_min,
            self.sigma_max,
            self.snapshot_every,
            self.hof_every,
            self.migrate_every,
            self.bench_every,
            self.bench_matches,
            self.bot_frac,
            self.arena_revs.iter().map(|g| g.to_string()).collect::<Vec<_>>().join(",")
        )
    }

    pub fn from_text(s: &str) -> io::Result<Config> {
        let mut c = Config::default();
        // Runs from before arena revisions existed play rev 0 throughout.
        c.arena_revs.clear();
        for line in s.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let bad = |_: Box<dyn std::error::Error>| io::Error::new(io::ErrorKind::InvalidData, format!("bad meta value for {k}"));
            match k {
                "n_params" => {
                    if v.parse::<usize>().map_err(|e| bad(Box::new(e)))? != N_PARAMS {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "run was made with a different brain architecture"));
                    }
                }
                "run_seed" => c.run_seed = v.parse().map_err(|e| bad(Box::new(e)))?,
                "islands" => c.islands = v.parse().map_err(|e| bad(Box::new(e)))?,
                "island_size" => c.island_size = v.parse().map_err(|e| bad(Box::new(e)))?,
                "matches_per_genome" => c.matches_per_genome = v.parse().map_err(|e| bad(Box::new(e)))?,
                "sizes" => c.sizes = v.split(',').map(|x| x.parse().map_err(|e| bad(Box::new(e)))).collect::<io::Result<_>>()?,
                "mixed_frac" => c.mixed_frac = v.parse().map_err(|e| bad(Box::new(e)))?,
                "hof_frac" => c.hof_frac = v.parse().map_err(|e| bad(Box::new(e)))?,
                "hof_recent" => c.hof_recent = v.parse().map_err(|e| bad(Box::new(e)))?,
                "elite_frac" => c.elite_frac = v.parse().map_err(|e| bad(Box::new(e)))?,
                "parent_frac" => c.parent_frac = v.parse().map_err(|e| bad(Box::new(e)))?,
                "tournament" => c.tournament = v.parse().map_err(|e| bad(Box::new(e)))?,
                "sigma0" => c.sigma0 = v.parse().map_err(|e| bad(Box::new(e)))?,
                "tau" => c.tau = v.parse().map_err(|e| bad(Box::new(e)))?,
                "sigma_min" => c.sigma_min = v.parse().map_err(|e| bad(Box::new(e)))?,
                "sigma_max" => c.sigma_max = v.parse().map_err(|e| bad(Box::new(e)))?,
                "snapshot_every" => c.snapshot_every = v.parse().map_err(|e| bad(Box::new(e)))?,
                "hof_every" => c.hof_every = v.parse().map_err(|e| bad(Box::new(e)))?,
                "migrate_every" => c.migrate_every = v.parse().map_err(|e| bad(Box::new(e)))?,
                "bench_every" => c.bench_every = v.parse().map_err(|e| bad(Box::new(e)))?,
                "bench_matches" => c.bench_matches = v.parse().map_err(|e| bad(Box::new(e)))?,
                "bot_frac" => c.bot_frac = v.parse().map_err(|e| bad(Box::new(e)))?,
                "arena_revs" => {
                    c.arena_revs = v.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().map_err(|e| bad(Box::new(e)))).collect::<io::Result<_>>()?;
                    if c.arena_revs.len() > crate::world::ARENA_REV as usize {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "run uses an arena revision this build does not have"));
                    }
                }
                _ => {}
            }
        }
        Ok(c)
    }
}

// ---------------------------------------------------------------- data

#[derive(Clone, Debug)]
pub struct Genome {
    pub id: u64,
    pub island: u8,
    pub sigma: f32,
    pub w: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Birth {
    pub id: u64,
    pub parent: u64,
    pub seed: u64,
    pub sigma: f32,
}

#[derive(Clone, Debug)]
pub struct HofEntry {
    pub generation: u32,
    pub id: u64,
    pub island: u8,
    pub fitness: f32,
    pub w: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Pop(u32),
    Hof(u32),
    /// A scripted bot (whichever personality World::new assigns to that seat).
    Bot,
}

#[derive(Clone, Debug)]
pub struct MatchSpec {
    /// u32 range so the browser's `bump_new(seed: u32)` can replay it.
    pub seed: u64,
    pub slots: Vec<Slot>,
    /// 0 = within one tribe, 1 = cross-tribe.
    pub kind: u8,
    /// Arena revision.
    pub rev: u8,
    pub island: u8,
}

#[derive(Clone, Debug)]
pub struct CarResult {
    pub fitness: f32,
    pub score: f32,
    pub place: u32,
    pub dealt: f32,
    pub kos: u32,
    pub stats: CarStats,
}

#[derive(Clone, Debug)]
pub struct MatchResult {
    pub ticks: u32,
    pub winner: i32,
    pub timeout: bool,
    pub kos: u32,
    pub excitement: f32,
    pub cars: Vec<CarResult>,
}

// ---------------------------------------------------------------- matches

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = rng.below(i as u32 + 1) as usize;
        v.swap(i, j);
    }
}

/// The matches of one generation. Pure function of its arguments.
pub fn schedule(cfg: &Config, generation: u32, islands: &[u8], hof_len: usize) -> Vec<MatchSpec> {
    let mut rng = Rng::new(mix3(cfg.run_seed, generation as u64, 1), 11);
    let rev = cfg.arena_rev(generation);
    let mut out = Vec::new();
    for isl in 0..cfg.islands {
        let members: Vec<u32> = (0..islands.len()).filter(|&i| islands[i] as usize == isl).map(|i| i as u32).collect();
        if members.is_empty() {
            continue;
        }
        let mut slots: Vec<u32> = Vec::with_capacity(members.len() * cfg.matches_per_genome);
        for _ in 0..cfg.matches_per_genome {
            slots.extend_from_slice(&members);
        }
        shuffle(&mut slots, &mut rng);
        let mut pos = 0;
        while pos < slots.len() {
            let n = cfg.sizes[rng.below(cfg.sizes.len() as u32) as usize];
            let end = (pos + n).min(slots.len());
            let mut m: Vec<Slot> = slots[pos..end].iter().map(|&p| Slot::Pop(p)).collect();
            pos = end;
            while m.len() < n {
                m.push(Slot::Pop(members[rng.below(members.len() as u32) as usize]));
            }
            if hof_len > 0 && rng.f32() < cfg.hof_frac {
                let recent = hof_len.min(cfg.hof_recent);
                for g in 0..2 {
                    let h = hof_len - 1 - rng.below(recent as u32) as usize;
                    let at = m.len() - 1 - g;
                    m[at] = Slot::Hof(h as u32);
                }
            }
            if rng.f32() < cfg.bot_frac {
                let nb = 2 + rng.below(2) as usize;
                for slot in m.iter_mut().take(nb) {
                    *slot = Slot::Bot;
                }
            }
            out.push(MatchSpec { seed: rng.next_u32() as u64, slots: m, kind: 0, rev, island: isl as u8 });
        }
    }
    let n_mixed = (out.len() as f32 * cfg.mixed_frac) as usize;
    for _ in 0..n_mixed {
        let n = cfg.sizes[rng.below(cfg.sizes.len() as u32) as usize];
        let mut m: Vec<Slot> = (0..n).map(|_| Slot::Pop(rng.below(islands.len() as u32))).collect();
        if rng.f32() < cfg.bot_frac {
            m[0] = Slot::Bot;
            m[1] = Slot::Bot;
        }
        out.push(MatchSpec { seed: rng.next_u32() as u64, slots: m, kind: 1, rev, island: u8::MAX });
    }
    out
}

/// Finishing places: knocked-out cars keep the place they went out at;
/// survivors are ranked by hull left (ties: lower index).
fn places(w: &World) -> Vec<u32> {
    let n = w.cars.len();
    let mut alive: Vec<usize> = (0..n).filter(|&i| w.cars[i].alive).collect();
    alive.sort_by(|&a, &b| w.cars[b].hp.total_cmp(&w.cars[a].hp).then(a.cmp(&b)));
    let mut p: Vec<u32> = w.cars.iter().map(|c| c.stats.place).collect();
    for (rank, &i) in alive.iter().enumerate() {
        p[i] = rank as u32 + 1;
    }
    p
}

pub fn fitness_of(score: f32, place: u32, n: usize) -> f32 {
    let rank = (n as f32 - place as f32) / (n as f32 - 1.0).max(1.0);
    score + 30.0 * rank + if place == 1 { 25.0 } else { 0.0 }
}

/// Each tribe is scored a little differently, so they grow different styles:
/// EMBER brawls, TIDE survives, MOSS assassinates, VIOLET plays tricks.
pub fn tribe_fitness(island: u8, c: &CarResult, n: usize) -> f32 {
    let rank = (n as f32 - c.place as f32) / (n as f32 - 1.0).max(1.0);
    let win = if c.place == 1 { 1.0 } else { 0.0 };
    let s = &c.stats;
    match island % 4 {
        0 => c.score * 1.25 + 25.0 * rank + 20.0 * win,
        1 => c.score * 0.85 + 55.0 * rank + 40.0 * win,
        2 => c.score + 25.0 * c.kos as f32 + 4.0 * s.rear_hits as f32 + 25.0 * rank + 20.0 * win,
        _ => c.score + 6.0 * s.stuns as f32 + 3.0 * s.pickups as f32 + 4.0 * s.blocked as f32 + 30.0 * rank + 25.0 * win,
    }
}

pub fn finish(w: &World) -> MatchResult {
    let n = w.cars.len();
    let pl = places(w);
    let mut kos = 0;
    let mut dealt = 0.0;
    let mut clashes = 0;
    let mut tricks = 0;
    let cars: Vec<CarResult> = w
        .cars
        .iter()
        .enumerate()
        .map(|(i, c)| {
            kos += c.kos;
            dealt += c.damage_dealt;
            clashes += c.stats.clashes;
            tricks += c.stats.stuns * 8 + c.stats.blasts * 5 + c.stats.blocked * 6;
            CarResult { fitness: fitness_of(c.score, pl[i], n), score: c.score, place: pl[i], dealt: c.damage_dealt, kos: c.kos, stats: c.stats }
        })
        .collect();
    let secs = w.tick as f32 * DT;
    let excitement = dealt + 40.0 * kos as f32 + clashes as f32 + tricks as f32 + 400.0 / secs.max(10.0) * kos as f32 / n as f32;
    MatchResult { ticks: w.tick, winner: w.winner, timeout: w.alive_count() > 1, kos, excitement, cars }
}

pub fn play_match<'a>(spec: &MatchSpec, get: impl Fn(Slot) -> Option<&'a [f32]>) -> MatchResult {
    let mut w = World::new(spec.seed, spec.slots.len(), false, spec.rev);
    w.render_enabled = false;
    for (i, &s) in spec.slots.iter().enumerate() {
        if let Some(g) = get(s) {
            w.set_net(i, g.to_vec());
        }
    }
    while !w.round_over {
        w.step();
    }
    finish(&w)
}

fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= items.len() {
                            break;
                        }
                        local.push((k, f(&items[k])));
                    }
                    local
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });
    let mut out: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    for part in parts {
        for (k, r) in part {
            out[k] = Some(r);
        }
    }
    out.into_iter().map(|r| r.expect("missing result")).collect()
}

// ---------------------------------------------------------------- stats

#[derive(Default, Clone)]
struct Agg {
    n: f64,
    fit: f64,
    dealt: f64,
    kos: f64,
    hits: f64,
    side: f64,
    rear: f64,
    clashes: f64,
    walls: f64,
    turbos: f64,
    dist: f64,
    reverse: f64,
    alive: f64,
    taken: f64,
    wins: f64,
    obstacles: f64,
    pickups: f64,
    items: f64,
    stuns: f64,
    blasts: f64,
    healed: f64,
    hidden: f64,
    samples: f64,
    fell: f64,
    pushed: f64,
}

impl Agg {
    fn add(&mut self, c: &CarResult) {
        let s = &c.stats;
        self.n += 1.0;
        self.fit += c.fitness as f64;
        self.dealt += c.dealt as f64;
        self.kos += c.kos as f64;
        self.hits += s.hits as f64;
        self.side += s.side_hits as f64;
        self.rear += s.rear_hits as f64;
        self.clashes += s.clashes as f64;
        self.walls += s.walls as f64;
        self.turbos += s.turbos as f64;
        self.dist += s.dist as f64;
        self.reverse += s.reverse_ticks as f64;
        self.alive += s.alive_ticks as f64;
        self.taken += s.taken as f64;
        self.obstacles += s.obstacles as f64;
        self.pickups += s.pickups as f64;
        self.items += s.items_used as f64;
        self.stuns += s.stuns as f64;
        self.blasts += s.blasts as f64;
        self.healed += s.healed as f64;
        self.hidden += s.hidden as f64;
        self.samples += s.samples as f64;
        self.fell += s.fell as f64;
        self.pushed += s.pushed_out as f64;
        if c.place == 1 {
            self.wins += 1.0;
        }
    }

    fn json(&self, out: &mut String) {
        let n = self.n.max(1.0);
        let mins = (self.alive * DT as f64 / 60.0).max(1e-9);
        let _ = write!(
            out,
            "\"dmg\":{:.2},\"kos\":{:.3},\"hits\":{:.3},\"rear\":{:.3},\"clash_pm\":{:.3},\"wall_pm\":{:.3},\"turbo_pm\":{:.3},\"speed\":{:.3},\"rev\":{:.4},\"surv\":{:.2},\"taken\":{:.2}",
            self.dealt / n,
            self.kos / n,
            self.hits / n,
            if self.hits > 0.0 { self.rear / self.hits } else { 0.0 },
            self.clashes / mins,
            self.walls / mins,
            self.turbos / mins,
            self.dist / (self.alive * DT as f64).max(1e-9),
            self.reverse / self.alive.max(1.0),
            self.alive * DT as f64 / n,
            self.taken / n
        );
        let _ = write!(
            out,
            ",\"obst_pm\":{:.3},\"pick_pm\":{:.3},\"items\":{:.3},\"stuns\":{:.3},\"blasts\":{:.3},\"heal\":{:.2},\"hidden\":{:.4},\"fell\":{:.4},\"pushed\":{:.4}",
            self.obstacles / mins,
            self.pickups / mins,
            self.items / n,
            self.stuns / n,
            self.blasts / n,
            self.healed / n,
            if self.samples > 0.0 { self.hidden / self.samples } else { 0.0 },
            self.fell / n,
            self.pushed / n
        );
    }
}

// ---------------------------------------------------------------- binary io

fn wu32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn wu64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn wf32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn wf32s(w: &mut impl Write, v: &[f32]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(v.len() * 4);
    for x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
    w.write_all(&buf)
}
fn ru8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn ru32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn ru64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn rf32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn rf32s(r: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
    let mut buf = vec![0u8; n * 4];
    r.read_exact(&mut buf)?;
    Ok(buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}
fn magic(r: &mut impl Read, m: &[u8; 4]) -> io::Result<()> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    if &b != m {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad file magic"));
    }
    Ok(())
}
fn write_births(w: &mut impl Write, births: &[Birth]) -> io::Result<()> {
    wu32(w, births.len() as u32)?;
    for b in births {
        wu64(w, b.id)?;
        wu64(w, b.parent)?;
        wu64(w, b.seed)?;
        wf32(w, b.sigma)?;
    }
    Ok(())
}
fn read_births(r: &mut impl Read) -> io::Result<Vec<Birth>> {
    let nb = ru32(r)? as usize;
    let mut v = Vec::with_capacity(nb);
    for _ in 0..nb {
        v.push(Birth { id: ru64(r)?, parent: ru64(r)?, seed: ru64(r)?, sigma: rf32(r)? });
    }
    Ok(v)
}

/// Write to a temp file, then rename: a crash or preemption never leaves a half file.
fn atomic_write(path: &Path, f: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp)?);
        f(&mut w)?;
        w.flush()?;
    }
    fs::rename(tmp, path)
}

pub fn lineage_path(dir: &Path, generation: u32) -> PathBuf {
    dir.join("lineage").join(format!("{generation:07}.bin"))
}
pub fn snapshot_path(dir: &Path, generation: u32) -> PathBuf {
    dir.join("snapshots").join(format!("{generation:07}.bin"))
}
const HOF_REC: usize = 4 + 8 + 1 + 4 + N_PARAMS * 4;

pub struct Lineage {
    pub ids: Vec<u64>,
    pub islands: Vec<u8>,
    pub fitness: Vec<f32>,
    pub births: Vec<Birth>,
}

pub fn read_lineage(dir: &Path, generation: u32) -> io::Result<Lineage> {
    let mut r = BufReader::new(File::open(lineage_path(dir, generation))?);
    magic(&mut r, b"BLIN")?;
    let _ver = ru32(&mut r)?;
    let _gen = ru32(&mut r)?;
    let p = ru32(&mut r)? as usize;
    let mut ids = Vec::with_capacity(p);
    for _ in 0..p {
        ids.push(ru64(&mut r)?);
    }
    let mut islands = Vec::with_capacity(p);
    for _ in 0..p {
        islands.push(ru8(&mut r)?);
    }
    let fitness = rf32s(&mut r, p)?;
    let births = read_births(&mut r)?;
    Ok(Lineage { ids, islands, fitness, births })
}

pub fn read_hof(dir: &Path) -> io::Result<Vec<HofEntry>> {
    let path = dir.join("hof.bin");
    let Ok(f) = File::open(&path) else { return Ok(Vec::new()) };
    let len = f.metadata()?.len() as usize;
    let mut r = BufReader::new(f);
    let mut v = Vec::new();
    for _ in 0..len / HOF_REC {
        v.push(HofEntry { generation: ru32(&mut r)?, id: ru64(&mut r)?, island: ru8(&mut r)?, fitness: rf32(&mut r)?, w: rf32s(&mut r, N_PARAMS)? });
    }
    Ok(v)
}

fn list_gens(dir: &Path) -> Vec<u32> {
    let mut v: Vec<u32> = fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".bin")).and_then(|n| n.parse().ok()))
                .collect()
        })
        .unwrap_or_default();
    v.sort_unstable();
    v
}

/// Keep only JSON lines whose leading {"gen":N is below `before`.
fn truncate_jsonl(path: &Path, before: u32) -> io::Result<()> {
    let Ok(f) = File::open(path) else { return Ok(()) };
    let keep: Vec<String> = BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| {
            l.strip_prefix("{\"gen\":")
                .and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next())
                .and_then(|n| n.parse::<u32>().ok())
                .is_some_and(|g| g < before)
        })
        .collect();
    atomic_write(path, |w| {
        for l in &keep {
            writeln!(w, "{l}")?;
        }
        Ok(())
    })
}

fn append_line(path: &Path, line: &str) -> io::Result<()> {
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{line}")
}

// ---------------------------------------------------------------- trainer

pub struct Trainer {
    pub cfg: Config,
    pub dir: PathBuf,
    pub threads: usize,
    pub generation: u32,
    pub pop: Vec<Genome>,
    pub births: Vec<Birth>,
    pub hof: Vec<HofEntry>,
    pub started: Instant,
}

pub struct GenSummary {
    pub generation: u32,
    pub secs: f32,
    pub matches: usize,
    pub line: String,
}

impl Trainer {
    /// Start a new run in `dir`, or resume the one already there from its latest snapshot.
    pub fn open(dir: &Path, cfg: Config, threads: usize) -> io::Result<Trainer> {
        let meta = dir.join("meta.txt");
        if meta.exists() {
            let cfg = Config::from_text(&fs::read_to_string(&meta)?)?;
            let snaps = list_gens(&dir.join("snapshots"));
            let Some(&s) = snaps.last() else {
                return Err(io::Error::other("run directory has no snapshot to resume from"));
            };
            let (pop, births) = read_snapshot(dir, s)?;
            let mut hof = read_hof(dir)?;
            hof.retain(|h| h.generation < s);
            atomic_write(&dir.join("hof.bin"), |w| {
                for h in &hof {
                    write_hof(w, h)?;
                }
                Ok(())
            })?;
            truncate_jsonl(&dir.join("stats.jsonl"), s)?;
            truncate_jsonl(&dir.join("bench.jsonl"), s)?;
            eprintln!("resuming {} at generation {s} ({} genomes, {} hall of fame)", dir.display(), pop.len(), hof.len());
            return Ok(Trainer { cfg, dir: dir.to_path_buf(), threads, generation: s, pop, births, hof, started: Instant::now() });
        }
        fs::create_dir_all(dir.join("lineage"))?;
        fs::create_dir_all(dir.join("snapshots"))?;
        fs::write(&meta, cfg.to_text())?;
        let mut pop = Vec::new();
        let mut births = Vec::new();
        let mut serial = 0u32;
        for isl in 0..cfg.islands {
            for _ in 0..cfg.island_size {
                let id = make_id(0, serial);
                let seed = mix3(cfg.run_seed, 0xF00D, serial as u64);
                serial += 1;
                pop.push(Genome { id, island: isl as u8, sigma: cfg.sigma0, w: brain::random_genome(seed) });
                births.push(Birth { id, parent: NONE, seed, sigma: cfg.sigma0 });
            }
        }
        Ok(Trainer { cfg, dir: dir.to_path_buf(), threads, generation: 0, pop, births, hof: Vec::new(), started: Instant::now() })
    }

    pub fn step(&mut self) -> io::Result<GenSummary> {
        let t0 = Instant::now();
        let g = self.generation;
        let cfg = self.cfg.clone();
        if g % cfg.snapshot_every == 0 {
            self.write_snapshot()?;
        }

        let islands: Vec<u8> = self.pop.iter().map(|x| x.island).collect();
        let specs = schedule(&cfg, g, &islands, self.hof.len());
        let pop = &self.pop;
        let hof = &self.hof;
        let results = par_map(&specs, self.threads, |spec| {
            play_match(spec, |s| match s {
                Slot::Pop(p) => Some(&pop[p as usize].w[..]),
                Slot::Hof(h) => Some(&hof[h as usize].w[..]),
                Slot::Bot => None,
            })
        });

        // Fitness = mean over a genome's matches; aggregate behaviour per tribe.
        let p = self.pop.len();
        let mut fsum = vec![0f64; p];
        let mut fcnt = vec![0u32; p];
        let mut agg = vec![Agg::default(); cfg.islands];
        let mut mixed_wins = vec![0u32; cfg.islands];
        let mut mixed_n = 0u32;
        let (mut ticks, mut timeouts, mut kos) = (0u64, 0u32, 0u64);
        let (mut bot_matches, mut bot_wins) = (0u32, 0u32);
        for (spec, res) in specs.iter().zip(&results) {
            ticks += res.ticks as u64;
            timeouts += res.timeout as u32;
            kos += res.kos as u64;
            if spec.slots.contains(&Slot::Bot) {
                bot_matches += 1;
                if res.winner >= 0 && spec.slots[res.winner as usize] == Slot::Bot {
                    bot_wins += 1;
                }
            }
            let n_cars = spec.slots.len();
            for (slot, cr) in spec.slots.iter().zip(&res.cars) {
                if let Slot::Pop(i) = *slot {
                    let i = i as usize;
                    fsum[i] += tribe_fitness(self.pop[i].island, cr, n_cars) as f64;
                    fcnt[i] += 1;
                    agg[self.pop[i].island as usize].add(cr);
                }
            }
            if spec.kind == 1 {
                mixed_n += 1;
                if res.winner >= 0
                    && let Slot::Pop(i) = spec.slots[res.winner as usize]
                {
                    mixed_wins[self.pop[i as usize].island as usize] += 1;
                }
            }
        }
        let fitness: Vec<f32> = (0..p).map(|i| if fcnt[i] > 0 { (fsum[i] / fcnt[i] as f64) as f32 } else { 0.0 }).collect();

        // Rank each tribe once; used for stats, hall of fame, bench and breeding.
        let mut ranked: Vec<Vec<usize>> = (0..cfg.islands)
            .map(|isl| {
                let mut m: Vec<usize> = (0..p).filter(|&i| self.pop[i].island as usize == isl).collect();
                m.sort_by(|&a, &b| fitness[b].total_cmp(&fitness[a]).then(self.pop[a].id.cmp(&self.pop[b].id)));
                m
            })
            .collect();
        ranked.retain(|m| !m.is_empty());

        self.write_lineage(&fitness)?;

        // Highlights: the most exciting matches of the generation.
        let mut order: Vec<usize> = (0..results.len()).collect();
        order.sort_by(|&a, &b| results[b].excitement.total_cmp(&results[a].excitement).then(a.cmp(&b)));
        let mut hl: Vec<usize> = order.iter().copied().take(4).collect();
        if let Some(&m) = order.iter().find(|&&k| specs[k].kind == 1)
            && !hl.contains(&m)
        {
            hl.push(m);
        }

        let secs = t0.elapsed().as_secs_f32();
        let mut line = String::new();
        let sigma_mean = self.pop.iter().map(|x| x.sigma as f64).sum::<f64>() / p as f64;
        let _ = write!(
            line,
            "{{\"gen\":{g},\"t\":{:.1},\"secs\":{secs:.3},\"matches\":{},\"len\":{:.2},\"timeouts\":{:.4},\"kos\":{:.3},\"sigma\":{:.4},\"bot_win\":{:.4},\"hof\":{},\"islands\":[",
            self.started.elapsed().as_secs_f64(),
            specs.len(),
            ticks as f64 * DT as f64 / specs.len() as f64,
            timeouts as f64 / specs.len() as f64,
            kos as f64 / specs.len() as f64,
            sigma_mean,
            if bot_matches > 0 { bot_wins as f64 / bot_matches as f64 } else { 0.0 },
            self.hof.len()
        );
        for (isl, m) in ranked.iter().enumerate() {
            if isl > 0 {
                line.push(',');
            }
            let fit: Vec<f32> = m.iter().map(|&i| fitness[i]).collect();
            let mean = fit.iter().map(|&f| f as f64).sum::<f64>() / fit.len() as f64;
            let best = &self.pop[m[0]];
            let _ = write!(
                line,
                "{{\"fit\":{mean:.2},\"best\":{:.2},\"p90\":{:.2},\"best_id\":{},\"best_name\":\"{}\",\"mixed_win\":{:.4},",
                fit[0],
                fit[fit.len() / 10],
                best.id,
                genome_name(best.id),
                if mixed_n > 0 { mixed_wins[isl] as f64 / mixed_n as f64 } else { 0.0 }
            );
            agg[isl].json(&mut line);
            line.push('}');
        }
        line.push_str("],\"hl\":[");
        for (j, &k) in hl.iter().enumerate() {
            if j > 0 {
                line.push(',');
            }
            let r = &results[k];
            let win_isl = match (r.winner >= 0).then(|| specs[k].slots[r.winner as usize]) {
                Some(Slot::Pop(i)) => self.pop[i as usize].island as i32,
                Some(Slot::Hof(h)) => self.hof[h as usize].island as i32,
                Some(Slot::Bot) => -2,
                None => -1,
            };
            let _ = write!(
                line,
                "{{\"k\":{k},\"ex\":{:.1},\"len\":{:.1},\"kos\":{},\"n\":{},\"mixed\":{},\"win_tribe\":{win_isl}}}",
                r.excitement,
                r.ticks as f32 * DT,
                r.kos,
                specs[k].slots.len(),
                specs[k].kind
            );
        }
        line.push_str("]}");
        append_line(&self.dir.join("stats.jsonl"), &line)?;

        if g > 0 && g % cfg.hof_every == 0 {
            for m in &ranked {
                let best = &self.pop[m[0]];
                let e = HofEntry { generation: g, id: best.id, island: best.island, fitness: fitness[m[0]], w: best.w.clone() };
                let mut f = BufWriter::new(OpenOptions::new().create(true).append(true).open(self.dir.join("hof.bin"))?);
                write_hof(&mut f, &e)?;
                f.flush()?;
                self.hof.push(e);
            }
        }
        if g % cfg.bench_every == 0 {
            let champs: Vec<usize> = ranked.iter().map(|m| m[0]).collect();
            let b = self.bench(&champs);
            append_line(&self.dir.join("bench.jsonl"), &b)?;
        }

        self.reproduce(&ranked);
        fs::write(self.dir.join("progress.txt"), format!("{g}\n"))?;
        Ok(GenSummary { generation: g, secs, matches: specs.len(), line })
    }

    /// Each tribe's champion alone against 9 scripted bots: an absolute yardstick.
    fn bench(&self, champs: &[usize]) -> String {
        let g = self.generation;
        let jobs: Vec<(usize, usize)> = (0..champs.len()).flat_map(|c| (0..self.cfg.bench_matches).map(move |m| (c, m))).collect();
        let res = par_map(&jobs, self.threads, |&(c, m)| {
            let seed = mix3(self.cfg.run_seed, 0xBE4C, (m as u64) << 8) & 0xffff_ffff;
            let n = 10;
            let slot = m % n;
            let mut w = World::new(seed, n, false, self.cfg.arena_rev(g));
            w.render_enabled = false;
            w.set_net(slot, self.pop[champs[c]].w.clone());
            while !w.round_over {
                w.step();
            }
            let r = finish(&w);
            (r.cars[slot].place, r.cars[slot].dealt, r.cars[slot].kos)
        });
        let mut s = format!("{{\"gen\":{g},\"islands\":[");
        for c in 0..champs.len() {
            let mine: Vec<&(u32, f32, u32)> = jobs.iter().zip(&res).filter(|(j, _)| j.0 == c).map(|(_, r)| r).collect();
            let n = mine.len().max(1) as f32;
            let wins = mine.iter().filter(|r| r.0 == 1).count() as f32;
            let place = mine.iter().map(|r| r.0 as f32).sum::<f32>() / n;
            let dmg = mine.iter().map(|r| r.1).sum::<f32>() / n;
            let kos = mine.iter().map(|r| r.2 as f32).sum::<f32>() / n;
            if c > 0 {
                s.push(',');
            }
            let id = self.pop[champs[c]].id;
            let _ = write!(s, "{{\"id\":{id},\"name\":\"{}\",\"win\":{:.4},\"place\":{place:.3},\"dmg\":{dmg:.2},\"kos\":{kos:.3}}}", genome_name(id), wins / n);
        }
        s.push_str("]}");
        s
    }

    fn reproduce(&mut self, ranked: &[Vec<usize>]) {
        let cfg = &self.cfg;
        let g1 = self.generation + 1;
        let mut new_pop: Vec<Genome> = Vec::with_capacity(self.pop.len());
        let mut births = Vec::new();
        let mut serial = 0u32;
        let mut starts = Vec::new();
        for members in ranked {
            let isl = self.pop[members[0]].island;
            starts.push(new_pop.len());
            let size = members.len();
            let n_elite = ((size as f32 * cfg.elite_frac).ceil() as usize).clamp(1, size);
            let n_pool = ((size as f32 * cfg.parent_frac).ceil() as usize).clamp(n_elite, size);
            let mut rng = Rng::new(mix3(cfg.run_seed, g1 as u64, isl as u64), 5);
            for &e in &members[..n_elite] {
                new_pop.push(self.pop[e].clone());
            }
            for _ in n_elite..size {
                let mut pick = usize::MAX;
                for _ in 0..cfg.tournament {
                    pick = pick.min(rng.below(n_pool as u32) as usize);
                }
                let parent = &self.pop[members[pick]];
                let sigma = (parent.sigma * libm::expf(cfg.tau * brain::gauss(&mut rng))).clamp(cfg.sigma_min, cfg.sigma_max);
                let seed = rng.next_u64();
                let id = make_id(g1, serial);
                serial += 1;
                new_pop.push(Genome { id, island: isl, sigma, w: brain::mutate(&parent.w, seed, sigma) });
                births.push(Birth { id, parent: parent.id, seed, sigma });
            }
        }
        // Migration: each tribe's champion replaces the last-born child of the next tribe.
        let k = ranked.len();
        if cfg.migrate_every > 0 && g1 % cfg.migrate_every == 0 && k > 1 {
            for (src, members) in ranked.iter().enumerate() {
                let dst = (src + 1) % k;
                let end = if dst + 1 < k { starts[dst + 1] } else { new_pop.len() };
                let slot = end - 1;
                let replaced = new_pop[slot].id;
                births.retain(|b| b.id != replaced);
                let mut m = self.pop[members[0]].clone();
                m.island = new_pop[starts[dst]].island;
                new_pop[slot] = m;
            }
        }
        self.pop = new_pop;
        self.births = births;
        self.generation = g1;
    }

    fn write_lineage(&self, fitness: &[f32]) -> io::Result<()> {
        atomic_write(&lineage_path(&self.dir, self.generation), |w| {
            w.write_all(b"BLIN")?;
            wu32(w, 1)?;
            wu32(w, self.generation)?;
            wu32(w, self.pop.len() as u32)?;
            for g in &self.pop {
                wu64(w, g.id)?;
            }
            for g in &self.pop {
                w.write_all(&[g.island])?;
            }
            wf32s(w, fitness)?;
            write_births(w, &self.births)
        })
    }

    fn write_snapshot(&self) -> io::Result<()> {
        atomic_write(&snapshot_path(&self.dir, self.generation), |w| {
            w.write_all(b"BSNP")?;
            wu32(w, 1)?;
            wu32(w, self.generation)?;
            wu32(w, self.pop.len() as u32)?;
            wu32(w, N_PARAMS as u32)?;
            for g in &self.pop {
                wu64(w, g.id)?;
                w.write_all(&[g.island])?;
                wf32(w, g.sigma)?;
                wf32s(w, &g.w)?;
            }
            write_births(w, &self.births)
        })
    }
}

fn write_hof(w: &mut impl Write, e: &HofEntry) -> io::Result<()> {
    wu32(w, e.generation)?;
    wu64(w, e.id)?;
    w.write_all(&[e.island])?;
    wf32(w, e.fitness)?;
    wf32s(w, &e.w)
}

pub fn read_snapshot(dir: &Path, generation: u32) -> io::Result<(Vec<Genome>, Vec<Birth>)> {
    let mut r = BufReader::new(File::open(snapshot_path(dir, generation))?);
    magic(&mut r, b"BSNP")?;
    let _ver = ru32(&mut r)?;
    let _gen = ru32(&mut r)?;
    let p = ru32(&mut r)? as usize;
    let np = ru32(&mut r)? as usize;
    if np != N_PARAMS {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "snapshot has a different brain size"));
    }
    let mut pop = Vec::with_capacity(p);
    for _ in 0..p {
        pop.push(Genome { id: ru64(&mut r)?, island: ru8(&mut r)?, sigma: rf32(&mut r)?, w: rf32s(&mut r, np)? });
    }
    let births = read_births(&mut r)?;
    Ok((pop, births))
}

// ---------------------------------------------------------------- archive (replay)

/// Rebuilds any genome of a run from snapshots + lineage, and any match from its schedule.
pub struct Archive {
    pub dir: PathBuf,
    pub cfg: Config,
    snaps: Vec<u32>,
    snap_cache: HashMap<u32, HashMap<u64, Vec<f32>>>,
    births: HashMap<u32, HashMap<u64, Birth>>,
    weights: HashMap<u64, Vec<f32>>,
}

impl Archive {
    pub fn open(dir: &Path) -> io::Result<Archive> {
        let cfg = Config::from_text(&fs::read_to_string(dir.join("meta.txt"))?)?;
        Ok(Archive { dir: dir.to_path_buf(), cfg, snaps: list_gens(&dir.join("snapshots")), snap_cache: HashMap::new(), births: HashMap::new(), weights: HashMap::new() })
    }

    pub fn latest_gen(&self) -> Option<u32> {
        list_gens(&self.dir.join("lineage")).last().copied()
    }

    fn snapshot_has(&mut self, s: u32, id: u64) -> io::Result<Option<Vec<f32>>> {
        if !self.snap_cache.contains_key(&s) {
            let (pop, _) = read_snapshot(&self.dir, s)?;
            self.snap_cache.insert(s, pop.into_iter().map(|g| (g.id, g.w)).collect());
        }
        Ok(self.snap_cache[&s].get(&id).cloned())
    }

    fn birth(&mut self, id: u64) -> io::Result<Birth> {
        let g = birth_gen(id);
        if !self.births.contains_key(&g) {
            let births = if g == 0 || !lineage_path(&self.dir, g).exists() {
                // Gen-0 births live in snapshot 0 as well as lineage 0.
                match read_lineage(&self.dir, g) {
                    Ok(l) => l.births,
                    Err(_) => read_snapshot(&self.dir, g)?.1,
                }
            } else {
                read_lineage(&self.dir, g)?.births
            };
            self.births.insert(g, births.into_iter().map(|b| (b.id, b)).collect());
        }
        self.births[&g].get(&id).copied().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("no birth record for genome {id}")))
    }

    pub fn genome(&mut self, id: u64) -> io::Result<Vec<f32>> {
        if let Some(w) = self.weights.get(&id) {
            return Ok(w.clone());
        }
        // A genome alive at a snapshot taken at/after its birth is stored there verbatim.
        let bg = birth_gen(id);
        if let Some(&s) = self.snaps.iter().find(|&&s| s >= bg)
            && let Some(w) = self.snapshot_has(s, id)?
        {
            self.weights.insert(id, w.clone());
            return Ok(w);
        }
        let b = self.birth(id)?;
        let w = if b.parent == NONE { brain::random_genome(b.seed) } else { brain::mutate(&self.genome(b.parent)?, b.seed, b.sigma) };
        self.weights.insert(id, w.clone());
        Ok(w)
    }

    /// Rebuild match `k` of generation `g`: (spec, per-slot genome ids, islands, weights).
    pub fn match_at(&mut self, g: u32, k: usize) -> io::Result<(MatchSpec, Vec<(u64, u8, bool, Vec<f32>)>)> {
        let lin = read_lineage(&self.dir, g)?;
        let hof: Vec<HofEntry> = read_hof(&self.dir)?.into_iter().filter(|h| h.generation < g).collect();
        let specs = schedule(&self.cfg, g, &lin.islands, hof.len());
        let spec = specs.get(k).cloned().ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("generation {g} has {} matches", specs.len())))?;
        let mut cars = Vec::new();
        for s in &spec.slots {
            cars.push(match *s {
                Slot::Pop(i) => {
                    let id = lin.ids[i as usize];
                    (id, lin.islands[i as usize], false, self.genome(id)?)
                }
                Slot::Hof(h) => {
                    let e = &hof[h as usize];
                    (e.id, e.island, true, e.w.clone())
                }
                Slot::Bot => (0, u8::MAX, false, Vec::new()),
            });
        }
        Ok((spec, cars))
    }

    pub fn match_count(&self, g: u32) -> io::Result<usize> {
        let lin = read_lineage(&self.dir, g)?;
        let hof_len = read_hof(&self.dir)?.iter().filter(|h| h.generation < g).count();
        Ok(schedule(&self.cfg, g, &lin.islands, hof_len).len())
    }
}

// ---------------------------------------------------------------- json helpers

pub fn b64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        s.push(T[(n >> 18) as usize & 63] as char);
        s.push(T[(n >> 12) as usize & 63] as char);
        s.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        s.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    s
}

pub fn weights_b64(w: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(w.len() * 4);
    for x in w {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    b64(&bytes)
}

pub fn car_json(id: u64, island: u8, hof: bool, w: &[f32]) -> String {
    if w.is_empty() {
        return "{\"bot\":true,\"tribe\":-1}".to_string();
    }
    format!(
        "{{\"id\":{id},\"name\":\"{}\",\"tribe\":{island},\"hof\":{hof},\"w\":\"{}\"}}",
        genome_name(id),
        weights_b64(w)
    )
}
