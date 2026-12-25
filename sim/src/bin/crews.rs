//! CREWS: co-evolve HEIST crew brains (season 3).
//!
//! Several lineages ("houses") evolve side by side, each one shared brain that
//! drives all three cars of its crew (each car with its own memory, senses and
//! seat number).
//!
//! The signal. Matches come in blocks of four on one arena seed. Two crews (three, in a
//! four-crew match) are being tested at once, each with its own random nudge of its brain;
//! the signs of the nudges follow a balanced pattern, so every nudge gets a clean
//! plus-minus difference out of the same four matches. The last crew is always someone from
//! the past or the scripted bot. Signed ranks of the differences give an ES gradient, Adam
//! takes the step, weight decay acts on the weights directly, and a slow running average of
//! each brain is what gets shown, saved into the league and judged.
//!
//! Every --check generations each lineage's average must hold up against opponents kept out
//! of training; if it got worse than its last accepted self, it goes back.
//!
//! Fitness: loot banked at the end minus the rivals', how long loot stayed banked, a win
//! bonus, and two helpers out of randomness that fade away: metres of loot pushed toward its
//! own vault, and how close loose loot sits to it. Nothing rewards any particular tactic.
//!
//!   crews train --run DIR [--lineages 4] [--blocks 192] [--sigma 0.05] [--lr 0.003]
//!               [--wd 0.00001] [--ema 0.9996] [--close 2] [--push 0.3] [--win-bonus 15]
//!               [--fade-from G --fade-gens 4000 (helpers go to zero)] [--check 400 --check-pairs 1200]
//!               [--snap 50] [--board 50] [--gens 0 (forever)] [--threads N] [--seed 1]
//!               [--four 0.25 (share of blocks with a fourth crew)]
//!       Resumes from DIR/state.bin when present. Writes:
//!         stats.jsonl   per generation: per-lineage fitness, scores and behaviour counts
//!         board.jsonl   periodic: each lineage vs scripted crews, round robin, vs its past self
//!         check.jsonl   periodic: keep or revert, per lineage
//!         theta/L<k>/latest.f32, theta/L<k>/gNNNNNN.f32   (averaged brains)
//!   crews train --run DIR --bodies 1 --from OTHERRUN [--arm-gens 1000] [--select-from 1500] [--any 0.25]
//!               [--garage 4] [--trials 4] [--trial 60] [--steal 0.05] [...]
//!       The same, with arms (rig.rs). Each lineage keeps a garage of body sets (one body per
//!       seat) and drives all of them with its one brain, plus random bodies in a share of its
//!       matches. For the first --select-from generations it only learns to drive; then newcomers (a changed set, now and then with a part stolen from a rival) play
//!       a protected trial; every set is scored on the training matches themselves, and a
//!       newcomer that beats the set it most resembles takes its place. Also writes
//!         bodies.jsonl   who joined, whose place it took, where it came from
//!         garage.json    every lineage's sets now
//!         theta/L<k>/*.kit   the best set at each snapshot
//!   crews judge --run DIR --a G --b G [--wa 1] [--wb 1] [--scale 1] [--pairs 3000] [--panel G]
//!       Paired: every lineage at generation a vs itself at b (each the mean of its last wa/wb
//!       snapshots) in the same matches against a frozen panel: a - b in win rate and loot.
//!       With bodies, --kitb frozen|bare|clone0|clone1|clone2|swap changes b's bodies: joints
//!       locked, none, one seat's body on all three cars, the next crew's set.
//!   crews probe --run DIR [--sigma 0.03,0.05,0.08] [--dirs 2000] [--window 100]
//!       Which rewards carry signal: each nudge is played on two separate arenas; prints one
//!       line per nudge with the plus-minus difference of every reward term on both.

use bump_sim::body::{Genome, MAX_GENES};
use bump_sim::brain::gauss;
use bump_sim::evo::{mix3, splitmix};
use bump_sim::hattn::{self, N_ARMS, N_PARAMS};
use bump_sim::heist::{CrewStats, MAPS, TIME};
use bump_sim::rng::Rng;
use bump_sim::world::World;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Crews in a board match, and the most in any match.
const CREWS: usize = 3;
const MAXC: usize = 4;
const PER: usize = 3;

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("crews: {msg}");
    std::process::exit(1)
}

fn read_f32(path: &Path) -> Vec<f32> {
    let b = fs::read(path).unwrap_or_else(|e| die(format!("{}: {e}", path.display())));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn write_f32(path: &Path, w: &[f32]) {
    let tmp = path.with_extension("tmp");
    let mut f = BufWriter::new(File::create(&tmp).unwrap_or_else(|e| die(format!("{}: {e}", tmp.display()))));
    for x in w {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
    drop(f);
    fs::rename(&tmp, path).unwrap();
}

fn append(path: &Path, line: &str) {
    let mut f = fs::OpenOptions::new().create(true).append(true).open(path).unwrap_or_else(|e| die(e));
    writeln!(f, "{line}").unwrap();
}

fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(usize, &T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= items.len() {
                            break;
                        }
                        local.push((i, f(i, &items[i])));
                    }
                    local
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });
    let mut all: Vec<(usize, R)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, r)| r).collect()
}

fn noise(seed: u64, g: u32, l: usize, p: usize, dim: usize) -> Vec<f32> {
    let mut rng = Rng::new(mix3(seed, (g as u64) << 8 | l as u64, p as u64), 0xc4e);
    (0..dim).map(|_| gauss(&mut rng)).collect()
}

/// The bodies of a crew, one per seat.
type Kit = [Genome; PER];

fn bare_kit() -> Kit {
    std::array::from_fn(|_| Genome::plain())
}

/// `[[part numbers of seat 0],[seat 1],[seat 2]]`
fn kit_text(k: &Kit) -> String {
    let seats: Vec<String> = k.iter().map(|g| format!("[{}]", g.to_f32().iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(","))).collect();
    format!("[{}]", seats.join(","))
}

fn kit_parse(t: &str) -> Kit {
    let mut seats = t.trim().trim_start_matches('[').trim_end_matches(']').split("],[").map(|q| {
        let v: Vec<f32> = q.split(',').filter(|x| !x.trim().is_empty()).map(|x| x.trim().parse().unwrap_or_else(|_| die(format!("bad kit number {x}")))).collect();
        Genome::from_f32(&v)
    });
    std::array::from_fn(|_| seats.next().unwrap_or_else(Genome::plain))
}

/// What a crew's bodies look like to a matchmaker: reach and skins, seat by seat.
fn looks(k: &Kit) -> Vec<f32> {
    k.iter().flat_map(|g| bump_sim::rig::looks(g)).collect()
}

fn unlike(a: &Kit, b: &Kit) -> f32 {
    looks(a).iter().zip(looks(b)).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
}

/// One set of bodies in a garage, or on trial for a place in it.
#[derive(Clone)]
struct Set {
    id: u32,
    parent: u32,
    born: u32,
    how: String,
    trial: bool,
    kit: Kit,
    /// This window's crew-matches and their summed fitness, squared fitness and wins.
    n: f64,
    fit: f64,
    fit2: f64,
    win: f64,
    /// Standing: running average of its score against the garage's mean.
    rep: f64,
}

impl Set {
    fn new(id: u32, parent: u32, born: u32, how: &str, trial: bool, kit: Kit) -> Set {
        Set { id, parent, born, how: how.into(), trial, kit, n: 0.0, fit: 0.0, fit2: 0.0, win: 0.0, rep: 0.0 }
    }
    fn score(&self) -> f64 {
        self.fit / self.n.max(1.0)
    }
    fn var(&self) -> f64 {
        (self.fit2 / self.n.max(1.0) - self.score().powi(2)).max(1.0) / self.n.max(1.0)
    }
    fn text(&self) -> String {
        format!(
            "{{\"id\":{},\"parent\":{},\"born\":{},\"how\":\"{}\",\"trial\":{},\"n\":{},\"score\":{:.2},\"win\":{:.3},\"rep\":{:.2},\"kit\":{}}}",
            self.id, self.parent, self.born, self.how, self.trial, self.n, self.score(), self.win / self.n.max(1.0), self.rep, kit_text(&self.kit)
        )
    }
}

/// The set a crew shows, saves and is judged with.
fn best(sets: &[Set]) -> &Set {
    sets.iter().filter(|s| !s.trial).max_by(|a, b| a.rep.total_cmp(&b.rep)).expect("empty garage")
}

fn sign(kit: &mut Kit, l: usize) {
    for x in kit.iter_mut().flat_map(|g| &mut g.genes) {
        if x.from < 0 {
            x.from = l as i8;
        }
    }
}

/// Bodies nobody owns, to teach the brain to drive anything.
fn any_kit(garages: &[Vec<Set>], rng: &mut Rng) -> Kit {
    if rng.f32() < 0.5 {
        // Someone's set, changed a few times over.
        let g = &garages[rng.below(garages.len() as u32) as usize];
        let k = &g[rng.below(g.len() as u32) as usize].kit;
        return std::array::from_fn(|s| (0..2 + rng.below(3)).fold(k[s].clone(), |g, _| g.mutate(rng)));
    }
    std::array::from_fn(|_| {
        if rng.f32() < 0.2 {
            return Genome::plain();
        }
        let mut g = Genome::random(rng);
        g.genes.truncate(3);
        g
    })
}

/// A changed copy of one of lineage `l`'s sets.
fn child(garages: &[Vec<Set>], l: usize, steal: f32, id: u32, born: u32, rng: &mut Rng) -> Set {
    let home: Vec<&Set> = garages[l].iter().filter(|s| !s.trial).collect();
    let (x, y) = (home[rng.below(home.len() as u32) as usize], home[rng.below(home.len() as u32) as usize]);
    let par = if x.rep >= y.rep { x } else { y };
    let mut kit = par.kit.clone();
    let seat = rng.below(PER as u32) as usize;
    let u = rng.f32();
    let mut how = "";
    if u < steal {
        // Theft: a whole part of a rival's best set, bolted onto one of ours.
        let mut r = rng.below(garages.len() as u32 - 1) as usize;
        r += (r >= l) as usize;
        let theirs = &best(&garages[r]).kit;
        let from: Vec<(usize, usize)> = (0..PER).flat_map(|s| (0..theirs[s].genes.len()).map(move |i| (s, i))).collect();
        if !from.is_empty() {
            let (s, i) = from[rng.below(from.len() as u32) as usize];
            while kit[seat].genes.len() >= MAX_GENES {
                let k = rng.below(kit[seat].genes.len() as u32) as usize;
                kit[seat].cut(k);
            }
            kit[seat].graft(&theirs[s], i);
            how = "steal";
        }
    } else if u < steal + 0.08 {
        // One car's body copied onto a crewmate (clones), or onto it from another set (a cross).
        kit[seat] = if rng.f32() < 0.5 { kit[(seat + 1 + rng.below(2) as usize) % PER].clone() } else { y.kit[seat].clone() };
        how = "copy";
    }
    if how.is_empty() {
        how = "change";
        for _ in 0..1 + (rng.f32() < 0.3) as usize {
            kit[seat] = kit[seat].mutate(rng);
        }
    }
    // At most one car per crew goes bare.
    while kit.iter().filter(|g| g.genes.is_empty()).count() > 1 {
        let k = rng.below(PER as u32) as usize;
        if kit[k].genes.is_empty() {
            kit[k] = kit[k].mutate(rng);
        }
    }
    sign(&mut kit, l);
    Set::new(id, par.id, born, how, true, kit)
}

/// Who drives a crew slot.
#[derive(Clone, Copy, Debug)]
enum Crew {
    /// Nudged brain `c` (2d: plus, 2d+1: minus direction d).
    Cand(usize),
    /// Lineage `l` as it is now.
    Now(usize),
    /// Snapshot `s` of the league pool.
    Snap(usize),
    /// The scripted crew bot.
    Bot,
}

struct Job {
    arena: u32,
    /// Crews in this match (3 or 4); slots past n are unused.
    n: usize,
    crews: [Crew; MAXC],
    /// Bodies per crew: an index into Weights::kits (-1: a snapshot's own, or bare hulls).
    kit: [i32; MAXC],
}

/// One crew's result in one match.
#[derive(Clone, Copy, Default)]
struct Res {
    fit: f32,
    own: f32,
    opp: f32,
    win: bool,
    /// The Jackpot sits in this crew's vault at the end.
    jackpot: bool,
    map: u8,
    close: f32,
    st: CrewStats,
}

struct Weights<'a> {
    cands: &'a [Vec<f32>],
    now: &'a [Vec<f32>],
    snaps: &'a [Snap],
    /// None: matches without arms.
    kits: Option<&'a [Kit]>,
}

struct Snap {
    lineage: usize,
    generation: u32,
    w: Vec<f32>,
    kit: Option<Kit>,
}

#[derive(Clone, Copy)]
struct Fit {
    close: f32,
    push: f32,
    win_bonus: f32,
}

fn play(job: &Job, ws: &Weights, fit: &Fit) -> [Res; MAXC] {
    let nc = job.n;
    let mut w = World::new_heist(job.arena as u64, nc, PER, false);
    w.render_enabled = false;
    for (k, c) in job.crews.iter().enumerate().take(nc) {
        let wt: Option<&Vec<f32>> = match *c {
            Crew::Cand(i) => Some(&ws.cands[i]),
            Crew::Now(l) => Some(&ws.now[l]),
            Crew::Snap(s) => Some(&ws.snaps[s].w),
            Crew::Bot => None,
        };
        if let Some(wt) = wt {
            for s in 0..PER {
                w.set_heist(k * PER + s, wt.clone());
            }
        }
        if let Some(kits) = ws.kits {
            let kit = match (job.kit[k], *c) {
                (i, _) if i >= 0 => Some(&kits[i as usize]),
                (_, Crew::Snap(s)) => ws.snaps[s].kit.as_ref(),
                _ => None,
            };
            for s in 0..PER {
                w.set_body(k * PER + s, kit.map_or(&Genome::plain(), |q| &q[s]));
            }
        }
    }
    while !w.round_over {
        w.step();
    }
    let h = w.heist.as_ref().unwrap();
    let mut out = [Res::default(); MAXC];
    for k in 0..nc {
        let own = h.vaults[k].score as f32;
        let opp = (0..nc).filter(|&j| j != k).map(|j| h.vaults[j].score as f32).sum::<f32>() / (nc - 1) as f32;
        let win = h.winner == k as i32;
        let st = h.stats[k];
        let close = h.closeness(k);
        let f = 10.0 * own - 5.0 * opp + 4.0 * st.banked / TIME + fit.close * close + fit.push * st.push + if win { fit.win_bonus } else { 0.0 };
        let jackpot = h.loot.iter().any(|l| l.jackpot && l.vault == k as i8);
        out[k] = Res { fit: f, own, opp, win, jackpot, map: h.map, close, st };
    }
    out
}

/// Running per-lineage totals for the logs.
#[derive(Default, Clone)]
struct Agg {
    n: f64,
    fit: f64,
    own: f64,
    opp: f64,
    wins: f64,
    dep: f64,
    gifts: f64,
    steals: f64,
    lost: f64,
    kos: f64,
    deaths: f64,
    copush: f64,
    plug_l: f64,
    plug_c: f64,
    raid: f64,
    guard: f64,
    blasts: f64,
    sig_abs: f64,
    sig_carry: f64,
    carry: f64,
    sig_free: f64,
    free: f64,
    push: f64,
    hexed: f64,
    purged: f64,
    self_hex: f64,
    pit_kos: f64,
    falls: f64,
    sunk: f64,
    kicks: f64,
    jackpot: f64,
    /// Per map: matches, and loot banked.
    map_n: [f64; MAPS.len()],
    map_own: [f64; MAPS.len()],
}

impl Agg {
    fn add(&mut self, r: &Res) {
        let s = &r.st;
        self.n += 1.0;
        self.fit += r.fit as f64;
        self.own += r.own as f64;
        self.opp += r.opp as f64;
        self.wins += r.win as u8 as f64;
        self.dep += s.deposits as f64;
        self.gifts += s.gifts as f64;
        self.steals += s.steals as f64;
        self.lost += s.lost as f64;
        self.kos += s.kos as f64;
        self.deaths += s.deaths as f64;
        self.copush += s.copush_ticks as f64 / 60.0;
        self.plug_l += s.plug_loot_ticks as f64 / 60.0;
        self.plug_c += s.plug_car_ticks as f64 / 60.0;
        self.raid += s.raid_ticks as f64 / 60.0;
        self.guard += s.guard_ticks as f64 / 60.0;
        self.blasts += s.blasts as f64;
        self.sig_abs += s.sig_abs as f64;
        self.sig_carry += s.sig_carry as f64;
        self.carry += s.carry_ticks as f64;
        self.sig_free += s.sig_free as f64;
        self.free += s.free_ticks as f64;
        self.push += s.push as f64;
        self.hexed += s.hexed as f64;
        self.purged += s.purged as f64;
        self.self_hex += s.self_hex as f64;
        self.pit_kos += s.pit_kos as f64;
        self.falls += s.falls as f64;
        self.sunk += s.sunk as f64;
        self.kicks += s.kicks as f64;
        self.jackpot += r.jackpot as u8 as f64;
        let m = (r.map as usize).min(MAPS.len() - 1);
        self.map_n[m] += 1.0;
        self.map_own[m] += r.own as f64;
    }

    fn json(&self) -> String {
        let n = self.n.max(1.0);
        let maps: Vec<String> = (0..MAPS.len()).map(|m| if self.map_n[m] > 0.0 { format!("{:.3}", self.map_own[m] / self.map_n[m]) } else { "null".into() }).collect();
        let extra = format!(
            ",\"hexed\":{:.3},\"purged\":{:.3},\"self_hex\":{:.3},\"pit_kos\":{:.3},\"falls\":{:.3},\"sunk\":{:.3},\"kicks\":{:.2},\"jackpot\":{:.3},\"maps\":[{}]",
            self.hexed / n,
            self.purged / n,
            self.self_hex / n,
            self.pit_kos / n,
            self.falls / n,
            self.sunk / n,
            self.kicks / n,
            self.jackpot / n,
            maps.join(",")
        );
        let base = format!(
            "{{\"fit\":{:.2},\"own\":{:.3},\"opp\":{:.3},\"win\":{:.3},\"dep\":{:.3},\"gifts\":{:.3},\"steals\":{:.3},\"lost\":{:.3},\"kos\":{:.2},\"deaths\":{:.2},\"copush\":{:.2},\"plug_loot\":{:.2},\"plug_car\":{:.2},\"raid\":{:.2},\"guard\":{:.2},\"blasts\":{:.2},\"sig_abs\":{:.3},\"sig_carry\":{:.3},\"sig_free\":{:.3},\"push\":{:.2}}}",
            self.fit / n,
            self.own / n,
            self.opp / n,
            self.wins / n,
            self.dep / n,
            self.gifts / n,
            self.steals / n,
            self.lost / n,
            self.kos / n,
            self.deaths / n,
            self.copush / n,
            self.plug_l / n,
            self.plug_c / n,
            self.raid / n,
            self.guard / n,
            self.blasts / n,
            self.sig_abs / (self.carry + self.free).max(1.0),
            self.sig_carry / self.carry.max(1.0),
            self.sig_free / self.free.max(1.0),
            self.push / n,
        );
        // Splice the remix fields in before the closing brace.
        format!("{}{}}}", &base[..base.len() - 1], extra)
    }
}

struct Lineage {
    theta: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    /// Slow running average of theta: the brain everyone sees.
    avg: Vec<f32>,
    /// The last average that passed its check, and when.
    kept: Vec<f32>,
    kept_at: u32,
}

struct State {
    generation: u32,
    t: u32,
    lin: Vec<Lineage>,
    /// Body sets per lineage (empty: a run without arms), and the last id given out.
    garages: Vec<Vec<Set>>,
    ids: u32,
}

fn save_state(path: &Path, s: &State) {
    let tmp = path.with_extension("tmp");
    let mut f = BufWriter::new(File::create(&tmp).unwrap());
    f.write_all(b"CRW2").unwrap();
    for x in [s.generation, s.t, s.lin.len() as u32, s.lin[0].theta.len() as u32] {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
    for l in &s.lin {
        f.write_all(&l.kept_at.to_le_bytes()).unwrap();
        for v in [&l.theta, &l.m, &l.v, &l.avg, &l.kept] {
            for x in v.iter() {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
    }
    // The garages follow as text, one set per line.
    if !s.garages.is_empty() {
        writeln!(f, "{}", s.ids).unwrap();
        for (l, g) in s.garages.iter().enumerate() {
            for x in g {
                writeln!(f, "{l} {} {} {} {} {} {} {} {} {} {} {}", x.id, x.parent, x.born, x.how, x.trial as u8, x.n, x.fit, x.fit2, x.win, x.rep, kit_text(&x.kit)).unwrap();
            }
        }
    }
    f.flush().unwrap();
    drop(f);
    fs::rename(&tmp, path).unwrap();
}

/// The state, and whether it came from the old trainer (theta, m, v only).
fn load_state(path: &Path) -> Option<(State, bool)> {
    let mut b = Vec::new();
    File::open(path).ok()?.read_to_end(&mut b).ok()?;
    let old = &b[..4] == b"CREW";
    if !old && &b[..4] != b"CRW2" {
        die("state.bin: bad magic");
    }
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let nl = u(12) as usize;
    let dim = u(16) as usize;
    if dim != N_PARAMS && dim != N_ARMS {
        die("state.bin: brain size changed");
    }
    let f = |o: usize| -> Vec<f32> { b[o..o + dim * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let nb = dim * 4;
    let lin = (0..nl)
        .map(|l| {
            if old {
                let o = 20 + 3 * l * nb;
                Lineage { theta: f(o), m: f(o + nb), v: f(o + 2 * nb), avg: f(o), kept: f(o), kept_at: u(4) }
            } else {
                let o = 20 + l * (4 + 5 * nb);
                Lineage { kept_at: u(o), theta: f(o + 4), m: f(o + 4 + nb), v: f(o + 4 + 2 * nb), avg: f(o + 4 + 3 * nb), kept: f(o + 4 + 4 * nb) }
            }
        })
        .collect();
    let (mut garages, mut ids) = (vec![], 0);
    let end = 20 + nl * (4 + 5 * nb);
    if !old && b.len() > end {
        let t = std::str::from_utf8(&b[end..]).unwrap_or_else(|e| die(e));
        let mut lines = t.lines();
        ids = lines.next().unwrap().parse().unwrap();
        garages = vec![vec![]; nl];
        for line in lines {
            let q: Vec<&str> = line.splitn(12, ' ').collect();
            let n = |i: usize| -> f64 { q[i].parse().unwrap_or_else(|_| die(format!("garage line {line}"))) };
            garages[n(0) as usize].push(Set { id: n(1) as u32, parent: n(2) as u32, born: n(3) as u32, how: q[4].into(), trial: n(5) > 0.0, n: n(6), fit: n(7), fit2: n(8), win: n(9), rep: n(10), kit: kit_parse(q[11]) });
        }
    }
    Some((State { generation: u(4), t: u(8), lin, garages, ids }, old))
}

/// Mean of lineage `l`'s last `n` snapshots up to generation `g`.
fn mean_brain(snaps: &[Snap], l: usize, g: u32, n: usize) -> Vec<f32> {
    let mut mine: Vec<&Snap> = snaps.iter().filter(|s| s.lineage == l && s.generation <= g).collect();
    mine.sort_by_key(|s| std::cmp::Reverse(s.generation));
    mine.truncate(n.max(1));
    if mine.is_empty() {
        die(format!("no snapshot of L{l} at or before {g}"));
    }
    let mut a = vec![0f64; mine[0].w.len()];
    for s in &mine {
        for (x, y) in a.iter_mut().zip(&s.w) {
            *x += *y as f64;
        }
    }
    a.iter().map(|x| (*x / mine.len() as f64) as f32).collect()
}

/// The opponents that checks and judges use.
fn held_out(generation: u32) -> bool {
    generation % 1000 == 500
}

/// Training never meets those, nor their near twins from just before and after.
fn for_training(generation: u32) -> bool {
    !(300..=700).contains(&(generation % 1000))
}

fn load_snaps(run: &Path, n_lin: usize) -> Vec<Snap> {
    let mut snaps = Vec::new();
    for l in 0..n_lin {
        let dir = run.join(format!("theta/L{l}"));
        let mut files: Vec<PathBuf> = fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).collect();
        files.retain(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('g') && n.ends_with(".f32")));
        files.sort();
        for p in files {
            let g: u32 = p.file_stem().unwrap().to_str().unwrap()[1..].parse().unwrap_or(0);
            let kit = fs::read_to_string(p.with_extension("kit")).ok().map(|t| kit_parse(&t));
            snaps.push(Snap { lineage: l, generation: g, w: read_f32(&p), kit });
        }
    }
    snaps
}

/// Four matches on one arena: the crews under test (lineage, direction) and who fills the last seat.
struct Block {
    arena: u32,
    n: usize,
    /// Seat of each tested crew, its lineage, its direction.
    test: Vec<(usize, usize, usize)>,
    extra: (usize, Crew),
    /// Bodies of each tested crew (an index into Weights::kits), the same in all four matches.
    kits: Vec<i32>,
}

/// Signs of the tested crews in the block's four matches: every column balanced and orthogonal.
const SIGNS: [[f32; 3]; 4] = [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]];

impl Block {
    fn jobs(&self) -> [Job; 4] {
        SIGNS.map(|sg| {
            let mut crews = [Crew::Bot; MAXC];
            crews[self.extra.0] = self.extra.1;
            for (i, &(seat, _, d)) in self.test.iter().enumerate() {
                crews[seat] = Crew::Cand(2 * d + (sg[i] < 0.0) as usize);
            }
            let mut kit = [-1; MAXC];
            for (&(seat, _, _), &k) in self.test.iter().zip(&self.kits) {
                kit[seat] = k;
            }
            Job { arena: self.arena, n: self.n, crews, kit }
        })
    }
}

/// `blocks` blocks with every lineage tested equally often. Directions are numbered from 0.
fn deal(blocks: usize, four: f32, n_lin: usize, pool: &[usize], recent: usize, seed: u64, rng: &mut Rng) -> (Vec<Block>, Vec<usize>) {
    let n4 = ((blocks as f32 * four).round() as usize).min(blocks);
    let (mut out, mut dirs) = (Vec::new(), Vec::new());
    let mut combos: [Vec<Vec<usize>>; 2] = [vec![], vec![]];
    for b in 0..blocks {
        let four = b < n4;
        let (n, k) = if four { (MAXC, 3) } else { (CREWS, 2) };
        let deck = &mut combos[four as usize];
        if deck.is_empty() {
            for m in 0u32..1 << n_lin {
                if m.count_ones() as usize == k {
                    deck.push((0..n_lin).filter(|j| m >> j & 1 == 1).collect());
                }
            }
            shuffle(deck, rng);
        }
        let mut who = deck.pop().unwrap();
        shuffle(&mut who, rng);
        let mut seats: Vec<usize> = (0..n).collect();
        shuffle(&mut seats, rng);
        let test = who
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                dirs.push(l);
                (seats[i], l, dirs.len() - 1)
            })
            .collect();
        // The last seat: someone from the past (half the time from the recent past), or the bot.
        let extra = if rng.f32() < 0.7 && !pool.is_empty() {
            let from = if rng.f32() < 0.5 { pool.len().saturating_sub(recent) } else { 0 };
            Crew::Snap(pool[from + rng.below((pool.len() - from) as u32) as usize])
        } else {
            Crew::Bot
        };
        let arena = (splitmix(mix3(seed, b as u64, 0xb10c)) & 0xffff_ffff) as u32;
        out.push(Block { arena, n, test, extra: (seats[k], extra), kits: vec![] });
    }
    (out, dirs)
}

/// Plus and minus brains for each direction.
fn nudge(base: &[&Vec<f32>], dirs: &[usize], eps: &[Vec<f32>], sigma: f32, threads: usize) -> Vec<Vec<f32>> {
    let ix: Vec<usize> = (0..2 * dirs.len()).collect();
    par_map(&ix, threads, |_, &c| {
        let s = if c % 2 == 0 { sigma } else { -sigma };
        base[dirs[c / 2]].iter().zip(&eps[c / 2]).map(|(t, x)| t + s * x).collect()
    })
}

/// Paired comparison of brains `a` and `b` for each lineage, in the same matches against
/// `panel` (lineage, brain) and the scripted bot. Per lineage: mean and variance-of-mean of the
/// differences in win rate, loot margin and unshaped fitness. `kits`: every lineage's bodies as a,
/// then as b.
fn versus(a: &[Vec<f32>], b: &[Vec<f32>], kits: Option<&[Kit]>, panel: &[Snap], pairs: usize, seed: u64, threads: usize) -> Vec<[(f64, f64); 3]> {
    let nl = a.len();
    let fit = Fit { close: 0.0, push: 0.0, win_bonus: 15.0 };
    let mut jobs = Vec::new();
    let both: Vec<Vec<f32>> = a.iter().chain(b).cloned().collect();
    for l in 0..nl {
        let others: Vec<usize> = (0..panel.len()).filter(|&i| panel[i].lineage != l).collect();
        for m in 0..pairs {
            let mut rng = Rng::new(mix3(seed, l as u64, m as u64), 0x7a);
            let n = if m % 4 == 3 { MAXC } else { CREWS };
            let seat = (m / 4 + m) % n;
            let mut crews = [Crew::Bot; MAXC];
            for (k, c) in crews.iter_mut().enumerate().take(n) {
                if k != seat && rng.f32() < 0.85 {
                    *c = Crew::Snap(others[rng.below(others.len() as u32) as usize]);
                }
            }
            let arena = (splitmix(mix3(seed ^ 0xa1, l as u64, m as u64)) & 0xffff_ffff) as u32;
            for v in 0..2 {
                crews[seat] = Crew::Now(v * nl + l);
                let mut kit = [-1; MAXC];
                if kits.is_some() {
                    kit[seat] = (v * nl + l) as i32;
                }
                jobs.push((Job { arena, n, crews, kit }, seat));
            }
        }
    }
    let ws = Weights { cands: &[], now: &both, snaps: panel, kits };
    let o = par_map(&jobs, threads, |_, (j, seat)| {
        let r = play(j, &ws, &fit)[*seat];
        [r.win as u8 as f64, (r.own - r.opp) as f64, r.fit as f64]
    });
    (0..nl)
        .map(|l| {
            let mut out = [(0.0, 0.0); 3];
            for (q, x) in out.iter_mut().enumerate() {
                let d: Vec<f64> = (0..pairs).map(|m| o[2 * (l * pairs + m)][q] - o[2 * (l * pairs + m) + 1][q]).collect();
                let mean = d.iter().sum::<f64>() / pairs as f64;
                *x = (mean, d.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (pairs as f64 * (pairs as f64 - 1.0)));
            }
            out
        })
        .collect()
}

fn args() -> (String, HashMap<String, String>) {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut a: HashMap<String, String> = HashMap::new();
    let mut i = 1;
    while i < v.len() {
        a.insert(v[i].trim_start_matches("--").to_string(), v.get(i + 1).cloned().unwrap_or_default());
        i += 2;
    }
    (v.first().cloned().unwrap_or_default(), a)
}

fn judge(run: &Path, n_lin: usize, threads: usize, how: &str, num: &dyn Fn(&str, f64) -> f64) {
    let snaps = load_snaps(run, n_lin);
    let last = snaps.iter().map(|s| s.generation).max().unwrap_or(0) as f64;
    let (ga, gb) = (num("a", last) as u32, num("b", last) as u32);
    let sc = num("scale", 1.0) as f32;
    let a: Vec<Vec<f32>> = (0..n_lin).map(|l| mean_brain(&snaps, l, ga, num("wa", 1.0) as usize).iter().map(|x| x * sc).collect()).collect();
    let b: Vec<Vec<f32>> = (0..n_lin).map(|l| mean_brain(&snaps, l, gb, num("wb", 1.0) as usize)).collect();
    // Bodies: each side's best set at its generation, b's changed by --kitb.
    let armed = snaps.iter().any(|s| s.kit.is_some());
    let kit_at = |l: usize, g: u32| -> Kit {
        snaps.iter().filter(|s| s.lineage == l && s.generation <= g && s.kit.is_some()).max_by_key(|s| s.generation).and_then(|s| s.kit.clone()).unwrap_or_else(bare_kit)
    };
    let kits: Vec<Kit> = (0..n_lin)
        .map(|l| kit_at(l, ga))
        .chain((0..n_lin).map(|l| {
            let k = kit_at(l, gb);
            match how {
                "" => k,
                "frozen" => k.map(|g| g.frozen()),
                "bare" => bare_kit(),
                "swap" => kit_at((l + 1) % n_lin, gb),
                _ => match how.strip_prefix("clone").and_then(|s| s.parse::<usize>().ok()) {
                    Some(s) if s < PER => std::array::from_fn(|_| k[s].clone()),
                    _ => die(format!("--kitb {how}")),
                },
            }
        }))
        .collect();
    // The panel: held-out snapshots from the second half of history up to --panel, a fixed list.
    let top = num("panel", if armed { last } else { 37650.0 }) as u32;
    let panel: Vec<Snap> = snaps.into_iter().filter(|s| held_out(s.generation) && s.generation <= top && s.generation * 2 >= top).collect();
    let pairs = num("pairs", 3000.0) as usize / n_lin;
    let r = versus(&a, &b, armed.then_some(&kits), &panel, pairs, num("seed", 77.0) as u64, threads);
    let show = |x: &[(f64, f64); 3]| format!("win {:+.1} +/- {:.1} points   loot margin {:+.2} +/- {:.2}   fitness {:+.1} +/- {:.1}", 100.0 * x[0].0, 100.0 * x[0].1.sqrt(), x[1].0, x[1].1.sqrt(), x[2].0, x[2].1.sqrt());
    let mut all = [(0.0, 0.0); 3];
    for (l, x) in r.iter().enumerate() {
        println!("L{l}   {}", show(x));
        for q in 0..3 {
            all[q].0 += x[q].0 / n_lin as f64;
            all[q].1 += x[q].1 / (n_lin * n_lin) as f64;
        }
    }
    println!("ALL  {}   (gen {ga} minus gen {gb}, {} pairs, panel of {})", show(&all), pairs * n_lin, panel.len());
}

fn probe(run: &Path, n_lin: usize, threads: usize, a: &HashMap<String, String>, num: &dyn Fn(&str, f64) -> f64) {
    let snaps = load_snaps(run, n_lin);
    let last = snaps.iter().map(|s| s.generation).max().unwrap_or(0);
    let base: Vec<Vec<f32>> = (0..n_lin).map(|l| mean_brain(&snaps, l, last, num("window", 100.0) as usize)).collect();
    let refs: Vec<&Vec<f32>> = base.iter().collect();
    let pool: Vec<usize> = (0..snaps.len()).filter(|&i| for_training(snaps[i].generation)).collect();
    let fit = Fit { close: 0.0, push: 0.0, win_bonus: 15.0 };
    println!("sigma lineage crews | own opp win banked close push kos deaths steals dep | same, second arena | mean own, win");
    for sg in a.get("sigma").cloned().unwrap_or("0.03,0.05,0.08".into()).split(',') {
        let sigma: f32 = sg.parse().unwrap();
        let want = num("dirs", 2000.0) as usize;
        let mut done = 0;
        let mut part = 0u64;
        while done < want {
            part += 1;
            let mut rng = Rng::new(mix3(num("seed", 5.0) as u64, part, sigma.to_bits() as u64), 9);
            let (bl, dirs) = deal(192, num("four", 0.25) as f32, n_lin, &pool, pool.len() / 2, mix3(0x9a0be, part, sigma.to_bits() as u64), &mut rng);
            let ix: Vec<usize> = (0..dirs.len()).collect();
            let eps = par_map(&ix, threads, |_, &d| noise(0x9a0be ^ sigma.to_bits() as u64, part as u32, 0, d, base[0].len()));
            let cands = nudge(&refs, &dirs, &eps, sigma, threads);
            let ws = Weights { cands: &cands, now: &base, snaps: &snaps, kits: None };
            let mut jobs = Vec::new();
            for b in &bl {
                for half in 0..2u32 {
                    for mut j in b.jobs() {
                        j.arena = j.arena.wrapping_add(half * 0x5bd1_e995);
                        jobs.push(j);
                    }
                }
            }
            let o = par_map(&jobs, threads, |_, j| play(j, &ws, &fit));
            for (bi, b) in bl.iter().enumerate() {
                for (i, &(seat, l, _)) in b.test.iter().enumerate() {
                    let mut line = format!("{sigma} {l} {}", b.n);
                    let mut mean = [0f32; 2];
                    for half in 0..2 {
                        let mut d = [0f32; 10];
                        for m in 0..4 {
                            let r = &o[bi * 8 + half * 4 + m][seat];
                            let y = [r.own, r.opp, r.win as u8 as f32, r.st.banked / TIME, r.close, r.st.push, r.st.kos as f32, r.st.deaths as f32, r.st.steals as f32, r.st.deposits as f32];
                            for q in 0..10 {
                                d[q] += SIGNS[m][i] * y[q] / 2.0;
                            }
                            mean[0] += r.own / 8.0;
                            mean[1] += r.win as u8 as f32 / 8.0;
                        }
                        for x in d {
                            line += &format!(" {x:.4}");
                        }
                    }
                    println!("{line} {:.4} {:.4}", mean[0], mean[1]);
                }
            }
            done += dirs.len();
        }
    }
}

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i as u32 + 1) as usize);
    }
}

fn main() {
    let (cmd, a) = args();
    let get = |k: &str| a.get(k).cloned();
    let num = |k: &str, d: f64| get(k).map(|s| s.parse::<f64>().unwrap_or_else(|_| die(format!("--{k} {s}")))).unwrap_or(d);
    let run = PathBuf::from(get("run").unwrap_or_else(|| die("--run required")));
    let n_lin = num("lineages", 4.0) as usize;
    let threads = num("threads", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) as f64) as usize;
    match cmd.as_str() {
        "train" => {}
        "judge" => return judge(&run, n_lin, threads, &get("kitb").unwrap_or_default(), &num),
        "probe" => return probe(&run, n_lin, threads, &a, &num),
        _ => die("usage: crews train|judge|probe --run DIR [...] (see source header)"),
    }
    let blocks = num("blocks", 192.0) as usize;
    let sigma = num("sigma", 0.05) as f32;
    let lr = num("lr", 0.003) as f32;
    let wd = num("wd", 0.00001) as f32;
    let ema = num("ema", 0.9996) as f32;
    let base_fit = Fit { close: num("close", 2.0) as f32, push: num("push", 0.3) as f32, win_bonus: num("win-bonus", 15.0) as f32 };
    let snap = num("snap", 50.0) as u32;
    let board_every = num("board", 50.0) as u32;
    let check_every = num("check", 400.0) as u32;
    let check_pairs = num("check-pairs", 1200.0) as usize;
    let max_gens = num("gens", 0.0) as u32;
    let seed = num("seed", 1.0) as u64;
    let four = num("four", 0.25) as f32;
    let bodies = num("bodies", 0.0) > 0.0;
    let (n_garage, n_trials) = (num("garage", 4.0) as usize, num("trials", 4.0) as usize);
    let (window, steal, any) = (num("trial", 60.0) as u32, num("steal", 0.05) as f32, num("any", 0.25) as f32);
    let arm_gens = num("arm-gens", 1000.0) as f32;
    let select_from = num("select-from", 1500.0) as u32;
    let dim = if bodies { N_ARMS } else { N_PARAMS };
    assert!(n_lin >= 3, "need at least 3 lineages (a match has 3 crews)");

    for l in 0..n_lin {
        fs::create_dir_all(run.join(format!("theta/L{l}"))).unwrap_or_else(|e| die(e));
    }
    let mut snaps: Vec<Snap> = load_snaps(&run, n_lin);
    let state_path = run.join("state.bin");
    let mut st = match load_state(&state_path) {
        Some((mut s, old)) => {
            eprintln!("resuming at generation {}", s.generation);
            if s.lin.len() != n_lin {
                die("--lineages differs from the saved run");
            }
            if old {
                // From the old trainer: start each brain at the average of its last 100 snapshots.
                fs::copy(&state_path, run.join("state-old-trainer.bin")).unwrap_or_else(|e| die(e));
                s.t = 0;
                for (l, x) in s.lin.iter_mut().enumerate() {
                    let w = mean_brain(&snaps, l, s.generation, 100);
                    *x = Lineage { theta: w.clone(), avg: w.clone(), kept: w, kept_at: s.generation, m: vec![0.0; dim], v: vec![0.0; dim] };
                }
                eprintln!("old trainer state: restarted every brain from the mean of its last 100 snapshots");
            }
            s
        }
        None => {
            let lin: Vec<Lineage> = (0..n_lin)
                .map(|l| {
                    let mut theta = match get("from") {
                        Some(d) => read_f32(&PathBuf::from(d).join(format!("theta/L{l}/latest.f32"))),
                        None => hattn::random_weights(splitmix(seed ^ (0x11 + l as u64 * 0x9e37))),
                    };
                    if bodies {
                        theta = hattn::grow(theta);
                    }
                    write_f32(&run.join(format!("theta/L{l}/g000000.f32")), &theta);
                    snaps.push(Snap { lineage: l, generation: 0, w: theta.clone(), kit: None });
                    Lineage { avg: theta.clone(), kept: theta.clone(), kept_at: 0, theta, m: vec![0.0; dim], v: vec![0.0; dim] }
                })
                .collect();
            fs::write(run.join("config.txt"), format!("{a:?}\nweights={dim}\n")).unwrap();
            State { generation: 0, t: 0, lin, garages: vec![], ids: 0 }
        }
    };
    if st.lin[0].theta.len() != dim {
        die("--bodies differs from the saved run");
    }
    if bodies && st.garages.is_empty() {
        // Every garage opens with sets of one simple part per car.
        let mut rng = Rng::new(mix3(seed, 0x6a7a, 1), 5);
        for l in 0..n_lin {
            let mut g = vec![];
            for _ in 0..n_garage {
                let mut kit = bare_kit();
                for b in kit.iter_mut() {
                    *b = Genome::random(&mut rng);
                    b.genes.truncate(1);
                }
                sign(&mut kit, l);
                st.ids += 1;
                g.push(Set::new(st.ids, 0, st.generation, "first", false, kit));
            }
            st.garages.push(g);
        }
    }
    let fade_from = num("fade-from", 0.0) as u32;
    let fade_gens = num("fade-gens", 0.0) as f32;
    eprintln!("{n_lin} lineages, {blocks} blocks ({} matches per generation), {} snapshots, {dim} weights, {threads} threads", blocks * 4, snaps.len());

    loop {
        if max_gens > 0 && st.generation >= max_gens {
            break;
        }
        let t0 = Instant::now();
        let g = st.generation;
        let keep = if fade_gens > 0.0 { 1.0 - ((g.saturating_sub(fade_from)) as f32 / fade_gens).min(1.0) } else { 1.0 };
        let fit = Fit { close: base_fit.close * keep, push: base_fit.push * keep, ..base_fit };

        // Deal the matches, nudge the brains, play.
        let mut rng = Rng::new(mix3(seed, g as u64, 0x5ea7), 3);
        let mut pool: Vec<usize> = (0..snaps.len()).filter(|&i| for_training(snaps[i].generation)).collect();
        pool.sort_by_key(|&i| snaps[i].generation);
        let (mut bl, dirs) = deal(blocks, four, n_lin, &pool, 4 * n_lin, mix3(seed, g as u64, 0xa4e), &mut rng);
        // Bodies for the crews under test: own sets, sometimes anything at all, and at first often none.
        let mut kits: Vec<Kit> = vec![];
        let mut set_of: Vec<Option<usize>> = vec![None; dirs.len()];
        if bodies {
            for (l, n) in (0..n_lin).map(|l| (l, st.garages[l].iter().filter(|s| s.trial).count())).collect::<Vec<_>>() {
                for _ in n..n_trials {
                    st.ids += 1;
                    let c = child(&st.garages, l, steal, st.ids, g, &mut rng);
                    st.garages[l].push(c);
                }
            }
            let armed = if arm_gens > 0.0 { (0.3 + 0.7 * g as f32 / arm_gens).min(1.0) } else { 1.0 };
            let mut turn = vec![rng.below(1 << 16) as usize; n_lin];
            for b in &mut bl {
                for &(_, l, d) in &b.test {
                    let u = rng.f32();
                    kits.push(if u >= armed {
                        bare_kit()
                    } else if u < armed * any {
                        any_kit(&st.garages, &mut rng)
                    } else {
                        turn[l] += 1;
                        let i = turn[l] % st.garages[l].len();
                        set_of[d] = Some(i);
                        st.garages[l][i].kit.clone()
                    });
                    b.kits.push(kits.len() as i32 - 1);
                }
            }
        }
        let ix: Vec<usize> = (0..dirs.len()).collect();
        let eps: Vec<Vec<f32>> = par_map(&ix, threads, |_, &d| noise(seed, g, dirs[d], d, dim));
        let thetas: Vec<&Vec<f32>> = st.lin.iter().map(|l| &l.theta).collect();
        let cands = nudge(&thetas, &dirs, &eps, sigma, threads);
        let jobs: Vec<Job> = bl.iter().flat_map(|b| b.jobs()).collect();
        let ws = Weights { cands: &cands, now: &[], snaps: &snaps, kits: bodies.then_some(&kits[..]) };
        let outs: Vec<[Res; MAXC]> = par_map(&jobs, threads, |_, j| play(j, &ws, &fit));

        // One plus-minus difference per direction.
        let mut diff = vec![0f64; dirs.len()];
        let mut agg = vec![Agg::default(); n_lin];
        for (bi, b) in bl.iter().enumerate() {
            for m in 0..4 {
                let o = &outs[bi * 4 + m];
                for (i, &(seat, l, d)) in b.test.iter().enumerate() {
                    diff[d] += SIGNS[m][i] as f64 * o[seat].fit as f64 / 2.0;
                    agg[l].add(&o[seat]);
                    if let Some(i) = set_of[d] {
                        let (x, f) = (&mut st.garages[l][i], o[seat].fit as f64);
                        x.n += 1.0;
                        x.fit += f;
                        x.fit2 += f * f;
                        x.win += o[seat].win as u8 as f64;
                    }
                }
            }
        }
        st.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let (c1, c2) = (1.0 - b1.powi(st.t as i32), 1.0 - b2.powi(st.t as i32));
        let lins: Vec<usize> = (0..n_lin).collect();
        let grads: Vec<Vec<f32>> = par_map(&lins, threads, |_, &l| {
            // Signed ranks: the sign of each difference is kept, only its size is ranked.
            let mut mine: Vec<usize> = (0..dirs.len()).filter(|&d| dirs[d] == l && diff[d] != 0.0).collect();
            mine.sort_by(|&x, &y| diff[x].abs().total_cmp(&diff[y].abs()).then(x.cmp(&y)));
            let n = mine.len().max(1) as f32;
            let mut grad = vec![0f32; dim];
            for (r, &d) in mine.iter().enumerate() {
                let wgt = (r as f32 + 1.0) / n * diff[d].signum() as f32 / (n * sigma);
                for (gv, x) in grad.iter_mut().zip(&eps[d]) {
                    *gv += wgt * x;
                }
            }
            grad
        });
        let mut gnorms = Vec::new();
        // A young average forgets faster, so that it is not stuck at the start.
        let ema = ema.min((st.t as f32 + 1.0) / (st.t as f32 + 10.0));
        for (lin, grad) in st.lin.iter_mut().zip(&grads) {
            let mut gn = 0f64;
            for j in 0..dim {
                let gl = -grad[j];
                gn += (grad[j] as f64).powi(2);
                lin.m[j] = b1 * lin.m[j] + (1.0 - b1) * gl;
                lin.v[j] = b2 * lin.v[j] + (1.0 - b2) * gl * gl;
                lin.theta[j] -= lr * (lin.m[j] / c1) / ((lin.v[j] / c2).sqrt() + 1e-8) + wd * lin.theta[j];
                lin.avg[j] = ema * lin.avg[j] + (1.0 - ema) * lin.theta[j];
            }
            gnorms.push(gn.sqrt());
        }
        st.generation += 1;
        let gen_now = st.generation;

        if bodies {
            match gen_now % window {
                0 => settle_trials(&run, &mut st.garages, gen_now, gen_now > select_from),
                // The first half of a trial only gets the brain used to the newcomers.
                x if x == window / 2 => st.garages.iter_mut().flatten().for_each(|s| (s.n, s.fit, s.fit2, s.win) = (0.0, 0.0, 0.0, 0.0)),
                _ => {}
            }
        }

        // Keep or revert, against opponents that never appear in training.
        if check_every > 0 && gen_now % check_every == 0 {
            let tc = Instant::now();
            let panel: Vec<Snap> = snaps.iter().filter(|s| held_out(s.generation) && s.generation * 2 >= gen_now).map(|s| Snap { lineage: s.lineage, generation: s.generation, w: s.w.clone(), kit: s.kit.clone() }).collect();
            if panel.iter().map(|s| s.lineage).collect::<std::collections::HashSet<_>>().len() >= 2 {
                let (na, nb): (Vec<_>, Vec<_>) = st.lin.iter().map(|l| (l.avg.clone(), l.kept.clone())).unzip();
                // The same bodies on both sides: this is about the brain.
                let same: Vec<Kit> = st.garages.iter().chain(&st.garages).map(|g| best(g).kit.clone()).collect();
                let r = versus(&na, &nb, bodies.then_some(&same), &panel, check_pairs, mix3(seed, gen_now as u64, 0xc4ec), threads);
                let mut parts = vec![];
                for (lin, x) in st.lin.iter_mut().zip(&r) {
                    let z = x[2].0 / x[2].1.sqrt().max(1e-9);
                    let verdict = if z > -1.5 { "keep" } else { "revert" };
                    parts.push(format!("{{\"since\":{},\"dwin\":{:.4},\"dmargin\":{:.3},\"dfit\":{:.2},\"z\":{z:.2},\"verdict\":\"{verdict}\"}}", lin.kept_at, x[0].0, x[1].0, x[2].0));
                    if z > -1.5 {
                        lin.kept = lin.avg.clone();
                        lin.kept_at = gen_now;
                    } else {
                        lin.theta = lin.kept.clone();
                        lin.avg = lin.kept.clone();
                        lin.m.fill(0.0);
                    }
                }
                let line = format!("{{\"gen\":{gen_now},\"secs\":{:.1},\"L\":[{}]}}", tc.elapsed().as_secs_f32(), parts.join(","));
                append(&run.join("check.jsonl"), &line);
                eprintln!("check {line}");
            }
        }

        for l in 0..n_lin {
            write_f32(&run.join(format!("theta/L{l}/latest.f32")), &st.lin[l].avg);
            let kit = bodies.then(|| best(&st.garages[l]).kit.clone());
            if let Some(k) = &kit {
                fs::write(run.join(format!("theta/L{l}/latest.kit")), kit_text(k)).unwrap_or_else(|e| die(e));
            }
            if gen_now % snap == 0 {
                if let Some(k) = &kit {
                    fs::write(run.join(format!("theta/L{l}/g{gen_now:06}.kit")), kit_text(k)).unwrap_or_else(|e| die(e));
                }
                write_f32(&run.join(format!("theta/L{l}/g{gen_now:06}.f32")), &st.lin[l].avg);
                snaps.push(Snap { lineage: l, generation: gen_now, w: st.lin[l].avg.clone(), kit });
            }
        }
        if gen_now % 5 == 0 || gen_now % snap == 0 {
            save_state(&state_path, &st);
        }
        let lines: Vec<String> = agg.iter().map(Agg::json).collect();
        let rms: Vec<String> = st.lin.iter().map(|l| format!("{:.3}", (l.theta.iter().map(|x| (x * x) as f64).sum::<f64>() / dim as f64).sqrt())).collect();
        let line = format!(
            "{{\"gen\":{gen_now},\"secs\":{:.2},\"matches\":{},\"helpers\":{keep:.3},\"rms\":[{}],\"gnorm\":[{}],\"L\":[{}]}}",
            t0.elapsed().as_secs_f32(),
            jobs.len(),
            rms.join(","),
            gnorms.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(","),
            lines.join(",")
        );
        append(&run.join("stats.jsonl"), &line);
        if gen_now % 10 == 0 || gen_now <= 3 {
            eprintln!("{line}");
        }

        if board_every > 0 && gen_now % board_every == 0 {
            board(&run, &st, &snaps, &fit, gen_now, threads);
        }
    }
    save_state(&state_path, &st);
}

/// End of a trial: each newcomer that scored better than the set it most resembles takes its
/// place; one that clearly beats the weakest set takes that one's; the rest are scrapped.
/// Before selection starts all newcomers are scrapped: they were only there to be driven.
fn settle_trials(run: &Path, garages: &mut [Vec<Set>], g: u32, select: bool) {
    for (l, sets) in garages.iter_mut().enumerate() {
        let (mut trials, mut home): (Vec<Set>, Vec<Set>) = std::mem::take(sets).into_iter().partition(|s| s.trial);
        let mean = home.iter().map(Set::score).sum::<f64>() / home.len() as f64;
        for s in &mut home {
            s.rep = if s.rep == 0.0 { s.score() - mean } else { 0.7 * s.rep + 0.3 * (s.score() - mean) };
        }
        trials.sort_by(|a, b| b.score().total_cmp(&a.score()));
        let mut taken = vec![false; home.len()];
        for mut t in trials.into_iter().filter(|t| select && t.n >= 50.0) {
            let near = (0..home.len()).min_by(|&a, &b| unlike(&t.kit, &home[a].kit).total_cmp(&unlike(&t.kit, &home[b].kit))).unwrap();
            let weak = (0..home.len()).min_by(|&a, &b| home[a].score().total_cmp(&home[b].score())).unwrap();
            let gap = |i: usize| (t.score() - home[i].score()) / (t.var() + home[i].var()).sqrt();
            let place = if gap(near) > 0.0 && !taken[near] { Some(near) } else if gap(weak) > 2.0 && !taken[weak] { Some(weak) } else { None };
            let line = |ev: &str, over: Option<&Set>| {
                let o = over.map_or(String::new(), |o| format!(",\"over\":{},\"over_score\":{:.2}", o.id, o.score()));
                format!("{{\"gen\":{g},\"L\":{l},\"ev\":\"{ev}\"{o},\"set\":{}}}", t.text())
            };
            let Some(i) = place else {
                if t.how == "steal" {
                    append(&run.join("bodies.jsonl"), &line("scrap", None));
                }
                continue;
            };
            append(&run.join("bodies.jsonl"), &line("join", Some(&home[i])));
            t.trial = false;
            t.rep = t.score() - mean;
            taken[i] = true;
            home[i] = t;
        }
        *sets = home;
    }
    let all: Vec<String> = garages.iter().map(|s| format!("[{}]", s.iter().map(Set::text).collect::<Vec<_>>().join(","))).collect();
    let tmp = run.join("garage.tmp");
    fs::write(&tmp, format!("{{\"gen\":{g},\"L\":[{}]}}", all.join(","))).unwrap_or_else(|e| die(e));
    fs::rename(&tmp, run.join("garage.json")).unwrap_or_else(|e| die(e));
    for s in garages.iter_mut().flatten() {
        (s.n, s.fit, s.fit2, s.win) = (0.0, 0.0, 0.0, 0.0);
    }
    eprintln!("bodies gen {g}: {}", garages.iter().map(|s| { let b = best(s); format!("#{} {} ({:+.1})", b.id, b.kit.iter().map(|g| g.genes.len().to_string()).collect::<Vec<_>>().join("/"), b.rep) }).collect::<Vec<_>>().join("   "));
}

/// Monitoring only (never used for selection): each lineage against two scripted
/// crews, in a round robin with the other lineages, and against itself 500 generations ago.
fn board(run: &Path, st: &State, snaps: &[Snap], fit: &Fit, gen_now: u32, threads: usize) {
    let tb = Instant::now();
    let n_lin = st.lin.len();
    let now: Vec<Vec<f32>> = st.lin.iter().map(|l| l.avg.clone()).collect();
    let no_cands: Vec<Vec<f32>> = Vec::new();
    let kits: Vec<Kit> = st.garages.iter().map(|g| best(g).kit.clone()).collect();
    let ws = Weights { cands: &no_cands, now: &now, snaps, kits: (!kits.is_empty()).then_some(&kits[..]) };
    // Each crew in its lineage's best bodies (snapshots bring their own).
    let wear = |crews: &[Crew; MAXC]| crews.map(|c| match c { Crew::Now(l) if !kits.is_empty() => l as i32, _ => -1 });
    let bseed = 0xb0a2d ^ gen_now as u64;
    let mut jobs: Vec<(Job, usize, usize)> = Vec::new(); // (job, lineage, slot); kind by section
    let mut kind: Vec<u8> = Vec::new();
    for l in 0..n_lin {
        // vs scripted crews: 36 matches, the lineage in each slot in turn.
        for m in 0..36 {
            let slot = m % CREWS;
            let mut crews = [Crew::Bot; MAXC];
            crews[slot] = Crew::Now(l);
            jobs.push((Job { arena: (splitmix(mix3(bseed, l as u64, m as u64)) & 0xffff_ffff) as u32, n: CREWS, kit: wear(&crews), crews }, l, slot));
            kind.push(0);
        }
        // With arms: vs the armless crews this run started from.
        if !kits.is_empty() {
            let old: Vec<usize> = (0..snaps.len()).filter(|&i| snaps[i].generation == 0 && snaps[i].lineage != l).collect();
            for m in 0..36 {
                let slot = m % CREWS;
                let mut crews = [Crew::Bot; MAXC];
                crews[slot] = Crew::Now(l);
                crews[(slot + 1) % CREWS] = Crew::Snap(old[(m / 3) % old.len()]);
                crews[(slot + 2) % CREWS] = Crew::Snap(old[(m / 3 + 1) % old.len()]);
                jobs.push((Job { arena: (splitmix(mix3(bseed ^ 0x57a7, l as u64, m as u64)) & 0xffff_ffff) as u32, n: CREWS, kit: wear(&crews), crews }, l, slot));
                kind.push(3);
            }
        }
        // vs its own past (500 generations back, or the oldest) and a scripted crew.
        let past = snaps.iter().filter(|s| s.lineage == l && s.generation + 500 <= gen_now).map(|s| s.generation).max().unwrap_or(0);
        if let Some(pi) = snaps.iter().position(|s| s.lineage == l && s.generation == past) {
            for m in 0..36 {
                let slot = m % CREWS;
                let mut crews = [Crew::Bot; MAXC];
                crews[slot] = Crew::Now(l);
                crews[(slot + 1 + (m / CREWS) % 2) % CREWS] = Crew::Snap(pi);
                jobs.push((Job { arena: (splitmix(mix3(bseed ^ 0x9a57, l as u64, m as u64)) & 0xffff_ffff) as u32, n: CREWS, kit: wear(&crews), crews }, l, slot));
                kind.push(1);
            }
        }
    }
    // Round robin: every 3-lineage combination, every rotation, 8 seeds.
    for a in 0..n_lin {
        for b in a + 1..n_lin {
            for c in b + 1..n_lin {
                for r in 0..CREWS {
                    for m in 0..8 {
                        let trio = [a, b, c];
                        let crews = [Crew::Now(trio[r % 3]), Crew::Now(trio[(r + 1) % 3]), Crew::Now(trio[(r + 2) % 3]), Crew::Bot];
                        let arena = (splitmix(mix3(bseed ^ 0x7277, (a * 64 + b * 8 + c) as u64, (r * 8 + m) as u64)) & 0xffff_ffff) as u32;
                        jobs.push((Job { arena, n: CREWS, kit: wear(&crews), crews }, usize::MAX, 0));
                        kind.push(2);
                    }
                }
            }
        }
    }
    let only: Vec<&Job> = jobs.iter().map(|(j, _, _)| j).collect();
    let outs: Vec<[Res; MAXC]> = par_map(&only, threads, |_, j| play(j, &ws, fit));
    let mut bots = vec![Agg::default(); n_lin];
    let mut bot_score = vec![0f64; n_lin];
    let mut past = vec![Agg::default(); n_lin];
    let mut rr = vec![Agg::default(); n_lin];
    let mut first = vec![Agg::default(); n_lin];
    for (idx, o) in outs.iter().enumerate() {
        let (job, l, slot) = &jobs[idx];
        match kind[idx] {
            0 => {
                bots[*l].add(&o[*slot]);
                bot_score[*l] += o[*slot].opp as f64;
            }
            1 => past[*l].add(&o[*slot]),
            3 => first[*l].add(&o[*slot]),
            _ => {
                for (k, c) in job.crews.iter().enumerate().take(job.n) {
                    if let Crew::Now(j) = *c {
                        rr[j].add(&o[k]);
                    }
                }
            }
        }
    }
    let per: Vec<String> = (0..n_lin)
        .map(|l| {
            format!(
                "{{\"vs_bots\":{},\"vs_past\":{},\"rr\":{}{}}}",
                bots[l].json(),
                past[l].json(),
                rr[l].json(),
                if first[l].n > 0.0 { format!(",\"vs_start\":{}", first[l].json()) } else { String::new() }
            )
        })
        .collect();
    let line = format!("{{\"gen\":{gen_now},\"matches\":{},\"secs\":{:.1},\"L\":[{}]}}", jobs.len(), tb.elapsed().as_secs_f32(), per.join(","));
    append(&run.join("board.jsonl"), &line);
    eprintln!(
        "board gen {gen_now}: vs bots win {} · rr win {}{}",
        bots.iter().map(|b| format!("{:.2}", b.wins / b.n.max(1.0))).collect::<Vec<_>>().join("/"),
        rr.iter().map(|b| format!("{:.2}", b.wins / b.n.max(1.0))).collect::<Vec<_>>().join("/"),
        if kits.is_empty() { String::new() } else { format!(" · vs armless start {}", first.iter().map(|b| format!("{:.2}", b.wins / b.n.max(1.0))).collect::<Vec<_>>().join("/")) }
    );
}
