//! CREWS: co-evolve HEIST crew brains (season 3).
//!
//! Several lineages ("houses") evolve side by side, each one shared brain that
//! drives all three cars of its crew (each car with its own memory, senses and
//! seat number). Every generation each lineage samples antithetic perturbations
//! of its brain; the + and - variant of a pair play the *same* match (same arena
//! seed, same seat, same opponents), so their difference is the signal. Centred
//! ranks of those differences give an ES gradient; Adam takes the step.
//!
//! Opponent crews: the other lineages as they are now (co-evolution), past
//! snapshots of every lineage (a league, so nothing is forgotten), and the
//! scripted crew bot. Fitness rewards loot banked at the end, minus the rivals'
//! loot, plus how long loot stayed banked, plus a win bonus, plus two ramps out of
//! randomness: metres of loot the crew itself pushed toward its own vault, and
//! (small) how close loose loot sits to that vault at the end.
//! Nothing rewards any particular tactic: raids, guards, plugs, co-pushing the
//! Core and what the roof lights mean are left to the crews.
//!
//!   crews train --run DIR [--lineages 4] [--pairs 40] [--rounds 2] [--sigma 0.03]
//!               [--lr 0.01] [--wd 0.0005] [--close 2] [--push 0.3] [--win-bonus 15]
//!               [--snap 50] [--board 50] [--gens 0 (forever)] [--threads N] [--seed 1]
//!               [--four 0.25 (share of matches with a fourth crew)]
//!       Resumes from DIR/state.bin when present. Writes:
//!         stats.jsonl   per generation: per-lineage fitness, scores and behaviour counts
//!         board.jsonl   periodic: each lineage vs scripted crews, round robin, vs its past self
//!         theta/L<k>/latest.f32, theta/L<k>/gNNNNNN.f32

use bump_sim::brain::gauss;
use bump_sim::evo::{mix3, splitmix};
use bump_sim::hattn::{self, N_PARAMS};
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

fn noise(seed: u64, g: u32, l: usize, p: usize) -> Vec<f32> {
    let mut rng = Rng::new(mix3(seed, (g as u64) << 8 | l as u64, p as u64), 0xc4e);
    (0..N_PARAMS).map(|_| gauss(&mut rng)).collect()
}

/// Who drives a crew slot.
#[derive(Clone, Copy, Debug)]
enum Crew {
    /// Candidate `c` (2p: +, 2p+1: -) of lineage `l`.
    Cand(usize, usize),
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
    st: CrewStats,
}

struct Weights<'a> {
    cands: &'a [Vec<Vec<f32>>],
    now: &'a [Vec<f32>],
    snaps: &'a [Snap],
}

struct Snap {
    lineage: usize,
    generation: u32,
    w: Vec<f32>,
}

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
            Crew::Cand(l, i) => Some(&ws.cands[l][i]),
            Crew::Now(l) => Some(&ws.now[l]),
            Crew::Snap(s) => Some(&ws.snaps[s].w),
            Crew::Bot => None,
        };
        if let Some(wt) = wt {
            for s in 0..PER {
                w.set_heist(k * PER + s, wt.clone());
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
        let f = 10.0 * own - 5.0 * opp + 4.0 * st.banked / TIME + fit.close * h.closeness(k) + fit.push * st.push + if win { fit.win_bonus } else { 0.0 };
        let jackpot = h.loot.iter().any(|l| l.jackpot && l.vault == k as i8);
        out[k] = Res { fit: f, own, opp, win, jackpot, map: h.map, st };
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
}

struct State {
    generation: u32,
    t: u32,
    lin: Vec<Lineage>,
}

fn save_state(path: &Path, s: &State) {
    let tmp = path.with_extension("tmp");
    let mut f = BufWriter::new(File::create(&tmp).unwrap());
    f.write_all(b"CREW").unwrap();
    for x in [s.generation, s.t, s.lin.len() as u32, N_PARAMS as u32] {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
    for l in &s.lin {
        for v in [&l.theta, &l.m, &l.v] {
            for x in v.iter() {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
        }
    }
    f.flush().unwrap();
    drop(f);
    fs::rename(&tmp, path).unwrap();
}

fn load_state(path: &Path) -> Option<State> {
    let mut b = Vec::new();
    File::open(path).ok()?.read_to_end(&mut b).ok()?;
    if &b[..4] != b"CREW" {
        die("state.bin: bad magic");
    }
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let nl = u(12) as usize;
    if u(16) as usize != N_PARAMS {
        die("state.bin: brain size changed");
    }
    let vecf = |k: usize| -> Vec<f32> {
        let o = 20 + k * N_PARAMS * 4;
        b[o..o + N_PARAMS * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let lin = (0..nl).map(|l| Lineage { theta: vecf(3 * l), m: vecf(3 * l + 1), v: vecf(3 * l + 2) }).collect();
    Some(State { generation: u(4), t: u(8), lin })
}

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i as u32 + 1) as usize);
    }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    if v.first().map(String::as_str) != Some("train") {
        die("usage: crews train --run DIR [...] (see source header)");
    }
    let mut a: HashMap<String, String> = HashMap::new();
    let mut i = 1;
    while i < v.len() {
        a.insert(v[i].trim_start_matches("--").to_string(), v.get(i + 1).cloned().unwrap_or_default());
        i += 2;
    }
    let get = |k: &str| a.get(k).cloned();
    let num = |k: &str, d: f64| get(k).map(|s| s.parse::<f64>().unwrap_or_else(|_| die(format!("--{k} {s}")))).unwrap_or(d);
    let run = PathBuf::from(get("run").unwrap_or_else(|| die("--run required")));
    let n_lin = num("lineages", 4.0) as usize;
    let pairs = num("pairs", 40.0) as usize;
    let rounds = num("rounds", 2.0) as usize;
    let sigma = num("sigma", 0.03) as f32;
    let lr = num("lr", 0.01) as f32;
    let wd = num("wd", 0.0005) as f32;
    let fit = Fit { close: num("close", 2.0) as f32, push: num("push", 0.3) as f32, win_bonus: num("win-bonus", 15.0) as f32 };
    let snap = num("snap", 50.0) as u32;
    let board_every = num("board", 50.0) as u32;
    let max_gens = num("gens", 0.0) as u32;
    let seed = num("seed", 1.0) as u64;
    let four = num("four", 0.25) as f32;
    let threads = num("threads", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) as f64) as usize;
    assert!(n_lin >= 3, "need at least 3 lineages (a match has 3 crews)");

    for l in 0..n_lin {
        fs::create_dir_all(run.join(format!("theta/L{l}"))).unwrap_or_else(|e| die(e));
    }
    let state_path = run.join("state.bin");
    let mut st = match load_state(&state_path) {
        Some(s) => {
            eprintln!("resuming at generation {}", s.generation);
            if s.lin.len() != n_lin {
                die("--lineages differs from the saved run");
            }
            s
        }
        None => {
            let lin: Vec<Lineage> = (0..n_lin)
                .map(|l| {
                    let theta = hattn::random_weights(splitmix(seed ^ (0x11 + l as u64 * 0x9e37)));
                    write_f32(&run.join(format!("theta/L{l}/g000000.f32")), &theta);
                    Lineage { theta, m: vec![0.0; N_PARAMS], v: vec![0.0; N_PARAMS] }
                })
                .collect();
            fs::write(run.join("config.txt"), format!("{a:?}\nN_PARAMS={N_PARAMS}\n")).unwrap();
            State { generation: 0, t: 0, lin }
        }
    };

    // League pool: every snapshot so far, of every lineage.
    let mut snaps: Vec<Snap> = Vec::new();
    for l in 0..n_lin {
        let dir = run.join(format!("theta/L{l}"));
        let mut files: Vec<PathBuf> = fs::read_dir(&dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).collect();
        files.retain(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('g') && n.ends_with(".f32")));
        files.sort();
        for p in files {
            let g: u32 = p.file_stem().unwrap().to_str().unwrap()[1..].parse().unwrap_or(0);
            snaps.push(Snap { lineage: l, generation: g, w: read_f32(&p) });
        }
    }
    eprintln!(
        "{n_lin} lineages, {pairs} pairs x {rounds} rounds ({} matches per generation), {} snapshots, {N_PARAMS} weights, {threads} threads",
        n_lin * pairs * 2 * rounds,
        snaps.len()
    );

    loop {
        if max_gens > 0 && st.generation >= max_gens {
            break;
        }
        let t0 = Instant::now();
        let g = st.generation;

        // Candidates per lineage: theta +- sigma * eps.
        let lp: Vec<(usize, usize)> = (0..n_lin).flat_map(|l| (0..pairs).map(move |p| (l, p))).collect();
        let eps_flat: Vec<Vec<f32>> = par_map(&lp, threads, |_, &(l, p)| noise(seed, g, l, p));
        let mut cands: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(2 * pairs); n_lin];
        for (idx, &(l, _)) in lp.iter().enumerate() {
            let e = &eps_flat[idx];
            let th = &st.lin[l].theta;
            cands[l].push(th.iter().zip(e).map(|(t, x)| t + sigma * x).collect());
            cands[l].push(th.iter().zip(e).map(|(t, x)| t - sigma * x).collect());
        }
        let now: Vec<Vec<f32>> = st.lin.iter().map(|l| l.theta.clone()).collect();

        // Matches: for each (lineage, pair, round) one setup, played by + and by -.
        let mut rng = Rng::new(mix3(seed, g as u64, 0x5ea7), 3);
        let recent = snaps.len().saturating_sub(4 * n_lin);
        let mut jobs: Vec<Job> = Vec::new();
        let mut meta: Vec<(usize, usize, usize)> = Vec::new(); // (lineage, cand, slot)
        for &(l, p) in &lp {
            for _ in 0..rounds {
                let arena = (splitmix(mix3(seed, g as u64, jobs.len() as u64)) & 0xffff_ffff) as u32;
                let nc = if rng.f32() < four { MAXC } else { CREWS };
                let slot = rng.below(nc as u32) as usize;
                let mut opp = [Crew::Bot; MAXC];
                let mut others: Vec<usize> = (0..n_lin).filter(|&j| j != l).collect();
                shuffle(&mut others, &mut rng);
                let mut used_now = 0;
                for (k, o) in opp.iter_mut().enumerate().take(nc) {
                    if k == slot {
                        continue;
                    }
                    let r = rng.f32();
                    *o = if r < 0.45 {
                        let j = others[used_now % others.len()];
                        used_now += 1;
                        Crew::Now(j)
                    } else if r < 0.8 && !snaps.is_empty() {
                        let n = snaps.len() as u32;
                        Crew::Snap(if rng.f32() < 0.5 { recent + rng.below(n - recent as u32) as usize } else { rng.below(n) as usize })
                    } else {
                        Crew::Bot
                    };
                }
                for sign in 0..2 {
                    let mut crews = opp;
                    crews[slot] = Crew::Cand(l, 2 * p + sign);
                    jobs.push(Job { arena, n: nc, crews });
                    meta.push((l, 2 * p + sign, slot));
                }
            }
        }
        let ws = Weights { cands: &cands, now: &now, snaps: &snaps };
        let outs: Vec<[Res; MAXC]> = par_map(&jobs, threads, |_, j| play(j, &ws, &fit));

        // Per lineage: mean fitness per candidate, ranks of the pair differences, gradient, Adam.
        let mut cfit = vec![vec![0f64; 2 * pairs]; n_lin];
        let mut agg = vec![Agg::default(); n_lin];
        for (o, &(l, c, slot)) in outs.iter().zip(&meta) {
            cfit[l][c] += o[slot].fit as f64 / rounds as f64;
            agg[l].add(&o[slot]);
        }
        let mut gnorms = Vec::new();
        st.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let (c1, c2) = (1.0 - b1.powi(st.t as i32), 1.0 - b2.powi(st.t as i32));
        for l in 0..n_lin {
            let diff: Vec<f64> = (0..pairs).map(|p| cfit[l][2 * p] - cfit[l][2 * p + 1]).collect();
            let mut order: Vec<usize> = (0..pairs).collect();
            order.sort_by(|&x, &y| diff[x].total_cmp(&diff[y]).then(x.cmp(&y)));
            let mut util = vec![0f32; pairs];
            for (r, &p) in order.iter().enumerate() {
                util[p] = r as f32 / (pairs - 1).max(1) as f32 - 0.5;
            }
            // Pairs that tied (both variants played identically) carry no signal.
            for p in 0..pairs {
                if diff[p] == 0.0 {
                    util[p] = 0.0;
                }
            }
            let mut grad = vec![0f32; N_PARAMS];
            for p in 0..pairs {
                let e = &eps_flat[l * pairs + p];
                let wgt = util[p] / (pairs as f32 * sigma);
                if wgt != 0.0 {
                    for (gv, x) in grad.iter_mut().zip(e) {
                        *gv += wgt * x;
                    }
                }
            }
            let lin = &mut st.lin[l];
            let mut gn = 0f64;
            for j in 0..N_PARAMS {
                let gl = -grad[j] + wd * lin.theta[j];
                gn += (grad[j] as f64).powi(2);
                lin.m[j] = b1 * lin.m[j] + (1.0 - b1) * gl;
                lin.v[j] = b2 * lin.v[j] + (1.0 - b2) * gl * gl;
                lin.theta[j] -= lr * (lin.m[j] / c1) / ((lin.v[j] / c2).sqrt() + 1e-8);
            }
            gnorms.push(gn.sqrt());
        }
        st.generation += 1;
        let gen_now = st.generation;

        for l in 0..n_lin {
            write_f32(&run.join(format!("theta/L{l}/latest.f32")), &st.lin[l].theta);
            if gen_now % snap == 0 {
                write_f32(&run.join(format!("theta/L{l}/g{gen_now:06}.f32")), &st.lin[l].theta);
                snaps.push(Snap { lineage: l, generation: gen_now, w: st.lin[l].theta.clone() });
            }
        }
        if gen_now % 5 == 0 || gen_now % snap == 0 {
            save_state(&state_path, &st);
        }
        let lines: Vec<String> = agg.iter().map(Agg::json).collect();
        let line = format!(
            "{{\"gen\":{gen_now},\"secs\":{:.2},\"matches\":{},\"gnorm\":[{}],\"L\":[{}]}}",
            t0.elapsed().as_secs_f32(),
            jobs.len(),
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

/// Monitoring only (never used for selection): each lineage against two scripted
/// crews, in a round robin with the other lineages, and against itself 500 generations ago.
fn board(run: &Path, st: &State, snaps: &[Snap], fit: &Fit, gen_now: u32, threads: usize) {
    let tb = Instant::now();
    let n_lin = st.lin.len();
    let now: Vec<Vec<f32>> = st.lin.iter().map(|l| l.theta.clone()).collect();
    let no_cands: Vec<Vec<Vec<f32>>> = Vec::new();
    let ws = Weights { cands: &no_cands, now: &now, snaps };
    let bseed = 0xb0a2d ^ gen_now as u64;
    let mut jobs: Vec<(Job, usize, usize)> = Vec::new(); // (job, lineage, slot); kind by section
    let mut kind: Vec<u8> = Vec::new();
    for l in 0..n_lin {
        // vs scripted crews: 36 matches, the lineage in each slot in turn.
        for m in 0..36 {
            let slot = m % CREWS;
            let mut crews = [Crew::Bot; MAXC];
            crews[slot] = Crew::Now(l);
            jobs.push((Job { arena: (splitmix(mix3(bseed, l as u64, m as u64)) & 0xffff_ffff) as u32, n: CREWS, crews }, l, slot));
            kind.push(0);
        }
        // vs its own past (500 generations back, or the oldest) and a scripted crew.
        let past = snaps.iter().filter(|s| s.lineage == l && s.generation + 500 <= gen_now).map(|s| s.generation).max().unwrap_or(0);
        if let Some(pi) = snaps.iter().position(|s| s.lineage == l && s.generation == past) {
            for m in 0..36 {
                let slot = m % CREWS;
                let mut crews = [Crew::Bot; MAXC];
                crews[slot] = Crew::Now(l);
                crews[(slot + 1 + (m / CREWS) % 2) % CREWS] = Crew::Snap(pi);
                jobs.push((Job { arena: (splitmix(mix3(bseed ^ 0x9a57, l as u64, m as u64)) & 0xffff_ffff) as u32, n: CREWS, crews }, l, slot));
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
                        jobs.push((Job { arena, n: CREWS, crews }, usize::MAX, 0));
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
    for (idx, o) in outs.iter().enumerate() {
        let (job, l, slot) = &jobs[idx];
        match kind[idx] {
            0 => {
                bots[*l].add(&o[*slot]);
                bot_score[*l] += o[*slot].opp as f64;
            }
            1 => past[*l].add(&o[*slot]),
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
                "{{\"vs_bots\":{},\"vs_past\":{},\"rr\":{}}}",
                bots[l].json(),
                past[l].json(),
                rr[l].json()
            )
        })
        .collect();
    let line = format!("{{\"gen\":{gen_now},\"matches\":{},\"secs\":{:.1},\"L\":[{}]}}", jobs.len(), tb.elapsed().as_secs_f32(), per.join(","));
    append(&run.join("board.jsonl"), &line);
    eprintln!(
        "board gen {gen_now}: vs bots win {} · rr win {}",
        bots.iter().map(|b| format!("{:.2}", b.wins / b.n.max(1.0))).collect::<Vec<_>>().join("/"),
        rr.iter().map(|b| format!("{:.2}", b.wins / b.n.max(1.0))).collect::<Vec<_>>().join("/")
    );
}
