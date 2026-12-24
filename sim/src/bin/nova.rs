//! NOVA: evolve the attention + GRU brain from its imitation start (OpenAI-style ES
//! with antithetic pairs, centred ranks and Adam) inside a league of opponents:
//! frozen MLP champions, its own past snapshots (self-play) and the scripted bots.
//!
//!   nova train --run DIR --init W.f32 --league DIR --champs-run DIR
//!              [--pairs 128] [--k 6] [--cands 4] [--sigma 0.015] [--lr 0.003] [--wd 0.001]
//!              [--win-bonus 15] [--snap 25] [--board 50] [--board-matches 3000]
//!              [--gens 0 (forever)] [--threads N] [--seed 1]
//!       Resumes from DIR/state.bin when present. Writes:
//!         stats.jsonl   one line per generation
//!         board.jsonl   periodic league board: NOVA vs the anchor and held-out panels
//!         theta/latest.f32, theta/gNNNNNN.f32 (snapshots double as self-play opponents)
//!
//! The held-out panel is only ever used by the board (monitoring), never for selection.
//! Each match seats `cands` candidates (antithetic pairs share a match, so arena and
//! opponents cancel out of their difference) and 12 - cands opponents.

use bump_sim::attn::N_PARAMS;
use bump_sim::brain::gauss;
use bump_sim::evo::{Archive, finish, mix3, splitmix};
use bump_sim::league::{self, Entrant, Policy, champions};
use bump_sim::rng::Rng;
use bump_sim::world::{ARENA_REV, Brain, World};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const CARS: usize = 12;

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("nova: {msg}");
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

#[derive(Clone, Copy)]
enum Opp {
    Champ(usize),
    Selfie(usize),
    Bot(Brain),
}

struct Job {
    arena: u32,
    /// seat -> candidate index (usize::MAX for opponents)
    cand: [usize; CARS],
    opp: [Option<Opp>; CARS],
}

struct Out {
    /// (candidate, fitness, place)
    cands: Vec<(usize, f32, u32)>,
    /// winner kind: 0 candidate, 1 champion, 2 self, 3 bot, 4 none
    win_kind: u8,
    secs: f32,
}

fn play_job(job: &Job, cands: &[Vec<f32>], champs: &[Vec<f32>], selves: &[Vec<f32>], win_bonus: f32) -> Out {
    let mut w = World::new(job.arena as u64, CARS, false, ARENA_REV);
    w.render_enabled = false;
    for s in 0..CARS {
        if job.cand[s] != usize::MAX {
            w.set_attn(s, cands[job.cand[s]].clone());
        } else {
            match job.opp[s].unwrap() {
                Opp::Champ(i) => w.set_net(s, champs[i].clone()),
                Opp::Selfie(i) => w.set_attn(s, selves[i].clone()),
                Opp::Bot(b) => w.cars[s].brain = b,
            }
        }
    }
    while !w.round_over {
        w.step();
    }
    let r = finish(&w);
    let mut out = Out { cands: Vec::new(), win_kind: 4, secs: w.tick as f32 / 60.0 };
    for (s, c) in r.cars.iter().enumerate() {
        let win = c.place == 1;
        if job.cand[s] != usize::MAX {
            out.cands.push((job.cand[s], c.fitness + if win { win_bonus } else { 0.0 }, c.place));
            if win {
                out.win_kind = 0;
            }
        } else if win {
            out.win_kind = match job.opp[s].unwrap() {
                Opp::Champ(_) => 1,
                Opp::Selfie(_) => 2,
                Opp::Bot(_) => 3,
            };
        }
    }
    out
}

fn par_map<T: Send, R: Send>(items: &[T], threads: usize, f: impl Fn(usize, &T) -> R + Sync) -> Vec<R>
where
    T: Sync,
{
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

/// Perturbation for pair `p` of generation `g`.
fn noise(seed: u64, g: u32, p: usize) -> Vec<f32> {
    let mut rng = Rng::new(mix3(seed, g as u64, p as u64), 0x0e5);
    (0..N_PARAMS).map(|_| gauss(&mut rng)).collect()
}

struct State {
    generation: u32,
    theta: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    t: u32,
}

fn save_state(path: &Path, s: &State) {
    let tmp = path.with_extension("tmp");
    let mut f = BufWriter::new(File::create(&tmp).unwrap());
    f.write_all(b"NOVA").unwrap();
    for x in [s.generation, s.t, N_PARAMS as u32] {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
    for v in [&s.theta, &s.m, &s.v] {
        for x in v.iter() {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
    drop(f);
    fs::rename(&tmp, path).unwrap();
}

fn load_state(path: &Path) -> Option<State> {
    let mut b = Vec::new();
    File::open(path).ok()?.read_to_end(&mut b).ok()?;
    if &b[..4] != b"NOVA" {
        die("state.bin: bad magic");
    }
    let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    if u(12) as usize != N_PARAMS {
        die("state.bin: brain size changed");
    }
    let f = |k: usize| -> Vec<f32> {
        let o = 16 + k * N_PARAMS * 4;
        b[o..o + N_PARAMS * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    Some(State { generation: u(4), t: u(8), theta: f(0), m: f(1), v: f(2) })
}

fn heldout_ids(league: &Path) -> HashSet<u64> {
    let tsv = fs::read_to_string(league.join("panels.tsv")).unwrap_or_else(|e| die(e));
    tsv.lines()
        .filter(|l| l.starts_with("heldout\t"))
        .filter_map(|l| l.split('\t').nth(4)?.split('/').find_map(|p| p.strip_prefix("id")).and_then(|h| u64::from_str_radix(h, 16).ok()))
        .collect()
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    if v.first().map(String::as_str) != Some("train") {
        die("usage: nova train --run DIR --init W.f32 --league DIR --champs-run DIR [...] (see source header)");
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
    let league_dir = PathBuf::from(get("league").unwrap_or_else(|| die("--league required")));
    let champs_run = PathBuf::from(get("champs-run").unwrap_or_else(|| die("--champs-run required")));
    let pairs = num("pairs", 128.0) as usize;
    let k = num("k", 6.0) as usize;
    let n_cand = num("cands", 4.0) as usize;
    let sigma = num("sigma", 0.015) as f32;
    let lr = num("lr", 0.003) as f32;
    let wd = num("wd", 0.001) as f32;
    let win_bonus = num("win-bonus", 15.0) as f32;
    let snap = num("snap", 25.0) as u32;
    let board_every = num("board", 50.0) as u32;
    let board_matches = num("board-matches", 3000.0) as usize;
    let max_gens = num("gens", 0.0) as u32;
    let seed = num("seed", 1.0) as u64;
    let threads = num("threads", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) as f64) as usize;
    assert!(n_cand % 2 == 0 && n_cand < CARS && (2 * pairs) % n_cand == 0, "cands must be even and divide 2*pairs");

    fs::create_dir_all(run.join("theta")).unwrap_or_else(|e| die(e));
    let state_path = run.join("state.bin");
    let mut st = match load_state(&state_path) {
        Some(s) => {
            eprintln!("resuming at generation {}", s.generation);
            s
        }
        None => {
            let init = read_f32(Path::new(&get("init").unwrap_or_else(|| die("--init required for a new run"))));
            if init.len() != N_PARAMS {
                die(format!("init has {} weights, expected {N_PARAMS}", init.len()));
            }
            write_f32(&run.join("theta/g000000.f32"), &init);
            fs::write(run.join("config.txt"), format!("{a:?}\n")).unwrap();
            State { generation: 0, theta: init, m: vec![0.0; N_PARAMS], v: vec![0.0; N_PARAMS], t: 0 }
        }
    };

    // Opponents: MLP champions from the old run (never the held-out ones), own snapshots, bots.
    let held = heldout_ids(&league_dir);
    let mut ar = Archive::open(&champs_run).unwrap_or_else(|e| die(e));
    let mut seen = HashSet::new();
    let mut champs: Vec<Vec<f32>> = Vec::new();
    for g in (12000..=21000).step_by(500) {
        for c in champions(&mut ar, g, 3).unwrap_or_else(|e| die(e)) {
            if !held.contains(&c.id) && seen.insert(c.id) {
                champs.push(c.w);
            }
        }
    }
    let bots = [Brain::Rammer, Brain::Hunter, Brain::Flanker, Brain::Counter, Brain::Wanderer];
    // Board entrants: the frozen panels plus the bc start and the current theta (appended per board).
    let panels: Vec<Entrant> = league::load(&league_dir, &["anchor", "heldout"]).unwrap_or_else(|e| die(e));
    let init_w = read_f32(&run.join("theta/g000000.f32"));
    eprintln!(
        "{} champion opponents, {} panel entrants, {pairs} pairs x {k} matches ({} per generation), {threads} threads",
        champs.len(),
        panels.len(),
        2 * pairs * k / n_cand
    );

    // Self-play pool: every snapshot so far (the latest few twice as likely).
    let mut snaps: Vec<PathBuf> = fs::read_dir(run.join("theta"))
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('g') && n.ends_with(".f32")))
        .collect();
    snaps.sort();
    let mut selves: Vec<Vec<f32>> = snaps.iter().map(|p| read_f32(p)).collect();

    loop {
        if max_gens > 0 && st.generation >= max_gens {
            break;
        }
        let t0 = Instant::now();
        let g = st.generation;

        let recent = selves.len().saturating_sub(8);

        // Candidates: theta +- sigma * eps_p.
        let pidx: Vec<usize> = (0..pairs).collect();
        let eps: Vec<Vec<f32>> = par_map(&pidx, threads, |_, &p| noise(seed, g, p));
        let mut cands: Vec<Vec<f32>> = Vec::with_capacity(2 * pairs);
        for e in &eps {
            cands.push(st.theta.iter().zip(e).map(|(t, x)| t + sigma * x).collect());
            cands.push(st.theta.iter().zip(e).map(|(t, x)| t - sigma * x).collect());
        }

        // Matches: each round shuffles the pairs into groups of cands/2.
        let mut rng = Rng::new(mix3(seed, g as u64, 0x5ea7), 3);
        let mut jobs = Vec::new();
        for _ in 0..k {
            let mut order: Vec<usize> = (0..pairs).collect();
            for i in (1..pairs).rev() {
                order.swap(i, rng.below(i as u32 + 1) as usize);
            }
            for grp in order.chunks(n_cand / 2) {
                let mut seats: Vec<usize> = (0..CARS).collect();
                for i in (1..CARS).rev() {
                    seats.swap(i, rng.below(i as u32 + 1) as usize);
                }
                let mut job = Job { arena: (splitmix(mix3(seed, g as u64, jobs.len() as u64)) & 0xffff_ffff) as u32, cand: [usize::MAX; CARS], opp: [None; CARS] };
                for (j, &p) in grp.iter().enumerate() {
                    job.cand[seats[2 * j]] = 2 * p;
                    job.cand[seats[2 * j + 1]] = 2 * p + 1;
                }
                for &s in &seats[n_cand..] {
                    let r = rng.f32();
                    job.opp[s] = Some(if r < 0.55 {
                        Opp::Champ(rng.below(champs.len() as u32) as usize)
                    } else if r < 0.85 {
                        let n = selves.len() as u32;
                        Opp::Selfie(if rng.f32() < 0.5 { recent + rng.below(n - recent as u32) as usize } else { rng.below(n) as usize })
                    } else {
                        Opp::Bot(bots[rng.below(bots.len() as u32) as usize])
                    });
                }
                jobs.push(job);
            }
        }
        let outs: Vec<Out> = par_map(&jobs, threads, |_, j| play_job(j, &cands, &champs, &selves, win_bonus));

        // Fitness per candidate, centred ranks, ES gradient, Adam step.
        let mut fit = vec![0f64; 2 * pairs];
        let mut cnt = vec![0u32; 2 * pairs];
        let (mut wins, mut place_sum, mut seats_n) = (0u32, 0u64, 0u32);
        let mut win_kind = [0u32; 5];
        let mut secs = 0f32;
        for o in &outs {
            for &(c, f, p) in &o.cands {
                fit[c] += f as f64;
                cnt[c] += 1;
                place_sum += p as u64;
                seats_n += 1;
                if p == 1 {
                    wins += 1;
                }
            }
            win_kind[o.win_kind as usize] += 1;
            secs += o.secs;
        }
        for c in 0..2 * pairs {
            fit[c] /= cnt[c].max(1) as f64;
        }
        let mut order: Vec<usize> = (0..2 * pairs).collect();
        order.sort_by(|&x, &y| fit[x].total_cmp(&fit[y]).then(x.cmp(&y)));
        let mut util = vec![0f32; 2 * pairs];
        let nn = (2 * pairs - 1) as f32;
        for (r, &c) in order.iter().enumerate() {
            util[c] = r as f32 / nn - 0.5;
        }
        let mut grad = vec![0f32; N_PARAMS];
        for (p, e) in eps.iter().enumerate() {
            let wgt = (util[2 * p] - util[2 * p + 1]) / (2.0 * pairs as f32 * sigma);
            for (gv, x) in grad.iter_mut().zip(e) {
                *gv += wgt * x;
            }
        }
        // Adam on the loss -F + wd/2 |theta|^2.
        st.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let (c1, c2) = (1.0 - b1.powi(st.t as i32), 1.0 - b2.powi(st.t as i32));
        let mut gnorm = 0f64;
        for j in 0..N_PARAMS {
            let gl = -grad[j] + wd * st.theta[j];
            gnorm += (grad[j] as f64).powi(2);
            st.m[j] = b1 * st.m[j] + (1.0 - b1) * gl;
            st.v[j] = b2 * st.v[j] + (1.0 - b2) * gl * gl;
            st.theta[j] -= lr * (st.m[j] / c1) / ((st.v[j] / c2).sqrt() + 1e-8);
        }
        st.generation += 1;
        let tnorm: f64 = st.theta.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let mean_fit = fit.iter().sum::<f64>() / fit.len() as f64;

        write_f32(&run.join("theta/latest.f32"), &st.theta);
        if st.generation % snap == 0 {
            write_f32(&run.join(format!("theta/g{:06}.f32", st.generation)), &st.theta);
            selves.push(st.theta.clone());
        }
        if st.generation % 5 == 0 || st.generation % snap == 0 {
            save_state(&state_path, &st);
        }
        let n_m = outs.len() as f32;
        let line = format!(
            "{{\"gen\":{},\"secs\":{:.2},\"matches\":{},\"fit\":{:.2},\"win\":{:.4},\"place\":{:.3},\"won_by\":{{\"nova\":{:.3},\"champ\":{:.3},\"self\":{:.3},\"bot\":{:.3}}},\"match_len\":{:.1},\"gnorm\":{:.4},\"theta\":{:.2},\"selves\":{}}}",
            st.generation,
            t0.elapsed().as_secs_f32(),
            outs.len(),
            mean_fit,
            wins as f32 / seats_n as f32,
            place_sum as f32 / seats_n as f32,
            win_kind[0] as f32 / n_m,
            win_kind[1] as f32 / n_m,
            win_kind[2] as f32 / n_m,
            win_kind[3] as f32 / n_m,
            secs / n_m,
            gnorm.sqrt(),
            tnorm,
            selves.len()
        );
        append(&run.join("stats.jsonl"), &line);
        if st.generation % 10 == 0 || st.generation <= 3 {
            eprintln!("{line}");
        }

        // League board: NOVA (now) and NOVA (imitation start) against the frozen panels.
        if board_every > 0 && st.generation % board_every == 0 {
            let tb = Instant::now();
            let mut es = panels.clone();
            es.push(Entrant { panel: "new".into(), name: "NOVA-g0".into(), group: "nova0".into(), source: "theta/g000000.f32".into(), policy: Policy::Attn(init_w.clone()) });
            es.push(Entrant { panel: "new".into(), name: format!("NOVA-g{}", st.generation), group: "nova".into(), source: "theta/latest.f32".into(), policy: Policy::Attn(st.theta.clone()) });
            let bseed = 0xb0a2d ^ st.generation as u64;
            let games = league::play_many(&es, board_matches, bseed, ARENA_REV, CARS, threads);
            let b = league::board(&es, &games, 0, bseed);
            let idx = |grp: &str| -> Vec<usize> { (0..es.len()).filter(|&i| es[i].group == grp).collect() };
            let now = es.len() - 1;
            let mean = |ix: &[usize]| ix.iter().map(|&i| b.win[i]).sum::<f64>() / ix.len().max(1) as f64;
            let (vs_held, n_held) = league::group_wins(&b, &[now], &idx("heldout"));
            let (vs_g21, _) = league::group_wins(&b, &[now], &idx("g21000"));
            let (vs_start, _) = league::group_wins(&b, &[now], &[now - 1]);
            let d = &b.desc[now];
            let line = format!(
                "{{\"gen\":{},\"matches\":{board_matches},\"win\":{:.0},\"win_g0\":{:.0},\"heldout\":{:.0},\"g21000\":{:.0},\"bots\":{:.0},\"wins_vs_heldout\":{:.4},\"n_heldout\":{n_held},\"wins_vs_g21000\":{:.4},\"wins_vs_g0\":{:.4},\"desc\":{},\"secs\":{:.1}}}",
                st.generation,
                b.win[now],
                b.win[now - 1],
                mean(&idx("heldout")),
                mean(&idx("g21000")),
                mean(&idx("bots")),
                vs_held,
                vs_g21,
                vs_start,
                {
                    let m = d.matches.max(1.0);
                    format!(
                        "{{\"place\":{:.2},\"wins\":{:.3},\"kos\":{:.2},\"dealt\":{:.0},\"rear\":{:.2},\"third\":{:.2},\"shots\":{:.2},\"stun_acc\":{:.2},\"hidden\":{:.3}}}",
                        d.place / m,
                        d.wins / m,
                        d.kos / m,
                        d.dealt / m,
                        d.rear / d.hits.max(1.0),
                        d.third / d.hits.max(1.0),
                        d.shots / m,
                        d.stuns / d.shots.max(1.0),
                        d.hidden / d.samples.max(1.0)
                    )
                },
                tb.elapsed().as_secs_f32()
            );
            append(&run.join("board.jsonl"), &line);
            eprintln!("board {line}");
        }
    }
    save_state(&state_path, &st);
}
