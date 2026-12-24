//! Evolution trainer + replay exporter.
//!
//!   train run   --out DIR [--threads N] [--islands 4] [--size 512] [--mpg 16] [--seed S] [--hours H]
//!               Starts a run, or resumes DIR from its latest snapshot.
//!   train match --run DIR --gen G --k K         JSON for one match (seed + every car's genome)
//!   train champs --run DIR [--gen G]             JSON: each tribe's best genome at generation G (default: latest)
//!   train hof   --run DIR [--last N]             JSON: the most recent hall-of-fame champions
//!   train info  --run DIR                        JSON: latest generation, tribes, match counts
//!   train hash  --run DIR --gen G --k K          replay a match natively and print its state hash

use bump_sim::World;
use bump_sim::evo::{self, Archive, Config, TRIBES, Trainer, car_json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn args() -> (String, HashMap<String, String>) {
    let mut it = std::env::args().skip(1);
    let cmd = it.next().unwrap_or_default();
    let mut m = HashMap::new();
    let rest: Vec<String> = it.collect();
    let mut i = 0;
    while i < rest.len() {
        let k = rest[i].trim_start_matches("--").to_string();
        let v = rest.get(i + 1).filter(|v| !v.starts_with("--")).cloned();
        i += if v.is_some() { 2 } else { 1 };
        m.insert(k, v.unwrap_or_else(|| "1".into()));
    }
    (cmd, m)
}

fn get<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str) -> Option<T> {
    m.get(k).and_then(|v| v.parse().ok())
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1)
}

fn main() {
    let (cmd, a) = args();
    match cmd.as_str() {
        "run" => run(&a),
        "match" => {
            let mut ar = open(&a);
            let g: u32 = get(&a, "gen").unwrap_or_else(|| die("--gen required"));
            let k: usize = get(&a, "k").unwrap_or(0);
            let (spec, cars) = ar.match_at(g, k).unwrap_or_else(|e| die(e));
            let cars: Vec<String> = cars.iter().map(|(id, isl, hof, w)| car_json(*id, *isl, *hof, w)).collect();
            println!("{{\"gen\":{g},\"k\":{k},\"seed\":{},\"kind\":{},\"rev\":{},\"cars\":[{}]}}", spec.seed, spec.kind, spec.rev, cars.join(","));
        }
        "champs" => {
            let mut ar = open(&a);
            let g: u32 = get(&a, "gen").or_else(|| ar.latest_gen()).unwrap_or_else(|| die("no generations yet"));
            let top: usize = get(&a, "top").unwrap_or(1);
            let lin = evo::read_lineage(&ar.dir, g).unwrap_or_else(|e| die(e));
            let mut tribes: Vec<u8> = lin.islands.clone();
            tribes.sort_unstable();
            tribes.dedup();
            // Interleave tribes: every tribe's #1, then every tribe's #2, ...
            let ranked: Vec<Vec<usize>> = tribes
                .iter()
                .map(|t| {
                    let mut m: Vec<usize> = (0..lin.ids.len()).filter(|&i| lin.islands[i] == *t).collect();
                    m.sort_by(|&x, &y| lin.fitness[y].total_cmp(&lin.fitness[x]).then(lin.ids[x].cmp(&lin.ids[y])));
                    m.dedup_by_key(|i| lin.ids[*i]);
                    m
                })
                .collect();
            let mut cars = Vec::new();
            for r in 0..top {
                for (ti, m) in ranked.iter().enumerate() {
                    if let Some(&i) = m.get(r) {
                        let w = ar.genome(lin.ids[i]).unwrap_or_else(|e| die(e));
                        cars.push(format!("{{\"rank\":{},\"fitness\":{:.2},\"car\":{}}}", r + 1, lin.fitness[i], car_json(lin.ids[i], tribes[ti], false, &w)));
                    }
                }
            }
            println!("{{\"gen\":{g},\"champs\":[{}]}}", cars.join(","));
        }
        "hof" => {
            let ar = open(&a);
            let last: usize = get(&a, "last").unwrap_or(16);
            let hof = evo::read_hof(&ar.dir).unwrap_or_else(|e| die(e));
            let from = hof.len().saturating_sub(last);
            let cars: Vec<String> = hof[from..]
                .iter()
                .map(|h| format!("{{\"gen\":{},\"fitness\":{:.2},\"car\":{}}}", h.generation, h.fitness, car_json(h.id, h.island, true, &h.w)))
                .collect();
            println!("{{\"hof\":[{}]}}", cars.join(","));
        }
        "info" => {
            let ar = open(&a);
            let latest = ar.latest_gen();
            let matches = latest.and_then(|g| ar.match_count(g).ok()).unwrap_or(0);
            let tribes: Vec<String> = TRIBES[..ar.cfg.islands.min(TRIBES.len())].iter().map(|t| format!("\"{t}\"")).collect();
            println!(
                "{{\"sim\":{},\"arena_rev\":{},\"latest\":{},\"matches_per_gen\":{matches},\"islands\":{},\"island_size\":{},\"tribes\":[{}],\"n_params\":{}}}",
                bump_sim::world::SIM_VERSION,
                latest.map(|g| ar.cfg.arena_rev(g)).unwrap_or(0),
                latest.map(|g| g as i64).unwrap_or(-1),
                ar.cfg.islands,
                ar.cfg.island_size,
                tribes.join(","),
                bump_sim::brain::N_PARAMS
            );
        }
        "hash" => {
            let mut ar = open(&a);
            let g: u32 = get(&a, "gen").unwrap_or_else(|| die("--gen required"));
            let k: usize = get(&a, "k").unwrap_or(0);
            let (spec, cars) = ar.match_at(g, k).unwrap_or_else(|e| die(e));
            let mut w = World::new(spec.seed, cars.len(), false, spec.rev);
            for (i, c) in cars.iter().enumerate() {
                if !c.3.is_empty() {
                    w.set_net(i, c.3.clone());
                }
            }
            while !w.round_over {
                w.step();
            }
            println!("gen={g} k={k} ticks={} winner={} hash={:08x}", w.tick, w.winner, w.hash());
        }
        _ => die("usage: train run|match|champs|hof|info|hash ... (see source header)"),
    }
}

fn open(a: &HashMap<String, String>) -> Archive {
    let dir: PathBuf = a.get("run").map(PathBuf::from).unwrap_or_else(|| die("--run DIR required"));
    Archive::open(&dir).unwrap_or_else(|e| die(e))
}

fn run(a: &HashMap<String, String>) {
    let dir: PathBuf = a.get("out").map(PathBuf::from).unwrap_or_else(|| die("--out DIR required"));
    let threads = get(a, "threads").unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    let mut cfg = Config::default();
    if let Some(v) = get(a, "islands") {
        cfg.islands = v;
    }
    if let Some(v) = get(a, "size") {
        cfg.island_size = v;
    }
    if let Some(v) = get(a, "mpg") {
        cfg.matches_per_genome = v;
    }
    if let Some(v) = get(a, "seed") {
        cfg.run_seed = v;
    }
    if let Some(v) = get(a, "snapshot") {
        cfg.snapshot_every = v;
    }
    let hours: f64 = get(a, "hours").unwrap_or(f64::INFINITY);
    let max_gens: u32 = get(a, "gens").unwrap_or(u32::MAX);
    let deadline = Instant::now() + Duration::from_secs_f64((hours * 3600.0).min(1e9));

    let mut t = Trainer::open(&dir, cfg, threads).unwrap_or_else(|e| die(e));
    eprintln!(
        "run {}: {} tribes x {} genomes, {} matches/genome, {} threads, brain={} params",
        dir.display(),
        t.cfg.islands,
        t.cfg.island_size,
        t.cfg.matches_per_genome,
        threads,
        bump_sim::brain::N_PARAMS
    );
    let mut done = 0;
    while Instant::now() < deadline && done < max_gens {
        let s = t.step().unwrap_or_else(|e| die(e));
        done += 1;
        if s.generation % 10 == 0 || s.generation < 10 {
            eprintln!("gen {:>6}  {:>5.2}s  {} matches/s", s.generation, s.secs, (s.matches as f32 / s.secs) as u32);
            println!("{}", s.line);
        }
    }
}
