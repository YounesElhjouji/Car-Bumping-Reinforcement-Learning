//! Headless benchmark + sanity checks.
//!
//!   bench                      throughput on 1 thread and on all threads
//!   bench --nn                 same, plus a dummy 32-16-16-4 MLP per car per tick
//!   bench --hash SEED [--player] [--cars N] [--rev R]
//!                              play one match, print its state hash (determinism check vs WASM)
//!   bench --stats [--cars N]   gameplay stats over 200 matches (length, KOs, outcome)
//!   bench --brains mlp|attn [--every K]
//!                              cost of real brains in every seat (untrained weights), as
//!                              sim ticks/s and the matches/s that means for 25 s matches
//!   bench --hash SEED --attn   as --hash, every seat an untrained attention brain

use bump_sim::World;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

struct Args {
    secs: f64,
    cars: usize,
    threads: usize,
    nn: bool,
    hash: Option<u64>,
    player: bool,
    rev: u8,
    stats: bool,
    brains: Option<String>,
    every: u32,
    attn: bool,
}

fn parse() -> Args {
    let mut a = Args {
        secs: 6.0,
        cars: 12,
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        nn: false,
        hash: None,
        player: false,
        rev: bump_sim::world::ARENA_REV,
        stats: false,
        brains: None,
        every: 0,
        attn: false,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let next = |i: usize| v.get(i + 1).cloned().unwrap_or_default();
        match v[i].as_str() {
            "--secs" => { a.secs = next(i).parse().unwrap(); i += 1; }
            "--cars" => { a.cars = next(i).parse().unwrap(); i += 1; }
            "--threads" => { a.threads = next(i).parse().unwrap(); i += 1; }
            "--hash" => { a.hash = Some(next(i).parse().unwrap()); i += 1; }
            "--nn" => a.nn = true,
            "--player" => a.player = true,
            "--rev" => { a.rev = next(i).parse().unwrap(); i += 1; }
            "--stats" => a.stats = true,
            "--brains" => { a.brains = Some(next(i)); i += 1; }
            "--every" => { a.every = next(i).parse().unwrap(); i += 1; }
            "--attn" => a.attn = true,
            other => panic!("unknown arg {other}"),
        }
        i += 1;
    }
    a
}

/// Stand-in for an evolved brain: a 32-16-16-4 MLP fed from the car's surroundings.
struct Mlp {
    w: Vec<f32>,
}

impl Mlp {
    const SIZES: [usize; 4] = [32, 16, 16, 4];
    fn new() -> Self {
        let n: usize = Self::SIZES.windows(2).map(|p| p[0] * p[1] + p[1]).sum();
        Mlp { w: (0..n).map(|i| ((i * 7919) % 200) as f32 / 1000.0 - 0.1).collect() }
    }
    fn forward(&self, input: &[f32; 32]) -> [f32; 4] {
        let mut buf_a = [0f32; 32];
        let mut buf_b = [0f32; 32];
        buf_a[..32].copy_from_slice(input);
        let mut off = 0;
        let mut cur = &mut buf_a;
        let mut nxt = &mut buf_b;
        for l in Self::SIZES.windows(2) {
            let (ni, no) = (l[0], l[1]);
            for o in 0..no {
                let mut s = self.w[off + ni * no + o];
                for k in 0..ni {
                    s += cur[k] * self.w[off + o * ni + k];
                }
                nxt[o] = s / (1.0 + s.abs());
            }
            off += ni * no + no;
            std::mem::swap(&mut cur, &mut nxt);
        }
        [cur[0], cur[1], cur[2], cur[3]]
    }
}

fn nn_features(w: &World, i: usize, out: &mut [f32; 32]) {
    let me = &w.cars[i];
    let f = me.fwd();
    out[0] = me.vel.dot(f);
    out[1] = me.vel.dot(f.perp());
    out[2] = me.omega;
    out[3] = me.turbo_cd;
    // 7 nearest-ish others x 4 features (relative pos in my frame + their heading)
    let mut k = 4;
    for (j, c) in w.cars.iter().enumerate() {
        if j == i || !c.alive || k + 4 > 32 {
            continue;
        }
        let d = c.pos - me.pos;
        out[k] = d.dot(f);
        out[k + 1] = d.dot(f.perp());
        out[k + 2] = c.fwd().dot(f);
        out[k + 3] = c.fwd().cross(f);
        k += 4;
    }
}

fn play_match(seed: u64, cars: usize, mlp: Option<&Mlp>) -> u32 {
    let mut w = World::new(seed, cars, false, bump_sim::world::ARENA_REV);
    w.render_enabled = false;
    let mut feat = [0f32; 32];
    while !w.round_over {
        if let Some(m) = mlp {
            for i in 0..w.cars.len() {
                if w.cars[i].alive {
                    nn_features(&w, i, &mut feat);
                    black_box(m.forward(&feat));
                }
            }
        }
        w.step();
    }
    w.tick
}

fn throughput(threads: usize, secs: f64, cars: usize, nn: bool) -> (u64, u64, f64) {
    let matches = AtomicU64::new(0);
    let ticks = AtomicU64::new(0);
    let dur = Duration::from_secs_f64(secs);
    let start = Instant::now();
    std::thread::scope(|s| {
        for t in 0..threads {
            let (matches, ticks) = (&matches, &ticks);
            s.spawn(move || {
                let mlp = Mlp::new();
                let mut seed = (t as u64) << 32;
                while start.elapsed() < dur {
                    let tk = play_match(seed, cars, nn.then_some(&mlp));
                    matches.fetch_add(1, Ordering::Relaxed);
                    ticks.fetch_add(tk as u64, Ordering::Relaxed);
                    seed += 1;
                }
            });
        }
    });
    (matches.into_inner(), ticks.into_inner(), start.elapsed().as_secs_f64())
}

fn main() {
    let a = parse();

    if let Some(seed) = a.hash {
        let mut w = World::new(seed, a.cars, a.player, a.rev);
        if a.attn {
            for i in 0..a.cars {
                w.set_attn(i, bump_sim::attn::random_weights(seed * 1000 + i as u64));
            }
        }
        while !w.round_over {
            w.step();
        }
        println!("seed={seed} cars={} player={} rev={} ticks={} winner={} hash={:08x}", a.cars, a.player, a.rev, w.tick, w.winner, w.hash());
        return;
    }

    if a.stats {
        let n = 200u64;
        let (mut ticks, mut kos, mut timeouts) = (0u64, 0u64, 0u64);
        let mut wins = [0u32; 6];
        for seed in 0..n {
            let mut w = World::new(seed, a.cars, false, a.rev);
            w.render_enabled = false;
            while !w.round_over {
                w.step();
            }
            ticks += w.tick as u64;
            kos += w.cars.iter().map(|c| c.kos as u64).sum::<u64>();
            if w.alive_count() > 1 {
                timeouts += 1;
            }
            if w.winner >= 0 {
                wins[w.cars[w.winner as usize].brain as usize] += 1;
            }
        }
        println!("matches={n} cars={} avg_len={:.1}s avg_kos={:.1} timeouts={}", a.cars, ticks as f64 / n as f64 / 60.0, kos as f64 / n as f64, timeouts);
        println!("wins by brain: rammer={} hunter={} flanker={} counter={} wanderer={}", wins[1], wins[2], wins[3], wins[4], wins[5]);
        return;
    }

    if let Some(kind) = &a.brains {
        // Cars rarely die with untrained brains, so this is close to the full-lobby worst case.
        const TICKS: u64 = 1500; // a 25 s match
        let every = if a.every > 0 { a.every } else if kind == "attn" { bump_sim::attn::THINK_EVERY } else { bump_sim::brain::THINK_EVERY };
        println!("brains={kind} in all {} seats, decide every {every} ticks ({} Hz); a match = {TICKS} ticks", a.cars, 60 / every);
        for threads in [1, a.threads] {
            let ticks = AtomicU64::new(0);
            let dur = Duration::from_secs_f64(a.secs);
            let start = Instant::now();
            std::thread::scope(|s| {
                for t in 0..threads {
                    let ticks = &ticks;
                    s.spawn(move || {
                        let mut seed = (t as u64) << 32;
                        while start.elapsed() < dur {
                            let mut w = World::new(seed, a.cars, false, a.rev);
                            w.render_enabled = false;
                            for i in 0..a.cars {
                                if kind == "attn" {
                                    w.set_attn(i, bump_sim::attn::random_weights(seed ^ i as u64));
                                    w.attn[i].as_mut().unwrap().every = every;
                                } else {
                                    w.set_net(i, bump_sim::brain::random_genome(seed ^ i as u64));
                                }
                            }
                            let mut k = 0;
                            while !w.round_over && k < TICKS {
                                w.step();
                                k += 1;
                            }
                            ticks.fetch_add(k, Ordering::Relaxed);
                            seed += 1;
                        }
                    });
                }
            });
            let el = start.elapsed().as_secs_f64();
            let tps = ticks.into_inner() as f64 / el;
            println!(
                "threads={threads:>3}  ticks/s={:>9.0}  => {:>7.1} matches/s ({:.2}/thread)  agent-steps/s={:.1}M",
                tps,
                tps / TICKS as f64,
                tps / TICKS as f64 / threads as f64,
                tps * a.cars as f64 / 1e6
            );
        }
        return;
    }

    println!("cars/match={} nn={} (match = until 1 car left or {}s timeout)", a.cars, a.nn, bump_sim::world::ROUND_MAX);
    for threads in [1, a.threads] {
        let (m, t, el) = throughput(threads, a.secs, a.cars, a.nn);
        let mps = m as f64 / el;
        println!(
            "threads={threads:>3}  matches/s={mps:>8.1}  per-thread={:>6.2}  avg-match={:.1}s game-time  sim-steps/s={:.2}M  => {:.1}M matches/day",
            mps / threads as f64,
            t as f64 / m.max(1) as f64 / 60.0,
            t as f64 / el / 1e6,
            mps * 86400.0 / 1e6
        );
    }
}
