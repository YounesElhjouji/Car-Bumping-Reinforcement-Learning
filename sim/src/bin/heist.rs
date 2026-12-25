//! HEIST tools.
//!
//!   heist demo [--matches 20] [--seed 1] [--crews 3] [--per 3]   scripted crews: scores and behaviour counts
//!   heist hash SEED [--crews 3] [--per 3] [--evolved] [--bodies]  match hash (parity with the browser build)
//!   (both take --map M: an index into heist::MAPS; default: the seed picks)
//!   heist scan --brains DIR [--from 1] [--matches 2000] [--four 0.3] [--threads 16]
//!       highlight hunt: evolved crews (DIR/L0.f32 .. L3.f32) play match after match, built
//!       exactly as the browser builds them; one JSON line per match with its best moments
//!   heist arms --brains DIR [--bodies off,plain,random] [--matches 60]   stress test of matches with bodies
//!   heist story SEED --brains DIR      that match's events, second by second

use bump_sim::{hattn, heist};
use bump_sim::world::{EventKind, World};
use std::collections::HashMap;

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Who plays a scanned match: 3 or 4 crews, and which lineage drives each crew.
fn lineup(seed: u64, four: f32) -> (usize, Vec<usize>) {
    let r = bump_sim::evo::splitmix(seed ^ 0x6c1d);
    let crews = if ((r % 1000) as f32) < four * 1000.0 { 4 } else { 3 };
    let start = ((r >> 16) % 4) as usize;
    (crews, (0..crews).map(|k| (start + k) % 4).collect())
}

/// A moment worth seeing: when, how many points of spectacle, which car, what.
struct Beat {
    t: f32,
    pts: f32,
    car: i32,
    what: &'static str,
}

/// Play one match (as the browser would) and note its beats.
fn play(seed: u64, crews: usize, line: &[usize], brains: &[Vec<f32>], map: i32, per: usize) -> (World, Vec<Beat>, u32) {
    let mut w = World::new_heist_on(seed, crews, per, false, map);
    w.render_enabled = false;
    for i in 0..w.cars.len() {
        w.set_heist(i, brains[line[i / per]].clone());
    }
    let mut beats = Vec::new();
    let mut leader = -1i32;
    // Own goals: a crew's car knocks loot out of its own vault.
    let mut own_out = 0u32;
    while !w.round_over {
        w.step();
        let t = w.time;
        let crew_of = |car: i32| if car >= 0 { car / per as i32 } else { -1 };
        for e in &w.events {
            let v = e.damage;
            let c = crew_of(e.a);
            if e.kind == EventKind::Steal && v > 0.0 && c == e.b {
                own_out += 1;
            }
            let (pts, what): (f32, &'static str) = match e.kind {
                EventKind::Steal if v > 0.0 && c >= 0 && c != e.b => (3.0 + 2.0 * v, if v >= 5.0 { "core heist" } else { "steal" }),
                EventKind::Steal if v < 0.0 && c == e.b => (4.0, "hex thrown out"),
                EventKind::Deposit if v < 0.0 && c >= 0 && c != e.b => (9.0, "hex planted"),
                EventKind::Deposit if v >= 5.0 && c == e.b => (6.0, "core home"),
                EventKind::Deposit if v > 0.0 && c == e.b => (1.0, "gem home"),
                EventKind::Deposit if v > 0.0 => (1.0, "gift"),
                EventKind::Ko if e.b >= 0 && e.closing > 0.5 => (4.0, "sunk"),
                EventKind::Ko if e.b >= 0 => (2.0, "wreck"),
                EventKind::Blast => (0.5, "blast"),
                EventKind::Drop if e.b == 1 => (1.0, "jackpot"),
                _ => (0.0, ""),
            };
            if pts > 0.0 {
                // Steals and KOs: follow the car that did it (a is the last toucher / b the killer).
                let car = if e.kind == EventKind::Ko { e.b } else { e.a };
                beats.push(Beat { t, pts, car, what });
            }
        }
        // Lead changes (a late one is the best kind).
        let h = w.heist.as_ref().unwrap();
        let best = h.vaults.iter().map(|v| v.score).max().unwrap_or(0);
        let tops: Vec<usize> = (0..crews).filter(|&k| h.vaults[k].score == best).collect();
        if best > 0 && tops.len() == 1 && tops[0] as i32 != leader {
            if leader >= 0 {
                let late = t > heist::TIME - 12.0;
                beats.push(Beat { t, pts: if late { 10.0 } else { 4.0 }, car: -1, what: if late { "late lead change" } else { "lead change" } });
            }
            leader = tops[0] as i32;
        }
    }
    (w, beats, own_out)
}

/// The best `len`-second stretch of beats not overlapping `taken`: (start, points, busiest car, what happened).
fn best_window(beats: &[Beat], len: f32, taken: &[(f32, f32)]) -> Option<(f32, f32, i32, Vec<&'static str>)> {
    let mut best: Option<(f32, f32, i32, Vec<&'static str>)> = None;
    for b in beats {
        let t0 = (b.t - 1.5).max(0.0);
        let t1 = t0 + len;
        if taken.iter().any(|&(a, z)| t0 < z && a < t1) {
            continue;
        }
        let inside: Vec<&Beat> = beats.iter().filter(|x| x.t >= t0 && x.t < t1).collect();
        let pts: f32 = inside.iter().map(|x| x.pts).sum();
        if best.as_ref().is_none_or(|bb| pts > bb.1) {
            let mut per_car: HashMap<i32, f32> = HashMap::new();
            for x in &inside {
                if x.car >= 0 {
                    *per_car.entry(x.car).or_default() += x.pts;
                }
            }
            let car = per_car.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(a.0))).map(|(c, _)| *c).unwrap_or(-1);
            let mut what: Vec<&'static str> = inside.iter().filter(|x| x.pts >= 2.0).map(|x| x.what).collect();
            what.dedup();
            best = Some((t0, pts, car, what));
        }
    }
    best
}

fn args() -> (String, Vec<String>, HashMap<String, String>) {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let cmd = v.first().cloned().unwrap_or_default();
    let mut pos = Vec::new();
    let mut kv = HashMap::new();
    let mut i = 1;
    while i < v.len() {
        if let Some(k) = v[i].strip_prefix("--") {
            let val = v.get(i + 1).filter(|s| !s.starts_with("--")).cloned();
            i += if val.is_some() { 2 } else { 1 };
            kv.insert(k.to_string(), val.unwrap_or_else(|| "1".into()));
        } else {
            pos.push(v[i].clone());
            i += 1;
        }
    }
    (cmd, pos, kv)
}

fn main() {
    let (cmd, pos, kv) = args();
    let num = |k: &str, d: usize| kv.get(k).map(|s| s.parse().unwrap()).unwrap_or(d);
    let crews = num("crews", 3);
    let per = num("per", 3);
    let map: i32 = kv.get("map").map(|s| s.parse().unwrap()).unwrap_or(-1);
    match cmd.as_str() {
        "demo" => {
            let matches = num("matches", 20);
            let seed = num("seed", 1) as u64;
            let t0 = std::time::Instant::now();
            let mut ticks = 0u64;
            let mut wins = vec![0u32; crews + 1];
            for m in 0..matches {
                let mut w = World::new_heist_on(seed * 1000 + m as u64, crews, per, false, map);
                w.render_enabled = false;
                if kv.contains_key("evolved") {
                    for i in 0..w.cars.len() {
                        w.set_heist(i, hattn::random_weights(seed * 1000 + i as u64));
                    }
                }
                while !w.round_over {
                    w.step();
                }
                ticks += w.tick as u64;
                let h = w.heist.as_ref().unwrap();
                wins[if h.winner >= 0 { h.winner as usize } else { crews }] += 1;
                let scores: Vec<i32> = h.vaults.iter().map(|v| v.score).collect();
                let s = &h.stats;
                println!(
                    "match {m:>2} {:<9} loot {:>2} scores {:?} winner {:>2} | dep {:?} steal {:?} kos {:?} pit {:?} fell {:?} hex+ {:?} sunk {:?} kicks {:?} copush {:?} plug {:?}/{:?} raid {:?} guard {:?}",
                    heist::MAPS[h.map as usize],
                    h.loot.len(),
                    scores,
                    h.winner,
                    s.iter().map(|c| c.deposits).collect::<Vec<_>>(),
                    s.iter().map(|c| c.steals).collect::<Vec<_>>(),
                    s.iter().map(|c| c.kos).collect::<Vec<_>>(),
                    s.iter().map(|c| c.pit_kos).collect::<Vec<_>>(),
                    s.iter().map(|c| c.falls).collect::<Vec<_>>(),
                    s.iter().map(|c| c.hexed).collect::<Vec<_>>(),
                    s.iter().map(|c| c.sunk).collect::<Vec<_>>(),
                    s.iter().map(|c| c.kicks).collect::<Vec<_>>(),
                    s.iter().map(|c| c.copush_ticks).collect::<Vec<_>>(),
                    s.iter().map(|c| c.plug_loot_ticks).collect::<Vec<_>>(),
                    s.iter().map(|c| c.plug_car_ticks).collect::<Vec<_>>(),
                    s.iter().map(|c| c.raid_ticks).collect::<Vec<_>>(),
                    s.iter().map(|c| c.guard_ticks).collect::<Vec<_>>(),
                );
            }
            let secs = t0.elapsed().as_secs_f64();
            println!("wins by crew (last = no winner): {wins:?} · {:.0} matches/s single thread · {:.0} ticks/s", matches as f64 / secs, ticks as f64 / secs);
        }
        "arms" => {
            // Same crews, same seeds, different bodies: does the game survive, and at what cost?
            let dir = kv.get("brains").expect("--brains DIR with L0.f32 .. L3.f32");
            let brains: Vec<Vec<f32>> = (0..4).map(|l| read_f32(&format!("{dir}/L{l}.f32"))).collect();
            let (n, th) = (num("matches", 60), num("threads", 6));
            for bodies in kv.get("bodies").map(String::as_str).unwrap_or("off,plain,random").split(',') {
                let next = std::sync::atomic::AtomicUsize::new(0);
                let t0 = std::time::Instant::now();
                let parts: Vec<Vec<[f64; 20]>> = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..th).map(|_| sc.spawn(|| {
                        let mut out = vec![];
                        loop {
                            let m = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if m >= n { return out; }
                            let mut rng = bump_sim::rng::Rng::new(m as u64, 0xa7);
                            let nc = if m % 4 == 3 { 4 } else { 3 };
                            let mut w = World::new_heist_on(9000 + m as u64, nc, 3, false, map);
                            w.render_enabled = false;
                            for i in 0..nc * 3 {
                                let mut b = brains[(m + i / 3) % 4].clone();
                                if bodies == "random" {
                                    b = hattn::grow(b);
                                    let k = b.len() - 130;
                                    for x in &mut b[k..k + 128] { *x = bump_sim::brain::gauss(&mut rng) * 0.4; }
                                }
                                w.set_heist(i, b);
                                match bodies {
                                    "plain" => w.set_body(i, &bump_sim::body::Genome::plain()),
                                    "random" => w.set_body(i, &bump_sim::body::Genome::random(&mut rng)),
                                    _ => {}
                                }
                            }
                            let (mut out_c, mut out_l, mut top, mut core, mut sw) = (0u32, 0u32, 0f32, 0f32, 0u32);
                            let mut hit = [0f64; 6];
                            while !w.round_over {
                                w.step();
                                for e in &w.events {
                                    match e.kind {
                                        EventKind::Ram if e.damage > 0.0 => { hit[0] += 1.0; hit[1] += e.damage as f64; }
                                        EventKind::Clash => { hit[2] += 1.0; hit[3] += e.closing as f64; }
                                        EventKind::Soft => { hit[4] += 1.0; hit[5] += e.closing as f64; }
                                        _ => {}
                                    }
                                }
                                let h = w.heist.as_ref().unwrap();
                                let bad = |p: bump_sim::math::V2, r: f32| !p.x.is_finite() || (p.len() > heist::ARENA_R - r + 1.0 && !h.vaults.iter().any(|v| v.contains(p, r - 1.0)) && !h.gaps.iter().any(|g| g.contains(p.angle()) && p.len() < heist::ARENA_R + heist::FUNNEL + 1.5));
                                for c in w.cars.iter().filter(|c| c.alive) { out_c += bad(c.pos, 0.95) as u32; top = top.max(c.vel.len()); sw += c.input.sw[0] as u32; }
                                for l in &h.loot { out_l += bad(l.pos, l.r) as u32; if l.heavy { core = core.max(l.vel.len()); } }
                            }
                            let h = w.heist.as_ref().unwrap();
                            let f = |g: &dyn Fn(&heist::CrewStats) -> f64| h.stats.iter().map(g).sum::<f64>() / nc as f64;
                            out.push([h.vaults.iter().map(|v| v.score as f64).sum::<f64>() / nc as f64, f(&|s| s.deposits as f64), f(&|s| s.steals as f64), f(&|s| s.kos as f64), f(&|s| s.deaths as f64), f(&|s| s.push as f64), f(&|s| s.copush_ticks as f64 / 60.0), f(&|s| s.falls as f64), (h.winner < 0) as u8 as f64, (out_c > 0) as u8 as f64, (out_l > 0) as u8 as f64, top as f64, core as f64, sw as f64 / (w.tick as f64 * 3.0 * nc as f64), hit[0] / nc as f64, hit[1] / nc as f64, hit[2] / nc as f64, hit[3] / nc as f64, hit[4] / nc as f64, hit[5] / nc as f64]);
                        }
                    })).collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let all: Vec<[f64; 20]> = parts.into_iter().flatten().collect();
                let mean = |k: usize| all.iter().map(|x| x[k]).sum::<f64>() / all.len() as f64;
                let max = |k: usize| all.iter().map(|x| x[k]).fold(0.0, f64::max);
                println!("{bodies:<7} per crew: loot {:.2} dep {:.2} steals {:.2} kos {:.2} deaths {:.2} push {:.0} copush {:.1}s falls {:.2} | no winner {:.0}% | matches with an escaped car {:.1}% loot {:.1}% | top speed car {:.0} core {:.0} | switch on {:.0}% | hits {:.1} x {:.1} damage, clashes {:.1} at {:.1} m/s, side bumps {:.1} at {:.1} m/s | {:.0} ms per match per thread",
                    mean(0), mean(1), mean(2), mean(3), mean(4), mean(5), mean(6), mean(7), 100.0 * mean(8), 100.0 * mean(9), 100.0 * mean(10), max(11), max(12), 100.0 * mean(13), mean(14), mean(15) / mean(14).max(1e-9), mean(16), mean(17) / mean(16).max(1e-9), mean(18), mean(19) / mean(18).max(1e-9), t0.elapsed().as_secs_f64() * 1000.0 * th as f64 / n as f64);
            }
        }
        "trace" => {
            let seed: u64 = pos.first().map(|s| s.parse().unwrap()).unwrap_or(1);
            let mut w = World::new_heist(seed, crews, per, false);
            w.render_enabled = false;
            if let Some(keep) = kv.get("solo") {
                // Only these seats play (comma list); everyone else sits out the match.
                let keep: Vec<usize> = keep.split(',').map(|s| s.parse().unwrap()).collect();
                for i in 0..w.cars.len() {
                    if !keep.contains(&i) {
                        w.cars[i].alive = false;
                        w.heist.as_mut().unwrap().respawn[i] = 1e9;
                    }
                }
            }
            let every = num("every", 120) as u32;
            while !w.round_over {
                w.step();
                if w.tick % every == 0 {
                    let h = w.heist.as_ref().unwrap();
                    let v0 = h.vaults[0];
                    let mut line = format!("t{:>4.1} score {:?} |", w.time, h.vaults.iter().map(|v| v.score).collect::<Vec<_>>());
                    for l in &h.loot {
                        // radial/tangential coords relative to vault 0
                        line += &format!(" {}({:.0},{:.0}){}", if l.heavy { "C" } else { "g" }, l.pos.dot(v0.u), l.pos.dot(v0.v), if l.vault >= 0 { format!("@{}", l.vault) } else { String::new() });
                    }
                    line += " | crew0:";
                    for c in &w.cars[..per] {
                        line += &format!(" ({:.1},{:.1} v{:.1} t{} b{} m{}{})", c.pos.dot(v0.u), c.pos.dot(v0.v), c.vel.len(), c.mem.target, c.mem.ban, c.mem.wobble_t, if c.alive { "" } else { " X" });
                    }
                    println!("{line}");
                }
            }
        }
        "hash" => {
            let seed: u64 = pos.first().map(|s| s.parse().unwrap()).unwrap_or(1);
            let mut w = World::new_heist_on(seed, crews, per, false, map);
            if kv.contains_key("evolved") {
                for i in 0..w.cars.len() {
                    w.set_heist(i, hattn::random_weights(seed * 1000 + i as u64));
                }
            }
            if kv.contains_key("bodies") {
                for i in 0..w.cars.len() {
                    w.set_body(i, &bump_sim::body::Genome::random(&mut bump_sim::rng::Rng::new(seed * 100 + i as u64, 0xb0d)));
                }
            }
            while !w.round_over {
                w.step();
            }
            println!("{:08x}", w.hash());
        }
        "scan" => {
            let dir = kv.get("brains").cloned().unwrap_or_else(|| "brains".into());
            let brains: Vec<Vec<f32>> = (0..4).map(|l| read_f32(&format!("{dir}/L{l}.f32"))).collect();
            let from = num("from", 1) as u64;
            let n = num("matches", 2000) as u64;
            let threads = num("threads", 16) as u64;
            let four: f32 = kv.get("four").map(|s| s.parse().unwrap()).unwrap_or(0.3);
            let out = std::sync::Mutex::new(Vec::new());
            std::thread::scope(|sc| {
                for th in 0..threads {
                    let (brains, out) = (&brains, &out);
                    sc.spawn(move || {
                        let mut seed = from + th;
                        while seed < from + n {
                            let (crews, line) = lineup(seed, four);
                            let (w, beats, own_out) = play(seed, crews, &line, brains, map, per);
                            let h = w.heist.as_ref().unwrap();
                            let total: f32 = beats.iter().map(|b| b.pts).sum();
                            let mut taken = Vec::new();
                            let mut wins = Vec::new();
                            for _ in 0..2 {
                                if let Some((t0, pts, car, what)) = best_window(&beats, 7.0, &taken) {
                                    taken.push((t0, t0 + 7.0));
                                    wins.push(format!("{{\"t0\":{t0:.1},\"pts\":{pts:.1},\"car\":{car},\"what\":{what:?}}}"));
                                }
                            }
                            let scores: Vec<i32> = h.vaults.iter().map(|v| v.score).collect();
                            let line_s = format!(
                                "{{\"seed\":{seed},\"crews\":{crews},\"map\":{},\"mapname\":\"{}\",\"lineup\":{line:?},\"scores\":{scores:?},\"winner\":{},\"total\":{total:.1},\"own_out\":{own_out},\"windows\":[{}]}}",
                                h.map,
                                heist::MAPS[h.map as usize],
                                h.winner,
                                wins.join(",")
                            );
                            out.lock().unwrap().push((seed, line_s));
                            seed += threads;
                        }
                    });
                }
            });
            let mut v = out.into_inner().unwrap();
            v.sort_by_key(|x| x.0);
            for (_, l) in v {
                println!("{l}");
            }
        }
        "story" => {
            let dir = kv.get("brains").cloned().unwrap_or_else(|| "brains".into());
            let brains: Vec<Vec<f32>> = (0..4).map(|l| read_f32(&format!("{dir}/L{l}.f32"))).collect();
            let seed: u64 = pos.first().map(|s| s.parse().unwrap()).unwrap_or(1);
            let four: f32 = kv.get("four").map(|s| s.parse().unwrap()).unwrap_or(0.3);
            let (crews, line) = lineup(seed, four);
            let (w, beats, _) = play(seed, crews, &line, &brains, map, per);
            let h = w.heist.as_ref().unwrap();
            println!("seed {seed} crews {crews} map {} lineup {line:?} scores {:?} winner {}", heist::MAPS[h.map as usize], h.vaults.iter().map(|v| v.score).collect::<Vec<_>>(), h.winner);
            for b in &beats {
                println!("t{:>5.2} {:>5.1} car {:>2} {}", b.t, b.pts, b.car, b.what);
            }
        }
        _ => {
            eprintln!("usage: heist demo|hash ... (see source header)");
            std::process::exit(1);
        }
    }
}
