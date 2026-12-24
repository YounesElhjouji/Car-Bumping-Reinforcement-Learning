//! League tools.
//!
//!   league freeze --run DIR --out DIR [--anchor-gens 5000,10000,15000,21000] [--heldout-gen G] [--heldout-top 3]
//!       copy the reference champions out of a run into self-contained panels
//!   league board --league DIR [--panels anchor,heldout] [--matches 20000] [--seed 1]
//!                [--rev 2] [--threads N] [--boot 30] [--name NAME] [--groups g10000:g21000,...]
//!                [--extra NAME=weights.f32,...]   (candidates outside the panels: group "new")
//!       play random 12-car matches between every entrant, rate them on full
//!       finishing orders, print the table and write DIR/boards/NAME.json

use bump_sim::league::{self, Entrant};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("league: {msg}");
    std::process::exit(1)
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let cmd = v.first().cloned().unwrap_or_default();
    let mut a: HashMap<String, String> = HashMap::new();
    let mut i = 1;
    while i < v.len() {
        let k = v[i].trim_start_matches("--").to_string();
        a.insert(k, v.get(i + 1).cloned().unwrap_or_default());
        i += 2;
    }
    let get = |k: &str| a.get(k).cloned();
    match cmd.as_str() {
        "freeze" => {
            let run = PathBuf::from(get("run").unwrap_or_else(|| die("--run required")));
            let out = PathBuf::from(get("out").unwrap_or_else(|| die("--out required")));
            let gens: Vec<u32> = get("anchor-gens").unwrap_or("5000,10000,15000,21000".into()).split(',').map(|s| s.parse().unwrap_or_else(|_| die("bad --anchor-gens"))).collect();
            let hg = get("heldout-gen").map(|s| s.parse().unwrap_or_else(|_| die("bad --heldout-gen")));
            let top = get("heldout-top").map(|s| s.parse().unwrap()).unwrap_or(3);
            let es = league::freeze(&run, &out, &gens, hg, top).unwrap_or_else(|e| die(e));
            for e in &es {
                println!("{:8} {:16} {:9} {}", e.panel, e.name, e.group, e.source);
            }
            println!("froze {} entrants into {}", es.len(), out.display());
        }
        "board" => {
            let dir = PathBuf::from(get("league").unwrap_or_else(|| die("--league required")));
            let panels_s = get("panels").unwrap_or("anchor,heldout".into());
            let panels: Vec<&str> = panels_s.split(',').collect();
            let matches: usize = get("matches").map(|s| s.parse().unwrap()).unwrap_or(20000);
            let seed: u64 = get("seed").map(|s| s.parse().unwrap()).unwrap_or(1);
            let rev: u8 = get("rev").map(|s| s.parse().unwrap()).unwrap_or(bump_sim::world::ARENA_REV);
            let threads: usize = get("threads").map(|s| s.parse().unwrap()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
            let boot: usize = get("boot").map(|s| s.parse().unwrap()).unwrap_or(30);
            let name = get("name").unwrap_or("board".into());
            let mut es: Vec<Entrant> = league::load(&dir, &panels).unwrap_or_else(|e| die(e));
            // Candidates that are not part of any panel: --extra NAME=weights.f32,...
            if let Some(x) = get("extra") {
                for item in x.split(',').filter(|s| !s.is_empty()) {
                    let (name, path) = item.split_once('=').unwrap_or_else(|| die("--extra wants NAME=path"));
                    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{path}: {e}")));
                    let w: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    let policy = if w.len() == bump_sim::attn::N_PARAMS {
                        league::Policy::Attn(w)
                    } else if w.len() == bump_sim::brain::N_PARAMS {
                        league::Policy::Mlp(w)
                    } else {
                        die(format!("{path}: {} weights fits no brain", w.len()))
                    };
                    es.push(Entrant { panel: "new".into(), name: name.into(), group: "new".into(), source: path.into(), policy });
                }
            }
            if es.len() < 2 {
                die("need at least 2 entrants");
            }
            let t0 = Instant::now();
            let games = league::play_many(&es, matches, seed, rev, 12, threads);
            let play_s = t0.elapsed().as_secs_f64();
            let b = league::board(&es, &games, boot, seed);
            let avg_len = games.iter().map(|g| g.ticks as f64).sum::<f64>() / games.len() as f64 / 60.0;

            let mut order: Vec<usize> = (0..es.len()).collect();
            order.sort_by(|&x, &y| b.win[y].total_cmp(&b.win[x]));
            println!(
                "{} entrants · {matches} matches (rev {rev}, seed {seed}) in {play_s:.1}s ({:.0}/s) · avg match {avg_len:.1}s · ratings: anchor panel mean = 1000, ±1 sd over {boot} bootstraps\n",
                es.len(),
                matches as f64 / play_s
            );
            println!("sorted by WIN rating (who takes 1st, given the lobby); FULL rates the whole finishing order, so outlasting the field counts too\n");
            println!(" #  {:16} {:8} {:>10} {:>10}  {:>5} {:>5} {:>5} {:>6} {:>5} {:>5} {:>5} {:>5} {:>6}", "name", "group", "win", "full", "place", "win%", "KOs", "dmg", "rear%", "3rd%", "shots", "acc%", "hidden");
            for (k, &i) in order.iter().enumerate() {
                let d = &b.desc[i];
                let m = d.matches.max(1.0);
                println!(
                    "{:>2}  {:16} {:8} {:>5.0} ±{:<3.0} {:>5.0} ±{:<3.0}  {:>5.2} {:>5.1} {:>5.2} {:>6.1} {:>5.0} {:>5.0} {:>5.2} {:>5.0} {:>5.1}%",
                    k + 1,
                    es[i].name,
                    es[i].group,
                    b.win[i],
                    b.win_sd[i],
                    b.rating[i],
                    b.sd[i],
                    d.place / m,
                    100.0 * d.wins / m,
                    d.kos / m,
                    d.dealt / m,
                    100.0 * d.rear / d.hits.max(1.0),
                    100.0 * d.third / d.hits.max(1.0),
                    d.shots / m,
                    100.0 * d.stuns / d.shots.max(1.0),
                    100.0 * d.hidden / d.samples.max(1.0)
                );
            }

            // Groups, and head-to-head between them (share of finishes ahead).
            let mut groups: Vec<String> = es.iter().map(|e| e.group.clone()).collect();
            groups.sort();
            groups.dedup();
            let members = |g: &str| -> Vec<usize> { (0..es.len()).filter(|&i| es[i].group == g).collect() };
            println!("\ngroup means:          win   full");
            for g in &groups {
                let m = members(g);
                let p = m.iter().map(|&i| b.win[i]).sum::<f64>() / m.len() as f64;
                let r = m.iter().map(|&i| b.rating[i]).sum::<f64>() / m.len() as f64;
                println!("  {g:10} {p:>12.0} {r:>6.0}  ({} entrants)", m.len());
            }
            let pairs = get("groups").unwrap_or("g10000:g21000,g5000:g21000,g15000:g21000,g21000:heldout,bots:g21000,heldout:new,g21000:new".into());
            println!("\nhead-to-head: share of finishes ahead (all member pairs in a lobby) · share of the wins the two groups took");
            for p in pairs.split(',') {
                let Some((x, y)) = p.split_once(':') else { continue };
                let (mx, my) = (members(x), members(y));
                if mx.is_empty() || my.is_empty() {
                    continue;
                }
                let (s, n) = league::group_ahead(&b, &my, &mx);
                let (wsh, wn) = league::group_wins(&b, &my, &mx);
                println!("  {y:>8} vs {x:<8} ahead {:5.1}% ({n} pairings) · wins {:5.1}% ({wn})", 100.0 * s, 100.0 * wsh);
            }
            let (count, top) = league::cycles(&b, 200, 0.02);
            println!("\nrock-paper-scissors triads (each leg >52%, ≥200 meetings): {count}");
            for (i, j, k, m) in top {
                println!("  {} > {} > {} > {}  (weakest leg +{:.1} pts)", es[i].name, es[j].name, es[k].name, es[i].name, 100.0 * m);
            }

            let boards = dir.join("boards");
            std::fs::create_dir_all(&boards).unwrap_or_else(|e| die(e));
            let path = boards.join(format!("{name}.json"));
            let meta = format!("\"name\":\"{name}\",\"matches\":{matches},\"seed\":{seed},\"rev\":{rev},\"panels\":\"{panels_s}\",\"avg_len_s\":{avg_len:.2}");
            league::write_json(&path, &es, &b, &meta).unwrap_or_else(|e| die(e));
            println!("\nwrote {}", path.display());
        }
        _ => die("usage: league freeze|board ... (see source header)"),
    }
}
