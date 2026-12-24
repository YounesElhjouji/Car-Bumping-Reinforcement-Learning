//! Imitation data for the attention brain, and a forward pass to check exported weights.
//!
//!   distill data --run DIR --league DIR --out DIR [--matches 400] [--seed 1] [--threads N]
//!                [--gens 19000,19500,20000,20500,21000] [--top 3]
//!                [--student W.f32 --student-seats 6]
//!       Teachers are each tribe's top champions at those generations, minus anything in
//!       the held-out panel. Every seat is recorded on the attention brain's decision
//!       ticks. With --student, that many seats are driven by the student while a
//!       teacher rides along and labels what it would have done (DAgger).
//!   distill forward --weights W.f32 --data DIR --traj K --out FILE
//!       run the Rust attention brain over recorded trajectory K, write its raw outputs
//!
//! Data (raw little-endian, described by meta.json):
//!   ego.f32  S x 30     act.f32 S x 5 (throttle, steer, turbo, item, blast as 0/1)
//!   ntok.u8  S          tok.f32 T x 15 (kind, then 14 features; pucks use 7, pickups 6)
//!   traj.u32 R x 4      (first sample, length, student-driven 0/1, match)

use bump_sim::attn::{self, AttnBrain, MAX_TOK, N_CAR, N_EGO, Obs};
use bump_sim::brain::NetBrain;
use bump_sim::evo::{Archive, mix3, splitmix};
use bump_sim::league::champions;
use bump_sim::rng::Rng;
use bump_sim::world::{ARENA_REV, Input, Recorder, World};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("distill: {msg}");
    std::process::exit(1)
}

fn read_f32(path: &Path) -> Vec<f32> {
    let b = fs::read(path).unwrap_or_else(|e| die(format!("{}: {e}", path.display())));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Ids of held-out champions (from league/panels.tsv sources ".../idHEX/...").
fn heldout_ids(league: &Path) -> HashSet<u64> {
    let tsv = fs::read_to_string(league.join("panels.tsv")).unwrap_or_else(|e| die(e));
    tsv.lines()
        .filter(|l| l.starts_with("heldout\t"))
        .filter_map(|l| l.split('\t').nth(4)?.split('/').find_map(|p| p.strip_prefix("id")).and_then(|h| u64::from_str_radix(h, 16).ok()))
        .collect()
}

struct Block {
    ego: Vec<f32>,
    act: Vec<f32>,
    ntok: Vec<u8>,
    tok: Vec<f32>,
    traj: Vec<[u32; 4]>, // first sample filled in when appended
}

fn play(teachers: &[Vec<f32>], student: Option<&Vec<f32>>, k_student: usize, seed: u64, m: usize) -> Block {
    let mut rng = Rng::new(mix3(seed, m as u64, 0xd157), 11);
    let arena = splitmix(seed ^ (m as u64).wrapping_mul(0x9e37_79b9)) & 0xffff_ffff;
    let n = 12;
    let mut w = World::new(arena, n, false, ARENA_REV);
    w.render_enabled = false;
    let mut rec = Recorder::new(n, attn::THINK_EVERY);
    let mut seats: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.below(i as u32 + 1) as usize;
        seats.swap(i, j);
    }
    let students: HashSet<usize> = if student.is_some() { seats[..k_student.min(n)].iter().copied().collect() } else { HashSet::new() };
    for i in 0..n {
        let t = &teachers[rng.below(teachers.len() as u32) as usize];
        if let (true, Some(sw)) = (students.contains(&i), student) {
            w.set_attn(i, sw.clone());
            rec.shadow[i] = Some(NetBrain::new(t.clone()));
        } else {
            w.set_net(i, t.clone());
        }
    }
    w.rec = Some(Box::new(rec));
    while !w.round_over {
        w.step();
    }
    let rec = w.rec.take().unwrap();
    let mut b = Block { ego: Vec::new(), act: Vec::new(), ntok: Vec::new(), tok: Vec::new(), traj: Vec::new() };
    for (i, tr) in rec.traj.iter().enumerate() {
        if tr.is_empty() {
            continue;
        }
        b.traj.push([0, tr.len() as u32, students.contains(&i) as u32, m as u32]);
        for (o, a) in tr {
            push_sample(&mut b, o, a);
        }
    }
    b
}

fn push_sample(b: &mut Block, o: &Obs, a: &Input) {
    b.ego.extend_from_slice(&o.ego);
    b.act.extend_from_slice(&[a.throttle, a.steer, a.turbo as u8 as f32, a.use_item as u8 as f32, a.blast as u8 as f32]);
    b.ntok.push(o.n_tok as u8);
    for t in 0..o.n_tok {
        b.tok.push(o.kind[t] as f32);
        b.tok.extend_from_slice(&o.feat[t]);
    }
}

fn write_all(w: &mut BufWriter<File>, v: &[f32]) {
    for x in v {
        w.write_all(&x.to_le_bytes()).unwrap();
    }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let cmd = v.first().cloned().unwrap_or_default();
    let mut a: HashMap<String, String> = HashMap::new();
    let mut i = 1;
    while i < v.len() {
        a.insert(v[i].trim_start_matches("--").to_string(), v.get(i + 1).cloned().unwrap_or_default());
        i += 2;
    }
    let get = |k: &str| a.get(k).cloned();
    match cmd.as_str() {
        "data" => {
            let run = PathBuf::from(get("run").unwrap_or_else(|| die("--run required")));
            let league = PathBuf::from(get("league").unwrap_or_else(|| die("--league required")));
            let out = PathBuf::from(get("out").unwrap_or_else(|| die("--out required")));
            let matches: usize = get("matches").map(|s| s.parse().unwrap()).unwrap_or(400);
            let seed: u64 = get("seed").map(|s| s.parse().unwrap()).unwrap_or(1);
            let threads: usize = get("threads").map(|s| s.parse().unwrap()).unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
            let gens: Vec<u32> = get("gens").unwrap_or("19000,19500,20000,20500,21000".into()).split(',').map(|s| s.parse().unwrap()).collect();
            let top: usize = get("top").map(|s| s.parse().unwrap()).unwrap_or(3);
            let student = get("student").map(|p| read_f32(Path::new(&p)));
            if let Some(s) = &student
                && s.len() != attn::N_PARAMS
            {
                die(format!("student has {} weights, expected {}", s.len(), attn::N_PARAMS));
            }
            let k_student: usize = get("student-seats").map(|s| s.parse().unwrap()).unwrap_or(6);

            let held = heldout_ids(&league);
            let mut ar = Archive::open(&run).unwrap_or_else(|e| die(e));
            let mut seen = HashSet::new();
            let mut teachers = Vec::new();
            for g in &gens {
                for c in champions(&mut ar, *g, top).unwrap_or_else(|e| die(e)) {
                    if !held.contains(&c.id) && seen.insert(c.id) {
                        teachers.push(c.w);
                    }
                }
            }
            eprintln!("{} teachers (gens {gens:?}, top {top} per tribe, {} held-out excluded)", teachers.len(), held.len());

            fs::create_dir_all(&out).unwrap_or_else(|e| die(e));
            let mut f_ego = BufWriter::new(File::create(out.join("ego.f32")).unwrap());
            let mut f_act = BufWriter::new(File::create(out.join("act.f32")).unwrap());
            let mut f_ntok = BufWriter::new(File::create(out.join("ntok.u8")).unwrap());
            let mut f_tok = BufWriter::new(File::create(out.join("tok.f32")).unwrap());
            let mut trajs: Vec<[u32; 4]> = Vec::new();
            let (mut samples, mut tokens) = (0u64, 0u64);
            let block = threads * 4;
            let mut done = 0;
            while done < matches {
                let end = (done + block).min(matches);
                let next = AtomicUsize::new(done);
                let mut got: Vec<(usize, Block)> = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..threads)
                        .map(|_| {
                            s.spawn(|| {
                                let mut local = Vec::new();
                                loop {
                                    let m = next.fetch_add(1, Ordering::Relaxed);
                                    if m >= end {
                                        break;
                                    }
                                    local.push((m, play(&teachers, student.as_ref(), k_student, seed, m)));
                                }
                                local
                            })
                        })
                        .collect();
                    hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
                });
                got.sort_by_key(|(m, _)| *m);
                for (_, b) in got {
                    let mut first = samples as u32;
                    for t in &b.traj {
                        trajs.push([first, t[1], t[2], t[3]]);
                        first += t[1];
                    }
                    samples += b.ntok.len() as u64;
                    tokens += b.tok.len() as u64 / 15;
                    write_all(&mut f_ego, &b.ego);
                    write_all(&mut f_act, &b.act);
                    write_all(&mut f_tok, &b.tok);
                    f_ntok.write_all(&b.ntok).unwrap();
                }
                done = end;
                eprint!("\r{done}/{matches} matches, {samples} samples");
            }
            eprintln!();
            for f in [&mut f_ego, &mut f_act, &mut f_tok] {
                f.flush().unwrap();
            }
            f_ntok.flush().unwrap();
            let mut f_traj = BufWriter::new(File::create(out.join("traj.u32")).unwrap());
            for t in &trajs {
                for x in t {
                    f_traj.write_all(&x.to_le_bytes()).unwrap();
                }
            }
            f_traj.flush().unwrap();
            let meta = format!(
                "{{\"samples\":{samples},\"tokens\":{tokens},\"trajs\":{},\"matches\":{matches},\"seed\":{seed},\"n_ego\":{N_EGO},\"tok_w\":15,\"max_tok\":{MAX_TOK},\"every\":{},\"teachers\":{},\"student\":{}}}\n",
                trajs.len(),
                attn::THINK_EVERY,
                teachers.len(),
                student.is_some()
            );
            fs::write(out.join("meta.json"), meta).unwrap();
            println!("wrote {samples} samples in {} trajectories to {}", trajs.len(), out.display());
        }
        "forward" => {
            let w = read_f32(Path::new(&get("weights").unwrap_or_else(|| die("--weights required"))));
            let dir = PathBuf::from(get("data").unwrap_or_else(|| die("--data required")));
            let k: usize = get("traj").map(|s| s.parse().unwrap()).unwrap_or(0);
            let out = get("out").unwrap_or_else(|| die("--out required"));
            let traj = fs::read(dir.join("traj.u32")).unwrap();
            let t: Vec<u32> = traj[k * 16..k * 16 + 16].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let (first, len) = (t[0] as usize, t[1] as usize);
            let ego = read_f32(&dir.join("ego.f32"));
            let ntok = fs::read(dir.join("ntok.u8")).unwrap();
            let tok = read_f32(&dir.join("tok.f32"));
            let mut off: usize = ntok[..first].iter().map(|&n| n as usize).sum::<usize>() * 15;
            let mut brain = AttnBrain::new(w);
            let mut f = BufWriter::new(File::create(&out).unwrap());
            for s in first..first + len {
                let mut o = Obs::default();
                o.ego.copy_from_slice(&ego[s * N_EGO..(s + 1) * N_EGO]);
                o.n_tok = ntok[s] as usize;
                for j in 0..o.n_tok {
                    o.kind[j] = tok[off] as u8;
                    o.feat[j].copy_from_slice(&tok[off + 1..off + 1 + N_CAR]);
                    off += 15;
                }
                let y = brain.forward(&o);
                write_all(&mut f, &y);
            }
            f.flush().unwrap();
            println!("{len} decisions of trajectory {k} -> {out}");
        }
        _ => die("usage: distill data|forward ... (see source header)"),
    }
}
