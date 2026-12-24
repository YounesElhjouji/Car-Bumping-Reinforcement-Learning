//! The league: frozen champion panels and a placement leaderboard.
//!
//! Panels are self-contained (weights copied out of the run's archive), so a
//! panel stays the same reference forever, whatever happens to the run. The
//! leaderboard plays many 12-car matches drawn at random from the entrants and
//! rates everyone from full finishing orders with a Plackett-Luce model (the
//! many-player generalisation of Bradley-Terry / Elo). On its scale a 400-point
//! gap means the stronger car finishes ahead of the weaker one 10 times in 11.

use crate::brain;
use crate::evo::{Archive, TRIBES, finish, mix3, read_lineage, splitmix};
use crate::rng::Rng;
use crate::world::{Brain, CarStats, DT, World};
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Debug)]
pub enum Policy {
    Mlp(Vec<f32>),
    Attn(Vec<f32>),
    Bot(Brain),
}

#[derive(Clone, Debug)]
pub struct Entrant {
    pub panel: String,
    pub name: String,
    pub group: String,
    /// Where it came from (run/gen/tribe/rank/id), for the record.
    pub source: String,
    pub policy: Policy,
}

impl Entrant {
    fn kind(&self) -> String {
        match &self.policy {
            Policy::Mlp(_) => "mlp".into(),
            Policy::Attn(_) => "attn".into(),
            Policy::Bot(b) => format!("bot:{b:?}"),
        }
    }
    fn weights(&self) -> Option<&[f32]> {
        match &self.policy {
            Policy::Mlp(w) | Policy::Attn(w) => Some(w),
            Policy::Bot(_) => None,
        }
    }
}

pub fn fnv_f32(w: &[f32]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for v in w {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
    }
    h
}

pub const BOTS: [Brain; 5] = [Brain::Rammer, Brain::Hunter, Brain::Flanker, Brain::Counter, Brain::Wanderer];

fn bot_from(s: &str) -> Option<Brain> {
    BOTS.iter().copied().find(|b| format!("{b:?}") == s)
}

// ---------------------------------------------------------------- champions

pub struct Champ {
    pub rank: usize,
    pub island: u8,
    pub id: u64,
    pub fitness: f32,
    pub w: Vec<f32>,
}

/// Each tribe's best `top` genomes at generation `g` (by that generation's fitness).
pub fn champions(ar: &mut Archive, g: u32, top: usize) -> io::Result<Vec<Champ>> {
    let lin = read_lineage(&ar.dir, g)?;
    let mut tribes: Vec<u8> = lin.islands.clone();
    tribes.sort_unstable();
    tribes.dedup();
    let mut out = Vec::new();
    for t in tribes {
        let mut m: Vec<usize> = (0..lin.ids.len()).filter(|&i| lin.islands[i] == t).collect();
        m.sort_by(|&x, &y| lin.fitness[y].total_cmp(&lin.fitness[x]).then(lin.ids[x].cmp(&lin.ids[y])));
        m.dedup_by_key(|i| lin.ids[*i]);
        for (r, &i) in m.iter().take(top).enumerate() {
            out.push(Champ { rank: r + 1, island: t, id: lin.ids[i], fitness: lin.fitness[i], w: ar.genome(lin.ids[i])? });
        }
    }
    Ok(out)
}

fn tribe(i: u8) -> &'static str {
    TRIBES[i as usize % TRIBES.len()]
}

/// The anchor panel (training opponents and the yardstick) and the held-out panel
/// (never used for selection: it alone decides whether something new is better).
pub fn freeze(run: &Path, out: &Path, anchor_gens: &[u32], heldout_gen: Option<u32>, heldout_top: usize) -> io::Result<Vec<Entrant>> {
    let mut ar = Archive::open(run)?;
    let run_name = run.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let mut es = Vec::new();
    let mut taken = std::collections::HashSet::new();
    for &g in anchor_gens {
        for c in champions(&mut ar, g, 1)? {
            taken.insert(c.id);
            es.push(Entrant {
                panel: "anchor".into(),
                name: format!("{}-g{}k", tribe(c.island), g / 1000),
                group: format!("g{g}"),
                source: format!("{run_name}/gen{g}/{}/rank{}/id{:x}/fit{:.1}", tribe(c.island), c.rank, c.id, c.fitness),
                policy: Policy::Mlp(c.w),
            });
        }
    }
    for b in BOTS {
        es.push(Entrant { panel: "anchor".into(), name: format!("BOT-{}", format!("{b:?}").to_uppercase()), group: "bots".into(), source: "scripted".into(), policy: Policy::Bot(b) });
    }
    let hg = heldout_gen.or(ar.latest_gen()).ok_or_else(|| io::Error::other("run has no generations"))?;
    for c in champions(&mut ar, hg, heldout_top + anchor_gens.len())? {
        if taken.contains(&c.id) || es.iter().filter(|e| e.panel == "heldout" && e.name.starts_with(tribe(c.island))).count() >= heldout_top {
            continue;
        }
        taken.insert(c.id);
        let k = es.iter().filter(|e| e.panel == "heldout" && e.name.starts_with(tribe(c.island))).count() + 1;
        es.push(Entrant {
            panel: "heldout".into(),
            name: format!("{}-h{}", tribe(c.island), k),
            group: "heldout".into(),
            source: format!("{run_name}/gen{hg}/{}/rank{}/id{:x}/fit{:.1}", tribe(c.island), c.rank, c.id, c.fitness),
            policy: Policy::Mlp(c.w),
        });
    }
    save(out, &es)?;
    Ok(es)
}

/// league/panels.tsv plus one raw little-endian f32 file per network.
pub fn save(out: &Path, es: &[Entrant]) -> io::Result<()> {
    fs::create_dir_all(out.join("genomes"))?;
    let mut tsv = String::from("panel\tname\tgroup\tkind\tsource\tfile\tfnv\n");
    for e in es {
        let (file, h) = match e.weights() {
            Some(w) => {
                let f = format!("genomes/{}.f32", e.name);
                let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
                fs::write(out.join(&f), bytes)?;
                (f, format!("{:08x}", fnv_f32(w)))
            }
            None => ("-".into(), "-".into()),
        };
        tsv += &format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\n", e.panel, e.name, e.group, e.kind(), e.source, file, h);
    }
    fs::write(out.join("panels.tsv"), tsv)
}

pub fn load(dir: &Path, panels: &[&str]) -> io::Result<Vec<Entrant>> {
    let tsv = fs::read_to_string(dir.join("panels.tsv"))?;
    let mut es = Vec::new();
    for line in tsv.lines().skip(1) {
        let c: Vec<&str> = line.split('\t').collect();
        if c.len() < 7 || !panels.contains(&c[0]) {
            continue;
        }
        let policy = if let Some(b) = c[3].strip_prefix("bot:") {
            Policy::Bot(bot_from(b).ok_or_else(|| io::Error::other(format!("unknown bot {b}")))?)
        } else {
            let bytes = fs::read(dir.join(c[5]))?;
            let w: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            if format!("{:08x}", fnv_f32(&w)) != c[6] {
                return Err(io::Error::other(format!("{}: weights do not match their recorded hash", c[1])));
            }
            match c[3] {
                "mlp" if w.len() == brain::N_PARAMS => Policy::Mlp(w),
                "attn" if w.len() == crate::attn::N_PARAMS => Policy::Attn(w),
                k => return Err(io::Error::other(format!("{}: bad kind {k} or weight count {}", c[1], w.len()))),
            }
        };
        es.push(Entrant { panel: c[0].into(), name: c[1].into(), group: c[2].into(), source: c[4].into(), policy });
    }
    Ok(es)
}

// ---------------------------------------------------------------- matches

pub struct Seat {
    pub who: usize,
    pub place: u32,
    pub kos: u32,
    pub dealt: f32,
    pub stats: CarStats,
}

pub struct Played {
    pub seed: u32,
    pub ticks: u32,
    pub seats: Vec<Seat>,
}

/// Match `m` of a board: which entrants (distinct) sit where, and the arena seed.
pub fn draw(seed: u64, m: usize, n_entrants: usize, cars: usize) -> (u32, Vec<usize>) {
    let mut rng = Rng::new(mix3(seed, m as u64, 0x1ea9), 7);
    let mut pool: Vec<usize> = (0..n_entrants).collect();
    let k = cars.min(n_entrants);
    for i in 0..k {
        let j = i + rng.below((n_entrants - i) as u32) as usize;
        pool.swap(i, j);
    }
    pool.truncate(k);
    ((splitmix(seed ^ (m as u64).wrapping_mul(0x9e37_79b9)) & 0xffff_ffff) as u32, pool)
}

pub fn play(es: &[Entrant], arena_seed: u32, seats: &[usize], rev: u8) -> Played {
    let mut w = World::new(arena_seed as u64, seats.len(), false, rev);
    w.render_enabled = false;
    for (s, &e) in seats.iter().enumerate() {
        match &es[e].policy {
            Policy::Mlp(g) => w.set_net(s, g.clone()),
            Policy::Attn(g) => w.set_attn(s, g.clone()),
            Policy::Bot(b) => w.cars[s].brain = *b,
        }
    }
    while !w.round_over {
        w.step();
    }
    let r = finish(&w);
    Played {
        seed: arena_seed,
        ticks: w.tick,
        seats: seats.iter().zip(r.cars).map(|(&e, c)| Seat { who: e, place: c.place, kos: c.kos, dealt: c.dealt, stats: c.stats }).collect(),
    }
}

pub fn play_many(es: &[Entrant], matches: usize, seed: u64, rev: u8, cars: usize, threads: usize) -> Vec<Played> {
    let next = AtomicUsize::new(0);
    let parts: Vec<Vec<(usize, Played)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let m = next.fetch_add(1, Ordering::Relaxed);
                        if m >= matches {
                            break;
                        }
                        let (arena, seats) = draw(seed, m, es.len(), cars);
                        local.push((m, play(es, arena, &seats, rev)));
                    }
                    local
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker panicked")).collect()
    });
    let mut all: Vec<(usize, Played)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|(m, _)| *m);
    all.into_iter().map(|(_, p)| p).collect()
}

// ---------------------------------------------------------------- ratings

/// Plackett-Luce strengths by Hunter's MM algorithm, with one virtual win and one
/// virtual loss against a strength-1 dummy per entrant (keeps never-winners finite).
/// `pick` selects which matches count (for bootstrapping); `top` limits each
/// finishing order to its first places (`top` = 3: only the podium counts, so
/// outlasting the field without winning earns little). Returns log10 strengths.
pub fn plackett_luce(n: usize, games: &[Played], pick: &[usize], top: usize) -> Vec<f64> {
    let orders: Vec<Vec<usize>> = pick
        .iter()
        .map(|&g| {
            let mut s: Vec<&Seat> = games[g].seats.iter().collect();
            s.sort_by_key(|x| x.place);
            s.iter().map(|x| x.who).collect()
        })
        .collect();
    let mut wins = vec![1.0f64; n];
    for o in &orders {
        for &i in &o[..(o.len() - 1).min(top)] {
            wins[i] += 1.0;
        }
    }
    let mut gamma = vec![1.0f64; n];
    let mut suffix = Vec::new();
    for _ in 0..2000 {
        let mut denom: Vec<f64> = gamma.iter().map(|g| 2.0 / (g + 1.0)).collect();
        for o in &orders {
            suffix.clear();
            suffix.resize(o.len(), 0.0);
            let mut acc = 0.0;
            for r in (0..o.len()).rev() {
                acc += gamma[o[r]];
                suffix[r] = acc;
            }
            let mut cum = 0.0;
            for r in 0..o.len() {
                if r + 1 < o.len() && r < top {
                    cum += 1.0 / suffix[r];
                }
                denom[o[r]] += cum;
            }
        }
        let mut next: Vec<f64> = (0..n).map(|i| wins[i] / denom[i]).collect();
        let lg = next.iter().map(|g| g.ln()).sum::<f64>() / n as f64;
        for g in &mut next {
            *g /= lg.exp();
        }
        let delta = next.iter().zip(&gamma).map(|(a, b)| (a.ln() - b.ln()).abs()).fold(0.0, f64::max);
        gamma = next;
        if delta < 1e-10 {
            break;
        }
    }
    gamma.iter().map(|g| g.log10()).collect()
}

// ---------------------------------------------------------------- board

pub struct Board {
    /// Full finishing order (outlasting the field counts) and winner-only: who
    /// takes 1st given who else was in the lobby. Last car standing is the game,
    /// so the win rating is the headline; the full rating rewards mere survival
    /// (a fight-dodging bot tops it while winning 4% of matches).
    pub rating: Vec<f64>,
    pub sd: Vec<f64>,
    pub win: Vec<f64>,
    pub win_sd: Vec<f64>,
    /// wins_with[i][j]: matches i won with j in the lobby.
    pub wins_with: Vec<Vec<u32>>,
    pub ahead: Vec<Vec<u32>>,
    pub meet: Vec<Vec<u32>>,
    pub desc: Vec<Desc>,
}

/// Per-entrant averages: how it plays, not just how well.
#[derive(Default, Clone)]
pub struct Desc {
    pub matches: f64,
    pub place: f64,
    pub wins: f64,
    pub kos: f64,
    pub dealt: f64,
    pub taken: f64,
    pub hits: f64,
    pub rear: f64,
    pub third: f64,
    pub shots: f64,
    pub stuns: f64,
    pub shield_s: f64,
    pub blasts: f64,
    pub blast_t: f64,
    pub pushed: f64,
    pub fell: f64,
    pub hidden: f64,
    pub samples: f64,
    pub pickups: f64,
    pub alive_s: f64,
}

/// Ratings on the anchor-mean-1000 scale with a bootstrap error bar.
fn rate(es: &[Entrant], games: &[Played], boot: usize, seed: u64, top: usize) -> (Vec<f64>, Vec<f64>) {
    let n = es.len();
    let all: Vec<usize> = (0..games.len()).collect();
    let base = plackett_luce(n, games, &all, top);
    let mut sums = vec![0.0f64; n];
    let mut sq = vec![0.0f64; n];
    let mut rng = Rng::new(seed ^ 0xb007, 3);
    for _ in 0..boot {
        let pick: Vec<usize> = (0..games.len()).map(|_| rng.below(games.len() as u32) as usize).collect();
        let r = plackett_luce(n, games, &pick, top);
        for i in 0..n {
            sums[i] += r[i];
            sq[i] += r[i] * r[i];
        }
    }
    let sd: Vec<f64> = (0..n)
        .map(|i| if boot > 1 { 400.0 * ((sq[i] / boot as f64) - (sums[i] / boot as f64).powi(2)).max(0.0).sqrt() } else { 0.0 })
        .collect();
    let anchors: Vec<usize> = (0..n).filter(|&i| es[i].panel == "anchor").collect();
    let off = if anchors.is_empty() { 0.0 } else { anchors.iter().map(|&i| base[i]).sum::<f64>() / anchors.len() as f64 };
    (base.iter().map(|r| 1000.0 + 400.0 * (r - off)).collect(), sd)
}

pub fn board(es: &[Entrant], games: &[Played], boot: usize, seed: u64) -> Board {
    let n = es.len();
    let (rating, sd) = rate(es, games, boot, seed, usize::MAX);
    let (win, win_sd) = rate(es, games, boot, seed, 1);
    let mut wins_with = vec![vec![0u32; n]; n];

    let mut ahead = vec![vec![0u32; n]; n];
    let mut meet = vec![vec![0u32; n]; n];
    let mut desc = vec![Desc::default(); n];
    for g in games {
        for a in &g.seats {
            for b in &g.seats {
                if a.who != b.who {
                    meet[a.who][b.who] += 1;
                    if a.place < b.place {
                        ahead[a.who][b.who] += 1;
                    }
                    if a.place == 1 {
                        wins_with[a.who][b.who] += 1;
                    }
                }
            }
            let d = &mut desc[a.who];
            let s = &a.stats;
            d.matches += 1.0;
            d.place += a.place as f64;
            d.wins += (a.place == 1) as u32 as f64;
            d.kos += a.kos as f64;
            d.dealt += a.dealt as f64;
            d.taken += s.taken as f64;
            d.hits += s.hits as f64;
            d.rear += s.rear_hits as f64;
            d.third += s.third_party as f64;
            d.shots += s.shots as f64;
            d.stuns += s.stuns as f64;
            d.shield_s += s.shield_ticks as f64 * DT as f64;
            d.blasts += s.blasts as f64;
            d.blast_t += s.blast_time as f64;
            d.pushed += s.pushed_out as f64;
            d.fell += s.fell as f64;
            d.hidden += s.hidden as f64;
            d.samples += s.samples as f64;
            d.pickups += s.pickups as f64;
            d.alive_s += s.alive_ticks as f64 * DT as f64;
        }
    }
    Board { rating, sd, win, win_sd, wins_with, ahead, meet, desc }
}

/// Share of head-to-head finishes A won against B, summed over two groups of entrants.
pub fn group_ahead(b: &Board, a: &[usize], c: &[usize]) -> (f64, u64) {
    let (mut w, mut t) = (0u64, 0u64);
    for &i in a {
        for &j in c {
            w += b.ahead[i][j] as u64;
            t += b.meet[i][j] as u64;
        }
    }
    (if t > 0 { w as f64 / t as f64 } else { f64::NAN }, t)
}

/// Of the wins either group took while the other was in the lobby, the share A took.
pub fn group_wins(b: &Board, a: &[usize], c: &[usize]) -> (f64, u64) {
    let (mut wa, mut wc) = (0u64, 0u64);
    for &i in a {
        for &j in c {
            wa += b.wins_with[i][j] as u64;
            wc += b.wins_with[j][i] as u64;
        }
    }
    (if wa + wc > 0 { wa as f64 / (wa + wc) as f64 } else { f64::NAN }, wa + wc)
}

/// Rock-paper-scissors triads: i beats j, j beats k, k beats i (each with at least
/// `min_meet` meetings and a margin past 50%). Returns (count, strongest few).
pub fn cycles(b: &Board, min_meet: u32, margin: f64) -> (usize, Vec<(usize, usize, usize, f64)>) {
    let n = b.rating.len();
    let beats = |i: usize, j: usize| -> Option<f64> {
        let m = b.meet[i][j];
        if m < min_meet {
            return None;
        }
        let p = b.ahead[i][j] as f64 / m as f64;
        (p > 0.5 + margin).then_some(p - 0.5)
    };
    let mut found = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let Some(a) = beats(i, j) else { continue };
            for k in 0..n {
                if i < j && i < k {
                    if let (Some(bb), Some(c)) = (beats(j, k), beats(k, i)) {
                        found.push((i, j, k, a.min(bb).min(c)));
                    }
                }
            }
        }
    }
    found.sort_by(|x, y| y.3.total_cmp(&x.3));
    let count = found.len();
    found.truncate(5);
    (count, found)
}

pub fn write_json(path: &Path, es: &[Entrant], b: &Board, meta: &str) -> io::Result<()> {
    let mut f = io::BufWriter::new(fs::File::create(path)?);
    write!(f, "{{{meta},\"entrants\":[")?;
    for (i, e) in es.iter().enumerate() {
        let d = &b.desc[i];
        let m = d.matches.max(1.0);
        write!(
            f,
            "{}{{\"name\":\"{}\",\"panel\":\"{}\",\"group\":\"{}\",\"kind\":\"{}\",\"source\":\"{}\",\"rating\":{:.1},\"sd\":{:.1},\"win_rating\":{:.1},\"win_sd\":{:.1},\"matches\":{},\"place\":{:.3},\"win\":{:.4},\"kos\":{:.3},\"dealt\":{:.2},\"taken\":{:.2},\"hits\":{:.3},\"rear_share\":{:.4},\"third_party_share\":{:.4},\"shots\":{:.3},\"stuns\":{:.3},\"puck_acc\":{:.4},\"shield_s\":{:.3},\"blasts\":{:.3},\"blast_t\":{:.2},\"pushed_out\":{:.4},\"fell\":{:.4},\"hidden\":{:.4},\"pickups\":{:.3},\"alive_s\":{:.2}}}",
            if i > 0 { "," } else { "" },
            e.name,
            e.panel,
            e.group,
            e.kind(),
            e.source,
            b.rating[i],
            b.sd[i],
            b.win[i],
            b.win_sd[i],
            d.matches,
            d.place / m,
            d.wins / m,
            d.kos / m,
            d.dealt / m,
            d.taken / m,
            d.hits / m,
            d.rear / d.hits.max(1.0),
            d.third / d.hits.max(1.0),
            d.shots / m,
            d.stuns / m,
            d.stuns / d.shots.max(1.0),
            d.shield_s / m,
            d.blasts / m,
            d.blast_t / d.blasts.max(1.0),
            d.pushed / m,
            d.fell / m,
            d.hidden / d.samples.max(1.0),
            d.pickups / m,
            d.alive_s / m
        )?;
    }
    write!(f, "],\"ahead\":[")?;
    for (i, row) in b.ahead.iter().enumerate() {
        let cells: Vec<String> = row.iter().zip(&b.meet[i]).map(|(a, m)| format!("[{a},{m}]")).collect();
        write!(f, "{}[{}]", if i > 0 { "," } else { "" }, cells.join(","))?;
    }
    writeln!(f, "]}}")?;
    f.flush()
}
