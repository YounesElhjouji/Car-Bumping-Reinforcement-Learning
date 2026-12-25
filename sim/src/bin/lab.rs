//! Body lab: random bodies, one dumb driver, six jobs. Is the design space any good?
//!   lab atlas [--n 3000] [--seed 1] [--threads 8]     three spaces compared; best body per job
//!   lab film SEED JOB                                 best run of that body at that job, as JSON
use bump_sim::body::*;
use bump_sim::math::*;
use bump_sim::rng::Rng;
use core::f32::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const JOBS: [&str; 6] = ["agile", "carry", "tow", "snag", "block", "joust"];

#[derive(Clone, Copy, Debug)]
struct Cfg {
    x: f32,
    y: f32,
    ang: f32,
    /// 0: hold A, 1: hold B, 2: switch on touch, 3/4: one channel on touch.
    pol: u8,
    act: f32,
}

fn steer_to(c: &Rb, p: V2, thr: f32, back: bool) -> Drive {
    let f = if back { -c.fwd() } else { c.fwd() };
    let d = (p - c.pos).norm_or(f);
    let e = atan2(f.cross(d), f.dot(d));
    let s = (e * 2.2).clamp(-1.0, 1.0);
    let ease = if e.abs() > 1.2 { 0.35 } else { 1.0 };
    Drive { throttle: if back { -thr } else { thr } * ease, steer: if back { -s } else { s }, sw: [false; 2] }
}

/// The rival: heads for its goal; when stuck it backs off and tries to drive round, one side then the other.
#[derive(Clone, Copy)]
struct Rival {
    stuck: f32,
    side: f32,
    back: f32,
    round: f32,
}
const RIVAL: Rival = Rival { stuck: 0.0, side: 1.0, back: 0.0, round: 0.0 };
impl Rival {
    fn go(&mut self, c: &Rb, goal: V2) -> Drive {
        let dt = 1.0 / 60.0;
        if self.back > 0.0 {
            self.back -= dt;
            let mut d = steer_to(c, goal, 1.0, false);
            d.throttle = -1.0;
            d.steer = self.side;
            return d;
        }
        if self.round > 0.0 {
            self.round -= dt;
            return steer_to(c, c.pos + V2::new(4.0, -6.0 * self.side), 1.0, false);
        }
        self.stuck = if c.vel.len() < 1.2 { self.stuck + dt } else { 0.0 };
        if self.stuck > 0.5 {
            *self = Rival { stuck: 0.0, side: -self.side, back: 0.8, round: 0.8 };
        }
        steer_to(c, goal, 1.0, false)
    }
}

fn sw(pol: u8, touched: bool) -> [bool; 2] {
    match pol {
        0 => [false, false],
        1 => [true, true],
        2 => [touched, touched],
        3 => [touched, false],
        _ => [false, touched],
    }
}

type Rec<'a> = Option<&'a mut dyn FnMut(&Lab)>;

fn curve(s: f32) -> V2 {
    V2::new(s, 5.0 * sin(s / 5.5))
}

fn run(g: &Genome, job: usize, c: Cfg, mut rec: Rec) -> f32 {
    let mut lab = Lab::default();
    let mut touched = false;
    let mut t_touch = 0.0f32;
    let mut snap = |lab: &Lab| {
        if let Some(r) = rec.as_mut() {
            r(lab)
        }
    };
    match job {
        0 => {
            lab.rbs.push(g.build(V2::ZERO, 0.0));
            let way = [V2::new(11.0, 5.0), V2::new(21.0, -5.0), V2::new(31.0, 5.0), V2::new(42.0, -3.0), V2::new(30.0, -9.0)];
            let mut k = 0;
            while lab.t < 14.0 && k < way.len() {
                let mut d = steer_to(&lab.rbs[0], way[k], 1.0, false);
                d.sw = sw(c.pol, false);
                lab.rbs[0].drive = d;
                lab.step();
                snap(&lab);
                if (lab.rbs[0].pos - way[k]).len() < 2.2 {
                    k += 1;
                }
            }
            if k == way.len() { 14.0 - lab.t } else { 0.0 }
        }
        1 => {
            // Push a gem down an S-bend and in through a vault mouth at the end.
            let end = 34.0;
            let e = curve(end);
            lab.rbs.push(g.build(V2::new(-1.0, 0.0), 0.75));
            lab.rbs.push(Rb::loot(V2::from_angle(0.75) * (g.half + g.r + 0.9), 0.7, 0.6, 4.5));
            lab.rbs.push(Rb::walls(&[(e + V2::new(0.0, 2.95), e + V2::new(0.0, 12.0), 0.45), (e - V2::new(0.0, 2.95), e - V2::new(0.0, 12.0), 0.45)]));
            let (mut prog, mut s) = (0.0f32, 0.0f32);
            while lab.t < 9.0 {
                let gem = lab.rbs[1].pos;
                while s < 44.0 && (curve(s + 0.2) - gem).len2() < (curve(s) - gem).len2() {
                    s += 0.2;
                }
                if (curve(s) - gem).len() < 3.0 {
                    prog = prog.max(s);
                }
                let me = &lab.rbs[0];
                if (me.pos - gem).len() > 6.0 || prog > end + 4.0 {
                    break;
                }
                let mut sm = 0.0;
                while sm < 44.0 && (curve(sm + 0.3) - me.pos).len2() < (curve(sm) - me.pos).len2() {
                    sm += 0.3;
                }
                let aim = if sm + 4.5 > end { V2::new(curve(sm + 4.5).x, e.y) } else { curve(sm + 4.5) };
                let mut d = steer_to(me, aim, 0.75, false);
                d.sw = sw(c.pol, touched);
                lab.rbs[0].drive = d;
                lab.step();
                snap(&lab);
                touched |= lab.touching.contains(&(0, 1));
            }
            prog.min(end + 4.0)
        }
        2 => {
            // The Core is out there; home is behind you. Fetch it, alone.
            let tail = c.ang != 0.0;
            lab.rbs.push(g.build(V2::new(-7.0, c.y), if tail { PI } else { 0.0 }));
            lab.rbs.push(Rb::loot(V2::ZERO, 1.55, 4.0, 6.0));
            while lab.t < 9.0 {
                let pull = touched && lab.t - t_touch > 0.35;
                let me = &lab.rbs[0];
                let goal = if pull { V2::new(-60.0, 0.0) } else { V2::new(10.0, c.y) };
                let mut d = steer_to(me, goal, if pull { 1.0 } else { 0.4 }, pull != tail);
                d.sw = sw(c.pol, touched);
                lab.rbs[0].drive = d;
                lab.step();
                snap(&lab);
                if !touched && lab.touching.contains(&(0, 1)) {
                    touched = true;
                    t_touch = lab.t;
                }
            }
            (-lab.rbs[1].pos.x).max(0.0)
        }
        3 | 4 => {
            // A rival drives by (3) or in through the mouth (4). Hold it up.
            let wall = job == 4;
            lab.rbs.push(g.build(V2::new(c.x, c.y), c.ang));
            lab.rbs.push(Genome::plain().build(V2::new(-10.0, 0.0), 0.0));
            if wall {
                lab.rbs.push(Genome::plain().build(V2::new(-14.0, 0.0), 0.0));
                lab.rbs.push(Rb::walls(&[(V2::new(0.0, 2.95), V2::new(0.0, 16.0), 0.45), (V2::new(0.0, -2.95), V2::new(0.0, -16.0), 0.45)]));
            }
            let mut rs = [RIVAL, Rival { side: -1.0, ..RIVAL }];
            let goal = V2::new(60.0, 0.0);
            let nr = if wall { 2 } else { 1 };
            while lab.t < 12.0 && (1..=nr).all(|k| lab.rbs[k].pos.x < 8.0) {
                for k in 1..=nr {
                    let aim = if wall && lab.rbs[k].pos.x < -1.5 { V2::new(1.0, 0.0) } else { goal };
                    let dr = rs[k - 1].go(&lab.rbs[k], aim);
                    lab.rbs[k].drive = dr;
                }
                lab.rbs[0].drive = Drive { throttle: if touched { c.act } else { 0.0 }, steer: 0.0, sw: sw(c.pol, touched) };
                lab.step();
                snap(&lab);
                touched |= lab.touching.contains(&(0, 1));
            }
            if wall { lab.t } else { lab.t - 1.55 }
        }
        _ => {
            lab.rbs.push(g.build(V2::new(-8.0, c.y), 0.0));
            lab.rbs.push(Genome::plain().build(V2::new(8.0, 0.0), if c.x > 0.0 { PI } else { PI * 0.5 }));
            while lab.t < 2.5 {
                let to = lab.rbs[1].pos + lab.rbs[1].vel * 0.2;
                let mut d = steer_to(&lab.rbs[0], to, 1.0, false);
                d.sw = sw(c.pol, touched);
                lab.rbs[0].drive = d;
                let me = lab.rbs[0].pos;
                lab.rbs[1].drive = steer_to(&lab.rbs[1], me, 1.0, false);
                lab.step();
                snap(&lab);
                touched |= lab.touching.contains(&(0, 1));
            }
            lab.rbs[0].dealt - lab.rbs[0].taken
        }
    }
}

fn cfgs(g: &Genome, job: usize) -> Vec<Cfg> {
    let pols: &[u8] = if g.genes.iter().all(|x| x.joint == Joint::Weld) { &[0] } else { &[0, 1, 2, 3, 4] };
    let mut v = vec![];
    for &pol in pols {
        let c = Cfg { x: 0.0, y: 0.0, ang: 0.0, pol, act: 0.0 };
        match job {
            0 => {
                if pol < 2 {
                    v.push(c)
                }
            }
            1 => v.push(c),
            2 => {
                for ang in [0.0, PI] {
                    for y in [0.0, 1.3, -1.3] {
                        v.push(Cfg { y, ang, ..c })
                    }
                }
            }
            3 => {
                for ang in [0.0, PI * 0.5, PI] {
                    for y in [g.r + 1.5, -g.r - 1.5] {
                        for act in [0.0, 0.6] {
                            v.push(Cfg { y, ang, act, ..c })
                        }
                    }
                }
            }
            4 => {
                for ang in [0.0, PI * 0.5, PI] {
                    for x in [1.0, 2.6] {
                        v.push(Cfg { x, ang, ..c })
                    }
                }
            }
            _ => {
                for x in [1.0, -1.0] {
                    v.push(Cfg { x, ..c })
                }
            }
        }
    }
    v
}

/// One gem, two cars, a home behind each. +1 = all the way to a's home, -1 = to b's.
fn duel(a: &Genome, pa: u8, b: &Genome, pb: u8, seed: usize, mut rec: Rec) -> f32 {
    let mut lab = Lab::default();
    if seed < 12 {
        let y = [0.0, 1.6, -1.6, 3.0, -3.0, 0.8][seed % 6];
        lab.rbs.push(a.build(V2::new(-9.0, y), 0.0));
        lab.rbs.push(b.build(V2::new(9.0, -y), PI));
    } else {
        // Seeds from 1000 up: random starts, each side on its own (odd = the Core).
        let mut rng = Rng::new(seed as u64 / 2, 31);
        let mut u = |k: f32| (rng.f32() * 2.0 - 1.0) * k;
        lab.rbs.push(a.build(V2::new(-9.0 + u(2.0), u(4.0)), u(0.8)));
        lab.rbs.push(b.build(V2::new(9.0 + u(2.0), u(4.0)), PI + u(0.8)));
    }
    let core = if seed < 12 { seed >= 6 } else { seed % 2 == 1 };
    lab.rbs.push(if core { Rb::loot(V2::ZERO, 1.55, 4.0, 6.0) } else { Rb::loot(V2::ZERO, 0.7, 0.6, 4.5) });
    lab.rbs.push(Rb::walls(&[(V2::new(-20.0, 10.0), V2::new(20.0, 10.0), 0.4), (V2::new(-20.0, -10.0), V2::new(20.0, -10.0), 0.4)]));
    let homes = [V2::new(-17.0, 0.0), V2::new(17.0, 0.0)];
    let mut out = [0.0f32; 2];
    let mut held = [9.0f32; 2];
    // How long each has had hold of it (forgets slowly when contact is lost).
    let mut grip = [0.0f32; 2];
    while lab.t < 14.0 {
        let gem = lab.rbs[2].pos;
        for k in 0..2 {
            let (me, ot) = (&lab.rbs[k], &lab.rbs[1 - k]);
            let g = if k == 0 { a } else { b };
            let home = (homes[k] - gem).norm_or(V2::new(1.0, 0.0));
            let to = gem - me.pos;
            let lined = to.norm_or(home).dot(home);
            let front = g.half + g.r;
            // Style: 0 push it home, 1/2 grab it with the nose/tail and pull, 3 hunt the rival first.
            let style = if k == 0 { pa } else { pb } / 3;
            let mut d = if out[k] > 0.0 {
                Drive::default()
            } else if style == 3 && out[1 - k] <= 0.0 && (ot.pos - gem).len() < 9.0 {
                steer_to(me, ot.pos + ot.vel * 0.25, 1.0, false)
            } else if style == 1 || style == 2 {
                let tail = style == 2;
                if grip[k] > 0.3 {
                    steer_to(me, homes[k], 1.0, !tail)
                } else {
                    steer_to(me, gem, if to.len() < front + 3.0 { 0.5 } else { 1.0 }, tail)
                }
            } else if (ot.pos - gem).len() < 3.2 && to.len() > 5.0 {
                // They have it: go for the car.
                steer_to(me, ot.pos + ot.vel * 0.3, 1.0, false)
            } else if lined > 0.75 && to.len() < front + 4.0 {
                steer_to(me, gem + home * 1.5, 0.9, false)
            } else {
                // Round to the far side of it.
                let far = gem - home * (front + 1.6);
                let side = if home.cross(me.pos - gem) >= 0.0 { 1.0 } else { -1.0 };
                let way = if lined < 0.2 { gem + home.perp() * (side * (front + 1.4)) } else { far };
                steer_to(me, way, 0.9, false)
            };
            d.sw = sw(if k == 0 { pa } else { pb } % 3, if style == 1 || style == 2 { grip[k] > 0.0 } else { held[k] < 1.5 });
            lab.rbs[k].drive = d;
        }
        lab.step();
        if let Some(f) = rec.as_mut() {
            f(&lab)
        }
        for k in 0..2 {
            held[k] += 1.0 / 60.0;
            let near = (lab.rbs[2].pos - lab.rbs[k].pos).len() < lab.rbs[k].reach + 1.8;
            if lab.touching.contains(&(k, 2)) { grip[k] = (grip[k] + 1.0 / 60.0).min(1.0); } else if !near { grip[k] = 0.0; }
            if lab.touching.iter().any(|&(i, j)| (i == k && j < 3) || (j == k && i < 3)) {
                held[k] = 0.0;
            }
            // Wrecked: out for four seconds, as in the real game.
            if lab.rbs[k].taken >= 100.0 {
                lab.rbs[k].taken = 0.0;
                out[k] = 4.0;
            }
            out[k] -= 1.0 / 60.0;
        }
        if lab.rbs[2].pos.x.abs() > 16.5 {
            break;
        }
    }
    (-lab.rbs[2].pos.x / 16.5).clamp(-1.0, 1.0)
}

/// Best run (the driver may pick the approach and the switch, never the body).
fn best(g: &Genome, job: usize) -> (f32, Cfg) {
    let cs = cfgs(g, job);
    if job == 5 {
        // Head-on and side-on both count: mean over the two, best switch policy.
        return cs.chunks(2).map(|p| (p.iter().map(|&c| run(g, job, c, None)).sum::<f32>() / 2.0, p[0])).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
    }
    cs.into_iter().map(|c| (run(g, job, c, None), c)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
}

fn all(g: &Genome) -> [f32; 6] {
    core::array::from_fn(|j| best(g, j).0)
}

fn body(seed: u64) -> Genome {
    Genome::random(&mut Rng::new(seed, 0xb0d1))
}

fn par<R: Send>(n: usize, th: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let mut v: Vec<(usize, R)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..th).map(|_| s.spawn(|| {
            let mut l = vec![];
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n { return l; }
                l.push((i, f(i)));
            }
        })).collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    v.sort_by_key(|x| x.0);
    v.into_iter().map(|x| x.1).collect()
}

fn genome_json(g: &Genome) -> String {
    let gs: Vec<String> = g.genes.iter().map(|x| format!("{{\"root\":{},\"at\":{:.3},\"len\":{:.3},\"a\":{:.3},\"b\":{:.3},\"joint\":\"{:?}\",\"skin\":\"{:?}\",\"trig\":\"{:?}\",\"mirror\":{}}}", x.root, x.at, x.len, x.a, x.b, x.joint, x.skin, x.trig, x.mirror)).collect();
    format!("{{\"half\":{:.3},\"r\":{:.3},\"genes\":[{}]}}", g.half, g.r, gs.join(","))
}

/// Reads back what genome_json writes (nothing more general).
fn parse(s: &str) -> Genome {
    let f = |t: &str, k: &str| -> String {
        let i = t.find(&format!("\"{k}\":")).unwrap() + k.len() + 3;
        t[i..].trim_start_matches('"').chars().take_while(|c| !",}]\"".contains(*c)).collect()
    };
    let n = |t: &str, k: &str| f(t, k).parse::<f32>().unwrap();
    let mut g = Genome { half: n(s, "half"), r: n(s, "r"), genes: vec![] };
    for t in s.split("{\"root\"").skip(1) {
        let t = format!("{{\"root\"{t}");
        g.genes.push(Gene {
            root: n(&t, "root") as i8, at: n(&t, "at"), len: n(&t, "len"), a: n(&t, "a"), b: n(&t, "b"),
            joint: match f(&t, "joint").as_str() { "Weld" => Joint::Weld, "Motor" => Joint::Motor, _ => Joint::Snap },
            skin: match f(&t, "skin").as_str() { "Steel" => Skin::Steel, "Rubber" => Skin::Rubber, "Barb" => Skin::Barb, _ => Skin::Slick },
            trig: match f(&t, "trig").as_str() { "Brain(0)" => Trig::Brain(0), "Brain(1)" => Trig::Brain(1), _ => Trig::Touch },
            mirror: f(&t, "mirror") == "true",
            from: -1,
        });
    }
    g
}

fn main() {
    let av: Vec<String> = std::env::args().skip(1).collect();
    let num = |k: &str, d: usize| av.iter().position(|a| a == k).map(|i| av[i + 1].parse().unwrap()).unwrap_or(d);
    match av.first().map(|s| s.as_str()) {
        Some("atlas") => {
            let (n, seed, th) = (num("--n", 3000), num("--seed", 1) as u64, num("--threads", 8));
            let t0 = std::time::Instant::now();
            let plain = all(&Genome::plain());
            println!("{:<22}{}", "", JOBS.map(|j| format!("{j:>9}")).join(""));
            println!("{:<22}{}", "plain car", plain.map(|x| format!("{x:>9.1}")).join(""));
            let mut full = vec![];
            for (name, f) in [("hull shape only", 0), ("+ fixed parts", 1), ("+ joints that switch", 2)] {
                let rs = par(n, th, |i| {
                    let g = body(seed * 1_000_000 + i as u64);
                    let g = match f { 0 => g.bare(), 1 => g.frozen(), _ => g };
                    all(&g)
                });
                for (lab, q) in [("median", 0.5), ("top 1%", 0.99), ("best", 1.0)] {
                    let row: Vec<String> = (0..6).map(|j| {
                        let mut v: Vec<f32> = rs.iter().map(|r| r[j]).collect();
                        v.sort_by(|a, b| a.total_cmp(b));
                        format!("{:>9.1}", v[((v.len() - 1) as f32 * q) as usize])
                    }).collect();
                    println!("{:<22}{}", format!("{name}: {lab}"), row.join(""));
                }
                full = rs;
            }
            println!("\nspecialists (switching space): each job's best body, and how it does at the other jobs (percentile)");
            let pct = |j: usize, x: f32| full.iter().filter(|r| r[j] < x).count() as f32 / full.len() as f32 * 100.0;
            for j in 0..6 {
                let i = (0..n).max_by(|&a, &b| full[a][j].total_cmp(&full[b][j])).unwrap();
                let s = seed * 1_000_000 + i as u64;
                println!("{:<6} seed {s:<9} {:>5.1} m of beam  {}", JOBS[j], body(s).beam_metres(), (0..6).map(|q| format!("{:>8.0}", pct(q, full[i][q]))).collect::<String>());
            }
            // Rank correlation between jobs: near zero or negative = real trade-offs.
            println!("\nrank correlation");
            let ranks: Vec<Vec<f32>> = (0..6).map(|j| { let mut ix: Vec<usize> = (0..n).collect(); ix.sort_by(|&a, &b| full[a][j].total_cmp(&full[b][j])); let mut r = vec![0.0; n]; for (k, &i) in ix.iter().enumerate() { r[i] = k as f32 / n as f32 - 0.5; } r }).collect();
            for a in 0..6 {
                println!("{:<8}{}", JOBS[a], (0..6).map(|b| format!("{:>7.2}", ranks[a].iter().zip(&ranks[b]).map(|(x, y)| x * y).sum::<f32>() / n as f32 * 12.0)).collect::<String>());
            }
            println!("{:.0}s", t0.elapsed().as_secs_f32());
        }
        Some("duels") => {
            // Every body against every other. Lines on stdin: genomes as JSON. How much is matchup, how much is just "stronger"?
            let gs: Vec<(String, Genome)> = std::io::stdin().lines().map(|l| l.unwrap()).filter(|l| l.contains("half")).map(|l| { let (n, g) = l.split_once(' ').unwrap(); (n.to_string(), parse(g)) }).collect();
            let n = gs.len();
            let sd = if av.iter().any(|a| a == "--core") { 6..12 } else { 0..6 };
            // Each body plays with whichever switch habit does best against the plain car.
            let pol: Vec<u8> = par(n, 8, |i| (0..12u8).max_by(|&p, &q| { let f = |p: u8| sd.clone().map(|s| duel(&gs[i].1, p, &Genome::plain(), 0, s, None)).sum::<f32>(); f(p).total_cmp(&f(q)) }).unwrap());
            let m: Vec<Vec<f32>> = par(n, 8, |i| (0..n).map(|j| sd.clone().map(|s| duel(&gs[i].1, pol[i], &gs[j].1, pol[j], s, None) - duel(&gs[j].1, pol[j], &gs[i].1, pol[i], s, None)).sum::<f32>() / 12.0).collect());
            let st: Vec<f32> = m.iter().map(|r| r.iter().sum::<f32>() / n as f32).collect();
            let mut ix: Vec<usize> = (0..n).collect();
            ix.sort_by(|&a, &b| st[b].total_cmp(&st[a]));
            println!("{:<12}{:>6} {:>3}  beats/loses", "body", "score", "sw");
            for &i in &ix {
                let (w, l) = ((0..n).filter(|&j| m[i][j] > 0.08).count(), (0..n).filter(|&j| m[i][j] < -0.08).count());
                println!("{:<12}{:>6.2} {:>3}  {w:>2}/{l:<2} {:>5.1} m  {}", gs[i].0, st[i], pol[i], gs[i].1.beam_metres(), ix.iter().map(|&j| if m[i][j] > 0.08 { '+' } else if m[i][j] < -0.08 { '-' } else { '.' }).collect::<String>());
            }
            let (mut tot, mut add) = (0.0, 0.0);
            for i in 0..n { for j in 0..n { if i != j { tot += m[i][j] * m[i][j]; let e = m[i][j] - (st[i] - st[j]); add += e * e; } } }
            let (mut cyc, mut dec) = (0, 0);
            for i in 0..n { for j in (i + 1)..n { for k in (j + 1)..n {
                let (a, b, c) = (m[i][j], m[j][k], m[k][i]);
                if a.abs() > 0.08 && b.abs() > 0.08 && c.abs() > 0.08 { dec += 1; if (a > 0.0) == (b > 0.0) && (b > 0.0) == (c > 0.0) { cyc += 1; } }
            } } }
            println!("matchup share of the outcome: {:.0}%   rock-paper-scissors triples: {cyc}/{dec} = {:.0}% (25% = coin flips)", 100.0 * add / tot, 100.0 * cyc as f32 / dec.max(1) as f32);
            let best = ix[0];
            println!("the strongest body loses to: {}", (0..n).filter(|&j| m[best][j] < -0.08).map(|j| gs[j].0.clone()).collect::<Vec<_>>().join(" "));
        }
        Some("fair") => {
            // Body vs body when both sides play their best mix of styles against each other. The mix is chosen on one
            // set of random starts and scored on two others, which also says how much of the matrix is just luck.
            let gs: Vec<(String, Genome)> = std::io::stdin().lines().map(|l| l.unwrap()).filter(|l| l.contains("half")).map(|l| { let (n, g) = l.split_once(' ').unwrap(); (n.to_string(), parse(g)) }).collect();
            let (n, k, th) = (gs.len(), num("--seeds", 8) as usize, num("--threads", 8) as usize);
            let odd = av.iter().any(|a| a == "--core") as usize;
            const P: usize = 12;
            let pairs: Vec<(usize, usize)> = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).collect();
            // Payoff to i for every style pair, on seed block b, half the games from each side.
            let pay = |i: usize, j: usize, p: usize, q: usize, b: usize| (0..k).map(|s| { let sd = 1000 + 2 * (b * k + s) + odd; if s % 2 == 0 { duel(&gs[i].1, p as u8, &gs[j].1, q as u8, sd, None) } else { -duel(&gs[j].1, q as u8, &gs[i].1, p as u8, sd, None) } }).sum::<f32>() / k as f32;
            let cells = par(pairs.len() * P * P * 3, th, |c| { let (i, j) = pairs[c / (P * P * 3)]; let r = c % (P * P * 3); pay(i, j, r / (P * 3), r / 3 % P, r % 3) });
            let mut m = vec![vec![[0.0f32; 2]; n]; n];
            let mut mixes = vec![[0.0f32; P]; n];
            for (c, &(i, j)) in pairs.iter().enumerate() {
                let a = |p: usize, q: usize, b: usize| cells[c * P * P * 3 + p * P * 3 + q * 3 + b];
                // Fictitious play for the mix.
                let (mut x, mut y, mut vx, mut vy) = ([0.0f32; P], [0.0f32; P], [0.0f32; P], [0.0f32; P]);
                let (mut bi, mut bj) = (0, 0);
                for _ in 0..4000 {
                    x[bi] += 1.0; y[bj] += 1.0;
                    for p in 0..P { vx[p] += a(p, bj, 0); vy[p] -= a(bi, p, 0); }
                    bi = (0..P).max_by(|&u, &v| vx[u].total_cmp(&vx[v])).unwrap();
                    bj = (0..P).max_by(|&u, &v| vy[u].total_cmp(&vy[v])).unwrap();
                }
                for b in 0..2 {
                    let v: f32 = (0..P).map(|p| (0..P).map(|q| x[p] * y[q] * a(p, q, b + 1)).sum::<f32>()).sum::<f32>() / 1.6e7;
                    m[i][j][b] = v; m[j][i][b] = -v;
                }
                for p in 0..P { mixes[i][p] += x[p]; mixes[j][p] += y[p]; }
            }
            let av2 = |i: usize, j: usize| (m[i][j][0] + m[i][j][1]) / 2.0;
            let st = |b: Option<usize>| -> Vec<f32> { (0..n).map(|i| (0..n).map(|j| b.map_or(av2(i, j), |b| m[i][j][b])).sum::<f32>() / n as f32).collect() };
            let (s, s0, s1) = (st(None), st(Some(0)), st(Some(1)));
            let mut ix: Vec<usize> = (0..n).collect();
            ix.sort_by(|&a, &b| s[b].total_cmp(&s[a]));
            println!("{:<12}{:>6}{:>7}{:>7}   push/nose/tail/hunt", "body", "score", "half1", "half2");
            for &i in &ix {
                let t: f32 = mixes[i].iter().sum();
                println!("{:<12}{:>6.2}{:>7.2}{:>7.2}   {}   {}", gs[i].0, s[i], s0[i], s1[i], (0..4).map(|q| format!("{:>3.0}%", 100.0 * mixes[i][q * 3..q * 3 + 3].iter().sum::<f32>() / t)).collect::<String>(), ix.iter().map(|&j| format!("{:>6.2}", av2(i, j))).collect::<String>());
            }
            // Luck cancels between the halves, so these products keep only what repeats.
            let (mut tot, mut res) = (0.0, 0.0);
            for i in 0..n { for j in 0..n { if i != j { tot += m[i][j][0] * m[i][j][1]; res += (m[i][j][0] - s0[i] + s0[j]) * (m[i][j][1] - s1[i] + s1[j]); } } }
            println!("matchup share of the repeatable outcome: {:.0}%", 100.0 * res / tot);
            let sure = |i: usize, j: usize| m[i][j][0] > 0.05 && m[i][j][1] > 0.05;
            let (mut cyc, mut dec, mut ex) = (0, 0, vec![]);
            for i in 0..n { for j in i + 1..n { for k in j + 1..n {
                if [(i, j), (j, k), (i, k)].iter().all(|&(a, b)| sure(a, b) || sure(b, a)) { dec += 1; }
                for (a, b, c) in [(i, j, k), (i, k, j)] { if sure(a, b) && sure(b, c) && sure(c, a) { cyc += 1; ex.push((av2(a, b).min(av2(b, c)).min(av2(c, a)), a, b, c)); } }
            } } }
            println!("cycles that hold in both halves: {cyc} of {dec} decided triples (25% = coin flips)");
            ex.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (w, a, b, c) in ex.iter().take(6) { println!("  {} > {} > {} > back   weakest link {w:.2}", gs[*a].0, gs[*b].0, gs[*c].0); }
            println!("the strongest body reliably loses to: {}", (0..n).filter(|&j| sure(j, ix[0])).map(|j| gs[j].0.clone()).collect::<Vec<_>>().join(" "));
        }
        Some("hash") => { for s in 0..12 { println!("{:08x}", selftest(s)); } }
        Some("bench") => {
            // A full match's worth of physics: 9 cars with random bodies (or plain ones), 12 pieces of loot, a ring of wall.
            for plain in [true, false] {
                let t0 = std::time::Instant::now();
                let (mut beams, m) = (0usize, 40u64);
                for k in 0..m {
                    let mut lab = Lab::default();
                    let mut rng = Rng::new(k, 7);
                    for i in 0..9 {
                        let g = if plain { Genome::plain() } else { body(5_000 + k * 9 + i) };
                        let a = i as f32 * 0.698;
                        lab.rbs.push(g.build(V2::from_angle(a) * 16.0, a + PI));
                        beams += lab.rbs.last().unwrap().beams.len();
                    }
                    for i in 0..12 { lab.rbs.push(Rb::loot(V2::from_angle(i as f32 * 0.52) * 7.0, 0.7, 0.6, 4.5)); }
                    let w: Vec<(V2, V2, f32)> = (0..24).map(|i| (V2::from_angle(i as f32 * 0.2618) * 30.0, V2::from_angle((i + 1) as f32 * 0.2618) * 30.0, 0.45)).collect();
                    lab.rbs.push(Rb::walls(&w));
                    for t in 0..3600 {
                        if t % 30 == 0 { for i in 0..9 { let to = V2::from_angle(rng.f32() * 6.28) * (12.0 * rng.f32()); let mut d = steer_to(&lab.rbs[i], to, 1.0, false); d.sw = [rng.f32() < 0.5, rng.f32() < 0.5]; lab.rbs[i].drive = d; } }
                        lab.step();
                    }
                    assert!(lab.rbs.iter().all(|b| b.pos.x.is_finite() && b.pos.len() < 60.0), "blew up at {k}");
                }
                println!("{}: {:.1} beams per car, {:.1} ms per 60 s match", if plain { "plain cars" } else { "random bodies" }, beams as f32 / (m * 9) as f32, t0.elapsed().as_secs_f32() * 1000.0 / m as f32);
            }
        }
        Some("pair") => {
            let (a, b) = (parse(&av[1]), parse(&av[2]));
            let (pa, pb) = (num("--pa", 2) as u8, num("--pb", 2) as u8);
            println!("left  {}", (0..6).map(|s| format!("{:>6.2}", duel(&a, pa, &b, pb, s, None))).collect::<String>());
            println!("right {}", (0..6).map(|s| format!("{:>6.2}", -duel(&b, pb, &a, pa, s, None))).collect::<String>());
        }
        Some("json") => println!("{} {}", av[1], genome_json(&body(av[1].parse().unwrap()))),
        Some("climb") => {
            // Can evolution find its way? From the plain car, bodies only, same dumb driver.
            let (gens, pop, th, runs) = (num("--gens", 60), num("--pop", 48), num("--threads", 8), num("--runs", 4));
            let j = JOBS.iter().position(|x| *x == av[1]).unwrap();
            let weld = av.iter().any(|a| a == "--weld");
            for run in 0..runs {
                let mut top = vec![(best(&Genome::plain(), j).0, Genome::plain()); 6];
                let mut hist = vec![];
                for gn in 0..gens {
                    let kids: Vec<(f32, Genome)> = par(pop, th, |i| {
                        let mut rng = Rng::new((run * 1_000_003 + gn * 1009 + i) as u64, 0xc11b);
                        let mut k = top[i % top.len()].1.mutate(&mut rng);
                        if rng.f32() < 0.3 { k = k.mutate(&mut rng); }
                        if weld { k = k.frozen(); }
                        // A whiff of parsimony: between equals, less metal wins.
                        (best(&k, j).0 - 0.02 * k.beam_metres(), k)
                    });
                    top.extend(kids);
                    top.sort_by(|a, b| b.0.total_cmp(&a.0));
                    top.truncate(6);
                    if gn % (gens / 6).max(1) == 0 || gn + 1 == gens { hist.push(format!("{:.1}", top[0].0)); }
                }
                println!("{{\"job\":\"{}\",\"run\":{run},\"weld\":{weld},\"score\":{:.2},\"hist\":\"{}\",\"g\":{}}}", av[1], top[0].0, hist.join(" "), genome_json(&top[0].1));
            }
        }
        Some("top") => {
            // The k best bodies at a job, with everything else they score.
            let (n, k) = (num("--n", 3000), num("--k", 6));
            let j = JOBS.iter().position(|x| *x == av[1]).unwrap();
            let rs = par(n, 8, |i| best(&body(1_000_000 + i as u64), j).0);
            let mut ix: Vec<usize> = (0..n).collect();
            ix.sort_by(|&a, &b| rs[b].total_cmp(&rs[a]).then(body(1_000_000 + a as u64).beam_metres().total_cmp(&body(1_000_000 + b as u64).beam_metres())));
            for &i in ix.iter().take(k) {
                let s = 1_000_000 + i as u64;
                println!("{s} {:.1} {:.1}", rs[i], body(s).beam_metres());
            }
        }
        Some("film") => {
            let vs = av.len() > 3 && av[2] == "duel";
            let g = if av[1] == "plain" { Genome::plain() } else if av[1].starts_with('{') { parse(&av[1]) } else { body(av[1].parse().unwrap()) };
            let j = JOBS.iter().position(|x| *x == av[2]).unwrap_or(0);
            let (sc, c) = best(&g, j);
            let mut fr: Vec<String> = vec![];
            let mut heads = String::new();
            let mut rec = |l: &Lab| {
                if heads.is_empty() {
                    heads = l.rbs.iter().map(|b| match &b.g {
                        Some(g) => format!("{{\"car\":{},\"beams\":[{}]}}", genome_json(g), b.beams.iter().map(|q| format!("[{},{},{:.3},{:.3},{:.3},{}]", q.gene, q.parent, q.pivot.x, q.pivot.y, q.base, q.side)).collect::<Vec<_>>().join(",")),
                        None => format!("{{\"fixed\":[{}],\"wall\":{}}}", b.fixed.iter().map(|(a, z, r)| format!("[{:.2},{:.2},{:.2},{:.2},{:.2}]", a.x, a.y, z.x, z.y, r)).collect::<Vec<_>>().join(","), b.im == 0.0),
                    }).collect::<Vec<_>>().join(",");
                }
                fr.push(format!("[{}]", l.rbs.iter().filter(|b| b.im > 0.0).map(|b| { let mut v = vec![format!("{:.2}", b.pos.x), format!("{:.2}", b.pos.y), format!("{:.3}", b.ang)]; v.extend(b.beams.iter().map(|q| format!("{:.2}", q.theta))); format!("[{}]", v.join(",")) }).collect::<Vec<_>>().join(",")));
            };
            if vs {
                let o = if av[3] == "plain" { Genome::plain() } else { parse(&av[3]) };
                let (pa, pb, seed) = (num("--pa", 2) as u8, num("--pb", 2) as u8, num("--seed", 0));
                duel(&g, pa, &o, pb, seed, Some(&mut rec));
            } else {
                run(&g, j, c, Some(&mut rec));
            }
            println!("{{\"job\":\"{}\",\"score\":{sc:.2},\"rbs\":[{heads}],\"frames\":[{}]}}", if vs { "duel" } else { JOBS[j] }, fr.join(","));
        }
        _ => eprintln!("lab atlas | lab film SEED JOB"),
    }
}
