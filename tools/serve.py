#!/usr/bin/env python3
"""Local server for the game + evolution viewer.

Serves web/ statically, plus a small JSON API over run directories in runs/:

  /api/runs                      run names
  /api/info?run=R                latest generation, tribes, matches per generation
  /api/stats?run=R&max=N         per-generation stats, decimated to <= N points (+ benchmark series)
  /api/gen?run=R&g=G             full stats line for one generation (incl. highlight matches)
  /api/match?run=R&g=G&k=K       one match: seed + every car's genome (rebuilt from the lineage archive)
  /api/champs?run=R&g=G          each tribe's best genome at generation G
  /api/hof?run=R&last=N          recent hall-of-fame champions
  /api/nova[?g=G]                NOVA (attention brain): weights at the latest (or a past) generation + league boards
  /api/heist[?g=G]               HEIST crews: each lineage's brain (latest or at G), progress series, boards, discoveries

Usage: python3 tools/serve.py [--port 8642] [--runs runs]
"""

import argparse
import base64
import functools
import json
import os
import subprocess
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
TRAIN = ROOT / "sim" / "target" / "release" / "train"
# Season 1 runs need the trainer they were made with (different sim + brain).
TRAIN_V1 = ROOT / "tools" / "bin" / "train-v1"

ISLAND_KEYS = ["fit", "best", "p90", "dmg", "kos", "hits", "rear", "clash_pm", "wall_pm", "turbo_pm", "speed", "rev", "surv", "taken", "mixed_win",
               "obst_pm", "pick_pm", "items", "stuns", "blasts", "heal", "hidden", "fell", "pushed"]
GLOBAL_KEYS = ["len", "timeouts", "kos", "sigma", "secs", "matches", "t", "bot_win"]


class RunCache:
    """Incrementally parses stats.jsonl / bench.jsonl as the trainer (or rsync) appends to them."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.offset = 0
        self.rows = []  # parsed lines without highlights
        self.line_at = {}  # gen -> byte offset of its line
        self.bench_offset = 0
        self.bench = []

    def _read_new(self, file: Path, offset: int):
        if not file.exists():
            return offset, []
        size = file.stat().st_size
        if size < offset:  # truncated (run resumed): start over
            return -1, []
        out = []
        with open(file, "rb") as f:
            f.seek(offset)
            while True:
                pos = f.tell()
                line = f.readline()
                if not line or not line.endswith(b"\n"):
                    break  # partial last line: pick it up next time
                out.append((pos, line))
            return (offset if not out else out[-1][0] + len(out[-1][1])), out

    def refresh(self):
        with self.lock:
            off, lines = self._read_new(self.path / "stats.jsonl", self.offset)
            if off < 0:
                self.offset, self.rows, self.line_at = 0, [], {}
                off, lines = self._read_new(self.path / "stats.jsonl", 0)
            for pos, line in lines:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.line_at[d["gen"]] = pos
                d.pop("hl", None)
                if self.rows and self.rows[-1]["gen"] >= d["gen"]:
                    self.rows = [r for r in self.rows if r["gen"] < d["gen"]]
                self.rows.append(d)
            self.offset = off

            boff, blines = self._read_new(self.path / "bench.jsonl", self.bench_offset)
            if boff < 0:
                self.bench_offset, self.bench = 0, []
                boff, blines = self._read_new(self.path / "bench.jsonl", 0)
            for _, line in blines:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.bench = [b for b in self.bench if b["gen"] < d["gen"]]
                self.bench.append(d)
            self.bench_offset = boff

    def replayable(self, g: int) -> bool:
        return (self.path / "lineage" / f"{g:07d}.bin").exists()

    def synced_rows(self):
        """Rows whose lineage has arrived (rsync can deliver stats.jsonl ahead of lineage files)."""
        rows = self.rows
        end = len(rows)
        while end > 0 and not self.replayable(rows[end - 1]["gen"]):
            end -= 1
        return rows[:end]

    def stats(self, max_points: int):
        self.refresh()
        rows = self.synced_rows()
        if not rows:
            return {"gens": [], "global": {}, "islands": [], "bench": {"gens": [], "islands": []}, "latest": -1}
        # Average generations into buckets so noisy per-generation numbers read as trends.
        step = max(1, -(-len(rows) // max_points))
        buckets = [rows[i : i + step] for i in range(0, len(rows), step)]
        n_isl = len(rows[-1]["islands"])

        def avg(vals):
            return round(sum(vals) / len(vals), 4) if vals else 0

        out = {
            "gens": [b[-1]["gen"] for b in buckets],
            "global": {k: [avg([r.get(k, 0) for r in b]) for b in buckets] for k in GLOBAL_KEYS},
            "islands": [
                {k: [avg([r["islands"][i].get(k, 0) for r in b if i < len(r["islands"])]) for b in buckets] for k in ISLAND_KEYS}
                for i in range(n_isl)
            ],
            "bucket": step,
            "names": [rows[-1]["islands"][i].get("best_name", "") for i in range(n_isl)],
            "latest": rows[-1]["gen"],
            "elapsed": rows[-1].get("t", 0),
            "matches_total": sum(r.get("matches", 0) for r in rows),
            "recent_secs": rows[-1].get("secs", 0),
            "recent_matches": rows[-1].get("matches", 0),
        }
        b = self.bench
        bn = len(b[-1]["islands"]) if b else 0
        out["bench"] = {
            "gens": [x["gen"] for x in b],
            "islands": [{k: [x["islands"][i][k] if i < len(x["islands"]) else 0 for x in b] for k in ("win", "place", "dmg", "kos")} for i in range(bn)],
        }
        return out

    def gen_line(self, g: int):
        self.refresh()
        pos = self.line_at.get(g)
        if pos is None or not self.replayable(g):
            return None
        with open(self.path / "stats.jsonl", "rb") as f:
            f.seek(pos)
            return json.loads(f.readline())

CREW_NAMES = ["VIPERS", "JACKALS", "GHOSTS", "MANTIS"]
# Per-match behaviour counters in stats.jsonl ("L": one object per lineage).
HEIST_KEYS = ["fit", "own", "opp", "win", "dep", "steals", "lost", "kos", "deaths", "copush", "plug_loot", "plug_car", "raid", "guard", "blasts",
              "sig_abs", "sig_carry", "sig_free"]
# The remix (maps, the Hex, the Jackpot, four-crew matches) adds these; rows before it have none.
REMIX_KEYS = ["hexed", "purged", "self_hex", "pit_kos", "falls", "sunk", "kicks", "jackpot",
              "map_classic", "map_turnstile", "map_sinkholes", "map_fortress", "map_pinball"]
MAP_KEYS = REMIX_KEYS[-5:]
# Discoveries: the first generation a lineage's rolling mean (over WINDOW generations, ~4k matches)
# crosses a threshold. Nothing in the fitness asks for any of these.
WINDOW = 20
DISCOVERIES = [
    ("bank", "Banks its first loot", "the crew starts getting loot into its own vault (0.1 deposits a match)", lambda r: r["dep"], 0.1),
    ("wreck", "Wrecking crew", "a KO a match: ramming rivals to send them back to their vault", lambda r: r["kos"], 1.0),
    ("guard", "Posts a guard", "a crewmate sits in its own vault while rivals are near the mouth (15 s a match)", lambda r: r["guard"], 15.0),
    ("raid", "Raids rival vaults", "crewmates spend time inside rival vaults (60 car-seconds a match)", lambda r: r["raid"], 60.0),
    ("steal", "First heists", "loot dragged back out of a rival vault (0.15 a match)", lambda r: r["steals"], 0.15),
    ("plug", "Plugs its doorway", "a crewmate parks in its own vault mouth (10 s a match)", lambda r: r["plug_car"], 10.0),
    ("haul", "Steady earner", "one point banked a match", lambda r: r["own"], 1.0),
    ("core", "Two-car Core push", "two crewmates pushing the heavy Core together (1 s a match)", lambda r: r["copush"], 1.0),
    ("signal", "Roof-light code", "lights mean something: the light differs when carrying loot vs not (0.35 apart)",
     lambda r: abs(r["sig_carry"] - r["sig_free"]), 0.35),
    ("big", "Big hauls", "three points banked a match", lambda r: r["own"], 3.0),
    ("thieves", "Professional thieves", "half a steal a match", lambda r: r["steals"], 0.5),
]
# Remix discoveries: judged against the crews as they were when the rules changed, not the random start.
REMIX_DISCOVERIES = [
    ("hex", "Plants the Hex", "the cursed -3 shard pushed into a rival's vault (0.1 a match)", lambda r: r["hexed"], 0.1),
    ("purge", "Throws the Hex out", "the Hex pushed back out of its own vault (0.05 a match)", lambda r: r["purged"], 0.05),
    ("pit", "Shoves rivals into sinkholes", "rivals pushed down a pit (0.3 a match)", lambda r: r["pit_kos"], 0.3),
    ("jackpot", "Jackpot hunters", "the half-time Jackpot ends up in its vault (1 match in 3)", lambda r: r["jackpot"], 0.33),
    ("keep", "Cracks the fortress", "three points a match on the walled-keep map", lambda r: r["map_fortress"], 3.0),
    ("sweep", "Rides the turnstile", "seven points a match on the turnstile map", lambda r: r["map_turnstile"], 7.0),
]


class HeistCache:
    """Incremental reader of runs/heist/stats.jsonl (+ board.jsonl), with discovery detection."""

    def __init__(self, path: Path):
        self.path = path
        self.off = 0
        self.rows = []  # (gen, secs, matches, [ {key: val} per lineage ])
        self.boff = 0
        self.boards = []
        self.found = {}  # (lineage, key) -> gen
        self.base = None  # per lineage: the mean over its first WINDOW generations (the random start)
        self.remix = None  # first generation under the remix rules
        self.remix_rows = 0
        self.base2 = None  # per lineage: the mean over the first WINDOW remix generations
        self.roll = None  # per lineage, per key: deque-like window sums
        self.lock = threading.Lock()

    def refresh(self):
        with self.lock:
            f = self.path / "stats.jsonl"
            if f.exists() and f.stat().st_size < self.off:  # the run was restarted
                self.__init__(self.path)
            if f.exists():
                with open(f, "rb") as fh:
                    fh.seek(self.off)
                    data = fh.read()
                end = data.rfind(b"\n") + 1
                self.off += end
                for line in data[:end].splitlines():
                    if not line.strip():
                        continue
                    try:
                        j = json.loads(line)
                    except ValueError:
                        continue
                    L = [{k: x.get(k, 0.0) for k in HEIST_KEYS} for x in j["L"]]
                    if "hexed" in j["L"][0]:
                        if self.remix is None:
                            self.remix = j["gen"] - 1
                        for d, x in zip(L, j["L"]):
                            for k in REMIX_KEYS[:8]:
                                d[k] = x.get(k, 0.0)
                            maps = x.get("maps") or []
                            for k, v in zip(MAP_KEYS, maps):
                                d[k] = v  # None when the lineage played no match on that map this generation
                    self.rows.append((j["gen"], j.get("secs", 0.0), j.get("matches", 0), L))
                    self._detect()
            b = self.path / "board.jsonl"
            if b.exists():
                with open(b, "rb") as fh:
                    fh.seek(self.boff)
                    data = fh.read()
                end = data.rfind(b"\n") + 1
                self.boff += end
                fresh = len(self.boards)
                for line in data[:end].splitlines():
                    if line.strip():
                        try:
                            self.boards.append(json.loads(line))
                        except ValueError:
                            pass
                # Every board read this time (a cold start reads them all), so the first crossing is the one dated.
                for bd in self.boards[fresh:]:
                    for l, x in enumerate(bd["L"]):
                        if x["vs_bots"]["win"] > 0.40 and (l, "bots") not in self.found:
                            self.found[(l, "bots")] = bd["gen"]

    def _detect(self):
        if len(self.rows) < WINDOW:
            return
        win = self.rows[-WINDOW:]
        gen = self.rows[-1][0]
        means = [{k: sum(r[3][l][k] for r in win) / WINDOW for k in HEIST_KEYS} for l in range(len(win[-1][3]))]
        if self.base is None:
            # A trait the random starting brain already had is not a discovery.
            self.base = means
            return
        for l, mean in enumerate(means):
            for key, _, _, fn, th in DISCOVERIES:
                if (l, key) not in self.found and fn(mean) >= max(th, 2.0 * fn(self.base[l])):
                    self.found[(l, key)] = gen - WINDOW // 2
        if self.remix is None:
            return
        self.remix_rows += 1
        if self.remix_rows < WINDOW:
            return
        def avg(l, k):
            vals = [r[3][l].get(k) for r in win]
            vals = [v for v in vals if v is not None]
            return sum(vals) / len(vals) if vals else 0.0
        means2 = [{k: avg(l, k) for k in REMIX_KEYS} for l in range(len(win[-1][3]))]
        if self.base2 is None:
            self.base2 = means2
            return
        for l, mean in enumerate(means2):
            for key, _, _, fn, th in REMIX_DISCOVERIES:
                if (l, key) not in self.found and fn(mean) >= max(th, 2.0 * fn(self.base2[l])):
                    self.found[(l, key)] = gen - WINDOW // 2

    def series(self, max_points: int):
        rows = self.rows
        if not rows:
            return []
        step = max(1, -(-len(rows) // max_points))
        out = []
        for i in range(0, len(rows), step):
            chunk = rows[i:i + step]
            n = len(chunk)
            L = []
            for l in range(len(chunk[0][3])):
                L.append({k: round(sum(r[3][l][k] for r in chunk) / n, 4) for k in ("own", "opp", "win", "dep", "steals", "kos", "copush", "guard", "raid", "plug_car")})
            out.append({"gen": chunk[-1][0], "L": L})
        return out

    def maps_now(self):
        """Per lineage: mean loot banked per map over the last WINDOW remix generations."""
        if self.remix is None:
            return []
        win = [r for r in self.rows[-WINDOW:] if r[0] > self.remix]
        out = []
        for l in range(len(self.rows[-1][3])):
            row = []
            for k in MAP_KEYS:
                vals = [r[3][l].get(k) for r in win]
                vals = [v for v in vals if v is not None]
                row.append(round(sum(vals) / len(vals), 2) if vals else None)
            out.append(row)
        return out

    def discoveries(self):
        meta = {k: (t, d) for k, t, d, _, _ in DISCOVERIES + REMIX_DISCOVERIES}
        meta["bots"] = ("Outplays the scripted crews", "wins over 40% of league checks against two scripted crews (a third is even)")
        out = []
        for (l, key), gen in self.found.items():
            t, d = meta[key]
            out.append({"gen": gen, "lineage": l, "crew": CREW_NAMES[l % len(CREW_NAMES)], "key": key, "title": t, "desc": d})
        if self.remix:  # a run that began under those rules has no such moment
            out.append({"gen": self.remix, "lineage": -1, "crew": "", "key": "remix", "title": "The remix",
                        "desc": "new maps (turnstile, sinkholes, fortress, pinball), the -3 Hex, a half-time Jackpot, four-crew brawls"})
        out.sort(key=lambda x: (x["gen"], x["lineage"]))
        return out


class Api:
    def __init__(self, runs: Path):
        self.runs = runs
        self.caches = {}
        self.match_cache = {}
        self.lock = threading.Lock()
        self.heist_caches = {r: HeistCache(runs / r) for r in ("arms", "heist")}
        # Read the long logs now, so that the first click does not wait for them.
        threading.Thread(target=lambda: [c.refresh() for c in self.heist_caches.values()], daemon=True).start()

    def run_dir(self, name: str) -> Path:
        name = os.path.basename(name or "main")
        p = self.runs / name
        if not (p / "meta.txt").exists():
            raise FileNotFoundError(f"no run named {name!r} in {self.runs}")
        return p

    def cache(self, name: str) -> RunCache:
        with self.lock:
            if name not in self.caches:
                self.caches[name] = RunCache(self.run_dir(name))
            return self.caches[name]

    def sim_version(self, run: str) -> int:
        for line in (self.run_dir(run) / "meta.txt").read_text().splitlines():
            if line.startswith("sim="):
                return int(line[4:])
        return 1

    def train(self, run: str, *args) -> str:
        exe = TRAIN if self.sim_version(run) >= 2 else TRAIN_V1
        if not exe.exists():
            raise RuntimeError(f"trainer binary missing: {exe}")
        r = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or "trainer failed")
        return r.stdout

    def nova(self, q: dict):
        d = self.runs / "nova"
        theta = d / "theta"
        snaps = sorted(theta.glob("g*.f32")) if theta.exists() else []
        latest = 0
        stats = d / "stats.jsonl"
        if stats.exists():
            with open(stats, "rb") as f:
                f.seek(max(0, f.seek(0, 2) - 4096))
                lines = f.read().splitlines()
            if lines:
                latest = json.loads(lines[-1])["gen"]
        if "g" in q:
            g = int(q["g"][0])
            pick = [p for p in snaps if int(p.stem[1:]) <= g]
            path, gen = (pick[-1], int(pick[-1].stem[1:])) if pick else (None, 0)
        elif (theta / "latest.f32").exists():
            path, gen = theta / "latest.f32", latest
        else:
            path, gen = None, 0
        if path is None:  # no run synced yet: the imitation start
            path = ROOT / "league" / "genomes" / "NEW-bc1.f32"
        boards = []
        if (d / "board.jsonl").exists():
            boards = [json.loads(line) for line in (d / "board.jsonl").read_text().splitlines() if line.strip()]
        return {"gen": gen, "latest": latest, "snapshots": [int(p.stem[1:]) for p in snaps], "w": base64.b64encode(path.read_bytes()).decode(), "boards": boards}

    def heist(self, q: dict):
        # The arms season once it has something to show, unless asked for the armless one.
        ready = [r for r in ("arms", "heist") if (self.runs / r / "theta" / "L0" / "latest.f32").exists()]
        run = q.get("run", [ready[0] if ready else "heist"])[0]
        if run not in self.heist_caches:
            raise FileNotFoundError(f"no crews run named {run!r}")
        d = self.runs / run
        hc = self.heist_caches[run]
        hc.refresh()
        latest = hc.rows[-1][0] if hc.rows else 0
        lineages = []
        for l in sorted(int(p.name[1:]) for p in (d / "theta").glob("L*")) if (d / "theta").exists() else []:
            t = d / "theta" / f"L{l}"
            snaps = sorted(t.glob("g*.f32"))
            if "g" in q:
                g = int(q["g"][0])
                pick = [p for p in snaps if int(p.stem[1:]) <= g]
                path, gen = (pick[-1], int(pick[-1].stem[1:])) if pick else (snaps[0], 0)
            elif (t / "latest.f32").exists():
                path, gen = t / "latest.f32", latest
            else:
                path, gen = snaps[0], 0
            lineages.append({"id": l, "crew": CREW_NAMES[l % len(CREW_NAMES)], "gen": gen, "w": base64.b64encode(path.read_bytes()).decode()})
            if path.with_suffix(".kit").exists():
                lineages[-1]["bodies"] = json.loads(path.with_suffix(".kit").read_text())
        rec = hc.rows[-20:]
        secs = sum(r[1] for r in rec)
        mps = sum(r[2] for r in rec) / secs if secs > 0 else 0.0
        boards = [{"gen": b["gen"], "L": [{"bots": x["vs_bots"]["win"], "own": x["vs_bots"]["own"], "past": x["vs_past"]["win"], "rr": x["rr"]["win"], "rr_own": x["rr"]["own"]} for x in b["L"]]} for b in hc.boards]
        snaps = sorted({int(p.stem[1:]) for p in (d / "theta").glob("L*/g*.f32")}) if (d / "theta").exists() else []
        # Bodies: the last sets to win a place, and every stolen part that did.
        joins = []
        if (d / "bodies.jsonl").exists():
            for line in (d / "bodies.jsonl").read_text().splitlines():
                try:
                    j = json.loads(line)
                except ValueError:
                    continue  # half-synced last line
                if j["ev"] == "join":
                    joins.append({"gen": j["gen"], "L": j["L"], "how": j["set"]["how"], "gain": round(j["set"]["score"] - j["over_score"], 1), "kit": j["set"]["kit"]})
        steals = [j for j in joins if j["how"] == "steal"][-6:]
        return {"run": run, "runs": ready, "joined": len(joins), "steals": steals, "latest": latest, "mps": round(mps, 1), "lineages": lineages, "snapshots": snaps, "series": hc.series(int(q.get("max", ["300"])[0])),
                "boards": boards, "discoveries": hc.discoveries(), "remix": hc.remix, "maps": hc.maps_now(),
                "map_names": ["classic", "turnstile", "sinkholes", "fortress", "pinball"]}

    def handle(self, path: str, q: dict):
        run = q.get("run", ["s2"])[0]
        if path == "/api/runs":
            names = sorted(p.name for p in self.runs.iterdir() if (p / "meta.txt").exists()) if self.runs.exists() else []
            return {"runs": [{"name": n, "sim": self.sim_version(n)} for n in names]}
        if path == "/api/info":
            info = json.loads(self.train(run, "info", "--run", self.run_dir(run)))
            info["sim"] = self.sim_version(run)
            info["run"] = run
            return info
        if path == "/api/stats":
            return self.cache(run).stats(int(q.get("max", ["1200"])[0]))
        if path == "/api/gen":
            line = self.cache(run).gen_line(int(q["g"][0]))
            if line is None:
                raise FileNotFoundError("generation not synced yet")
            return line
        if path == "/api/match":
            key = (run, int(q["g"][0]), int(q["k"][0]))
            with self.lock:
                hit = self.match_cache.get(key)
            if hit is None:
                hit = self.train(run, "match", "--run", self.run_dir(run), "--gen", key[1], "--k", key[2])
                with self.lock:
                    if len(self.match_cache) > 200:
                        self.match_cache.clear()
                    self.match_cache[key] = hit
            return json.loads(hit)
        if path == "/api/champs":
            args = ["champs", "--run", self.run_dir(run), "--top", int(q.get("top", ["3"])[0])]
            if "g" in q:
                args += ["--gen", int(q["g"][0])]
            return json.loads(self.train(run, *args))
        if path == "/api/nova":
            return self.nova(q)
        if path == "/api/heist":
            return self.heist(q)
        if path == "/api/hof":
            return json.loads(self.train(run, "hof", "--run", self.run_dir(run), "--last", int(q.get("last", ["16"])[0])))
        raise FileNotFoundError(path)


class Handler(SimpleHTTPRequestHandler):
    api: "Api | None" = None

    def log_message(self, format, *args):  # noqa: A002 - quiet server
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        if not u.path.startswith("/api/"):
            return super().do_GET()
        try:
            body = json.dumps(self.api.handle(u.path, parse_qs(u.query)), separators=(",", ":")).encode()
            code = 200
        except FileNotFoundError as e:
            body, code = json.dumps({"error": str(e)}).encode(), 404
        except Exception as e:  # noqa: BLE001 - surface any failure to the page
            body, code = json.dumps({"error": str(e)}).encode(), 500
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8642)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args()
    Handler.api = Api(Path(a.runs))
    handler = functools.partial(Handler, directory=str(WEB))
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler)
    print(f"BUMP on http://localhost:{a.port}  (runs: {a.runs})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
