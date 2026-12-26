# TODO

Running list. Requests land here as they come up and get ticked off when they ship.

## HEIST remix (keep the trained crews, spice up the game)
- [x] Map pool, picked per match: Classic vaults, Turnstile (rotating sweeper), Sinkholes (pits: fall = KO, loot re-drops), Fortress (inner keep with gates), Pinball (kicking bumpers)
- [x] Hex: cursed loot worth -3 (plant it in a rival vault, throw it out of yours)
- [x] Jackpot: a second Core drops mid-match
- [x] 4-crew brawls in some matches (all four lineages at once)
- [x] Trainer: variable crew count, new stats (hex planted / purged, pit KOs, jackpot, per-map banked), resumed from gen 13,785 (backup: ~/runs/heist/state-pre-remix.bin on the VM)
- [x] Web: sweeper, pits, bumpers, Hex, map title card, jackpot banner; 4-crew watch; map picker (N)
- [x] Discoveries for the new behaviours; REMIX marker on the timeline; best/worst map on the crew cards
- [x] Native = WASM on every map, 3 and 4 crews (make determinism)
- [x] Sinkholes: the pit on the road home swallowed a car at kickoff in 4-crew matches: fixed by the clear lanes (no pit on a road home any more)

## Next: cars (mechanics first, so the crews adapt to everything in one go)
- [x] Car mechanics touch-up (heist only: grip 32, powerslide on brake+steer at speed, loot friction, a front-bumper shot): native = WASM, live on the VM from gen 13,940
- [x] Car bodies: wasteland look with skins. Original post-apocalyptic rigs (no copies of film cars): a mix of welded-scrap wasteland, a clean, artsy finish, and the chunky look of flash car games. Four basic rigs (rat rod, buggy, pickup, armoured wagon); crews are mixed gangs; seat numbers sprayed on; the roof light rides on each rig's antenna
- [x] Minimal colour: the crew paint is the only hue on a car (cargo, ram, lamps, rust in neutrals); stripes are reserved for signals later
- [ ] Later: special vehicles (bigger one-offs) as extra skins
- [ ] Maybe: a dusty wasteland floor and walls to match the cars (the arena is still neon sci-fi)
- [x] Vaults ("the storage of each team is a bit weird"): now keyholes: the same funnel and throat, opening into a round room (no box corners, no pockets behind the lips); native = WASM; live on the VM from gen 14,085

## Maps
- [x] Less symmetry ("the maps are still a bit too symmetrical"): uneven vault spacing; props scattered per seed (classic cover + scrap walls, pits, bumpers, uneven keep gates, an off-centre turnstile); a clear lane in front of every vault mouth. Live on the VM from gen 14,210

## Vaults, round 2
- [x] "the bases are tiny so they get filled, and then dead cars respawn inside the base forced to push out their own collectibles": cars now respawn in the arena in front of their vault mouth (first free spot down the road home), and ROOM_R 4.5 -> 5.5. Same crews, 400 matches: own goals 1.72 -> 0.67 per match before any retraining. Live on the VM from gen 20,215

## Blasts
- [x] "everyone blasts at the very start and never again": the crews had the blast button held down (74% blasted in the first second; every later blast came straight after a respawn). Now a blast recharges 15 s after use and stalls the blaster 0.7 s (HEIST only). Live from gen 20,315
- [ ] Watch: do they learn to hold it (kickoff blasts should fade; Jackals already blast ~1/match vs ~13 for the rest)?
  - Gen 24,337 (200 matches): Jackals ~1.5/match, never at kickoff, ~26 s apart. Mantis 12.8 → 6.8, still blast at kickoff but then wait (~23 s). Vipers and Ghosts unchanged: all three cars blast at kickoff and refire within 0.5 s of every recharge (77–85%), so the 0.7 s stall is too cheap to matter to them
  - Gen 33,845 (200 matches): Vipers learned it after all (13.5 → 2.2/match, kickoff 0.02 cars, ~24 s apart; win 40% → 47%). Ghosts still blast at kickoff and refire on recharge (62%, down from 77%); Mantis 5.4/match, still blast at kickoff
  - If the kickoff pop still bothers: each life starts with the blast still charging. Holding off for now; the stall is doing its job, just slowly
- [ ] Offered, awaiting a yes: blasts stun enemies (~1 s, less at the edge of the 6.5 m radius); crewmates still shoved but not stunned; blaster keeps the 0.7 s stall. Today a blast only shoves + 0.25–0.6 s spin-out (`world.rs` blast()), hits crewmates too, and only the blaster is stunned

## 10x cooler (review at gen ~37,600; proposed, waiting for a pick)
- [x] FIXED (buttons and keys now load the evolved crews; scripted only as a fallback): the menu's Play and Watch start the scripted crews, not the evolved ones (main.js btn-heist / btn-heist-watch pass no brains; only the Evolution panel does). 40 matches each: evolved 15.5 score changes and 1.8 lead changes per match, scripted 3.6 and 0.3
- [ ] Fitness pays mostly for pushing: push shaping ~61 of ~117 points, loot 48, winning 6. Fade the push credit out, pay for winning
- [ ] Plateau: in 4-way matches against their own past (latest / 30k / 22k / 15k), Vipers win 21/24/20/14%, Jackals 21/24/14/24%, Ghosts 28/24/24/10%, Mantis 38/13/14/8%
- [ ] CHOSEN: evolving bodies. Must be a modular system tied to physical shape, that looks cool and works differently: not just sliders, also switching functions and part angles (e.g. a bumper others get stuck on). The design space matters most: think it through first
- [ ] Idea: a director that simulates the match first (0.23 s in the browser), then films it knowing what is coming; skips dull seeds
- [x] Dropped: nemesis crews (the user never plays; no more UI around playing)
- [ ] LIKED: extinction and offspring, with a family tree
- [x] Dropped: Lights Out map (a bumper car always looks behind and to the sides)
- [x] "You're missing something more": APPROVED (rare event, once bodies evolve): crews steal body parts from each other (a stolen arm keeps a band in its inventor's colour, so extinct crews live on in others)
- [ ] Body design, tested on branch `bodies` (sim/src/body.rs, bin/lab.rs, lab/): every part is a bar on a joint with two angles, a surface and a trigger; the only cost is weight. Native = WASM on 12/12 fingerprints. Core dragged home alone: 11.2 / 9.6 / 7.4 m with moving joints, 0 / 0 / 0 welded
- [ ] Open problem: no rock-paper-scissors one-on-one (1 of 211 trios over a gem, 0 of 214 over the Core; light cars near the top, plain car 3rd of 16 over the Core). Next test: crews of mixed bodies vs crews of clones
- [x] Bodies in the real game (sim/src/rig.rs): one solver for hulls, arms, loot and walls. Matches without bodies stay bit-identical; 44 native = browser checks (tools/determinism.sh). Pile-ups no longer chatter, so bare cars score about 30% fewer knockouts than under the old rules
- [x] New trainer live on the VM (Dec 25, from gen 37,985): averaged brains, several crews tested per match, nudge 0.1 (four times as repeatable as 0.05), no push or closeness bonus (closeness worked against winning), keep-or-revert checks
- [x] Armless season closed at gen 38,130 (stopped on request), so the new trainer was never judged on it (needed +3 win points by gen ~43,000). It has to prove itself in the arms season: armed crews beating the armless crews they started from (board: vs_start)
- [x] Blast rules (asked Dec 25): cars thrown 1.6-1.8x as far, rivals stunned 1.2 s (crewmates only pushed), tank starts empty and warms up one blast in 15 s, a gem brought home loads one at once (each gem pays a crew once), two at most. Pips by the name show the tank
- [ ] Watch how the crews use the new blasts: blasts per match, share with a rival in range, whether anyone saves two
- [ ] Arms season PAUSED at gen 3,950 (Dec 26, VM deleted; everything needed to resume is in runs/arms, runs/heist and runs/vm-backup): learned to drive any body until gen 1,500, then bodies are selected: garage of 4 sets per crew, 4 on trial, 5% of newcomers carry a stolen part
- [ ] After selection starts: `crews judge --kitb frozen|bare|clone0..2|swap`: do joints, arms, mixed crews and own bodies earn their keep?
- [ ] Then: new brains (Slim, Octopus, Rewirers), extinction with 6 crews
- [x] (reports/Evolving bodies and brains for BUMP.md) Second research round: neurons, brains, learning algorithms; maybe different kinds per crew
- [ ] Idea, next season: Convoy (the vaults are trucks that drive)

## Repo + hype clip
- [x] .gitignore (runs, data, target, .venv, pycache)
- [x] First commit, pushed to Car-Bumping-Reinforcement-Learning (public) as the new master; the old PPO code is on `legacy` + tag `pre-bump`
- [x] Very short README with the clip (media/bump.gif inline, media/bump.mp4)
- [x] Clip v1 (gen 14,415): `heist scan` over 4,000 matches on the VM; seed 383 (sinkholes, 4 crews) for the opening, seed 2524 (fortress) for the buzzer robbery. Filmed with tools/clip/film.mjs (virtual clock, scripted camera, slow-mo, captions); plans, brains, scan and the 1080p60 master in runs/clip/. ffmpeg: concat A+B+C, 0.5 s crossfade into end.png, mp4 crf 17, then 1280x720@30 for the repo and a 640px 12 fps 128-colour GIF
- [x] Champion crews frozen in web/champions/heist.json (`make champions`); the page falls back to them with no server, so plain static hosting works
- [ ] Maybe: GitHub Pages, for a playable link in the README
- [ ] Maybe: a new clip every so often as the crews learn new tricks (audio: none yet)

## Housekeeping
- [x] Stop/delete the training VM when the run is done (deleted Dec 26 with its disk, after a checksum-verified copy of all files)
