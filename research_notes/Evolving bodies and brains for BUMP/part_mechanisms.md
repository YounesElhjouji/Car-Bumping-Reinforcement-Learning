# Mechanisms: shapes and moving parts for evolving 2D vehicles

How to read this. "Cited findings" are what a source says. "Inferences" are mine. Two pieces of evidence are my own work and are labelled as such:
- **Recount**: I took the published robot-combat match counts and tested them for cycles and significance.
- **Toy test**: a small Python copy of BUMP's car and loot physics (constants read from `sim/src/world.rs` and `sim/src/heist.rs`), used to see which nose shapes keep loot through a 90° turn. One car, no opponents, no cost for the part's weight. It shows direction, not final numbers.

BUMP facts that shape everything below, read from the source on 2026-12-25: the engine is custom (not Box2D); cars are single capsules (0.8 m half-segment, 0.95 m radius, mass 1); loot is a disc (gem radius 0.7 m, Core 1.55 m, Hex 0.8 m); there are no joints; each pair of bodies gets one contact per step; vaults are dead-end round rooms behind a throat whose clear width is about 4.1 m (5 m between wall centrelines).

## 1. Combat robotics: which archetype beats which, and is there win-rate data?

### Takeaway
Builders describe a rock-paper-scissors, but the best public dataset I found does not show one at the level of broad archetypes: "lift" is simply best and the ordering has no cycles. Counters appear one level down, in the choice of front end, which is why builders swap fronts for each opponent.

### Cited Findings
**Win-rate data**
- Archetype win rates, 1994–2016, robots with 4+ matches: grip 59%, lift 59%, static (wedges, rammers) 56%, strike 56%, spin 46%, flip 44%, other 28%. Notable matchups (row beats column): lift over strike 70%, grip over spin 75%, lift over spin 66%, strike over grip 67% — [DENKBOTS deep dive, Figure 5](https://denkbots.com/2016/06/10/combot_deepdive/)
- The same analysis calls spinners over-represented for their results, and finds designs with more complicated moving parts are generally less durable — [DENKBOTS deep dive](https://denkbots.com/2016/06/10/combot_deepdive/)
- Raw 1994–2015 counts: lift beat spin 78–42 and strike 36–17; static vs spin was nearly even at 133–121; grip vs spin 13–11 — [DENKBOTS sub-type analysis](https://denkbots.com/2016/03/17/combot_submeta/)
- In two small weight classes in 2016, plain wedges had the highest mean lifetime win rate (65% and 50%) and spinners the lowest or near it (39% and 35%). Yet the top-ranked robot in each class was a spinner — [Team Run Amok](https://www.runamok.tech/RunAmok/weapon_2016.html)
- 2021 BattleBots season, 60 robots: no weapon category differed significantly from another in wins; knockouts were the only significant predictor — [Mash 2023](https://doi.org/10.58809/freg1477)
- By 2024 an NHRL writer called four-wheel-drive vertical spinners "currently the most dominant class of robot in the sport" (opinion, not data) — [NHRL 3 lb preview](https://www.nhrl.io/2024-world-champs-3lb)

**Stated counters**
- A front wedge typically counters a horizontal spinner by deflecting its hits; forks typically counter a wedge by getting lower and lifting it — [NHRL 12 lb preview](https://www.nhrl.io/2024-world-champs-12lb)
- The same preview names a real three-way among 2024 contenders: an extra-wide control robot beats a long tail-swinger (the tail cannot reach round the wide wedge); the tail-swinger beats a big-wheeled spinner (hits its large exposed wheels); the big-wheeled spinner beats the wide control robot (climbs over the wedge) — [NHRL](https://www.nhrl.io/2024-world-champs-12lb)
- Wide rather than long bodies are considered good for control, because opponents struggle to get round to the sides — [NHRL](https://www.nhrl.io/2024-world-champs-12lb)
- Several independent hinged forks beat one wide wedge, because a wide edge rides on the highest point of the floor while each fork finds its own low spot. The advice is to swap to forks against wedges and drums, and back to a wedge against other weapons — [Ask Aaron](https://www.runamok.tech/AskAaron/design.html)
- Forks come in types with their own counters: short sharp forks are out-reached by long ones; long "reach" forks slide into the gaps between shorter forks but are heavy and weak from the side; soft "corralling" forks on the front corners stop an opponent sliding out of a pin — [Combat Robots Wiki](https://wiki.combatrobots.org/weapons/control-wedges/) (secondary; it cites a builders' guide)

**Reconfigurable fronts**
- One 12 lb robot lists separate anti-vertical and anti-horizontal fronts, plus long forks, a hinged mini-wedge and two arm lengths — [Creature build page](https://matt-nolan11.github.io/projects/creature/)
- A BattleBots team member says their robot ran a different configuration for every opponent, limited only by total weight — [Switchback interview](https://www.youtube.com/watch?v=n1NPuUJ0tAw)
- A West Point team scored attachments against each other and concluded that two different attachments on opposite sides counter more of the field than one, because the driver chooses which end to present. Their matrix is the authors' judgement from watching matches — [Becker et al. 2022](https://www.ieworldconference.org/content/WP2022/Papers/42-GDRKMCC-22.pdf)

**Robot sumo**
- Wedge or scoop robots are "generally the most successful", so everyone builds one, and wedge against wedge comes down to other factors. One champion beat them with loose, unequal-length rods that ride up the wedge and catch any nook. Its builder says the counter is an ultra-slick surface with no openings and rounded sides — [Robot Room](https://www.robotroom.com/NumberTwo3.html)
- Rules cap starting size but allow unfolding after the start. The same robot drops its rods with a motor in under a second, and is vulnerable until they are down — [Robot Room](https://www.robotroom.com/NumberTwo3.html)
- A student team considered a design that unfolds to double length: harder to get round, and it forms a catching pocket, but it offers a large surface to hit and may be less dense — [NAU capstone report](https://sce.nau.edu/capstone/projects/ME/2017/SumoBotA/Final%20Report.pdf)

### Inferences
- **Recount.** Of the 21 archetype pairs in the raw counts, 20 have a winner and one is tied (flip–grip, 2–2). There is no three-way cycle; the order is lift > static > strike > grip > spin > flip > other. Only five edges pass p < 0.05 uncorrected: lift over spin (p = 0.001), lift over strike (0.013), and spin, lift and static over "other". The page's caption says the top row is the winner, but its own sub-type totals show the row is the winner; I used that reading.
- **One cycle does appear at sub-type level:** fork beat lifter 6–2, lifter beat drum 16–7, drum beat fork 5–1. No edge is significant alone (p = 0.29, 0.09, 0.22), and with this many sub-types some cycles would appear by chance. Suggestive only.
- **Most of this does not transfer directly.** Wedges, lifters and flippers win by getting underneath and stealing tyre grip. BUMP has no height. Copying a "lifter" would need an invented rule, which breaks "shape is function". The planar lessons that survive are width, reach, catching edges versus smooth surfaces, hitting the ends of long parts, and choosing which end to present.

### Gaps
- No archetype-versus-archetype table for 2017–2026. NHRL publishes per-robot records but I found no weapon-type matchup data.
- Rule sets and safety limits shape these results, so percentages should not be used as balance targets.

## 2. Animal weapons: what shape does, and what it costs

### Takeaway
Weapon shape tracks fighting style, and catching or interlocking shapes go with wrestling, smooth or short ones with stabbing. Cost follows weight and leverage rather than how extravagant the weapon looks.

### Cited Findings
**Shape matches function**
- Horns of three rhinoceros beetle species were stronger and stiffer under the loads of their own fighting style than under another's. The styles: a fork that pries and twists, a two-horn pincer that lifts and squeezes, a slender "fencing sword" that lifts and pushes sideways — [McCullough et al. 2014, PNAS](https://www.pnas.org/doi/full/10.1073/pnas.1409585111)
- Across 21 bovid species, horns with a large "catching arch" go with wrestling (r = 0.48) and against stabbing (r = −0.68). Long reach goes with fencing; thick, recurved horns with ramming — [Lundrigan 1996](https://doi.org/10.2307/1382822)
- Bovids with inward-facing tips tend to wrestle; deer with more than five tines tend to be large and to fence — [Caro et al. 2003](https://link.springer.com/article/10.1007/s00265-003-0672-6)

**Getting stuck together**
- Branching in antlers seems to have evolved for interlocking, enabling pushing fights — [Landete-Castillejos et al. 2019](https://doi.org/10.1016/j.bone.2019.115046)
- Greater kudu have the largest catching arch relative to horn length, and combatants have been found dead with horns inextricably locked — [Lundrigan 1996, citing Walther](https://doi.org/10.2307/1382822)

**Pincers: leverage and grip**
- Stag beetles bite with 6.76 N at the tooth halfway along the jaw but only 2.36 N at the tip — [Goyens et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4223912/)
- The large mid-jaw teeth have no structural role; they appear to exist for grip. The jaw base twists more easily than it bends, which protects against overload while keeping hold — [Goyens et al. 2016](https://royalsocietypublishing.org/rsif/article/13/114/20150768/64606/Role-of-stag-beetle-jaw-bending-and-torsion-in)
- Fiddler crab claws trade force for speed: closing force grows only as claw length^1.17–1.36 (2 would be proportional), while closing speed rises — [Levinton & Allen 2005](https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/j.0269-8463.2005.00968.x)

**Latch and spring**
- Trap-jaw ants close their jaws at 35–64 m/s in about 0.13 ms. The same strike against the ground or an intruder throws the ant itself: about 22 cm backwards, or 7 cm up — [Patek et al. 2006, PNAS](https://www.pnas.org/doi/10.1073/pnas.0604290103)
- The strike is fired by touch-sensitive trigger hairs, with a 4–10 ms reflex; a catch holds the jaw open while a slow muscle loads it — [Gronenberg 1995](https://link.springer.com/article/10.1007/BF00219064)
- General principle: springs store energy, and latches control when and how fast it comes out — [Longo et al. 2019](https://journals.biologists.com/jeb/article/222/15/jeb197889/223378/Beyond-power-amplification-latch-mediated-spring)

**One-way grip and hitchhiking**
- A robotic remora disc held harder against backward pull as its ridges were raised from 0° to 16°: 20.9 N to 35.6 N on a smooth surface — [Wang et al. 2017](https://www.science.org/doi/10.1126/scirobotics.aan8072)
- Natural one-way friction can be modest: snake belly scales are typically about 10% grippier backward than forward, up to 20% — [Wu et al. 2020](https://doi.org/10.1088/1748-3190/ab9e51)

**Living doors**
- Turtle-ant soldiers block nest entrances with their heads. Disc- and dish-headed forms lock into holes that fit one head; square- and dome-headed forms block larger holes as a group — [Powell et al. 2020, PNAS](https://www.pnas.org/doi/10.1073/pnas.1913750117)
- In a field test nearly all nests with large entrances were dead within a week. Nests that survived to the end had small entrances and at least one soldier — [Powell et al. 2017](https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/1365-2435.12926)

**Costs**
- Stag beetle: jaws and enlarged head are 27% of body weight and make flight 26% more costly, almost all from weight; size and shape alone add under 0.1%. Running is unstable and about 40% more costly — [Goyens et al. 2015](https://royalsocietypublishing.org/doi/10.1098/rsif.2015.0222)
- Rhinoceros beetle horns are only 0.5–2.5% of body mass and raise flight force by under 3%. The authors suggest this cheapness may have allowed their diversity — [McCullough & Tobalske 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3619469/)
- A fiddler crab's claw (up to half its body mass) lowers endurance but not top sprint speed — [Allen & Levinton 2007](https://doi.org/10.1111/j.1365-2435.2006.01219.x)

### Inferences
- Charge parts for mass, and place that mass where the part is. A long arm then turns slowly, hits hard at the tip, and is levered easily by others, with no hand-written penalty. The current simulator uses a fixed mass and inertia, so this needs adding.
- Tip force should fall with arm length (torque divided by length). That one rule gives a natural long-weak-fast versus short-strong-slow choice.
- A grip should slip or break at a set load, like the twisting jaw base, rather than hold forever.

### Gaps
- How often antlers lock in the wild: I did not find a rate.
- The PNAS beetle paper gives its stress values in figures; I did not extract them.

## 3. Passive geometry: what holds, what sheds, what lets things in but not out

### Takeaway
One contact point cannot hold a pushed object; two or more can. BUMP's round nose against round loot is the worst case. In the toy test, side lips about as long as the gem is wide mattered far more than the angle of a V.

### Cited Findings
**Pushing**
- Pushing with a single contact point is inherently unstable without feedback — [Lynch 1996, CMU thesis](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/lynch_kevin_1996_1/lynch_kevin_1996_1.pdf)
- With several contact points there are pushing directions for which the object stays fixed to the pusher — [Lynch & Mason 1996](https://journals.sagepub.com/doi/10.1177/027836499601500602)
- A two-point push acts as "natural mechanical feedback" that tolerates unknown friction — [Zhou & Mason, Pushing revisited](https://publications.ri.cmu.edu/storage/publications/2018/11/isrr17_contributed_new.pdf)
- A disc with a frictionless edge cannot be rotated by pushing at all — [Lynch 1996](https://publications.ri.cmu.edu/storage/publications/pub_files/pub1/lynch_kevin_1996_1/lynch_kevin_1996_1.pdf)

**Caging: preventing escape without gripping**
- A cage is an arrangement from which the object cannot get far away, even though it can still move. Every two-finger cage can be turned into a grasp simply by closing (or opening) the fingers — [Rodriguez, Mason & Ferry 2012](https://publications.ri.cmu.edu/storage/publications/pub_files/2012/6/ar-rss11-ijrr-final.pdf)
- "Energy-bounded" cages formalise partial cages: open shapes that hold as long as the disturbance stays below an escape energy, including during constant-velocity pushing — [Mahler et al. 2018](https://doi.org/10.1109/tase.2018.2831724)

**Limits on concavity in robot football.** This is the closest existing analogue to stealing loot from a carrier.
- Small Size League: 80% of the ball's area, seen from above, must stay outside the robot's convex hull; another robot must be able to take the ball; dribbling is capped at 1 m — [SSL rules 2026](https://robocup-ssl.github.io/ssl-rules/sslrules.html)
- Middle Size League: the ball may enter the hull by at most a third of its diameter, and "it must be possible for another robot to take possession" — [MSL rules 2025](https://msl.robocup.org/wp-content/uploads/2024/12/Rulebook_MSL2025_v26.0.pdf)
- Junior league: a 1.5 cm maximum capture depth — [RoboCupJunior 2027](https://robocup-junior.github.io/soccer-rules/master/rules.html)

**Ploughs**
- A hinged V-plough switches between V (break through), straight (sweep aside) and scoop (carry). The maker's product manager claims the scoop raises carrying capacity by 30% — [Compact Equipment 2024](https://digital.compactequip.com/articles/the-perfect-plow)
- Box pushers add side walls to stop material spilling off the ends; user testimonials collected by a manufacturer claim 25–60% time savings — [Pro-Tech study](https://snopusher.com/wp-content/uploads/2014/11/Sno-Pusher-Productivity-Study.pdf) (vendor evidence)

**Traps and funnels**
- Self-driven rods collect in a V-shaped obstacle when its angle is below roughly 120° and escape above it. The effect is all-or-nothing, and more random turning lowers the threshold — [Kumar et al. 2019](https://arxiv.org/abs/1803.02278), first predicted by [Kaiser et al. 2012](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.108.268307)
- Fish-trap funnels at 40° and 60° retained 0.62 and 0.61 of fish; a 90° opening retained 0.51 — [Prajith & Madhu 2022](https://epubs.icar.org.in/index.php/FT/article/view/120864)
- Adding one-way "retention fingers" to lamprey traps gave 100% retention, but the likelihood of entry was highest without fingers — [Hrodey et al. 2024](https://www.mdpi.com/2073-4441/16/23/3365)

### Inferences
**Toy test: share of 56 trials with the loot still on the nose after a 90° turn at full throttle** (8 starting offsets × 7 steering strengths, one car):

| Nose | Gem | Core |
|---|---|---|
| Round (today) | 0% | 4% |
| Flat bar, 1.9 m wide | 5% | 43% |
| V cradle, 120° | 25% | 71% |
| V cradle, 90° | 43% | 73% |
| Bar with 0.4 m side lips | 30% | 71% |
| Bar with 0.8 m side lips | 73% | 71% |
| Bar with 1.2 m side lips | 100% | 84% |
| Wide 2.6 m bar with 0.8 m lips | 77% | 100% |

- The pushing papers assume slow motion, where ground friction dominates. BUMP is fast: at 10 m/s in a 2 rad/s turn the gem needs about 20 m/s² sideways, against 4.5 m/s² of ground friction. That is why the lips matter so much here.
- Different loot rewards different fronts. A gem wants depth; the Core wants width. This is a source of role diversity inside a crew that needs no extra rules.
- Lips turned inward by 20° did worse in the toy test, but because they narrowed the opening below the gem's 1.4 m diameter. Opening width against loot diameter is the real variable. Below the diameter, a gem already inside cannot get out.
- **A deep scoop is probably the dominant design to fear.** Three separate robot-football leagues cap capture depth. BUMP should either cap depth, or make a full scoop slow, wide and easy to hook.
- **Stealing favours pulling.** Vaults are dead ends, so a pusher must get behind the loot inside the room. Anything that can drag loot backward (jaws, hooks, one-way flaps) opens a new way to steal.
- **Shedding.** The energy delivered along a surface's normal falls with the square of the cosine of the impact angle: 50% at 45°, 25% at 60°. A sloped flank halves a hit through geometry alone.
- **Sticking needs hooks, not friction.** With the simulator's car–car friction of 0.25, contact slides once the surface leans more than 14° from square. A catching edge must point back on itself.

### Gaps
- The 120° result is for crowds of vibrated rods. A single car that can reverse will escape. It says "a wide V still catches a head-on driver", no more.
- I found no controlled study comparing concave and convex pushers on round objects at speed; the toy test fills that gap only roughly.

## 4. Active mechanisms: latches, springs, clamps, tow links

### Takeaway
Almost every active mechanism reduces to two rest positions, a trigger, and a force at which it gives way. Physically linking cars is the strongest way to move something too heavy for one, and it is stable when pulling and unstable when pushing.

### Cited Findings
- An over-centre latch has two stable states with an energy hump between them. Pulling on the load presses it harder into place, yet a light flick of the lever opens it — [Jönköping University, Applied Mechanics](https://mechanics.ju.se/Mechanisms/OverCentre.html)
- A contact-triggered bistable gripper needed 1.72 N to trip when hit at its centre but 0.66 N when hit off-centre, with half the energy barrier — [Zhang et al. 2025](https://spj.science.org/doi/full/10.34133/research.0737)
- Another bistable gripper closes and opens with the same push, using no actuator of its own — [Weakly et al. 2021](https://doi.org/10.1109/robosoft51838.2021.9479209)
- Linked robots: in 15 s one small robot dragged a heavy object about 8 cm; a chain of two dragged it about 210 cm — [Groß et al. 2006](https://doi.org/10.1109/robot.2006.1642087)
- On a steep hill single robots failed 20 of 20 trials; linked pairs succeeded in 65%, and in trials of three robots 87% of robots completed the task — [swarm-bot hill study, EPFL](https://infoscience.epfl.ch/server/api/core/bitstreams/9222320b-504c-4cba-9e15-9e7fc8e0e329/content)
- Those robots connect through a ring that accepts a gripper over more than two-thirds of the perimeter, which makes linking easy from almost any side — [Groß et al., Swarm-Bots](https://sheffield.ac.uk/media/22904/download?attachment=)
- Backing up a trailer, which means pushing it, is an open-loop unstable problem — [Yoo & Chung 2010](https://doi.org/10.1109/robot.2010.5509235)
- In one small-scale test, once the hitch angle passed about 44° while reversing the driver could no longer recover. The limit depends on hitch and tongue lengths — [ar5iv 2207.07198](https://ar5iv.labs.arxiv.org/html/2207.07198)

**Simulation practice** (Box2D's documentation; the advice is general, though BUMP does not use Box2D)
- Concave bodies must be built from convex pieces, and other bodies can wedge in thin gaps between them — [Box2D best practices](https://github.com/erincatto/box2d/blob/main/docs/best_practices.md)
- Keep the mass ratio between joined bodies below about 10 to 1 — [Box2D best practices](https://github.com/erincatto/box2d/blob/main/docs/best_practices.md)
- Joints can report when a force threshold is passed, so they can be broken. At a 60 Hz step, joint springs should stay below 30 Hz — [Box2D simulation guide](https://box2d.org/documentation/md_simulation.html)

### Inferences
- **Most parts do not need joints.** A part that snaps between two angles can be moved by the simulator directly, with its contact points carrying the resulting velocity. Only jaws and tow links need a real constraint between two bodies.
- **Useful force scale.** A BUMP engine pushes at 26 (mass 1) and the Core resists with about 24, so a lone car barely moves it. A grip that breaks at 1.5–3 times engine force (about 40–80) would survive steady pulling and fail to turbo, a ram or a blast. The blast is a ready-made universal release.
- **State changes need a cost to be readable and fair:** a visible wind-up of roughly 0.2–0.4 s and a lockout after. The robot-sumo champion's exposure while unfolding is the natural model.
- **Risk.** The current solver makes one pass and one contact per pair, and applies friction only while bodies are closing. Two hooked concave cars will probably jitter or gain energy. Sub-steps or repeated passes should come before any hooking part, and evolution will exploit whatever is left.

### Gaps
- Tow-hitch figures are from wheeled trailers; BUMP's tyre model differs. Treat "pull stable, push unstable" as the only transferable claim.

## 5. Modular-vehicle games: what designers say about avoiding one dominant design

### Takeaway
Left alone, players converge on one best build. Designers report three remedies: more than one budget, parts with different functions rather than different strengths, and occasional disruption of the environment.

### Cited Findings
- "If it's left alone, people find the best robots, and those are the de-facto best, and so creativity is hampered." The same director says the game partly balances itself, because others look for a counter-build, and that he deliberately adds "a little bit of chaos" at intervals — [Simmons interview, 2016](https://www.mmorpg.com/interviews/robocraft-interview-steaming-through-change-2000105456)
- The same team moved from parts that get stronger by tier to parts that are equal but combine differently — [Simmons interview](https://www.mmorpg.com/interviews/robocraft-interview-steaming-through-change-2000105456)
- One budget was not enough: a developer balanced on weight alone until the game's AI built a heavy tank with up to 14 shotguns, then added energy as a second limit tied to the leg part that already defined each build — [Bombdog Studios 2013](https://bombdogstudios.com/blog/state-of-the-game-91-generator-design-plans/)
- Letting copies of one useful part stack led skilled players to carry ever more of it; the developer responded by capping it — [Grid Sage Games 2021](https://www.gridsagegames.com/blog/2021/04/design-overhaul-1-capping-inventory/)
- "'Predictable' is more important than 'realistic'", and players must be able to see why a build failed — [Trailmakers dev update 6, 2017](https://store.steampowered.com/news/posts/?appids=585420&enddate=1505305978)
- On art: part detail must not overwhelm the whole vehicle, and two similar wheel designs at different sizes were not obvious to newcomers until one was redesigned — [TerraTech art director](https://www.indiedb.com/news/dev-diary-designing-terratechs-vehicle-building-blocks)
- Units should differ in what they do, not just how much, and the function should be observable — [Harvey Smith, GDC 2003 slides](https://slideplayer.com/slide/4321830)
- Counter-cycles act as an "emergency brake" on runaway strategies even when the numbers are off, but relying on them alone is lazy design — [Schreiber, Game Balance Concepts](https://gamebalanceconcepts.wordpress.com/2010/09/01/level-9-intransitive-mechanics/)
- A pure rock-paper-scissors with equal payoffs is a bad game. It works when options have different costs, can be mixed, can be changed mid-game and are not all-or-nothing — [GDC 2010 talk notes](https://rewardingplay.com/2011/02/23/gdc-2010-design-in-detail-4/)
- In evolution itself: competing simulated creatures fighting over a cube sometimes traded the lead many times, and sometimes one side stayed ahead throughout. The most successful strategy in that group was two arms, one batting the cube aside and the other catching it; another covered the cube to block access — [Sims 1994](https://karlsims.com/papers/alife94.pdf)

### Inferences
- **Use few parts and few sockets:** front, rear and one matched pair on the flanks. One part per socket prevents stacking by construction.
- **Use two budgets.** Mass (paid in acceleration and turning) and a separate limit on moving parts or trigger energy.
- **BUMP already has the disruption designers ask for:** five maps, mixed crews, and three kinds of loot that want different fronts.
- **The switch matters.** A part that can change state mid-match turns a lost matchup into a decision, which answers the main objection to rock-paper-scissors.

### Gaps
- These are designers' accounts of human players. I found no study measuring how part count affects diversity in evolved vehicles.

## 6. The catalogue: 11 most promising mechanisms and their minimum genes

### Takeaway
Most of the list can come from one building block: a pair of hinged arms with two rest angles, a length and a trigger. Start with the morphing front, box scoop, barbed horns, smooth flanks and jaws; they form the best-supported counter-cycle.

### Cited Findings
- The evidence for each entry is in sections 1–5. The "basis" column below names it, so that no claim here rests on a new source.

### Inferences
All gene ranges are my starting guesses, scaled to a 3.5 × 1.9 m car. "Capsules" is the number of extra collision shapes, matching how the simulator already represents bodies.

| # | Part | How it works in the plane | Beats | Loses to | Minimum genes | Capsules | Basis |
|---|---|---|---|---|---|---|---|
| 1 | **Morphing front**: two hinged wings, prow ⇄ bar ⇄ scoop | Swept back it sheds hits and splits traffic; swung forward it carries | Any fixed front, if it switches in time | Being hit during the switch | wing length 0.6–1.4 m; angle A; angle B (−50° to +80°); trigger | 2 | V-plough modes (§3); swapped fronts (§1) |
| 2 | **Box scoop**: bar with side lips | Two or more contacts hold loot through turns | Prows and round noses, on loot delivered | Barbs that catch its lips; side hits; being blocked at a door while loaded | width 1.4–2.8 m; lip length 0–1.2 m | 3 | Toy test; pushing theory; football caps (§3) |
| 3 | **Barbed horns**: smooth when folded, back-swept hooks when open | A hook past square cannot slide off, so both cars are tied together | Scoops, open wheels, long arms | Smooth flanks; being dragged by a stronger car or toward a pit | horn length; hook angle 90–150°; open/closed trigger; break load | 2–4 | Antlers, kudu (§2); sumo rods (§1) |
| 4 | **Smooth flanks**: sloped side skirts | Nothing to catch; a 45° face halves the hit | Barbs, jaws, glancing rams | Scoops in the loot race (extra mass, no carrying); a trap that surrounds it | slope 0–60°; length covered; added mass | 2 | Sumo builder's counter (§1); cosine rule (§3) |
| 5 | **Jaws**: two arms that close and latch | Surrounds, then holds; can pull loot backward out of a vault | Rams and tails (no run-up once held); loot carriers | Smooth flanks; blast; a third car hitting the locked pair | arm length; mouth width; closing torque; trigger (touch or button); hold time or break load | 2 + 1 link | Caging (§3); stag beetle and crab leverage (§2) |
| 6 | **Spring ram**: slow to load, instant release | Stored energy arrives in one or two steps; fired at a wall it throws the car clear | Door-bars, jaws before they close, stationary carriers | Slopes; anyone who baits the shot | stroke 0.3–1.0 m; stored energy; reload time; touch or timed trigger | 1 | Trap-jaw ant (§2) |
| 7 | **Swing tail**: weight on a rear boom | Turning the car whips the tip into flanks behind wide fronts | Narrow wedges and scoops, from the side | Extra-wide fronts; crowds; its own slow turning | boom length 0.8–2.0 m; tip mass; hinge stiffness (0 = free) | 1–2 | NHRL three-way; West Point design (§1) |
| 8 | **Door-bar**: arms that swing out sideways | Widens the car to fill a doorway | Loaded carriers coming home; thieves leaving | Spring ram or two cars pushing at one end | extension per side 0–0.8 m; deploy time; bracing load | 2 | Turtle ants (§2) |
| 9 | **Tow hook**: rear coupler to a crewmate or the Core | Two engines act on one load; stable when pulling | Heavy loot; single door-blockers | Being rammed side-on; reversing (folds up); shared fate at pits | hook reach; pick-up arc; break load; release trigger | 1 + 1 link | Linked robots; trailers (§4) |
| 10 | **Anchor spurs**: feet that dig in | Trades nearly all speed for resistance to being pushed | Straight shoving; makes the door-bar work | Barbs and tow teams dragging it; being ignored | grip gain; speed loss; deploy time | 0 | Traction in sumo; my design, weakest evidence |
| 11 | **One-way flaps**: sprung fingers across a scoop's mouth | Loot pushes in easily, not out; allows reversing with it | Bumping loot loose from a carrier | Jaws; slower pick-up; also traps a Hex | rest angle; stiffness in; stiffness out | 2 | Lamprey trap fingers (§3) |

**Doorway arithmetic.** The throat is 5 m between wall centrelines, but the walls are 0.45 m thick on each side, so the clear gap is about 4.1 m (read from `heist.rs`). Cars are 3.5 × 1.9 m; a gem is 1.4 m across.
- Parked broadside, a car leaves 0.6 m free in total. That already blocks cars and gems.
- Facing out, ready to ram, it leaves 2.2 m, so a car or a gem can slip by if the blocker sits to one side. Arms of about 0.15 m per side stop cars wherever it sits; about 0.4 m per side stop gems too.
- So the door-bar's value is guarding while facing the enemy, not blocking as such, and short arms are enough.
- The same gap caps scoop width: a 2.6 m scoop has 0.75 m to spare on each side, and a 3.5 m one barely 0.3 m.

**One shared primitive.** Parts 1, 2, 3, 5, 8 and 11 are all "a mirrored pair of hinged arms", differing in where they mount, their two angles and their tip. A single record can describe them: *mount, length, angle A, angle B, tip hook length, stiffness, trigger, give-way load*. Evolution can then drift from a prow to a scoop to jaws without jumping between unrelated part types, and named parts become labels for regions of that space.

**The owner's example** ("a bumper that turns into something others get stuck on") is parts 1 and 3 combined: a smooth prow whose wings swing out with hooked tips.

**Proposed counter-cycles, by strength of evidence**

| Edge | Evidence | Grade |
|---|---|---|
| Barbs beat scoops and flat fronts | One champion sumo robot's rods against wedges; interlocking antlers | Moderate |
| Smooth flanks beat barbs | The same builder's stated counter; low catching arch goes with non-wrestling horns | Moderate to weak |
| Scoops beat smooth prows (on loot) | Toy test; pushing theory; football rule caps | Strong |
| Tail beats narrow front; wide front beats tail | One published three-way with match results | Moderate |
| Jaws beat rams and tails | Grip 13–11 over spin in raw counts; 75% in filtered data | Weak |
| Ram beats door-bar; door-bar beats carriers | Leverage argument; ant entrances | Weak, untested |

The first three close a loop: **barbs > scoop > smooth > barbs**. Two edges are about fighting and one is about scoring, so whether it holds depends on match pay-offs. It must be measured.

**How to check for real rock-paper-scissors before training on it**
1. Give every part the same scripted pilot and play all pairs, including the plain car, several hundred matches each on several maps.
2. Keep a part only if it clearly beats at least one other part and clearly loses to at least one (say 60–40 either way).
3. Look for loops in the resulting table. If the parts line up in a single order, as the robot-combat data did, change costs before starting evolution.
4. Repeat with evolved pilots, since a part a scripted driver wastes may be strong in trained hands.

**Look** (original directions, scrap but clean): one plain silhouette per function, readable from above: a comb of blunt tines, a folded prow with a visible hinge pin, a coil under a plunger, a counterweight on a boom. Show state by shape and position alone. Colour stays with the crew.

**Left out, and why:** lifters, flippers and low wedges (need height); full spinners (a damage weapon with little to do with moving loot, and they dominate fields where knockouts decide); telescoping reach (jaws and horns already cover it); suction and magnets (not visible as shape).

### Gaps
- No source tests these parts against each other in a loot game. Every edge above is borrowed from another setting except the scoop result.
- Gene ranges, break loads and wind-up times are untested guesses.
- Not verified first-hand: vendor plough figures, the wiki's fork taxonomy, and the kudu account, which is second-hand through Lundrigan.
