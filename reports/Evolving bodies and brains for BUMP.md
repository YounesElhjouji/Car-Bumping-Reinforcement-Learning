# Fix the Signal, Then Evolve Bodies

BUMP should clean up how it learns before it changes what learns. The current plateau looks mostly like a noise problem: on two frozen crews, **at most 2.9% of the difference between a pair of test matches is real signal**, and over 37,650 generations the brains' weights moved almost exactly as they would have under pure noise. A cleaner signal, and a goal that pays for winning instead of pushing, cost almost nothing extra on the present VM, so they come first. Bodies come next: one chassis, three slots, and one family of hinged front arms that can be a prow, a scoop or barbs, with every part paid for in weight and leverage, and with brains taught to drive any body before any body is judged. Bodies will separate the crews on screen sooner than exotic neurons will. Keep the present brain as the reference, add a slimmer one, then one with a small controller per body part. Test the self-rewiring brain third, behind a gate, not first. Extinction needs six crews rather than four, plus a rule that protects variety. Learning across a best-of-five series comes late, because crews must differ before there is anything to learn about an opponent. Long-run surprise will come mainly from adding new parts, since the parts list sets the limit on what evolution can find.

Three kinds of claim appear below, and they are kept apart. **Measured** means taken from this project's own saved brains, training logs or code. **Published** claims carry a link. **Judgement** marks my inference or guess, and it covers every recommendation and every pass mark in the plan. Several measured numbers come from frozen brains playing test matches, not from training runs, and each is flagged where it is used. "Win points" are percentage points of win rate. Places where the research notes disagree are marked **Conflict**.

## At most 3% of a match pair's result is signal

Each crew's brain is a list of 32,509 weights shared by its three cars. It is trained by an evolution strategy (ES). Every generation the trainer makes 48 pairs of slightly altered copies, one nudged in a random direction and one in the opposite direction. Both copies play the same match set-up, and the brain moves toward whichever nudge scored better. (One note assumed 40 pairs, which is the code's default. The saved run settings say 48, with two match set-ups per pair.)

**Measured, from saved snapshots of all four crews:** a typical weight moved 0.00450 per square root of a generation, against 0.00451 for a simulated trainer fed nothing but noise. Steps taken 500 generations apart had no correlation at all. **Measured, on two frozen brains:** 48 random nudges, each tested over 12 shared matches, could not be told apart, which gives the 2.9% ceiling (a 95% upper bound). Some learning did get through. Loot banked against scripted crews rose in every crew between roughly generations 14,500 and 30,000, then flattened or fell.

The number of pairs is not fatal in itself. An ES whose estimated direction had only 3.9% correlation with the true one still reached 97% accuracy on handwritten digits, a task with no match-to-match luck ([Zhang et al. 2017](https://arxiv.org/abs/1712.06564)). BUMP's 48 pairs would give about the same 3.8% if matches were noiseless. Luck in the matches cuts that to about 1% at best, even with each nudge tried in two set-ups (my arithmetic from the measurements above).

**Conflict: is the plateau the brain's fault or the training's?** The earlier report blamed a small brain and a collapsed style, and said swapping ES variants would not help. BUMP has since moved to a much larger brain with attention and memory, in a new game, and has levelled off again. That is not a controlled comparison, but together with the noise measurements it shifts the blame. Recommendation: treat the training signal as the first suspect. The earlier report was right on one point. Cleverer optimisers are a poor buy here, because most of them reuse past direction estimates, and those are noise.

### Four cheap fixes, and what is known about each

**Average the weights.** Playing with the average of the last 5,000 generations' snapshots, instead of the latest one, won **3.5 ± 1.2 more win points** (one standard error) over 2,400 fresh paired matches. This was measured on frozen brains at one point in training. It can be used on screen today. Averaging also helped in published reinforcement-learning tests, on 5 of 6 Atari games and 4 of 4 simulated-robot tasks ([Nikishin et al. 2018](https://www.gatsby.ucl.ac.uk/~balaji/udl-camera-ready/UDL-24.pdf)).

**Test several crews in one match.** Today only one crew per match is being tested. Seating altered copies of three crews together, in a balanced four-match pattern, gave 2.75 times more information per match, again on frozen brains. The mix I recommend keeps one past or scripted crew in every match, so the realistic gain is smaller: 108 comparisons per crew per generation instead of 48, or **about twice the information** after allowing for slightly noisier matches (my arithmetic).

**Take smaller steps.** Cut the learning rate from 0.005 to about 0.0015. Published theory and tests agree that the best step size shrinks as noise grows ([LRA-CMA-ES 2025](https://dl.acm.org/doi/10.1145/3698203)). The exact value is a guess.

**Make weight decay real.** Weight decay is a steady pull of every weight toward zero. In the current code it is about 3,000 times weaker than the noise beside it, so weights have grown about sevenfold and the test nudge has shrunk from 22% to 3% of a typical weight (measured). Removing weight decay wrecked the two hardest tasks in one published comparison, with Humanoid falling from 1,867 to 182 ([Pagliuca et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7805676/)). The four fixes have not been tested together.

### The goal pays for pushing, and pushing is what grew

Push credit pays a crew for metres of loot moved toward its own vault. It was added so that random brains had something to learn from. **Measured in the training log:** over the last 1,000 generations it made up 62 of the average 110 fitness points. Since the last rule change, at about generation 20,300, push credit has risen by 8.2 points per crew on average while total fitness has risen by only 6.6. Banked loot fell in three of the four crews. One caution applies: loot is contested, so it can stay flat while everyone improves, whereas push credit is not contested.

This is a known trap. In simulated sumo and kicking games, agents whose helper reward faded out early beat agents that kept it, because the latter "end up optimizing for a particular component of the dense reward" ([Bansal et al. 2017](https://arxiv.org/html/1710.03748)). So fade push to zero and pay for loot margin plus winning.

The best published cure for a competitive plateau is a keep-or-revert check: accept a change only if it also helps against opponents the crew did not train on. In a predator–prey study using the same family of ES, that method scored 0.572 and 0.720 for the two sides, against 0.415 and 0.613 for the best archive method ([Nolfi & Pagliuca 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11791907/)). It is one task, from the group that invented the method.

None of this can be judged on the present scoreboard, which plays 36 matches per entry and is accurate to about ±8 points. The notes propose 2,400 paired comparisons to detect a 3-point gain. By my calculation that catches such a gain only about 70% of the time. **3,000 pairs, about a minute of simulation at the current 105 matches a second**, raises it to 80%.

## Three slots and one hinged arm make bodies worth watching

### Keep the recipe simple and the shapes physical

For small bodies, a plain parts list evolves as well as elaborate growth rules, while networks that "paint" a shape do clearly worse ([Veenstra et al. 2019](https://doi.org/10.1145/3319619.3322054)). Forcing left and right to match also speeds the search ([RoboGrammar 2020](https://dl.acm.org/doi/10.1145/3414685.3417831)). So use one chassis with a nose slot, one mirrored flank slot and a tail slot. Every combination is then a valid car that a viewer can read from above.

**Conflict: a catalogue of separate parts, or one continuous family?** One note proposes about eight distinct parts per slot, or 2,048 layouts. The other shows that most useful fronts are the same object: a mirrored pair of hinged arms with a length, two rest angles, a tip and a trigger. Recommendation: use the continuous family for the nose and a short catalogue for flanks and tail. When a body changes suddenly, its brain drives it badly and selection kills it, and inherited brains help most when the child resembles the parent ([2026 preprint](https://arxiv.org/html/2601.03813)). Arms that drift from prow to scoop avoid the jump. A swinging tail weight and a smooth side skirt really are different objects, so they belong in a catalogue.

Start with few options: the arm family for the nose, plain or smooth-skirted flanks, and a plain or weighted tail. Add chassis sizes later. When size is free, evolution takes all of it. In one ordinary single-population study every robot converged on the maximum allowed size ([De Carlo et al. 2020](https://doi.org/10.1109/ssci47803.2020.9308433)). The price should therefore be physical: a part's weight sits where the part is, so a long arm turns slowly and gets levered around. The simulator currently gives every car the same mass and turning inertia, so this has to be built.

### A scoop is the strongest part, and the one to fear

BUMP's round nose was the worst loot carrier of the noses tested. The table comes from a **toy copy of the game's physics**: one car, no opponents, no weight cost, 56 trials per cell. It shows direction, not final numbers.

| Nose | Gem kept through a 90° turn | Core kept |
|---|---|---|
| Round (today) | 0% | 4% |
| Flat bar, 1.9 m | 5% | 43% |
| V cradle, 90° | 43% | 73% |
| Bar with 0.8 m side lips | 73% | 71% |
| Bar with 1.2 m side lips | 100% | 84% |
| Wide 2.6 m bar with 0.8 m lips | 77% | 100% |

Gems reward depth and Cores reward width, which gives crewmates a reason to carry different fronts without any new rule. A deep scoop could also win everywhere. Robot-football leagues limit capture depth for this reason; one lets the ball enter a robot's outline by at most a third of its diameter ([RoboCup MSL rules](https://msl.robocup.org/wp-content/uploads/2024/12/Rulebook_MSL2025_v26.0.pdf)). The vault doorway gives a natural limit on width: its clear gap is about 4.1 m (measured in the code), so a 2.6 m scoop fits and a 3.5 m one barely does.

The best candidate for a rock-paper-scissors loop is **barbs beat scoops, scoops beat smooth prows on loot, smooth sides beat barbs**. The middle link has strong support from the toy test and from pushing theory. The outer two rest mainly on one champion sumo-robot builder's account ([Robot Room](https://www.robotroom.com/NumberTwo3.html)) and on animal horns. Real robot combat is a warning here: across the 21 pairings of broad weapon types in published match counts ([DENKBOTS](https://denkbots.com/2016/03/17/combot_submeta/)), a recount done for the notes found a single ranking and no loop. The loop has to be measured in BUMP before anyone trains on it.

**Conflict: build the hook first?** One note makes bumper-to-hook the first switching part. The other points out that the engine resolves one contact per pair of cars in a single pass, so two hooked cars will probably jitter or gain energy, and evolution will exploit it. Recommendation: ship prow-to-scoop first and add barbed tips once hooked cars pass a stress test. The owner's example, a bumper that others get stuck on, is then the same arms with barbed ends. It arrives second, not as a separate system.

### Teach the brain every body before judging any

The best-documented failure in this field is that a new body looks bad only because its brain has not adapted. In one study large body changes stopped after generation 50 of 5,000. Protecting newly changed bodies from competition raised the distance travelled by 47% ([Cheney et al. 2018](https://arxiv.org/abs/1706.06133)). Telling the controller what body it has also matters a great deal: removing that description cut reward on unseen robots from about 2,700 to 300, values read off a chart ([MetaMorph 2022](https://arxiv.org/abs/2203.11931)). Both results come from single simulated robots learning to move; the notes found nothing comparable for team games.

**Conflict: how long should a new body be protected?** The body notes suggest about 200 generations, or 25 minutes. The training notes show measurable progress taking thousands of generations. Both cannot hold: at the present signal quality, 200 generations is drift, not adaptation. Recommendation: put the weight on the brain's ability to drive an unfamiliar body at first try, and set the protection time by measurement. Give a trained crew a new body, count the generations until its win rate stops recovering, and use that number. Averaging adds a catch. An average spanning thousands of generations has barely seen a body introduced 200 generations ago, so judge new bodies with both the averaged and the latest brain.

After that, each crew keeps a garage of about four body plans and trains its one brain across all of them. A new body replaces the most similar one in the garage, not the weakest, which preserves variety. Every match in a comparison block must use the same bodies, or body differences will drown the training signal.

### A switch must earn its keep

Parts that change state mid-match do get used, but only when different moments need different shapes and exploration is forced. In a 2026 study, removing forced random switching cut one task's score from 1.98 to 0.34 ([Xiong et al. 2026](https://proceedings.mlr.press/v306/xiong26h.html)). BUMP has its own evidence. After blasts were given a 15-second recharge and a stall, Vipers learned to save them, while Ghosts still fire about 12 per match (measured in the training log).

So give the arms a visible swing of about 0.3 seconds, a short lockout, and a drawback in each position. Train them locked in each position before unlocking them. Then apply the **lock test**: replay matches with the part frozen. If freezing it costs no wins, the crew is not using it, whatever the video suggests.

## Bodies will separate the crews sooner than neurons will

The four crews already behave differently with identical brain types. **Measured over the last 1,000 generations of training, per match:** Jackals score 2.4 knockouts and spend 6.3 seconds pushing a heavy Core together. Mantis manage 0.2 knockouts and almost no joint pushing. Ghosts steal 2.2 pieces of loot and spend 13.4 car-seconds inside rival vaults; Jackals steal 0.4 and spend 3.2. Separate family histories produced all of that.

This changes the test for a new brain. One note suggests checking whether a viewer or a simple classifier can tell crews apart better than chance. They would probably pass today. The right question is whether a new brain type makes crews **more** different than two crews with the same type already are. No source found measures what spectators notice, so the claim in this section's heading is judgement. It rests on bodies being visible at a glance, and on fixed-body matchups already producing tactics such as rovers going for a legged robot's legs ([HARL-A](https://arxiv.org/abs/2510.01264)).

### Which brain each crew should get

A GRU is a standard small memory network and is the core of today's brain. All the candidates keep the existing front end, which looks at cars, loot and vaults (7,224 weights), and replace the core behind it.

| Brain | Total weights | Core time per decision | Evidence under evolution | What viewers would see | Decision |
|---|---|---|---|---|---|
| **Reference**: GRU, 64 units | 32.5K | 9.1 µs | Proven here | Smooth, ordinary | Always keep one crew |
| **Slim**: plain recurrent, 32 units | ~10.5K | not timed; about 2 µs expected | Strongest published record | Probably little by itself | First new brain |
| **Octopus**: one small shared controller per part | ~10K | 4.0 µs at 6 parts | Medium; good for shared modules | Arms that react by themselves | Second, once parts exist |
| **Rewirers**: Slim plus connections that change during play | ~10.6K | 2.5 µs | Mixed | Habits shifting mid-match | Third, behind a gate |
| **Sparks**: spiking neurons, which fire in pulses | ~16K | 2.0 µs | Usually loses to recurrent nets | Twitchy bursts, a vivid display | Optional showpiece |
| **Pulse**: coupled oscillators | ~10.5K | 1.1 µs | Walking robots only | Rhythmic swinging | Only if tails swing |

Core times were measured on one laptop with random weights, not on the training VM. The best published head-to-head backs the plain recurrent choice: evolved recurrent nets beat spiking ones in 17 of 18 cases and were never significantly worse than anything tested ([Nadizar et al. 2023](https://doi.org/10.1016/j.asoc.2023.110610)). I would skip Continuous Thought Machines, liquid networks and similar recent designs. The notes found no evolved or competitive result for any of them.

The cast I would aim for is Reference, Slim and Octopus, with the fourth crew staying on the reference brain until Rewirers or Sparks has passed its test.

New brains should not start from random weights, which would leave them tens of thousands of generations behind. Train them first to imitate the reference crew's recorded decisions, then let ES take over. The project has done this once: in an earlier season an imitation-trained brain entered level with its teachers, and ES then raised its head-to-head share against champions kept out of training from 52% to 62% over 57,400 generations (measured). This also argues for adding new brain types only after the reference brain can drive any body (step 6), because it can then demonstrate all of them.

### Conflict: is the self-rewiring brain first in line or off the list?

This is the sharpest disagreement in the notes. Hebbian plasticity means connections strengthen or weaken during play, following an evolved rule. The neuron notes rank a brain built on it first. The algorithm notes list it under "do not spend time on now".

**The case for it.** On a damaged body never seen in training, a plastic network walked 452 units against 68 for a fixed one, in a single evolution run with wide variance ([Najarro & Risi 2020](https://arxiv.org/html/2007.02686v5)). When bodies and brains evolved together, plastic modules beat fixed ones over 30 runs ([Ferigo et al. 2025](https://doi.org/10.1016/j.neucom.2024.128811)). In predator–prey evolution, plastic predators won all six runs ([Floreano et al. 2001](https://doi.org/10.7551/mitpress/1129.003.0012)). The complaint that plasticity multiplies the number of weights applies to one rule per connection. One rule per neuron matched that with up to 97 times fewer parameters ([Ferigo et al. 2024](https://arxiv.org/abs/2403.12076)), and the proposed crew would be a third of today's size.

**The case against it.** Plastic networks lose on the bodies they trained on, 1,051 against 1,604 in the same Najarro and Risi study. A fixed network trained with noisy inputs did about as well on unseen bodies, 2,256 against 2,323 ([Pedersen & Risi 2021](https://arxiv.org/abs/2104.07959)). A 2026 study of 50,000 small networks found that evolving plasticity alongside the weights gave no gain and converged three times slower ([Medvid 2026](https://arxiv.org/html/2604.03386v2)). BUMP can also simply tell a brain what body it has, which removes most of plasticity's published advantage.

**Recommendation: neither first nor never.** Build the Slim brain first, because it is the Rewirers' skeleton with the rewiring switched off. That single piece of work gives a smaller brain for ES to train, a fair control, and a base on which the rules can later be added at zero strength without changing behaviour. Turn them on only after the signal is fixed and bodies can lose parts, and compare against a Slim crew trained with noise and random part failures. If that control matches it, plasticity is only a visual effect. The deciding reason is order: a method that may evolve more slowly is the wrong thing to add while the trainer is this short of signal.

### Four smaller conflicts about brains

**Conflict: does a smaller brain help or hurt?** Compact policies usually train better under ES ([Choromanski et al. 2018](https://arxiv.org/abs/1804.02395)). Memory is the exception: a 32-unit network trained by ES managed 59% on a recall task where 128 units reached 98% ([Qu et al. 2026](https://doi.org/10.64898/2026.07.09.737022), a preprint). Recommendation: build Slim, but have it pass a memory check, such as remembering which vault holds the Core after losing sight of it. If it fails, use a lighter 64-unit core (minGRU, about 16K weights in total).

**Conflict: should body parts enter the brain as extra objects to attend to?** One note gives this to every crew; the other says not at first. The code settles it for existing brains. Attention shares a fixed budget among visible objects, and a new object with zero weights would still take a share and change behaviour. Recommendation: feed part type, angle and state to the present brains as extra inputs with zero starting weights, about 800 in all, and use part objects only in newly trained brains.

**Conflict: is Octopus worth second place?** It is the natural match for modular bodies, yet the notes' own evidence says per-part control gave no significant benefit with four or fewer sections. With eight sections and one failure it succeeded 94% of the time against 10% ([soft-arm study 2026](https://arxiv.org/html/2511.02192v2)). BUMP's cars will have about four parts. Recommendation: build it for its look and for coping with lost parts, and do not expect more wins.

**Conflict: should crewmates be forced to differ?** All three cars share one brain plus a seat number, which is a known weak route to roles: 0.40 against 0.74 for separate networks in a four-agent role-splitting game ([HyperMARL 2025](https://papers.nips.cc/paper_files/paper/2025/file/a647405740b28a61311ac9cff28772e5-Paper-Conference.pdf)). Fully separate brains are worse under team scoring, because credit is hard to assign ([Waibel et al. 2009](https://doi.org/10.1109/tevc.2008.2011741)). The notes agree on a shared brain plus a small add-on per seat, and differ on forcing a minimum difference. Recommendation: give seats different bodies and add-ons of 300–750 weights, and force a difference only if roles still fail to appear. Plough, blocker and thief are jobs that reward specialising.

The roof light needs a rule change, not a better brain. It sits at 95–99% of full strength in every crew (measured), costs nothing, and rivals can see it. When rivals can read a signal, evolution suppresses it ([Mitri et al. 2009](https://www.pnas.org/doi/10.1073/pnas.0903152106)). Make it visible to crewmates only and limited to a few flashes. Call it communication only if scrambling it costs wins.

Bit-exact replay does not limit the choice. All eleven brain cores tested gave identical bits natively on an ARM laptop and in WebAssembly; only Rust's built-in `tanh` broke the match (measured; Intel-type chips and other browsers were not tested). Bodies add three rules: store the full body with each replay, compute part angles with the simulator's own trigonometry, and resolve contacts in a fixed order.

## Extinction, series and rival learners all need variety first

### Extinction works as search only alongside pressure to differ

**Conflict: is extinction useful, or only a good story?** Random mass extinctions made simulated robots more able to evolve over 60 runs ([Lehman & Miikkulainen 2015](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0132886)). The same authors found the benefit under novelty-seeking search and "no similar benefit" under ordinary goal-seeking search ([GECCO 2015](https://doi.org/10.1145/2739480.2754668)), which is what BUMP runs. With four crews and clone-the-winner replacement, everyone would share one ancestor after about nine deaths (calculated in the notes). Recommendation: do it, because the family tree is worth having for viewers, but use **six lineages (separate lines of descent), four on stage and two in a protected nursery**. Ancestry then lasts about 25 deaths, or fewer if strong crews are always the parents. With several crews tested per match, six lineages would still get about 72 comparisons each per generation, more than today's 48.

The proposed death rule needs three repairs before it can work. It asks for 5,000 generations since a crew's last body change, but garages change bodies far more often, so no crew could ever die. Count age from the crew's founding instead. It also spares any crew with unique behaviour, and Mantis shows the problem. They win about 15% of training matches where an even share is about 31%, yet they plant the cursed Hex in rival vaults some 17 times as often as any other crew (measured). A permanent shield would keep them forever. Let uniqueness delay a death by one review, then archive the brain so it can return. Finally, copying a winner also copies its brain type, so extinction would quietly erase the variety built above. Reserve one nursery place for whichever brain type is missing from the stage.

Speciation, meaning breeding lines that stay apart, supplies the pressure to differ. In one study, grouping robots into species by visible traits kept them varied for 200 generations, while an ordinary population converged ([De Carlo et al. 2020](https://doi.org/10.1109/ssci47803.2020.9308433)). For BUMP that means three rules. Bodies never pass between crews except through an extinction. New bodies replace their nearest look-alike. Parents are drawn by shared-win score, which pays more for beating a rival that few others can beat, an idea with published roots ([Rosin & Belew 1997](https://direct.mit.edu/evco/article-abstract/5/1/1/790/New-Methods-for-Competitive-Coevolution?redirectedFrom=fulltext)).

A death should require a crew to be old enough, clearly last over at least 2,000 matches, no better than itself 2,000 generations earlier, and out of delays, with no other death in the past 5,000 generations. The replacement is usually a mutated child of a strong survivor. Every third or fourth time it should be an outsider from the archive.

### Learning during a series is possible, and must be proven by wiping memory

The present brain already carries memory within a match. The next step is to carry a little between the matches of a best-of-five. There is precedent. An ES-trained network that kept its memory across rounds beat a rival method without it in simple repeated games, though the edge shrank in a richer game and reversed in another ([Khan et al. 2024](https://www.ifaamas.org/Proceedings/aamas2024/pdfs/p1001.pdf)). In a best-of-five strategy game trained with gradients, win rate rose 0.10 from game one to game five with carried memory and 0.03 without ([HORIZON 2026](https://arxiv.org/pdf/2609.12422v1.pdf), a single preprint).

A series costs five matches per evaluation, so train only a small add-on: 8–16 carried numbers and about 1,000–2,000 weights on a frozen brain. Then play identical series with the memory kept and with it wiped. The gap in game-five win rate is the learning, and nothing else counts. The series format itself needs no learning and can ship now. Fans of Salty Bet, a long-running AI fighting stream, prized upsets, comebacks and matches that reached the last round of a best-of-five ([Summerley & McDonald 2024](https://doi.org/10.1177/15554120241238262)).

### Use two algorithms inside every crew, then one rival

"A different algorithm per crew" is new territory more than a route to strength. The closest precedent, a master's thesis that co-evolved fencers with several algorithms, mostly failed because the fencers could not reach each other ([Bjerke 2022](https://hdl.handle.net/10852/95615)). Judgement: the better first use of two algorithms is inside each crew. Bodies change by mutate, retest and keep, known as a genetic algorithm, which suits a few discrete choices. Weights change by ES, which suits thousands of small numbers.

After that, add one rival crew that learns differently. The cheapest is ES on a compact set of 500–2,000 weights attached to a frozen brain. The candidate with the most upside, in my judgement, is policy gradient, which learns from every decision instead of one score per match, but the earlier research judged a GPU close to necessary for a brain of this kind, which breaks the one-VM limit. Hold it back as the fallback if the signal fixes fail. For a fair contest, give every crew equal simulated car-seconds, counting retests and rejected candidates, and judge frozen averaged champions on unseen opponents. One winning crew is one sample, not proof about an algorithm.

### New parts are the renewable source of surprise

Competition alone converges. Across 96 independent runs of evolving Core War programs, behaviour grew more alike over time ([Digital Red Queen 2026](https://arxiv.org/abs/2601.03335)). In a body-evolution wrestling study, every body type found by later clustering was already present in the first generation ([GAME 2025](https://arxiv.org/html/2505.06617v5)). More niches do help: with 100 niches 2 of 10 simulated populations died out, against 10 of 10 with one ([Nisioti & Moulin-Frier 2023](https://arxiv.org/abs/2305.09369)). My reading is that surprise has to be fed. Release one new part or map per season, always after it passes the part test below. Jaws, tow hooks, door-bars and spring rams are ready candidates.

## Twelve steps, each with a way to fail

Steps 1–3 and step 4 can run side by side, because the first three use the VM and the fourth is simulator work. At the measured 495 generations an hour, 5,000 generations take about ten hours. The thresholds are judgement. Three points is used throughout because it is the smallest gain the new scoreboard detects reliably.

| Step | Build | Pass | Drop or change course |
|---|---|---|---|
| **1. Scoreboard** | 3,000 paired comparisons against a fixed set of saved opponents, plus a second, held-out set used only for checks | Shows the averaging gain again on new seeds | Never dropped. If too noisy, double the matches |
| **2. Clean signal** | Averaged weights, several crews tested per match, smaller steps, working weight decay | Averaged brains beat the averaged generation-37,650 brains by 3 points within 5,000 generations | If it fails, stop full-size ES. Try Slim, then seat add-ons, then policy gradient |
| **3. Pay for winning** | Fade push to zero over 3,000–5,000 generations; keep-or-revert check every 400 | Loot margin and win rate on held-out opponents do not fall | If loot falls, keep a small push term. Drop the check if it rejects over half of updates |
| **4. Part physics** | Weight and inertia per part, several contacts per pair, repeated solver passes | Native and browser bits match on all maps; hooked cars never gain energy; at least 70 matches a second | If hooked cars misbehave, drop barbs, jaws and tow hooks. If slow, allow fewer shapes |
| **5. Part table** | Same scripted driver for every part, all pairs, all maps | Each part beats one other 60–40 and loses to one 60–40, with no single ranking | Drop a part that still fails after two changes to its cost |
| **6. Any-body brain** | Body inputs from zero; random bodies phased in from 0 to 100% of matches | On unseen bodies, 80% of the loot of a brain tuned to that body; hiding the body inputs costs 3 points | If under 80% after 10,000 generations, cut the range of bodies |
| **7. Body evolution** | Garage of four per crew, seat add-ons, measured protection time, prow-to-scoop switch | Two or more crews keep distinct bodies for 5,000 generations; swapping bodies between crews costs 3 points; locking the switch costs 3 points | Drop a switch that fails its lock test. If all crews grow to the limit, raise the physical price |
| **8. Slim, then Octopus** | Add two nursery lineages; start each new brain by imitation, then ES, three separate runs each | Slim passes the memory check; each brain is within 5 points of the reference after equal matches, and easier to tell from it than two reference crews are from each other | Drop a brain that misses on strength. If it only looks the same, keep it if cheaper |
| **9. Rewirers** | Parts that can break mid-match; Slim plus per-neuron rules that start at zero | Beats noise-trained Slim by 3 points with broken parts; freezing the rules mid-match costs 3 points | Drop if the control matches it |
| **10. Extinction** | Repaired death rule across the six lineages, archive, family tree | After three deaths crews are no more alike than before, and each newcomer matches the crew it replaced within 5,000 generations | If crews grow alike, stop automatic deaths and retire crews by hand |
| **11. Series memory** | Small carried memory on a frozen brain, varied opponents | Game-five win rate 3 points above the same series with memory wiped | Drop the learning and keep the series as a format |
| **12. Rival learner** | One compact-ES crew under equal car-seconds | Within 5 points of the ES crews, or a visibly different style, across three runs | Drop if it does neither |

Repeat step 5 with trained brains after step 6, because a part that a scripted driver wastes may be strong in better hands. With the full 2,048-layout catalogue, 200 matches per layout takes a little over an hour at today's speed, and the smaller starting catalogue takes less. If one layout wins everywhere, fix the parts, not the algorithm.

Four things can reach viewers without waiting for any of this: averaged brains on screen, the best-of-five format, named lineages with a family tree, and a repair to the menu's Watch button. The project's to-do list still shows that button launching the scripted crews. In a comparison of 40 matches each, evolved crews produced 15.5 score changes a match against 3.6 for the scripted ones.

Three unknowns could overturn parts of this plan. The four training fixes have never been run together. The notes found no published system that combines evolving modular bodies with ES-trained team brains in three- or four-way matches. And nobody has shown that fixed bodies cause the plateau, so new bodies may make BUMP far better to watch without making its crews much stronger.

## Conclusion

The notes read like a menu of brains, bodies and algorithms, but the choices depend on one quantity: how many generations a crew needs to adapt to something new. It sets how long a new body needs protection, how old a crew must be before it can die, whether a rewiring brain has anything to add, and whether a series can teach anything. BUMP has never measured it. Step 6 is the first point where it can be measured cleanly, by handing a trained crew an unfamiliar body and timing its recovery, and that number should set the timings of every later step.

The tests also double as programme material. A lock test shows that a crew needs its hook, a body swap shows that a car belongs to its driver, and a memory wipe shows that a comeback was learned. An audience told only what has passed such a test will have good reason to believe the next surprise.
