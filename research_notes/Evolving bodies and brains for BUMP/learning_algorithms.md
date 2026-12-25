# Learning and evolution algorithms for a small, competitive, multi-lineage neuroevolution project

Conventions
- **[Local]** = measured for these notes from this project's own files (`runs/heist/theta`, `sim/src/bin/crews.rs`), not from literature. About 20,000 evaluation matches, no training. Method is given so it can be repeated.
- **(chart)** = number read off a plot by a text extractor; treat as approximate.
- **[Inference]** = my reasoning, not a source.
- PPO league, Dominated Novelty Search and LLM-written bots are in the earlier report and are only mentioned where they interact.

---

## 1. ES mechanics: is 48 pairs for 32,509 parameters noise-dominated, and what is free on CPU?

### Takeaway
Yes, but the culprit is **match noise more than the population/dimension ratio**. Over 37,650 generations the weights have moved like a pure random walk, and a two-match pair difference carries at most about 3% signal. Three nearly free fixes come first: average the weights, put candidates in several seats per match, and lower the learning rate. A fancier optimiser comes later, if at all.

### Cited Findings

**Local measurements (the strongest evidence here)**
- **[Local] The weights random-walk.** All four lineages, 754 snapshots each, against a control that runs the trainer's exact Adam/ES arithmetic on zero signal:

| Quantity | Real run | Zero-signal control |
|---|---|---|
| RMS movement per sqrt(generation), 50-generation lag | 0.00450 | 0.00451 |
| Same, 6,400-generation lag | 0.00494-0.00499 | 0.00499 |
| Cosine between consecutive 50-generation steps | 0.115 | 0.115 |
| Cosine between steps 500 generations apart | 0.000 | not computed |
| RMS weight at generation 37,650 (start 0.139) | 0.944-0.951 | 0.980 (formula) |

- **[Local] Learning still happened inside that noise.** From `board.jsonl`, own loot against scripted crews rose between gens ~14,500 and ~30,000 (6.8 to 8.4, 8.0 to 9.8, 7.5 to 8.8, 3.7 to 4.9), then flattened or fell. The useful drift is real but tiny next to the random movement.
- **[Local] Pair differences are almost all noise.** 48 random directions x 12 shared matches, two lineages, sigma 0.03: the between-direction variance ratio was F = 0.83 and 0.88 (1.0 = no signal). Pooled 95% upper bound: 2.9% of the variance of a two-match pair difference is signal.
- **[Local] Larger sigma only partly helps.** At sigma 0.1 one lineage showed signal (F = 1.53, p about 0.016), the other did not (F = 1.09), and mean fitness fell from about 102-106 to 70-73.
- **[Local] Sharing the match between + and - already works.** Their fitness correlates 0.49 and 0.28, so that share of the variance is already removed. Fitness SD per match is 57-84 on a mean of about 104.
- **[Local] Weight decay is switched off in practice.** The L2 term (0.0005 x weight) goes into Adam next to gradient noise of about 1.42 per coordinate, roughly 3,000 times larger. Weights grew about 7x, so sigma fell from 22% to 3% of the typical weight.
- **[Local] Weight averaging is a free gain.** Averaging the last 100 snapshots (5,000 generations), tested on 2,400 fresh paired matches against the other crews' current brains: **+8.1 +/- 1.5 fitness, +3.5 +/- 1.2 points of win rate**. By lineage: +10.2, +6.7, +7.6, +8.0. Averaging 10,000 generations was less consistent (+4.4 +/- 1.5; one lineage got worse, -6.3 +/- 2.8). This was chosen after a first pass of 300 matches per lineage, then confirmed on new seeds. Caveat: for one lineage (L3) a single snapshot from 2,000 generations earlier did as well as the average, so part of its gain may just be an unlucky latest snapshot.
- **[Local] Only one crew per match currently produces training signal.** The other 2-3 seats hold current, league or scripted crews. Putting perturbed candidates of three lineages in one match, in a balanced 4-match sign pattern (+++, +--, -+-, --+), gave contrast variance 2,552 against 2,338 for today's scheme at the same 4 matches, but three contrasts instead of one: **2.75x more information per match**.

**Population, dimension and noise in the literature**
- ES with 10,000 samples on a 3.27M-parameter MNIST network had only **3.9%** correlation with the true gradient, yet reached 96.99% accuracy in 2,000 steps. 20% correlation needed about 274,000 samples. MNIST has no rollout noise — [Zhang, Clune & Stanley 2017](https://arxiv.org/abs/1712.06564)
- With a noisy Ant task, "it is always beneficial to prefer a larger population over an increased number of evaluations", at every noise level tested; larger populations always helped at fixed generations (3 runs each) — [NeuroEvoBench 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/660ba7851661638c559df47743c69e40-Paper-Datasets_and_Benchmarks.pdf)
- **Counterpoint at fixed total steps:** populations of 40-200 did equally well on 4 of 5 PyBullet tasks and 500 was worse on two of them; but Humanoid needed 500 (1,867, against 136-181 for populations of 40-200) — [Pagliuca, Milano & Nolfi 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7805676/)
- **Weight decay matters on hard tasks:** removing it took Ant from 1,422 to 46 and Humanoid from 1,867 to 182, with no significant change on the other three — [Pagliuca et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7805676/)
- Theory and tests agree that raising the population acts like lowering the learning rate, and that the best learning rate is roughly proportional to signal-to-noise. Under strong noise, fixed small rates stalled while adaptive ones kept improving — [LRA-CMA-ES, TELO 2025](https://dl.acm.org/doi/10.1145/3698203)
- "Mutate large, inherit small": shrinking the step by kappa cuts the gain by 1/kappa but the noise loss by 1/kappa squared, so progress stays possible at higher noise — [Schönenberger & Beyer 2026](https://doi.org/10.1145/3795095.3805063)
- LLM fine-tuning with a population of only 30 works, but it starts from a strong pretrained model, so it does not transfer to this case — [Qiu et al. 2025](https://arxiv.org/abs/2509.24372)

**Which optimiser?**
- OpenAI-ES beat CMA-ES, xNES and sNES on 5 of 7 control tasks and tied on 2 (e.g. HalfCheetah 6,557 vs 2,602-3,006) — [Pagliuca et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7805676/)
- In evosax at population ~50-250, OpenAI-ES led on Ant and Humanoid, SNES on HalfCheetah, and Sep-CMA-ES/SNES on Fetch (chart, 3 runs) — [evosax 2023](https://dl.acm.org/doi/abs/10.1145/3583133.3590733)
- LM-MA-ES was erratic: best on Walker2d and Hopper, far worse than plain ES on Reacher, Pusher and Thrower — [ASEBO 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/88bade49e98db8790df275fcebb37a13-Paper.pdf)
- Reusing past gradients (SGES) beat vanilla and Guided ES on four MuJoCo tasks with linear policies; ASEBO and CMA-ES ran about 100x slower because of n x n matrices — [SGES, IJCAI 2020](https://doi.org/10.24963/ijcai.2020/205)
- EGGROLL's low-rank noise "does not compromise performance compared to ES" and is much faster on GPUs; the claim is about throughput, not better gradients — [Sarkar et al. 2025](https://arxiv.org/abs/2511.16652)
- **Fewer parameters help ES:** compact policies of 246-636 parameters beat unstructured ones of 1,184-13,664 on nearly every Gym task — [Choromanski et al. 2018](https://arxiv.org/abs/1804.02395). ES solved Humanoid inside a random 700-dimensional subspace, and Pong in about 6,000 — [Li et al. 2018](https://arxiv.org/pdf/1804.08838)
- **GA vs ES:** on 13 Atari games a truncation-selection GA beat ES on 6; it re-tested each generation's top 10 on 30 extra episodes to find a true elite — [Such et al. 2017](https://arxiv.org/abs/1712.06567). In two-player Atari with co-evolution, ES beat the GA on 5 of 8 games by my count of Table 2 — [Klijn & Eiben 2021](https://arxiv.org/html/2104.05610v2)
- **Truncated unrolls:** noise-reuse ES has lower variance than Persistent ES and needed 10x and 60x fewer sequential steps than full-episode ES on Swimmer and HalfCheetah, with small linear policies — [Li et al. 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8e69a97cbdd91ac0808603fa589d6c17-Abstract-Conference.html); [PES 2021](https://arxiv.org/abs/2112.13835)
- **Common random numbers:** recommended firmly for population-based noisy optimisation; harm appeared only in artificial cases — [GECCO 2015 companion](http://www.cmap.polytechnique.fr/~nikolaus.hansen/proceedings/2015/GECCO/companion/p1377.pdf). Same-seed mirrored pairs improved legged-robot training — [Soleyman et al. 2023](https://doi.org/10.1145/3583133.3590541)
- **Averaging in RL:** averaging weights along training beat the final weights on 5 of 6 Atari games and 4 of 4 MuJoCo tasks (3 seeds) — [Nikishin et al. 2018](https://www.gatsby.ucl.ac.uk/~balaji/udl-camera-ready/UDL-24.pdf)

### Inferences
- **The ratio is not fatal by itself.** With perfect fitness, 48 pairs in 32,509 dimensions give a cosine of about sqrt(48/32,509) = 0.038, the same as the 3.9% that learned MNIST. With at most 2.9% signal per contrast, the ceiling here drops to about 0.0065.
- **In this regime, gradient quality scales as** sigma x sqrt(matches used) / (match noise x sqrt(parameters)). Pairs and repeats are then interchangeable, so 96 pairs x 1 round costs the same as 48 x 2 and is never worse.
- **Poor fits for now:**
  - *Orthogonal noise:* 48 random vectors in 32,509 dimensions are already almost orthogonal; the proven gain is about 0.15% of the error.
  - *Guided ES, SGES, ASEBO:* they reuse past gradients, which here are noise.
  - *EGGROLL:* a throughput fix for a GPU problem this project does not have.
  - *Plain GA on all 32k weights:* picking winners from two noisy matches is mostly drift.
  - *Truncated unrolls inside one match:* the simulator already finishes a match quickly and the score arrives at the end.
- **Small ranking fix.** The trainer ranks pair differences and subtracts the median, so a pair with a small positive difference can be pushed the wrong way. Signed ranks (sign x rank of size) avoid that. Expected gain is small.
- **"Plateau" is partly a measurement problem.** The board plays 36 matches per cell, about +/- 8 points of win rate. Detecting a 3-point change needs roughly 2,400 paired comparisons (4,800 matches), about 45 seconds at 110 matches/s.

### Gaps
- Sigma between 0.03 and 0.1 was not tested; 0.05-0.06 is a guess.
- Averaging was tested only against current brains, not league opponents or scripted crews, and only at one point in training.
- No paper found measures ES signal-to-noise in stochastic multi-crew team games.

---

## 2. Objective problems: shaping, relative fitness, disengagement, cycling

### Takeaway
Fade out the push reward: permanent dense shaping has direct evidence against it. The best-evidenced anti-plateau method is not a bigger archive but **checking that each change also beats opponents it was not trained on, and reverting if it does not**.

### Cited Findings
- **Permanent shaping hurts.** Agents whose dense reward was annealed to zero over the first 10-15% of training beat agents that kept it in Sumo and Kick-and-Defend; the unannealed ones "end up optimizing for a particular component of the dense reward" — [Bansal et al. 2017](https://arxiv.org/html/1710.03748)
- **Score margin alone is also risky.** A 9x9 Go agent trained on score difference converged about **1,500 Elo** below a win-trained one — [Pasqualini et al. 2022](https://arxiv.org/abs/2201.13176)
- **Win-only is slow.** In Dota 2 a win/loss-only agent beat the scripted bot (TrueSkill 155 vs 100) but "with a large penalty to sample efficiency". The full system kept shaping and made it zero-sum by subtracting enemies' reward — [OpenAI 2019](https://arxiv.org/abs/1912.06680)
- **Evolved reward weights work with big populations.** Capture-the-Flag evolved internal rewards against win probability with 30 agents — [Jaderberg et al. 2019](https://www.science.org/doi/10.1126/science.aau6249). In 2v2 soccer with 32 agents, evolution lowered the "run to the ball" reward by itself — [Liu et al. 2019](https://arxiv.org/html/1902.07151v2)
- **Best direct evidence on plateaus**, using OpenAI-ES (40 offspring, sigma 0.02, 10 opponents each) in predator-prey, 10 runs per method. Champions' mean score across all methods' champions:

| Method | Predators | Prey |
|---|---|---|
| Archive (hall of fame) | 0.282 | 0.511 |
| MaxSolve* (pruned archive) | 0.335 | 0.552 |
| Archive* (10 populations share one archive) | 0.415 | 0.613 |
| Generalist (reject changes that only beat training opponents) | **0.572** | **0.720** |

  Only Generalist improved in every phase; the others also went backwards at times — [Nolfi & Pagliuca 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11791907/)
- **Plain co-evolution can run forever without progress.** Over 150,000 generations the vanilla version showed no historical or global progress; the Generalist version kept beating older opponents better until about generation 130,000-140,000, though progress against *future* opponents stopped at about 90,000-110,000 — [Simione & Nolfi 2020](https://dl.acm.org/doi/10.1162/ARTL_A_00329)
- **Hall of fame helps but dilutes.** It stabilised predator-prey progress, though pressure from current opponents fades as the archive grows — [Nolfi & Floreano 1998](https://doi.org/10.1007/3-540-64957-3_62)
- **Reduced virulence** (reward beating about 75% as many opponents as the best does) prevents disengagement but does not cure it once started, and costs strength: 96% vs 89% vs 75% of optimum for maximum, moderate and null virulence when engagement was guaranteed — [Cartlidge & Bullock 2004](https://eprints.soton.ac.uk/261440/2/Combating.pdf)
- **Mediocre stable states** are loops where agents exploit each other's quirks with no arms race — [Ficici & Pollack 1998](https://www.sci.brooklyn.cuny.edu/~sklar/teaching/f05/alife/papers/ficici-98challenges.pdf)

### Inferences
- With push shaping about half of fitness and winning about 5%, the current objective is close to the un-annealed condition that lost in Bansal et al.
- **Suggested target:** zero-sum loot margin plus win bonus, with push faded to zero. The margin keeps a gradient; the win term stops point-farming. Moving away from 32k-dimensional noise matters more than the exact mix.
- **Disengagement is not the present problem.** Crews won about 15-39% of my 3-crew matches, where 33% is par. "Managed challenge" should wait until one crew falls below about 10%.
- Archive* resembles the present set-up (several lineages, one league), so the missing piece is the Generalist acceptance test.

### Gaps
- Nolfi & Pagliuca is one two-species task from the group that invented the method; the authors ask for replication elsewhere.
- I found no ablation of shaping with ES in a team loot game. Whether win or margin has better signal-to-noise here is unresolved: my samples could not separate either from zero.

---

## 3. Learning within a lifetime

### Takeaway
A best-of-5 series with carried memory is trainable in principle, and ES has done it in small games. It costs 5x per evaluation, so it should follow the noise fixes and evolve only a small memory module. For evolving bodies, inherit the trained brain and let it sense its own body.

### Cited Findings
**Memory across rounds**
- **Closest ES precedent.** Shaper is one recurrent network that keeps its hidden state across episodes and resets only between opponents, with an ES objective. In iterated matching pennies it reached +0.9 per step, against 0.0 for GS, a rival method without that memory. The edge shrank in richer games: +0.14 in the gridworld version, and GS beat it in CoinGame (5.44 vs 4.63) — [Khan et al. 2024](https://www.ifaamas.org/Proceedings/aamas2024/pdfs/p1001.pdf)
- In the same study, the M-FOS meta-learner did better trained by ES than by RL: 3.13 vs 0.94 in CoinGame, 15.49 vs 7.42 in gridworld prisoner's dilemma. Its opponents were *learning* agents, unlike frozen crews — [Khan et al. 2024](https://www.ifaamas.org/Proceedings/aamas2024/pdfs/p1001.pdf)
- **Best-of-five game, trained with PPO.** In Lux AI Season 3, game-5 minus game-1 win rate was +0.03 for a feed-forward agent, +0.10 with cross-match recurrent memory, and +0.16 for the full system. Hidden rules also changed per series, so this is not pure opponent adaptation. Single preprint, unreplicated — [HORIZON 2026](https://arxiv.org/pdf/2609.12422v1.pdf)
- **Memory alone is not enough.** Among off-the-shelf language models in poker, memory reliably helped in 9 of 63 model-opponent pairs. Training on whole 20-game matches raised the gain from +0.11 to +0.23 and from +0.06 to +0.30 — [Liu et al. 2026](https://arxiv.org/html/2611.21710)

**Plasticity and meta-learning**
- Evolved Hebbian rules lost to fixed weights on trained robot bodies (1,051 vs 1,604) but won on an unseen damaged body (452 vs 68); results on the unseen body varied widely — [Najarro & Risi 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/ee23e7ad9b473ad072d57aaa9b2a5222-Abstract.html)
- The Baldwin effect can evolve initial weights and hyperparameters for fast learning, but gradient-based MAML was more data-efficient in simple cases — [Fernando et al. 2018](https://doi.org/10.1145/3205651.3208249)
- ES-MAML is competitive with policy-gradient MAML and more stable with few queries — [Song et al. 2020](https://arxiv.org/html/1910.01215v4)

**Inheritance when bodies evolve**
- Passing learned controllers to offspring (Lamarckian) gave about 25% higher final fitness and matched the Darwinian end result halfway through — [Luo et al. 2023](https://www.nature.com/articles/s41598-023-48338-4)
- The advantage shrinks with a large learning budget — [Jelisavcic et al. 2019](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2019.00009/full)
- It loses only when changes are both conflicting and unpredictable; adding a sensor for the change restored it — [2026 study](https://arxiv.org/html/2605.15769v1)
- With learning from scratch each generation, evolved bodies halved learning time within 10 generations — [Gupta et al. 2021](https://www.nature.com/articles/s41467-021-25874-z)

### Inferences
- **Would adaptation be visible?** Only if opponents differ enough that round-1 information changes the best plan. With four similar crews there is little to learn. Diversity comes first.
- **Cheapest trainable version:**
  - Carry an 8-16 number crew memory between rounds and feed it into a frozen trunk.
  - Evolve only that adapter (about 1,000-2,000 weights). This raises the ES cosine ceiling 4-6x compared with 32,509.
  - Reuse the same noise for the whole series, as noise-reuse ES does.
- **Honest test:** play identical series with memory kept and with memory wiped between rounds. The adaptation gain is the difference in round-5 win rate. Require at least +3 points before showing it to viewers as "learning".
- **Bodies:** give the network its own body parameters as inputs and inherit weights. Evolved Hebbian plasticity multiplies parameters and is a poor first choice at this noise level.

### Gaps
- No ES result found for cross-round adaptation in a continuous-control team game.
- No study found on whether spectators notice such adaptation.

---

## 4. Different algorithms in one arena

### Takeaway
Pitting algorithms against each other live is nearly untested, which makes it novel but not a performance bet. Fairness needs equal simulated matches, a shared opponent pool and judging on held-out opponents.

### Cited Findings
- **Closest precedent, and it mostly failed.** A master's thesis co-evolved fencers using NEAT, HyperNEAT, CMA-ES and others (300 individuals, 500 generations per stage, 10 repeats). CMA-ES was dropped as "entirely unable to navigate the thousands of parameters", and fencers could not reach each other, so the contest said little — [Bjerke 2022](https://hdl.handle.net/10852/95615)
- Separately trained RL algorithms have been compared head-to-head after equal steps (12M), swapping sides, over 5 seeds; rankings changed by game — [Lee et al. 2022](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2022.805823/full)
- Co-ES and Co-GA were compared at an equal 200M frames; the GA got about 160 generations and ES about 500, because the GA needed more games per individual — [Klijn & Eiben 2021](https://arxiv.org/html/2104.05610v2)
- **Hybrids beat their parts on benchmarks.** ERL beat DDPG on all six tasks and plain evolution on all but Swimmer; it counts every population member's steps "to make the comparisons fair" — [Khadka & Tumer 2018](https://proceedings.neurips.cc/paper_files/paper/2018/file/85fc37b18c57097425b52fc7afbb6969-Paper.pdf). CEM-TD3 beat ERL on four of five tasks and lost on Swimmer (75 vs 350); part of that gain comes from TD3 replacing DDPG — [Pourchot & Sigaud 2018](https://arxiv.org/abs/1810.01222)
- **Splitting the objectives works for teams.** MERL evolves for the sparse team reward while gradients learn dense individual skills, and beat MADDPG on hard coordination tasks — [Majumdar et al. 2020](http://proceedings.mlr.press/v119/majumdar20a.html)

### Inferences
- **A fair contract per lineage:**
  - Equal simulated car-seconds, counting everything: elites, re-tests and rejected candidates.
  - Publish CPU-seconds next to it, since gradient learners also spend compute on updates.
  - Same opponent pool and league access; same body rules.
  - Judge frozen, weight-averaged champions on unseen seeds and opponents.
  - A win for one lineage is one sample. Claims about *algorithms* need several independent runs.
- **Algorithms that suit this budget:**

| Lineage type | Genome | Why it could work here | Main risk |
|---|---|---|---|
| Averaged ES (control) | full 32,509 weights | known to work | slow |
| Compact ES or Sep-CMA-ES | 500-2,000 adapter weights | 4-8x better sample/dimension ratio | limited by the frozen trunk |
| GA with elite re-tests | body genes + a few hundred weights | visible jumps and clear ancestry | noise picks false winners |
| Policy gradient (earlier report) | full network | uses per-step signal, not one score per match | extra engineering; bit-exact export |

- For viewers, "how it learns" can be a crew trait: slow and steady, jumpy mutant, or fast student.

### Gaps
- No peer-reviewed study found that trains ES, GA, CMA-ES, RL and QD lineages against each other in one ecosystem.

---

## 5. Multi-level selection and roles inside a crew

### Takeaway
Do not give each seat a fully separate genome. Keep one shared brain and add a small per-seat module, still judged as a team; force some difference only if roles do not appear.

### Cited Findings
- **Fully separate genomes with team selection did badly.** Over 20 runs per condition, identical teams scored up to 70% higher on cooperative tasks. Mixed teams with team-level selection were "inefficient ... in all three types of tasks". These tasks offered no benefit from specialising — [Waibel, Keller & Floreano 2009](https://infoscience.epfl.ch/bitstreams/f02a5a74-d605-437b-8b56-02537df486eb/download)
- **Partial difference beats full difference.** Hyb-CCEA, which merges and splits sub-teams, scored significantly higher than fully separate co-evolution in most herding set-ups, with fewer evaluations — [Gomes et al. 2015](https://hdl.handle.net/10071/25198)
- **Forced diversity can unlock roles.** With a shared policy plus controlled per-agent deviations, two chasers at a higher set diversity nearly doubled their reward and showed marking and pinching; unconstrained agents all chased the target — [DiCo, Bettini et al. 2024](https://proceedings.mlr.press/v235/bettini24a.html). Too much or too little diversity hurt, and a seat number alone gave suboptimal results in a steering task — [SND, JMLR 2025](https://www.jmlr.org/papers/volume26/24-1477/24-1477.pdf)
- **Credit assignment.** Scoring each agent by the team result with and without it improved co-evolution by up to 50%; adding hall-of-fame teammates raised that to 75% — [AAMAS 2012](https://www.ifaamas.org/Proceedings/aamas2012/papers/2C_2.pdf). Applied at the wrong step it was "catastrophic" — [AAMAS 2015](https://ifaamas.org/Proceedings/aamas2015/aamas/p1635.pdf)

### Inferences
- The brain already receives a seat number, and the cars still act alike, which fits the SND result.
- **Suggested structure:** shared trunk plus about 300-600 weights per seat on the output side. Perturb each seat's module independently in the same matches; team fitness then estimates all of them at no extra match cost.
- **Different bodies per seat are the natural role-maker.** A plough, a blocker and a thief need different behaviour, so the task finally rewards specialising, which was missing in Waibel et al.
- Full "with and without this car" re-runs cost up to 3 extra matches each and are too noisy here. Use them only to explain champions to viewers.

### Gaps
- No ES study found that compares shared, adapter and separate brains for three-agent teams.

---

## 6. Extinction, speciation and protecting unusual crews

### Takeaway
Extinction makes a good story, but evidence that it improves search depends on **diversity pressure being present**. With only four lineages, clone-the-winner replacement would erase independent ancestry after about nine extinctions. Use it rarely, with an age shield, a uniqueness shield and occasional outsiders.

### Cited Findings
**For extinction**
- Random mass extinctions that spared five niches raised evolvability in simulated robots over 60 runs. The 600-generation interval beat the control in both tasks, and the control never significantly beat extinction — [Lehman & Miikkulainen 2015, PLoS ONE](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0132886)
- Replacing the worst of 10 islands with mutated copies of the global best cut average error by up to 14% on one dataset (0.00092 to 0.00079, p = 0.0014), and 2 mutations was often best. Many settings were *not* significant, despite the text saying all were better — [Lyu et al. 2020](https://arxiv.org/pdf/2005.07376)

**Against, or conditional**
- **Key negative:** extinction helped when combined with divergent (novelty-driven) search, while combining it with convergent search "offers no similar benefit" — [Lehman & Miikkulainen 2015, GECCO](https://doi.org/10.1145/2739480.2754668)
- **Frequent cloning collapses diversity.** Standard population-based training (bottom 25% copy the top 25%) looked good at 50M steps but fell behind random search by 1B steps — [MF-PBT 2025](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_274.pdf)
- **Judge by improvement, not only level.** FIRE PBT scores by rate of improvement to counter greedy selection — [Dalibard & Jaderberg 2021](https://arxiv.org/html/2109.13800v1). Resetting islands by *potential* rather than current score gave slightly better FunSearch-style bin packing: 2.76% vs 2.89% excess over 10 runs, but the SDs are 0.16-0.18 points, so this is weak evidence — [QUBE 2025](https://arxiv.org/html/2412.20694v4)

**Protection**
- **New bodies need time.** Protecting robots with recently changed bodies raised distance from 21.7 to 32.0 (+47%, p = 6e-6). Successful body takeovers rose from 1.4 to 76.7 per run. Protecting new *controllers* did not help significantly — [Cheney et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6030623/)
- Age layers plus steady random newcomers beat a standard evolutionary algorithm on antenna design (28.7 vs 153.1, lower is better) — [ALPS, Hornby 2006](https://dl.acm.org/doi/pdf/10.1145/1143997.1144142)
- **Sharing a win among everyone who can achieve it** rewards rare abilities — [Rosin & Belew 1997](https://direct.mit.edu/evco/article-abstract/5/1/1/790/New-Methods-for-Competitive-Coevolution?redirectedFrom=fulltext). It can also settle into mediocre, brittle specialists — [Cartlidge thesis](https://etheses.whiterose.ac.uk/id/eprint/1315/1/cartlidge.pdf)
- Limiting how many agents may "use" each maze kept more diversity than genetic speciation and doubled average maze size — [Brant & Stanley 2020](https://dl.acm.org/doi/10.1145/3377930.3389809)
- Existing practice for copying agents: soccer agents were replaced below a 0.47 expected win rate, with a burn-in before the next copy — [Liu et al. 2019](https://arxiv.org/html/1902.07151v2)

### Inferences
- **How fast ancestry disappears.** If each extinction is filled by a random survivor's offspring, all crews trace to one founder after about 9 events with 4 lineages, 25 with 6, and 49 with 8. Selection makes it faster. Hence outsiders are needed.
- **A crew may die only if all of these hold:**
  1. **Old enough:** at least 5,000 generations since birth or its last body change.
  2. **Clearly worst:** the upper end of its rating interval is below the lower end of the next crew's, over at least 2,000 matches.
  3. **Not improving:** no better than its own averaged self from 2,000 generations ago.
  4. **Not unique:** its shared-win score is also lowest. A crew that alone beats some rival, or has the most distinct behaviour, survives.
  5. **Not too soon:** no other extinction in the last 5,000 generations. At about 500 generations an hour that is 10 hours, so at most about two deaths a day.
- **Replacement:** usually a child of a parent drawn by shared-win score, with one or two body mutations and inherited weights. Every third or fourth time, use an outsider: an old league ancestor or a different algorithm.
- Archive the dead crew, so it stays in the league and can return.

### Gaps
- No study found on extinction with as few as four lineages. The thresholds above are design choices, not published values.

---

## 7. Open-endedness and what spectators enjoy

### Takeaway
Systems keep surprising when agents keep learning while running, several species coexist, and something actively punishes sameness. Spectators respond to upsets, close series, named characters and lineage stories. The ingredient missing here is **persistence**: nothing that happens in one match changes the next.

### Cited Findings
**What sustains novelty**
- Petri Dish NCA: without learning during the run, the system "eventually settles into a steady state"; with it, cycles and shifting interactions appear — [Sakana 2025](https://pub.sakana.ai/pdnca/)
- The follow-up reports that such systems "frequently collapse" into frozen or noisy states. Adding population search that rewards novelty and penalises monocultures kept several species alive; more agents per world kept novelty higher (3 runs) — [PBT-NCA 2026](https://arxiv.org/html/2604.11248v1)
- JaxLife saw no meaningful patterns with too few agents (32) and large-scale ones with more. Its authors note that identical bodies rule out body-based niches — [JaxLife 2024](https://arxiv.org/html/2409.00853)
- Neural MMO: more separate populations led to more specialised territories — [Suarez et al. 2019](https://arxiv.org/abs/1903.00784)
- Letting population size follow success gave higher returns with four species than with one — [Malthusian RL 2019](https://www.ifaamas.org/Proceedings/aamas2019/pdfs/p1099.pdf)
- **Many niches prevent collapse:** with niche construction, 10 of 10 single-niche runs went extinct, against 2 of 10 with 100 niches — [Nisioti & Moulin-Frier 2023](https://arxiv.org/abs/2305.09369)
- Inheriting built structures and birthplace strongly affected structural diversity in a physics-based predator-prey world — [Chiba et al. 2020](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.00045/full)
- **Honest negative:** Digital Red Queen's independent runs converged towards similar behaviour over rounds, though not similar code — [Kumar et al. 2026](https://arxiv.org/abs/2601.03335)

**What spectators watch**
- **Salty Bet** (AI-vs-AI fights since 2013) is the best-studied case. Across 15 tournaments of chat, viewers praised upsets, comebacks and matches reaching the final round of a best-of-five, and invented personalities for the fighters. Its owner credits lovable characters, betting and chat, not AI quality. The audience is loyal but small: about 400 average viewers, never above 1,700 — [Summerley & McDonald 2024](https://doi.org/10.1177/15554120241238262)
- **The Bibites** (102K subscribers): top videos are "what will happen after 100h of evolution?" (928K views), a creature tournament selection round (513K) and "after 1000 hours" (414K). Newer tournament episodes get 26-50K — [YouTube channel](https://www.youtube.com/channel/UCjJEUMnBFHOP2zpBc7vCnsA)
- Its developer spent most of the 0.6.0 effort on species tracking, inherited names and a lineage tree showing when species appear and go extinct — [devlog 2024](https://thebibites.itch.io/the-bibites/devlog/809631/the-bibites-060-organs-and-science)
- **Jelle's Marble Runs** gained over 150,000 subscribers in three weeks in spring 2020, with named marbles, leagues and unscripted live commentary. Live sport was suspended then, so this overstates normal demand — [NPR 2020](https://www.npr.org/2020/04/02/826187921/fans-turn-to-marble-racing-for-a-spectator-sports-fix)

### Inferences
- **Persistence, cheapest first:**
  1. Named lineages with careers, rivalries, scars and a family tree.
  2. Best-of-5 series with standings, which work for viewers even before crews truly adapt.
  3. A season world: some walls, wrecks or loot carry over and are inherited.
  4. Resources tied to success: stronger crews get more matches, with a guaranteed floor.
- Body variety plus several arena types provides the "many niches" that the evidence favours over one universal best crew.
- Say what is real: "this crew changed plan" should appear only when the memory-wipe test supports it.

### Gaps
- Spectator evidence is observational: one chat study, view counts and one news item. No controlled study of evolving-agent viewers was found.
- View counts mix title, age and algorithm effects.

---

## 8. Recommended training design for this budget (32 ARM cores, about 110 matches/s, about $7/day)

### Takeaway
Fix the signal first, then the objective, then add bodies and extinction, and only then memory and rival algorithms. Each stage has a pass/fail test, because the present board cannot detect improvements of the size expected.

### Cited Findings
- The design rests on three local results: weight averaging (+3.5 +/- 1.2 win points), multi-seat candidates (2.75x information per match) and random-walk weights (section 1).
- Its main literature supports are the Generalist acceptance test ([Nolfi & Pagliuca 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11791907/)), annealed shaping ([Bansal et al. 2017](https://arxiv.org/html/1710.03748)), protection of new bodies ([Cheney et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6030623/)), and extinction needing divergent search ([Lehman & Miikkulainen 2015](https://doi.org/10.1145/2739480.2754668)).

### Inferences

**Stage 0. Fix the signal (same cost per generation)**
- Keep a running average of each brain (decay about 0.9996 per generation, similar to the tested 5,000-generation window). Use it for display, league snapshots and as the current opponent.
- Use 4-match sign blocks. Mix 3-crew matches (2 candidates + 1 league or scripted crew) with 4-crew matches (3 candidates + 1). At today's 25% share of 4-crew matches that gives about 108 contrasts per lineage per generation instead of 48, and every match still contains a league or scripted crew.
- Lower the learning rate from 0.005 to about 0.0015. Apply weight decay directly to the weights (about 0.00005 per generation), outside Adam.
- Use signed ranks. Try sigma 0.05.
- Replace the board with at least 2,400 paired comparisons (4,800 matches, about 45 seconds).
- *Pass:* averaged brains beat the generation-37,650 averages by at least 3 win points within 5,000 generations.
- *Fail:* treat full-network ES as exhausted, and move effort to small adapters or the policy-gradient route.

**Stage 1. Fix the objective**
- Fade push from 0.3 to 0 over about 3,000-5,000 generations. Keep zero-sum loot margin and raise the win bonus.
- Every 200 generations, test each lineage's averaged brain on held-out league opponents and seeds. If it is worse than its last accepted version, revert. With 2,400 pairs for each of 4 lineages this costs about 12% of compute; testing every 400 generations halves that.
- *Pass:* loot margin and win rate hold or rise as push fades. *Fail:* keep a small push term.

**Stage 2. Bodies and roles**
- Body genes are network inputs; children inherit weights; a body change resets the age shield.
- Add a small output module per seat. Mutate bodies by GA steps with re-testing, and tune weights by ES.
- *Pass:* at least two crews keep distinct bodies and behaviour for 5,000 generations.

**Stage 3. Extinction and family tree**
- Apply the five-condition rule from section 6. Prefer 6 lineages (4 on stage, 2 protected juveniles) if the per-lineage match budget allows; ancestry then lasts about 25 events rather than 9.
- Add diversity pressure at the same time (shared-win scoring or the earlier report's novelty method), since extinction alone has no demonstrated benefit under convergent search.

**Stage 4. Rival algorithms**
- Add one challenger first: the compact-genome ES or the GA. Add policy gradient only after the export is bit-exact.
- Use the fairness contract from section 4.

**Stage 5. Best-of-5 with memory**
- Ship the series format for viewers earlier if wanted; it needs no learning.
- Train only the memory adapter, against deliberately varied opponents. *Pass:* round-5 win rate at least 3 points higher than with memory wiped.

**Do not spend time on now:** full CMA-ES at 32k dimensions, orthogonal noise, guided or active-subspace ES, EGGROLL on CPU, evolved Hebbian plasticity, separate full genomes per seat, or evolved reward weights chosen from only four lineages (published successes used 30-32 agents).

### Gaps
- The combined effect of the Stage 0 changes is untested. Averaging and multi-seat were measured separately, on frozen brains, not during training.
- The learning rate, decay, sigma, thresholds and stage lengths are starting guesses for ablation.
- Reverting to older brains could slow useful drift in a co-evolving pool; monitor the rejection rate.
- Series training costs 5 matches per evaluation, so its feasibility depends on Stage 0 succeeding.
