# Open-endedness, Quality-Diversity and Automatic Curricula as next training methods for BUMP

Scope note: research current to Dec 2026. Results from before 2024 are marked "(older)". Every 2025–2026 item below was checked against a primary page (arXiv, proceedings, or the lab's own blog) during this research. Wherever I apply a source to BUMP (12-car FFA, Rust 60 Hz deterministic sim, ~2,700 matches/s on 32 CPU cores, small recurrent MLP policies, 21k generations converged on a "quick brawl" style), it goes under **Inferences**, not Cited Findings.

---

## 1. Quality-Diversity (MAP-Elites and descendants, novelty search, AURORA, DNS, LLM-defined descriptors): use in games and competitive multi-agent settings, and good descriptors for a combat/driving game

### Takeaway
QD matches BUMP's problem (one converged style, plateaued fitness) well, and the newest variants need almost no extra machinery. Dominated Novelty Search (GECCO 2025) is a fitness transformation you can drop into an existing GA. Adversarial QD now has dedicated algorithms: GAME (ALIFE 2025, with an extended journal version) and Tournament-Informed adversarial QD (GECCO 2026). Self-play QD with LLMs also exists (QDSP, RLC 2025). Descriptors can be hand-crafted (cheap, interpretable), learned (AURORA, contrastive), vision-embedding based (CLIP over video frames, as in GAME/ASAL), or outcome-vector "phenotypes" against a fixed opponent panel (as in Digital Red Queen).

### Cited Findings

**Core QD algorithms (older baselines)**
- MAP-Elites (older, 2015) splits a user-chosen behaviour-descriptor space into a grid and keeps the best solution ("elite") in each cell. Each iteration: select an elite, mutate it, evaluate quality and descriptor, and replace the cell occupant if the new solution is better. — [Mouret & Clune 2015, arXiv:1504.04909](https://arxiv.org/abs/1504.04909); procedure as summarized in [QDAIF, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5b9bef4eae0f574cedbf9f4bf29d8ae7-Abstract-Conference.html)
- Novelty search (older, 2011) drops the objective and rewards behavioural novelty, measured as distance to k-nearest neighbours in behaviour space. Novelty Search with Local Competition (older, 2011) adds a local fitness competition among behavioural neighbours. — [Lehman & Stanley 2011, Evolutionary Computation](https://doi.org/10.1162/EVCO_a_00025); [Lehman & Stanley GECCO 2011 (NSLC)](https://doi.org/10.1145/2001576.2001606)
- CMA-ME (older, 2020) and CMA-MAE (2023) use CMA-ES "emitters" to fill a MAP-Elites archive. Full CMA-ES costs Θ(n²) time and memory, so plain CMA-MAE "can be computationally intractable when a problem involves millions or even just thousands of parameters." Tjanaka et al. 2023 offer three variants that scale: LM-MA-MAE (Θ(kn)), sep-CMA-MAE (Θ(n), diagonal covariance) and OpenAI-MAE (Θ(n), isotropic). All three ship in the pyribs library. — [pyribs tutorial](https://docs.pyribs.org/en/stable/tutorials/scalable_cma_mae.html); [Tjanaka et al. 2023, arXiv:2210.02622](https://arxiv.org/html/2210.02622v3); [Fontaine et al. CMA-ME, arXiv:1912.02400](https://arxiv.org/abs/1912.02400)
- On QDGym locomotion with ~19k–21k-parameter MLP controllers (2×128 tanh), the black-box CMA-MAE variants match or beat PGA-ME (deep-RL-assisted) on 3 of 4 tasks, for example QD Half-Cheetah QD-score 2.892×10⁶ (sep-CMA-MAE) vs 2.682×10⁶ (PGA-ME). They lose on QD Walker, where "only algorithms with TD3 have performed well." The authors stress that the variants "do not leverage the MDP structure," so they suit settings beyond QD-RL. — [Tjanaka et al. 2023](https://arxiv.org/html/2210.02622v3)
- PGA-ME and DCRL-ME are QD-RL hybrids. Half the offspring come from GA variation and half from policy-gradient steps through a TD3 critic trained on a replay buffer. DCRL-ME adds a descriptor-conditioned critic. The QDax DCRL-ME example says "We recommend to use a GPU" (critic of 256×256, 3,000 critic steps per iteration, replay buffer of 1M). — [DCRL-ME paper, arXiv:2401.08632](https://arxiv.org/html/2401.08632); [QDax DCRL-ME notebook](https://qdax.readthedocs.io/en/latest/examples/dcrlme/)
- AURORA (older, 2019) learns behaviour descriptors without supervision: an autoencoder over sensory/trajectory data, whose latent space becomes the descriptor space. A 2025 follow-up, AURORA-XCon, adds contrastive learning and periodic extinction events. It outperforms traditional optimisers on deceptive problems and in some cases beats the best QD baseline that uses hand-crafted features by up to 34%. — [Cully 2019, arXiv:1905.11874](https://arxiv.org/abs/1905.11874); [AURORA-XCon, arXiv:2504.01915](https://arxiv.org/html/2504.01915)

**Dominated Novelty Search (DNS), GECCO 2025: new and directly relevant**
- DNS (Bahlous-Boldi, Faldor, Grillotti, Janmohamed, Coiffard, Spector, Cully) reframes QD as a plain genetic algorithm whose local competition lives in a fitness transformation, with no grid or archive. Each individual's "competition fitness" is the mean descriptor-space distance to its k nearest *fitter* individuals. An individual with no fitter neighbours gets +∞. Individuals with above-median scores are selected for reproduction. — [arXiv:2502.00593](https://arxiv.org/abs/2502.00593)
- Results: DNS beats MAP-Elites significantly on Walker and Ant-Blocks (p<10⁻³), where some descriptor regions cannot be reached, and ties on Ant. It stays ahead as descriptor dimensionality grows (Kheperax with n-point trajectory descriptors). It "significantly outperforms" other unstructured containers on unsupervised (AURORA-style learned) descriptors. Its stated key advantage: it "requires no prior knowledge of descriptor space bounds." — [arXiv:2502.00593](https://arxiv.org/abs/2502.00593); [DNS blog](https://ryanboldi.github.io/dns-blog/)

**LLM/VLM- and human-defined descriptors**
- QDAIF (ICLR 2024) runs MAP-Elites with language models in three roles: mutation (LMX), quality judgement (a yes/no log-probability), and descriptor judgement (log-probability of labels such as sentiment). It uses non-uniform bins because LM logits are not calibrated to perceived change. — [QDAIF](https://proceedings.iclr.cc/paper_files/paper/2024/hash/5b9bef4eae0f574cedbf9f4bf29d8ae7-Abstract-Conference.html)
- QDHF (ICML 2024) learns a projection from features to diversity metrics, using contrastive learning on human (or AI) judgements of which solutions are similar. It re-fine-tunes the projection on archive samples as search proceeds. — [Ding et al. 2024](https://proceedings.mlr.press/v235/ding24h.html)
- In an August 2026 arXiv preprint (robot manipulation, Genesis simulator), an LLM samples both fitness functions and behaviour-descriptor functionals (what to measure, and at which timestep) from a free-form task description. A multi-descriptor MAP-Elites variant uses all of them, and it beats QD with hand-written parametrizations on 4 tasks. — [arXiv:2608.30983](https://arxiv.org/html/2608.30983)
- Foundation-Model Self-Play (Dharna, Lu, Clune; RLC 2025) introduces Quality-Diversity Self-Play (QDSP). An LLM (GPT-4o) writes policy *code*. A new policy joins the archive if its embedding is novel, or replaces its single nearest neighbour if it performs better. The authors call this "the first dimensionless MAP-Elites algorithm." On **Car Tag** (an asymmetric pursuer–evader car game; 250 policies per side) QDSP got the highest QD-score. Its pursuers matched or beat human-designed pursuers. — [arXiv:2507.06466](https://arxiv.org/html/2507.06466); [RLJ](https://rlj.org/papers/dharna2025foundation)

**QD for adversarial and multi-agent games**
- GAME, Generational Adversarial MAP-Elites (Anne, Syrkis, …, Risi; ALIFE 2025, with an extended journal version), coevolves both sides of an adversarial game. Each generation runs a multi-task MAP-Elites in which every "task" is one fixed elite of the opposing side. The new elites are then clustered with K-means, one representative per cluster becomes the next generation's tasks, and the sides alternate. — [ALIFE 2025](https://doi.org/10.1162/isal.a.859); [arXiv:2505.06617](https://arxiv.org/html/2505.06617v5); [code](https://github.com/Timothee-ANNE/GAME)
- GAME computes behaviour descriptors with a vision embedding model (CLIP) over subsampled video frames, concatenated (2,560-D) and compared with cosine distance in an unstructured growing archive, "inspired by ASAL." Variants that used a 2-D hand-crafted space or raw positions showed "significantly less diversity" and worse QD-scores. — [arXiv:2505.06617](https://arxiv.org/html/2505.06617v5)
- GAME domains: Parabellum (an RTS battle with five unit types and shared behaviour-tree controllers), soft-robot wrestling, and a deck-building game. Findings: arms-race dynamics; starting each generation from scratch ("no bootstrap") keeps about 90% of tasks novel, against a decline from 80% to 60% with bootstrapping; and neutral mutations are needed as stepping stones to the best solutions. Budget: 20 generations × 100,000 evaluations (100 steps each), 100 tasks per generation, 25 cells per task. — [ALIFE 2025](https://doi.org/10.1162/isal.a.859); [arXiv:2505.06617](https://arxiv.org/html/2505.06617v5)
- Tournament-Informed Adversarial QD (GECCO 2026; Anne, …, Risi) proposes 6 adversarial QD metrics based on cross-variant tournaments (win rate, ELO, expertise, robustness, coverage, AQD-score). It also replaces GAME's behaviour-based task selection with tournament-informed selection. "Ranking" selection got the highest win rate, ELO and AQD-score on all three test games (Pong, Cat-and-mouse, Pursuers-and-evaders), with a budget of 1.5M evaluations per run and 20 replications. — [GECCO 2026, arXiv:2601.19562](https://dl.acm.org/doi/10.1145/3795095.3805154)
- Mix-ME (2023) is a multi-agent MAP-Elites whose crossover-like operator mixes agents from different teams. It is competitive with or better than single-agent baselines on partially observable cooperative control. — [arXiv:2311.01829](https://arxiv.org/pdf/2311.01829)
- MADRID (AAMAS 2024) uses MAP-Elites over environment configurations (160 cells) to find adversarial scenarios for a pre-trained Google Research Football agent (TiZero). In about 90% of the adversarial levels it found, "a nominally weaker reference policy outperforms TiZero." — [arXiv:2401.13460](https://arxiv.org/abs/2401.13460)
- Game-AI applications of MAP-Elites:
  - Guerrero-Romero et al. (IEEE ToG 2023) evolved heuristic weightings to form a "team" of six distinct behaviour-type agents per GVGAI game. Their behaviour features are outcomes: win rate, score, exploration, enemies killed, items collected. — [doi:10.1109/tg.2023.3241864](https://doi.org/10.1109/tg.2023.3241864)
  - Kirk & Scirea (CoG 2024) ran a multi-agent MAP-Elites for NPCs in a free-for-all gold/combat game. Features: GroupTendency, SurvivalTime, TotalDamage. Because outcomes were noisy, fitness was only ~40% predictable from the genome even at 100 games per agent. — [doi:10.1109/cog60054.2024.10645617](https://doi.org/10.1109/cog60054.2024.10645617)
  - A 2026 thesis on multi-agent particle environments used descriptors such as average distance to obstacles plus average speed (prey), and distance to target plus speed (adversaries). — [Lazo 2026](https://hdl.handle.net/11250/5541957)
- Digital Red Queen (Sakana/MIT, GECCO 2026) defines a warrior's **phenotype** as "the vector of fitness values against each unseen human opponent." This is an outcome-profile descriptor. Inside each round it runs MAP-Elites with descriptors "total number of spawned threads" and "total memory coverage" on a log-space grid. A single-cell ablation, with no diversity preservation, "significantly reduces optimization performance in each round." — [arXiv:2601.03335](https://arxiv.org/html/2601.03335)
- Batra et al. (2024) criticise current QD-for-robotics benchmarks: many archives of "agents that each move to a different xy position" can be replaced by one goal-conditioned policy. — [arXiv:2407.17515](https://arxiv.org/pdf/2407.17515)

### Inferences
- **The cheapest high-value move for BUMP is DNS.** It is a fitness transformation followed by above-median selection, so it can replace the fitness computation in the existing island-model GA with no grid and no descriptor bounds. It also tolerates high-dimensional or learned descriptors, which suits a game where the reachable descriptor space is unknown.
- **Suggested descriptors for BUMP.** Compute them in Rust per car per match and average over several matches. Most are 1-D, so pick 2–4 for MAP-Elites, or feed 6–10 to DNS:
  - Aggression: mean distance to the nearest enemy, and the fraction of time spent closing on a target.
  - Ram geometry: the share of damage dealt with the front vs taken from the side or rear; mean impact angle.
  - Weapon mix: puck shots per minute and puck hit rate, shield uptime, blast timing (match-time fraction at first use).
  - Kill style: ring-outs (pushing enemies through wall openings) vs damage kills.
  - Space use: fraction of time in cover behind obstacles, time near walls, position entropy, and how centred the car is as the arena shrinks.
  - Survival vs damage: survival time against damage dealt, the axis Kirk & Scirea used.
  - Third-partying: the fraction of hits landed on cars already engaged with someone else.
  - Target choice: weakest vs nearest vs most dangerous.
- **Two strategy-level alternatives that need no hand design:**
  - **Outcome-profile descriptor** (DRQ-style, or PATA-EC-style; see §2): a vector of win rates or placements against a fixed panel of frozen 21k-generation champions plus a few scripted bots, rank-normalised. Two agents count as different if they beat different opponents.
  - **Vision embedding** (GAME/ASAL-style) of low-resolution top-down renders. This costs CPU rendering, so use it only for elites or a re-scoring pass.
- **QDHF fits a hobby owner who watches replays.** A few hundred "these two replays look alike / different" judgements could train a descriptor projection, aiming the archive at the differences a human viewer actually notices.
- **12-car FFA evaluations are very noisy** (Kirk & Scirea reached only 40% genome→fitness predictability at 100 games). Elites therefore need many matches or re-evaluation before they are stored, otherwise lucky one-offs will fill the archive. Tjanaka et al. hit the same problem and used "corrected" re-evaluated archives.
- PGA-ME and DCRL-ME are a poor fit. They need a differentiable actor-critic setup (replay buffer, TD3, ideally a GPU), and BUMP's policies are recurrent. CMA-MAE variants, plain MAP-Elites, or DNS all slot into the existing black-box neuroevolution.

### Gaps
- I found no paper applying QD to a 12+-player free-for-all. All adversarial-QD work found (GAME, Tournament-Informed QD, FMSP) is two-sided. How to define "tasks" or opponents in an FFA is open; options include fixed opponent mixes and placement-based fitness.
- No study compares hand-crafted, outcome-profile and CLIP descriptors for *watchability*. GAME measures diversity in CLIP space itself, which is circular.
- I did not read the Nov 2025 QD survey ([Qin et al., Swarm & Evol. Comp.](https://doi.org/10.1016/j.swevo.2025.102240)) in depth.

---

## 2. Open-ended environment co-evolution (POET, PAIRED, PLR, ACCEL, Kinetix, OMNI/OMNI-EPIC, Genie): which apply to a game with a procedural arena generator?

### Takeaway
BUMP already has the ingredient these methods need: a seeded procedural arena generator plus a fast, deterministic sim. That makes POET/ACCEL-style co-evolution of arena parameters cheap. The 2024–25 evidence is clear, though: regret-proxy curricula (PLR/ACCEL) often fail to beat plain domain randomisation, while selecting levels by "learnability" (SFL; success rate p in the middle) works better. MAESTRO, a joint curriculum over environments *and* co-players, is the variant built for competitive multi-agent games and was tested on multi-car racing. LLM-generated environments (OMNI-EPIC) and world models (Genie 3) fall short of BUMP's need for bit-exact deterministic physics. They are useful at most for proposing arena or rule variants.

### Cited Findings

**POET / Enhanced POET (older, 2019–2020)**
- POET keeps environment–agent pairs. It mutates the encodings of environments whose agents are doing well, and admits a new environment only if it passes a minimal criterion (neither too hard nor too easy) and is novel. Agents are optimised with ES, and periodic transfer swaps in an agent from another environment if it does better ("goal-switching"). — [POET, arXiv:1901.01753](https://arxiv.org/html/1901.01753v3); [Enhanced POET, ICML 2020](https://proceedings.mlr.press/v119/wang20l.html)
- Enhanced POET's PATA-EC measures environment novelty with no domain knowledge. An environment is characterised by how it *ranks* all agents: scores are clipped, rank-normalised to [−0.5, 0.5], and compared by Euclidean distance. The idea: a new challenge should "induce a significantly distinct ordering" of agents. — [Enhanced POET](https://proceedings.mlr.press/v119/wang20l.html)
- ANNECS (accumulated number of novel environments created and solved) is its open-endedness metric. Enhanced POET reached about 175 after 60,000 iterations and was still rising; original POET plateaued near 85 after about 20,000. **Compute: about 12 days on 750 CPU cores per 60,000-iteration run**, with a population of 40 active environments. — [Enhanced POET](https://proceedings.mlr.press/v119/wang20l.html)

**UED: PAIRED, PLR, Robust PLR, ACCEL, SFL**
- PAIRED (older, 2020) trains an RL adversary to generate levels that maximise regret between a protagonist and an antagonist. Kinetix lists RL-based level generation "(Dennis et al., 2020)" among its generator options. — [Dennis et al., arXiv:2012.02096](https://arxiv.org/abs/2012.02096); [Kinetix](https://proceedings.iclr.cc/paper_files/paper/2025/hash/936ce22b767cf1a1496083e4725d3b21-Abstract-Conference.html)
- PLR scores random levels and replays high-scoring ones from a buffer. Robust PLR does not update the policy on the exploratory random-level rollouts. ACCEL additionally *mutates* high-scoring levels "to push the agent to the edge of its capabilities." — [No Regrets, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1d0ed12c3fda52f2c241a0cebcf739a6-Abstract-Conference.html)
- **No Regrets** (Rutherford et al., NeurIPS 2024) found that UED's regret approximations (MaxMC, PVL) correlate with *success rate* (r=0.61 and r=0.51) rather than learnability, and that state-of-the-art UED "fail[s] to outperform Domain Randomisation" in multi-agent JaxNav. Their fix, SFL, keeps a buffer of levels with the highest learnability p·(1−p) and trains on a mix (ρ=0.5) of buffer and random levels. Defaults: N=5,000 candidate levels, top K=1,000. On the hardest α=2% worst-case evaluation, SFL solved about 54% vs about 2% for DR and about 32% for Robust PLR (values read off a figure). Its limitation: deterministic dynamics and binary outcomes. — [No Regrets](https://proceedings.neurips.cc/paper_files/paper/2024/file/1d0ed12c3fda52f2c241a0cebcf739a6-Paper-Conference.pdf); [project page](https://sampling-for-learnability.github.io/)
- **Kinetix** (Matthews, Beukman, Lu, Foerster; ICLR 2025) is a JAX 2-D physics engine (Jax2D) with a procedural level generator that rejection-samples trivial and degenerate levels, plus 74 hand-designed holdout levels. Training ran 5B env steps with PPO and SFL, and "PLR … and ACCEL … provided no improvements over DR." Zero-shot holdout solve rates: about 0.76 for small levels vs 0.10 random; about 0.33–0.37 for medium; about 0.09–0.10 for large (slow progress, because many random large levels are unsolvable). Runtime: about 7–14 h per 1B steps on one L40S GPU. — [Kinetix ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/936ce22b767cf1a1496083e4725d3b21-Abstract-Conference.html); [paper PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/936ce22b767cf1a1496083e4725d3b21-Paper-Conference.pdf)
- **MAESTRO** (ICLR 2023, older but the key multi-agent UED method) builds a regret-based autocurriculum jointly over environments and co-players. It keeps a population of frozen past policies, each with its own PLR environment buffer, and prioritises high-regret (environment, co-player) pairs while giving every co-player a minimum probability. On a fixed single environment it reduces to a PFSP variant. In MultiCarRacing cross-play on 21 held-out F1 tracks it led with a cross-play win rate of about 0.52 (vs about 0.48 for PLR+SP and about 0.23–0.29 for DR baselines) and less time on grass. The paper also found that maximising regret over environments and co-players separately does not maximise it over the joint space. — [arXiv:2303.03376](https://arxiv.org/abs/2303.03376)

**LLM-generated environments and interestingness (OMNI, OMNI-EPIC)**
- OMNI-EPIC (Faldor, Zhang, Cully, Clune; ICLR 2025) works as follows:
  - An LLM task generator proposes a natural-language task, conditioned on similar archived tasks, both successes and failures.
  - An LLM environment generator writes executable Python env code with `reset`/`step`/`reward`/`terminated`, retrying up to 5 times on compile errors.
  - A post-generation "model of interestingness" (an LLM) rejects tasks that are not novel or worthwhile compared with their archive neighbours.
  - DreamerV3 agents train in PyBullet.
  - In one short run, agents completed 16 tasks, failed 6, and 1 task was judged uninteresting. "Due to limited computational resources in our academic lab, the runs are shorter."
  — [OMNI-EPIC ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d40d7cbe7210f8a13ea0149eeae9c6de-Abstract-Conference.html); [code](https://github.com/maxencefaldor/omni-epic)
- OMNI (older, 2023) introduced FM-based "models of human notions of interestingness" for picking which tasks to learn next. — [Zhang, Lehman, Stanley, Clune, arXiv:2306.01711](https://arxiv.org/abs/2306.01711)

**World models (Genie)**
- Genie 3 (DeepMind, Aug 2025) generates interactive worlds from text at 720p and 24 fps, "retaining consistency for a few minutes," with "promptable world events." It was used to generate worlds for a SIMA agent. Its listed limitations include "Accurately modeling complex interactions between multiple independent agents in shared environments is still an ongoing research challenge," and interaction lasting minutes, not hours. — [DeepMind blog](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/)
- Project Genie (Jan 2026) opened Genie 3 to US Google AI Ultra subscribers as a prototype, with generations limited to 60 seconds. — [Google blog](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/project-genie/)

**Environment randomisation and emergence**
- In hide-and-seek, the emergent autocurriculum was "fairly robust as long as we randomize the environment." With less randomisation "fewer stages of the skill progression emerges, and at times less sophisticated strategies emerge." — [Baker et al. 2019](https://arxiv.org/html/1909.07528)

### Inferences
- **Most applicable:** an SFL/ACCEL-style **arena curriculum** combined with a MAESTRO-style **joint arena × opponent buffer**. For BUMP, define p for a candidate arena seed (or mutated arena parameters) as the learner population's rate of beating the frozen-champion field there. Keep arenas with high p(1−p), and mutate them ACCEL-style: move obstacles, widen or narrow wall openings, change the shrink schedule. BUMP is deterministic and can define a binary win, which satisfies SFL's stated assumptions.
- **PATA-EC carries over directly.** An arena is "interesting" if it reorders the archive's agents differently from existing arenas. That rewards arenas where, say, cover-users beat brawlers. It is also a natural pressure *against* the one-style collapse: an arena that favours a non-brawl style is by definition novel under PATA-EC.
- **Do not let generated environments break determinism or replay.** OMNI-EPIC-style LLM code generation should be confined to emitting *parameters* in BUMP's existing arena schema, or new rule toggles implemented in Rust, never arbitrary code in the training loop. An LLM "interestingness" judge filtering a few hundred proposed arena/rule variants is affordable; one per training match is not.
- Genie-style world models do not apply to training BUMP agents: the sim must be bit-exact and run as WASM, and Genie 3 itself flags multi-agent interaction as unsolved. They might serve as a visual concept tool at most.
- POET's original budget (about 9,000 core-days) was for a slow Python bipedal-walker sim, so BUMP's much faster Rust sim on 32 cores could run a scaled-down POET (e.g., 10–20 active arena–population pairs). This is an extrapolation; no per-evaluation cost comparison was found.

### Gaps
- No published study applies UED or POET to a 12-player FFA. MAESTRO and No Regrets cover two-player zero-sum or cooperative navigation.
- I did not verify any Kinetix follow-ups from 2026.
- How well PATA-EC would separate BUMP arenas is untested; it depends on archive diversity, which is low at the start (a single converged style).

---

## 3. Sakana AI and similar 2025–2026 open-ended / ALife search (ASAL, Digital Red Queen, AI Scientist, Clune lab): what is genuinely new?

### Takeaway
The 2025–26 frontier has three strands:
- **Foundation models as observers or judges of interestingness and diversity**: ASAL, GAME's CLIP descriptors, QDSP embeddings, ShinkaEvolve novelty rejection.
- **LLMs as mutation operators in adversarial or self-improving loops**: Digital Red Queen, FMSP/QDSP, Darwin Gödel Machine, Hyperagents.
- **Continual learning inside ALife sims**: Petri-Dish NCA and the browser-based Digital Ecosystems.

Digital Red Queen exists and is verified: arXiv Jan 2026, GECCO 2026. Its key lesson for BUMP is sobering: pure Red Queen self-play converged *toward a single general-purpose strategy* across independent runs, which mirrors BUMP's plateau. Diversity has to be maintained explicitly.

### Cited Findings

**Digital Red Queen (DRQ), verified**
- "Digital Red Queen: Adversarial Program Evolution in Core War with LLMs," by Akarsh Kumar, Ryan Bahlous-Boldi, Prafull Sharma, Phillip Isola (MIT), Sebastian Risi, Yujin Tang, David Ha (Sakana AI). arXiv 2601.03335 (Jan 6, 2026), Sakana blog Jan 8, 2026, published at GECCO 2026. — [arXiv](https://arxiv.org/html/2601.03335); [Sakana blog](https://sakana.ai/drq/); [GECCO 2026](https://dl.acm.org/doi/10.1145/3795095.3805116); [code](https://github.com/SakanaAI/drq)
- Algorithm: in round t, evolve a new warrior that maximises expected fitness against *all* previous champions {w₀…w_{t−1}}. Older warriors are never updated, because "historical self-play promotes stability and mitigates cyclic dynamics." The inner loop is MAP-Elites with LLM mutation (GPT-4.1 mini); descriptors are spawned threads and memory coverage. — [arXiv](https://arxiv.org/html/2601.03335)
- Results:
  - Warriors generated zero-shot by the LLM beat only 1.7% of 294 human warriors; best-of-N reached 22.1%.
  - Evolved specialists collectively beat 89.1% after 1,000 iterations, but a single evolved warrior beat or tied only 27.9% (brittle).
  - Over multi-round DRQ (96 runs), generality against 317 held-out humans rose from about 50% (round 1) to about 61% (round 20).
  - Raising the history length from K=1 to K=10 gave "a 77% reduction in the total number of cycles."
  — [arXiv](https://arxiv.org/html/2601.03335)
- **Convergent evolution**: across independent runs, phenotype variance falls, "a convergence pressure toward a single general-purpose behavioral strategy," while genotype (code-embedding) variance stays flat. The authors call it "a universal attractor in phenotype space." Emergent strategies named on the blog: "targeted bombing, self-replication, and massive multithreading." — [arXiv](https://arxiv.org/html/2601.03335); [Sakana blog](https://sakana.ai/drq/)

**ASAL, Automated Search for Artificial Life (Sakana/MIT/OpenAI/IDSIA)**
- Kumar, Lu, Kirsch, Tang, Stanley, Isola, Ha. Preprint Dec 24, 2024; published in *Artificial Life* 31(3):368–396, Sept 2025. A vision-language FM (CLIP) serves three uses:
  - (a) a supervised target: match a text prompt;
  - (b) open-endedness: historical-nearest-neighbour novelty of frames along a trajectory in CLIP space;
  - (c) illumination: maximise nearest-neighbour distance among a set of simulations.
  Optimisers: Sep-CMA-ES and a custom diversity-preserving GA. Substrates: Boids, Particle Life, Game of Life, Lenia, NCA. — [Artificial Life journal](https://direct.mit.edu/artl/article/31/3/368/132866/Automating-the-Search-for-Artificial-Life-With); [arXiv:2412.17799](https://arxiv.org/abs/2412.17799); [project page](https://pub.sakana.ai/asal/)
- Results: Conway's Game of Life ranks in the top 5% most open-ended of the 262,144 life-like CAs under the CLIP-novelty score. Illumination produced "simulation atlases": new Lenia life-forms, and Boids behaviours including "flocking … snaking, grouping, circling." — [Artificial Life journal](https://direct.mit.edu/artl/article/31/3/368/132866/Automating-the-Search-for-Artificial-Life-With)

**Other Sakana 2025–2026**
- **Petri Dish NCA** (Ivy Zhang et al., Sakana; ALIFE 2025, blog Oct 31/Nov 5, 2025): several NCA "species" compete for territory and *keep learning by gradient descent during the simulation*. Emergent "cyclic dynamics, territorial defense, and spontaneous cooperation." Hyperparameters were searched using ASAL's open-endedness score or video-compression scores. — [project page](https://pub.sakana.ai/pdnca/); [blog](https://sakana.ai/pd-nca/)
- **Digital Ecosystems** (Apr 19, 2026): an interactive, browser-based, fully client-side PD-NCA platform. Users can draw walls, seed species and tune 40+ parameters. The finding: online learning "acts to stabilize the whole system," allowing edge-of-chaos regimes. — [Sakana blog](https://sakana.ai/digital-ecosystem/); [code](http://github.com/SakanaAI/digital-ecosystem)
- **ShinkaEvolve** (Sep 2025): an open-source LLM program-evolution framework.
  - Reached a new state of the art on 26-circle packing with only 150 samples.
  - Key mechanisms: exploration/exploitation-balanced parent sampling, novelty-based rejection sampling with code embeddings plus an "LLM-as-novelty-judge," and a bandit over an ensemble of LLMs.
  - Stated limitation: restricted "to problems with well-defined numerical objectives."
  — [Sakana blog](https://sakana.ai/shinka-evolve/); [arXiv:2509.19349](https://arxiv.org/html/2509.19349)
- **The AI Scientist-v2** (Apr 2025, Sakana/Oxford/UBC): one of three fully AI-generated papers passed workshop peer review at an ICLR workshop (scores 6, 6, 7; average 6.33) and was withdrawn by prior arrangement. The authors judged none "met the quality standards typical of top-tier main-track conferences." — [arXiv:2504.08066](https://arxiv.org/abs/2504.08066). Clune's CV lists a 2026 *Nature* paper, "Towards end-to-end automation of AI research." — [Clune CV](https://jeffclune.com/media/Jeff-Clune-CV.pdf)

**Jeff Clune lab, 2025–2026**
- **Darwin Gödel Machine** (Zhang, Hu, Lu, Lange, Clune; May 2025, ICLR 2026). An archive-based open-ended evolution of self-modifying coding agents. Parent selection is proportional to score and inversely proportional to the number of children. In 80 iterations it improved SWE-bench from 20.0% to 50.0% and full Polyglot from 14.2% to 30.7%. Ablations without the open-ended archive stagnated. Cost: **about USD 22,000 per SWE-bench run**. — [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/aa5f5e6eb6f613ec412f1d948dfa21a5-Abstract-Conference.html); [arXiv:2505.22954](https://arxiv.org/abs/2505.22954)
- **Hyperagents** (Zhang, Zhao, Yang, Foerster, Clune, Jiang, Devlin, Shavrina; Mar 2026, NeurIPS 2026). The meta-level self-modification procedure is itself editable (DGM-H). It improved paper review on test tasks from 0.0 to 0.710 and robotics reward design from 0.060 to 0.372. Meta-improvements "transfer across domains and accumulate across runs." Future work it names: co-evolving the task distribution. — [arXiv:2603.19461](https://arxiv.org/abs/2603.19461); [NeurIPS 2026 poster](https://neurips.cc/virtual/2026/loc/sydney/poster/153670)
- **Foundation Model Self-Play / QDSP** (RLC 2025), covered in §1. — [arXiv:2507.06466](https://arxiv.org/html/2507.06466)
- **OMNI-EPIC** (ICLR 2025), covered in §2. Clune's ALIFE 2026 talk, "Open-Ended, Quality Diversity, and AI-Generating Algorithms in the Era of Foundation Models," lists OMNI, VPT, ADAS, DGM, Hyperagents and The AI Scientist as the lab's current agenda. — [ALIFE 2026 abstract](https://doi.org/10.1162/isal.a.930)
- Related (UCSB, Feb 2026): **Group-Evolving Agents** treats a group of agents as the evolutionary unit, with shared experience. It reports 71.0% vs 56.7% on SWE-bench Verified compared with prior self-evolving methods. — [arXiv:2602.04837](http://arxiv.org/abs/2602.04837)

**Framing**
- Hughes et al. (ICML 2024 position paper) define a system as open-ended "from the perspective of an observer" if and only if its artifacts are both **novel** (increasingly unpredictable to the observer's model) and **learnable** (more history makes them more predictable). — [Hughes et al. 2024](https://proceedings.mlr.press/v235/hughes24a.html)

### Inferences
- **What is genuinely new in 2025–26 and usable for BUMP:**
  - (i) **FM embeddings as domain-agnostic behaviour or novelty spaces** (ASAL → GAME → PD-NCA search), which give a "watchability" proxy with no hand design.
  - (ii) **Archive-of-champions adversarial loops** (DRQ) with measured cycle reduction.
  - (iii) **Novelty rejection before evaluation** (ShinkaEvolve, QDSP), useful when evaluations are expensive. They are not expensive for BUMP's MLPs, but they would be for LLM-generated bots or arena variants.
  - (iv) **Adversarial-QD algorithms and metrics** (GAME, Tournament-Informed QD).
- **DRQ's convergence result predicts BUMP's plateau.** An adversarial objective plus a growing history pushes populations toward one general-purpose "attractor" phenotype, which BUMP's quick-brawl convergence resembles. DRQ kept genotype diversity but not phenotype diversity. To get *visibly different* play, behaviour diversity has to be **selected for** (QD archive, DNS, or descriptor niches), not just hoped for from arms races.
- Hughes et al.'s definition maps neatly onto "fun to watch": strategies that keep surprising the viewer (novel) yet are legible (learnable). A CLIP/VLM-based novelty measure of replays is literally the ASAL operationalisation of that observer.
- LLM-in-the-loop systems are expensive per evaluation (DGM about $22k per run). For BUMP, LLMs belong in the *outer* loop: proposing descriptors, arena or rule variants, scripted opponent bots, or judging the top elites' replays. The 2,700-matches/s inner loop should stay pure neuroevolution.

### Gaps
- DRQ reports no compute or LLM-call cost and does not clearly state rounds or iterations per round for the multi-round runs.
- I found no 2025–26 Sakana or Clune work that evolves neural policies in a real-time multi-agent physics game. Their adversarial work is in Core War (programs) or LLM-written policies (Car Tag).
- I did not verify whether ASAL-style CLIP scoring has been used to rank *agent behaviours* for human entertainment value; GAME uses CLIP only for diversity.

---

## 4. Red Queen / coevolution dynamics: avoiding cycling and keeping progress measurable

### Takeaway
The established recipe has two parts:
- **Train against a growing, frozen history.** Use a hall of fame or league; sample opponents by win-rate prioritisation (PFSP) and keep a floor probability on old ones.
- **Measure against fixed anchors.** Use a frozen champion panel (Elo/round-robin), a dominance tournament for strict progress, and an explicit cycle count.

DRQ (2026) quantifies the payoff: 77% fewer cycles at K=10 than K=1. Tournament-Informed QD (2026) supplies QD-specific adversarial metrics. BUMP's 21k-generation champions are the ideal frozen anchor set.

### Cited Findings
- **Opponent sampling.** Bansal et al. (older, ICLR 2018; sumo and other MuJoCo competitive tasks) found that training against only the latest opponent produces imbalance, with one side running away. Sampling random *old* opponents worked better: δ=0 (uniform over all history) was best for Ant, δ=0.5 for Humanoid. — [arXiv:1710.03748](https://arxiv.org/abs/1710.03748)
- **League training (AlphaStar, older 2019)**:
  - Main agents play 35% self-play, 50% PFSP against all past players, and 15% against forgotten past selves and exploiters.
  - Main exploiters train only against the main agents. League exploiters use PFSP against the whole league.
  - PFSP weighting is f_hard(x)=(1−x)^p, which spends no games on opponents already beaten.
  - About 900 players were created; each agent used 32 TPUs for 44 days.
  - Of about 3,000,000 rock–paper–scissors cycles in the league payoff matrix, almost all involved exploiters; only about 200 involved main agents alone.
  — [Nature 2019](https://www.nature.com/articles/s41586-019-1724-z); [summary by co-author Czarnecki](https://lejlot.com/research/alphastar/)
- **Theory of cycles**:
  - Balduzzi et al. (older, ICML 2019): in non-transitive games "there is no longer a clear objective." They propose PSRO_rN, which uses game-theoretic niching to build diverse, effective populations. — [PMLR](http://proceedings.mlr.press/v97/balduzzi19a/balduzzi19a.pdf)
  - Czarnecki et al. (older, NeurIPS 2020), "Real World Games Look Like Spinning Tops": transitive strength sits on one axis and the number of cycles at each strength on another. A population must be at least as large as the cyclic layer for fixed-memory fictitious play to keep improving; populations "are necessary." — [NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/ca172e964907a97d5ebd876bfdd4adbd-Paper.pdf)
- **Hall of Fame and dominance tournament (older, 2002)**:
  - In NEAT robot-duel coevolution, each host faced the champions of the 4 fittest species plus 8 random Hall-of-Fame members (populations of 256).
  - The dominance tournament tracks strictly better strategies: each new dominant strategy must beat *all* previous dominant ones over 288 games.
  - Failures to enter the ranking count as circularities: 48 in complexifying coevolution vs 93 in fixed-topology coevolution, 63 of them after stagnation.
  — [Stanley & Miikkulainen 2002](https://nn.cs.utexas.edu/downloads/papers/stanley.geccows02.pdf)
- **DRQ (2026)**: older warriors stay frozen. Generality against held-out opponents rises with rounds. History K=10 vs K=1 gave a 77% reduction in cycles. — [arXiv:2601.03335](https://arxiv.org/html/2601.03335)
- **MAESTRO**: keeping a population of past co-players "helps avoid cycles in strategy space," and per-co-player environment buffers keep regret estimates accurate under non-stationarity. — [arXiv:2303.03376](https://arxiv.org/abs/2303.03376)
- **Adversarial QD metrics (GECCO 2026)**: six metrics (win rate, ELO, expertise, robustness, coverage, AQD-score) computed from an inter-variant tournament, because classic QD-score cannot compare sets of adversarial solutions. GAME also runs a tournament between previous and new tasks every generation. — [Tournament-Informed AQD](https://dl.acm.org/doi/10.1145/3795095.3805154); [GAME](https://arxiv.org/html/2505.06617v5)
- **Environment-side progress**: ANNECS counts only environments that pass the minimal criterion against all agents so far *and* are eventually solved. — [Enhanced POET](https://proceedings.mlr.press/v119/wang20l.html)

### Inferences
- **BUMP measurement stack:**
  - (1) A fixed **anchor panel**: the frozen tribe champions from the 21k-generation run, plus 2–3 scripted bots such as a pure rammer, a puck-sniper and a camper. Report each elite's placement and win rate against it. This plays the role of DRQ's held-out human warriors ("generality").
  - (2) A **dominance tournament** over generation champions to detect real progress vs style-switching.
  - (3) **Cycle counting** on the champion payoff matrix (A>B>C>A at ≥60–70% win rates).
  - (4) **QD-score and coverage** over the descriptor archive.
  - (5) Optionally, **ANNECS** for arena co-evolution.
- **For opponent selection in 12-car matches:** fill seats from a mix of the current population, PFSP-weighted hall-of-fame and archive elites, and anchor champions. AlphaStar-style "exploiter" islands map naturally onto BUMP's existing 4-tribe island model. For example, re-purpose one tribe as a main exploiter against the current best, and one as a league exploiter against the whole archive. An exploiter that finds a counter-style becomes a new niche, which is exactly the visible diversity wanted.
- In a 12-player FFA, wins are dominated by luck and third-party effects, so Elo-style 1v1 ratings need care. Rating against the frozen anchor panel with many matches per rating is more stable than self-referential population Elo.

### Gaps
- I did not research multiplayer rating systems (TrueSkill/OpenSkill) or their use in coevolution. No source found on cycle detection or measurement specifically in N>2-player FFA coevolution.
- No quantitative source on how quickly hall-of-fame sampling slows adaptation in very fast sims, where history grows to thousands of members.

---

## 5. Compute needs and typical outcomes at hobby scale on CPU; which methods run naturally with an existing fast CPU simulator and neuroevolution code

### Takeaway
Compute is not BUMP's bottleneck. Typical published QD budgets are around 1M–2M evaluations per run (DNS, Tjanaka et al., GAME, Tournament-Informed QD), which BUMP covers in minutes to hours. The natural fits are gradient-free: MAP-Elites/CVT-ME, **DNS**, **CMA-MAE variants via pyribs** (or a Rust port), POET/ACCEL/SFL-style arena selection, and hall-of-fame/league self-play. Poor fits: QDax-specific speedups (they come from JAX-vectorised simulators), PGA-ME/DCRL-ME (actor-critic plus GPU), Kinetix-scale PPO, and per-evaluation LLM loops (dollars per call). All QD and curriculum options leave the policy an MLP, so browser deployment is unaffected.

### Cited Findings
- QDax says "QD algorithms usually take days/weeks to run on large CPU clusters. With QDax, QD algorithms can now be run in minutes," through JIT-compiled JAX on GPUs and TPUs. It implements MAP-Elites, CVT-ME, AURORA, PGA-ME, DCRL-ME, QDPG, CMA-ME, OMG-MEGA, CMA-MEGA, MOME, MEES, ME-PBT and ME-LS. A pip install gives CPU-only JAX by default. — [QDax docs](https://qdax.readthedocs.io/en/stable/); [JMLR paper](https://www.jmlr.org/papers/v25/23-1027.html)
- Tjanaka et al. 2023 ran 1M evaluations per QDGym trial on **100 CPUs** (single-threaded algorithm). Wall-clock: about 3.9–8 h for the CMA-MAE variants and plain MAP-Elites, vs about 11–19 h for PGA-ME, which also had a P100 GPU for TD3. Memory: about 77–112 MB vs 216–374 MB. — [arXiv:2210.02622](https://arxiv.org/html/2210.02622v3)
- Single-episode evaluations in stochastic environments let lucky solutions into archives. Tjanaka et al. re-evaluated final archives over 10 episodes ("corrected metrics"). — [arXiv:2210.02622](https://arxiv.org/html/2210.02622v3)
- Lim, Flageat & Cully estimate that a PGA-ME variant with a high critic update-to-data ratio would need "almost 900 hours of training on a GPU" for 10⁶ evaluations, which they call "clearly impractical." — [arXiv:2303.06164](https://arxiv.org/abs/2303.06164)
- Published evaluation budgets:
  - DNS: about 1×10⁶ evaluations (Kheperax). — [DNS](https://arxiv.org/abs/2502.00593)
  - DCRL-ME: 1M evaluations, 20 seeds. — [DCRL-ME](https://arxiv.org/html/2401.08632)
  - GAME/Parabellum: 20 × 100,000 = 2M evaluations. — [GAME](https://doi.org/10.1162/isal.a.859)
  - Tournament-Informed QD: 1.5M evaluations per run. — [GECCO 2026](https://dl.acm.org/doi/10.1145/3795095.3805154)
- POET: about 12 days on 750 CPU cores per run. — [Enhanced POET](https://proceedings.mlr.press/v119/wang20l.html)
- Kinetix: about 7–14 h per 1B steps on one L40S GPU, 5B steps per run. — [Kinetix PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/936ce22b767cf1a1496083e4725d3b21-Paper-Conference.pdf)
- Hide-and-seek (older, 2019) needed 132.3M episodes (31.7B frames, 34 h on a large distributed setup) to reach stage 4 (ramp defense) and 380M episodes for box-surfing. Batch sizes of 16k or 8k chunks "never converged." — [Baker et al.](https://arxiv.org/html/1909.07528)
- LLM-heavy loops: DGM about $22k per SWE-bench run, about $10k for baselines. FMSP generated 250–300 policies per side. OMNI-EPIC's short runs produced tens of tasks. — [DGM](https://proceedings.iclr.cc/paper_files/paper/2026/file/aa5f5e6eb6f613ec412f1d948dfa21a5-Paper-Conference.pdf); [FMSP](https://arxiv.org/html/2507.06466); [OMNI-EPIC](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d40d7cbe7210f8a13ea0149eeae9c6de-Abstract-Conference.html)
- SFL's extra rollouts for scoring candidate levels "do[] not dramatically increase our overall compute time" when environments run fast. — [No Regrets](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1d0ed12c3fda52f2c241a0cebcf739a6-Abstract-Conference.html)

### Inferences
- **Throughput arithmetic for BUMP** (my own estimates): 2,700 matches/s is about 9.7M matches/h, or about 233M/day. Each match seats 12 cars. Evaluating every candidate over 16 matches with all 12 seats filled by candidates, a 1M-candidate QD run is about 1.3M matches, roughly 8 minutes. With 1 candidate plus 11 fixed opponents per match it is about 16M matches, roughly 1.6 h. A run the size of hide-and-seek's episode count (about 132M–380M matches) would take about 0.6–1.6 days. *Caveat:* gradient RL and neuroevolution differ in sample efficiency, and BUMP's match length is not known here, so this compares episode counts only.
- Because evaluations are so cheap, BUMP can afford **heavy re-evaluation** (dozens of matches per elite, across many arena seeds) to beat FFA noise. In published QD, noise is usually controlled more cheaply because evaluations are expensive.
- **What runs naturally on the existing codebase:**
  - **DNS** as a fitness transform inside each island.
  - A **MAP-Elites/CVT archive** (≈1–10k cells) as a shared "zoo" across islands, with islands acting as emitters.
  - **sep-CMA-MAE or OpenAI-MAE emitters.** They are Θ(n), and an MLP with 97 inputs, a modest hidden layer and 5 outputs is likely only a few thousand parameters, well inside the ~20k-parameter regime Tjanaka validated on CPU.
  - **SFL/ACCEL arena scoring**, using the existing seeded generator.
  - **Hall-of-fame/PFSP opponent sampling** and a frozen champion anchor panel.
- **What needs new infrastructure:**
  - CLIP/VLM descriptors, which need a headless renderer and an embedding model on CPU (feasible for elite re-scoring only).
  - LLM outer loops for arena/rule proposals, descriptor proposals, or scripted-bot generation à la QDSP. These need API budget, but the count is in the hundreds, not millions.
  - PGA-ME/DCRL-ME/PPO, which need differentiable training and preferably a GPU.
- **Browser constraint:** every QD, curriculum and league method above outputs the same MLP architecture, so the WASM replay and live play path is untouched. LLM-written *code* policies (FMSP/DRQ style) would break the "policy = MLP" invariant. If used at all, they should be limited to scripted opponents or anchors that are themselves compiled into the Rust/WASM sim.
- **Spot VMs:** archives and halls of fame are state that has to survive preemption. Checkpoint them along with the populations. This follows from the method design rather than from any source.
- **A concrete "edge of the possible but feasible" stack** (my synthesis):
  - (1) QD self-play: DNS or MAP-Elites over 3–5 hand-crafted BUMP descriptors plus an outcome-profile vector against the frozen champions.
  - (2) A league: exploiter tribes and PFSP over a hall of fame.
  - (3) Co-evolution of the arena generator: SFL learnability filtering, ACCEL mutation, and PATA-EC novelty, so arenas favouring non-brawl styles survive.
  - (4) A sparse LLM/VLM outer loop: OMNI-style interestingness judging of proposed arena/rule variants, and periodic VLM or human (QDHF) scoring of the top elites' replays to refine descriptors.

### Gaps
- I found no published wall-clock numbers for QD with a native Rust or C++ simulator on a 32-core machine. The estimates above are arithmetic extrapolations.
- BUMP's MLP parameter count and match length were not given precisely. They affect CMA-MAE choice (full vs separable covariance) and the time comparisons.
- No source quantifies how many matches per evaluation are needed for stable fitness in a 12-player FFA.

---

## 6. Most visually striking and watchable results (emergent strategies, diversity of play styles)

### Takeaway
The most watchable results come from **multi-agent competition in physically rich, randomised environments that have manipulable affordances**: hide-and-seek's six strategy phases, including box-surfing. Diversity atlases (ASAL) and arms-race snapshots (GAME, DRQ) are the visual hallmark of the QD and ALife side. Continual-learning ecosystems (PD-NCA, Digital Ecosystems) are the 2025–26 "mesmerising to watch" entries and run in the browser. Common threads: environment randomisation, objects or terrain agents can exploit, and explicit diversity pressure.

### Cited Findings
- **Hide-and-seek** (older, 2019) produced six emergent phases from a simple team reward: (1) running and chasing, (2) fort building (after about 25M episodes), (3) ramp use (about 75M later), (4) ramp defense (10M later), (5) box surfing (after 380M total; an exploit of the physics, where an agent rides a box while applying force), (6) surf defense. The authors "originally believed defending against ramp use would be the last stage." With less environment randomisation, fewer stages emerged and agents settled for using boxes "as moveable shields." — [Baker et al.](https://arxiv.org/html/1909.07528); [OpenAI blog](https://openai.com/index/emergent-tool-use/)
- **ASAL atlases**: illumination in Lenia found "many previously unseen life-forms" organised by colour and shape. Boids showed flocking plus "snaking, grouping, circling, and other variations." — [Artificial Life 2025](https://direct.mit.edu/artl/article/31/3/368/132866/Automating-the-Search-for-Artificial-Life-With)
- **GAME arms race** (Parabellum RTS): "The Red elites increased their focus on the archers, prompting the Blue elites to counter by prioritizing healing for their archers." Soft-robot wrestling: GAME found faster morphologies than the one-sided QD baselines. Videos are in the repo. — [ALIFE 2025](https://doi.org/10.1162/isal.a.859); [arXiv](https://arxiv.org/html/2505.06617v5); [code/videos](https://github.com/Timothee-ANNE/GAME)
- **DRQ Core War battles** are visualised with opcode symbols and per-warrior colour ownership of memory. Emergent strategies: "targeted bombing, self-replication, and massive multithreading." The blog describes self-modifying code as producing "very chaotic" dynamics. — [Sakana blog](https://sakana.ai/drq/)
- **PD-NCA / Digital Ecosystems**: emergent "cyclic dynamics, territorial defense, and spontaneous cooperation". Cooperation emerged even though the loss is purely competitive. Digital Ecosystems runs client-side in the browser, and Sakana says "We find it mesmerizing to watch species carve out territories and reorganise when you perturb them." — [PD-NCA](https://pub.sakana.ai/pdnca/); [Digital Ecosystems](https://sakana.ai/digital-ecosystem/)
- **MAESTRO (MultiCarRacing)**: agents trained jointly over tracks and opponents spent less time on grass and won more head-to-head races on 21 held-out F1 tracks. — [arXiv:2303.03376](https://arxiv.org/abs/2303.03376)
- **GVGAI "team of distinct agents"**: six behaviour-type agents per game, including ones that explore or collect items rather than win. — [Guerrero-Romero et al. 2023](https://doi.org/10.1109/tg.2023.3241864)

### Inferences
- **For BUMP, the hide-and-seek lesson matters most.** Watchable strategy phases came from *affordances* (movable or lockable objects, ramps) plus *randomised layouts*. BUMP already has obstacles, wall openings (ring-outs), a shrinking arena and three abilities. Arena co-evolution that varies cover density, opening placement and shrink timing (§2), combined with QD pressure on descriptors like cover use, ring-out kills and puck-sniping (§1), is the most direct route to distinct, legible styles. Candidate styles: snipers that stun and push through openings, campers behind cover, late-game survivors, and "vultures" who third-party fights.
- **Presentation matters as much as discovery.** An ASAL- or GAME-style "atlas" (a grid of replay thumbnails laid out by descriptor) and a "lineage/arms-race" view (DRQ-style champion succession) are cheap to build on BUMP's bit-exact WASM replays. They would show the diversity directly to viewers.
- DRQ's convergence result (§3) and hide-and-seek's dependence on randomisation agree: without explicit diversity pressure and environment variety, competition tends to collapse onto one dominant style, which is what BUMP's current run did.

### Gaps
- No source measures "watchability" or entertainment value of evolved agents quantitatively. All claims above are qualitative (videos and author descriptions).
- I did not verify the classic competitive-coevolution visuals (e.g., Karl Sims 1994 creatures, Bansal et al.'s sumo behaviours) beyond method details, so they are not cited as evidence here.
