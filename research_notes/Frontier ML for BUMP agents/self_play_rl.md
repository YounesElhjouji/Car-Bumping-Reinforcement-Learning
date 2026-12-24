# Large-scale self-play deep RL for multi-agent free-for-all games (candidate next training method for BUMP)

Dating note: most of the landmark systems (OpenAI Five, AlphaStar, FTW, hide-and-seek, sumo) date from 2017–2019, and GT Sophy from 2022. They are marked [older]. The 2024–2026 material is mostly about infrastructure, not new self-play paradigms: PufferLib 2.0/3.0, Apple's GIGAFLOW (ICML 2025), Meta MMO (2024), the Neural MMO competition results (2023 competition, written up in 2025), GT Sophy 2.x (2023–2025), and several PSRO-efficiency papers (2025–2026). I found no 2025–2026 result that replaces PPO self-play with population or league opponent sampling as the practical default.

Throughout, "SPS" means agent-steps per second (one observation→action→reward sample for one agent).

---

## 1. Which self-play frameworks/algorithms are state of the art, and what did the flagship systems learn about FFA / many-agent settings?

### Takeaway
In practice the state of the art is still PPO-family on-policy learning (IPPO/MAPPO with shared parameters, made very fast as in PufferLib 3.0), wrapped in an opponent-sampling scheme. The scheme ranges from "80% latest self + 20% past" (OpenAI Five) up to a full AlphaStar-style league with PFSP and exploiters, and optionally population-based training (FTW) to evolve reward weights and hyperparameters. PSRO-family methods are theoretically principled, but surveys say they scale poorly beyond two players or teams. For a 12-player FFA, the strongest precedents come from many-agent shared-policy self-play (GIGAFLOW: 150 agents per world; Neural MMO: 128 agents) rather than from 1v1 leagues.

### Cited Findings
**Core learning algorithms**
- PufferLib 3.0's trainer is "a set of enhancements to PPO". One enhancement combines GAE with V-trace; the authors report that V-trace on its own "was just worse than GAE". They also state "PPO with a single-layer LSTM solves DoTA" and "On-policy methods work great and are fast with unlimited data". Off-policy methods are favoured mainly in data-poor settings. — [PufferLib Ultra Opinionated Guide](https://puffer.ai/blog/ultra-guide/)
- PufferLib 3.0 claims its new trainer "solves problems out-of-the-box that 2.0 couldn't solve in a 200 run sweep" and ships a hyperparameter tuner (Protein, a modified CARBS). — [PufferLib 3.0 blog](https://puffer.ai/blog/3.0/)
- The Meta MMO baselines (2024) use Independent PPO (IPPO) with historical self-play through PufferLib's Clean PuffeRL, an extension of CleanRL's PPO for many-agent training. Training and execution are decentralized, so team sizes are flexible. — [Massively Multiagent Minigames (Choe, Sullivan, Suárez 2024)](https://arxiv.org/abs/2406.05071)
- MAPPO (PPO with a centralized value function) performs strongly on cooperative MARL benchmarks, and independent PPO is competitive on SMAC. These are abstract-level claims; I did not re-fetch them this session. — [Yu et al., "Surprising Effectiveness of PPO in Cooperative Multi-Agent Games"](https://arxiv.org/abs/2103.01955); [de Witt et al., "Is Independent Learning All You Need in SMAC?"](https://arxiv.org/abs/2011.09533)
- GT Sophy [older, 2022] is a notable off-policy exception. It used QR-SAC (distributional SAC, 32 quantiles, N-step backups) with 4×2048 ReLU MLPs, a 10^7-transition replay buffer and minibatch 1,024. — [Wurman et al., Nature 2022 (author PDF)](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf); [Supplementary](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-021-04357-7/MediaObjects/41586_2021_4357_MOESM1_ESM.pdf)

**Opponent-sampling and meta-strategy taxonomy** (from the self-play survey, version dated Oct 2025)
- Vanilla self-play (always face the latest self) "is effective in transitive games, but it can lead the agent to cyclic learning patterns in non-transitive games". — [Zhang et al., Survey on Self-play Methods in RL](https://arxiv.org/html/2408.01072)
- Fictitious self-play samples uniformly from past selves. δ-uniform self-play (Bansal et al.) samples uniformly from the most recent (1−δ) fraction of checkpoints. PFSP weights opponents by f(P[win]): f(x)=(1−x)^p focuses on hard opponents and f(x)=x(1−x) on similar-skill ones. — [Survey](https://arxiv.org/html/2408.01072)
- PSRO variants: Pipeline-PSRO (parallel), XDO, Anytime/Self-play PSRO, Mean-field PSRO for many agents, α-PSRO (uses α-rank for multi-player general-sum games), and JPSRO (CE/CCE solution concepts for multi-player general-sum games). — [Survey](https://arxiv.org/html/2408.01072)
- NeuPL (Neural Population Learning) represents the population in a unified conditional network, which enables transfer across policies. — [Survey](https://arxiv.org/abs/2408.01072)
- The PSRO survey (IJCAI 2024) says that as player count grows the normal-form meta-game blows up, and "the practicality of applying PSRO diminishes when dealing with a very large number of players". This is mitigated only in special classes such as symmetric games. — [Bighashdel et al., PSRO: A Survey](https://ijcai.org/proceedings/2024/880)
- Recent PSRO cost-reduction work:
  - JBR-PSRO (AAMAS 2026) reuses one joint dataset to compute best responses for all agents, reaching near-PSRO NashConv with about half the best-response episodes. — [arXiv 2602.06599](https://arxiv.org/html/2602.06599v1)
  - Simulation-Free PSRO (Dec 2025) identifies game simulation as PSRO's main runtime bottleneck. — [arXiv 2601.05279](https://arxiv.org/abs/2601.05279)
  - GFXP (JMLR 2025) trains a self-play main policy plus a "counter population" of best responses to its checkpoints. It beat state-of-the-art football models with >94% win rate, and the authors argue SP cannot reach a global NE in team games while PSRO is hard to scale. — [GFXP, JMLR 26](http://jmlr.org/papers/volume26/24-1503/24-1503.pdf)

**AlphaStar league [older, 2019]**
- Agent types:
  - Main agents: 35% self-play, 50% PFSP against all past players, 15% against forgotten past selves and past exploiters. Never reset.
  - Main exploiters: play only the current main agents. They join the league and reset when they beat all three mains >70% of the time, or after 4·10^9 steps.
  - League exploiters: PFSP against the whole league, reset with 25% probability.
- Scale: 3 main agents + 3 main exploiters + 6 league exploiters, each trained on 32 TPUs for 44 days. About 900 distinct players were created. — [lejlot.com summary of Vinyals et al.](https://lejlot.com/research/alphastar/); [Nature paper](https://www.nature.com/articles/s41586-019-1724-z)
- Details: PFSP weights f(x)=(1−x)^2 (hard) or min(0.5, 1−x) for exploiters; main agents are checkpointed every 2·10^9 steps. Each agent ran 16,000 concurrent SC2 instances, and each learner processed about 50,000 steps/s with batch 512 trajectories. Evaluation used 6,000 extra CPU game instances to keep a payoff matrix up to date. — [Choi, "AlphaStar: Considerations…" (Waterloo thesis)](https://hdl.handle.net/10012/16552)
- Non-transitivity was concentrated in exploiters: the payoff matrix had about 3,000,000 rock-paper-scissors cycles (≥70% win-rate edges) involving an exploiter, against only about 200 among main agents alone. The main agents behaved transitively. — [Nature, Extended Data Fig. 8](https://www.nature.com/articles/s41586-019-1724-z)
- DeepMind identifies "forgetting" (chasing its tail in cycles) as the most salient self-play failure. — [DeepMind blog](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)

**OpenAI Five [older, 2019]**
- 80% of games against the latest parameters and 20% against past versions. Past opponents are sampled by softmax over a quality score q_i. A new checkpoint is added every 10 iterations, initialized to max q, and q_i is decreased whenever the current agent beats that opponent. — [Berner et al., arXiv 1912.06680](https://arxiv.org/html/1912.06680v1)
- Model: about 159M parameters, mostly a single 4096-unit LSTM. Batch 1–3M timesteps (peak 2,949,120). 180 days of training over 10 months, using 770±50 PFlops/s·days. — [arXiv 1912.06680](https://arxiv.org/html/1912.06680v1)
- "Surgery" (Net2Net-style function-preserving transforms) let them change the observation and action spaces and the architecture about 20 times without restarting. The from-scratch "Rerun" used about 20% of the compute (150 PF-days, 2 months) and reached a 98% win rate against the final OpenAI Five, which shows surgery leaves some performance on the table. — [arXiv 1912.06680](https://arxiv.org/html/1912.06680v1)

**DeepMind Capture-the-Flag / FTW [older, 2019]**
- A population of 30 agents was trained concurrently. Matchmaking was Elo-based: co-players were sampled from a Gaussian over P(win) centred on 0.5 with σ=1/6.
- PBT evolved both hyperparameters and a learned internal reward: a lookup table over 13 game events, optimised for win probability. Agents below 70% estimated win probability copied a better agent and then perturbed its settings by ±20%.
- Each agent trained for 2B steps (about 450K games).
- Pure win/loss reward "result[ed] in no learning", which is why the learned dense internal reward was needed. — [Jaderberg et al., Science 2019](https://www.science.org/doi/10.1126/science.aau6249)

**GT Sophy [older 2022; product updates 2023–2025]**
- Opponents came from "a mixed population of opponents, including agents curated from previous experiments and the game's (relatively slower) built-in AI".
- Traffic training used 21 PS4 rollout workers for 7–12 days.
- The reward combined progress, off-course, wall, tyre-slip, passing, any-collision, rear-end, and unsporting-collision terms. "Merely increasing the any-collision penalty resulted in very timid agent behaviour." — [Wurman et al. (author PDF)](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf)
- GT Sophy 2.0 shipped permanently in GT7 in Nov 2023 (340+ cars, 9 tracks). 2.1 (Mar 2025) added Custom Race on 19 tracks and 500+ cars, and Sony AI says it was trained for "sportsmanship, finesse, and temperament". A 2026 retrospective mentions "multi-table experience replay", which partitions the buffer per skill or scenario to keep data proportions stable. — [Sony AI 2.1 announcement](https://ai.sony/archive/sony-ai-expands-capabilities-of-breakthrough-ai-agent-gran-turismo-sophy-offering-players-a-more-flexible-and-personalized-experience); [Sony AI 5-year retrospective (Jul 2026)](https://ai.sony/archive/gran-turismo-sophy-five-years-on-from-nature-cover-to-open-frontier)

**Many-agent / FFA-specific precedents (recent)**
- GIGAFLOW (Apple, ICML 2025) is pure self-play. All vehicles, cyclists and pedestrians in a world, up to 150 per world, share one policy. Behaviour is diversified by conditioning the policy on randomized reward weights, which yields cautious drivers, light-runners and a "rare few willing to drive against traffic".
  - Training: 1 trillion transitions in under 10 days on one 8×A100 node (1,900 GPU-hours), about 1.2M steps/s, 38,400 parallel worlds.
  - Policy: Deep Sets, about 3M actor + 3M critic parameters. — [arXiv 2502.03349](https://arxiv.org/html/2502.03349); [PMLR v267](https://proceedings.mlr.press/v267/cusumano-towner25a.html)
- Neural MMO competitions (FFA with 16 teams) found that FFA "can create a vast space of cyclic, non-transitive strategies… because of the combinatorial complexity and the dynamic relationships among agents". Policies that ranked high against fixed bots (PvE) often failed in FFA PvP, i.e. they overfit to the training opponents. — [NMMO IJCAI-2022 competition report](https://neuralmmo.github.io/_build/html/_downloads/60251e0735089ee06e22d94ae80e1e58/2022_ijcai_competition_report.pdf)
- PufferLib trained Neural MMO 3 with about 50,000 agents across 48 worlds: ">12,000 years" of play in 80 h on one 6×RTX 4090 + 32-core EPYC "tinybox". The effective batch was >3M and the minibatch >180k. The author's opinion is that this task is "harder than Emergent Tool Use but much easier than DoTA". — [PufferLib petabyte blog](https://puffer.ai/blog/petabyte/)
- Pommerman FFA/team (2024) used a curriculum followed by population self-play with 8 agents: 3 frozen rule-based agents were kept "to prevent from forgetting learned skills", agents below 45% win rate were replaced, and matchmaking was a softmax over Elo-expected win rate. — [Huynh et al., arXiv 2407.00662](https://arxiv.org/abs/2407.00662)
- M2RL (IJCAI 2024) trained 16-player Neural MMO bots with SP and FSP on 2 machines (4×2080Ti, 2×48-core CPUs each) and won the silver tier. — [M2RL, IJCAI 2024](https://ijcai.org/proceedings/2024/1046.pdf)

### Inferences
- For BUMP, the most defensible "edge-of-possible but proven" recipe combines GIGAFLOW-style shared-policy many-agent PPO self-play, an AlphaStar-lite league for opponent diversity, and optionally FTW-style PBT. PBT maps naturally onto the existing 4 "tribes": evolve the reward weights and hyperparameters of 4–8 PPO learners. Full PSRO is a poor fit: its meta-game grows with 12 seats, and the literature shows it scaling poorly beyond 2 players or teams.
- AlphaStar's data suggests main agents stay roughly transitive while exploiters carry the cycles. So a small number of exploiters (1–2) that target the main BUMP agent, plus the frozen neuroevolved archive, should be enough at hobby scale. A full 12-agent league is unnecessary.
- GIGAFLOW's reward-weight conditioning is directly transferable. Feeding a randomized "personality" vector (aggression, risk tolerance, item eagerness) to one network yields visibly different car styles from one training run. Those styles can be dialled at play time in the browser, which is good for watchability.

### Gaps
- I found no published large-scale RL result for a 12-player physics FFA brawler specifically. The closest are Neural MMO (16 teams), GIGAFLOW (mixed-motive traffic, not zero-sum), and Pommerman (4-player FFA).
- I did not verify any 2026 landmark FFA self-play system; searches surfaced mostly PSRO-efficiency papers.
- I did not re-fetch the full MAPPO and IPPO papers. Only abstract-level claims are used.

---

## 2. How are opponents mixed in, and how would an existing archive of neuroevolved champions be used?

### Takeaway
Every flagship system keeps old or frozen policies in the opponent mix:
- OpenAI Five: 20% past versions.
- AlphaStar: 65% non-self opponents.
- GT Sophy: curated past agents plus the built-in AI.
- Pommerman: frozen rule-based bots kept so skills aren't forgotten.

The BUMP archive can serve three roles:
- **League seed:** frozen champions as PFSP opponents and anti-forgetting anchors.
- **Teacher:** kickstarting or distillation, so the new network skips the "learn to drive" phase.
- **Fixed benchmark:** TrueSkill and Nash-averaging leaderboards.

### Cited Findings
- OpenAI Five: 80% latest / 20% past, with quality-score softmax sampling (details in Q1). — [arXiv 1912.06680](https://arxiv.org/html/1912.06680v1)
- AlphaStar main agents: 35% SP / 50% PFSP over all past players / 15% forgotten selves and exploiters. Exploiters reset periodically to the supervised initial policy. — [Choi thesis](https://hdl.handle.net/10012/16552)
- GT Sophy: "a mixed population of opponents, including agents curated from previous experiments and the game's (relatively slower) built-in AI". Figure 2e shows this mix mattered. — [Wurman et al.](https://sam.barrettnexus.com/publications/papers/nature22.pdf)
- Bansal et al. [older, 2018] found that training against the latest opponent led to runaway imbalance, while sampling random old versions was more stable and more robust.
  - In Sumo, uniform sampling over the whole history (δ=0) gave the highest win rate for Ant, and δ=0.5 was best for Humanoid. Weak early opponents are useful only if they are still "a good opponent".
  - A dense "exploration reward" was annealed to zero over the first 10–15% of training, after which agents optimized the sparse competition reward. — [Bansal et al., arXiv 1710.03748](https://arxiv.org/html/1710.03748)
- Sample Factory's VizDoom Duel (8-agent PBT self-play) beat an agent trained only against scripted bots 78 wins / 3 losses / 19 ties. The bot-trained agent "ultimately overfitted to a single opponent type". — [Petrenko et al., ICML 2020](https://proceedings.mlr.press/v119/petrenko20a/petrenko20a.pdf)
- Kickstarting [older, 2018] adds a decaying cross-entropy term toward a teacher policy, computed on the student's own trajectories, and the teacher may have a different, smaller architecture.
  - A large student reached the small teacher's 10B-frame performance in about 1B frames.
  - It was 6.92× faster to reach score 30.
  - It ended 43.4% above the teacher once the distillation weight decayed to about 0 after 2B steps.
  — [Schmitt et al., arXiv 1803.03835](https://arxiv.org/pdf/1803.03835)
- Ripple (RLGym Rocket League bot, 2025) first imitates humans, then runs PPO self-play "against itself and its prior versions". It keeps a decaying KL penalty to the imitation policy ("as was also done for AlphaStar and VPT"). TrueSkill is used both to measure skill and "for matching the latest version with previous iterations during training". — [Ripple W&B report](https://forge.coreweave.com/wandb/rolv-arild/ripple/reports/Ripple--VmlldzozNDE5NzE4)
- Evaluation tools:
  - TrueSkill "can deal with any number of competing entities" and models a match outcome as a full ranking of k teams/players, which fits FFA placements directly. — [Herbrich, Minka, Graepel, NeurIPS 2006](https://proceedings.neurips.cc/paper_files/paper/2006/file/f44ee263952e65b3610b8ba51229d1f9-Paper.pdf)
  - The NMMO PvP track used TrueSkill over about 1,000 16-way FFA matches per submission, because "mean achievement score is not a good evaluation metric due to the variability of opponents". — [NMMO competition report](https://neuralmmo.github.io/_build/html/_downloads/60251e0735089ee06e22d94ae80e1e58/2022_ijcai_competition_report.pdf)
  - TrueSkill 2 adds per-player stats (e.g. kills) and raised Halo 5 outcome-prediction accuracy from 52% to 68%. — [TrueSkill 2 (Microsoft Research)](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/03/trueskill2.pdf)
  - α-Rank scales "beyond dyadic" interactions, runs in polynomial time, and exposes cycles through sink components. — [Omidshafiei et al., Sci. Rep. 2019](https://www.nature.com/articles/s41598-019-45619-9)
  - Nash averaging (maxent Nash) is invariant to redundant near-duplicate agents, whereas Elo and uniform averaging are not. — [Balduzzi et al., NeurIPS 2018](https://proceedings.neurips.cc/paper_files/paper/2018/file/cdf1035c34ec380218a8cc9a43d438f9-Paper.pdf)

### Inferences
- **Concrete BUMP mixing scheme.** This synthesizes the above; it is not a published recipe. In each 12-car match, the learner controls k seats (e.g. 4–6) through the shared policy. The remaining seats are filled roughly as follows:
  - About 50% by the latest learner (mirror self-play).
  - About 30% by PFSP over saved RL checkpoints, with f=(1−x)^2 where x = the learner's rate of beating them in shared matches.
  - About 20% by frozen neuroevolved champions sampled across all 4 tribes and eras.

  Mixing seats within the same match matters in FFA. It stops the learner from learning to exploit, or collude with, only its own mirror image (see Q5).
- **Use the champions as an anchor, then a gate.** Keep a fixed "champion gauntlet": the best one or two per tribe plus some older generations. A new RL checkpoint counts as an improvement only if its TrueSkill against that fixed pool rises. This mirrors the AlphaStar and Pommerman "don't forget the scripted/old opponents" lesson and gives the owner an apples-to-apples comparison with 21,000 generations of evolution.
- **Kickstart rather than start from scratch.** Distill the best neuroevolved MLPs into the new (bigger, entity-based) network with a decaying KL or cross-entropy term, as in Kickstarting, AlphaStar and Ripple. The new agent starts at champion level and can surpass it; Kickstarting reports +43% over the teacher on DMLab-30. An alternative is to warm-start with pure distillation and then run the KL-regularised RL. The architecture change is no obstacle: Kickstarting explicitly allows a different student architecture.
- **Exploiters as a diagnostic product.** A small "main exploiter" PPO agent trained only against the current main agent shows quickly whether the main agent has a cheap counter-strategy, such as always hiding behind one obstacle type. It also produces surprising, watchable degenerate strategies.
- **Evaluation stack.**
  - TrueSkill with full 12-way placement as the outcome, for the leaderboard across RL checkpoints and neuroevolved champions.
  - A pairwise "finished-ahead-of" matrix fed to Nash averaging or α-Rank, to detect non-transitive cycles. The archive likely contains many near-duplicates, and maxent-Nash is robust to them.

### Gaps
- I found no published case of seeding an RL league specifically with neuroevolved policies. The closest precedents are scripted or built-in AI opponents (GT Sophy, Pommerman, Sample Factory) and supervised initial policies (AlphaStar, Ripple).
- I found no source that empirically compares TrueSkill and OpenSkill (Weng–Lin) for AI-agent FFA evaluation. The FFA rating-evaluation paper [Dehpanah et al. 2020](https://arxiv.org/abs/2008.06787) exists but was not read in detail.

---

## 3. Entity-based / attention policies vs fixed-size MLPs: benefits for a 12-car game and resulting network sizes

### Takeaway
Every major many-entity system uses a permutation-invariant set encoder: shared per-entity embeddings followed by attention or pooling, usually plus an LSTM. Examples are hide-and-seek, GIGAFLOW (Deep Sets), AlphaStar (transformer over units) and Neural MMO. The networks are modest: 1.6M parameters for hide-and-seek, 3M+3M for GIGAFLOW and 3.4M for PufferLib's NMMO 3. That is still small enough for single-core browser inference. For BUMP, an entity encoder over all 11 opponents (instead of the nearest 4), plus a learned recurrent memory (instead of 4 hand-wired memory floats), is the natural upgrade.

### Cited Findings
- Hide-and-seek [older, 2019] policy:
  - Each entity is concatenated with self features and embedded by a dense layer, with weights shared per entity type.
  - A residual self-attention block follows, then masked average pooling. Unobserved entities are masked out.
  - Then a dense layer, an LSTM, and separate action heads.
  - Sizes: embedding 128, MLP 256, LSTM 256, attention 4 heads × 32. Total model is 1.6M parameters.
  - Lidar is processed by a circular 1D convolution. LayerNorm on hidden layers gave "faster training and better transfer".
  - The architecture is "permutation invariant and generalizes to varying number of entities". — [Baker et al., arXiv 1909.07528](https://arxiv.org/html/1909.07528)
- GIGAFLOW (2025): "The policy resembles a Deep Sets architecture… invariant to permutation w.r.t. each observation type… compact at six million parameters" (3M actor + 3M critic).
  - A single shared network means "only a single (batched) forward pass per simulation step to calculate actions for all agents".
  - Inference reached 7.4M decisions/s on 8×A100. — [arXiv 2502.03349](https://arxiv.org/html/2502.03349)
- PufferLib NMMO 3 (2025): 2 convolutions plus a 512-dim LSTM, 3.4M parameters, "small enough for us to run on a single CPU core in your browser with a horribly unoptimized C-port of the PyTorch model". — [PufferLib petabyte blog](https://puffer.ai/blog/petabyte/)
- PufferLib ships a roughly 500-line `puffernet.h` that loads PyTorch models so trained agents can run in the browser. — [PufferLib 2.0 blog](https://puffer.ai/blog/2.0/)
- PufferLib notes that entity embedding is a common operation it has no custom kernels for yet. Throughput depends on "thousands of parallel environments and large minibatch sizes". — [Ultra guide](https://puffer.ai/blog/ultra-guide/)
- OpenAI Five [older] used a 159M-parameter, 4096-unit LSTM, which is far above hobby needs. — [arXiv 1912.06680](https://arxiv.org/html/1912.06680v1)
- GT Sophy [older] used plain 4×2048 MLPs, plus 0.1 dropout on the policy "to achieve robust control". — [Wurman et al.](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf)
- The Lucy-SKG and Nexto comparison (Rocket League) found the larger Nexto architecture learned more slowly than Necto at a fixed 1B-step budget. Bigger is not automatically better at hobby budgets. — [Moschopoulos et al., arXiv 2305.15801](https://arxiv.org/abs/2305.15801)
- WebAssembly float arithmetic is deterministic across platforms except for NaN bit patterns, and relaxed-SIMD instructions (e.g. FMA, approximate reciprocal) are explicitly non-deterministic. WebAssembly 3.0 defines a "deterministic profile". — [WebAssembly design: Nondeterminism.md](https://github.com/WebAssembly/design/blob/main/Nondeterminism.md); [WebAssembly 3.0 numerics spec](https://webassembly.github.io/spec/core/exec/numerics.html); [WebAssembly/design#1385](https://github.com/WebAssembly/design/issues/1385)

### Inferences
- **Benefits for BUMP:**
  - The current observation truncates to the 4 nearest visible enemies. An entity encoder could take all 11 cars (masked when not visible), so the agent can reason about third parties, which is central to FFA "let two others fight" play.
  - Its output doesn't depend on the order of nearest-k sorting.
  - It could also take variable numbers of pucks, pickups, wall openings and obstacles as tokens instead of only the nearest pickup and opening.
  - Replacing the 4 memory floats with a GRU/LSTM (128–256 units) adds learned memory of who hit whom and who has used their blast. Hide-and-seek, OpenAI Five and NMMO all use an LSTM.
- **Plausible BUMP network size** (my estimate, not sourced):
  - Per-entity MLP to 64–128 dims.
  - 1–2 self-attention layers (4 heads × 16–32), plus pooling.
  - GRU with 128–256 units.
  - Heads: Gaussian or discretized throttle and steer; Bernoulli or categorical turbo, item and blast.

  That is about 100k–500k parameters, roughly 0.2–1M MACs per decision. Even 12 cars × 60 Hz × 1M MACs ≈ 0.7 GMAC/s in the browser, well within single-core WASM. Only the actor ships; a centralized critic (MAPPO-style, seeing all 12 cars' true state) can be as large as wanted, because it never leaves the trainer.
- **Bit-exact replays.** Write the policy forward pass in the Rust sim crate itself, in plain f32 with a fixed summation order, no relaxed SIMD, no reliance on host `exp`/`tanh` (implement them in software or use ReLU/hard-tanh), and deterministic sampling from the sim's RNG. That should keep native and WASM bit-identical, given the spec's determinism guarantee. ONNX Runtime Web or WebGPU inference would not guarantee this. Torch-trained weights must be re-checked: compare the Rust forward pass against PyTorch within tolerance, but record replays using the Rust output only.
- An attention model raises training cost per sample relative to a 97-input MLP, perhaps by 10–50×. On a GPU that is irrelevant at these sizes. On CPU-only it may become the bottleneck (see Q4).

### Gaps
- I found no ablation that quantifies the gain from entity attention over a fixed-k MLP in a vehicle-combat game. The evidence is architectural consensus plus the hide-and-seek and GIGAFLOW claims about generalization and invariance.
- I did not find AlphaStar's exact parameter count in the sources read this session.

---

## 4. Sample efficiency and compute: steps needed, library throughput, CPU vs GPU

### Takeaway
Published competitive multi-agent self-play results span about 1B to 10^12 agent-steps:

| System | Steps |
|---|---|
| Rocket League hobby bots | ~1–2B |
| Sample Factory Duel | 2.5B per agent × 8 |
| FTW | 2B per agent × 30 |
| Hide-and-seek, ramp defense | 31.7B frames |
| AlphaStar | ~10^11 per agent (my estimate from the 50k steps/s × 44 days figures) |
| GIGAFLOW | 10^12 |

Modern libraries (PufferLib 3.0) train at 1–4M SPS on one GPU. The BUMP sim at 2,700 matches/s will outrun any learner, so the learner, not the sim, sets the pace. A single consumer or cloud GPU makes 10–50B-step experiments a matter of hours to a day. CPU-only PPO is feasible for small MLPs (SB3 recommends CPU for non-CNN PPO), but would likely be around 10× slower; that is my estimate.

### Cited Findings
**Step counts**
- Hide-and-seek [older]:
  - Shelter building at about 25M episodes, ramp use about 75M episodes later, ramp defense about 10M later, box-surfing at 380M total episodes.
  - Reaching stage 4 took 132.3M episodes (31.7B frames) in 34 h with batch 64k chunks (640k transitions).
  - Batch 128k reached it in 19.8 h, batch 32k in 98.8 h, and batches of 8k–16k "never converged". — [arXiv 1909.07528](https://arxiv.org/pdf/1909.07528)
- FTW [older]: 2B steps per agent (about 450K games) × 30 agents. — [Science 2019](https://www.science.org/doi/10.1126/science.aau6249)
- Sample Factory [older, 2020]: 8-agent PBT Duel, 2.5B frames per agent on a single 36-core, 4-GPU server (about 18 simulated years in total). — [Petrenko et al.](https://proceedings.mlr.press/v119/petrenko20a/petrenko20a.pdf)
- AlphaStar [older]: each learner processed about 50,000 steps/s over 44 days. — [Choi thesis](https://hdl.handle.net/10012/16552)
- OpenAI Five [older]: 770±50 PFlops/s·days and 180 days of training. — [arXiv 1912.06680](https://arxiv.org/html/1912.06680v1)
- GIGAFLOW (2025): 10^12 transitions in under 10 days on 8×A100 (1,900 GPU-hours), about 1.2M steps/s. — [arXiv 2502.03349](https://arxiv.org/html/2502.03349)
- Rocket League hobby scale:
  - Lucy-SKG and Necto were compared at 1B steps; with better shaping and auxiliary tasks, Lucy-SKG learned about 5× faster than Necto.
  - Hardware: i9-12900K + 2×RTX 3090, 10–20 game instances, SB3 PPO.
  - Nexto reached about Grand Champion 1 (top 0.12% / 0.95% / 0.46% in 1s/2s/3s). — [Lucy-SKG arXiv 2305.15801](https://arxiv.org/abs/2305.15801); [Necto/Nexto GitHub](https://github.com/Rolv-Arild/Necto)
  - RLGym's official training tutorial sets `timestep_limit=1_000_000_000`. — [RLGym docs](https://rlgym.org/Rocket%20League/training_an_agent/)

**Throughput of libraries**
- PufferLib 2.0: native C environments ">1M steps/second (sps) on a single CPU core", and training at "300k–1.2M sps on a single GPU". — [PufferLib 2.0 blog](https://puffer.ai/blog/2.0/)
- PufferLib 3.0: "up to 4M steps/second on a single RTX 5090", and "Our models train at 3–5 million steps/second in PyTorch eager mode". — [PufferLib 3.0 blog](https://puffer.ai/blog/3.0/); [Ultra guide](https://puffer.ai/blog/ultra-guide/)
- PufferLib NMMO 3: >12,000 simulated years in 80 h on 6×RTX 4090 + 32-core EPYC. "We're still training at <5% of the speed of data generation", and NMMO 3 outputs ">1M observations per second per cpu core". — [Petabyte blog](https://puffer.ai/blog/petabyte/)
- Sample Factory [older, 2020]: up to about 130,000 env frames/s on one node with one GPU, and 146–154k FPS for 4–12-agent PBT on a 36-core, 4-GPU box. — [Petrenko et al.](https://proceedings.mlr.press/v119/petrenko20a/petrenko20a.pdf); [Supplementary](http://proceedings.mlr.press/v119/petrenko20a/petrenko20a-supp.pdf)
- EnvPool (Atari, env stepping only): 200,428 FPS on a 32-core workstation (async) and 1,069,922 FPS on a 256-core DGX-A100. — [EnvPool GitHub](https://github.com/sail-sg/envpool)
- Stable-Baselines3: "PPO is meant to be run primarily on the CPU, especially when you are not using a CNN". Since Oct 2024 it warns users who run PPO or A2C on GPU without a CNN. — [SB3 PPO docs](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html); [SB3 commit 56c153f](https://github.com/DLR-RM/stable-baselines3/commit/56c153f048f1035f239b77d1569b240ace83c130)
- OpenAI Five and hide-and-seek both report strong benefits from very large batches. PufferLib NMMO used a >3M effective batch and a >180k minibatch. — [Petabyte blog](https://puffer.ai/blog/petabyte/); [arXiv 1909.07528](https://arxiv.org/pdf/1909.07528)

### Inferences
- **The sim is not the bottleneck.** At 2,700 full matches/s with 12 cars, even a 300-decision match (e.g. 20 s at 15 Hz) supplies 2,700 × 12 × 300 ≈ 9.7M agent-steps/s. That is above PufferLib 3.0's best single-GPU learner rate. Longer matches only widen the gap. The Rust sim needs:
  - a batched, vectorized step API (PufferLib-style shared-memory observation buffers via PyO3 or a C ABI);
  - "seat assignment", so some cars are driven by the learner batch and others by frozen opponents (neuroevolved MLPs can run inside Rust, which keeps them cheap).
- **Learner FLOPs.** These are my estimates, not sourced:
  - 256×256 MLP: about 0.1M MACs per forward. With about 4 PPO epochs and a backward pass costing about 2× forward, that is about 1–2 MFLOP per sample, so 1M SPS needs about 1–2 TFLOP/s.
  - 32-core AVX2/AVX-512 CPU running PyTorch on small matrices: plausibly sustains 0.3–1 TFLOP/s, i.e. about 150k–500k SPS for an MLP and maybe 20k–100k SPS for a ~300k-parameter attention+GRU model.
  - One modern GPU (L4/4090/5090 class): PufferLib's measured 1–4M SPS.
- **Wall-clock for BUMP experiments** (my estimates):

| Budget | GPU learner at ~1–2M SPS | CPU-only at ~150–300k SPS (MLP) |
|---|---|---|
| Kickstarted fine-tune, ~1–5B agent-steps | ~15 min–1.5 h | ~1–9 h |
| From-scratch run to strong play, ~10–30B | ~1.5–8 h | ~9–55 h |
| Hide-and-seek-scale autocurriculum, ~50–100B | ~7–28 h | ~2–8 days |
| League (main + 2 exploiters + PBT ×4) | ~3–8× the above, GPU-days | Impractical; needs a GPU |

- **Conclusion on GPU need.** A GPU is not strictly needed for an MLP-sized policy: SB3 says CPU, and the 32-core VM is well suited to it. It becomes close to necessary for the attention+GRU policy, for large batches (hide-and-seek found batches under 32k chunks failed to converge), and for running several league members at once. One mid-range GPU (24 GB is plenty) attached to the existing 32-core box is the natural hobby configuration, matching PufferLib's NMMO setup at 1/6 the GPUs.
- Episode counting differs by paper (per-env frames vs per-agent steps). With 12 agents per BUMP match, each env tick yields 12 agent-samples, so BUMP accumulates per-agent experience 12× faster per simulated second than single-agent counts suggest.

### Gaps
- I found no published CPU-only PPO throughput benchmark on a 32-core machine with a fast native multi-agent environment. The CPU SPS numbers above are FLOP-based estimates.
- I did not verify RLlib's or TorchRL's current (2025–2026) throughput numbers. Their docs were not fetched.
- I did not check cloud GPU prices for adding an accelerator to the GCP Spot VM.
- PufferLib 3.0's blog date and exact algorithmic changes beyond "GAE+V-trace" and Protein were not fully extracted.

---

## 5. Known failure modes in FFA self-play and remedies

### Takeaway
Beyond the usual self-play pathologies (cycling and forgetting, non-transitivity, overfitting to own style), FFA adds problems that two-player theory does not cover:
- No Nash guarantee or equilibrium selection.
- Correlated "collusion" among copies of the same policy.
- Kingmaking and alliance dilemmas.
- No strategy that is unexploitable against arbitrary opponents.

The empirical remedies are diverse opponents mixed within each match, zero-sum or placement-based rewards, environment randomization, exploiters, robust FFA ratings (TrueSkill), and careful reward shaping. GT Sophy showed that naive collision penalties produce timid agents.

### Cited Findings
**Cycling, forgetting and non-transitivity**
- Vanilla self-play cycles in non-transitive games and is non-stationary. — [Self-play survey](https://arxiv.org/html/2408.01072)
- AlphaStar named "forgetting" its most salient problem, and its payoff matrix had about 3M RPS cycles involving exploiters. — [DeepMind blog](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/); [Nature](https://www.nature.com/articles/s41586-019-1724-z)
- OpenAI Five sampled 20% past opponents specifically "to avoid strategy collapse in which the agent forgets how to play against a wide variety of opponents". — [arXiv 1912.06680](https://arxiv.org/html/1912.06680v1)

**Theory beyond two players**
- Self-play reaching Nash guarantees good play against any opponent only in two-player constant-sum games. In multiplayer general-sum games, no-regret self-play converges to a mediated or correlated equilibrium. Correlation arises "through the shared history of actions of learning agents", and when played against new agents "may not be an equilibrium". Guarantees can be recovered only for approximately constant-sum polymatrix games. — [MacQueen & Wright, arXiv 2310.11518](https://arxiv.org/html/2310.11518v2)
- Pluribus (6-player poker) [older, 2019]: finding a Nash equilibrium in ≥3-player zero-sum games is hard, and independently chosen equilibrium strategies may not form an equilibrium (the Lemonade Stand game). Its algorithms had no convergence guarantee outside 2-player zero-sum, but self-play still produced superhuman play. — [Brown & Sandholm, Science 2019](https://www.science.org/cms/asset/910714a7-ee2a-486e-9970-42fb893b08d9/pap.pdf)
- "Securing Equal Share" (2024): in multiplayer symmetric zero-sum games, every self-play variant tested failed to secure an equal share in the worst case. With multiple equilibria, self-play may converge to the "wrong" one for the actual opponent pool, and "opponent modeling is necessary". — [arXiv 2406.04201](https://arxiv.org/html/2406.04201)
- Alliance dilemmas [older, 2020]: in many-player zero-sum games, alliance formation is a social dilemma, and naive gradient-based MARL fails to form even beneficial alliances, converging to worse fixed points. — [Hughes et al., arXiv 2003.00799](https://arxiv.org/abs/2003.00799)
- GFXP (JMLR 2025): a counter-example where self-play fails to converge to a global NE with high probability in team games. — [JMLR 26](http://jmlr.org/papers/volume26/24-1503/24-1503.pdf)

**Overfitting, reward hacking and diversity**
- NMMO FFA: policies strong in PvE failed in FFA PvP, which indicates overfitting to training opponents. — [NMMO report](https://neuralmmo.github.io/_build/html/_downloads/60251e0735089ee06e22d94ae80e1e58/2022_ijcai_competition_report.pdf)
- Sample Factory: bot-trained agents "overfitted to a single opponent type". — [Petrenko et al.](https://proceedings.mlr.press/v119/petrenko20a/petrenko20a.pdf)
- GT Sophy: raising the collision penalty made the agent "very timid". They added targeted penalties for rear-ending and unsporting collisions, and the passing bonus was made symmetric so "there were no positive-cycle reward loops to exploit". — [Wurman et al.](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf)
- FTW: a pure win/loss reward gave no learning, so a PBT-learned dense event reward was needed. — [Science 2019](https://www.science.org/doi/10.1126/science.aau6249)
- Bansal: if the dense exploration reward is not annealed away, the complex emergent competitive behaviours are degraded. — [arXiv 1710.03748](https://arxiv.org/html/1710.03748)
- Hide-and-seek: with reduced environment randomization, fewer stages emerged and "less sophisticated strategies" appeared. Small design details, such as per-agent versus team locking, could "drastically increase the sample complexity". — [arXiv 1909.07528](https://arxiv.org/html/1909.07528)
- GIGAFLOW: randomized per-agent reward weights, which the policy can observe only for itself, force robustness to "unpredictable behaviors of other drivers". — [arXiv 2502.03349](https://arxiv.org/html/2502.03349)

### Inferences (BUMP-specific failure modes and remedies)
- **Mirror collusion / pacifism.** If all 12 cars run the same policy and the reward includes survival time or a non-zero-sum term, PPO can find "nobody rams anyone" basins, since everyone does better than in a brawl. These are the correlated, mediated-equilibrium effects the theory predicts.
  - Make the per-match reward zero-sum across the 12 cars: placement-based, or own score minus the mean of the others.
  - Seat neuroevolved champions and past checkpoints in every match, so the policy cannot rely on its opponents mirroring it.
  - The shrinking arena already limits passive play. Track a "pacifism" metric (damage dealt per minute) as a tripwire.
- **Kingmaking / third-partying.** In FFA it pays to let others fight and then finish the weakened survivor. That is legitimate and fun to watch. But if the reward is "kills", agents may farm low-HP cars instead of winning; if it is "damage dealt", they may farm damage on cars that are already doomed. Placement or win reward, plus a small annealed shaping term (Bansal-style, for the first 10–20% of training), is the standard compromise.
- **Reward hacking from shaping.** Example: rewarding speed or "front contact" could teach circling into weak hits. Mirror GT Sophy and make shaping terms symmetric and zero-sum (damage dealt minus damage taken), log the true outcome metric separately (PufferLib's advice), and periodically watch replays. BUMP's deterministic replays make this cheap.
- **Cycling.** Use PFSP over a checkpoint archive and keep the neuroevolved gauntlet. Add a main exploiter to surface counter-strategies, and report Nash-averaged and α-Rank results, not just Elo or TrueSkill.
- **Opponent-count overfitting.** The game has 12 cars, but late-game states have 2–3. Randomize the starting car count (e.g. 4–12) and the arena layout, as hide-and-seek and GIGAFLOW randomize. The entity encoder handles a variable count natively.
- **Exploitability is inevitable** (equal-share result). Pick the champion by robust FFA rating against a diverse pool, not by a self-play score.

### Gaps
- I found no empirical paper measuring collusion between identical self-play copies in a physics FFA game. The risk is inferred from theory (polymatrix, alliance-dilemma and equal-share papers) and general RL experience.
- I found no FFA-specific counterpart to PFSP, i.e. one that defines "P(beat)" over 12-way placements. It has to be adapted, for example as pairwise "finished ahead of" rates.

---

## 6. Emergent behaviour results that make this exciting to watch, and what's realistic at hobby scale

### Takeaway
The clearest "wow" results come from simple physics plus competition: hide-and-seek's six-stage tool-use autocurriculum, sumo feints and ring-edge sidesteps, FTW's human-like CTF tactics, and the diverse "personalities" from one conditioned GIGAFLOW policy. Hobby-scale evidence (Rocket League bots at about 1–2B steps reaching Grand Champion; PufferLib NMMO on one tinybox) suggests BUMP can get qualitatively new tactics within days of compute. It is likely to see ramming feints, wall-opening baiting, line-of-sight play and blast timing. There is no guarantee of a hide-and-seek-style multi-stage progression.

### Cited Findings
- Hide-and-seek [older]: "as many as six distinct strategies emerge", even though "there are no direct incentives for agents to interact with objects or to explore". The sequence was shelter building, ramp use, ramp defense and box surfing, with surf defense last.
  - Scale was critical: larger batches cut wall-clock from 98.8 h to 19.8 h to reach stage 4, and small batches never converged.
  - Discovering a new skill doesn't always show in the reward curves. — [arXiv 1909.07528](https://arxiv.org/html/1909.07528)
- Sumo and other competitive environments [older]: agents learned "running, blocking, ducking, tackling, fooling". In Sumo, Humanoids adopted a fighting stance and knocked opponents with their heads. One agent learned to charge, and the other learned "to fool it by stepping out of the opponent's way at the edge of the ring". — [Bansal et al. arXiv 1710.03748](https://arxiv.org/html/1710.03748); [ICLR 2018 poster](https://iclr.cc/virtual/2018/poster/260); [OpenAI blog](https://openai.com/index/competitive-self-play/)
- Sample Factory self-play Duel: "despite a relatively small population size, a diverse set of strategies emerges". This was 8 agents on one 36-core, 4-GPU server. — [Petrenko et al.](https://proceedings.mlr.press/v119/petrenko20a/petrenko20a.pdf)
- GIGAFLOW: one conditioned policy produced a "continuum of driving styles: some drive cautiously, others are likely to run traffic lights, while a rare few are willing to drive against the flow of traffic". — [arXiv 2502.03349](https://arxiv.org/html/2502.03349)
- PufferLib NMMO 3: agents "learned to fight, forage, use tools, and even trade with each other on a live market", and can be watched live in the browser. — [Petabyte blog](https://puffer.ai/blog/petabyte/)
- Rocket League hobby bots: Nexto reached about Grand Champion 1 (top 0.12% in 1v1). Ripple combines imitation learning with self-play and is streamed on Twitch and playable through a plugin. — [Necto GitHub](https://github.com/Rolv-Arild/Necto); [Ripple report](https://forge.coreweave.com/wandb/rolv-arild/ripple/reports/Ripple--VmlldzozNDE5NzE4)
- Multi-drone racing self-play (2025, CRUISE): PPO plus curriculum plus iterative self-play against frozen copies. Opponents were updated when the win rate crossed a threshold. It reached about 2× the mean speed of a game-theoretic planner with 91–100% success for 2–4 drones. A vanilla baseline failed at ≥3 drones on the ring track. — [arXiv 2510.22570](https://arxiv.org/pdf/2510.22570)
- FTW: agents reached human-level CTF with Elo-matched population training and learned internal rewards. — [Science 2019](https://www.science.org/doi/10.1126/science.aau6249); [DeepMind blog](https://deepmind.google/blog/capture-the-flag-the-emergence-of-complex-cooperative-agents/)

### Inferences (what BUMP could realistically produce)
- **Likely within about 5–30B agent-steps, or hours to a day or two with one GPU.** These are hypotheses grounded in the sumo, hide-and-seek and FFA precedents:
  - **Edge baiting:** sidestepping a charging car near wall openings so it falls out (a direct sumo analog).
  - **Third-partying:** waiting at range until two cars collide, then ramming the loser.
  - **Line-of-sight play:** hiding behind obstacles against side-shot stun pucks.
  - **Shield timing** against incoming rams.
  - **Stun-then-ram combos:** puck, then a front hit.
  - **Hoarding the blast** for the shrunken end-game or multi-car clusters.
  - **Positional play** relative to the shrinking boundary.

  An LSTM/GRU memory makes grudges and opponent modelling possible, e.g. tracking who has already spent their blast.
- **Less likely without much more compute or design work:** a clean, multi-stage autocurriculum. Hide-and-seek needed environment manipulation (movable boxes and ramps) and 30–100B+ frames. BUMP's obstacles appear static, so the "tool use" axis is mostly items, blast, shield and puck. Adding movable or pushable obstacles would be the design lever if the owner wants hide-and-seek-style emergence.
- **The watchability levers are cheap.**
  1. GIGAFLOW-style personality conditioning: one network, many styles, selectable live in the browser.
  2. Keep the league's checkpoint history and the neuroevolved archive playable, so viewers can watch "generation 21,000 evolved champion vs PPO main agent vs exploiter".
  3. Show a TrueSkill and Nash-average leaderboard and a timeline of when new tactics first appear. Bit-exact replays make "first appearance" clips trivially reproducible.
- **Realistic quantitative goal.** Measure success by FFA TrueSkill and win share against the frozen neuroevolved gauntlet. A kickstarted PPO main agent that wins clearly more than its 1/12 share in mixed lobbies with champions is a sound first milestone. Rocket League and Sample Factory show self-play agents decisively beating fixed or bot-trained baselines: 78–3–19 in Duel, and 300-to-4 goals for Lucy-SKG over Nexto at an equal 1B-step budget. These are analogies, not predictions for BUMP.

### Gaps
- I found no hobby-scale reproduction of hide-and-seek's full autocurriculum with step counts on consumer hardware.
- No source gives the expected step count for any specific emergent tactic in a vehicle-combat FFA. The timing estimates above are extrapolations.
- I did not find quantitative results on how evolved and RL agents compare in head-to-head play in the same game, which would be the most directly relevant evidence for whether RL will beat the 21,000-generation champions.
