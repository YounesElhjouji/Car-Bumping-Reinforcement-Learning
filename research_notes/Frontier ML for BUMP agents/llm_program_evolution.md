# LLM-Driven Program Evolution (Code-as-Policy, LLM-as-Mutation-Operator) as a Next Training Method for BUMP

Research date: 2026-12-22. "Older" = pre-2025 results, marked as such. Prices are as of mid/late December 2026.

## 1. Core systems: FunSearch, AlphaEvolve, ShinkaEvolve, OpenEvolve and newer 2025–2026 systems. How they work, what they achieved, how many samples, what they cost

### Takeaway
They all run the same loop: a program database (islands plus MAP-Elites or another quality-diversity archive) → a prompt built from a parent program plus "inspiration" programs → an LLM proposes a diff or rewrite → an automatic evaluator scores it, often in a cascade → the result goes back into the database. What changed between 2023 and 2026 is the sample count. FunSearch used about 2M programs in 2023; ShinkaEvolve and OpenEvolve used hundreds in 2025, at about $20–60 per run. Late-2026 work warns that much of the reported "evolution beats sampling" margin disappears when methods are compared at equal tokens. The order of priority it gives: a strong model first, a simple greedy loop second, more budget last.

### Cited Findings
**FunSearch (DeepMind, Nature 2023 — older)**
- Finding the full-sized symmetric admissible set I(15,10) "required the generation and analysis of approximately two million programs." Reproducing it would take 15 StarCoder-15B instances on A100s plus 5 CPU servers (32 evaluators each) for two days. That is about $800–$1,400 on Google Cloud and 250–500 kWh. — [FunSearch Supplementary Info (Nature)](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-023-06924-6/MediaObjects/41586_2023_6924_MOESM1_ESM.pdf)
- Hyperparameters: 15 samplers, 4 samples per prompt, temperature 1.0, 140 evaluators (30 s timeout, 2 GB memory), k=2 previous programs per prompt, 10 islands reset every 4 hours. — [FunSearch SI](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-023-06924-6/MediaObjects/41586_2023_6924_MOESM1_ESM.pdf)

**AlphaEvolve (DeepMind, May 2025; white paper June 2025; GA on Google Cloud July 2026)**
- Uses an ensemble of Gemini 2.0 Flash, for throughput and breadth, and Gemini 2.0 Pro, for "occasional, higher-quality suggestions." It evolves whole codebases through diffs rather than single functions. — [AlphaEvolve paper (arXiv 2506.13131)](https://arxiv.org/html/2506.13131); [DeepMind blog](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)
- Prompt features: explicit context, stochastic formatting, rendered evaluation results, and **meta-prompt evolution**, where the LLM suggests instructions that are co-evolved in a separate database. — [arXiv 2506.13131](https://arxiv.org/html/2506.13131)
- Evaluation features: an **evaluation cascade** (cheap tests first; harder stages only for candidates that pass), **LLM-generated feedback** to score hard-to-measure properties such as simplicity, multi-metric optimization (which "often improves results for the single target metric"), and parallel evaluation. Its sample efficiency "makes it feasible to spend on the order of 100 compute-hours to evaluate any new solution." The database combines MAP-Elites with island models. — [arXiv 2506.13131](https://arxiv.org/html/2506.13131)
- Results:
  - A rank-48 algorithm for 4×4 complex matrix multiplication, beating Strassen's 49, a bound that had stood 56 years.
  - Improved state-of-the-art on 14 matrix-multiplication targets.
  - A Borg scheduling heuristic that recovers 0.7% of Google's fleet-wide compute. It was "chosen over a deep reinforcement learning approach because its code solution ... offers clear advantages in interpretability, debuggability, predictability, and ease of deployment." — [arXiv 2506.13131](https://arxiv.org/html/2506.13131); [DeepMind blog](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)
- AlphaEvolve became generally available on Google Cloud on 9 July 2026. The workflow is Define, Measure (scoring function), Optimize, Apply. — [Google Cloud blog, 2026-07-09](https://cloud.google.com/blog/products/ai-machine-learning/alphaevolve-is-available-for-everyone)

**ShinkaEvolve (Sakana AI, Sept 2025; ICLR 2026)**
- Islands with migration, where an island's best program is protected from migrating. Parent selection is either power-law rank sampling or weighted sampling that combines a fitness sigmoid with a novelty term 1/(1+offspring count). Prompts include the parent, top-K programs and random archive "inspirations." — [ShinkaEvolve (arXiv 2509.19349)](https://arxiv.org/html/2509.19349)
- **Novelty rejection sampling**: the mutable code is embedded; if cosine similarity to an island member is above η≈0.95, an LLM judge decides whether the change is meaningfully different. Mutations come from an LLM ensemble selected by a bandit (UCB is the default in the repo). — [arXiv 2509.19349](https://arxiv.org/html/2509.19349); [GitHub SakanaAI/ShinkaEvolve](https://github.com/sakanaai/shinkaevolve/)
- Results:
  - AIME agent-scaffold evolution: 75 generations with gpt-4.1-nano.
  - ALE-Bench: about +2.3% average over ALE-Agent solutions in 50 generations. On ahc039 the result would have placed 2nd, but the gains were "fine-grained refinements that preserved the high-level algorithmic structure."
  - A new MoE load-balancing loss found in only 30 iterations. — [ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/7886b9bafe76c52fd568db10ff9772df-Paper-Conference.pdf)
- Circle-packing API cost: about $22–25 for about 250 evaluated programs. About 97% of that went to program generation; embeddings, novelty checks and meta-recommendations made up about 3%. — [ICLR 2026 paper, App. C.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/7886b9bafe76c52fd568db10ff9772df-Paper-Conference.pdf)
- Real-world use: Team Unagi won the ICFP Programming Contest 2025. ShinkaEvolve evolved their **Rust** SAT-encoding code in 320 trials for about $60 total, making it up to 10× faster (127 s → 13 s on 24-room instances). — [Sakana AI blog, Oct 2025](https://sakana.ai/icfp-2025/)

**OpenEvolve (open-source AlphaEvolve re-implementation, May 2025 onward)**
- Features:
  - MAP-Elites with feature dimensions plus island populations (ring migration).
  - Weighted LLM ensembles from any OpenAI-compatible API, and also the Claude Code, Codex and Copilot CLIs.
  - Cascade evaluation and an "artifacts" side-channel that feeds stderr, profiling and errors back into the next prompt.
  - Optional LLM-judge feedback blended at 70/30.
  - Embedding novelty filter, stochastic prompt templates, a run-level `max_total_tokens` budget, and full seeding.
  - Supports Python, **Rust**, R and Metal. — [OpenEvolve README](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/README.md); [OpenEvolve configuration docs](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/configuration.md)
- Replicated AlphaEvolve's n=26 circle packing: 2.634 against 2.635, within 0.04%, by generation 460. It used population 60–70 and 4–5 islands, with a second phase where the system prompt was changed to break a plateau. Lessons: "low latency is essential," model diversity helps, and the best mix was mostly cheap fast models with occasional strong ones. — [HF blog, May 2025](https://huggingface.co/blog/codelion/openevolve)

**Newer systems (late 2025–2026)**
- **CodeEvolve** (EMNLP 2026 Findings): islands plus CVT-MAP-Elites, inspiration crossover and meta-prompting. Matches or beats AlphaEvolve on 5 of 9 problems and beats OpenEvolve and ShinkaEvolve on 6 of 9. With open-weight Qwen3-Coder-30B it beat AlphaEvolve's circle-packing scores at "roughly an order of magnitude lower cost." — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1345/)
- **ThetaEvolve** (PMLR 2026): one LLM, a 10,000-program database, batch sampling, and **RL fine-tuning of the mutator during the run**. Gave the first new best-known bounds from a small open model (DeepSeek-R1-0528-Qwen3-8B). Checkpoints trained with RL also evolve faster on unseen tasks. — [ThetaEvolve](https://proceedings.mlr.press/v306/wang26ha.html)
- **AdaEvolve** (Feb 2026): adapts exploration per population, allocates budget across populations with bandits, and generates "meta-guidance" when progress stalls. Tested on 185 problems. — [arXiv 2602.20133](https://arxiv.org/abs/2602.20133)
- **GigaEvo** (Nov 2025): a modular open-source AlphaEvolve-style framework (MAP-Elites, DAG evaluation pipelines, lineage tracking). — [arXiv 2511.17592](https://arxiv.org/html/2511.17592)
- **FrugalEvo** (Oct 2026): a strong model proposes strategies and a cheap model implements them, with prompt-prefix sharing to maximize cache hits. State-of-the-art circle packing for **$1.68** (GPT-5.6 Terra + Luna) or **$0.55** (GLM-5.3 + Flash), against about $50 for multi-agent baselines. — [arXiv 2610.03675](https://arxiv.org/abs/2610.03675)
- **Cost-accounting critiques (Oct–Dec 2026):**
  - One proposal costs 23.0k tokens in OpenEvolve, 27.0k in EvoX and 33.9k in AdaEvolve (range 15.6k–38.6k), at 1.3–1.8 calls per proposal. An independent sample costs only 4.1k–6.0k tokens.
  - At matched tokens, evolution beat independent sampling by ≤5% on 12 of 15 task-method pairs.
  - One cell of 40 seeds × 200 iterations used about 194M tokens on average. — [Oved et al., arXiv 2610.23977](https://arxiv.org/abs/2610.23977)
- A controlled study (20 tasks, 7 methods, 9 models) found that at equal compute "no evolutionary system is clearly better than Greedy and Parallel Greedy Search." A stronger model mattered more than a better search method. Going from 1,000 to 3,000 Sonnet attempts tripled cost "with no clear improvement." Median Claude runs used 16.3M net tokens for ShinkaEvolve against 4.6M for Parallel Greedy. — [Tran & Hamid, arXiv 2612.04951](https://arxiv.org/abs/2612.04951)
- Which configuration wins depends on the budget: many seeds × few iterations versus few seeds × many. — [AI-native Systems Research blog, Nov 2026](https://ai-native-systems-research.github.io/ai-native-systems-research/blog/2026/11/20/the-winner-depends-on-the-budget-evaluating-llm-evolutionary-search/)

### Inferences
- For BUMP there is no reason to build a framework from scratch. OpenEvolve, ShinkaEvolve and CodeEvolve are all open source and already support Rust targets. ShinkaEvolve has a proven Rust track record (ICFP).
- Given the 2026 cost critiques, BUMP should log tokens per candidate from day one. It should also run a cheap "parallel greedy" baseline next to any island/MAP-Elites setup, so a fancy archive isn't credited with gains that come from the model.
- The common pattern of many cheap calls plus occasional strong calls (AlphaEvolve's Flash/Pro, OpenEvolve, FrugalEvo) is the obvious default.

### Gaps
- The often-quoted figure that ShinkaEvolve reached SOTA circle packing in "~150 samples" was not confirmed in the text I fetched. The ICLR cost breakdown shows about 250 evaluated programs for about $22. Sakana's blog title claims "orders of magnitude more efficiently" ([Sakana blog](https://sakana.ai/shinka-evolve/)).
- AlphaEvolve's total sample counts and per-run dollar cost are not published. Google Cloud GA pricing was not found.

## 2. Adversarial and competitive LLM program evolution: Digital Red Queen, game-bot work, competitions, and self-play arenas

### Takeaway
This is the most active and most relevant thread for BUMP, and it is real.
- **Digital Red Queen** (Sakana AI + MIT, January 2026) is confirmed to exist. GPT-4.1-mini evolves Core War warriors round by round against all earlier champions.
- It sits in a growing 2025–2026 cluster: LLM-PSRO, DeepMind's Code-Space Response Oracles, Foundation-Model Self-Play (which includes a continuous-control **Car Tag** game), PolicyEvolve, and AgonEvolve/FAMOU. FAMOU's evolved strategy took **1st in the hardware round-robin at the AAMAS 2026 maritime capture-the-flag competition**.
- The main lesson repeated across these papers: fixed evaluators overfit. They need co-evolving opponent pools, deep (many-game) evaluation and diversity preservation.

### Cited Findings
**Digital Red Queen (DRQ) — verified**
- arXiv 2601.03335, submitted 6 January 2026; Sakana blog 7–8 January 2026. Authors: Akarsh Kumar, Ryan Bahlous-Boldi, Prafull Sharma, Phillip Isola, Sebastian Risi, Yujin Tang, David Ha (MIT and Sakana AI). Code at github.com/SakanaAI/drq. — [arXiv 2601.03335](https://arxiv.org/abs/2601.03335); [Sakana blog](https://sakana.ai/drq/); [GitHub](https://github.com/SakanaAI/drq)
- Method:
  - Start from warrior w0. In round t, evolve w_t to maximize expected fitness against {w0…w_{t-1}}. Older warriors are never updated ("historical self-play promotes stability and mitigates cyclic dynamics").
  - Within a round, **MAP-Elites** runs with behavior descriptors (spawned processes, memory coverage), seeded with prior champions.
  - The LLM is the mutation and generation operator. Its system prompt holds a Redcode manual and an example warrior, and the paper calls this usage "intentionally simplistic." — [arXiv 2601.03335](https://arxiv.org/abs/2601.03335)
- The model was GPT-4.1 mini (gpt-4.1-mini-2025-04-14). The single-round baseline used 1,000-iteration MAP-Elites runs, and each battle is averaged over 20 simulations. Total LLM calls and API cost were not reported. — [arXiv HTML](https://arxiv.org/html/2601.03335)
- Findings:
  - Single-round "specialists" collectively defeat or tie 283 of 294 human warriors, but any one warrior beats only about 28% of them (27.9%): brittle overfitting.
  - In multi-round DRQ (96 runs, history length K ablated), generality against 317 held-out human warriors rises steadily, roughly ~50% → ~61% over 20 rounds as read from the figure.
  - Phenotypes **converge across independent runs** while genotypes (code embeddings) do not. The paper describes this as convergent evolution of function rather than implementation, and the pressure as weak: full convergence would take "an exponential number of rounds."
  - A linear probe on code embeddings predicts generality with test R²≈0.46. — [arXiv 2601.03335](https://arxiv.org/abs/2601.03335); [Sakana pub page](https://pub.sakana.ai/drq/)
- Strategies that emerged include "targeted bombing, self-replication, and massive multithreading." The project page shows them in animated memory-map battle visualizations. — [pub.sakana.ai/drq](https://pub.sakana.ai/drq/)

**Other adversarial code-policy work**
- **LLM-PSRO** (Meta/UCL et al., IJCAI-25 demo): bots are code. Each round builds a payoff table (1,000 games per pair), computes a Nash mixture by fictitious play, and asks the LLM for a best response to the "Mixture Bot," with t candidates per round and the best kept. In Checkers with CodeLlama-7B, 5 rounds × 20 runs cut the Nash mass on the 3 initial bots to about 0.28. — [IJCAI 2025](https://ijcai.org/proceedings/2025/1249.pdf)
- **Code-Space Response Oracles (CSRO)** (DeepMind, March 2026): replaces PSRO's RL oracle with an LLM code generator (zero-shot, iterative refinement, or AlphaEvolve). It produces interpretable policies "competitive with baselines." In repeated Rock-Paper-Scissors the AlphaEvolve oracle gave the lowest population exploitability (25.2 ± 20.3). — [arXiv 2603.10098](https://arxiv.org/abs/2603.10098)
- **Foundation-Model Self-Play (FMSP)** (Dharna, Lu, Clune; July 2025): the variants are vanilla, novelty-search and **quality-diversity self-play (QDSP)**. The testbed is **Car Tag**, a continuous-control pursuer-evader game, where QDSP and vFMSP "surpass strong human-designed strategies." The discovered policies span RL, tree search and heuristics. FMs "struggle ... when acting directly as the policy," which is why they write code instead. — [arXiv 2507.06466](https://arxiv.org/abs/2507.06466)
- **PolicyEvolve** (Sept 2025):
  - Uses a Global elite pool, a Local pool, a Policy Planner, and a **Trajectory Critic** that reads interaction data and writes vulnerability analyses.
  - A policy is promoted once it wins more than 60% against the global pool.
  - Final Elo was 1260 against 1184–1214 for the baselines, with a 100% head-to-head win rate. Its code was the largest at 8,410 bytes. — [arXiv 2509.06053](https://arxiv.org/abs/2509.06053)
- **AgonEvolve / FAMOU** (June 2026), the closest analogue to BUMP: a real-time multi-agent game, MCTF 2026 3v3 maritime capture-the-flag.
  - Mechanisms: (1) **evaluator co-evolution**, where champions join the opponent pool; (2) **hierarchical deep evaluation** instead of noisy few-game scores; (3) **weakness pressure**, which up-weights the hardest opponents.
  - Each individual is a 500–1,700-line Python strategy with `compute_action(obs, info)`. Mutations come from Gemini-2.5-Flash or DeepSeek-V4-Flash (temperature 0.8, 64k max tokens), using per-opponent feedback, starting from 4 handwritten seeds.
  - At 400 iterations: combined score 0.526 against 0.437 for ShinkaEvolve and 0.382 for OpenEvolve; unseen-opponent win rate 61.7% against 34.2% and 31.2%. ShinkaEvolve collapsed from 0.780 seen to 0.342 unseen.
  - Ten unique champions with 22.5% stagnation, against 3 champions and 65% stagnation for OpenEvolve.
  - Emergent "lookahead search and adaptive interception" that were absent from the seeds.
  - **1st place in the hardware round-robin and 3rd in simulation at the AAMAS 2026 MCTF Competition.**
  - Cost: "over 30,000 LLM calls"; each full benchmark checkpoint took about 10 h of simulation. — [arXiv 2606.10389](https://arxiv.org/pdf/2606.10389)
- **HexMachina / Agents of Change** (June 2025, Catan): self-evolving LLM agents write player code. With GPT-5-mini it reached a 54.1% win rate against 51.0% for AlphaBeta; an LLM acting directly as the player got 16.4%. — [arXiv 2506.04651](https://arxiv.org/abs/2506.04651)
- **From Code to Play** (2024/2025): LLM-driven hill climbing over game programs on 29 tasks (mini-Atari, Baba Is You, Asteroids-like, 12 TAG tabletop games) with 11 LLMs. Performance "depends more on the task than on model size," and "running the program search algorithm multiple times with fewer iterations is better than a single run with more iterations." — [arXiv 2412.04057](https://arxiv.org/html/2412.04057v2)
- **Code World Models** (DeepMind, Oct 2025): the LLM writes executable game models plus heuristic value functions for MCTS. — [arXiv 2510.04542](https://arxiv.org/html/2510.04542)

**Competitions**
- Sakana's ALE-Agent won **AtCoder Heuristic Contest 058** (14 Dec 2025) against 804 humans. It used 2,654 GPT-5.2 (high) and 2,119 Gemini 3 Pro (high) calls in a 4-hour contest, about $1,000 in API fees and about $1,300 in total. Earlier it placed 21st of more than 1,000 in AHC047 (May 2025). Reported weaknesses: it sometimes failed to fix bugs, repeatedly exceeded time limits, "persisted in improving parts of the code that contributed little," and struggled on two-week contests and on problems not suited to simulated annealing. — [Sakana AHC058](https://sakana.ai/ahc058/); [Sakana ALE-Bench](https://sakana.ai/ale-bench/)
- ICFP 2025 was won by a human team that used ShinkaEvolve (see Q1). — [Sakana blog](https://sakana.ai/icfp-2025/)

**Older foundations (2022–2023)**
- Voyager (May 2023): a Minecraft skill library of executable code with GPT-4. It found 3.3× more unique items and reached tech-tree milestones up to 15.3× faster than prior SOTA. It cites Code as Policies (Liang et al., arXiv 2209.07753, 2022) for LM programs used in embodied control. — [Voyager arXiv 2305.16291](https://arxiv.org/abs/2305.16291)

### Inferences
- **How it would work for BUMP**, synthesizing DRQ, FAMOU and CSRO:
  - Each candidate is a readable policy module, for example `fn act(obs: &Obs, mem: &mut Mem) -> Action`, with named observation fields instead of 97 raw floats.
  - Fitness is mean placement or score in 12-car free-for-all matches against a sampled opponent pool. The pool combines the existing **MLP champions and scripted bots as fixed anchors** with a growing hall of fame of code champions, using DRQ-style "never update old champions."
  - Diversity comes from MAP-Elites over behavior descriptors such as ram rate, puck usage, average distance to center, time near wall openings, and shield-use timing.
  - Robustness comes from FAMOU-style weakness pressure (up-weight opponents the candidate loses to) and a cascade evaluation: a 20-match screen, then hundreds of matches across seeds for promising candidates.
- Free-for-all with 12 cars is not two-player zero-sum, so PSRO's Nash-mixture machinery applies only loosely. Mixed lobbies (k code cars + (12−k) anchors) and Elo/TrueSkill-style ratings are the practical substitutes. This is my inference; none of the cited papers covers 12-player FFA.
- FAMOU's ShinkaEvolve overfitting result (0.78 seen → 0.34 unseen) is the strongest warning: BUMP's evaluator has to include held-out opponents (for example, a frozen set of MLP champions never used for selection) to measure true generality, as DRQ does with held-out human warriors.

### Gaps
- I found **no verified Kaggle game-AI competition (Lux AI etc.) won by LLM-evolved bots**. The searches returned nothing relevant, so this is unconfirmed either way.
- DRQ's total LLM calls and dollar cost are not reported in the text I read.
- No paper found evaluates LLM-evolved code policies in a **12+-agent free-for-all physics arena**. The closest are FAMOU (3v3 real-time) and FMSP Car Tag (1v1 continuous control).

## 3. Hybrids: LLM writes structure while ES/CMA-ES tunes numbers; LLM-designed rewards and curricula; LLM-designed architectures; LLM as a mutation operator for neural nets

### Takeaway
Hybrids are well supported, and the evidence favors them for control tasks. LLMs choose numeric constants poorly, and adding a gradient-free inner loop (CMA-ES) over the LLM-written skeleton's constants gave large gains on MuJoCo-style control. The 2026 "manifest" formulation makes this clean: the LLM declares each tunable hole with bounds and a guess, CMA-ES fills it, and the tuned score goes back to the LLM. Eureka-style LLM reward design (2023) and LLM-as-NAS-mutator (2023) are older but established.

### Cited Findings
- **LLM + gradient-free optimization for control policies** (Bosio et al., Oct 2025):
  - Numeric literals in LLM-written controllers are regex-replaced with `params[i]` and tuned by a gradient-free optimizer in closed-loop simulation. Usually fewer than 20 parameters.
  - Reward without GFO → with GFO: Pendulum 533→591; Ball-in-cup 575→755; Cheetah 159→252; Quadruped 62→181; Unitree A1 34→152.5. — [arXiv 2510.00373](https://arxiv.org/html/2510.00373v1)
- **Hybrid Nested Harness** (Aug 2026): a candidate is a ⟨structure τ, parameters θ⟩ pair. The LLM outputs a manifest per hole (bounds, type cont/int/log/pow2, suggested value); CMA-ES, warm-started from the suggestion, tunes the inner loop. The LLM then sees the *tuned* value F(τ), meaning the structure's potential, rather than its first-guess score. The advantage grows with the "tuning gap," and the approach also works with GEPA as the outer loop. — [arXiv 2608.08156](https://arxiv.org/abs/2608.08156)
- **LLM-SR** (ICLR 2025): the LLM proposes equation skeletons and BFGS/Adam fits the parameters. It beats symbolic-regression baselines with 2.5K iterations against 2M+ for the baselines. — [LLM-SR ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/28df8e730c054c5331855fd4d5403ba9-Paper-Conference.pdf)
- In-the-loop hyperparameter optimization for LLM-designed heuristics exists because "LLMs are generally inefficient when it comes to fine-tuning" numbers. — [van Stein et al., arXiv 2410.16309](https://arxiv.org/pdf/2410.16309)
- **Eureka** (NVIDIA, Oct 2023 — older): GPT-4 evolves *reward code*, with 16 samples × 5 iterations × 5 restarts (about 400 reward programs per task). It beat expert human rewards on 83% of 29 tasks, with a 52% average normalized improvement, and enabled pen-spinning via a curriculum. — [arXiv 2310.12931](https://arxiv.org/abs/2310.12931); [ICLR 2024 paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/70c26937fbf3d4600b69a129031b66ec-Paper-Conference.pdf)
- **LLM as NAS mutation operator (older, 2023):**
  - EvoPrompting: PaLM-62B as crossover/mutation over architecture code. 1,600 models in total; beat state-of-the-art on 21 of 30 CLRS tasks. — [arXiv 2302.14838](https://arxiv.org/pdf/2302.14838v3.pdf)
  - LLMatic: QD plus CodeGen-6.1B; competitive CIFAR-10 networks from 2,000 candidates. — [arXiv 2306.01102](https://arxiv.org/abs/2306.01102)
- ShinkaEvolve's own MoE-loss result (Q1) shows LLM evolution of *training objectives*, which is the reward/loss-design pattern. — [arXiv 2509.19349](https://arxiv.org/html/2509.19349)
- Voyager's automatic curriculum (an LLM proposes the next task) is the reference for LLM-generated curricula (2023). — [arXiv 2305.16291](https://arxiv.org/abs/2305.16291)

### Inferences
- **Recommended BUMP hybrid (my inference).** The LLM writes the *strategy skeleton*: states such as hunt, flank, kite-with-puck, edge-bait near openings and survive-shrink; target selection; and when to fire the puck, shield or blast. Every threshold and gain is a declared, bounded constant. CMA-ES then tunes those constants (likely 10–40 per policy) against the opponent pool using the existing 2,700 matches/s simulator. This plays directly to BUMP's strongest asset, very fast deterministic simulation, while keeping the LLM call count low.
- **Code-plus-MLP option.** The code policy is the "macro" layer (mode and target selection, ability timing) and the existing neuroevolution stack keeps a small MLP for 60 Hz steering. Alternatively, the code computes engineered features that feed the MLP. Both preserve neuroevolution's fine motor control and add readable strategy.
- **Eureka-for-BUMP**: use the LLM to write shaping terms or curriculum stages for the *current* neuroevolution pipeline. This is low risk because policies stay MLPs, but it is less watchable.

### Gaps
- Text2Reward was not looked up in this pass, so no figures are available for it.
- No paper found applies the LLM-structure + CMA-ES pattern to a *multi-agent adversarial* game; the cited evidence is single-agent control and optimization.

## 4. Practical cost: tokens per candidate, typical candidate counts, 2026 API prices, and a rough budget for N thousand programs

### Takeaway
Measured 2026 proposal costs are about 16k–39k tokens per candidate (about 23k in OpenEvolve). Reported runs range from about 250 programs ($22) to about 30,000 LLM calls (FAMOU). At December 2026 prices, **10,000 BUMP candidates cost roughly $45–$185 with small models (Claude Haiku 5.5, DeepSeek V4.1 Flash, GPT-5.6 Luna, Gemini Flash-Lite), about $450–$900 with Sonnet 5.5, and about $900–$3,600 with frontier models**. Simulation is close to free next to that: 5M matches is about 30 minutes of VM time at the current MLP throughput. The LLM's latency and rate limits, not simulator compute, set the pace.

### Cited Findings
**Tokens per candidate**
- Tokens per proposal: OpenEvolve 22,985 (1.29 calls, 8% reasoning); EvoX 26,992; AdaEvolve 33,907; range 15.6k–38.6k. An independent sample is 4.1k–6.0k. Prompts grow during a run because they carry the program and part of the archive. — [arXiv 2610.23977](https://arxiv.org/abs/2610.23977)
- FAMOU used full-file rewrites of 500–1,700-line strategies with a 64k max-token budget and more than 30,000 calls in total. — [arXiv 2606.10389](https://arxiv.org/pdf/2606.10389)

**Typical candidate counts and spend**

| Run | Candidates | Spend |
|---|---|---|
| FunSearch (2023) | ~2M | $800–1,400 (self-hosted) |
| Eureka (2023) | ~400 per task | — |
| EvoPrompting (2023) | 1,600 | — |
| LLMatic (2023) | 2,000 | — |
| OpenEvolve circle packing | ~460 generations | — |
| ShinkaEvolve circle packing | ~250 programs | ~$22 |
| ShinkaEvolve, ICFP | 320 trials | ~$60 |
| FAMOU | 400 iterations, >30k calls | — |
| ALE-Agent (AHC058) | 4,773 frontier calls | ~$1,000 API |
| FrugalEvo circle packing | — | $0.55–1.68 |

Sources: [FunSearch SI](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-023-06924-6/MediaObjects/41586_2023_6924_MOESM1_ESM.pdf); [Eureka](https://arxiv.org/abs/2310.12931); [EvoPrompting](https://arxiv.org/pdf/2302.14838v3.pdf); [LLMatic](https://arxiv.org/abs/2306.01102); [OpenEvolve blog](https://huggingface.co/blog/codelion/openevolve); [ShinkaEvolve ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/file/7886b9bafe76c52fd568db10ff9772df-Paper-Conference.pdf); [Sakana ICFP](https://sakana.ai/icfp-2025/); [FAMOU](https://arxiv.org/pdf/2606.10389); [Sakana AHC058](https://sakana.ai/ahc058/); [FrugalEvo](https://arxiv.org/abs/2610.03675).

- Diminishing returns: 1,000 → 3,000 Sonnet attempts tripled cost with no clear improvement. — [arXiv 2612.04951](https://arxiv.org/abs/2612.04951)

**Claude prices (official, USD per million tokens, input/output)**

| Model | Standard | Batch | Notes |
|---|---|---|---|
| Fable 5.2 | $8 / $40 | $4 / $20 | |
| Opus 5.5 / 5.6 | $4 / $20 | $2 / $10 | cache hits $0.20 |
| Sonnet 5.5 / 5.6 | $2 / $10 | $1 / $5 | cache hits $0.10 |
| Haiku 5.5 (prompts ≤100k) | $0.10 / $0.50 | $0.05 / $0.25 | cache hits $0.01 |
| Haiku 5.5 (prompts >100k) | $0.50 / $2.50 | | |

- Batch gives 50% off and stacks with caching.
- Claude 4.7+ models use a tokenizer that produces about 30% more tokens for the same text. — [Anthropic pricing docs](https://platform.claude.com/docs/en/about-claude/pricing)

**Other providers (secondary trackers that say they verified against vendor pages, December 2026)**

| Model | Input / output | Notes |
|---|---|---|
| GPT-5.6 Sol | $5 / $30 | |
| GPT-5.6 Terra | $2 / $12 | |
| GPT-5.6 Luna | $0.20 / $1.20 | |
| GPT-5.4 mini | $0.75 / $4.50 | |
| Gemini 4 Carbon / Argon | $4 / $20 | |
| Gemini 4 Hydrogen | $1.50 / $7.50 | |
| Gemini 3.8 Flash | $0.75 / $3.75 | promotional until 31 Dec 2026, then $1.50 / $7.50 |
| Gemini 3.5 Flash-Lite | $0.30 / $2.50 | |
| DeepSeek V4.1 Flash | $0.30 / $1.20 peak | $0.15 / $0.60 off-peak; cache hit $0.006; open weights under MIT |
| DeepSeek V4 Pro | $1.32 / $3.96 | |
| Qwen4-35B-A3B | $0.06 / $0.36 | |

Sources: [AI Briefing API pricing tracker](https://aibriefing.io/trackers/api-pricing/); [llmcost.tech pricing table](https://llmcost.tech/pricing-data); [launchapp model prices](https://data.launchapp.dev/ai/model-prices.md).

- Open-weight route: CodeEvolve with Qwen3-Coder-30B beat AlphaEvolve's circle-packing scores at about 10× lower cost, and ThetaEvolve got new bounds from an 8B model. — [CodeEvolve](https://aclanthology.org/2026.findings-emnlp.1345/); [ThetaEvolve](https://proceedings.mlr.press/v306/wang26ha.html)

### Inferences
**Budget table for 10,000 candidates (my arithmetic).** It assumes 20k input + 5k output tokens per candidate, a compact policy of about 300 lines, no caching and standard tier. A large-policy scenario with about 1,500-line files (60k in / 15k out) is about 3× these figures.

| Model | Cost per candidate | Cost for 10k candidates |
|---|---|---|
| Claude Haiku 5.5 | ≈ $0.0045 | ≈ $45 |
| GPT-5.6 Luna | ≈ $0.010 | ≈ $100 |
| DeepSeek V4.1 Flash | ≈ $0.012 | ≈ $120 ($60 off-peak) |
| Gemini 3.5 Flash-Lite | ≈ $0.019 | ≈ $185 |
| Gemini 3.8 Flash (promo) | ≈ $0.034 | ≈ $340 (≈ $675 from Jan 2027) |
| Claude Sonnet 5.5 | ≈ $0.09 | ≈ $900 (≈ $450 batch) |
| Claude Opus 5.5 | ≈ $0.18 | ≈ $1,800 (≈ $900 batch) |
| GPT-5.6 Sol | ≈ $0.25 | ≈ $2,500 |
| Claude Fable 5.2 | ≈ $0.36 | ≈ $3,600 |

- Claude token counts may be about 30% higher for the same text. Prompt caching of the fixed preamble (game manual, API, observation spec) cuts input cost substantially: about 0.05× on Sonnet/Opus 5.5 and about 0.1× on Haiku.
- **Mixed ensembles** in the AlphaEvolve/OpenEvolve pattern:
  - 80% Haiku 5.5 + 20% Sonnet 5.5 ≈ $216 per 10k.
  - 80% DeepSeek Flash + 20% Opus 5.5 ≈ $456 per 10k.
  - FrugalEvo-style "strong model plans, cheap model implements" should land in the low hundreds.
- **Hybrid CMA-ES** changes the economics. If each LLM structure gets, say, 200 CMA-ES evaluations of 50 matches (10k matches, about 4 s at 2,700 matches/s), 1,000–3,000 LLM structures may be enough. That would cut LLM spend to tens or low hundreds of dollars while still using the simulator heavily.
- **Simulator budget**: 10k candidates × 500 matches = 5M matches ≈ 31 min at 2,700 matches/s, if code policies run as fast as the MLPs. Interpreted or sandboxed code may be several times slower, but even 10× slower is about 5 h. The practical throughput limit is LLM latency and rate limits (for example, 32 concurrent calls at about 30–60 s each gives roughly 2,000–4,000 candidates per hour). These are estimates, not measurements.
- A realistic hobby "season", meaning several thousand candidates and a few DRQ-style rounds of the hall of fame, plausibly costs **$50–$500** with small or mid models. Frontier-only runs could reach low thousands.

### Gaps
- Pricing for OpenAI, Google, DeepSeek and Qwen comes from third-party trackers, not official pages fetched directly. Gemini 3.8 Flash's price doubles on 1 January 2027.
- No published per-candidate token data exists for game-policy evolution specifically. FAMOU reports calls, not tokens.
- The throughput of BUMP's simulator with WASM-sandboxed code policies is unknown and has to be benchmarked.

## 5. Safety, determinism and deployment: sandboxing LLM-written code, compiling to WASM, guaranteeing deterministic replays, keeping policies interpretable

### Takeaway
WebAssembly fits well. It is sandboxed by design: no syscalls unless imported, bounds-checked memory, and no reachable call stack. Wasmtime offers *deterministic* fuel metering, so a runaway policy traps at the same instruction every time, plus NaN canonicalization and deterministic relaxed-SIMD settings. The remaining sources of nondeterminism are known and avoidable: NaN bit patterns, relaxed SIMD, shared-memory threads and nondeterministic imports. Code policies are readable by construction, which is the reason AlphaEvolve beat deep RL for Google's Borg deployment.

### Cited Findings
- Core WebAssembly sandbox properties: an inaccessible call stack, linear-memory bounds checks, type-checked control transfer, all I/O only through explicit imports, and "no undefined behavior." — [Wasmtime Security](https://docs.wasmtime.dev/security.html)
- To make Wasm execution deterministic:
  - Provide only deterministic imports; virtualize clocks and filesystems.
  - Enable NaN canonicalization (`cranelift_nan_canonicalization`), which adds floating-point overhead.
  - Make relaxed SIMD deterministic or disable it.
  - Use **fuel** rather than epoch interruption.
  - Disable copy-on-write memory init if fuel consumption must match across platforms. — [Wasmtime: Deterministic Execution](https://docs.wasmtime.dev/examples-deterministic-wasm-execution.html); [Wasmtime Config docs](https://docs.wasmtime.dev/api/wasmtime/struct.Config.html)
- Fuel "can be used to deterministically prevent infinitely-executing WebAssembly code." Epoch interruption is cheaper (about 10% slowdown, and up to 2–3× faster than fuel in some measurements) but nondeterministic. Bulk `memory.copy` checks only once, so bound heap size with a ResourceLimiter. — [Wasmtime Config](https://docs.wasmtime.dev/api/wasmtime/struct.Config.html); [Wasmtime: Interrupting Execution](https://docs.wasmtime.dev/examples-interrupting-wasm)
- The Wasm spec's remaining nondeterminism: shared-memory threads, NaN bit patterns and sign, and relaxed SIMD. — [WebAssembly design: Nondeterminism.md](https://github.com/webassembly/design/blob/main/Nondeterminism.md)
- Existing practice: FunSearch evaluators ran with a 30 s timeout and 2 GB memory limit; ShinkaEvolve and OpenEvolve evolve Rust code; OpenEvolve feeds compile errors and stderr back as "artifacts." — [FunSearch SI](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-023-06924-6/MediaObjects/41586_2023_6924_MOESM1_ESM.pdf); [Sakana ICFP](https://sakana.ai/icfp-2025/); [OpenEvolve config](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/configuration.md)
- Interpretability as a deployment advantage: AlphaEvolve's heuristic was chosen over deep RL for "interpretability, debuggability, predictability, and ease of deployment." CSRO's motivation is likewise replacing "black-box" PSRO policies with "human-readable code." — [arXiv 2506.13131](https://arxiv.org/html/2506.13131); [CSRO](https://arxiv.org/abs/2603.10098)
- OpenEvolve can strip comments before LLM-judge scoring "so text in comments cannot steer the judge's scores," a guard against evolved code gaming an LLM evaluator. — [OpenEvolve config](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/configuration.md)

### Inferences
**Deployment design for BUMP (inference).** Policies are Rust (or a restricted Rust subset) against a fixed `Obs`/`Action` interface, compiled to `wasm32` with no imports except a deterministic RNG seeded by the match. They run under wasmtime on the VM with fuel limits per tick and NaN canonicalization; in the browser they run in the same WASM runtime as the sim.
- Simplest determinism guarantee: forbid floats in policy code and use the sim's own fixed-point types, or link a pure-Rust libm, and forbid SIMD and threads.
- Add a CI-style replay check: run each promoted champion's matches natively and in a headless browser WASM engine and compare state hashes.

**Alternative: a small DSL** (behavior-tree or rule language) interpreted inside the existing Rust sim. This trades expressiveness for zero compile time, guaranteed determinism and trivial sandboxing. It also makes "show the strategy to viewers" easier.

**Safety risks to guard against:**
- Reward or evaluator hacking. The token-accounting paper had to "remove scorer exploits" ([arXiv 2610.23977](https://arxiv.org/abs/2610.23977)); for BUMP this means things like detecting the opponent pool's identities or exploiting sim edge cases.
- Overly long code (PolicyEvolve's best policy was the largest).
- Prompt injection through comments into any LLM judge.
- Per-tick compute limits are needed so that 12 code policies at 60 Hz stay real-time in the browser.

### Gaps
- No direct source was found on *browser* (V8/SpiderMonkey) NaN canonicalization behavior or on fuel-equivalent metering in browsers. Browser determinism has to be validated empirically, beyond the spec-level guarantees.
- No source quantifies wasmtime fuel/NaN-canonicalization overhead for a policy workload like BUMP's.

## 6. Why this could be uniquely watchable, and its limitations

### Takeaway
LLM program evolution produces artifacts viewers can *read*: named strategies, a lineage of code diffs, an LLM critic's natural-language explanation of why a bot lost, and Red-Queen arms races where each champion is visibly built to beat the last. Sakana's DRQ and ShinkaEvolve already ship battle visualizations and evolution UIs.

The limitations are real:
- Coarse code may underperform tuned MLPs at 60 Hz reflex control unless constants are numerically tuned.
- Evolution overfits fixed opponents and stagnates.
- Measured gains over simple greedy loops and sampling are smaller than headlines suggest.
- Self-play pressure can make independent lineages converge on the same play style, which hurts variety.

### Cited Findings
**Readable, nameable strategies**
- DRQ's discovered strategies, "targeted bombing, self-replication, and massive multithreading," are shown in animated Core War battle maps. Independent lineages show "convergent evolution." — [pub.sakana.ai/drq](https://pub.sakana.ai/drq/)
- FAMOU's LLM mutations invented "lookahead search and adaptive interception" absent from the seeds. — [arXiv 2606.10389](https://arxiv.org/pdf/2606.10389)
- FMSP Car Tag policies spanned "reinforcement learning, tree search, and heuristic-based methods," and the LLM can "leap ... from circular motion to following a sine wave." — [arXiv 2507.06466](https://arxiv.org/abs/2507.06466)

**Built-in "commentary"**
- PolicyEvolve's Trajectory Critic "identifies vulnerabilities, and proposes directional improvements." — [arXiv 2509.06053](https://arxiv.org/abs/2509.06053)
- ALE-Agent's logged insights included reasoning about a "compound interest effect," and Sakana published the logs. — [Sakana AHC058](https://sakana.ai/ahc058/)
- AlphaEvolve and ShinkaEvolve generate meta-prompts and meta-recommendations. — [arXiv 2506.13131](https://arxiv.org/html/2506.13131); [ShinkaEvolve ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/file/7886b9bafe76c52fd568db10ff9772df-Paper-Conference.pdf)
- ShinkaEvolve ships an interactive web UI that visualizes a run's evolution. Its diffs were readable enough that the ICFP team adopted the AI's idea by hand in later solvers. — [Sakana ICFP](https://sakana.ai/icfp-2025/)

**Limitations**
- *Fine control*: LLM-written controllers with LLM-chosen constants performed far worse on higher-dimensional control until gradient-free tuning was added (Quadruped 62→181). — [arXiv 2510.00373](https://arxiv.org/html/2510.00373v1)
- *Acting directly as the policy*: FMs "struggle with challenging temporally extended RL tasks when acting directly as the policy," and an LLM acting directly in Catan won only 16.4% against 54.1% for evolved code. — [FMSP](https://arxiv.org/abs/2507.06466); [HexMachina](https://arxiv.org/abs/2506.04651)
- *Overfitting and stagnation*:
  - DRQ single-round specialists beat only about 28% of held-out opponents individually.
  - ShinkaEvolve fell from 0.78 to 0.34 win rate on unseen opponents in MCTF.
  - OpenEvolve stagnated 65% of the time. — [DRQ](https://arxiv.org/abs/2601.03335); [FAMOU](https://arxiv.org/pdf/2606.10389)
- *Local optima and conservatism*: ShinkaEvolve's ALE-Bench gains "remained algorithmically close" to the starting solution, and ALE-Agent "persisted in improving parts of the code that contributed little." — [ShinkaEvolve](https://arxiv.org/html/2509.19349); [Sakana ALE-Bench](https://sakana.ai/ale-bench/)
- *Overstated advantage*: at matched tokens, evolution's edge over independent sampling was ≤5% on 12 of 15 pairs. At equal compute, simple greedy loops matched evolutionary frameworks. — [arXiv 2610.23977](https://arxiv.org/abs/2610.23977); [arXiv 2612.04951](https://arxiv.org/abs/2612.04951)
- *Diversity collapse*: DRQ's phenotypic convergence across runs is weak but real, so self-play pressure alone erodes behavioral variety. MAP-Elites/QD is what kept diversity in DRQ and FMSP. — [DRQ](https://arxiv.org/abs/2601.03335); [FMSP](https://arxiv.org/abs/2507.06466)
- *Many short runs beat one long run* in LLM game-program search. — [arXiv 2412.04057](https://arxiv.org/html/2412.04057v2)

### Inferences
**Watchability hooks specific to BUMP (inference):**
- Each champion is a short readable file with a name and a one-paragraph "playbook" the LLM writes (for example, "Wall-Hugger: baits rammers toward openings, side-pucks them at the lip").
- A "Red Queen ladder" shows each new champion's code diff and its record against the previous hall of fame.
- The critic's post-match autopsy becomes on-screen commentary.
- A MAP-Elites grid becomes a "species map" of play styles.
- Mixed lobbies set code bots against the existing MLP champions: "can the readable bots beat the neural ones?" is a natural storyline.
- Deterministic WASM replays mean any highlight can be re-shown exactly in the browser.

**Main technical risk**: 12-car free-for-all is chaotic and reactive (collisions, puck stuns, shrinking walls). Pure code may produce brittle state machines that look clever but lose to the evolved MLPs' fine steering. Mitigations, in order of my preference:
1. LLM skeleton + CMA-ES-tuned constants (Q3).
2. Code macro-policy + MLP micro-steering.
3. FAMOU-style co-evolving opponent pool with deep evaluation and held-out MLP champions as the generality test.

**Expectations**:
- Plausible in weeks of hobby effort and hundreds of dollars: strategically distinct, explainable bots, plus an arms-race narrative.
- Not established by any source: beating heavily neuroevolved MLPs at raw win rate. That is the open question, and it is a good one for the project to answer publicly.

### Gaps
- No published LLM-evolved policy work targets 60 Hz reactive control in a many-agent physics arena, so performance against neuroevolved MLPs is unknown.
- No sources were found on audience or streaming reception of LLM-evolved bots; the watchability claims are my inference from artifacts the systems produce.
- No direct measurement of how often LLM critic "commentary" is accurate rather than plausible-sounding was found.
