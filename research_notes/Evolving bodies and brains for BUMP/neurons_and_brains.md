# Neuron models and brain types for BUMP crews

How to read this:
- **[ES/NE]** = result obtained with evolution strategies or another evolutionary method. **[grad]** = gradient-trained only; transfer to ES is unproven.
- **[abstract]** = I read only the abstract or a short search extract. Most other sources were read as long extracts of the results sections, not cover to cover.
- **[measured]** = my own micro-benchmark, described in question 5.
- Statements about the current brain come from the project source (`sim/src/hattn.rs`, `sim/src/world.rs`, `sim/src/heist.rs`, `sim/src/bin/crews.rs`).
- Earlier project notes ("Frontier ML for BUMP agents") already cover KANs, TensorNEAT, AdA and general determinism rules. They are not repeated here.

## 1. Neuron models: which kinds of neuron work in evolved control, and which are hype?

### Takeaway
Under evolution, plain recurrent rate neurons are still the safest choice. Spiking, continuous-time and oscillator neurons can be evolved, and give different movement styles, but usually do not win. Continuous Thought Machines, AKOrN and liquid networks have no evidence of beating an ordinary recurrent net in evolved or competitive play. The most useful surprise is that evolving only per-neuron parameters over fixed random weights nearly matches evolving all weights, with 7-18x fewer parameters.

### Cited Findings

**Rate vs spiking**
- [ES/NE] Best head-to-head found: MLP, RNN, spiking (SNN) and spiking with homeostasis (SNN-H) evolved on soft robots, 24 to 3,521 parameters, 18 task cases, 10 seeds each. RNN was significantly better than SNN in 17 of 18 cases, than SNN-H in 14, than MLP in 12, and never significantly worse than anything. SNN-H beat SNN in 13 cases. Spiking nets generalised better, and "RNNs and SNNs with homeostasis produce a more wide variety of behaviors" — [Nadizar et al. 2023](https://doi.org/10.1016/j.asoc.2023.110610)
- [ES/NE] Evolving Connectivity: recurrent LIF nets (256 neurons, 193K 1-bit connections) trained by natural ES on Humanoid, Walker2d and Hopper. They beat ES-trained GRU (386K) and LSTM (191K) on Walker2d and Hopper, and beat ES-GRU on Humanoid. It evolves connection *probabilities*. **Plain ES on spiking weights was clearly worse**, especially on Humanoid and Walker2d — [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/08f9de0232c0b485110237f6e6cf88f1-Paper-Conference.pdf)
- [ES/NE] The spiking neuron model matters. With NEAT on CartPole, Izhikevich neurons scored 499.9±0.4 vs 120.5±34.8 for LIF at the same encoding (31 runs). On Acrobot there was no significant difference. Only Izhikevich with the small encoding solved MountainCar — [Frontiers in Neuroscience, Feb 2026](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1697163/full)
- [ES/NE] **Treat with caution:** a mouse-brain-wired spiking net claims to beat LSTM and MLP. Its Humanoid score is 564±38 vs 537±40, a tiny gap at a level far below solved (compare 5,661 for OpenAI-ES in [Pagliuca et al. 2020](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.00098/full)) — [BT-SNN 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11062182/)

**Continuous-time RNNs (CTRNN)**
- [ES/NE] Classic result: a 14-neuron CTRNN evolved to catch circles and avoid diamonds scored 99.83% on 24 trials and 97.08% on 10,000 random trials. It learned to actively scan objects before deciding — [Beer 2003](https://www.cs.swarthmore.edu/~meeden/DevelopmentalRobotics/beer03.pdf)
- [ES/NE] Tiny CTRNNs evolve *unreliably*. In a landmark-counting task with 100 runs per setting, full success came in 3, 9 and 10 runs (3, 4, 5 neurons; three landmarks). With five landmarks it was at most 2 in 100 — [Izquierdo 2024](https://doi.org/10.1162/isal_a_00750)

**Liquid networks (LTC, CfC, NCP)**
- [grad, imitation] Drone fly-to-target, 40 trials per cell. In the two unseen settings CfC scored 90% and 67.5%, NCP 57.5% and 52.5%, LSTM 62.5% and 27.5%. In training woods LSTM (82.5%) was level with CfC (85%). At 2x range CfC scored 90% vs LSTM 0%, with only 10 trials — [Chahine et al., Science Robotics 2023](https://cap.csail.mit.edu/sites/default/files/research-pdfs/Robust%20flight%20navigation%20out%20of%20distribution%20with%20liquid%20neural%20networks.pdf). This is from the inventors' group, from camera images, by copying demonstrations.
- [grad] Follow-up from overlapping authors: the best in-distribution models were high-rank CfCs *and* LSTMs; low-rank CfCs were best under distribution shift — [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/file/4c8855e8bed2caf5bb3affaed6e43837-Paper-Conference.pdf)
- [grad, abstract] An outside 2026 quadrotor study found CfC competitive in nominal conditions but degrading *more* under scaling — [Avarvarei et al. 2026](https://doi.org/10.1109/codit70676.2026.11630863)

**Continuous Thought Machines (CTM)**
- [grad] In the authors' own RL tests (CartPole, Acrobot, MiniGrid Four Rooms; PPO; 3 seeds) the CTM "achieves a similar performance to the LSTM baselines". Models had 175K to 7.8M parameters. The paper says its goal is to share the idea "rather than pushing for new state-of-the-art results" — [CTM, arXiv v4](https://arxiv.org/html/2505.05522v4)
- [grad] A small follow-up found CTMs better than LSTMs when observations freeze for up to about 4 steps, then degrading faster — [Anton, McGill preprint](https://www.eduard-anton.com/papers/Anytime_Planning_with_CTMs.pdf). Not peer reviewed as far as I can tell.
- **Hype flag:** a 2026 Zenodo preprint claims a "201 billion to one" error advantage for CTM. That number is just a baseline whose predictions blew up — [Zenodo](https://doi.org/10.5281/zenodo.19810619)

**Oscillators and phase neurons**
- [ES/NE] Open-loop oscillators with about a dozen parameters, tuned by CMA-ES (population 30), matched PPO overall on MuJoCo locomotion. Ant: 1,235 vs PPO 796 and SAC 4,514. HalfCheetah: 2,400 vs PPO 1,770 and SAC 10,538. On a real quadruped they ran at 0.36 m/s vs 0.04 for SAC — [Raffin et al., RLC 2024](https://arxiv.org/html/2310.05808)
- [grad] CPG-RL has the network set oscillator amplitude and frequency instead of motor commands. It coped with an unseen load of 115% of body mass — [Bellegarda & Ijspeert 2022](https://arxiv.org/abs/2211.00458)
- [grad, supervised] AKOrN (Kuramoto neurons) was shown on object discovery, Sudoku and image robustness, not control. Its 89.5% on hard Sudoku (vs 34.4% for the matched non-Kuramoto net) uses voting over 4,096 samples — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/6d892051f91812700f427250e95e04f5-Paper-Conference.pdf). The only RL use I found puts it in the vision encoder, not the policy — [KORL 2026](https://www.mdpi.com/2227-7080/14/5/266)
- [grad] Complex-valued unitary RNNs with PPO reached about 2x GRU on RockSample and large gains on a memory version of Craftax, but no gain on HalfCheetah — [EWRL 2026 paper](https://agl-kit.de/assets/pdf/paper/26-ewrl-complex.pdf)

**State-space models (cheap memory)**
- [grad] S5 beat GRU on POPGym memory tasks and ran over 6x faster — [Lu et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/92d3d2a9801211ca3693ccb2faa1316f-Paper-Conference.pdf). That speed-up is for *training over sequences on a GPU*. It does not carry over to step-by-step play.
- [grad] Normalised score on a POPGym-style suite: S5 0.82, minGRU 0.71, GRU 0.53, feed-forward 0.33 — [Leiden MSc thesis 2025](https://theses.liacs.nl/pdf/2024-2025-GeloovenTvanTom.pdf). **Conflict:** POPGym Arcade has LRU about 0.56, GRU about 0.54, minGRU about 0.44 (values read from a chart) — [arXiv 2503.01450](https://arxiv.org/html/2503.01450v2)

**Evolving neurons instead of weights**
- [ES/NE] Fixed random weights, with a small evolved matrix per neuron that also gives it a state. Best run of 2-3 seeds, 100 episodes:

| Task | Evolved recurrent neurons | Evolved weights, same size net | Weight-agnostic net |
| --- | --- | --- | --- |
| CartPole swing-up | 916±79 (1,259 params) | 922±73 (9,089) | 732±16 |
| BipedalWalker | 295±63 (1,325) | 318±46 (11,716) | 261±58 |
| CarRacing | 822±74 (5,218) | 752±171 (91,523) | 608±161 |

  — [Pedersen & Risi, GECCO 2023](https://arxiv.org/html/2305.15945v2)

**How well ES trains any of this**
- [ES/NE] Linear policies trained by ES beat larger networks trained by scalable ES variants on many benchmarks — [Wong et al.](https://arxiv.org/abs/2402.06912) [abstract]
- [ES/NE] ES struggles to teach memory to small nets. On 4-back recall, a 32-neuron RNN got 58.6±21.6% with ES and near-perfect with backprop. At 128 neurons ES reached 98.2±4.4% — [Qu et al., preprint, July 2026](https://doi.org/10.64898/2026.07.09.737022)

### Inferences
- The current GRU holds 24,960 of the 32,509 weights (77%). It is the obvious place to swap in a different brain while keeping the shared entity-attention front end (7,224 weights).
- Spiking is worth having for its look and its simple arithmetic, not for strength. Use adaptive or homeostatic neurons, not plain LIF.
- Oscillators suit rhythmic swinging parts. They have no obvious advantage for steering a wheeled car.
- CTM-style synchrony is a display feature. A CTM claim of better play would be unsupported.

### Gaps
- I found no RL or evolved-control result for dendritic or multi-compartment neurons.
- I found no paper evolving CfC, S5/Mamba, CTM or AKOrN with ES. All their evidence is gradient-based.

## 2. Plastic synapses: do evolved learning rules beat fixed weights, and at what cost?

### Takeaway
Plastic nets usually lose to fixed nets on the conditions they were trained on (about 25-35% lower in the two key quadruped papers) and win when the body changes in an unseen way. That trade fits BUMP's changing bodies. Two cautions: adding input noise to a fixed net gave the same robustness in one study, and recent 2026 work found plasticity sometimes slows evolution for no gain.

### Cited Findings

**In favour**
- [ES/NE] Najarro & Risi: per-synapse ABCD rules, random starting weights every episode. CarRacing: 872±11 vs 711±16 for static weights. Quadruped, distance walked — [NeurIPS 2020](https://arxiv.org/html/2007.02686v5):

| Body | Hebbian | Static |
| --- | --- | --- |
| Undamaged (seen) | 1,051±113 | **1,604±171** |
| Right front leg damaged (seen) | 1,019±116 | **1,431±54** |
| Left front leg damaged (unseen) | **452±95** | 68±56 |

  The table is the best solution from one evolutionary run, and the authors report high variance on the unseen body.
- [ES/NE] Fewer rules work as well or better. Merging 61,440 rule parameters down to 7,680 gave the best unseen-body score, 2,323±90, vs 2,095±442 for static. Static won on the original body, 3,513 vs 2,631. **A static net trained with input noise scored 2,256±226 on unseen bodies**, about the same as plastic — [Pedersen & Risi, GECCO 2021](https://arxiv.org/abs/2104.07959)
- [ES/NE] Per-*neuron* rules (5 numbers per neuron) were statistically equivalent to per-synapse rules with up to 97x fewer parameters: 1,140 vs 61,440 on Ant, score 1,148±98 — [Ferigo et al., GECCO 2024](https://arxiv.org/abs/2403.12076). The authors note PPO reaches about 3,100 on that task.
- [ES/NE] Real robots: feed-forward (4,352 weights), Hebbian (21,760) and LSTM (22,686) scored similarly in simulation, with LSTM slightly ahead. On the real six-legged robot the Hebbian net walked at about 7 cm/s while the others barely moved. A plastic four-legged robot kept walking at 4-5 cm/s, vs 12 undamaged, with one or two legs disabled. **Dividing weights by the layer maximum** beat standard-deviation normalisation. ES used 1,024 candidates for 500 generations — [Leung et al. 2025](https://arxiv.org/pdf/2503.12406)
- [ES/NE] **Most relevant to BUMP:** body and brain evolved together, with one identical small net copied into every body module. Hebbian rules (468 parameters) beat fixed weights (117) at equal evaluations over 30 runs (p=0.0007 and p=5e-7). Identical modules *became different* during life through their own experience. Robots visibly sped up over the first 30 s — [Ferigo et al., Neurocomputing 2025](https://doi.org/10.1016/j.neucom.2024.128811)
- [ES/NE] **Competitive setting:** in predator-prey co-evolution, Hebbian controllers made predators beat prey in all 6 runs (p<0.01), while fixed weights gave no consistent winner. Given a choice of synapse type, predators always evolved plastic synapses. Prey, which had poor sensors, gained nothing — [Floreano, Nolfi & Mondada 2001](https://doi.org/10.7551/mitpress/1129.003.0012)
- [ES/NE] Neuromodulated agents reached their goal in 94% of runs vs 68% without, but evolution became more volatile. Here modulation gates activity; weights do not change — [Barnes et al. 2020](https://doi.org/10.1145/3487918)

**Against, or small effects**
- [ES/NE] Study of 50,000 small nets: under a sudden physics change, *co-evolving* plasticity was slightly worse than none (0.775 vs 0.786; not significant after correction) and converged 3x slower. Harm rates reached 42% to 48.5% in the more competent nets. Weakening rules (anti-Hebbian) beat strengthening ones (Cohen's d 0.53-0.64). Weight decay of 0.01 cut harm by 3-8x — [Medvid, GECCO 2026](https://arxiv.org/html/2604.03386v2)
- [ES/NE] NEAT with online plasticity vs NEAT, 30 seeds: BipedalWalker 173 vs 147; Hopper 1,333-1,380 vs 1,348; LunarLander 306-310 vs 306. PPO and SAC stayed ahead on Hopper and BipedalWalker — [IJCAI 2026](https://ijcai.org/proceedings/2026/0703.pdf)
- [ES/NE] A genetic algorithm with Oja's rule did worse than the same algorithm without it at every size on a memory task — [Qu et al. 2026](https://doi.org/10.64898/2026.07.09.737022)
- [grad] Backpropamine: neuromodulated plasticity improved language-model perplexity from 104.26 to 102.48 (4.8M parameters) and 62.48 to 61.44 (24.2M). Real but small. Larger gains appear only on toy maze and cue tasks — [Miconi et al., ICLR 2019](https://arxiv.org/abs/2002.10585)

### Inferences
- Use a hybrid: evolved starting weights *plus* per-neuron rules, a decay term and max-normalisation. This avoids the clumsy first seconds of a random start, which matter in a 60-second match. I found no source testing this exact hybrid with ES.
- Plasticity could also break the "three identical cars" problem, since the same genome diverges with experience. The evidence is for body modules, not teammates.
- Always run the cheap control: the same fixed net trained with input noise and randomly disabled parts. If it matches the plastic crew, plasticity is only a visual feature.

### Gaps
- No modern (post-2010) test of evolved Hebbian rules in a competitive team game was found.
- Fast-weights models were not checked separately.

## 3. Structure: growing networks, and one small brain per body part

### Takeaway
One shared mini-brain per body part, talking through a central hub, is the best structural match for modular bodies. It handles added and lost parts by design. Expect better robustness, not better peak strength, and little gain with four or fewer parts. Growing networks (developmental programs, HyperNEAT, cellular automata) are not ready for this job.

### Cited Findings

**One net per part**
- [grad] Shared Modular Policies: one small net reused at every joint with two-way messages controlled many bodies and transferred to unseen ones without retraining. One-way messages were much worse — [Huang et al., ICML 2020](http://proceedings.mlr.press/v119/huang20d/huang20d.pdf)
- [grad] The body's wiring diagram is not what helps. A hub ("star") layout matched the true body layout; a chain ("line") was worse because messages degrade over hops. An attention version clearly beat message passing in training — [Kurin et al., ICLR 2021](https://arxiv.org/abs/2010.01856)
- [grad] Generalisation is noisy and the ranking is unstable across papers. On walker-6, SMP scored 729±136 in [Kurin et al.](https://arxiv.org/abs/2010.01856) but 1,424±76 in [GCNT, IJCAI 2025](https://ijcai.org/proceedings/2025/972)
- [grad] Telling the controller about its body is essential for transformer controllers: MetaMorph without body information failed to control diverse robots — [Gupta et al., ICLR 2022](https://arxiv.org/pdf/2203.11931)
- [grad] DMAP (a controller per joint, with attention over sensors) matched an "oracle" that was told its body shape in nearly every case, on bodies varying up to 50%. Removing the body encoding cost about 50% on Hopper and Walker. Half a second of history was enough to infer body shape — [Chiappa et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/f0fae49cdfab57c41c30c9b0244093cb-Paper-Conference.pdf)
- [ES/NE] The Sensory Neuron as a Transformer: one identical small net per input channel, pooled by attention, trained with CMA-ES/ES on cart-pole, Ant and CarRacing. It tolerates shuffled, extra or noisy inputs without retraining. The cost is slightly lower base score, because each unit needs a few steps to work out what it is sensing — [Tang & Ha, NeurIPS 2021](https://attentionneuron.github.io/)

**Decentralised ("octopus") control**
- [grad] Per-leg controllers reached the same final score as a central one, but learned faster: return 1,000 after 1.2M steps vs 3.5M for the best central runs. An intermediate design using only neighbouring legs' information generalised best to rough ground — [Schilling et al. 2021](https://doi.org/10.1016/j.neunet.2021.09.017)
- [grad] Soft arm, central vs distributed: no significant benefit with 4 or fewer sections, and central was better with 2 or fewer. With 8 sections and one failed actuator, distributed succeeded 94% vs 10% — [arXiv 2511.02192, 2026](https://arxiv.org/html/2511.02192v2)

**Growing and indirect encodings**
- [ES/NE] Neural Developmental Programs solved CartPole (500) but not LunarLander: 116±124 with 868 parameters, against a solved mark of 200 — [Najarro et al. 2023](https://arxiv.org/pdf/2307.08197)
- [ES/NE] Lifelong NDP needed 10,000 generations of 128 candidates for CartPole, Acrobot and Pendulum, and solved Pendulum only in a few runs — [Plantec et al. 2024](https://arxiv.org/html/2406.09787)
- [ES/NE] HyperNCA: 314 parameters grew a quadruped policy scoring 1,192. A plain hypernetwork with 5,280 parameters scored over 1,400 — [Najarro et al. 2022](https://arxiv.org/html/2204.11674v1)
- [ES/NE] NEAT with GRU nodes beat a hand-made navigation algorithm in 10 of 20 runs vs 3 of 20 for plain NEAT — [Butterworth et al. 2019](https://arxiv.org/abs/1904.06239)
- [grad] Sakana's Petri Dish NCA has competing cellular automata, but on a grid and learning by gradient descent. It is not a vehicle controller — [Petri Dish NCAs, Oct 2025](https://pub.sakana.ai/pdnca/)

### Inferences
- BUMP knows each part's state exactly. Feeding part type, position, angle, health and switch state directly is cheaper than making the brain infer its body, and equals the "oracle" case.
- Suggested layout: the existing attention and memory act as the hub. Each part runs the same small net on its own state, its local contact and a hub message, then outputs its own command. Parameters stay constant as parts are added.
- A cheaper alternative for *every* crew is to add body parts as a new token type in the existing attention. Part-level *commands* still need a per-part output.

### Gaps
- No evolved, competitive test of per-part controllers was found.
- I did not check NerveNet or ES-HyperNEAT directly. HyperNEAT's poor record is covered in the earlier notes.

## 4. Teams and signals: why the three cars act alike, and why the light means nothing

### Takeaway
Both failures are expected from the published evidence. A one-hot seat ID on a shared net is known to be a weak way to get roles. Small per-seat weight changes plus an enforced minimum difference work better. The light is free, visible to rivals, and mostly tells crewmates what they can already see, which are the conditions under which signals vanish or go constant.

### Cited Findings

**Getting different roles**
- [grad] In a pure specialisation game, shared net + one-hot ID scored 0.64 with 2 agents and 0.40 with 4, vs 0.88 and 0.74 for separate nets. In a pure *synchronisation* game the ordering reverses: fully shared nets scored 1.00, separate nets 0.83 and 0.32. Generating per-agent weights from the ID (a hypernetwork) matched separate nets on role-splitting tasks — [HyperMARL, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/file/a647405740b28a61311ac9cff28772e5-Paper-Conference.pdf). On its robot tasks the gain was large in one (Humanoid 6,544 vs 566) and within noise in three.
- [grad] LoRASA adds low-rank per-agent changes to a shared policy. Rank 8 was the sweet spot; rank 4 was sometimes too small, and 16-64 slower or overfitted. It works best when added **after the shared policy is competent but before it plateaus** — [arXiv 2502.05573](https://arxiv.org/html/2502.05573) (preprint; it reports curves, not a results table)
- [grad] DiCo forces a set amount of behavioural difference by rescaling per-agent deviations, with no extra loss. In 2-chasers-vs-1 tag, unforced agents all chased the target. Doubling the forced diversity (0.3 to 0.6) almost doubled reward and produced marking and pincer moves — [Bettini et al., ICML 2024](https://proceedings.mlr.press/v235/bettini24a.html)
- [grad] In simulated soccer, same-brain teams converged on everyone chasing the ball. Too little *or* too much diversity hurt. A diverse team won 50.6% of 10,000 matches against a homogeneous one — [Bettini et al.](https://arxiv.org/html/2412.16244v2) (I did not capture the draw and loss split)
- [grad] A one-hot index converged to a worse result than controlled diversity in a task needing opposite actions — [System Neural Diversity, JMLR 2025](http://www.jmlr.org/papers/volume26/24-1477/24-1477.pdf)
- [grad] A May 2026 preprint argues roles should switch on game *events*, not be fixed per agent. It reports about 100% completion on a football task where all four baselines got about 0% — [arXiv 2605.12388](https://arxiv.org/abs/2605.12388). Single source, and the gap is suspiciously clean.
- [ES/NE] Multiagent HyperNEAT encodes a team as one genome with position-in-team as an input to the weight generator. Heterogeneous teams beat homogeneous ones (p<0.001, 20 runs), which "rarely solve" predator-prey at all — [D'Ambrosio et al., AAMAS 2010](https://www.ifaamas.org/Proceedings/aamas2010/pdf/01%20Full%20Papers/15_04_FP_0630.pdf)
- [ES/NE] **Counter-evidence:** where roles bring no benefit, clone teams were up to 70% better than mixed teams in cooperative foraging. Fully separate genomes under team-level selection were inefficient in all three tasks, because credit is hard to assign — [Waibel et al. 2009](https://doi.org/10.1109/tevc.2008.2011741)

**Getting a meaningful signal**
- [ES/NE] Robots with a free blue light: communication evolved readily when teammates were clones and selection was at team level. Two different codes appeared, "light near food" (12 of 20 runs; score 259.6±29.5) and "light near poison" (8 of 20; 197.0±16.8), and neither ever switched to the other — [Floreano et al. 2007](https://www.cell.com/current-biology/fulltext/S0960-9822(07)00928-1)
- [ES/NE] When those who see the light are **competitors**, evolution suppresses it. Emission near food fell from 50% to about 12-15%, and 61.5% of robots never lit near food — [Mitri et al., PNAS 2009](https://www.pnas.org/doi/10.1073/pnas.0903152106)
- [ES/NE] Two GRU robots with a one-bit signal: given a compass to the food, use of the signal "disappears completely". Without it, three runs gave three outcomes: a real signal, a **permanently-on beacon**, and an unused signal — [Montes-Gonzalez, Oct 2026](https://www.researchgate.net/publication/415568084_The_value_of_information_and_the_emergence_of_communication_in_evolved_e-puck_robots) (single-author preprint, 3 runs per condition)
- [grad] Messages influenced the listener less as it could see more, but **only when the channel was noisy**. With a perfectly reliable speaker, the listener kept relying on messages however much it could see — [Villecroze & Moulin-Frier 2020](https://hal.science/hal-03100681). So full visibility does not always kill a signal; it removes the *need* for one.
- [grad] Rewarding varied messages (positive signalling) and reactions to them (positive listening) raised successful runs from 0 of 50 to 100% in a simple task, and from 28% to 94% in Treasure Hunt, where one agent can see the treasure but only the other can reach it — [Eccles et al., NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/fe5e7cb609bdbe6d62449d61849c38b0-Paper.pdf)
- [grad] A signal that correlates with behaviour may still do nothing. Scrambling the messages left the correlation unchanged, so only an intervention test counts — [Lowe et al. 2019](https://arxiv.org/abs/1903.05168v1)

### Inferences
- BUMP has two of the right conditions (clones, crew-level fitness) but lacks the third, private information. Sight range is 34 in an arena of radius 30, blocked only by walls (project source). The light costs nothing and rivals receive it too.
- A light that is on 85-99% of the time could be a beacon or simply unselected. **Test:** replay matches with the light forced off, forced on, and swapped with one from another match. If crew results do not move, it carries nothing.
- Fixes in order of value: (1) give each seat something others cannot see, such as shorter sight or a scout-only sensor; (2) make the light crew-only, or cost energy, or only a few flashes per match; (3) as a temporary training bonus, reward messages that vary with the situation and change crewmates' actions.
- For roles, use rank-4 to rank-8 per-seat changes on the mixing and output layers. Rank 4 costs about 750 weights per seat. Add them to the current champion from zero. Then hold a minimum behavioural difference, DiCo-style.
- HyperMARL blames conflicting *gradients* for one-hot failure. ES has no per-agent gradients, so that explanation may not apply, though the remedy (separate per-seat weights) still makes sense.
- Roles only pay if the game rewards them. If one tactic is best for all three cars, forced diversity will cost wins.

### Gaps
- No ES-specific test of LoRA, DiCo or signalling bonuses was found.
- I found no number for how much diversity is right for 3-car teams. It must be swept.

## 5. Size, speed and bit-exactness

### Takeaway
All eleven candidate cores gave **identical bits natively on ARM and in WASM** when written with fixed summation order and the `libm` crate. Every alternative is 2.3x to 8x cheaper than the current GRU-64 core. The one thing that broke exactness was the standard library's `tanh`.

### Cited Findings

**[measured]** Rust, single thread, Apple M3 Pro, random (untrained) weights, 200,000 steps, best of 5 natively; WASM with SIMD in Node 26 on the same machine. Every core maps 64 inputs to 5 outputs. Kernel style copies the project's (four accumulators, fixed order, no fused multiply-add). No published source; these are my numbers and were not run on the training VM.

| Core (64 in, 5 out) | Weights | MACs per decision | exp/tanh calls | Native | WASM | Same bits? |
| --- | --- | --- | --- | --- | --- | --- |
| GRU-64 (current) | 25,285 | ~24,900 | 192 | 9.1 µs | 12.4 µs | yes |
| minGRU-64 | 8,645 | ~8,600 | 64 | 3.1 µs | 4.0 µs | yes |
| CfC-32 | 9,477 | ~9,400 | 96 | 3.8 µs | 5.1 µs | yes |
| ALIF spiking-64, 4 substeps | 8,773 | 4,400 + 64 additions per spike | **0** | 2.0 µs | 3.6 µs | yes |
| Plastic RNN-32, per-synapse rule | 7,333 | ~3,200 + 1,024 synapse updates | 32 | 2.5 µs | 4.3 µs | yes |
| Plastic RNN-32, per-neuron rule | 2,373 | ~3,200 + 1,024 synapse updates | 32 | 2.5 µs | 4.2 µs | yes |
| Part modules: 6 parts x shared GRU-16 | 2,757 | ~11,200 | 288 | 4.0 µs | 6.3 µs | yes |
| CTRNN-32, 2 substeps | 3,301 | ~4,300 | 64 | 1.7 µs | 2.2 µs | yes |
| CTM-lite: 32 neurons, memory 8, 2 ticks | 3,525 | ~4,800 | 64 | 2.2 µs | 4.6 µs | yes |
| Diagonal state-space, 32 modes | 4,485 (+4,096 with a mixing layer) | ~4,500 | **0** | 1.3 µs | 1.8 µs | yes |
| Phase (Kuramoto-style), 16 oscillators | 3,269 | ~3,500 | **0** (16 square roots) | 1.1 µs | 2.7 µs | yes |

- [measured] The GRU with Rust's built-in `tanh` instead of `libm::tanhf` gave *different* bits natively vs WASM. This agrees with a game project that found platform maths libraries "differ in the last bit" — [moenarch issue #1109](https://github.com/moenarch-games/mmorpg/issues/1109)
- [measured] The full current brain takes 15.7 µs with 6 visible objects, 26.4 µs with 20 and 36.1 µs with 28, or about 40K, 63K and 77K MACs. The attention front end, not the GRU, is the larger part when many objects are visible.
- Rust guarantees IEEE rounding for `+ - * / sqrt` on 64-bit ARM and x86 and never fuses multiply-adds on its own — [RFC 3514](https://rust-lang.github.io/rfcs/3514-float-semantics.html)
- Relaxed-SIMD multiply-add has no deterministic form in WASM; the result depends on hardware — [relaxed-simd notes](https://github.com/WebAssembly/relaxed-simd/blob/main/proposals/relaxed-simd/Entropy.md)

### Inferences
- **What breaks exactness:** built-in `tanh/exp/sin`, relaxed SIMD, fused multiply-add, changing the number of SIMD lanes in a sum, NaN bits. **How to avoid it:** keep `libm`, or use maths-free forms such as x/(1+|x|) (already used in the embeddings); keep phases as unit (cos, sin) pairs updated by multiplication and square root, never `sin()`.
- Plastic and spiking nets carry tiny differences forward for a whole match, so they need the parity test most. Clamp weights and avoid divide-by-zero in normalisation.
- Brain time probably dominates training. A 60 s match at 15 decisions/s with 9-12 cars is 8,100-10,800 decisions, or about 0.2-0.3 core-seconds at 26 µs. The observed 70-110 matches/s on 32 cores is 0.29-0.46 core-seconds per match. The VM's cores differ from the Mac's, so **profile before relying on this**.
- If that holds, replacing GRU-64 with a 1-4 µs core would cut brain time by about 20-30%. Trimming object tokens could save as much again.
- Search budget matters as much as neuron type. The trainer's default is 40 mirrored pairs, so 80 candidates, for 32,509 weights. Published ES successes at 4K-60K parameters used 200-500 ([Najarro](https://arxiv.org/html/2007.02686v5)), 500 ([Pedersen](https://arxiv.org/abs/2104.07959)) or 1,024 ([Leung](https://arxiv.org/pdf/2503.12406)) candidates per generation. A 10K-weight brain is a better fit for a small population. This may be part of the plateau, but I did not test it.

### Gaps
- Not measured on the training VM, in Firefox or Safari, or with trained weights. Spiking cost depends on firing rate.
- I tested bit-exactness between one ARM chip and one WASM engine, not x86.

## 6. What has been shown in competitive or multi-agent evolution, and what only on toy or supervised tasks?

### Takeaway
Only a few brain types have a real record in *evolved, competitive* settings: small feed-forward and recurrent nets, LSTMs, NEAT, simple Hebbian nets and (thinly) spiking nets. Everything fashionable (CTM, CfC, state-space, AKOrN) has none. No study was found that pits different neuron types against each other in one arena, so BUMP would be doing something new.

### Cited Findings

| Brain type | Evolved at all? | Evolved in a competitive or team task? |
| --- | --- | --- |
| LSTM / RNN | Yes | **Yes.** LSTM with 25 units, OpenAI-ES, predator-prey robots, 75 billion steps, 10 runs per method. Training against a broad current population of 80 beat three archive methods — [Nolfi & Pagliuca 2025](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2024.1470886/full) |
| Small feed-forward | Yes | **Yes.** Slime Volleyball: a very simple self-play genetic algorithm (500,000 games, one CPU, a few hours) beat the PPO agent 3.13±1.51 head-to-head — [slimevolleygym](https://github.com/hardmaru/slimevolleygym/blob/master/TRAINING.md) |
| NEAT / HyperNEAT | Yes | **Yes, small scale.** Four-paddle Pong — [Menon 2021](https://arxiv.org/abs/2105.10907); herbivores vs carnivores, with forgetting problems — [SiKDD 2025](https://doi.org/10.70314/is.2025.sikdd.10); team roles, see question 4 |
| Hebbian plasticity | Yes | **Yes, but old and tiny.** Predator-prey, see question 2 |
| Spiking | Yes | **Thin.** Attackers vs defenders co-evolved into simple nets with complex behaviour — [McCombs et al. 2024](https://doi.org/10.1109/icons62911.2024.00042) [abstract] |
| CTRNN | Yes | Not verified here; strong record on single-agent toy tasks |
| Shared part modules / sensory attention | Yes | No |
| Oscillators / CPG | Yes | No; locomotion only |
| Evolved neurons, random weights | Yes | No |
| Developmental programs, NCA | Yes, toy control | No (Petri Dish NCA competes, but learns by gradient) |
| CfC / liquid | Not found | No; imitation learning and supervised |
| State-space (S5, LRU), unitary RNN | Not found | No; single-agent memory benchmarks with PPO |
| CTM | Not found | No; toy RL with PPO, plus supervised |
| AKOrN | Not found | No; vision and puzzles |

- Splitting one agent's control into separate cooperating nets was what sustained the arms race in 3-predators-vs-2-prey. Single nets stalled — [Rawal et al. 2010](https://nn.cs.utexas.edu/downloads/papers/rawal.cig10.pdf)

### Inferences
- If a crew with an exotic brain loses, the likeliest cause is weak evidence or too little search, not a bug. Say so on screen: "experimental brain".
- Keep one GRU crew as a fixed reference. Without it, nobody can tell whether a new brain is good or the league has just drifted.

### Gaps
- "No" means not found in about 25 searches. It is not proof that no such work exists.

## 7. Shortlist: brains to give each crew

### Takeaway
Run four different crews: **Rewirers** (plastic), **Octopus** (one mini-brain per part), **Sparks** (spiking) and the current **GRU** as the reference. Hold **Pulse** (oscillators) until the bodies have swinging parts. Confidence that they will *look* different is my judgement; no source measured what spectators notice.

### Cited Findings
Weights include the shared 7,224-weight attention front end. Core times are from the table in question 5.

| Candidate | Total weights | Works with ES? | Likely look on screen | Core cost |
| --- | --- | --- | --- | --- |
| **1. Rewirers.** 32-unit recurrent core, evolved starting weights + per-neuron Hebbian rule + decay + max-normalisation | ~10.6K | **High.** Several ES papers, including body damage ([Leung](https://arxiv.org/pdf/2503.12406)) and body-brain co-evolution ([Ferigo](https://doi.org/10.1016/j.neucom.2024.128811)) | Changes habits mid-match; recovers after losing a part; the three cars may drift apart. Show synapses changing colour | 2.5 µs, exact |
| **2. Octopus.** One shared GRU-16 per body part, hub-and-spoke messages | ~10K | **Medium-high.** ES-proven for shared input modules ([Tang & Ha](https://attentionneuron.github.io/)) and body modules ([Ferigo](https://doi.org/10.1016/j.neucom.2024.128811)); per-limb control is mostly gradient evidence | Arms and hooks react on their own; keeps fighting with parts missing. Show each part lighting up as it decides | 4.0 µs at 6 parts, exact |
| **3. Sparks.** 64 adaptive spiking neurons, 4 substeps | ~16K | **Medium.** Evolvable, but plain ES on spiking weights lagged ([Evolving Connectivity](https://proceedings.neurips.cc/paper_files/paper/2023/file/08f9de0232c0b485110237f6e6cf88f1-Paper-Conference.pdf)) and RNNs usually won ([Nadizar](https://doi.org/10.1016/j.asoc.2023.110610)) | Twitchy bursts, sudden turbo and blast; a live spike display is the clearest "different brain" picture | 2.0 µs, no exp/tanh, exact |
| **4. Pulse.** 16 coupled phase oscillators; attention sets their speed and phase | ~10.5K | **Medium-low.** Strong for walking with CMA-ES ([Raffin](https://arxiv.org/html/2310.05808)), untested in combat | Rhythmic swinging and circling. If the roof light *is* the car's phase, the crew could visibly fall into step | 1.1 µs, no exp/tanh, exact |
| **5. Reference.** Current GRU-64, or a slim diagonal state-space core (~16K total) | 32.5K / ~16K | GRU: **proven here.** State-space with ES: **unproven** | Smooth, "ordinary". Least different to watch | 9.1 µs / ~2.5 µs est. |

### Inferences
- **Order to build:** 1, then 2 when modular bodies land, then 3. Try 4 only once parts can swing.
- **Give every crew** the same two upgrades, so the contest is about neurons and not plumbing: body parts as attention tokens, and small per-seat weight changes for roles.
- **Fair contest:** equal candidate-matches per crew, not equal generations; rotate bodies across brains; score each brain over several seeds. Tiny evolved nets fail in most runs (Izquierdo: 10% success or less), so one seed proves nothing.
- **Kill rules:** drop Rewirers' plasticity if a noise-trained fixed net matches it with broken parts. Drop any brain that stays far below the reference after equal search.
- **Check that they really look different:** hide the names and see whether a person, or a simple classifier on the driving traces, can tell the crews apart better than chance.
- **Not recommended as crews:** CTM (similar to an LSTM at best, unproven with ES), CfC (no evolved evidence, costs more than simpler cores), AKOrN (no control evidence), developmental programs (fail LunarLander). Evolving only neurons over random weights is a good low-cost side experiment: 6 numbers per neuron, though it still pays for the full random matrix at run time.

### Gaps
- The hybrid designs in this table (attention front end plus each core) are my combinations. None has been published or trained here.
- "~2.5 µs" for the state-space core with a mixing layer is an estimate; only the version without mixing was measured.
