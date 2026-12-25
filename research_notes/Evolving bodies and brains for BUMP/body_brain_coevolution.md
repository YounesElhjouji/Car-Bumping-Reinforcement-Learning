# Evolving modular bodies together with brains, for a competitive 2D vehicle game

Research current to 25 December 2026. About 25 searches and fetches.

How to read the numbers:
- "(figure)" marks a value transcribed from a chart by the search tool, so treat it as approximate.
- "(abstract)" means I read only the abstract or search extract, not the full paper.
- Anything about BUMP itself is my arithmetic or comes from the project's own files, and sits under Inferences or in the last section.

**Short answer**
1. Use a fixed chassis with a few typed slots (nose, mirrored flanks, tail) holding parts from a small catalogue, each with 2–4 continuous parameters. Skip free-form graphs, voxels and CPPNs.
2. The main risk is documented and large: a new body looks bad because the brain has not adapted, so selection kills it. Without protection, body change can stop after about 1% of a run.
3. Fix it in this order: tell the brain what body it has, train the existing brain on many random bodies *before* evolving any, then give each new body a protected adaptation period.
4. Diversity will not survive on its own. Keep crews as separate lineages, make parts cost something physical, and score bodies against a varied pool.
5. Switching parts get used only when both states pay off in the same match and exploration is forced. Test it by locking the part.

---

## 1. Which genotype encodings give evolvable, diverse, readable bodies on a small budget?

### Takeaway
For small bodies, a direct part list or tree does as well as fancier encodings, and CPPNs do clearly worse. What helps is built-in reuse and mirroring (one gene makes two flanks), not a complicated developmental system.

### Cited Findings

**Direct vs L-system vs CPPN**
- Modular robots, 54,000 evaluations, population 90, 10 runs each: direct encoding and L-system performed the same (p = 0.37). The CPPN converged prematurely and was worse than both (p ≈ 0.0001). In all three, bodies fixated faster than controllers, and the direct encoding kept changing longest — [Veenstra et al. 2019](https://doi.org/10.1145/3319619.3322054)
- 2D virtual creatures, four encodings: again no significant difference between direct and L-system (p > 0.2). Both beat the CPPN and cellular encoding (p < 0.001). The L-system kept the most tree-edit diversity in the population, the direct encoding the least — [Veenstra & Glette 2020](https://doi.org/10.1162/isal_a_00295)
- With at most 5, 10 or 20 modules, a generative encoding was better early (6,250 evaluations). With 20 modules the direct encoding had caught up by 12,500 evaluations. With 10 modules the generative advantage was still significant at 25,000, although the abstract says differences fade over longer runs. The authors suggest starting generative and switching to direct — [Veenstra et al. 2017](https://doi.org/10.1007/978-3-319-55849-3_56)
- Landscape analysis of 2D robots: mutations were accepted 10.5% of the time with the direct tree, 47.7% with the L-system, 33.8% with the CPPN. The direct encoding "struggles to leave local optima"; the CPPN gets stuck in poor ones, and 34% of its results were infeasible — [Thomson et al. 2024](https://arxiv.org/abs/2402.07822)
- Each encoding has a built-in bias that decides what you see. CPPN robots were often "spiders", L-system robots often "snakes", with a more than threefold difference in median speed — [Miras 2021](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2021.672379/full)

**Graphs with reuse (Sims)**
- Sims' genotype is a directed graph of part nodes. Connections carry position, orientation, scale and *reflection*, so one sub-tree can appear as a mirrored pair or a repeated chain. A "terminal-only" flag puts a hand or tail at the end of a chain — [Sims 1994](https://www.karlsims.com/papers/alife94.pdf)
- Bodies stayed small anyway. Sims' published creatures average about 6 segments, and later surveys show no significant growth in size or complexity — [Cheney et al. 2018](https://arxiv.org/abs/1706.06133)
- In a creature-combat project, the best fighter ("The Hedgehog") had a genotype of just two nodes, linked recursively — [O'Kelly & Hsiao 2004](https://doi.org/10.7551/mitpress/1429.003.0020)

**Repetition**
- Hornby's generative representation (100 individuals, 500 generations) gained fitness more than 6 times faster in the first 100 generations, and about twice as fast later. Large mutations succeeded an order of magnitude more often. The non-generative version found better *simple* designs — [Hornby et al. 2003](https://doi.org/10.1109/tra.2003.814502)

**Symmetry**
- RoboGrammar hard-codes symmetry: each leg pair is one branch in the graph. Allowing opposite limbs to differ needed more iterations to reach the same reward — [Zhao et al. 2020](https://dl.acm.org/doi/10.1145/3414685.3417831)
- Searching over symmetry groups (SARD) beat the then state of the art, Transform2Act, on all tasks tested. Three quarters of runs ended in two particular symmetry subgroups, and fixing those beat the plain bilateral symmetries of earlier work on most tasks. So "bilateral" is a good default but not always best — [Dong et al. 2023](http://proceedings.mlr.press/v202/dong23h/dong23h.pdf)
- In freely evolving modular robots, symmetry and fitness were almost uncorrelated within a run, but across runs average symmetry correlated with best fitness (up to 0.49) — [Van de Velde et al. 2019](https://doi.org/10.1007/978-3-030-16692-2_39)

**Voxels**
- A 5×5 voxel body with 7 cell types is a space of 7^25. In a wrestling task every body "species" a later clustering could find was already present in generation 1, and no significant new one appeared afterwards — [GAME, Anne et al. 2025](https://arxiv.org/html/2505.06617v5)

### Inferences
- The catalogue of parts sets the ceiling on what can emerge. The encoding mostly decides how fast search gets there. This supports treating the part list as the most important decision.
- Hox-like segmentation pays when bodies have many repeated parts. With 4–6 slots, one mirrored flank gene captures most of the benefit.
- Typed slots make every genome a valid, drawable car, which matters for readability. Free graphs and CPPNs spend evaluations on broken or shapeless bodies.

### Gaps
- All these comparisons are locomotion. I found no encoding comparison for competitive bodies.
- I found no study that measures how *readable* evolved bodies are to a viewer.

---

## 2. How do you optimise categorical part choices next to ES on continuous weights?

### Takeaway
Continuous body numbers can simply be appended to the ES vector. For part choices there are two proven routes: a probability table per slot with a probability floor, or an outer evolutionary loop over bodies with the brain adapting inside. The outer loop fits better here because it keeps several distinct bodies alive.

### Cited Findings

**Continuous body parameters inside ES**
- Ha appended body dimensions to the policy weights and trained both with one population-based policy gradient (population 192, 16 rollouts each, 96 CPU cores, up to 10,000 generations). On the hard bipedal walker it solved the task in 30% of the original time and scored 335 ± 37 versus 313 ± 53 for the fixed body — [Ha 2019](https://arxiv.org/html/1810.03779v3)
- Rewarding smaller legs drove them to the lower bound (about 25% of original dimensions) on the easy task: 8% of the original leg area. On the hard task the bodies stayed larger, at 27%. Evolution goes straight to whatever limit you set — [Ha 2019](https://arxiv.org/html/1810.03779v3)

**Categorical choices as learned probabilities**
- CatCMA samples continuous variables from a Gaussian and categories from a probability table per slot, then shifts each table toward the choices of the better samples — [Hamano et al. 2024](https://arxiv.org/html/2405.09962)
- Without a floor, an option whose probability drops too low is never sampled again and search stalls. The recommended floor is (1 − 0.73^(1/N)) / (K − 1) for N slots with K options. The basic learning rate is 1 / (N(K − 1)) — [Hamano et al. 2024](https://arxiv.org/html/2405.09962)
- If the continuous part converges before the categories are settled, performance degrades on problems where the two interact — [Hamano et al. 2024](https://arxiv.org/html/2405.09962). Follow-ups propose warm-starting ([2025](https://arxiv.org/html/2504.00491), abstract) and splitting into two levels ([Ong et al. 2026](https://arxiv.org/abs/2606.12885), abstract)

**A distribution over bodies with one shared, body-aware brain**
- Schaff et al. keep a mixture of Gaussians over designs and one policy that is told the design. They freeze the design distribution during a warm-up, then halve the number of mixture components at intervals — [Schaff et al. 2019](https://arxiv.org/html/1801.01432v3)
- N-LIMB does the same with a grammar of discrete parts. It holds the design distribution fixed for the first 100M steps, by which point the shared controller reaches up to 80% of individually trained controllers. Only then does it move the designs — [Schaff & Walter 2022](https://arxiv.org/abs/2207.11773)
- Both methods end on a *single* design by construction — [Schaff et al. 2019](https://arxiv.org/html/1801.01432v3), [Schaff & Walter 2022](https://arxiv.org/abs/2207.11773)

**Outer evolution, inner learning**
- DERL runs small asynchronous tournaments of 4: the best is copied and mutated, the child learns from scratch, and the oldest die. It used population 576, about 4,000 bodies, 5M steps per body, 1,152 CPUs and under 16 hours — [Gupta et al. 2021](https://www.nature.com/articles/s41467-021-25874-z)
- The ratio of body to brain mutations hardly matters by itself. Ratios from 1:99 to 99:1 did not fix premature convergence in preliminary trials — [Cheney et al. 2018](https://arxiv.org/abs/1706.06133)

**A caveat about evolution**
- With equal environment interactions, RL-based co-design (BodyGen, Transform2Act) clearly beat an evolutionary baseline (NGE). BodyGen reports a 60% average gain over the strongest baseline — [BodyGen, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/66dab70dc633f6d58bada2d4e49aa58d-Paper-Conference.pdf)

### Inferences
- For 5 slots with 8 options, the CatCMA floor works out to 0.87% per option, so each slot shows a non-favourite part about 6% of the time.
- A probability table per crew tends toward one body per crew. An outer loop with a small "garage" of bodies keeps alternatives alive, which suits both the diversity goal and the family tree the owner likes.
- Evolution's sample inefficiency matters less here: simulation is cheap and body evaluation can reuse a shared brain.

### Gaps
- I found no published test of categorical distributions combined with a 30k-weight ES network in a competitive game.
- I did not research population-based training or bandits for body choice specifically. A bandit over the garage is a reasonable idea, not an evidenced one.

---

## 3. The co-adaptation problem: how bad is it, and what fixes it?

### Takeaway
It is the best-documented failure in the field. Four fixes have measured benefits: protecting new bodies, letting them learn before judging them, body-aware shared brains, and periodically spreading a generalist brain. None fully solves it.

### Cited Findings

**How bad it is**
- Without protection, best fitness reached 99.6% of its final value by generation 1,000 of 5,000 in a typical run, and large body changes were absent after generation 50 — [Cheney et al. 2018](https://arxiv.org/abs/1706.06133)
- The clearest evidence trained controllers for *all* 1,305,840 bodies in a design space, then watched evolution search it. Near-optimal bodies were found in 7 of 100 runs (age-fitness evolution) and 13 of 100 (MAP-Elites). Some runs stopped one mutation away from a better body — [Mertan & Cheney 2025, revised 2026](https://arxiv.org/abs/2508.17464)
- The mechanism: freshly mutated bodies score worse than their true potential, so promising ones are eliminated at high rates — [same paper](https://arxiv.org/abs/2508.17464)
- The bodies are the weak point, not the brains. Retraining a controller from scratch on the evolved bodies gave no gain (all p > 0.44), while bodies evolved under a *fixed* controller were better in 3 of 4 settings — [Mertan & Cheney 2024](https://arxiv.org/abs/2402.09231)
- Joint evolution also has an upside: it reached body–controller pairs that optimising the controller alone on a fixed body could not — [Mertan & Cheney 2025](https://arxiv.org/abs/2508.17464)

**Fixes and measured effects**

| Fix | Result | Source |
|---|---|---|
| Morphological innovation protection: a mutated body competes only with bodies that have had no more adaptation time | Distance 21.7 → 32.0 voxels (+47%, p = 6×10⁻⁶). Children overtaking parents: 1.4 → 76.7 per run | [Cheney et al. 2018](https://arxiv.org/abs/1706.06133) |
| The same protection applied to brain mutations (control) | 22.0 voxels, no significant gain (p = 0.24) | [Cheney et al. 2018](https://arxiv.org/abs/1706.06133) |
| Learning in infancy, and infants may already reproduce (TOL+IF) | Best fitness 23.0, vs 16.7 for innovation protection, 13.2 for learning without infant fertility, 6.3 for no learning. Diversity 7.2 vs 3.2, 3.8 and 1.6 | [Di Matteo et al. 2025](https://doi.org/10.1145/3712256.3726382) |
| "Pollination": periodically replace brains with one distilled from the whole archive | Relative fitness after a body mutation ~0.51 → ~0.57 (figure). More migrations and better quality-diversity scores | [Mertan & Cheney 2025b](https://arxiv.org/abs/2504.06523) |
| Offspring reuse the parent's controller samples (Lamarckian) | Re-evaluating the parent's best samples worked best; reusing them without re-evaluation also beat no inheritance overall. Helps mainly when child resembles parent | [2026 preprint](https://arxiv.org/html/2601.03813) |

- Limits of inheritance: it beat Darwinian evolution on pure task performance (p = 0.039). With added pressure for novel bodies the advantage vanished (p = 0.136), because children stopped resembling parents — [Muff et al. 2026](https://arxiv.org/abs/2604.15854)

**Body-aware universal controllers**
- MetaMorph (a transformer over body parts, 100 training bodies) was 5× more sample-efficient than separate networks. On unseen bodies it needed 2–3× less fine-tuning than starting from scratch — [Gupta et al. 2022](https://arxiv.org/abs/2203.11931)
- Removing the body description collapsed zero-shot reward from about 2,700 to about 300 on flat terrain (figure). Changes in joint *angle* were the hardest to generalise to — [Gupta et al. 2022](https://arxiv.org/abs/2203.11931)
- One policy trained on 15 legged robots transferred "perfectly well" to a withheld quadruped similar to those in training — [Bohlinger et al. 2024](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NicoBohlinger/one_policy_to_run_them_all.pdf)
- LOKI trains one policy per cluster of similar bodies (40 clusters) and uses it as a cheap scorer. It searched 3.12M designs with 4.62B interactions, versus 4,000 designs and 20B for DERL — [Jeon et al. 2025](https://arxiv.org/html/2505.21665)

**Pretraining on many bodies, and a trap**
- Strgar & Kriegman pretrained one controller on over 10 million random bodies, then evolved bodies with it. Co-training body and shared controller *from scratch* caused "diversity collapse": the population converged on whatever the shared brain found easy to steer. A frozen pretrained brain also collapsed — [Strgar & Kriegman 2025](https://arxiv.org/abs/2502.10862)
- Fine-tuning the pretrained brain on the current population each generation *increased* diversity while improving performance. Caveat: this used gradients through a differentiable simulator on 8 H100 GPUs — [Strgar & Kriegman 2025](https://arxiv.org/abs/2502.10862)

**Evolution strategies trained over many bodies**
- Generalists trained with an evolution strategy (xNES) on up to 64 body variants were more robust, at some cost on any single body. When progress stalled, bodies more than one standard deviation below the mean were split off to a second controller — [Triebold & Yaman 2024](https://arxiv.org/html/2309.10201v4)
- How bodies are sampled matters. Sampling mostly from the *edges* of the body range gave the best generalisation to unseen bodies, while introducing variations gradually beat random order on training bodies — [Barba et al. 2024](https://arxiv.org/abs/2407.13965)

**Keeping an existing brain**
- OpenAI Five changed inputs, actions and network size more than 20 times over ten months without restarting. Extra observations can be added so the policy initially behaves identically — [OpenAI 2019](https://arxiv.org/html/1912.06680v1)
- New *actions* are riskier. They annealed new features from 0% to 100% of games. Handing over one new action at once made overall skill drop significantly — [OpenAI 2019](https://arxiv.org/html/1912.06680v1)

### Inferences
- BUMP's brains have only ever seen one body, so today they are specialists. They need a "many bodies" phase before any body is judged with them.
- Part angle is probably the hardest thing for a brain to generalise over, given the MetaMorph result. Feed angles in explicitly, as sine and cosine, and mutate them in small steps.
- One brain per crew, shared by several bodies, is the cheap option. The collapse result says it needs continual fine-tuning on the current bodies, which continuous ES already provides.

### Gaps
- The exhaustive-landscape study tested age-fitness evolution and MAP-Elites. In the parts I read, it did not test morphological innovation protection.
- Every effect size above comes from locomotion with small controllers. None is from a team game with a recurrent network.

---

## 4. Does body diversity collapse, and what prevents it?

### Takeaway
Yes, by default and quickly. Species that compete mainly within themselves preserve diversity best. MAP-Elites preserves variety but does not reliably find a better best body.

### Cited Findings

**Evidence of collapse**
- Populations evolved for novelty first, then switched to speed, lost their novelty within about 25 generations: the median fell to zero with both encodings — [Miras 2021](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2021.672379/full)
- In ordinary single-population evolution, all robots converged to the *maximum allowed size* — [De Carlo et al. 2020](https://doi.org/10.1109/ssci47803.2020.9308433)
- An evolution strategy "does not evolve a population of actually different individuals", but one prototype sampled with noise. ES and a plain GA had the lowest diversity of six algorithms — [Pigozzi et al. 2023](https://dl.acm.org/doi/10.1145/3587101)
- DERL's final population filled only 15 of 40 body clusters by LOKI's measure — [Jeon et al. 2025](https://arxiv.org/html/2505.21665). DERL's own authors describe their results as diverse, crediting small asynchronous tournaments — [Gupta et al. 2021](https://www.nature.com/articles/s41467-021-25874-z)
- Self-play can converge by itself. Across 96 independent runs of evolving Core War programs, *behaviour* became more alike over rounds even though the code did not — [Digital Red Queen 2026](https://arxiv.org/abs/2601.03335)

**What prevented it**
- Speciation on visible traits (size, joints, limbs, proportions) held diversity stable for 200 generations. Species younger than 5 generations had fitness doubled, species older than 35 had it halved, and species with no improvement for 30 generations were removed — [De Carlo et al. 2020](https://doi.org/10.1109/ssci47803.2020.9308433)
- Speciated evolution kept much more diversity than CMA-ES or a GA, and also reached the best fitness. There was no clear trade-off between diversity and performance. The abstract adds that the representation mattered more than the algorithm — [Medvet et al. 2021](https://doi.org/10.1145/3449639.3459315)
- MAP-Elites over body features filled essentially all niches, against about 45% for single-objective search after 100,000 evaluations (figure) — [Nordmoen et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8115726/)
- Sources conflict on whether that variety helps find better bodies. Nordmoen et al. credit it with useful stepping stones. Mertan & Cheney found the best results statistically indistinguishable from age-fitness evolution ([2025](https://arxiv.org/abs/2508.17464)), and that in the best solution's ancestry, moves between niches happen on average in the first ~1% of the search ([2025b](https://arxiv.org/abs/2504.06523))
- LOKI's local competition inside 40 clusters gave the best quality-diversity score, with slightly lower peak fitness than DERL — [Jeon et al. 2025](https://arxiv.org/html/2505.21665)

### Inferences
- Each BUMP crew is one ES lineage, so each will settle on roughly one body idea. Variety must come from having several lineages, several body plans per crew, and roles within a crew.
- "Everyone grew to the size limit" is the default failure for a ramming game. Bigger parts need a physical price such as mass, slower turning, or a wider body that no longer fits a vault mouth.
- A price built into the physics is preferable to a penalty in the fitness score. Ha's result shows a score bonus being pushed straight to its limit.

### Gaps
- I found no controlled study of frequency-dependent selection (rewarding rare bodies) applied to body evolution. It is standard in theory but unproven here.
- Dominated Novelty Search is covered in the project's earlier notes (`research_notes/Frontier ML for BUMP agents/open_ended_qd.md`). I found no use of it on bodies.

---

## 5. What emerges when bodies evolve through competition?

### Takeaway
Competition produces different and stronger bodies than solo training, including bumpers, maces, clamps and hook-like protrusions. The literature is thin, the runs are small, and exploiting weak opponents is a recurring failure.

### Cited Findings
- **Sims 1994** (two creatures compete for a cube; populations around 300; 100 generations plotted). Strategies included pushing the rival away, moving the cube, covering it, and batting it aside with one arm to catch it with the other. Two separate species, each facing the other's best, gave the most interesting results — [Sims 1994](https://www.karlsims.com/papers/alife94.pdf)
- Sims also noted that most creatures behaved the same whatever the opponent did, and suggested that adapting over generations came more easily than evolving individuals that adapt — [Sims 1994](https://www.karlsims.com/papers/alife94.pdf)
- **O'Kelly & Hsiao 2004** is the closest precedent to BUMP. One evolved fighter, "Buggy", rolls at opponents with a front bumper-shield and hits with a mace-like arm. Variety "tended to bottom out" after about 100 generations, with only 40 individuals. Successful creatures often specialised in beating crippled mutants rather than strong peers — [O'Kelly & Hsiao 2004](https://doi.org/10.7551/mitpress/1429.003.0020)
- **Miconi 2008** evolved creatures that trade physical blows, assigning damage by how much each limb contributed to the collision. It reports a wide range of bodies and fighting styles (abstract) — [Miconi 2008](https://dl.acm.org/doi/10.5555/1792694.1792698)
- **CompetEvo 2024** (ant, bug and spider bodies with evolving limb sizes, PPO self-play). Evolved bodies won far more than originals in all six same-species tests. Behaviours included clamping an opponent's leg to flip it and spreading legs to brace. Topology was fixed; only proportions changed — [Huang et al., IJCAI 2024](https://www.ijcai.org/proceedings/2024/0010.pdf)
- **Harada et al. 2025** (2D soft robots, five two-player games). Robots evolved against opponents beat robots evolved alone on dummy versions of the tasks: average reward 1.22 vs −0.36 in sumo, 2.23 vs −1.69 in box pushing. One population evolved **protruding structures that hook into gaps in the terrain to withstand attacks**. Only three trials per task — [Harada et al., ALIFE 2025](https://doi.org/10.1162/isal.a.904)
- The same paper says performance did not rise steadily, and recommends keeping past elites and structurally varied opponents in the pool — [Harada et al. 2025](https://doi.org/10.1162/isal.a.904)
- **GAME 2025** (body-only wrestling, alternating which side evolves). Coevolved bodies beat bodies evolved against a fixed random set (p < 0.001), which had overfitted to weak opponents — [Anne et al. 2025](https://arxiv.org/html/2505.06617v5)
- **HARL-A** shows body matchups create tactics even with fixed bodies. Wheeled rovers learned to target a legged robot's legs, and legged robots learned to drag rovers out of the ring — [Peterson et al.](https://arxiv.org/abs/2510.01264)

### Inferences
- Hooks and shields are within reach of evolution when the world offers something to catch on. Contact geometry has to be real (concave shapes that hold), not a "hook" flag.
- Judge new bodies against strong, varied opponents. Do not count wins against freshly mutated, unadapted bodies.
- Keeping crews as separate breeding lineages matches the setup Sims found most interesting.

### Gaps
- I found no published 3- or 4-sided team game with evolving bodies. BUMP would be new territory, so expect surprises.
- I did not find a Tencent paper on evolving bodies competitively. That lead is unverified.

---

## 6. Do agents learn to use parts that change shape or state during a match?

### Takeaway
Yes, but not reliably. It works when different moments truly need different shapes, and it needs forced exploration and staged training. Abrupt two-state switching is a better first bet than smooth morphing.

### Cited Findings
- **Learning to Reconfigure (ICML 2026)** defines a configuration as which joints are locked and at what angle, then learns when to switch. It travelled 9.81× further than fixed co-designed bodies on courses mixing walking, flying and swimming — [Xiong et al. 2026](https://proceedings.mlr.press/v306/xiong26h.html)
- Its ablations matter more than its headline. Training everything at once in one policy was 9.83× worse than the staged version. Without forced random choices, one task fell from 1.98 to 0.34. Without freezing the angle during warm-up, another fell from 7.37 to 0.33. Rule-based switching was mostly ineffective — [Xiong et al. 2026](https://proceedings.mlr.press/v306/xiong26h.html)
- **Shape-changing soft robot (2021)**: in simulation, freeing shape and orientation as well as control raised top speed 13.6% on flat ground and 78.9% on a slope. Gradual change was *not* advantageous. The best strategy flipped abruptly at a slope of 2.5° — [Shah et al. 2021](https://www.eng.yale.edu/faboratory/publications/journal/2021/Shah%20et%20al.%20-%202021%20-%20A%20soft%20robot%20that%20adapts%20to%20environments%20through%20shape%20change.pdf)
- **DittoGym (ICLR 2024)**: agents learned to change shape several times per episode, such as shrinking to pass a pipe and then growing to open a lid. Only the method that learned coarse control before fine control solved the long multi-stage tasks — [Huang et al. 2024](https://arxiv.org/pdf/2401.13231)
- A quadruped that changes its body shape to suit the terrain showed "substantial performance improvements" over a non-adaptive approach outdoors (abstract) — [Nygaard et al. 2021](https://www.nature.com/articles/s42256-021-00320-3)
- Whether to morph depends on whether the benefit exceeds the cost of changing. For brief encounters, staying put can be better — [Baines et al. 2024](https://www.eng.yale.edu/faboratory/publications/journal/2024/Baines%20-%202024%20-%20Robots%20that%20evolve%20on%20demand.pdf)

### Inferences
- The large multipliers come from tasks built so that one shape cannot succeed. Expect much smaller gains in BUMP unless matches contain phases that favour different shapes. Pushing loot, holding or stealing, and escaping are natural candidates.
- BUMP already has its own evidence that on/off actions get misused. Crews held the blast button down: 74% of cars blasted in the first second. After a 15 s recharge and a 0.7 s stall were added, one crew was still misusing it 4,000 generations later and had learned to time it by 13,500, and another still fires on recharge (project `TODO.md`, "Blasts" section). A transform trigger will probably behave the same way.

### Gaps
- I found no study of state-switching parts in a competitive setting, and none trained with ES.

---

## 7. What is worth knowing from 2025–2026?

### Takeaway
LLMs and diffusion models can propose good bodies in few evaluations, but the evidence is mostly solo locomotion with weak or missing baselines. For a small part catalogue with fast simulation, they solve a problem BUMP does not have.

### Cited Findings
- **Debate2Create (ICML 2026)**: LLM agents debating design and reward gained up to 3.2× on Ant and nearly 9× on Swimmer over default bodies. The body topology is fixed, and every candidate needs its own RL training — [Qiu & Cygan 2026](https://proceedings.mlr.press/v306/qiu26c.html)
- **LASeR (ICLR 2025)**: an LLM as mutation operator on 5×5 voxel robots, 1,000 evaluations per method. Diversity was best on three of four tasks and worst on the hardest one — [Song et al. 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/934eb45b99eff8f16b5cb8e4d3cb5641-Paper-Conference.pdf)
- **RoboMoRe (2025)** reports huge gains in "efficiency", which is fitness divided by volume. Its Half-Cheetah scored 495,374 against 11,975 for the human design, while actual fitness was *lower* (135.7 vs 253.7). The gain there is mostly shrinking the body — [RoboMoRe](https://arxiv.org/html/2506.00276)
- **RoboMorph** acknowledges it has no ordinary evolutionary baseline, so the LLM's contribution is unproven — [RoboMorph](https://arxiv.org/html/2407.08626)
- **Diffusion**: a classifier-guided diffusion model proposing voxel bodies beat traditional and surrogate-assisted evolution on a large benchmark (abstract) — [Liu et al. 2025](https://doi.org/10.1109/tevc.2025.3569723)
- **Still active**: co-design as a leader–follower game between body and control ([Stackelberg PPO, March 2026](https://arxiv.org/abs/2603.15388)) and a shared "gene" driving both body and controller ([September 2026](https://arxiv.org/abs/2609.31329)). I read only the abstracts

### Inferences
- An LLM is more useful offline here, to brainstorm part ideas or name evolved cars, than inside the evolution loop.
- The most transferable recent results are LOKI (a shared policy as a cheap scorer), Strgar & Kriegman (pretrain on many bodies, keep fine-tuning) and Mertan & Cheney (map the landscape).

### Gaps
- Work from the last few months of 2026 is probably under-represented; I ran only a few searches aimed at it.

---

## 8. Recommendations for BUMP

### Takeaway
Build a small slot-based body system, teach the current brains to drive any body, map the design space before evolving in it, then evolve bodies in a slow protected loop on top of the existing ES. Add one switching part early, as a test case.

### Cited Findings
Each recommendation rests on the evidence cited here:
- Direct encodings are adequate for small bodies ([Veenstra 2019](https://doi.org/10.1145/3319619.3322054)), and forced mirroring speeds search ([RoboGrammar](https://dl.acm.org/doi/10.1145/3414685.3417831)).
- Exhaustive mapping of a body space has been done and exposed why search fails ([Mertan & Cheney 2025](https://arxiv.org/abs/2508.17464)).
- Pretraining plus continual fine-tuning kept and increased diversity ([Strgar & Kriegman 2025](https://arxiv.org/abs/2502.10862)).
- Protection gave +47% ([Cheney 2018](https://arxiv.org/abs/1706.06133)), and learning plus infant fertility gave the best fitness and diversity ([Di Matteo 2025](https://doi.org/10.1145/3712256.3726382)).
- Policies survive added inputs, but new actions should be phased in ([OpenAI 2019](https://arxiv.org/html/1912.06680v1)).

### Inferences

**A. The genotype**
- One of about 4 chassis, plus a nose slot, one mirrored flank gene, and a tail slot. Start with about 8 parts per slot, including "empty".
- Each part gets 2–4 bounded numbers: size, mount angle and, for switching parts, a second angle. Allow a rare mutation that breaks the mirror.
- That is 4 × 8 × 8 × 8 = 2,048 part layouts per car, and about 1.4 billion three-car crews. A person can still read each car at a glance.
- Every part must act through its collision shape and mass. Costs should be physical: weight, turning, width, turbo drain.

**B. Map the space before evolving in it**
- 2,048 layouts × 200 matches is about 410,000 matches, or a little over an hour at 100 matches/s. That is cheap enough to repeat after each change to the part list.
- Run it once the brains can drive any body. If one layout wins everywhere, fix the parts, not the algorithm. A good space has different winners against different opponents and on different maps.
- This is the most valuable step given the owner's priority. It tests the *design space* directly.

**C. Keep the brains**
- Append body features to the "self" and "car" inputs with zero starting weights. Behaviour is then exactly unchanged on the old body.
- Roughly 16 self features, 12 per-car features and 2 trigger outputs cost about 800 new weights (+2.5%).
- Do not add parts as new attention tokens at first. Extra tokens take a share of the attention even at zero weight, so behaviour would change.
- Start trigger outputs with a negative bias. Outputs fire above zero, so a plain zero start would make noisy ES candidates flicker the part at random.

**D. Training phases** (500 generations/hour; durations are my estimates and need tuning)
1. *Any-body phase, about 4–8 hours.* Every match uses random bodies, ramping from 0% to 100%. Both halves of an antithetic pair must use the same bodies, or the ES signal is swamped by body differences. Oversample extreme bodies.
2. *Exit test.* On held-out bodies, the shared brain should reach about 80% of a brain tuned to that body, the level N-LIMB reached.
3. *Body evolution.* Each crew keeps a garage of about 4 body plans. ES trains the crew's brain across the whole garage at all times.

**E. The body loop**
- One mutation at a time: change a part, or nudge one number. Never change body and brain rules together.
- A new body enters the garage and plays normal training matches for about 200 generations (~25 minutes) before judgement. It may be copied during that time.
- Then judge it against the incumbent with the same seeds and opponents. Detecting a 5-point difference around a 33% win rate takes about 1,400 matches per body, or 28 seconds for the pair at 100 matches/s. A 3-point difference needs about 3,900 each. (5% significance, 80% power, independent matches; shared seeds should lower this.)
- That allows roughly 50 judged bodies per crew per day, one at a time, or about 200 across four crews. More can overlap inside the garage.
- Tune continuous part numbers inside ES, with their own noise scale and hard limits.

**F. Diversity**
- Never copy bodies between crews, except as a deliberate "extinction and offspring" event, which would also feed the family tree.
- Within a garage, a new body should replace its most similar member, not the weakest.
- Score bodies against current crews, past snapshots and a fixed panel of varied bodies.

**G. Switching parts**
- Start with one two-state part, bumper ↔ hook. Give it a visible swing of about 0.3 s, a lockout after switching, and a real drawback in each state.
- Train it locked in each state first, then unlock it. Force random switches in a small share of training matches so crews discover it.
- **Lock test:** replay matches with the part frozen in each state. If freezing it costs no wins, the crew is not really using it, whatever the video looks like.

**H. What to watch**
- Lock test, body-swap test (does a crew lose when given another's body?), spread of parts in use, bodies replaced per day, and whether body matchups are rock-paper-scissors or one-sided.
- Warning sign: every crew drifting to the largest or heaviest option.

**I. What to skip for now**
- CPPNs, voxels, free-form graphs, an LLM in the loop, and MAP-Elites as the main search.

**Risks**
- Bit-exact replay: store the full body genome with each replay, use the simulator's own trigonometry for part angles, and resolve contacts in a fixed order.
- Speed: collision checks grow with the square of parts per car, so every match rate above may drop. Benchmark a six-part car before committing.
- Collision code assumes one fixed capsule size in many places in `sim/src/world.rs` and `sim/src/heist.rs`. The vault, pit and spawn logic will need review for larger cars.

### Gaps
- No published system combines ES-trained recurrent team brains with evolving modular bodies in 3–4-way matches, as far as I found. Phase lengths, garage size and protection time are informed guesses; run a small pilot first.
- Whether the plateau at generation ~37,600 comes from the fixed bodies is unknown. New bodies change the game and may unlock progress, but no source here proves it.
