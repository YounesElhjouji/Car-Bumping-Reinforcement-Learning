# Compute, cost and deployment infrastructure for next-generation BUMP agents

Research date: 2026-12-22. All prices are USD list prices read from the cited pages in Nov–Dec 2026. Spot and marketplace prices change daily or hourly. "24h" and "week" (168h) totals are my arithmetic on those rates and are **estimates**. They exclude disk, egress and preemption restarts.

BUMP numbers used for feasibility: 12 cars, 60 Hz, 97 inputs and 5 outputs, MLPs of a few thousand params, about 2,700 matches/s on a 32-vCPU n4a Spot VM.

---

## 1. Cloud prices in 2026: CPU VMs and GPUs on GCP, plus Lambda, RunPod and Vast.ai

### Takeaway
On GCP Spot, the current n4a-highcpu-32 costs about **$0.30/h**, which is about **$7/day** or **$51/week**. Only c3d (AMD Genoa, about $0.009 per vCPU-hour) matches n4a ($0.0095 per vCPU-hour) per vCPU. C4A (Axion) Spot is only 40% off, so it costs about 2.4x n4a per vCPU. GPU nodes cost one to two orders of magnitude more than the CPU box: L4 about $0.42–1.04/h Spot, A100 $2.20–3.04/h Spot, H100 about $6.59/GPU-h Spot. Outside GCP, a rented RTX 4090 or 5090 costs about $0.45–1.39/h, but it comes with only 6–9 vCPUs. That matters for a CPU-bound Rust sim.

### Cited Findings

**GCP CPU, us-central1 (Spot from Google's Spot page; on-demand from trackers dated 2026-11-30 and 2026-12-10)**
- n4a-highcpu-32 Spot: $0.304512/h. n4a-highcpu-64 Spot: $0.609024/h. n4a-highcpu tops out at 64 vCPU in the table — [GCP Spot VMs pricing](https://cloud.google.com/spot-vms/pricing)
- n4a-highcpu-32 on-demand: $1.0394/h. n4a-highcpu-64 on-demand: $2.0787/h. Economize shows the n4a-highcpu-32 Spot rate as $0.3375 (−68%), which does not match the official $0.3045. Spot rates are dynamic — [Economize GCP pricing, updated 2026-12-10](https://www.economize.cloud/resources/gcp/pricing/compute-engine/)
- c4a-highcpu-32 Spot $0.722944/h vs on-demand $1.21216/h. c4a-highcpu-72 Spot $1.626624/h vs on-demand $2.72736/h. That is a Spot discount of only **40.4%** — [GCP Spot pricing](https://cloud.google.com/spot-vms/pricing); [CloudQuell Spot CSV](https://cloud.cloudquell.com/gcp/spot/us-central1/data.csv)
- c3d-highcpu Spot: -30 $0.26916, -90 $0.80748, -180 $1.61496, -360 $3.22992 per hour. On-demand: -90 $3.361, -180 $6.723, -360 $13.446 per hour. Discount is 76% — [GCP Spot pricing](https://cloud.google.com/spot-vms/pricing); [CloudQuell, prices as of 2026-11-30](https://cloud.cloudquell.com/gcp/regions/us-central1/)
- Other x86 Spot rates for comparison: c4-highcpu-96 $2.443584/h, n4-highcpu-80 $1.83184/h, c3-highcpu-88 $1.197328/h — [GCP Spot pricing](https://cloud.google.com/spot-vms/pricing)
- Spot preemption in us-central1 as of 2026-12-19: n4a-highcpu-64 was preempted 3.0% over 1 day, n4a-highcpu-16 1.0%, c3d-highcpu-180 4.0%, c3d-highcpu-90 2.0%. All were rated "<5% per day" — [DevZero us-central1 Spot data](https://www.devzero.io/spot-instances/gcp/us-central1)
- GCP says Spot discounts go up to 91% and that "Spot prices… can change up to once every day". The GPU pricing page instead says "up to once every 30 days", so Google's own pages disagree — [GCP Spot pricing](https://cloud.google.com/spot-vms/pricing); [GCP GPU pricing](https://cloud.google.com/products/compute/gpus-pricing)

**GCP GPUs, us-central1 (accelerator-optimized pricing page, read about 2026-12-19)**
- L4: g2-standard-4 (1 L4, 4 vCPU) $0.7068 on-demand / $0.4230 Spot. g2-standard-8 $0.8536 / $0.5108. g2-standard-32 (1 L4, **32 vCPU**, 128 GB) $1.7344 / **$1.0377** — [GCP accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
- A100 40GB: a2-highgpu-1g (12 vCPU) $3.6734 on-demand / $2.2040 Spot. A100 80GB: a2-ultragpu-1g $5.0688 / $3.0411. DWS Flex-start: $2.00 and $2.40 — [same](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
- H100: a3-highgpu-1g (1 H100, 26 vCPU) Spot **$6.5876/h**. a3-highgpu-8g $88.49/h on-demand ($11.06/GPU), $52.70/h Spot ($6.59/GPU), $38.32/h Flex-start — [GCP Spot pricing](https://cloud.google.com/spot-vms/pricing); [gpu.gl GCP tracker, fetched 2026-12-19](https://gpu.gl/provider/google/)
- H200: a3-ultragpu-8g $84.81/h on-demand ($10.60/GPU), $50.87/h Spot ($6.36/GPU). B200: a4-highgpu-8g $43.60/h Spot ($5.45/GPU), $64.44/h Flex-start, on-demand listed as N/A. Both come only as 8-GPU machines — [GCP accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized); [gpu.gl](https://gpu.gl/provider/google/)

**Alternatives (on-demand; RunPod has no Spot tier)**
- RunPod Secure Cloud, updated 2026-12-15: L4 $0.69 (12 vCPU), RTX 4090 $0.89 (**6 vCPU**), RTX 5090 $1.39 (**9 vCPU**), A100 PCIe 80GB $2.09, A100 SXM $2.19, H100 PCIe $2.89, H100 SXM $4.39 (20 vCPU), H200 $5.29, B200 $8.99. RunPod confirms it does not sell Spot or preemptible pods — [RunPod pricing](https://www.runpod.io/pricing)
- RunPod prices rose in late 2026. In October 2026 the H100 SXM was $3.49 (Secure) / $2.69 (Community) and the RTX 5090 $0.99 Secure. The H100 SXM was $3.99 until 12 Nov 2026 — [GPUCostLab, read 2026-10-07](https://gpucostlab.com/gpu-cloud-prices.md); [Aliteq, 2026-12-22](https://aliteq.com/runpod-vs-vast-vs-lambda-cheapest-gpu-cloud)
- Lambda (Dec 2026), per GPU-hour: H100 SXM $4.89 on 1x (26 vCPU) and $4.59 on 8x; H100 PCIe $3.79; A100 40GB $1.99 (30 vCPU); **GH200 96GB $2.59 with 64 vCPU and 432 GiB RAM**; B200 $7.99 on 1x and $7.69 on 8x — [Lambda pricing](https://lambda.com/pricing)
- Vast.ai marketplace, 2026-12-18, "from (typical)" per hour: RTX 4090 $0.41 ($0.45), RTX 5090 $0.39 ($0.64), A100 80GB SXM $0.81 ($1.14), H100 SXM $1.73 ($3.34), H100 PCIe $1.85 ($2.53), B200 $7.00 ($7.81). The typical Vast H100 SXM price swung between $1.92 and $3.34 from November to December 2026 — [Aliteq](https://aliteq.com/runpod-vs-vast-vs-lambda-cheapest-gpu-cloud). Vast's own page showed medians of RTX 4090 $0.45, RTX 5090 $0.60 and H100 SXM $2.00 at a different read time — [Vast.ai pricing](https://vast.ai/pricing)

### Inferences (cost table, my arithmetic, estimates)

| Option | vCPU / GPU | $/h | 24 h | 1 week (168 h) |
|---|---|---|---|---|
| GCP n4a-highcpu-32 Spot (current) | 32 Arm / – | 0.305 | $7.31 | $51 |
| GCP n4a-highcpu-32 on-demand | 32 / – | 1.039 | $24.95 | $175 |
| GCP n4a-highcpu-64 Spot | 64 / – | 0.609 | $14.62 | $102 |
| GCP c4a-highcpu-72 Spot | 72 Arm / – | 1.627 | $39.04 | $273 |
| GCP c3d-highcpu-90 Spot | 90 x86 / – | 0.807 | $19.38 | $136 |
| GCP c3d-highcpu-180 Spot | 180 / – | 1.615 | $38.76 | $271 |
| GCP c3d-highcpu-360 Spot | 360 / – | 3.230 | $77.52 | $543 |
| GCP g2-standard-8 Spot | 8 / 1×L4 | 0.511 | $12.26 | $86 |
| GCP g2-standard-32 Spot | 32 / 1×L4 | 1.038 | $24.91 | $174 |
| GCP a2-highgpu-1g Spot | 12 / 1×A100-40 | 2.204 | $52.90 | $370 |
| GCP a2-ultragpu-1g Spot | 12 / 1×A100-80 | 3.041 | $72.99 | $511 |
| GCP a3-highgpu-1g Spot | 26 / 1×H100 | 6.588 | $158.10 | $1,107 |
| GCP a3-highgpu-8g Spot | 208 / 8×H100 | 52.70 | $1,265 | $8,854 |
| Vast RTX 4090 (typical) | ~? / 1×4090 | 0.45 | $10.80 | $76 |
| Vast RTX 5090 (typical) | ~? / 1×5090 | 0.64 | $15.36 | $108 |
| RunPod RTX 5090 | 9 / 1×5090 | 1.39 | $33.36 | $234 |
| RunPod H100 SXM | 20 / 1×H100 | 4.39 | $105.36 | $738 |
| Lambda GH200 | 64 Arm / 1×GH200 | 2.59 | $62.16 | $435 |
| Lambda H100 SXM (1x) | 26 / 1×H100 | 4.89 | $117.36 | $822 |

- Price per vCPU-hour on Spot: n4a $0.0095, c3d $0.0090, c4a $0.0226, c4 $0.0255. n4a and c3d are the only cheap Spot families. c4a is a poor Spot deal because of its 40% discount. (Unverified, from general knowledge: an Axion vCPU is a full core, while a c3d vCPU is an SMT thread. If so, n4a is cheaper per physical core. Benchmark BUMP on both.)
- For a CPU-bound Rust sim, vCPUs per dollar decide the choice, not the GPU. RunPod and Vast consumer-GPU pods (6–9 vCPU) would cut sim throughput 3–5x compared with the current 32-vCPU box. Two hybrids look good:
  - GCP **g2-standard-32 Spot ($1.04/h)**: the same 32 vCPU plus an L4 learner, for about 3.4x the cost of n4a-32. Its CPUs are x86, not Arm.
  - Lambda **GH200 ($2.59/h)**: 64 Arm cores plus an H100-class GPU, so the same aarch64 build as Axion. Not verified: that Grace and Axion are both Neoverse-V2-class.
- Rough budget envelope for a hobby project (estimate):
  - Neuroevolution or QD on CPU: about $50–550/week, from n4a-32 up to c3d-360.
  - PPO/league RL with a small GPU learner: about $90–240/week (g2-standard-8/32 Spot, Vast 4090/5090, RunPod 5090).
  - A single H100 for a week: about $560–1,100.
  - Anything 8-GPU: about $7k–15k/week, out of hobby range.
- Splitting sim and learner across VMs is probably bad. At 10M agent-steps/s × 97 float32 obs (388 B), the sim produces about 3.9 GB/s of observations. Co-locate the sim and learner on one machine.

### Gaps
- I did not find official on-demand prices for a3-highgpu-1g, or whether 1–4 GPU A3 shapes are Spot/Flex-start-only.
- I did not find GCP's default GPU quota for new or hobby projects. In practice Spot GPU quota often must be requested, but this is unverified.
- I found no BUMP-like benchmark comparing Axion (n4a/c4a) and Genoa (c3d) per vCPU. The owner should measure matches/s/$ directly.
- Vast vCPU counts per offer vary by host. I captured no specific numbers.

---

## 2. Is a GPU useful with a CPU-only Rust sim and a tiny policy? Fast RL library throughput, and when porting the sim to JAX/GPU pays off

### Takeaway
A GPU helps the **learner**, not the sim. Fast libraries such as PufferLib keep sims on CPU (C code, more than 1M steps/s per core) and use one GPU for batched policy inference and PPO updates. Reported end-to-end training is 0.3–1.2M SPS (PufferLib 2.0, RTX 4090), 3–5M SPS (3.0, RTX 5090) and about 20M SPS (4.0, custom CUDA, small nets).

BUMP's Rust sim already produces raw agent-steps at a rate in or above that range on 32 Arm cores. A JAX/GPU port gives 4.5–33x over strong CPU baselines, and only at batches of thousands of environments. It would also break the bit-exact Rust/WASM replay guarantee unless the GPU sim is a separate, non-canonical training sim. A port is not justified for neuroevolution, and probably not for PPO, unless the learner is starved after profiling.

### Cited Findings
- PufferLib 2.0 (RLJ 2025):
  - Ocean environments in C run above 1M steps/s on a single CPU core, some at 10M.
  - PPO trains at 300k–1.2M SPS on one RTX 4090 with MLP-LSTM or CNN-LSTM of 150k–1M params.
  - Techniques: no dynamic allocation, no observation copies (envs write directly into training buffers), and async EnvPool-style double buffering. Native envs "skip the Python loop over agents".
  - [PufferLib 2.0 paper (RLJ)](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_151.pdf); [PufferLib 2.0 blog](https://puffer.ai/blog/2.0/)
- PufferLib 3.0:
  - Small models train at 3–5M SPS on one RTX 5090. Breakout solves in 20–30 s.
  - Largest run: Neural MMO 3 for 640B steps in 3 days 8 hours on 6 RTX 4090s. That is about 2.2M SPS aggregate (my arithmetic).
  - A C "PufferEnv" API lets native envs write observations into shared-memory batches.
  - [RLJ paper versioning note](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_151.pdf); [PufferLib 3.0 blog](https://puffer.ai/blog/3.0/)
- PufferLib 4.0:
  - About 20M SPS on Breakout with a sweep-chosen small architecture, after replacing PyTorch with about 5k lines of CUDA C. It uses cudagraphs, fused kernels and stable bf16.
  - Async rollout workers added about 2M SPS. Pinned-memory observation buffers "roughly halved" CPU→GPU transfer overhead.
  - Training is now "bitwise deterministic by seeding properly". The authors say they could hit 30–40M SPS with huge batches, but that solves more slowly.
  - Smaller nets only became faster once constant overheads were removed.
  - [PufferLib 4.0 engineering blog](https://puffer.ai/blog/engineering-4.0/) (release date not stated in the fetched text)
- In the PufferLib paper, Gymnasium and SB3 multiprocessing "experience significant scaling degradation above 1000 synchronizations per second per core". PufferLib runs many envs per core. Its pooling reached 3–4M SPS on trivial envs (Cartpole, Ocean Squared) vs 82–116k for Gymnasium on a 24-core i9 — [PufferLib paper](https://arxiv.org/html/2406.12905)
- EnvPool peak environment FPS, async plus NUMA:
  - 256-core DGX-A100: Atari 1.07M, MuJoCo 3.13M.
  - 32-core Ryzen 5950X: Atari 200k, MuJoCo 582k.
  - Sample Factory on the same machines: Atari 139k (32-core) and 707k (256-core).
  - [EnvPool benchmark docs](https://envpool.readthedocs.io/en/latest/content/benchmark.html)
- Sample Factory's current release still pins gymnasium<1.0 and numpy<2. EnvPool now treats it as a "historical reference" — [EnvPool benchmark docs](https://envpool.readthedocs.io/en/latest/content/benchmark.html)
- Madrona (GPU batch ECS engine), RTX 4090 vs a 32-thread i9-13900K:
  - HideSeek: 1.9M SPS GPU vs 160k on a strong ECS-CPU baseline (**11x**; 270x vs the reference implementation).
  - Overcooked: 40M vs 1.2M (**33x**). Hanabi: 21M vs 4.1M.
  - Peak needs batches of 32K–128K environments. A naive one-env-per-CUDA-thread port (ECS-GPU) was slower than the CPU baseline.
  - [Madrona thesis (Stanford)](https://stacks.stanford.edu/file/js274bf0548/main-augmented.pdf); [Madrona site](https://madrona-engine.github.io/)
- GPUDrive (Madrona) reaches 2.3M agent-steps/s on an A100 with about 1,000 worlds, 35x Waymax (JAX). Waymax ran out of memory beyond 16 parallel envs because JAX needs worst-case fixed-size tensors. GPUDrive reached 95% success in under 3 minutes of training, more than 200x faster than Nocturne — [Madrona thesis §7.1](https://stacks.stanford.edu/file/js274bf0548/main-augmented.pdf)
- JaxMARL, random actions, 10k envs:
  - MPE Simple Spread 4.0×10^7 SPS vs 8.3×10^4 for the original single env. Overcooked 1.7×10^7. SMAX 2s3z 2.7×10^6.
  - IPPO speedup "12,500x" and QMIX "21,500x per agent", counting 1024 parallel training runs on one GPU.
  - With one env, JAX is slower than the original for MPE (5.5×10^3 vs 8.3×10^4).
  - [JaxMARL (arXiv v6)](https://arxiv.org/html/2311.10090v6)
- Kinetix/Jax2D on an L40S:
  - Engine only: 9.0M SPS vs Box2D's 2.0M (4.5x). Inside an RL loop: 824K vs 24K (**30x**), mostly because everything stays on the GPU.
  - **Box2D is faster than Jax2D below about 1024 environments.**
  - 1B steps of training took 7–14 h on one L40S.
  - [Kinetix paper](https://arxiv.org/pdf/2410.23208)
- Brax reaches millions of steps/s per accelerator (about 10^6 at 10^3 envs) and "hundreds of millions" on TPU v3 pods — [Brax paper](https://arxiv.org/abs/2106.13281)

### Inferences
- BUMP's throughput in agent-steps is 2,700 × (ticks per match) × 12. For a 20-s match (1,200 ticks) that is about 39M agent-steps/s with inference included, already above PufferLib 4.0's 20M SPS learner rate. (The match length is unknown to me; replace it with the real figure.) RL on BUMP would be **learner-bound**, not sim-bound. Decision-rate reduction would cut learner load 2–4x at no sim cost:
  - action repeat (for example, a policy decision every 2–4 ticks, i.e. 15–30 Hz);
  - sampling a subset of agents for training.
- Recommended RL topology, using the existing code:
  - Keep the Rust sim on CPU, stepping many matches per call (see §3).
  - Run the policy forward pass either (a) batched on a co-located GPU through pinned buffers, as PufferLib does, or (b) inside the Rust sim on CPU, as now, shipping only (obs, action, logp, reward) to a GPU learner. Option (b) is IMPALA/Sample-Factory-style and tolerates policy lag.
  - A 1×L4 or 1×4090/5090-class GPU is plenty for policies under about 1M params.
- For neuroevolution, QD (MAP-Elites) and LLM-driven program search, there is no gradient step, so a GPU adds little. More CPU cores (n4a-64, c3d-180/360) scale linearly. This is an inference from the architecture, not a cited benchmark.
- Port to JAX/Madrona only if all of the following hold:
  - the learner is still starved after profiling and batching;
  - you need more than about 10^4 simultaneous matches;
  - you accept a non-canonical training sim whose policies must be re-validated or fine-tuned in the Rust sim. GPU and XLA float behaviour (FMA contraction, reduction order) will not match the Rust/WASM bits.

  The reported 11–33x gains are against strong 32-thread CPU baselines, and BUMP already is one. Expect roughly a 10x ceiling for many weeks of engineering, plus loss of determinism parity.
- PufferLib's "bitwise deterministic training" in 4.0 shows learner-side reproducibility is achievable with custom kernels. It is still separate from cross-platform replay determinism.

### Gaps
- I found no published benchmark of PufferLib or PPO on an L4 specifically. L4 vs 4090 throughput for small-MLP PPO is unknown.
- PufferLib 4.0's exact release date and supported-hardware list were not in the fetched text.
- I found no RL library with a first-party Rust env binding in PufferLib or Sample Factory. Bindings would go through PyO3 or a C ABI shim.

---

## 3. Bridging a Rust sim to Python RL (PyO3/maturin, zero-copy, Gymnasium/PettingZoo, batching)

### Takeaway
Use a **batched "step N matches × 12 agents" call** in which Rust writes into preallocated, Python-owned numpy or pinned-torch buffers. Release the GIL during the call (`py.detach`) and parallelise with rayon, with one RNG per match so parallelism never changes results. Do not expose a per-agent PettingZoo dict API in the hot loop. Flatten agents into the batch dimension, and handle autoreset and final-observation semantics explicitly.

### Cited Findings
- PyO3 notes:
  - `Python::detach` (formerly `allow_threads`) releases the GIL during long Rust work.
  - Free-threaded Python is supported since 3.14.
  - Always call `detach` when spawning rayon workers. Otherwise a rayon worker that needs the GIL deadlocks against the holder.
  - [PyO3 parallelism guide](https://pyo3.rs/main/parallelism)
- rust-numpy 0.30 (needs Rust ≥1.85, Python ≥3.9) offers zero-copy `PyReadonlyArray` views and `as_array_mut` for in-place writes into numpy arrays — [rust-numpy](https://github.com/PyO3/rust-numpy)
- A real Rust/PyO3 game env (flybrain) states that a one-`step()`-per-call API lets FFI overhead "eat the whole Rust advantage" and end up slower than Node. Its design:
  - one call advances N arenas in parallel with rayon under `py.detach`;
  - each env has its own RNG, so rayon does not change results (verified by a same-seed test);
  - the action packing is identical to the WASM binding and the replay log.
  It also flags the pitfall of losing the final observation on auto-reset, which PPO bootstrapping needs — [flybrain python.rs](https://github.com/jhongdlp/flybrain/blob/main/engine/src/python.rs)
- ruxla (Rust VecEnv):
  - `step_into` writes flat f32 observations, rewards, terminations, truncations and `final_obs` into caller-owned buffers, including pinned PyTorch tensors.
  - A dedicated worker pool with spinning workers, defaulting to physical cores only, because SMT siblings slow spinning workers.
  - [ruxla docs](https://ymgaq.github.io/ruxla/docs/guide/native-vecenv/)
- weiss-sim (Rust card-game sim, PyO3 and maturin):
  - "Rust core is already extremely fast; Python-side overhead can dominate".
  - Use into-buffer APIs (`step_into`, `reset_into`) with preallocated buffers, a rayon EnvPool that releases the GIL, and versioned observation and action encodings for replays.
  - [weiss-sim on PyPI](https://pypi.org/project/weiss-sim/0.2.0/)
- murk exposes a `BatchedEngine` that steps N worlds and extracts observations "in one call with a single GIL release", behind an SB3-compatible `BatchedVecEnv` — [murk](https://github.com/tachyon-beep/murk). rlox follows the "Polars pattern" (Rust data plane, Python control plane) and claims 2.7M steps/s on CartPole at 512 envs. That is a project claim, not independently verified — [rlox](https://github.com/wojciechkpl/rlox)
- PettingZoo's `ParallelEnv.step(actions: dict)` returns five dicts keyed by agent ID (observations, rewards, terminations, truncations, infos) — [PettingZoo Parallel API](https://pettingzoo.farama.org/api/parallel/)
- Gymnasium ≥1.1 vector envs have three autoreset modes:
  - **NEXT_STEP (default):** the step after an episode ends returns the reset observation with reward 0 and ignores the action, so training must mask that transition.
  - **SAME_STEP:** the final observation is in `info["final_obs"]`.
  - **DISABLED.**

  "A training algorithm written for one mode won't sample correctly from a vector environment using another." Some observation wrappers (`NormalizeObservation`, `TransformObservation`) did not support SAME_STEP in v1.1 — [Gymnasium autoreset docs](https://gymnasium.farama.org/main/api/vector/autoreset/); [Farama blog](https://farama.org/Vector-Autoreset-Mode)
- PufferLib native envs receive a pointer into shared memory and write observations directly into it, so they are immediately available on the main process — [PufferLib 2.0 blog](https://puffer.ai/blog/2.0/)

### Inferences
- Suggested BUMP API: `VecArena(n_matches, seed)` with `step_into(actions[u8/f32; n×12×5], obs[f32; n×12×97], rew[n×12], done[n], final_obs…)`.
  - Rust fills buffers in place under `py.detach` with `par_chunks_mut`.
  - Agents are flattened into rows (n×12), PufferLib-style. A PettingZoo `ParallelEnv` wrapper can exist for debugging only.
  - Use SAME_STEP-style semantics with an explicit `final_obs`, or make match ends synchronous: all 12 agents end together and the match resets as a unit. That removes most autoreset bookkeeping.
- Self-play and league: actions for each match's 12 seats can come from different policies, such as the current learner, past snapshots or evolved genomes. That is easiest if Rust accepts a per-seat `policy_id` and runs frozen-opponent MLPs natively in Rust. Only learner seats then go to Python/GPU, which also reduces learner load.
- Reuse the WASM replay encoding (seed + genome/weights hash + per-tick action log) in the Python binding, so any training rollout can be replayed bit-exactly in the browser. Several of the cited projects do this.
- Build the Linux aarch64 wheel with maturin on the n4a box. The same crate builds the native PyO3 module and the WASM module, keeping one numeric code path.

### Gaps
- I found no published per-call overhead numbers for PyO3 (µs per FFI crossing). The batching advice is qualitative, from project docs.
- I found no maintained, general Rust→PufferLib adapter. Integration would use PufferLib's C PufferEnv API through a Rust C-ABI shim, or plain Gymnasium VectorEnv.

---

## 4. Policy inference in the browser: inside the Rust/WASM sim or ONNX Runtime Web/WebGPU/TF.js; size limits for 12 agents × 60 Hz; WASM SIMD

### Takeaway
Keep inference **inside the Rust/WASM sim with hand-written matmul**. It is the only option that keeps replays canonical, it adds no runtime (ORT Web is 13 MB stock), and at BUMP's scale (720 forward passes/s) it is trivially fast. WebGPU is the wrong tool: about 25–70 µs per dispatch plus readback sync, and real measurements show it 10–35x slower than WASM for small models. On a laptop budget of about 1–2 ms per tick, a deterministic WASM MLP can be roughly **100k–1M params**. Transformers over 12 car tokens are limited to about 25k–100k params per agent. These are estimates.

### Cited Findings
- TF.js WASM backend via XNNPACK: SIMD gives a "1.7–4.5x" speedup over plain WASM and multithreading another 1.8–2.9x — [TensorFlow blog, 2020](https://blog.tensorflow.org/2020/09/supercharging-tensorflowjs-webassembly.html)
- TF.js measured latencies:
  - MobileNetV2 (3.5M params, about 300M MACs) on a ThinkPad X1: plain WASM 122.7 ms, WASM+SIMD 34.6 ms, SIMD+threads 12.4 ms.
  - Face detector (0.1M params, about 20M MACs) on desktop Linux: WASM 12.6 ms, SIMD 8.0 ms, SIMD+threads 6.2 ms.
  - [tfjs-backend-wasm README](https://github.com/tensorflow/tfjs/blob/master/tfjs-backend-wasm/README.md)
- In-browser inference averaged 16.9x slower on CPU than native across 50 PCs. Causes:
  - 128-bit WASM SIMD vs AVX2/AVX-512 (up to 4x);
  - no FMA in (non-relaxed) WASM (up to 2x);
  - VM overhead (up to 2.5x);
  - browser thread contention.

  SIMD cut latency 49–51% and threads 11–31%; both together cut about 64% — [Anatomizing DL inference in browsers (TOSEM 2025)](https://dl.acm.org/doi/full/10.1145/3688843)
- WASM vs native on SPEC CPU: 45% (Firefox) to 55% (Chrome) slower on average, with peaks of 2.08–2.5x — [Jangda et al., USENIX ATC 2019](https://www.usenix.org/conference/atc19/presentation/jangda)
- WebGPU per-dispatch API cost:
  - 24–36 µs on desktop Vulkan; 32.8 µs in Chrome on Linux; 31.7 µs in Safari on M2; 59–67 µs on laptop and Windows Chrome.
  - Firefox about 1,040 µs, consistent with rate limiting.
  - A single dispatch with sync costs about 250–3,100 µs.
  - [Maczan 2026, WebGPU dispatch overhead](https://arxiv.org/abs/2604.02344)
- A 456K-param fp32 model measured in a browser library:
  - stock onnxruntime-web: 13 MB WASM, about 10 ms;
  - WebGPU backend: about 358 ms ("35x slower, per-dispatch overhead on a small graph");
  - tract (pure Rust → WASM): 4.1 MB, about 104 ms;
  - custom minimal ORT build: 1.5 MB, about 11 ms.

  INT8 quantization doubled WASM latency on that small model — [Scanic ML docs (2026-11)](https://marquaye.github.io/scanic/guide/ml-detection)
- A 22M-param embedding model ran about 9.6x faster on WASM than on WebGPU in transformers.js, attributed to fixed per-call overhead — [transformers.js issue #1750](https://github.com/huggingface/transformers.js/issues/1750). ORT's own docs recommend the default WASM EP for "very lightweight models" — [ORT WebGPU tutorial](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html)
- tract gained a WASM SIMD f32 matmul kernel: 1.6x faster than baseline under wasmtime. Rust auto-vectorization alone gave only 1.05x — [tract PR #1420](https://github.com/sonos/tract/pull/1420)
- On native x86, a stable-Rust f32 dot product is about 8x slower than a reassociated or vectorized one (84 µs vs 10 µs for 100k elements), because rustc cannot reorder float adds — [rust-lang libs-team ACP #532](https://github.com/rust-lang/libs-team/issues/532)

### Inferences
Compute budget, all estimates:
- 12 agents × 60 Hz = 720 forward passes/s. A dense MLP costs about 1 MAC per parameter per forward pass.
- Today's few-thousand-param MLP is about 2–5M MAC/s, which is negligible.
- From TF.js plain-WASM figures (about 1.6–2.4 GMAC/s single-thread scalar) and WASM+SIMD (about 2.5–8.7 GMAC/s):
  - A **1 ms/tick** inference budget (6% of a 16.7 ms frame) gives about 60M MAC/s, or about 80k MACs per pass at scalar speed.
  - **2 ms/tick** with deterministic SIMD-across-outputs gives about 0.5–1M MACs per pass.
  - So: MLPs of about 100k–1M params are fine on a mid-range laptop.
  - A transformer over 12 entity tokens costs about 12× its params per pass (plus attention), so about 25k–100k params.
  - Main-thread rendering contention (cited above) argues for running the sim in a Web Worker.
- Replay seeking is the hidden cost. Replays rebuild state from seed, so jumping to minute 3 re-simulates 10,800 ticks × 12 inferences. With a 300k-MAC policy that is about 39 GMAC, or about 15–20 s of scalar WASM. Store periodic state snapshots ("keyframes") in the replay, or cap policy size for fast scrubbing.
- Pure-Rust options compared:
  - A **hand-written** dense-layer kernel is a few hundred lines and fully controls operation order. This is the recommended path.
  - tract, candle and burn add MBs and their own kernel selection, which may change summation order by target.
  - Use frameworks only for offline weight conversion. Ship weights as a raw f32 or int8 blob versioned alongside the arena revision.
- ORT Web, TF.js and WebGPU pick kernels by hardware (XNNPACK, MLAS, GPU shaders), so outputs can differ across user machines. They are unsuitable for canonical replays (see §5), even if fast enough.

### Gaps
- I found no direct, current benchmarks of candle or burn WASM for tiny MLPs.
- I found no measured GMAC/s for hand-written Rust WASM SIMD128 dense layers. The figures above are extrapolated from TF.js/XNNPACK numbers, which also use multithreading and possibly relaxed SIMD.
- Safari's and Firefox's WASM SIMD performance relative to Chrome for this workload is unmeasured here.

---

## 5. Determinism: bit-identical float results across native x86/ARM and WASM, and making a PyTorch-trained policy replay exactly

### Takeaway
Yes, if done carefully. Scalar and **non-relaxed** SIMD f32 arithmetic is IEEE-754 round-to-nearest with no flush-to-zero on x86-64, AArch64 and WASM, and Rust/LLVM will not fuse or reorder float ops without explicit fast-math. Rapier ships bit-exact cross-platform physics, native and WASM, on that basis.

The rules:
- one summation order;
- no FMA (`mul_add`) and no relaxed-SIMD;
- no `algebraic`/fast-math intrinsics;
- libm for transcendentals;
- no NaNs reaching state or hashes.

PyTorch's own numbers will not match bit-for-bit. Treat the **Rust kernel as the canonical policy**: export weights, run inference only in Rust (native and WASM), and validate with native↔WASM digests. Fixed-point or int8 is optional. It is portable only because you own the kernel, not because integers are magic.

### Cited Findings
- WebAssembly 3.0 spec (2026-12-11):
  - Float operators use IEEE 754 round-to-nearest ties-to-even, with no alternate rounding modes and no observable exceptions.
  - NaN sign and payload are non-deterministic except in the new "deterministic profile".
  - Relaxed-SIMD ops such as `relaxed_madd` may be fused or unfused per implementation. The deterministic profile picks unfused.
  - [WASM 3.0 numerics](https://webassembly.github.io/spec/core/exec/numerics)
- WASM design docs: NaN bit patterns are non-deterministic because x86 and ARM differ. For example, x86 sets the sign bit on generated NaNs and ARM does not. Relaxed SIMD instructions have non-deterministic results — [WASM Rationale](https://github.com/WebAssembly/design/blob/main/Rationale.md); [Nondeterminism.md](https://github.com/webassembly/design/blob/main/Nondeterminism.md)
- Relaxed-SIMD `qfma`/`relaxed madd`: "Deterministic lowering: Not available". Results depend on whether the hardware has native FMA — [relaxed-simd Entropy.md](https://github.com/WebAssembly/relaxed-simd/blob/main/proposals/relaxed-simd/Entropy.md); [relaxed-simd Overview](https://github.com/WebAssembly/spec/blob/main/proposals/relaxed-simd/Overview.md)
- Rust float semantics (RFC 3514):
  - `+ - * / sqrt mul_add` and casts follow IEEE 754-2008 with roundTiesToEven and "without abruptUnderflow/flush-to-zero".
  - 64-bit x86 and 64-bit ARM are "fully compliant".
  - Rust deliberately rejects implicit `a*b+c → FMA` contraction.
  - NaN bits are the only non-determinism.
  - Known exceptions: 32-bit x86 (x87) and 32-bit ARM NEON, which flushes to zero.
  - [RFC 3514](https://rust-lang.github.io/rfcs/3514-float-semantics.html)
- LLVM vectorizes float reductions only with `-fassociative-math`-style flags. AArch64 and RISC-V can emit *ordered* reductions that preserve the exact result — [LLVM Auto-Vectorization docs](https://www.llvm.org/docs/Vectorizers.html). Stable rustc therefore will not auto-vectorize a float dot-product reduction (it stays scalar). Nightly `fadd_fast`/`algebraic` intrinsics allow reordering — [StackOverflow on Rust FP dot products](https://stackoverflow.com/questions/76055058/why-cant-the-rust-compiler-auto-vectorize-this-fp-dot-product-implementation); [ACP #532 (algebraic float intrinsics accepted)](https://github.com/rust-lang/libs-team/issues/532)
- `std::simd` horizontal sums use sequential order today. Maintainers note users expect bit-exact agreement with `f32::sum`, and changing to tree reductions is a stabilization blocker — [portable-simd #235](https://github.com/rust-lang/portable-simd/issues/235)
- Rapier:
  - With `enhanced-determinism`, it is bit-level cross-platform deterministic on IEEE 754-2008-compliant targets "including… WASM". Snapshots hash identically across machines and browsers.
  - Since v0.35 (Aug 2026) determinism "rests on glam's shared scalar core plus libm-pinned transcendentals". It now combines with the `parallel` feature, bitwise identical for any thread count.
  - It is **incompatible with `simd8`** (a lane-width change is "its own determinism domain").
  - Rapier removed its x86 flush-to-zero/DAZ flag. v0.36 canonicalized signed zeros in contact impulses to remove a cross-platform divergence.
  - [Rapier determinism docs](https://rapier.rs/docs/user_guides/rust/determinism/); [Rapier CHANGELOG](https://github.com/dimforge/rapier/blob/master/CHANGELOG.md); [Rapier JS determinism](https://rapier.rs/docs/user_guides/javascript/determinism/)
- Std transcendentals (`sin`, `cos`, `atan2`, `hypot`, `powi`) call each platform's C library (glibc, MSVC, Apple libm, compiler-builtins on wasm32) "and differ in the last bit". One game project fixed this by switching to the `libm` crate (same code on every target), adding a Clippy `disallowed-methods` lint, and running a native-vs-WASM parity digest test — [moenarch mmorpg issue #1109](https://github.com/moenarch-games/mmorpg/issues/1109)
- Off-the-shelf inference frameworks are *not* cross-platform consistent. On 64 CPU platforms, CNN outputs fell into 3–16 distinct equivalence classes per model, caused by SIMD-width and FMA kernel choice. Quantization reduced deviations — [Schlögl et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/af076c3bdbf935b81d808e37c5ede463-Paper-Conference.pdf)
- A 2026 study:
  - FP32 ONNX predictions were bit-identical across ARM and x86 targets (with a fixed thread count).
  - INT8 agreed 1000/1000 only when targets shared the same integer kernel, and 958–965/1000 otherwise, because of different re-quantization epilogues.
  - [Is INT8 Portable? (arXiv 2609.16085)](https://arxiv.org/html/2609.16085)
- Integer-only inference (affine quantization r = S(q−Z), int32 accumulators, fixed-point rescale) is the TFLite scheme — [Jacob et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Jacob_Quantization_and_Training_CVPR_2018_paper.pdf)

### Inferences (recipe for BUMP)
1. **Canonical kernel.** For each output neuron, compute `acc = b[j]` and then `acc += w[j][i] * x[i]` over i in a fixed order, with no `mul_add`. Activations: `max(0,x)` is exact; for tanh or sigmoid use the `libm` crate (already in use) or a fixed rational or polynomial approximation written in plain `+ - * /`.

   To get SIMD speed without changing bits, vectorize **across output neurons**: lane k holds neuron j+k, and each lane still sums inputs in the same i order. Results are identical for 1, 4 or 8 lanes. Do not use horizontal reductions, `simd8`-style width changes, relaxed-SIMD, or nightly `algebraic`/`fadd_fast`.
2. **Compile flags.** Avoid `target-feature=+relaxed-simd` for the canonical module. `+simd128` is fine. Do not build native with `-C target-cpu=native` plus manual FMA intrinsics.
3. **NaN hygiene.** Clamp or sanitize observations. Never hash raw float bits that could be NaN. Canonicalize `-0.0` before hashing, as Rapier does.
4. **Single source of truth.** Train in PyTorch (fp32), export weights as an f32 little-endian blob (plus a weights hash in the replay header), and run *all* evaluation, league matches, Elo and replays through the Rust kernel. PyTorch uses FMA, SLEEF and vectorized tanh, so its logits differ in the last bits. In a chaotic 12-car collision sim those bit differences grow into different trajectories within seconds. Training rollouts collected with GPU inference are therefore not "the same match" as the replay. That is fine for learning, but match outcomes must come from Rust.
5. **CI parity test.** Run N seeded matches natively on x86-64 and aarch64 and in WASM (wasmtime plus headless Chrome, Firefox and Safari), and compare per-tick state digests. This extends the existing practice to policy outputs.
6. **Fixed-point or int8** gives smaller weights and possibly faster integer SIMD. It is not needed for determinism if rules 1–3 hold. If adopted, implement quantize/requantize rounding once in Rust (round-half-even, saturating). Do not use ORT or XNNPACK int8 kernels, which differ by platform.
7. **GPU training sims** (JAX/CUDA) default to FMA contraction and use different reduction trees. From general knowledge, not verified in this research: `nvcc` defaults to `--fmad=true`. Policies from such sims always need re-scoring in the Rust sim.

### Gaps
- I found no authoritative statement on whether all current browser engines (V8, SpiderMonkey, JavaScriptCore) on all CPUs produce identical bits for non-relaxed SIMD128 f32 ops, beyond the spec guarantee. Rapier's practice is the strongest empirical evidence.
- Denormal *performance* on x86 in WASM (slow paths) was not quantified. The spec requires gradual underflow, so correctness is fine.

---

## 6. Distillation: compressing a large teacher (e.g., an RL transformer) into a small, fast, browser-runnable student

### Takeaway
Distilling RL policies into much smaller students works well when you match the teacher's **action distribution (KL)**. Students 4–15x smaller typically retain 90–100%+ of teacher performance, and 25–40x smaller students keep about 80–100% on simpler tasks. Retention drops in complex adversarial games: a MOBA student at 1/2.8 the params kept about a 40% win rate against its teacher. For BUMP, distill a large transformer or league teacher into an MLP that runs in the Rust kernel. Optionally fine-tune that exact student with the existing neuroevolution stack, so the shipped weights are optimized in the canonical sim.

### Cited Findings
- Policy Distillation (Rusu et al.):
  - Students up to 15x smaller performed "without degradation". 4x-smaller students (428k params) outperformed DQN teachers.
  - The smallest student (62k params, about 4% of teacher params) reached a geometric mean of 84% across 10 Atari games.
  - The loss matters a lot. On Breakout, KL reached 94.7% of DQN vs 77.6% for NLL and 33.9% for MSE.
  - A multi-task distilled agent reached 89.3% of 10 single-game teachers.
  - [Rusu et al., 2015](https://arxiv.org/abs/1511.06295)
- An Actor-Mimic-style student with about 3% of the expert's params (43.1k vs 1.69M) performed "reasonably close". Examples: Breakout 375.7 vs 276.5, Pong 20.8 vs 20.9, BeamRider 5602 vs 8520 — [Compression and Localization in RL for Atari (2019)](https://arxiv.org/html/1904.09489)
- Decision Transformer → compact students for energy control: performance preserved or slightly improved (up to 1%) while cutting params by up to 96%, inference memory by 90% and latency by 63% — [Henrich et al., 2026](https://arxiv.org/abs/2603.26249)
- Actor-Learner Distillation: a transformer learner distilled continuously into an LSTM actor recovers most of the transformer's sample-efficiency gains while keeping actor inference cheap — [Parisotto & Salakhutdinov 2021](https://arxiv.org/html/2104.01655)
- Mobile MOBA "Featherweight Agent" (AAMAS 2026):
  - Distilled from a 16.43M-param, 681.8 MFLOP teacher to 5.96M params and 45.7 MFLOPs.
  - Inference 12.4x faster (5.41 → 0.44 ms) and energy use 15.6x lower.
  - **40.32% win rate vs the teacher**; the teacher self-plays at 49.98%.
  - Naive pruning collapsed to 3.27% and a linear student to 0%.
  - [Yang et al., AAMAS 2026](https://dl.acm.org/doi/10.65109/HUOT2523)
- Trajectory-prediction distillation (MAVEN-T): a 6.2x smaller student stayed within 2.3% of the teacher's RMSE, then was refined with PPO rewards — [MAVEN-T](https://arxiv.org/html/2604.10169v3)

### Inferences
- For BUMP, a practical pipeline:
  1. Train a large teacher (transformer over the 12 car tokens, or a league of PPO agents) on GPU.
  2. Collect states from the Rust sim, ideally on-policy for the student (student drives, teacher labels; DAgger-style) to avoid compounding error.
  3. Minimize KL to the teacher's action distribution, not MSE on actions. For continuous 5-dim outputs, match the Gaussian mean and variance.
  4. Export and quantize the weights, then evaluate in the canonical Rust kernel against the teacher and the current champion.
  5. Optionally run a short neuroevolution or ES fine-tune of the student's exact weights in the Rust sim, closing the PyTorch↔Rust numeric gap and any distillation loss.
- Size targets: §4 suggests MLPs of about 100k–1M params fit the browser budget, which is 10–100x more than today's genomes. Rusu-style results suggest a 1M-param teacher compresses to about 70–250k params with little loss. BUMP's free-for-all is closer to the multi-agent MOBA case (adversarial, non-stationary) than to Atari, so expect a measurable win-rate drop and test head-to-head.
- Per the MOBA results, naive pruning and linear students fail badly in adversarial games. Use distillation with a non-trivial hidden-layer student.

### Gaps
- I found no distillation results for small continuous-control multi-agent *self-play* games comparable to BUMP (12-way FFA). Retention numbers are from Atari, MOBA and offline control.
- I found no published quality-retention figures for distilling into int8 or fixed-point students specifically.
- The cost of LLM-driven program evolution (API tokens per run) is outside this note's sources and was not researched.
