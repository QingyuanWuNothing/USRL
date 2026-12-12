# Bounded updates let deep RL learn one sample at a time

Streaming deep reinforcement learning updates a deep network once per environment step from the newest transition alone, then discards it: no replay buffer, no minibatch, no target network. Since late 2024 this has worked across standard benchmarks. The turning point was Elsayed, Vasan & Mahmood's stream-x paper (arXiv 2410.14606). Its 2024 versions (v1, v2) were presented as a **NeurIPS 2024 workshop poster**, not a main-track paper. They paired classic TD(λ), Q(λ) and actor-critic(λ) with an **overshooting-bounded optimizer (ObGD)**, LayerNorm, sparse initialization, and online observation and reward normalization. In the v1 ablation, **ObGD was the most important ingredient**. The September 2026 v3 adds Elena Sorina Lupu as an author and **replaces ObGD with a per-coordinate leaky-max "StreamingOptimizer"**. Under v3's own normalization, using one hyperparameter configuration across all tasks, v3 reports a median normalized score of **0.99 for Stream-Q on 58 Atari games, against 0.67 for DQN with a 1M-transition replay buffer**, and **0.73 for Stream-AC on 50 control tasks, against 1.00 for the best of SAC and PPO**. Streaming-adapted batch baselines score close to zero ([arXiv v3](https://arxiv.org/pdf/2410.14606v3)). Roughly fifteen follow-ups from 2025 and 2026 mostly change the update rule while keeping the stream-x scaffolding:
- Intentional Updates (ICML 2026)
- FSD step sizes inside the trace (NeurIPS 2026)
- Adaptive Q(λ) from "Revisiting Adam" (RLC 2026)
- gradient-TD QRC(λ) (RLC 2025)

Others extend streaming to representation learning, memory, reward centering, batch-to-stream transfer, sparsity, robots and microcontrollers. What the field still lacks is more important for a new project. There is **no convergence theory** for any deep streaming method. **No head-to-head comparison** of the 2026 optimizers exists. MinAtar wins do not reliably carry over to Atari: QRC(λ) beats Stream Q(λ) on MinAtar but scores **0.03 vs 0.44 IQM** on 26 Atari games ([arXiv 2602.09396](https://arxiv.org/pdf/2602.09396)). And no streaming model-based or exploration-driven agent has been published.

> **What was and was not verified.** This report replaces an earlier survey that relied on search snippets.
>
> **Verified from full text.** Every claim attributed to the following was checked against the full arXiv PDF text:
> - stream-x v1, v2 and v3 (v1 and v2 diffed line by line), and AVG v1/v2;
> - QRC(λ), Swift-Sarsa, Streaming SPR, S2AC/SDAC, Intentional Updates, Differential TD, Revisiting Adam, recurrent RTRL streaming, the robotics adaptation study, and FSD.
>
> **Venues.** The stream-x venue comes from the [NeurIPS 2024 virtual-site page](https://neurips.cc/virtual/2024/101649). Several 2026 RLC venues were confirmed through individual RLJ paper pages.
>
> **Stream-x code.** The update equations shown for the official stream-x code come from its repository files.
>
> **Abstract-level only.** These papers are characterized from their abstracts plus a Semantic Scholar citation crawl: Streaming Recurrent Memory, Incremental Residual RL, Network Sparsity, elephant activations, Physical Atari and the adjacent works.
>
> **Not verified.**
> - **Springer-hosted classics** (Sutton 1988, Watkins & Dayan 1992, Peng & Williams 1996, Singh & Sutton 1996, Lin 1992, Riedmiller 2005) were checked only against bibliographic records. Watkins & Dayan was also checked against Dayan's PDF.
> - Baird 1995, Maei & Sutton 2010, Tesauro 1995, McCloskey & Cohen, French and Zinkevich were not re-checked.
> - The **SwiftTD full text** was not read. Its host was blocked.
> - The **PMLR page for Intentional Updates** could not be opened. The ICML 2026 label comes from the official repository.
> - **OpenReview** could not be searched: the API was blocked and the search page is JavaScript-only. ICLR 2026/2027 submissions may be missing.
> - **Semantic Scholar's citation index** looked incomplete (35 citers of stream-x), and its keyword search was rate-limited.
> - **"HANQ: Hypergradients, Asymmetry, and Normalization for Fast and Stable Deep Q-Learning"** (Snyder & Wei) and **"How Does Layer Normalization Improve Deep Q-learning?"** appear only as citation records without abstracts. They were **not checked** and could be relevant.
> - Results that papers report only in figures are described qualitatively, never as invented numbers.

## Six research threads converge on one-sample learning

The literature splits into six threads that meet in the streaming setting:
- **Classical incremental TD** (TD(λ), Q(λ), true online TD, gradient-TD, emphatic TD) supplies the update rules and the trace machinery.
- **Step-size control** (IDBD, Autostep, AlphaBound, TIDBD, SwiftTD) supplies the idea that an incremental learner must bound or adapt its effective step on every update.
- **Deep-RL stabilization** (DQN, target networks, the deadly triad) explains why the field abandoned online learning.
- **Plasticity and continual RL** explains what degrades over long non-stationary streams, and offers per-step remedies.
- **Real-time robot RL**, largely from Mahmood's Alberta group, supplies the motivation: memory, compute and timing limits on physical agents.
- **Streaming deep RL in 2024–2026** is where the five meet.

A taxonomy of methods follows. Rows marked *adjacent* are related work that is not itself streaming.

| Category | Sub-type | Representative methods | Core mechanism |
|---|---|---|---|
| Classical linear incremental TD | Prediction/control with traces | TD(λ), Sarsa(λ), Watkins/Peng Q(λ), true online TD(λ) | O(d) per-step updates; traces give multi-step credit without storage |
| Classical off-policy-stable TD | Gradient/emphatic | GTD2, TDC, GQ(λ), ETD(λ) | Minimize MSPBE or reweight by emphasis |
| Incremental step-size control | Meta-learned/bounded | IDBD, Autostep, AlphaBound, TIDBD, SwiftTD, Swift-Sarsa | Per-feature adaptive or overshoot-bounded steps |
| Streaming deep RL: semi-gradient value-based | Traces + bounded/normalized optimizer | Stream TD/Q/SARSA(λ), Intentional TD/Q, Adaptive Q(λ), streaming DQN/C51 | Normalization recipe + step control |
| Streaming deep RL: gradient-TD | Gradient traces | QRC(λ), ARC(λ) critic | GPBE(λ) with auxiliary traces |
| Streaming deep RL: policy gradient | Likelihood-ratio or reparameterized AC | Stream-AC(λ), Stream-RAC, AVG, Intentional PG, S2AC, SDAC | Incremental actor-critic with bounded policy change |
| Streaming optimizers (cross-cutting) | Bounded/preconditioned | ObGD, AdaptiveObGD, StreamingOptimizer, FSD, Intentional step, Adam-large-ε | Limit per-sample output or parameter displacement |
| Streaming extensions | Representation, memory, reward, sparsity | Streaming SPR, RTU-RTRL, Streaming Recurrent Memory, differential Stream-Q/AC, static sparsity, elephant activations | Auxiliary losses, exact or 1-step recurrent credit, reward centering, sparse nets |
| Deployment | Robots, edge devices, batch→stream | Stream-X v3 robot and ESP32, AVG robots, IRRL, S2AC/SDAC, robotics adaptation study | Per-step learning under real-time and memory limits |
| *Adjacent (not streaming)* | Target-free, small-buffer, continual | iS-QL, Gradient Iterated TD, Endpoint Replay, Permanent/Transient values, AgarCL, Forager | Keep replay or batches; relevant baselines and testbeds |

## Traces and bounded step sizes predate deep RL by three decades

Every stream-x algorithm is a classical algorithm run with a deep network, so the classical results set expectations.
- **TD(λ):** introduced as an incremental prediction method with eligibility traces ([Sutton 1988](https://link.springer.com/article/10.1007/BF00115009); bibliographic record only).
- **Q-learning:** its tabular convergence proof is a short technical note ([Watkins & Dayan 1992](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf)).
- **Peng's Q(λ):** combines Q-learning with TD(λ) returns ([Peng & Williams 1996](https://mlanthology.org/mlj/1996/peng1996mlj-incremental)).

The distinction between Q(λ) variants matters here. **Watkins's Q(λ) cuts the trace after an exploratory action**, and Stream Q(λ) and QRC(λ) both do this. Peng's variant does not cut traces and is not guaranteed to converge to q* ([Sutton & Barto 2nd ed.](http://incompleteideas.net/book/RLbook2020.pdf)).

**Convergence guarantees split sharply by function class.**
- **On-policy linear TD(λ)** converges with probability 1 to a characterized fixed point. The same analysis gives divergence examples for nonlinear approximators and off-policy sampling ([Tsitsiklis & Van Roy 1997](https://www.mit.edu/%7Ejnt/Papers/J063-97-bvr-td.pdf); [NeurIPS 1996 precursor](https://papers.nips.cc/paper/1996/hash/e00406144c1e7e35240afed70f34166a-Abstract.html)).
- **Gradient-TD** secured off-policy linear stability. GTD2 and TDC minimize the MSPBE at O(d) cost ([Sutton et al. 2009](https://www.cs.utexas.edu/~shivaram/readings/b2hd-SuttonMPBSSW2009.html)).
- **Emphatic TD** gets stability with a single weight vector ([Sutton, Mahmood & White 2016](https://jmlr.org/papers/v17/14-488.html)).
- **Neural networks:** the strongest classical guarantee is only *local* convergence of nonlinear GTD ([Maei et al. 2009](https://proceedings.neurips.cc/paper/2009/hash/3a15c7d0bbe60300a39f76f8a5ba6896-Abstract.html)). **Plain semi-gradient TD with deep networks, the core of stream-x, has no general guarantee.**
- **True online TD(λ)** with dutch traces exactly matches the online λ-return and was "often better, but never worse" than TD(λ) ([van Seijen et al. 2016](https://jmlr.org/papers/v17/15-599.html)). That equivalence holds only for linear function approximation. No deep true-online study has appeared.

Deep RL turned to replay and target networks because this instability was real. DQN fixed it with experience replay and a periodically copied target network ([Mnih et al. 2015](https://klab.tch.harvard.edu/academia/classes/Neuro230/ReadingAssignments/MnihEtAlHassibis15NatureControlDeepRL.pdf)). The **deadly triad** names the cause: function approximation, bootstrapping and off-policy learning together ([Sutton & Barto](http://incompleteideas.net/book/RLbook2020.pdf)). Across 57 Atari games, van Hasselt et al. found **"soft divergence" common but never unbounded**. They also found that **longer multi-step returns reduce it**, which is a quiet argument for λ-returns in streaming agents ([van Hasselt et al. 2018](https://ar5iv.labs.arxiv.org/html/1812.02648)). Later analyses explain the problem in two ways: divergence comes from generalization in the neural tangent kernel ([Achiam et al. 2019](https://arxiv.org/pdf/1903.08894)), and target networks work by conditioning the TD Jacobian ([Fellows et al. 2023](https://arxiv.org/pdf/2302.12537)).

Before 2024, online neural TD had only scattered successes. A3C decorrelated updates with parallel actors, not with memory ([Mnih et al. 2016](https://proceedings.mlr.press/v48/mniha16.html)). Remapping inputs reduces interference ([Ghiassian et al. 2020](https://arxiv.org/pdf/2003.07417)). For incremental control, **sparse representations succeed where dense networks fail** ([Liu et al., AAAI 2019](https://arxiv.org/abs/1811.06626)). Online, incremental off-policy actor-critic goes back to [Degris, White & Sutton (ICML 2012)](https://arxiv.org/abs/1205.4839).

ObGD's direct ancestry is the Alberta step-size line:
- **IDBD** meta-learns per-input step sizes incrementally ([Sutton 1992](https://mlanthology.org/aaai/1992/sutton1992aaai-adapting)).
- **Autostep** adds normalization and a bound so the step needs no tuning ([Mahmood et al. 2012](https://era.library.ualberta.ca/items/e16809fa-8e07-48df-bddb-bd5bfaabdeae/download/5b36a953-c7b7-4965-9c81-c0476f51de91)).
- **AlphaBound** derives an adaptive bound that guarantees non-divergence for online linear TD ([Dabney & Barto 2012](https://ojs.aaai.org/index.php/AAAI/article/view/8313)).
- **TIDBD** extends IDBD to TD(λ) and argues that step sizes must both rise and fall ([Kearney et al. 2018](https://ar5iv.arxiv.org/html/1804.03334)).
- **SwiftTD** augments true online TD(λ) with step-size optimization, a bound on the effective learning rate, and step-size decay ([Javed, Sharifnassab & Sutton, RLJ 2024](https://rlj.cs.umass.edu/2024/papers/Paper111.html); described via the [Swift-Sarsa abstract](https://arxiv.org/abs/2507.19539), full text unread).

Stream-x v1 explicitly ties its overshooting view to Dabney & Barto, Kearney (2023), AutoStep and McLeod et al. (2021). In the linear supervised case its condition reduces to AutoStep's αxᵀx > 1 ([arXiv v1, App. D](https://arxiv.org/pdf/2410.14606v1)).

The motivation comes from two places. One is the Alberta Plan's call for continual, temporally uniform learning ([Sutton, Bowling & Pilarski 2022](https://ar5iv.labs.arxiv.org/html/2208.11173)). The other is robot work showing that timing variability is "highly detrimental" ([Mahmood et al., CoRL 2018](https://proceedings.mlr.press/v87/mahmood18a.html)) and that costly updates break sequential act-learn loops ([Yuan & Mahmood 2022](https://arxiv.org/abs/2203.12759v3)).

## Stream-x evolved from a global bound to a per-coordinate one

### Three versions, one workshop poster, no main-venue acceptance

arXiv 2410.14606 has three versions ([arXiv](https://arxiv.org/abs/2410.14606)):

| Version | Date | Authors | Changes |
|---|---|---|---|
| v1 | 18 Oct 2024 | Elsayed, Vasan, Mahmood | Original paper |
| v2 | 6 Dec 2024 | Same | Minor edits only (below) |
| v3 | 21 Sep 2026 | Elsayed, **Lupu**, Vasan, Mahmood | Substantially rewritten |

**v2's edits** add affiliations, a code link, an "idealized optimizer" label on the backtracking algorithm, a LayerNorm typo fix and a new Algorithm 11 (Adaptive ObGD). **No results changed** ([v2 PDF](https://arxiv.org/pdf/2410.14606v2)). **v3** adds Elena Sorina Lupu (Openmind Research Institute) as an author. No version's PDF or arXiv metadata names a venue.

The 2024 work was presented as a **poster at the NeurIPS 2024 workshop "Fine-Tuning in Modern Machine Learning: Principles and Scalability"**, under the title "Deep Reinforcement Learning Without Experience Replay, Target Networks, or Batch Updates". The abstract on that page matches v1/v2 ([NeurIPS virtual site](https://neurips.cc/virtual/2024/101649)). No main-venue acceptance was found for any version. Cite it as a NeurIPS 2024 workshop paper plus an arXiv preprint (v3, 2026).

### ObGD in v1/v2: an overshooting bound from local linearity

v1 defines **overshooting** on the same sample: an update overshoots if the post-update TD error δ⁺ changes sign. The **effective step size** is ξ = (δ − δ⁺)/δ, after Kearney (2023). ξ > 1 means over-correction.

An idealized backtracking line search (Algorithm 2) shrinks α until ξ falls below a threshold. That needs extra forward passes on every step. ObGD instead bounds ξ analytically. Assume local linearity and that every entry of |γ∇v(x′) − ∇v(x)| is at most 1. Then ξ = αzᵀ(γ∇v(x′) − ∇v(x)) ≤ α‖z‖₁, which is inflated to κα δ̄‖z‖₁ with δ̄ = max(|δ|, 1) ([arXiv v1 §3.2](https://arxiv.org/pdf/2410.14606v1)). The update is:

```
δ_t   = r_t + γ(1−done)·v(s_{t+1}) − v(s_t)        # Q(λ): r + γ max_a' q(s',a') − q(s,a)
z     ← γλ z + ∇_θ f(s_t)                           # f = v, q(s,a), or log π(a|s) + τ·sign(δ)·∇H
δ̄    = max(|δ_t|, 1)
M     = α κ δ̄ ‖z‖₁                                   # global L1 norm over all parameters
α_t   = min(α/M, α)
θ     ← θ + α_t δ_t z
z     ← 0 on episode end (and after a non-greedy action for Q(λ): Watkins cut)
```

Prescribed values are **α = 1, κ = 2** for value and Q networks, **κ = 3** for the policy, **λ = 0.8**, γ = 0.99 and 90% sparsity. The algorithm boxes print "λ (e.g. 0.9)", which is inconsistent with the 0.8 actually used ([v1 App. F](https://arxiv.org/pdf/2410.14606v1)). With α = 1 the bound almost always binds, so κ is the real knob.

The entropy bonus enters the trace as τ·sign(δ)·∇H with τ = 0.01, so after multiplication by δ it always pushes upward ([v1 App. E](https://arxiv.org/pdf/2410.14606v1)). **Adaptive ObGD** (Algorithm 11, added in v2) uses an RMSProp-style second moment:
- v ← βv + (1−β)(δz)²
- M = ακδ̄‖z/√(v+ε)‖₁
- w ← w + α_t δ z/√(v+ε)

([v2 App. B](https://arxiv.org/pdf/2410.14606v2)). The derivation is a heuristic. The entrywise ≤1 assumption is never enforced, and **no convergence or stability proof is given**.

A later paper gives a cleaner reading of ObGD. With batch size 1, squared loss and the L1 norm, SGD with gradient clipping ("SGDC") gives φ ← φ + η·min(1, 1/(2|δ|‖z‖₁))·δz. **This coincides with ObGD at κ = 2 whenever |δ| > 1** ([De Monte et al., arXiv 2603.08588](https://arxiv.org/pdf/2603.08588)).

The other ingredients, per the official 2024 code:
- **Welford observation normalization** that never freezes.
- **Reward scaling** by the running standard deviation of a discounted reward trace, with no mean subtraction.
- **LayerNorm without affine parameters** before LeakyReLU.
- **SparseInit**: U(±1/√fan_in) with ⌈0.9·fan_in⌉ inputs zeroed per unit.
- A time-in-episode feature.

([normalization_wrappers.py](https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2024/normalization_wrappers.py); [sparse_init.py](https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2024/sparse_init.py); [optim.py](https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2024/optim.py)).

### What v1/v2 actually showed

**v1 protocol:**
- 30 runs of 20M steps on MuJoCo and DM Control.
- 10 runs of 200M frames on Atari.
- If any run of an algorithm diverged, **its performance was shown as zero**.
- PPO1, SAC1 and DQN1 use buffer and batch size 1.

([v1 §4.1](https://arxiv.org/pdf/2410.14606v1)).

**Continuous control.** Classic AC with Adam diverged "even with a tiny step size (e.g., 10⁻¹¹)". In the 2M-step sample-efficiency runs, Stream AC(0.8) beat PPO1 and SAC1 everywhere, and was more sample-efficient than PPO on Humanoid, HumanoidStandup and Ant. In the 20M-step runs, PPO degraded on all tasks while Stream AC kept improving. Stream AC beat SAC1, PPO1 and PPO on every task, and **beat SAC on dog-stand and dog-walk, where SAC diverged** ([v1 §4.2–4.3](https://arxiv.org/pdf/2410.14606v1)).

**Atari.** Stream Q(0.8) beat DQN in **9 games and trailed in 6**. The DQN numbers were taken from Table 6 of the Rainbow paper rather than re-run, and the preprocessing differs: no reward clipping and no /255 scaling. Treat that comparison as indicative ([v1 §4.3, App. F](https://arxiv.org/pdf/2410.14606v1)).

**MinAtar.** Classic Q(0.8) and DQN1 did not fail, so the authors call MinAtar "not challenging enough to study stream barrier" ([v1 §4.2](https://arxiv.org/pdf/2410.14606v1)). That caveat matters for every follow-up that reports MinAtar-only gains.

**Ablation (Fig. 7; Ant, HalfCheetah, Hopper, Walker2d; 2M steps).**
- **Removing ObGD (replaced by well-tuned Adam) or removing observation and reward normalization stopped learning entirely.** "The largest effect on performance comes from ObGD."
- Removing LayerNorm hurt significantly, especially on Hopper and Walker2d.
- Replacing SparseInit with LeCun initialization only slowed learning.
- Stream AC(0.8) beat Stream AC(0). For classic AC with Adam, traces *hurt* on Ant.

([v1 §4.4](https://arxiv.org/pdf/2410.14606v1)). The earlier survey's claim that LayerNorm mattered most was wrong.

### v3: StreamingOptimizer, a harder benchmark and deployment demos

v3 reframes the work. Across **58 Atari games and 50 continuous-control tasks**, classic streaming methods and streaming-adapted batch methods "in aggregate, perform close to random policies despite extensive task-specific hyperparameter searches". Stream-X is a recipe of "signal normalization, representation stabilization, and controlled parameter updates" ([v3 abstract](https://arxiv.org/abs/2410.14606)).

**ObGD is replaced by StreamingOptimizer**, a per-coordinate leaky-max normalizer of the whole increment u = δz:

```
u_t     = δ_t z_t
v_t     = max(β v_{t−1}, |u_t|)          # elementwise; β = 0.99995 (half-life ≈ 13,863 steps)
w_{t+1} = w_t + α u_t / (v_t + ε)        # |Δ_i| < α for every coordinate
```

Because v ≥ |u| coordinatewise, **each parameter's displacement is strictly below α**, whatever the size of the TD error. RMSProp without momentum only bounds the displacement by α/√(1−ρ), about 31.6α at ρ = 0.999. v3 also defines a general-purpose **BoundedOptimizer**, which takes the leaky max of Adam's bias-corrected first moment. Unlike AdaMax, which takes the max of |g|, it keeps |Δ| < α ([v3 §3, App. A](https://arxiv.org/pdf/2410.14606v3)).

**v3 Appendix C says why ObGD was dropped.** ObGD's step α/max(1, ακ max(1,|δ|)‖z‖₁) "couples every parameter's update to the summed trace magnitude across the network". With d equal-magnitude trace coordinates, per-coordinate displacement falls as 1/d, "Thus, ObGD can become increasingly conservative per parameter in larger networks" ([v3 App. C](https://arxiv.org/pdf/2410.14606v3)). This is the source of that critique. Earlier notes could not trace it, and it does not appear in the eleven follow-ups.

**Prescribed step sizes become small:**
- Stream-AC: policy 1e-4, value 2e-4, 95% sparsity, λ = 0.8.
- Stream-Q and Stream-SARSA on Atari: 3e-4.
- Stream-RAC: actor 1e-4, critic 3e-4. Traces are kept on the critic only.

([v3 App. E](https://arxiv.org/pdf/2410.14606v3)).

**Other v3 changes:**
- **SparseInit becomes layer-aware**, following Yildirim et al. (2024). The old per-unit rule left no nonzero weights in a 10-input unit at 95% sparsity.
- **Reward scaling's trace now resets at episode boundaries.** v3 proves the discounted reward trace matches the return's variance only jointly over episodes and timesteps, not at each fixed timestep.
- **Stream-RAC** is added: a reparameterized soft actor-critic with no target network.

([v3 App. C–D](https://arxiv.org/pdf/2410.14606v3); [stream_rac_continuous.py](https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2026/stream_rac_continuous.py)).

**v3's headline numbers** use a median "all-best" normalized score. Each task is normalized by the best average return among *all* methods and buffer settings, Stream-X included. Runs are scored on episodes in the final 10% of training, and **diverged runs receive the random score instead of zeroing the whole method**. Baselines get the **best of 30 configurations per task** (3 runs each), then 30 seeds; each Stream-X algorithm uses **one prescribed configuration** ([v3 App. E.1–E.2](https://arxiv.org/pdf/2410.14606v3)). Budgets are 200M frames on Atari and 5M steps on continuous control (down from 20M in v1).

| Method | Atari, 58 games | Continuous control, 50 tasks |
|---|---|---|
| Stream-Q | **0.99** | — |
| Stream-SARSA | 0.975 | — |
| DQN, 1M replay (batch reference) | 0.672 | — |
| Q-learning (classic streaming) | 0.15 | — |
| DQN1 | 0.00 | — |
| Stream-AC | — | **0.73** |
| Stream-RAC | — | 0.519 |
| Best of SAC(1M) / PPO(2048) (batch reference) | — | 1.00 |
| PPO1 | — | 0.07 |
| SAC1 | — | 0.04 |
| IAC (incremental AC) | — | 0.00 |

*Sources: [v3 Fig. 1, App. E.6](https://arxiv.org/pdf/2410.14606v3).*

Two features of this protocol favor Stream-X. First, Stream-X helps define the normalizing reference. Second, the batch reference attains the all-best score on 31 of 50 control tasks, which explains its 1.00. Read the table this way: **Stream-Q exceeds replay-based DQN in aggregate on Atari; Stream-AC remains below the best batch actor-critic on control.**

**Coverage.** With one configuration, at a normalized-score threshold of 0.25, Stream-Q reached 45 of 58 games (77.6%) and Stream-AC reached 35 of 50 tasks (70.0%). IAC was flagged as diverged on 35 of 50 environments ([v3 Fig. 3, App. E.4](https://arxiv.org/pdf/2410.14606v3)).

**Buffer sweeps.** Varying DQN and SAC replay from 1 to 1M, and PPO rollout from 1 to 1e5, shows performance low at small buffers and improving, not always monotonically, at larger ones ([v3 §2](https://arxiv.org/pdf/2410.14606v3)).

**v3 also adds three deployment-style results:**

1. **Nonstationary Ant.** Floor friction alternates between 2.0 and 0.02 every 2M steps (60 runs). Stream-AC's final-quarter return "reached or exceeded that of the preceding visit … across all eight revisits". SAC collapsed after the first switch, and no SAC buffer size from 1 to 1M reproduced the recovery ([v3 §4.1, App. E.9](https://arxiv.org/pdf/2410.14606v3)).
2. **Physical Open Ant robot.** The robot learned a heading-tracking task from frozen DINO features in about 11 hours. This is **a single demo without seeds**.
3. **ESP32-S3 microcontroller.** Stream-Q learned Pong from pixels with **4,539 parameters and about 70 KB of persistent state**. Win rate against a scripted opponent rose from about 45% to about 97% over 500k steps (5 runs).

([v3 §4.2, §5](https://arxiv.org/pdf/2410.14606v3)).

**v3's ablation is deliberately hedged.** Layer and observation normalization are critical on Humanoid, and StreamingOptimizer prevents collapse on Ant. Frostbite degrades without LayerNorm, observation normalization, reward scaling or traces, while on Enduro only removing the optimizer matters. The authors "do not establish that every ingredient is necessary" ([v3 §6, App. G](https://arxiv.org/pdf/2410.14606v3)). v3 does not compare ObGD against StreamingOptimizer under the v3 protocol, and App. C warns that v1 and v3 scores are "not a controlled comparison".

### AVG: the per-task-tuned companion at NeurIPS 2024

AVG (Action Value Gradient) is by Vasan, Elsayed, Azimi, He, Shahriar, Bellinger, White and Mahmood, and is a **NeurIPS 2024 main-conference** paper. It is an incremental reparameterization-gradient actor-critic: SAC-like, batch size 1, no replay, no target network, **with Adam** ([arXiv 2411.15370](https://arxiv.org/abs/2411.15370); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/019ef89617d539b15ed610ce8d1b76e1-Abstract.html)).

The update:
- δ = R + γ(Q(S′,A′) − η log π(A′|S′)) − Q(S,A_θ), then scaled: δ ← δ/σ_δ.
- Critic: φ ← φ + α_Q δ∇Q(S,A_θ).
- Actor: θ ← θ + α_π∇_θ(Q(S,A_θ) − η log π(A_θ|S)).

Three stabilizers make it work:
1. **Welford observation normalization.**
2. **Penultimate-layer L2 normalization**, chosen over LayerNorm because it performed better empirically.
3. **TD-error scaling** by an online σ_δ, with σ_δ² = V[R] + V[γ]E[G²].

Without them, critic gradient norms reach about 10¹² ([AVG v2 §3, §5](https://arxiv.org/pdf/2411.15370v2)).

**Results.** AVG is "the only incremental algorithm that learns effectively", comparable to SAC on Gymnasium and better on Dog (30 seeds, 10M steps). SAC, TD3 and PPO "fail catastrophically" at buffer size 1. Target networks gave **no benefit**: only large Polyak τ matched AVG.

**Real robots.** AVG learned on a UR5 arm and on an iRobot Create 2 with an on-board Jetson Nano, about two hours per run, 5 runs. An AVG update took about 37 ms, against 67 ms for SAC-1, and a batch SAC update would exceed the 150 ms action cycle.

**Caveat.** Unlike stream-x, AVG's hyperparameters were **tuned per environment**: 300 configurations × 10 seeds. For example, the actor learning rate is 0.0063 on Ant but 1.1e-5 on Hopper ([AVG v2 §4, §6, App. F.5, H](https://arxiv.org/pdf/2411.15370v2)).

v3's Stream-RAC is effectively AVG's actor ported into the Stream-X recipe. It scores 0.519, below Stream-AC's 0.73.

## Optimizer redesigns dominate the 2025–2026 follow-ups

Every major follow-up keeps the Stream-X scaffolding (normalization wrappers, LayerNorm, sparse init) and changes the update rule or objective. The gains are best read as **optimizer and objective improvements on top of the recipe**, not replacements for it.

**Intentional Updates** (Sharifnassab, Elsayed, De Asis, Mahmood, Sutton) is labeled ICML 2026 in its official repository; the arXiv PDF says "Preprint". It chooses the intended change in the output and solves for the step:
- **General rule:** α_t = Δ_t / (∇y_tᵀ d_t). When d_t ∝ ∇y this recovers normalized LMS.
- **Intentional TD:** α_t = η/‖∇V(s_t)‖².
- **With RMSProp scaling ρ and traces:** w ← w + α_t δ̃ ρ z, with α_t = η/√(σ̄_t⟨ρz, z⟩), where σ̄ is a (λγ)-discounted average of ⟨g, ρg⟩.
- **Intentional PG:** targets Δlog π(a|s) ≈ ηA/Ā, giving α_t = η/(Ā‖g‖²), a proxy for a local KL limit.
- **Adaptive TD-error clipping:** δ̃ = sign(δ)·min(|δ|, 20√δ̂).

Settings are η = 0.5 for the critic and 0.05 for the actor ([arXiv 2604.19033](https://arxiv.org/pdf/2604.19033); [repo](https://github.com/sharifnassab/Intentional_RL)). The paper ran 30 runs on MuJoCo, DMC, MinAtar and Atari at 200M frames. On MuJoCo it **beats StreamAC on 5 of 6 tasks**:

| Task | Intentional AC | StreamAC |
|---|---|---|
| Humanoid | 6227±80 | 4920±51 |
| Ant | 5513±54 | 4898±84 |
| Walker2d | 3515±113 | **3590±110** (StreamAC slightly ahead) |

It is also far more robust to removing ingredients. Without SparseInit, Humanoid scores 2503 vs 610. Without reward scaling, Ant scores 5423 vs 558.

On compute, the main text says one SAC update costs more than 100× the FLOPs of one Intentional-AC update. Appendix E estimates about 140×. At equal FLOPs, SAC reaches only 257±22 on Walker2d ([Tables 1, 5](https://arxiv.org/pdf/2604.19033)). The Atari and MinAtar comparisons are figure-only.

**Revisiting Adam for Streaming RL** (Gogianu, Lutu, Pascanu) appears as RLC 2026 (RLJ Paper131) in the RLJ 2026 paper listing. The arXiv PDF names no venue ([arXiv 2605.06764](https://arxiv.org/pdf/2605.06764); [RLJ](https://rlj.cs.umass.edu/2026/papers/Paper131.html)). It strips replay and target networks from DQN and C51 but keeps Stream-X's sparse init, normalization and LayerNorm. It uses Adam with β = 0.999 and **ε = 0.01**.

Hyperparameters were tuned **once**, on "Atari-5*", then applied to all 55 games. Seeds are 7 per game on Atari and 9 on MinAtar, over 50M steps. Its **Adaptive Q(λ)** is:
- z ← γλz + g
- v ← γλv + (1−γλ)g²
- w ← w + η·clip(δ, −1, 1)·z/(√v + ε)
- z resets on episode end or a non-greedy action; v does not reset.

**Results.**
- **MinAtar:** "DQN and C51 both outperform StreamQ".
- **Atari-55:** C51 reaches StreamQ's level with a 50% probability of improvement. AQ(λ) has a small IQM edge, with over 0.65 probability of improvement over StreamQ.
- **The headline mean-score claim is internally inconsistent.** The abstract says AQ(λ) "approaches double the human baseline". §6 says its *mean* normalized score "approaches three times the human baseline", against two times for C51 and StreamQ. The **IQM is only "largely comparable"** among the top three. Cite the mean and IQM claims separately.

**QRC(λ)** (Elelimy, Daley, Patterson, Machado, White & White; RLJ/RLC 2025) extends the generalized projected Bellman error to λ-returns. Its backward-view control update keeps three traces:
- z^w ← γλz^w + ∇q
- z^h ← γλz^h + H
- z^θ ← γλz^θ + ∇H
- Δw = δz^w − H∇q − z^h∇δ
- Δθ = δz^θ − H∇H − βθ

Traces follow Watkins's cut. It runs on the Stream-X wrappers and sparse init but uses **plain SGD, not ObGD**, because ObGD "can't be easily mapped to our updates". After a 5-seed sweep, it was evaluated with **30 seeds** and beat StreamQ and Q(λ) in all five MinAtar games (figure-only) ([arXiv 2507.09087](https://arxiv.org/pdf/2507.09087)).

The paper has **no DQN comparison**. Independent evidence from the Streaming SPR paper cuts the other way: on **26 Atari games QRC(λ) scored IQM 0.03 against Stream Q(λ)'s 0.23 at 40M frames and 0.44 at 100M**, while still leading on MinAtar (33.94 vs 19.42). Hyperparameters were identical across suites, and there were 5 seeds ([arXiv 2602.09396 Table 1](https://arxiv.org/pdf/2602.09396)).

**FSD** (Elelimy & White; **accepted at NeurIPS 2026**) proves that a time-varying vector step size preserves forward/backward-view equivalence only if it sits **inside the trace**: z ← γλz + α_t⊙∇v̂, then w ← w + δz. The "naive" update w + α_t⊙δz̄, which AQ(λ) and Adaptive ObGD effectively use, is not equivalent and can shift the linear TD fixed point. Adam has no online backward view.

FSD is a diagonal Fisher or Gauss–Newton proximal step, α_t = α/(√m_t + ε) with m an average of (∇v̂)². It also yields **ARC(λ)**, which pairs an FSD actor with a TDRC(λ) critic. Across 7 MuJoCo tasks and 5 MinAtar games with 30 seeds:
- **MuJoCo:** FSD beats SGD and naive Adam everywhere except Hopper, where it ties. StreamAC had failed seeds on Reacher, and PPO stayed ahead on Walker2d.
- **MinAtar:** QRC(λ)+FSD and Q(λ)+FSD beat StreamQ in all five games. Against DQN they are higher on Seaquest, similar on Freeway and SpaceInvaders, and lower on Asterix and Breakout.

([arXiv 2611.29178](https://arxiv.org/abs/2611.29178)). The earlier survey attributed this "mixed vs DQN" result to QRC(λ). It belongs to FSD.

Two **linear step-size papers** complete the optimizer thread. Swift-Sarsa (Javed & Sutton) is a **4-page RLDM 2025 extended abstract**. It combines SwiftTD with true online Sarsa(λ), and was evaluated on a new linear **operant-conditioning benchmark**, not Atari. No seeds are stated and there is no Stream-X comparison ([arXiv 2507.19539](https://arxiv.org/abs/2507.19539)). The Atari prediction results belong to SwiftTD (RLC 2024).

**Intentional, FSD and AQ(λ) converge on the same object.** All three use a diagonal (∇f)² preconditioner with traces, and differ mainly in where it sits:
- FSD puts the step **inside the trace**.
- AQ(λ) and Intentional put the scaling **outside**.
- Intentional adds an output-space scalar.

**None of the three cites or runs the other two.** QRC(λ), Intentional and AQ(λ) share only StreamQ/StreamAC as a common baseline ([followups across arXiv 2604.19033, 2605.06764, 2611.29178](https://arxiv.org/pdf/2611.29178)).

### Extensions beyond the optimizer

**Representation.** Streaming SPR (Nilaksh, Clavaud, Reymond, Rivest, Chandar; arXiv preprint, no venue stated) found that **naively adding a self-predictive loss hurts Stream Q(λ)**, because the RL and auxiliary gradients conflict (negative cosine similarity). An "orth2" projection of the SPR update against the ObGD update recovers performance, raising Atari IQM at 100M frames from 0.44 to 0.56. "orth" lifts QRC(λ) from 0.03 to 0.80, and effective rank grows sharply. The authors acknowledge "a performance gap persists" for the ObGD agent ([arXiv 2602.09396](https://arxiv.org/pdf/2602.09396); [code](https://github.com/chandar-lab/stream-rep-rl)).

**Memory.**
- **Recurrent streaming RL** (Farr, Reddi, D'Eramo, Peters; RLC 2026 workshop "RL in Big Worlds") combines Recurrent Trace Units with exact real-time recurrent learning (RTRL), at linear cost, with Stream AC(λ) and QRC(λ). Results are IQM over **only 5 seeds**. RTU-RTRL holds MemoryChain performance up to length 64, where truncated baselines collapse. On POPGym the two streaming methods *jointly* solve all five tasks, though neither does alone. On masked MuJoCo it fails on Walker2d-P, and the authors "do not claim state-of-the-art" ([arXiv 2605.24709](https://arxiv.org/pdf/2605.24709)).
- **Streaming Recurrent Memory** (Elsayed, Pham, Mahmood; arXiv Oct 2026; abstract-level only) proposes a recurrence trainable with one-step BPTT that can recall by content or time. It reports near-perfect success on an associative T-Maze trained with per-step Stream-AC, compared against RTU ([arXiv 2610.34833](https://arxiv.org/abs/2610.34833)).

**Reward.** Differential TD for episodic problems (De Asis, Elsayed, He; RLC 2026) treats reward centering as potential-based shaping with a terminal value of −b/(1−γ). It is not applicable to undiscounted problems. With 30 runs, differential Stream Q(0.8) improves on every MinAtar game except Breakout, where they tie. Differential Stream AC improves on Ant and HalfCheetah and is no worse elsewhere. PopArt, tested for the first time in streaming, was "less consistent" and not significant on MuJoCo ([arXiv 2605.04368](https://arxiv.org/pdf/2605.04368)).

**Batch-to-stream.** S2AC and SDAC (De Monte, Cederle, Susto; NeurIPS 2026 RL4XS workshop) are streaming SAC and TD3-style agents. Both use an **ObGD critic with traces**; S2AC's actor uses Adam without traces. Over 10 seeds and 20M steps they are "competitive with Stream AC(λ) without any method dominating". The paper's ObGD–SGDC equivalence implies that **batch critics should be pre-trained with clipped SGD, not Adam**, so the switch to streaming does not collapse the policy ([arXiv 2603.08588](https://arxiv.org/pdf/2603.08588)).

**Sparsity and activations.**
- [Ma et al., ICML 2025](https://arxiv.org/html/2506.17204) find that static random sparsity improves deep RL scaling and resists plasticity loss. A streaming-RL section (5 seeds, 2M steps) reports consistent benefits from sparsity across ratios and widths.
- Lan, Vasan & Mahmood's **elephant activations** produce sparse outputs and sparse gradients to cut forgetting. They are tested on streaming regression and value-based RL ([arXiv 2509.19159](https://arxiv.org/abs/2509.19159); abstract-level).

**Robots.**
- The robotics adaptation study (Vitchutripop et al.; arXiv, no venue) is **simulation-only** (ManiSkill3, 5 seeds). The robot is pretrained with batch PPO, then adapted by streaming. On the quadruped, maximum success rate was:

  | Method | Broken leg | Goal shift | Slippery floor |
  |---|---|---|---|
  | ObGD | 0.936 | 0.808 | 0.420 |
  | AdaptiveObGD | **0.968** | 0.656 | 0.368 |
  | AdaptiveObGD + LayerNorm | 0.864 | **0.848** | **0.676** |
  | Adam | 0.188 | 0.108 | 0.032 |
  | Batch PPO | 0.412 | 0.060 | 0.004 |

  The top four streaming variants beat batch on-policy methods by 60% in maximum success on average ([arXiv 2609.28807](https://arxiv.org/pdf/2609.28807)).
- Incremental Residual RL (Nagahisa et al.; IEEE RO-MAN 2026; abstract-level) learns a residual policy over a base controller with no buffer or batches, for social navigation on edge hardware. It matches replay methods in simulation and adapts on a real robot ([arXiv 2604.07945](https://arxiv.org/abs/2604.07945)).

### Method comparison

| Method (venue) | Setting | Optimizer / step rule | Normalization & init | Benchmarks | Seeds | Key verified result |
|---|---|---|---|---|---|---|
| Stream TD/Q/SARSA/AC(λ), v1–v2 ([2410.14606v1](https://arxiv.org/pdf/2410.14606v1); NeurIPS 2024 workshop poster) | On-policy AC, Watkins Q, prediction | ObGD, α=1, κ=2 (value) / 3 (policy); Adaptive ObGD in App. B | Welford obs norm, reward-trace scaling, LayerNorm (no affine), 90% SparseInit | MuJoCo, DMC (20M), Atari (200M frames), MinAtar, ETTm2 prediction | 30 (10 on Atari) | Beats PPO1/SAC1/PPO on all 20M tasks and SAC on Dog; vs Rainbow-paper DQN, 9 wins / 6 losses on Atari; ObGD largest ablation effect |
| Stream-X v3 ([2410.14606v3](https://arxiv.org/pdf/2410.14606v3); arXiv preprint, Sep 2026) | Adds Stream-SARSA, Stream-RAC | StreamingOptimizer, leaky max of \|δz\|, β=0.99995, α=1e-4 to 3e-4 | Same + layer-aware 95% SparseInit; reward trace resets per episode | 58 Atari (200M frames), 50 MuJoCo/DMC (5M), friction-shift Ant, Open Ant robot, ESP32-S3 | 30; Ant 60; ESP32 5; robot 1 | Median 0.99 (Stream-Q) vs DQN-1M 0.672; 0.73 (Stream-AC) vs 1.00 batch; baselines ≈0 |
| AVG ([2411.15370](https://arxiv.org/abs/2411.15370); NeurIPS 2024) | Reparameterized AC, no target | Adam (β₁ mostly 0), per-task tuned | Welford obs norm, penultimate L2 norm, σ_δ TD scaling, orthogonal init | MuJoCo, DMC Dog, visual reacher, UR5, Create 2 | 30 sim, 5 robot | Only incremental method learning broadly; no benefit from target nets; 37 ms/update on Jetson |
| SwiftTD ([RLJ 2024](https://rlj.cs.umass.edu/2024/papers/Paper111.html)) | Linear prediction | True online TD(λ) + step-size optimization + bound + decay | Linear features | Atari-derived prediction tasks | Unverified | Beats TD(λ) and true online TD(λ); robust to hyperparameters (via abstract) |
| Swift-Sarsa ([2507.19539](https://arxiv.org/abs/2507.19539); RLDM 2025 abstract) | Linear control | SwiftTD per action | Binary features | Operant-conditioning benchmark | Not stated | Near-optimal lifetime reward over wide parameter range |
| QRC(λ) ([2507.09087](https://arxiv.org/pdf/2507.09087); RLC 2025) | Gradient-TD control, 3 traces | SGD | Stream-X wrappers + sparse init | MinAtar (5M) | 30 | Beats StreamQ and Q(λ) on all 5 MinAtar games (figure-only) |
| Streaming SPR ([2602.09396](https://arxiv.org/pdf/2602.09396); preprint) | Q agents + SPR auxiliary loss | ObGD (RL) + SGD (aux), orthogonalized | Stream-X recipe | Atari-26 (40M/100M), MinAtar, Octax | 5 | StreamQ IQM 0.44→0.56 (100M); QRC 0.03→0.80; naive SPR hurts StreamQ |
| S2AC / SDAC ([2603.08588](https://arxiv.org/pdf/2603.08588); NeurIPS 2026 RL4XS workshop) | Streaming SAC/TD3, batch→stream | ObGD critic with traces; Adam actor (S2AC) | Streaming obs/reward norm; α₀/σ_r entropy | 12 MuJoCo/DMC (20M) | 10 | Task-dependent parity with Stream AC(λ); ObGD ≡ SGDC at κ=2, \|δ\|>1 |
| Intentional TD/Q/PG ([2604.19033](https://arxiv.org/pdf/2604.19033); ICML 2026 per repo) | Value and policy gradient | α = η/‖∇f‖² (NLMS), RMSProp ρ, trace-aware σ̄ | Stream-X recipe kept | MuJoCo, DMC (5M), MinAtar, Atari (200M frames) | 30 | Beats StreamAC on 5/6 MuJoCo; ≈140× fewer FLOPs than SAC per update |
| Differential Stream-Q/AC ([2605.04368](https://arxiv.org/pdf/2605.04368); RLC 2026) | Reward-centered, episodic | ObGD (Stream-X) | Reward centering vs PopArt | Grid world, MinAtar, MuJoCo, Painful Reacher | 30 (100 tabular) | Gains on MinAtar except Breakout; Ant and HalfCheetah; PopArt inconsistent |
| Streaming DQN/C51, AQ(λ) ([2605.06764](https://arxiv.org/pdf/2605.06764); RLC 2026, RLJ Paper131) | No replay, no target; distributional | Adam ε=0.01; AQ(λ) naive-placement RMS traces | Stream-X recipe; C51 bounded loss | MinAtar, Atari-55 (50M steps), tuned once on Atari-5* | 7 Atari, 9 MinAtar | IQM ≈ StreamQ; AQ(λ) >0.65 probability of improvement; mean HNS "double" (abstract) vs "three times" (§6) |
| RTU-RTRL streaming ([2605.24709](https://arxiv.org/pdf/2605.24709); RLC 2026 workshop) | Partial observability | ObGD (AC) / SGD+clip (QRC) | 90% sparse, obs/reward norm, width 64 | MemoryChain, POPGym, masked MuJoCo | 5 (IQM) | Holds to length 64; two methods jointly solve 5 POPGym tasks |
| Robotics adaptation ([2609.28807](https://arxiv.org/pdf/2609.28807); arXiv) | Pretrain-then-stream | Adam / ObGD / AdaptiveObGD (± LN, CBP) | LayerNorm variant | ManiSkill3 quadruped, Franka, G1 (sim) | 5 | ObGD-family ≫ Adam and batch PPO; best variant task-dependent |
| FSD, ARC(λ) ([2611.29178](https://arxiv.org/abs/2611.29178); NeurIPS 2026) | Any trace algorithm | Diagonal Fisher step inside the trace | Stream-X recipe | 7 MuJoCo, 5 MinAtar | 30 | Q(λ)/QRC(λ)+FSD beat StreamQ on all MinAtar; mixed vs DQN |
| Streaming Recurrent Memory ([2610.34833](https://arxiv.org/abs/2610.34833); arXiv) | Memory under streaming | Stream-AC, 1-step BPTT | — | Associative recall, online LM, T-Maze | Abstract-level | Near-perfect T-Maze; beats recurrent baselines |
| Network sparsity ([2506.17204](https://arxiv.org/html/2506.17204); ICML 2025) | Mostly batch; streaming section | Stream-X | Static sparsity vs SparseInit | Streaming control | 5 (2M steps) | Sparsity helps consistently across ratios and widths |
| IRRL ([2604.07945](https://arxiv.org/abs/2604.07945); RO-MAN 2026) | Incremental residual RL | Incremental (details unread) | — | Social navigation, sim + real | Abstract-level | Matches replay methods in sim; adapts on real robot |

The table shows a pattern. The **strong form of the stream barrier**, that batch methods cannot stream, is contradicted by Revisiting Adam. Streaming C51 with large-ε Adam and a bounded loss matches StreamQ on Atari, and DQN and C51 beat StreamQ on MinAtar. The **strong form of "streaming matches batch"** is not supported for continuous control: Stream-AC's 0.73 is below 1.00, Intentional AC is the strongest single streaming actor-critic reported, and FSD still trails PPO on Walker2d.

The two Atari-scale optimizer claims, Intentional-Q and AQ(λ), have **never been compared**, and they use different game sets and budgets. Within this literature, **MinAtar is a weak proxy for Atari**. QRC(λ)'s reversal shows this, and so does stream-x v1's own observation that MinAtar does not exhibit the barrier.

## Streaming agents are continual learners, so plasticity caps them

A streaming agent never stops learning and has no buffer to re-fit from. Under [Abel et al.'s definition (NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d8cf1247786d6dfeefeeb53b8b5f6d7-Abstract.html) it is a continual learner by construction ([Khetarpal et al. 2022](https://jair.org/index.php/jair/article/download/13673/26878) reviews continual RL). Loss of plasticity therefore bounds its long-run performance directly. The main findings on plasticity:
- **Loss of plasticity in standard deep learning:** under continual training, networks lose plasticity until they learn no better than a shallow network. **Continual backprop** maintains it by reinitializing low-utility units ([Dohare et al., Nature 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/); [CBP, arXiv 2108.06325](https://arxiv.org/abs/2108.06325)).
- **Several mechanisms, two remedies:** Lyle et al. separate dormancy, norm growth, rank collapse and target-scale shift, and find that **LayerNorm plus weight decay** preserves plasticity, including on ALE ([PMLR v274](https://proceedings.mlr.press/v274/lyle25a.html)).
- **Effective learning-rate decay:** a later NeurIPS 2024 paper shows that under normalization, **parameter-norm growth acts as effective learning-rate decay**, which Normalize-and-Project (NaP) fixes ([arXiv 2407.01800](https://arxiv.org/pdf/2407.01800)). This bears directly on stream-x, which pairs LayerNorm with no weight decay or projection.
- **Capacity loss** with InFeR regularization ([Lyle, Rowland & Dabney, ICLR 2022](https://arxiv.org/abs/2204.09560)).
- **Implicit under-parameterization**, a feature-rank collapse from bootstrapping ([Kumar et al., ICLR 2021](https://arxiv.org/abs/2010.14498)).
- **Dormant-neuron recycling** with ReDo ([Sokar et al. 2023](https://proceedings.mlr.press/v202/sokar23a.html)).
- **CReLU** for cycling-Atari plasticity loss ([Abbas et al. 2023](https://proceedings.mlr.press/v232/abbas23a.html)).
- **L2 Init**, regularization toward the initial weights ([Kumar, Marklund & Van Roy](https://proceedings.mlr.press/v274/kumar25a.html)).
- **UPGD**, tested in streaming *supervised* learning with hundreds of non-stationarities ([Elsayed & Mahmood, ICLR 2024](https://arxiv.org/abs/2404.00781v1)).
- **Weight clipping** ([Elsayed et al., RLC 2024](https://arxiv.org/abs/2407.01704)).

Two corrections to commonly repeated attributions. **Shrink-and-perturb** was introduced to close a warm-starting *generalization* gap, not to restore trainability ([Ash & Adams, NeurIPS 2020](https://arxiv.org/abs/1910.08475)); its plasticity use comes later. **"Overcoming Policy Collapse in Deep RL"** by Dohare, Lan and Mahmood is an **EWRL 2023 workshop paper** with no arXiv preprint. arXiv 2303.07507 is Abbas et al. Its β₁ = β₂ recommendation is known only secondhand, via [Ellis et al.'s Adam-Rel](https://arxiv.org/pdf/2412.17113).

**Some Adam remedies do not transfer to streaming**: resetting moments at target-network boundaries ([Asadi et al. 2023](https://arxiv.org/abs/2306.17833)) and Adam-Rel's timestep reset. These assume target-update events that streaming agents lack. Momentum in TD has also been argued to be biased by stale gradients ([Bengio, Pineau & Precup, "Correcting Momentum in TD Learning", arXiv 2106.03955](https://arxiv.org/abs/2106.03955)). The earlier survey cited a wrong ID for this paper. StreamingOptimizer, AQ(λ) and FSD all avoid a first moment, and this momentum-bias argument may be part of why.

v3 itself reports dormant units, effective rank and weight norms for Stream-AC over 30M steps, but cautions that these "do not by themselves establish preserved plasticity" ([v3 App. F](https://arxiv.org/pdf/2410.14606v3)). The Ant friction experiment is the closest thing to a plasticity test. The authors cannot tell whether recovery reflects retained representations, relearning, or both.

| Remedy | Streaming-compatible? | Tested inside a streaming deep RL agent? |
|---|---|---|
| LayerNorm (no affine) | Yes (per-sample) | **Yes**: stream-x; large effect on Hopper/Walker2d (v1), Humanoid and Frostbite (v3) |
| Sparse initialization | Yes | **Yes**: stream-x (mainly speed in v1); Intentional is more robust without it |
| Static network sparsity | Yes | **Yes**: [Ma et al. 2025](https://arxiv.org/html/2506.17204) streaming section, 5 seeds |
| Welford obs norm, reward-trace scaling, TD-error scaling | Yes | **Yes**: stream-x, AVG |
| Penultimate L2 normalization | Yes | **Yes**: AVG |
| Bounded / intentional / preconditioned optimizers | Yes | **Yes**: ObGD, AdaptiveObGD, StreamingOptimizer, Intentional, Adam-ε, FSD |
| Bounded distributional loss (C51) | Yes | **Yes**: Revisiting Adam |
| Reward centering | Yes | **Yes**: differential Stream-Q/AC, consistent gains |
| PopArt | Yes | **Partly**: baseline in differential TD; inconsistent, not significant on MuJoCo |
| Self-predictive auxiliary loss (SPR) | Yes, with gradient orthogonalization | **Yes**: Streaming SPR; naive version hurts |
| Continual backprop | Yes (running utilities) | **Partly**: an AdaptiveObGD+CBP variant in the robotics sim study; no long-horizon test |
| Elephant activations | Yes | **Partly**: streaming regression and value-based RL (abstract-level) |
| UPGD, ReDo, L2 Init, shrink-and-perturb, CReLU, weight clipping | Yes (ReDo needs running activation statistics) | **No**: UPGD and CBP mainly in streaming *supervised* learning |
| NaP, weight decay with LayerNorm, symlog/two-hot, weight normalization | Yes | **No** |
| Last-layer resets, plasticity injection | Problematic: rely on replay to re-fit | **No** |
| BatchNorm (CrossQ) | No: needs multi-sample statistics | **No** |
| Moment resets, Adam-Rel | No: tied to target-update boundaries | **No** |

## The research agenda favors controlled comparisons over new optimizers

The gaps below are where the verified literature has **no published work** or only conflicting evidence. They are ordered roughly from most to least tractable for a new project.

| # | Open problem | Evidence it is open | Suggested first experiment |
|---|---|---|---|
| 1 | **Unified optimizer benchmark** | ObGD, StreamingOptimizer, Intentional, AQ(λ), FSD, QRC(λ) share only StreamQ/AC as baseline; none cites the others ([2604.19033](https://arxiv.org/pdf/2604.19033), [2605.06764](https://arxiv.org/pdf/2605.06764), [2611.29178](https://arxiv.org/abs/2611.29178)); v3 has no ObGD vs StreamingOptimizer run | One codebase on the v3 recipe; MinAtar + Atari-26 + 10 MuJoCo/DMC tasks; 30 seeds; one configuration per method; report IQM, mean and FLOPs |
| 2 | **Preconditioner placement relative to the trace** | FSD proves naive placement breaks equivalence; AQ(λ) and Intentional use outside placement; never tested empirically across papers | Same diagonal (∇f)² estimate, inside vs outside the trace, in Q(λ) and AC(λ); measure fixed-point drift in linear TD and return in deep agents |
| 3 | **MinAtar → Atari transfer** | QRC(λ) wins MinAtar, loses badly on Atari-26 ([2602.09396](https://arxiv.org/pdf/2602.09396)); v1 says MinAtar lacks a stream barrier | Rank 5+ streaming methods on both suites; report rank correlation; propose a small "barrier-exhibiting" dev set |
| 4 | **Convergence and stability theory** | No analysis of ObGD, StreamingOptimizer or Stream TD(λ) found; ObGD bound is a heuristic ([v1 §3.2](https://arxiv.org/pdf/2410.14606v1)) | Analyze per-coordinate bounded semi-gradient TD in linear/NTK regime; relate to AlphaBound and Tsitsiklis–Van Roy; use the ObGD ≡ clipped-SGD view ([2603.08588](https://arxiv.org/pdf/2603.08588)) |
| 5 | **Plasticity over long non-stationary streams** | Only Ant friction (v3) and 1.5M-step sim adaptation ([2609.28807](https://arxiv.org/pdf/2609.28807)); stream-x has LayerNorm without weight decay/NaP | Stream-AC/Q + {weight decay, NaP, CBP, UPGD, L2 Init} on cycling Atari or 10+ friction regimes, ≥50M steps; track effective LR, dormancy, rank |
| 6 | **Width and depth scaling** | v3's 1/d argument against ObGD; sparsity helps scaling ([2506.17204](https://arxiv.org/html/2506.17204)); nets are 128–512 wide; residual nets named as future work | Width sweep ×{ObGD, StreamingOptimizer, Intentional, FSD} × sparsity; check whether the per-parameter optimizers remove ObGD's slowdown |
| 7 | **Evaluation protocol** | v1 zeroed diverged methods; v3 uses all-best normalization including Stream-X and per-task-tuned baselines vs one config; AQ(λ) mean vs IQM conflict; Atari DQN numbers borrowed from Rainbow paper | Re-score published curves under a common protocol; report both one-config and per-task-tuned baselines, IQM with stratified bootstrap, and divergence rates |
| 8 | **Reward/value-scale handling** | Reward centering helps; PopArt inconsistent ([2605.04368](https://arxiv.org/pdf/2605.04368)); C51's bounded loss key ([2605.06764](https://arxiv.org/pdf/2605.06764)); symlog/two-hot untested | Stream-Q(λ) with return-std scaling vs centering vs symlog vs two-hot categorical head, on Atari without reward clipping |
| 9 | **Off-policy streaming beyond Watkins cuts** | QRC(λ) is the only gradient-TD streaming method and is weak on Atari; no emphatic or importance-sampling streaming study; v1 and v3 name off-policy as future work | Streaming GVF prediction under behavior-policy mismatch; QRC(λ)+FSD vs ETD(λ) critics in Stream-RAC |
| 10 | **Memory and partial observability** | RTU-RTRL (5 seeds) and SRM (abstract-level) are the only two papers | SRM vs RTU-RTRL vs frame-stacking on POPGym and Forager ([RLJ 2026](https://rlj.cs.umass.edu/2026/papers/Paper39.html)) with 30 seeds |
| 11 | **Model-based streaming RL** | Named as future work in v1 and v3; citation crawl found none | One-step latent model trained with bounded updates; Dyna-style planning from the current state only (no stored transitions) |
| 12 | **Exploration** | Only ε-greedy and sign(δ)-entropy; no streaming intrinsic-motivation paper found | Online RND-style novelty bonus with streaming normalization on hard-exploration Atari games in v3's 58-game list |
| 13 | **Deployment: edge, robots, batch→stream** | ESP32 Pong and Open Ant are single demos; AVG robots 5 runs; batch→stream needs SGDC pre-training ([2603.08588](https://arxiv.org/pdf/2603.08588)); Physical Atari platform exists ([RLJ 2026](https://rlj.cs.umass.edu/2026/papers/Paper102.html)) | Streaming agents on Physical Atari or a microcontroller with multiple seeds; pretrain with SGDC vs Adam, then stream under real-time cycle constraints |
| 14 | **Unchecked literature** | OpenReview not searchable; HANQ and "LayerNorm in deep Q-learning" records unresolved | Before committing, read HANQ and recent ICLR submissions; they may overlap items 1, 6 or 8 |

Three cheap experiments could move the field the most.
- **A width sweep comparing ObGD with StreamingOptimizer.** This would directly test v3's 1/d argument, which so far is analytical only.
- **Adding weight decay or NaP to a LayerNorm stream-x agent.** This would test whether Lyle et al.'s effective-learning-rate mechanism limits long-horizon streaming.
- **Replacing Stream-Q's squared TD loss with C51's bounded categorical loss while keeping StreamingOptimizer.** This would show whether loss boundedness or the optimizer explains Revisiting Adam's parity.

Each needs only the public [streaming-drl](https://github.com/mohmdelsayed/streaming-drl), [Intentional_RL](https://github.com/sharifnassab/Intentional_RL) or [stream-rep-rl](https://github.com/chandar-lab/stream-rep-rl) code.

## Conclusion

The verified record changes the story the earlier survey told in two ways. First, **the optimizer, not LayerNorm, carried stream-x**. ObGD was the largest v1 ablation effect, and the authors' own revision replaced it. Every successful variant since then bounds how far a single sample can move parameters or outputs:
- StreamingOptimizer's |Δᵢ| < α;
- Intentional's NLMS step;
- AQ(λ)'s clipped δ with RMS traces;
- FSD's preconditioned trace;
- ObGD itself, which equals clipped SGD.

Streaming stability looks like the 1990s step-size agenda (NLMS, IDBD, Autostep, AlphaBound) scaled to deep networks, with normalization keeping those bounds well-scaled. Second, **the evidence that streaming matches batch is real but protocol-dependent**:
- Stream-Q's Atari lead rests on a normalization that includes Stream-X itself and compares one configuration against per-task-tuned baselines.
- Continuous control still trails batch actor-critics.
- MinAtar wins can reverse on Atari.

For a new project, the most defensible contributions are therefore not another optimizer. They are the missing infrastructure: a controlled, compute-accounted comparison of the six update rules on a benchmark that actually exhibits the stream barrier; long-horizon non-stationary streams where plasticity remedies finally get tested inside streaming agents; and a first stability analysis of per-coordinate bounded semi-gradient TD. The design question worth testing is whether *where* the preconditioner sits relative to the eligibility trace matters at scale. FSD proves that it matters in principle, and nobody has measured whether it matters in practice.

## References

Venues are as verified in the notes. "Abstract-level" means only the abstract or citation record was read. "Bibliographic record" means the title, venue and year were checked, but not the full text.

**Core streaming deep RL**
- Elsayed, M., Vasan, G., Mahmood, A. R. (2024; v3 2026 adds Lupu, E. S.). Streaming Deep Reinforcement Learning Finally Works. arXiv 2410.14606 v1 (18 Oct 2024), v2 (6 Dec 2024), v3 (21 Sep 2026). https://arxiv.org/abs/2410.14606 ; https://arxiv.org/pdf/2410.14606v1 ; https://arxiv.org/pdf/2410.14606v2 ; https://arxiv.org/pdf/2410.14606v3
- The same work as a NeurIPS 2024 Workshop poster (Fine-Tuning in Modern Machine Learning: Principles and Scalability): "Deep Reinforcement Learning Without Experience Replay, Target Networks, or Batch Updates". https://neurips.cc/virtual/2024/101649
- Official code: https://github.com/mohmdelsayed/streaming-drl
  - 2024 branch: https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2024/optim.py ; https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2024/normalization_wrappers.py ; https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2024/sparse_init.py ; https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2024/stream_ac_continuous.py ; https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2024/stream_q.py
  - 2026 branch: https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2026/optimizer.py ; https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2026/stream_rac_continuous.py ; https://raw.githubusercontent.com/mohmdelsayed/streaming-drl/2026/sparse_init.py
- Vasan, G., Elsayed, M., Azimi, S. A., He, J., Shahriar, F., Bellinger, C., White, M., Mahmood, A. R. (2024). Deep Policy Gradient Methods Without Batch Updates, Target Networks, or Replay Buffers (AVG). NeurIPS 2024. https://arxiv.org/abs/2411.15370 ; https://arxiv.org/pdf/2411.15370v2 ; https://proceedings.neurips.cc/paper_files/paper/2024/hash/019ef89617d539b15ed610ce8d1b76e1-Abstract.html ; video https://youtu.be/cwwuN6Hyew0

**Follow-ups 2024–2026 (streaming)**
- Javed, K., Sharifnassab, A., Sutton, R. S. (2024). SwiftTD: A Fast and Robust Algorithm for Temporal Difference Learning. RLJ 2:840–863 (RLC 2024). https://rlj.cs.umass.edu/2024/papers/Paper111.html (full text not read)
- Javed, K., Sutton, R. S. (2025). Swift-Sarsa. RLDM 2025 extended abstract. https://arxiv.org/abs/2507.19539
- Elelimy, E., Daley, B., Patterson, A., Machado, M. C., White, A., White, M. (2025). Deep Reinforcement Learning with Gradient Eligibility Traces (QRC(λ)). RLJ/RLC 2025. https://arxiv.org/abs/2507.09087 ; https://rlj.cs.umass.edu/2025/papers/Paper302.html ; code https://github.com/esraaelelimy/gtd_algos
- Nilaksh, Clavaud, A., Reymond, M., Rivest, F., Chandar, S. (2026). Squeezing More from the Stream (Streaming SPR). arXiv preprint (venue not stated). https://arxiv.org/abs/2602.09396 ; code https://github.com/chandar-lab/stream-rep-rl
- De Monte, R., Cederle, M., Susto, G. A. (2026). Batch-to-Streaming Deep Reinforcement Learning for Continuous Control (S2AC/SDAC). NeurIPS 2026 Workshop RL4XS (v3). https://arxiv.org/abs/2603.08588 ; code https://github.com/mcederle99/batch2streamDRL
- Sharifnassab, A., Elsayed, M., De Asis, K., Mahmood, A. R., Sutton, R. S. (2026). Intentional Updates for Streaming Reinforcement Learning. ICML 2026 (per the official repo; the PMLR page was not opened). https://arxiv.org/abs/2604.19033 ; https://github.com/sharifnassab/Intentional_RL ; https://proceedings.mlr.press/v306/sharifnassab26a.html
- De Asis, K., Elsayed, M., He, J. (2026). Extending Differential Temporal Difference Methods for Episodic Problems. RLC 2026 (RLJ Paper33). https://arxiv.org/abs/2605.04368 ; https://rlj.cs.umass.edu/2026/papers/Paper33.html
- Gogianu, F., Lutu, A. C., Pascanu, R. (2026). Revisiting Adam for Streaming Reinforcement Learning. RLC 2026 (RLJ Paper131; arXiv states no venue). https://arxiv.org/abs/2605.06764 ; https://rlj.cs.umass.edu/2026/papers/Paper131.html
- Farr, N., Reddi, A., D'Eramo, C., Peters, J. (2026). Streaming Reinforcement Learning under Partial Observability with Real-Time Recurrent Learning. RLC 2026 Workshop "RL in Big Worlds". https://arxiv.org/abs/2605.24709
- Vitchutripop, T., Quarles, A., Zhang, W., Xue, R., Rakita, D. (2026). An Analysis of Streaming Deep RL for Adaptive Continual Learning in Robotics. arXiv (no venue). https://arxiv.org/abs/2609.28807
- Elsayed, M., Pham, M., Mahmood, A. R. (2026). Streaming Recurrent Memory. arXiv (abstract-level). https://arxiv.org/abs/2610.34833
- Elelimy, E., White, M. (2026). On Adaptive Step Sizes for Eligibility Traces in Deep RL (FSD). NeurIPS 2026. https://arxiv.org/abs/2611.29178 ; code https://github.com/esraaelelimy/ada_traces
- Nagahisa, H., Matsumoto, K., Tomita, Y., Hyodo, Y., Kurazume, R. (2026). Incremental Residual RL Toward Real-World Learning for Social Navigation. IEEE RO-MAN 2026 (abstract-level). https://arxiv.org/abs/2604.07945
- Ma, G., Li, L., Wang, Z., Shen, L., Bacon, P.-L., Tao, D. (2025). Network Sparsity Unlocks the Scaling Potential of Deep RL. ICML 2025 (streaming section). https://arxiv.org/html/2506.17204
- Lan, Q., Vasan, G., Mahmood, A. R. (2025). Efficient RL by Reducing Forgetting with Elephant Activation Functions. arXiv (abstract-level). https://arxiv.org/abs/2509.19159

**Adjacent, not streaming (or not RL control)**
- Vincent, T., et al. (2026). Gradient Iterated Temporal-Difference Learning. RLC 2026. Batch, uses replay. https://arxiv.org/abs/2603.07833 ; https://rlj.cs.umass.edu/2026/papers/Paper27.html
- Vincent, T., et al. (2025). Bridging the Performance Gap Between Target-Free and Target-Based RL (iS-QL). Uses replay. https://arxiv.org/abs/2506.04398
- Panahi, P. M., Ashrafi, A., Du, H., Patterson, A., White, M., White, A. (2026). Endpoint Replay. RLC 2026. Small-buffer alternative to streaming. https://arxiv.org/abs/2607.25123
- Anand, N., Precup, D. (2026). Permanent and Transient Representations for Continual RL. https://arxiv.org/abs/2611.07327
- Behdin, P., Roice, K., Mesbahi, G. (2026). Position: Deployed RL should be Continual. https://arxiv.org/abs/2606.04029
- Hamed, H., Naik, A., Bellinger, C., Mahmood, A. R. (2026). Rethinking the Suitability of RL Algorithms Under Practical Transfer Constraints. RLC 2026. https://arxiv.org/abs/2607.17326
- Nagahisa, H., et al. (2026). Performance-Preserving Online Adaptation in Social Navigation via Diffusion Steering. Streaming status unclear. https://arxiv.org/abs/2609.24317
- Durán-Martín, G., Sánchez-Betancourt, L., Cartea, Á., Murphy, K. (2025). Martingale Posterior Neural Networks. NeurIPS 2025. Replay-free, but bandits and Bayesian optimization only. https://arxiv.org/abs/2506.11898
- Jadhav, A., et al. (2026). Streaming Failure Forecasting. Supervised, not RL. https://arxiv.org/abs/2611.11688
- Javed, K., Modayil, J., Kennickell, G., Sutton, R. S., Carmack, J. (2026). Physical Atari. RLC 2026. Platform; streaming status unclear. https://rlj.cs.umass.edu/2026/papers/Paper102.html
- Mohamed, M. A., et al. (2026). AgarCL. RLC 2026. https://rlj.cs.umass.edu/2026/papers/Paper23.html ; Tang, S., et al. (2026). Forager. RLC 2026. https://rlj.cs.umass.edu/2026/papers/Paper39.html
- Veselý, et al. (2026). Trace-Mediated Peak Bias. https://arxiv.org/abs/2606.04735 ; Liu, et al. (2026). K-prop. https://arxiv.org/abs/2611.12530
- Unchecked citation records (no arXiv ID found): Snyder & Wei, "HANQ: Hypergradients, Asymmetry, and Normalization for Fast and Stable Deep Q-Learning"; Snyder, Daneshmand & Wei, "How Does Layer Normalization Improve Deep Q-learning?". Listed in https://api.semanticscholar.org/graph/v1/paper/arXiv:2410.14606/citations

**Classical foundations**
- Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. Machine Learning 3:9–44. https://link.springer.com/article/10.1007/BF00115009 (bibliographic record)
- Watkins, C., Dayan, P. (1992). Q-learning. Machine Learning 8:279–292. https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf
- Peng, J., Williams, R. J. (1996). Incremental Multi-Step Q-Learning. Machine Learning 22:283–290. https://mlanthology.org/mlj/1996/peng1996mlj-incremental (DOI reported inconsistently)
- Singh, S., Sutton, R. S. (1996). Replacing eligibility traces. https://link.springer.com/article/10.1007/BF00114726 (not re-checked)
- Sutton, R. S., Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2nd ed. http://incompleteideas.net/book/RLbook2020.pdf
- Tsitsiklis, J., Van Roy, B. (1997). An analysis of TD learning with function approximation. https://www.mit.edu/%7Ejnt/Papers/J063-97-bvr-td.pdf ; NeurIPS 1996 https://papers.nips.cc/paper/1996/hash/e00406144c1e7e35240afed70f34166a-Abstract.html
- Sutton, R. S., et al. (2009). Fast gradient-descent methods for TD learning with linear FA. https://www.cs.utexas.edu/~shivaram/readings/b2hd-SuttonMPBSSW2009.html
- Maei, H. R., et al. (2009). Convergent TD learning with nonlinear function approximation. https://proceedings.neurips.cc/paper/2009/hash/3a15c7d0bbe60300a39f76f8a5ba6896-Abstract.html
- Sutton, R. S., Mahmood, A. R., White, M. (2016). An emphatic approach to off-policy TD. JMLR 17. https://jmlr.org/papers/v17/14-488.html
- van Seijen, H., et al. (2016). True online TD(λ). JMLR 17. https://jmlr.org/papers/v17/15-599.html (not re-checked)
- van Hasselt, H., Sutton, R. S. (2015). Learning to predict independent of span. https://arxiv.org/abs/1508.04582
- Degris, T., White, M., Sutton, R. S. (2012). Off-Policy Actor-Critic. ICML 2012. https://arxiv.org/abs/1205.4839
- Liu, V., Kumaraswamy, R., Le, L., White, M. (2019). The Utility of Sparse Representations for Control in RL. AAAI 2019. https://arxiv.org/abs/1811.06626
- Mnih, V., et al. (2015). Human-level control through deep RL. https://klab.tch.harvard.edu/academia/classes/Neuro230/ReadingAssignments/MnihEtAlHassibis15NatureControlDeepRL.pdf
- Mnih, V., et al. (2016). A3C. https://proceedings.mlr.press/v48/mniha16.html
- van Hasselt, H., et al. (2018). Deep RL and the Deadly Triad. https://ar5iv.labs.arxiv.org/html/1812.02648
- Achiam, J., Knight, E., Abbeel, P. (2019). Towards characterizing divergence in deep Q-learning. https://arxiv.org/pdf/1903.08894
- Fellows, M., Smith, M., Whiteson, S. (2023). Why target networks stabilise TD learning. https://arxiv.org/pdf/2302.12537
- Ghiassian, S., et al. (2020). Improving performance in RL by breaking generalization in neural networks. https://arxiv.org/pdf/2003.07417
- Sutton, R. S. (1992). Adapting bias by gradient descent (IDBD). https://mlanthology.org/aaai/1992/sutton1992aaai-adapting
- Mahmood, A. R., Sutton, R. S., Degris, T., Pilarski, P. (2012). Tuning-free step-size adaptation (Autostep). https://era.library.ualberta.ca/items/e16809fa-8e07-48df-bddb-bd5bfaabdeae/download/5b36a953-c7b7-4965-9c81-c0476f51de91
- Dabney, W., Barto, A. (2012). Adaptive step-size for online TD learning (AlphaBound). AAAI 2012. https://ojs.aaai.org/index.php/AAAI/article/view/8313
- Kearney, A., et al. (2018). TIDBD. https://ar5iv.arxiv.org/html/1804.03334
- Sutton, R. S., Bowling, M., Pilarski, P. (2022). The Alberta Plan for AI Research. https://ar5iv.labs.arxiv.org/html/2208.11173
- Mahmood, A. R., et al. (2018). Benchmarking RL algorithms on real-world robots. CoRL 2018. https://proceedings.mlr.press/v87/mahmood18a.html
- Yuan, Y., Mahmood, A. R. (2022). Asynchronous RL for real-time control of physical robots. https://arxiv.org/abs/2203.12759v3
- Lin (1992), experience replay: https://link.springer.com/article/10.1007/BF00992699 ; Riedmiller (2005), NFQ: https://link.springer.com/chapter/10.1007/11564096_32 ; Tesauro (1995), TD-Gammon: https://dl.acm.org/doi/10.1145/203330.203343 (all not re-checked)

**Plasticity, normalization, optimizers and continual RL**
- Dohare, S., et al. (2024). Loss of plasticity in deep continual learning. Nature 632. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11338828/
- Dohare, S., Sutton, R. S., Mahmood, A. R. (2021). Continual Backprop. https://arxiv.org/abs/2108.06325
- Dohare, S., Lan, Q., Mahmood, A. R. (2023). Overcoming Policy Collapse in Deep RL. EWRL 2023 (workshop; full text not accessed). https://www.bohrium.com/paper-details/overcoming-policy-collapse-in-deep-reinforcement-learning/1133080218353795072-2000000
- Abbas, Z., Zhao, R., Modayil, J., White, A., Machado, M. C. (2023). Loss of plasticity in continual deep RL. CoLLAs 2023. https://proceedings.mlr.press/v232/abbas23a.html ; https://arxiv.org/abs/2303.07507
- Lyle, C., et al. (2023). Understanding plasticity in neural networks. https://ar5iv.labs.arxiv.org/html/2303.01486
- Lyle, C., et al. (2024). Disentangling the causes of plasticity loss. PMLR v274. https://proceedings.mlr.press/v274/lyle25a.html
- Lyle, C., et al. (2024). Normalization and effective learning rates in RL (NaP). NeurIPS 2024. https://arxiv.org/pdf/2407.01800
- Lyle, C., Rowland, M., Dabney, W. (2022). Understanding and Preventing Capacity Loss in RL (InFeR). ICLR 2022. https://arxiv.org/abs/2204.09560
- Kumar, A., Agarwal, R., Ghosh, D., Levine, S. (2021). Implicit Under-Parameterization Inhibits Data-Efficient Deep RL. ICLR 2021. https://arxiv.org/abs/2010.14498
- Kumar, S., Marklund, H., Van Roy, B. (2024). Maintaining plasticity via regenerative regularization (L2 Init). https://proceedings.mlr.press/v274/kumar25a.html
- Sokar, G., Agarwal, R., Castro, P. S., Evci, U. (2023). The dormant neuron phenomenon (ReDo). ICML 2023. https://proceedings.mlr.press/v202/sokar23a.html
- Nikishin, E., et al. (2022). The primacy bias in deep RL. https://arxiv.org/abs/2205.07802v1 ; (2023). Plasticity injection. https://proceedings.neurips.cc/paper_files/paper/2023/hash/75101364dc3aa7772d27528ea504472b-Abstract.html
- Elsayed, M., Mahmood, A. R. (2024). UPGD. ICLR 2024. https://arxiv.org/abs/2404.00781v1
- Elsayed, M., Lan, Q., Lyle, C., Mahmood, A. R. (2024). Weight Clipping for Deep Continual and RL. RLC 2024. https://arxiv.org/abs/2407.01704
- Ash, J., Adams, R. (2020). On Warm-Starting Neural Network Training (shrink-and-perturb). NeurIPS 2020. https://arxiv.org/abs/1910.08475
- van Hasselt, H., Guez, A., Hessel, M., Mnih, V., Silver, D. (2016). Learning values across many orders of magnitude (PopArt). NIPS 2016. https://arxiv.org/abs/1602.07714
- Hafner, D., Pasukonis, J., Ba, J., Lillicrap, T. Mastering Diverse Domains through World Models (DreamerV3; journal publication unverified). https://arxiv.org/abs/2301.04104
- Martens, J. (2010). Deep learning via Hessian-free optimization (sparse init). ICML 2010. https://mlanthology.org/icml/2010/martens2010icml-deep
- Asadi, K., Fakoor, R., Sabach, S. (2023). Resetting the optimizer in deep RL. https://arxiv.org/abs/2306.17833
- Ellis, B., et al. (2024). Adam on Local Time (Adam-Rel). NeurIPS 2024. https://arxiv.org/pdf/2412.17113
- Bengio, E., Pineau, J., Precup, D. (2020). Correcting Momentum in Temporal Difference Learning. NeurIPS Deep RL Workshop 2020. https://arxiv.org/abs/2106.03955
- Ball, P., et al. (2023). RLPD. https://arxiv.org/pdf/2302.02948 ; Bhatt, A., et al. (2024). CrossQ. https://arxiv.org/abs/1902.05605v4
- Moalla, S., et al. (2024). No representation, no trust. https://arxiv.org/pdf/2405.00662
- Klein, T., et al. (2024). Plasticity loss in deep RL: a survey. https://arxiv.org/pdf/2411.04832
- Khetarpal, K., Riemer, M., Rish, I., Precup, D. (2022). Towards continual RL. JAIR. https://jair.org/index.php/jair/article/download/13673/26878
- Abel, D., et al. (2023). A definition of continual RL. NeurIPS 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d8cf1247786d6dfeefeeb53b8b5f6d7-Abstract.html
