# Streaming RL: method summary and a unified framework

Part 1 summarizes every implemented method: the problem it addresses, its contribution,
and its concrete modifications. Part 2 derives one framework that expresses all of them,
so that a new method is a new combination or a new component, not a new agent file.
Section 2.7 maps the framework onto the code.

## Part 1. What each method contributes

### Foundations

| Method | Problem addressed | Contribution | Concrete modifications |
|---|---|---|---|
| **Classic Q(λ), SARSA(λ), AC(λ)**; Q-learning; IAC (`q_lambda_classic`, `ac_lambda_classic`, `q_learning`, `iac`) | — | The textbook streaming algorithms: semi-gradient TD, accumulating traces, SGD. With deep networks they are unstable (the "stream barrier"). | Reference point. No normalization, dense init, SGD. |
| **Stream-X 2024**: Stream Q(λ), SARSA(λ), AC(λ) (`stream_*_2024`) | One large TD error with a long trace overshoots the target and destabilizes learning when there is no batch to average over. | First streaming deep RL that matches batch methods on some tasks. Shows stability needs a *set* of ingredients, not one trick. | (1) **ObGD**: one global step size bounded so an update cannot overshoot: α/max(1, ακ·max(\|δ\|,1)·‖z‖₁). (2) Sparse init, 90% per layer. (3) Parameter-free LayerNorm. (4) Online observation normalization. (5) Reward divided by the running std of the discounted return. (6) Time-remaining feature. |
| **Stream-X 2026** (`stream_*_2026`) | ObGD's single global step is conservative: one large trace entry shrinks the step for all weights. | A simpler, stronger recipe and a much larger evaluation (50 control tasks, 58 Atari games), plus tuned one-sample baselines (DQN1, SAC1, PPO1, IAC). | (1) **StreamingOptimizer**: per-weight step α·δz/max-EMA(\|δz\|), so each weight moves less than α. (2) Global ERK sparse init at 95%. (3) Trace cut decided by the *next* action, sampled before the update. (4) Reward-scaling trace cleared after the terminal step. (5) **Stream-RAC**: soft-Q actor-critic with a reparameterized actor and no target network. |
| **DQN1, SAC1, PPO1** (`dqn1`, `sac1`, `ppo1`) | — | Negative baselines: batch algorithms with buffer 1, batch 1. They keep target networks and Adam and mostly fail. | Replay 1, batch 1, otherwise CleanRL defaults. |

### Step-size and optimizer methods

| Method | Problem addressed | Contribution | Concrete modifications (vs Stream-X 2024) |
|---|---|---|---|
| **Intentional updates** (`intentional_q`, `intentional_ac`) | Step sizes in parameter space have no meaning for the learner: the same α changes the prediction by wildly different amounts. | Specify the *intended change in the output*: each update moves the prediction by a fraction η of the TD error. η is scale-free and nearly task-independent. | Step α = η/√(σ̄·⟨z, ρz⟩) with RMSProp scaling ρ; δ capped at 20× its running RMS; for the actor, δ divided by its running mean magnitude; reward statistics not reset on truncation. |
| **AQ(λ)** (`aq_lambda`) | Belief that Adam-style normalization is incompatible with streaming and traces. | Shows Adam-like normalization works with traces when the second moment is taken over the gradient with a short window and δ is bounded. | Trace divided by √(EMA of g²) with decay γλ, applied outside the trace; δ clipped to ±1; no first moment. |
| **Streaming DQN / C51 with Adam** (`stream_dqn_adam`, `stream_c51_adam`) | Same belief, for one-step methods. | Plain Adam is a competitive streaming optimizer with long averaging (β = 0.999, 0.999), large ε and a bounded loss; distributional targets work in streaming. | No traces; Adam; Huber or C51 cross-entropy; no target network. |
| **FSD** (`q_lambda_fsd`, `qrc_lambda_fsd`, `ac_lambda_fsd`, `arc_lambda_fsd`) | With traces, *where* an adaptive step size is applied matters: scaling the whole trace by today's step size mis-weights old gradients. | Per-weight step sizes derived from function-space distance, applied **inside** the trace: each gradient is scaled by the step size of its own time. | z ← γλz + v̂⊙g with v̂ = α/√(EMA of (∇output)²); zero step where no gradient yet; trace cut before adding; entropy bonus untraced with its own EMA. |

### Target and objective methods

| Method | Problem addressed | Contribution | Concrete modifications |
|---|---|---|---|
| **QRC(λ)** (`qrc_lambda`) | Semi-gradient TD with off-policy targets and nonlinear networks has no convergence guarantee. | Gradient-TD with eligibility traces for deep RL: follows the true gradient of a TD objective. | Second network h ≈ E[δ\|s,a]; TDC correction term −z^h·∇δ − h∇q; regularizer on h (β=1); gradient flows through the bootstrap target; plain SGD. |
| **Differential Stream Q/AC** (`diff_stream_*`) | A constant reward offset inflates all values and slows learning; standard reward centering changes the optimal policy in episodic tasks. | Extends reward centering to episodic problems while preserving the optimal policy. | One learned scalar b added to every value; the terminal *uncentered* value is 0, so the terminal centered value is −b; b learned from the same TD error. |
| **PopArt Stream Q/AC** (`popart_stream_*`) | Reward scales differ by orders of magnitude. | Normalize the *target* and keep the outputs unchanged, instead of scaling rewards. | Running μ, σ of the target; rescale the output layer to preserve predictions; no reward scaling. |

### Actor-critic with action-value critics

| Method | Problem addressed | Contribution | Concrete modifications |
|---|---|---|---|
| **AVG** (`avg`) | Reparameterized policy-gradient methods (SAC, TD3) were believed to need replay and target networks. | First one-sample method using the pathwise gradient ∇ₐQ; shows which normalizations make it work. | Single Q, no target net, λ=0, Adam; last hidden layer normalized to unit length (pnorm); TD error divided by a running scale σ_δ; observation normalization; no reward scaling. |
| **S2AC / SDAC** (`s2ac`, `sdac`) | Streaming methods use different architectures from batch SAC/TD3, so batch-trained agents cannot be fine-tuned on a stream. | Streaming SAC and TD3 whose networks are compatible with batch checkpoints. | Q critic with ObGD + traces; actor with Adam and no trace; S2AC: entropy coefficient α₀/σ_r tied to the reward scale; SDAC: noise on the target action (removing it fails). |
| **Stream-RAC** (`stream_rac_2026`) | Stream AC's likelihood-ratio actor is high-variance in continuous control. | Soft-Q critic with traces and a pathwise actor inside the Stream-X recipe. | Critic: StreamingOptimizer with trace; actor: same optimizer, no trace; the target's sampled action is executed next. |

### Which component each method proposes

● = the method's own contribution; ○ = changed, but as a supporting choice; blank = inherited from its base.

| Method | Optimizer (step size) | Credit assignment (traces) | TD target / Bellman operator | Objective / gradient | Signal normalization | Architecture and init | Input normalization | Policy update |
|---|---|---|---|---|---|---|---|---|
| Stream-X 2024 | ● ObGD | | | | ● reward ÷ return std | ● LayerNorm, sparse init | ● running obs normalization | |
| Stream-X 2026 | ● StreamingOptimizer | ○ cut on next action | | | ○ trace-reset timing | ○ global sparse init 95% | | |
| Stream-RAC | | | ● soft backup without target net | | | | | ● pathwise actor, untraced |
| Intentional | ● intended-output-change step | | | | ○ adaptive δ clip, actor δ normalization | | | |
| AQ(λ) | ● gradient RMS outside the trace | | | | ○ δ clipped to ±1 | | | |
| Streaming DQN | ● Adam with long averaging | ○ no traces | | ○ Huber loss | | | | |
| Streaming C51 | ○ Adam | ○ no traces | ● distributional backup | ● cross-entropy | | ○ A×K output head | | |
| FSD | ● per-weight step inside the trace | ● scaled-gradient trace, cut before adding | | | | | | ○ untraced entropy bonus |
| QRC(λ) | | ○ extra traces for the correction | ○ gradient through the target | ● gradient-TD with helper net h | | ○ second network | | |
| Differential | | | ● reward-centered backup, terminal value −b | | | | | |
| PopArt | | | | | ● target normalization, output-preserving | ○ rescaled output layer | | |
| AVG | ○ Adam | ○ no traces | ○ soft backup, single Q | | ● TD error ÷ σ_δ | ● unit-norm last layer (pnorm) | ○ obs normalization | ● pathwise actor, one sample |
| S2AC | ○ ObGD critic + Adam actor | ○ critic trace only | ○ soft backup, α₀/σ_r | | | ○ batch-compatible nets | | ● SAC actor on a stream |
| SDAC | ○ same | ○ same | ● target-action noise without target net | | | ○ same | | ● DPG actor on a stream |

Reading the columns:
- **Optimizer** has five distinct proposals, **signal normalization** four, **Bellman operator** four,
  **architecture** two, **objective** two, **credit assignment** one, **input normalization** one.
- No published method proposes a new **exploration** rule or a new **memory** mechanism, so those columns are omitted;
  the unvalidated `optimistic_sarsa` and its redesign `directed_sarsa` (§2.6.1) are the exceptions in the code.
- Each column is one pluggable component in Part 2: optimizer and credit assignment → the update operator
  (§2.3); Bellman operator and signal normalization → backup and value map (§2.2); objective and policy
  update → terms (§2.1); architecture and input normalization → estimator network and experience (§2.4).

### What the methods have in common

1. **Every contribution bounds or normalizes something.** ObGD bounds the output change; StreamingOptimizer
   bounds each weight's move; Intentional fixes the output change; FSD, AQ and Adam normalize by gradient size;
   AVG and PopArt normalize the error or target; reward scaling normalizes the reward.
2. **Three normalization targets recur**: the input (observations), the learning signal (reward, target, δ),
   and the update (step size). Methods differ in which they pick and where they apply it.
3. **Two forms of update** look different but are the same thing: "TD error × trace" (Stream-X, FSD, QRC,
   Intentional, AQ) and "gradient of a loss" (Adam DQN, C51, AVG, pathwise actors). §2.2 shows the second
   is the first with λ = 0.

## Part 2. A unified framework

The slot taxonomy lists choices. A framework must instead give **one update that every
method instantiates**. Three statements are enough.

### 2.1 An agent is a small set of estimators that exchange signals

An *estimator* is anything learned online: a value network, a policy, the helper network
h, the reward-rate bias b, a temperature, and also running statistics (σ_r, PopArt's μ and σ,
AVG's σ_δ), which are estimators with closed-form updates.

Each estimator k has parameters θ_k and, at every step, receives a list of **terms**.
A term is a pair *(signal, direction)*: a scalar that says how wrong, and a vector that says
which way to move.

| Estimator | Term(s) it receives | Methods |
|---|---|---|
| value q or v | (δ, ∇f(s,a)), traced | all TD methods |
| value, gradient-TD | additionally (−z^h, ∇δ) and (−h, ∇f) | QRC, QRC-FSD, ARC |
| value, loss-based | (1, −∇L), untraced; L = Huber, cross-entropy, (δ/σ_δ)² | Adam DQN, C51, AVG |
| helper h | (δ, ∇h) traced; (−h, ∇h); regularizer | QRC family |
| policy, likelihood-ratio | (δ, ∇log π(a\|s) + c·sign(δ)·∇H), traced | Stream AC, Intentional AC |
| policy, FSD | (δ, ∇log π) traced; (τ, EMA of ∇H) untraced | AC-FSD, ARC-FSD |
| policy, pathwise | (1, ∇_θ[Q(s, a_θ) − α log π]), untraced | Stream-RAC, AVG, S2AC, SDAC (α=0) |
| bias b | (δ, 1), step tied to the value estimator's | Differential |
| statistics | (x − mean, 1) with step 1/n or β | reward scale, PopArt, σ_δ |

### 2.2 One TD error, defined by a backup and an affine value map

    δ = Ψ( r̃ + γ·c·B[Q](s′) − Q(s,a) ),      Q = σ·f_θ + μ

- **Backup B**: max (Q-learning), sampled action (SARSA), state value (AC), soft value Q − α log π
  (RAC, AVG, S2AC), noisy action (SDAC), a projected distribution (C51). Evaluated with online
  parameters in streaming methods, lagged parameters in DQN1/SAC1.
- **Affine value map (σ, μ)**: this one device covers every signal normalization in Part 1.

  | Method | σ | μ |
  |---|---|---|
  | reward scaling (Stream-X) | σ_r (applied to r, equivalent to scaling Q) | 0 |
  | PopArt | running std of the target | running mean of the target |
  | Differential | 1 | learned b, with terminal Q = 0 |
  | AVG | σ_δ (applied to δ) | 0 |
  | none (classic, DQN1) | 1 | 0 |

- **Continuation c** carries the boundary rule (termination, truncation, life loss).
- **Error transform Ψ**: identity, clip, adaptive clip, normalize. A Huber loss is a clip of δ.

### 2.3 One update operator for every estimator

Every estimator applies the same five-stage operator to its terms:

    1. inner scale    g̃  = P_in ⊙ g                         per-weight, before the trace     (FSD; 1 otherwise)
    2. trace          z   ← ρ·γλ·z + g̃                      ρ = 0 cuts the trace; λ = 0 → z = g̃
    3. raw update     u   = Ψ(δ)·z + Σ untraced terms
    4. momentum       m   ← β₁·m + (1−β₁)·u                  (Adam; β₁ = 0 otherwise)
    5. outer scale    θ   ← θ + α_global · m ⊘ D             D per-weight, α_global one scalar

Every optimizer in the repo is one row:

| Rule | 1 inner P_in | 2 trace | 4 momentum | 5 per-weight D | 5 global α |
|---|---|---|---|---|---|
| SGD / TD(λ) | 1 | λ | – | 1 | α |
| ObGD | 1 | λ | – | 1 | α/max(1, ακ·max(\|δ\|,1)·‖z‖₁) |
| adaptive ObGD | 1 | λ | – | √EMA(u²) | ObGD bound on ‖z ⊘ D‖₁ |
| StreamingOptimizer | 1 | λ | – | decaying max of \|u\| | α |
| Intentional | 1 | λ | – | √EMA(g²) | η/√(σ̄·⟨z, z ⊘ D⟩) |
| AQ(λ) | 1 | λ | – | √EMA(g²), decay γλ | α |
| FSD | α/√EMA(g²) | λ | – | 1 | 1 |
| Adam (DQN, C51, AVG, actors) | 1 | λ = 0 | β₁ | √EMA(u²) | α |

The table shows the design space directly: three sources for the per-weight statistic (g, u, none),
two placements (inside or outside the trace), three kinds of global factor (constant, overshoot bound,
intended output change), and momentum on or off. The implemented methods occupy 8 of the
combinations.

### 2.4 The rest of the agent

- **Experience**: interface wrappers and input normalization produce (s, a, r, s′, c).
- **Behaviour**: a function of the estimators (ε-greedy over Q, sample from π, π plus noise) and of
  whether it reads pre- or post-update parameters.
- **Memory**: the estimators' parameters and operator states. Lagged copies and stored transitions are
  optional extensions, used only by the batch-style baselines.

### 2.5 Every method as an instantiation

| Method | Estimators | Backup | Value map | Operator |
|---|---|---|---|---|
| Stream Q 2024 / 2026 | q | max | reward scale | ObGD / StreamingOptimizer |
| Stream SARSA | q | sampled | reward scale | same |
| Stream AC | v, π (likelihood-ratio) | v | reward scale | same, one per estimator |
| Stream-RAC | q, π (pathwise) | soft | reward scale | StreamingOptimizer; actor λ=0 |
| Intentional Q / AC | q / v, π | max / v | reward scale | Intentional (+Ψ: adaptive clip, normalize) |
| AQ(λ) | q | max | reward scale | AQ (+Ψ: clip) |
| Streaming DQN / C51 | q | max / distributional | reward scale | Adam, λ=0 |
| Q(λ)-FSD, AC(λ)-FSD | q / v, π | max / v | reward scale | FSD |
| QRC(λ) / QRC-FSD / ARC-FSD | q or v, h (+π) | max / v, gradient through target | reward scale | SGD / FSD, extra terms |
| Differential | q or v, b (+π) | max / v | μ = b | ObGD |
| PopArt | q or v (+π) | max / v | PopArt (σ, μ) | ObGD |
| AVG | q, π (pathwise) | soft | σ_δ | Adam, λ=0 |
| S2AC / SDAC | q, π (pathwise) | soft / noisy | reward scale | ObGD for q; Adam for π |
| DQN1 / SAC1 | q (+π, temperature) | max / soft, lagged parameters | none | Adam, λ=0, replay 1 |

Three cases need care and are the honest limits of the framework:
1. **Gradient-TD with FSD**: the correction term multiplies a traced per-weight vector by a current
   gradient, so it is a product of two vectors, not signal × direction. It needs a dedicated term type.
2. **PopArt** also rewrites the output layer to preserve predictions. That is a side effect of the
   value map on the estimator's parameters.
3. **PPO1**'s clipped surrogate fits as a loss-based term, but its rollout is a memory extension.

### 2.6 Building new methods

A new method is one of three things:
- **A new combination** of existing components, e.g. Intentional's global factor with FSD's inner placement;
  momentum on a traced update; PopArt's value map under the StreamingOptimizer; gradient-TD terms under any
  operator; a soft or distributional backup with traces.
- **A new component** in one place: a backup, a value map, an error transform, an operator stage, a term.
- **A new estimator** added to the graph: an ensemble member, an auxiliary predictor, a learned step size.

### 2.6.1 A behaviour and memory extension: optimistic uncut SARSA(λ) (`optimistic_sarsa`)

**Status: a new, unvalidated method**, not a replication. **After its GPU screen it is kept as a
diagnostic only; the method to screen is the redesign `directed_sarsa` at the end of this section.** It is the only method here that
changes the *behaviour* and adds a *memory* mechanism, the two columns Part 1 omits.
After the repairs listed below it is close to UBE / E3B-style optimism combined with
SARSA(λ); the remaining claim is only the streaming combination.

- **Memory**: a count statistic per action on the last-layer features x = φ/‖φ‖, separate
  from every optimizer state and never used for a step size. Diagonal: L_a ← ρ_L·L_a + x²,
  b(s,a) = √(Σ x_i²/L_{a,i}). Full matrix: L_a⁻¹ by Sherman-Morrison, b = √(xᵀL_a⁻¹x).
  Both start at the ridge λ0, so with one-hot features b = 1/√(λ0 + N(s,a)).
- **Estimators**: q (torso + head, extrinsic reward, reward-scaled as in Stream-X) and u, a
  linear head on stop_gradient(φ) with its own operator and trace:
  δ_u = κ·b(s,a) + γ_u·c·u(s′,a′) − u(s,a). The bonus never enters q's target or the reward
  scaler, and δ_u's gradient never reaches the torso.
- **Behaviour**: a = argmax_a [q(s,a) + β_u·max(u(s,a), 0)], ε = 0, ties broken at random,
  a′ chosen before the update. The behaviour is then the target policy of both estimators,
  so both are on-policy SARSA(λ) and no trace is cut by action selection.

The proposal as first written does not work; three repairs are the default configuration,
and `arm: as_written` restores the original for comparison:

| | As written | Default (repaired) | Why |
|---|---|---|---|
| Initial u | 0 | optimistic (`u_init: 1`, the maximum of u in units of 1/((1−γ_u)√λ0)) | With u = 0 an untried action looks worse than a tried one, so the agent repeats tried actions. |
| Bonus normaliser | b divided by its running mean | none | b/mean(b) does not decay, so u never goes to 0 and the behaviour never becomes greedy in q. |
| Statistic | diagonal | full matrix (`bonus: diag` keeps the other arm) | On dense LayerNorm features the diagonal counts actions, not states. |

Evidence so far is tabular only (`tests/test_optimistic_sarsa.py`, a DeepSea-style chain run
through the real agent with one-hot features): the repaired default reaches the goal on every
seed at chain lengths 8 and 16 and then stays on the path; the as-written variant never
reaches it; ε-greedy reaches it on few seeds or none.
**Optimism under function approximation is unchecked**: a linear u head loses its optimism
for an action in all similar states once the action is tried in one, and the counts live in
feature coordinates that drift as the torso learns. In a short CartPole check the default
(ε = 0) did not learn within 20k steps, while the ε-greedy arm did; `epsilon_min` is the
guard against that lock-in. Other arms: `greedy` (β_u = 0, isolates the uncut trace),
`local_bonus` (b in the argmax, no u head), `seed_e_repaired` (bonus added to the reward
after the scaler, ε-greedy Q(λ) with Watkins cuts). The DeepSea experiment is
`sweeps/optimistic_deepsea.yaml`.

In the framework's terms: the count statistic is a closed-form estimator (§2.1), u is a new
estimator with the sampled backup and its own discount, and the behaviour is a new function
of two estimators. The u head is created outside `add` so that q's initialisation is
identical to `stream_q`'s; the visit is counted in `next_action`, before a′ is chosen.

#### After the GPU screen: epsilon-directed SARSA(λ) (`directed_sarsa`)

**Status: new and unvalidated.** Everything below that is not the GPU table is a CPU pilot
(few seeds, one machine); it motivates the design and proves nothing.

**What the screen showed.** `optimistic_sarsa` against `stream_sarsa_2026`, 30 seeds, 81,920
steps, mean return over the last 16,384 steps: 0 positive and 3 negative paired intervals
(CartPole 868 → 263, Breakout 6.34 → 3.83, Acrobot −153 → −243), and a SpaceInvaders mean
that rose while its SD went from 2.6 to 10.1.

**What the pilots attribute it to** (8 seeds, same steps and metric, CPU):

| Finding | Pilot numbers |
|---|---|
| The preset differs from the baseline in ε = 0 and the u head only. With the baseline's ε schedule restored, the `greedy` arm *is* the baseline. | CartPole: identical per seed (970.3). Also a unit test. |
| ε = 0 alone reproduces the collapse; the bonus is not needed for it. | CartPole: baseline 970, `greedy` (ε = 0, no bonus) 137, `full` (the preset) 189; 6 of 8 seeds stuck at return ≈ 10 in both. |
| The positive-looking means are the same confound. | Freeway: `greedy` 20.0 and `full` 21.3 against 18.0. SpaceInvaders at ε = 0: SD 9.5–9.7; with the schedule restored 19.0 ± 2.3 against 19.0 ± 1.6. |
| A constant small ε does not repair it; the early random phase is what CartPole needs. | Baseline with `epsilon_start: 0.01`, 24 seeds: CartPole 412 against 909. |
| The last-layer count carries no novelty information. | Bonus on never-visited observations ÷ bonus on visited ones ≈ 1.0–1.2 (a table gives ≈ 100); rank correlation with nearest-neighbour rarity −0.26 to 0.31; centring does not help. On fixed random Fourier features: ratio 6–17, rank correlation 0.96–0.98 (1 seed, 20k steps, synthetic "novel" points). |
| β_u·u has no scale against q. | CartPole: spread of u across actions ≈ 0.01 against a q action gap ≈ 0.2; larger β_u is worse (β_u = 20: 310). |

Two corrections to the original description follow. "Uncut traces" is not a difference from
`stream_sarsa_2026`, which already has `trace_cut: none`. And the screen measured ε = 0, not
propagated optimism: nothing in its table is evidence for or against the mechanism.

**The redesign** changes block 4 only and keeps the baseline's ε schedule and q learner
(`usrl/agents/directed_sarsa.py`, presets `directed_sarsa`, `directed_sarsa_local`):

- **Fixed features**: ψ(o) = cos(W o + c)/‖cos(W o + c)‖ on the normalised observation o,
  W ~ N(0, 1/(ℓ² d_o)), c ~ U[0, 2π), D = 128, drawn once from `rff_seed` and never trained.
  The count cannot drift and u cannot be disturbed by the torso.
- **Memory**: per action L_a⁻¹ (I/λ0 at the start, Sherman-Morrison on ψ(s_t));
  b(s,a) = √(ψᵀL_a⁻¹ψ), read before the visit is counted.
- **Estimator**: u(s,a) = u_init + w_a·ψ(s), w = 0 at the start;
  δ_u = (1−γ_u)·√λ0·b(s_t,a_t) + γ_u·c·u(s′,a′) − u(s_t,a_t); plain step size `u_lr`,
  accumulating trace γ_u·λ_u, reset at an episode end only. u and b never enter δ_q or the
  reward scaler.
- **Behaviour**: explore with the baseline's probability ε(t). Greedy branch: argmax q.
  Exploratory branch: with probability η = `directed_fraction` take argmax_a u(s,a) (ties at
  random), otherwise the baseline's uniform draw. a′ is the executed action, so both learners
  are on-policy. argmax u is scale-free, so there is no bonus coefficient; once ε has decayed
  to ε_end the policy is the baseline's.

No step size or constant of the q learner changes, so there is no retuned-baseline
explanation through q. The exploration schedule is the dimension in which a retuned baseline
could imitate the method, so the controls are:

| Control | How | Purpose |
|---|---|---|
| Identity | `directed_sarsa --set agent.directed_fraction=0` | Must equal `stream_sarsa_2026` per seed, exactly (unit test; checked through the runner on CartPole, 8 seeds). Any difference means the comparison is void. |
| No propagation | `directed_sarsa_local` (`explore_score: b`) | argmax of the local bonus. If it matches `directed_sarsa`, the traced u head is unnecessary. |
| Dose | `directed_sarsa --set agent.directed_fraction=0.25` | Effects should shrink with η and keep their sign. |
| Retuned schedule | `stream_sarsa_2026 --set agent.epsilon_start=0.01` | No random phase and no directed exploration: is the effect merely "less uniform dithering"? |

**Pilot results** (CPU, 24 seeds 0–23, 81,920 steps, the screen's metric; Δ is paired against
`stream_sarsa_2026` with a 95% bootstrap interval; no multiplicity correction):

| Arm | Acrobot | CartPole | MountainCar |
|---|---|---|---|
| `stream_sarsa_2026` | −155 ± 40 | 909 ± 132 | −617 ± 371 |
| `directed_sarsa` (η = 1) | −120 ± 13, Δ +35 [+21, +54] | 797 ± 179, Δ −111 [−210, −17] | −613, Δ +4 [−236, +234] |
| η = 0.5 | Δ +17 [−7, +40] | Δ −88 [−171, −8] | Δ +139 [−55, +331] |
| η = 0.25 | Δ +4 [−23, +29] | Δ −15 [−96, +65] | Δ −10 |
| `directed_sarsa_local` (b) | −157, Δ −2 [−23, +19] | 904, Δ −66 [−180, +26] (8 seeds) | −577, Δ +124 [−278, +514] (8 seeds) |
| baseline, `epsilon_start: 0.01` | −157 ± 71, Δ −2 [−35, +30] | 412 ± 423, Δ −497 [−663, −315] | not run |
| baseline with repeated exploratory actions (scratch control, repeat probability 0.9) | −146, Δ +9 [−19, +39] | not run | not run |

Smaller pilots (CPU, seeds 0–7, 81,920 steps): Breakout-MinAtar `directed_sarsa` 5.83 ± 0.84
against 5.92 ± 0.58 (Δ −0.09 [−0.77, +0.56]; the old preset lost 2.5 on the GPU);
SpaceInvaders-MinAtar 20.5 ± 3.8 against 19.0 ± 1.6 (Δ +1.5 [−1.0, +4.3]). Freeway, Asterix
and Seaquest were not run.

Deep exploration, the case the idea was designed for and the screen does not contain
(CPU, BSuite/DeepSea-bsuite at size 8, 16 seeds, 40,000 steps, mean return over the last 8,000
steps; `sweeps/directed_deepsea.yaml`):

| Arm | Return | Seeds at the optimum (> 0.9) | Δ vs baseline |
|---|---|---|---|
| `stream_sarsa_2026` | 0.06 ± 0.24 | 1 / 16 | |
| `directed_sarsa` | 0.55 ± 0.51 | 9 / 16 | +0.49 [+0.19, +0.74] |
| `directed_sarsa_local` | 0.17 ± 0.37 | 3 / 16 | +0.11 [−0.01, +0.28] |

`directed_sarsa` minus `directed_sarsa_local`: +0.38 [+0.03, +0.68]. Seven baseline seeds reach
the goal at least once (median first time: step 1,592) but only one keeps it; with directed
exploration 15 reach it (median step 264).

Reading: on Acrobot the gain survives the three controls that could explain it more simply
(local bonus, no random phase, temporally persistent random actions), so in the pilot it
comes from propagated novelty. It is a learning-speed effect: during the first 4,096 steps
the mean return is −474 against −978, and the baseline is still improving at the end of the
run, so the gap should shrink at longer horizons. On CartPole the same exploration costs
return (mean over steps 16k–32k: 470 against 700) and the cost grows with η. On MountainCar
directed exploration reaches the goal within the first 4,096 steps (−843 against −1000) but
q does not hold on to it and the final window is unchanged. **On the screen's tasks the pilot
outcome is a trade, not an improvement; this is not a candidate default.** The DeepSea pilot
is the only place where the mechanism shows a large effect, on a task chosen to need it. The
method's purpose is to test, with the confound removed, whether propagated novelty helps a
streaming learner at all.

Unverified: every default (`u_lr`, ℓ, D, γ_u, λ0) is a first guess with no sweep; the RFF
length scale on MinAtar/Atari observations rests on a back-of-envelope argument; W is the
same for every seed, so seed variance excludes feature-draw variance; ψ depends on the
running observation normaliser, which moves early; the cause of the CartPole loss was not
established; and deep exploration was piloted at DeepSea size 8 only; a larger size needs a `size`
argument in `usrl/envs/extra_suites.py`.

### 2.7 The framework in the code

| Framework | Code |
|---|---|
| Experience row (interface, input normalization) | `core/agent.py`: `observe`, `reset_obs` |
| Block 1, signal: backup, value map, TD error | `core/signals.py`: `BACKUPS`, `td_error`; an agent's `signal` hook |
| Block 2, estimators and their terms | an agent's `add(...)` and `terms` hook |
| Block 3, update operator | `core/operator.py`: stage registries `ERROR`, `INNER`, `OUTER`, `GLOBAL`; `PRESETS` |
| Block 4, behaviour | an agent's `act` and `next_action` hooks, `act_first` |

`Agent.update` in `core/agent.py` is the single template that runs these in order for
every streaming method. Six agent classes fill in the hooks: `stream_q` (+ `stream_c51`,
`optimistic_sarsa`, `directed_sarsa`), `stream_ac`, the Q-critic family (`stream_rac`, `avg`, `s2ac`), and the gradient-TD
critics (`stream_qrc`, `stream_arc`).

What sits outside, and why:
- **Gradient-TD critics** use the template but replace the critic's operator step: the
  correction couples two traces with the gradient of the bootstrap target.
- **DQN1, SAC1, PPO1** follow the agent protocol (same runner, preprocessing, logging) but
  write their own `update`; replay buffers and target networks are memory extensions.

Equivalence was checked when the code was restructured: every preset reproduced the
previous implementation's action sequence on a fixed transition stream (exactly for
discrete actions, to within 1e-3 for continuous ones).
