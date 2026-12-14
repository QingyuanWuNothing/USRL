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
- No method proposes a new **exploration** rule or a new **memory** mechanism, so those columns are omitted.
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

### 2.7 The framework in the code

| Framework | Code |
|---|---|
| Experience row (interface, input normalization) | `core/agent.py`: `observe`, `reset_obs` |
| Block 1, signal: backup, value map, TD error | `core/signals.py`: `BACKUPS`, `td_error`; an agent's `signal` hook |
| Block 2, estimators and their terms | an agent's `add(...)` and `terms` hook |
| Block 3, update operator | `core/operator.py`: stage registries `ERROR`, `INNER`, `OUTER`, `GLOBAL`; `PRESETS` |
| Block 4, behaviour | an agent's `act` and `next_action` hooks, `act_first` |

`Agent.update` in `core/agent.py` is the single template that runs these in order for
every streaming method. Five agent classes fill in the hooks: `stream_q` (+ `stream_c51`),
`stream_ac`, the Q-critic family (`stream_rac`, `avg`, `s2ac`), and the gradient-TD
critics (`stream_qrc`, `stream_arc`).

What sits outside, and why:
- **Gradient-TD critics** use the template but replace the critic's operator step: the
  correction couples two traces with the gradient of the bootstrap target.
- **DQN1, SAC1, PPO1** follow the agent protocol (same runner, preprocessing, logging) but
  write their own `update`; replay buffers and target networks are memory extensions.

Equivalence was checked when the code was restructured: every preset reproduced the
previous implementation's action sequence on a fixed transition stream (exactly for
discrete actions, to within 1e-3 for continuous ones).

### 2.8 Drift-expansion flag: a logging-only diagnostic (the contraction governor is closed)

**Status.** What is left of this idea is a logging-only diagnostic, and it is unvalidated on
deep agents. The *contraction governor* that acted on it (`agent.governor`, preset
`governed_q_lambda`) was removed after its GPU screen; setting `agent.governor` or
`agent.governor_kwargs` now raises with a pointer to this section. Nothing here is a method
and nothing here can change a return.

**What is measured.** To first order δ(θ + e) = δ(θ) − ⟨d, e⟩ with
d = ∇f(s,a) − γ·c·∇B[f](s′), so the expected update answers a displacement e with −A e,
A = E[w dᵀ], where w is the direction the operator applies (z, or z ⊘ D with an outer scale;
D is previewed without advancing the stage). The MIX stage `drift_rayleigh` of the update
operator keeps ū, an EMA (rate 1 − `b_u`) of the applied parameter change θ_new − θ_old, and
with v = ū/‖ū‖ computes each step

    a = ⟨w, v⟩        c = ⟨d, v⟩   (one forward-mode JVP, no backward pass at s′)
    q_s ← EMA(a·c)      quotient of A along the drift
    q_r ← EMA(c²)       the same for the Euclidean residual-gradient operator E[d dᵀ]
    expand = 1[q_s < 0]   the expected update grows a displacement along the drift

The EMAs (rate 1 − `b_q`) start at 0 and are not bias-corrected, which does not affect the
sign. The update rule is exactly the base preset's.

**Using it.** `--set agent.contraction_log=true` on any `stream_q` or `stream_ac` preset
whose critic steps through the update operator (not C51, not the gradient-TD critics, not
PopArt; those raise). `agent.contraction_kwargs: {b_u: 0.99, b_q: 0.99}` sets the two
averaging rates. Parameters, actions, episodes and all existing diagnostics are
bit-identical with the key on or off (`tests/test_governor.py`, including through the
runner); with the key absent the operator is built exactly as before. Cost: one JVP per step
and one extra pytree. New `diagnostics.csv` columns (interval means; `<c>` is `q` or `v`):

| Column | Meaning |
|---|---|
| `<c>_drift_qs`, `<c>_drift_qr` | the slow averages q_s, q_r |
| `<c>_drift_qs_inst`, `<c>_drift_qr_inst` | this step's a·c and c² |
| `<c>_drift_expand` | 1 where q_s < 0; its interval mean is the fraction of steps flagged |
| `<c>_drift_norm` | ‖ū‖ |

**What the flag is and is not.** q_s < 0 is a first-order statement about the symmetric part
of A along one direction. Stability is decided by the eigenvalues of A and by the step size,
so the flag (a) can be up on a problem that converges, (b) cannot see step-size overshoot,
(c) sees a second unstable mode only once it dominates the drift. With λ > 0 the statistic
a·c uses the traced z and is not a sample of a fixed matrix; momentum and the global scalar
are ignored; with the max backup d is discontinuous at argmax switches; ū mixes learning,
noise and LayerNorm gauge directions. Read it as an *off-policy expansion* flag, not as a
divergence detector.

**Why the governor was closed (GPU screen of the previous revision).** The governor mixed
Baird's residual-gradient direction into the update, δ̃·((1 − φ)·z + φ·P ⊙ d), while
q_s < τ·q_ref with τ = 0.5. Screen: 30 seeds, 81,920 steps, mean raw return over episodes
ending in the last 16,384 steps, Δ = governor − baseline with paired 95% bootstrap
intervals, no multiplicity correction.

| Task | `stream_q_2026` (lr 3e-4): base → governor, Δ [95% CI] | lr 3e-3: base → governor, Δ [95% CI] |
|---|---|---|
| Acrobot | −144.34 → −133.86, +10.48 [−2.58, +24.43] | −116.03 → −120.22, −4.19 [−11.20, +2.90] |
| CartPole | 813.40 → 823.34, +9.94 [−97.48, +110.41] | 836.64 → 846.90, +10.26 [−73.55, +94.06] |
| MountainCar | −667.92 → −563.42, +104.50 [−80.23, +281.12] | −672.21 → −782.05, −109.84 [−249.68, +28.69] |
| Asterix | 0.90 → 0.92, +0.03 [−0.06, +0.12] | 0.90 → 0.87, −0.02 [−0.08, +0.03] |
| Breakout | 6.23 → 6.36, +0.13 [−0.05, +0.30] | 6.26 → 6.07, −0.19 [−0.42, +0.03] |
| Freeway | 14.44 → 12.69, −1.76 [−7.49, +3.89] | 22.33 → 13.96, −8.38 [−14.42, −2.17] |
| Seaquest | 0.60 → 0.62, +0.01 [−0.08, +0.10] | 0.31 → 0.27, −0.04 [−0.13, +0.06] |
| SpaceInvaders | 19.54 → 17.93, −1.61 [−3.47, +0.08] | 21.39 → 20.09, −1.29 [−3.09, +0.42] |

0 gains and 1 loss in 16 comparisons, at 1.83–1.85× the group time (3–5× on classic
control). Three reasons, in order of weight:

1. *Nothing to govern.* `stream_q_2026` did not diverge on any task at either step size; its
   outer stage bounds every per-weight step by lr. A divergence governor cannot show a
   benefit where nothing diverges. (The ungoverned lr 3e-3 arm was as good as or better than
   lr 3e-4 on Acrobot, Freeway and SpaceInvaders and worse on Seaquest: unpaired and
   indicative only, but it says the preset step is not near an instability at this horizon.)
2. *The gate threshold was not a stability condition.* τ = 0.5 asks whether TD contracts
   less than half as fast as the residual-gradient operator along the drift. That ratio is
   task-dependent: the gate was open on 64–89% of steps on convergent off-policy linear
   problems and on about three quarters of the steps of a healthy CartPole run. With the
   sign test q_s < 0 the same problems give 0–9% (below).
3. *The intervention had a price and no measured benefit.* On convergent off-policy problems
   mixing moved the averaged solution away from the TD fixed point (median relative distance
   0.812 against 0.057 on one problem); with λ > 0 the mixed direction is neither TD(λ) nor
   a traced residual method; the residual part is biased under stochastic transitions. On
   Baird's counterexample it kept the weights bounded in 18 of 20 settings, but the
   gradient-TD critics in this repository handle that case with a guarantee.

The Freeway loss at lr 3e-3 is not explained: in CPU pilots the gate was open on under 1% of
Freeway steps, nearly all early, so a mixing-slows-learning account does not obviously fit;
it is one uncorrected interval out of 16 on a task with return SD 10–12. It was not re-run.

**Evidence for the flag** (`tests/test_governor.py`, the real operator in float64, 100k
steps, 3 seeds, b_u = b_q = 0.99 unless stated; `pytest -s` prints the numbers).

- *Baird's counterexample* (7-state star, uniform sampling, γ 0.99, TD(0)). Semi-gradient TD
  exceeds |w| = 1e6 on every seed (steps 4299–4360 at α 0.01, 433–446 at α 0.1). The flag is
  up on 99.3–99.9% of the first 3000 steps, and on 99.1–99.9% for b_u ∈ {0.9, 0.99, 0.999},
  b_q ∈ {0.9, 0.99, 0.999}.
- *Convergent off-policy problems* (four random 8-state, 4-feature problems on which
  expected TD(0) converges although the symmetric part of A is indefinite; γ 0.95, α 0.005).
  The flag is up on 0.0%, 8.6%, 0.0% and 0.0% of steps. The 8.6% problem is the false alarm
  the symmetric-part objection predicts.
- *Healthy on-policy problems* (three random 10-state MRPs, γ 0.9, noisy rewards): below
  0.01% of steps for TD(0) and for TD(0.8).
- *Deep agents: CPU pilots only, never proof.* `stream_q_2026`, 4 seeds, the screen's
  81,920 steps, logging only; flagged fraction of steps (per-seed range) at lr 3e-4 / 3e-3:
  Acrobot 0.06% (0.03–0.09) / 0.04% (0–0.12); CartPole 5.0% (1.5–10.6) / 2.3% (1.6–2.6);
  MountainCar 2.0% (0.6–4.4) / 2.0% (1.0–3.3). q_s averaged over a 2048-step row was
  positive in 99.4–100% of rows. The flag rate did not rise with the tenfold step.
  Episodes were identical with and without the key in every one of these runs.
  `q_lambda_classic` on CartPole (6 seeds, 4000 steps, 50-step rows): at lr 1e-2 all six
  seeds go non-finite after 150–550 steps; before that the flag was up on 3–13% of steps in
  five seeds (69% in the sixth) and q_s was positive in the last row before the blow-up in
  all six; at lr 1e-3 nothing diverges and the flag is up on 0–3.5% of steps. So the flag
  does not warn of step-size divergence, as its definition says it cannot.

**Not shown.** That the flag predicts anything on a deep agent: the only positive case is one
linear toy. The MinAtar rates, the GPU cost of the single JVP, and the `v_drift_*` columns of
`stream_ac` on real tasks are unmeasured. `sweeps/drift_expand_logging.yaml` states the
check and what would retire the flag as well.

Reading the columns of a run that diverges: once a seed's state is non-finite its flag reads
0 and its quotients NaN, and the CSV holds interval means, so pass a short `--log-interval`
to `usrl-run` and use only the rows before the step in `status.json`.
