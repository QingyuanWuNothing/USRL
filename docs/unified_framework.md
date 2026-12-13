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

### 2.8 Drift-direction contraction: a supported diagnostic and an experimental governor

**Status.** The *logging* is the supported part. The *governor* built on it is an opt-in
experimental arm: the design review did not recommend it as a method, and the toy evidence
below is against it as a controller. It is in the code so that this negative result can be
re-tested on deep agents, not because it is expected to help.

**What is measured.** To first order δ(θ + e) = δ(θ) − ⟨d, e⟩ with
d = ∇f(s,a) − γ·c·∇B[f](s′), so the expected update answers a displacement e with −A e,
A = E[w dᵀ], where w is the direction the operator applies (z, or z ⊘ D with an outer scale).
The MIX stage `drift_rayleigh` of the update operator keeps ū, an EMA (rate 1 − `b_u`) of
the applied parameter change θ_new − θ_old, and with v = ū/‖ū‖ computes each step

    a = ⟨w, v⟩        c = ⟨d, v⟩        c_P = ⟨d, P ⊙ v⟩
    q_s  ← EMA(a·c)       quotient of A along the drift (negative: the update expands along it)
    q_r  ← EMA(c²)        the same for the Euclidean residual-gradient operator E[d dᵀ]
    q_rP ← EMA(c·c_P)     the same for the residual-gradient direction as the operator would apply it
    gate = q_s < τ·q_ref,    φ = clip((τ·q_ref − q_s)/(q_ref − q_s), 0, 1) if gate and q_ref > q_s else 0

c and c_P are forward-mode JVPs of θ ↦ f(s,a) − γ·c·B[f](s′) (no backward pass at s′; the
second JVP is skipped when P = 1). P is the per-weight scale of the applied direction
(inner scale, 1/D, or both); D is previewed from the unmixed update. The EMAs (rate
1 − `b_q`) start at 0 and are not bias-corrected, which does not affect the gate.

**Using the diagnostic.** `--set agent.contraction_log=true` on any `stream_q` or `stream_ac`
preset whose critic steps through the update operator (not C51, not the gradient-TD critics,
not PopArt; those raise). Parameters, actions and all existing diagnostics are bit-identical
with the key on or off (`tests/test_governor.py`); with the key absent the operator is built
exactly as before. Cost: one or two JVPs per step and one extra pytree. New
`diagnostics.csv` columns (interval means; `<c>` is `q` or `v`):

| Column | Meaning |
|---|---|
| `<c>_drift_qs`, `<c>_drift_qr`, `<c>_drift_qrp` | the slow averages q_s, q_r, q_rP |
| `<c>_drift_qs_inst`, `<c>_drift_qr_inst` | this step's a·c and c² |
| `<c>_drift_gate` | 1 where q_s < τ·q_ref: the fraction of steps on which the governor would act |
| `<c>_drift_phi` | the mixing coefficient the governor would use (does use, when it is on) |
| `<c>_drift_norm` | ‖ū‖ |

`governor_kwargs: {tau: 0.5, b_u: 0.99, b_q: 0.99, metric: applied}` sets the constants;
`metric: euclid` gates on q_r instead of q_rP. `sweeps/governor_logging.yaml` is the
stage-0 experiment (healthy and deliberately unstable runs, logging only); it has not been run.

**The governor** (`agent.governor=true`, preset `governed_q_lambda` = `stream_q_2026` plus
the governor). The raw update becomes δ̃·((1 − φ)·z + φ·P_in ⊙ d), which is passed through
the outer scale, momentum and global stages unchanged, so the residual part gets the same
P = P_in/D as the trace part. d costs one backward pass at s′ under `lax.cond(φ > 0)`; a
vmapped run evaluates both branches, so the saving exists only for a single seed. Known
defects, stated here because the review raised them and the code does not fix them:

- *Trace inconsistency.* z is a λ-trace of past semi-gradients, d is this transition's
  residual direction only. For λ > 0 the mixed direction is neither TD(λ) nor a
  residual-gradient method with traces, and φ = 1 discards the trace from the applied step
  while the trace keeps accumulating. The gate statistic a·c uses the traced z, so it is not
  a sample of a fixed matrix either. The residual term enters inside the operator, not
  through `extra`, because it must be scaled by the transformed δ̃ and (1 − φ) must scale
  the traced term.
- *Double sampling.* With stochastic transitions the residual part is biased; it moves the
  fixed point whenever φ > 0.
- *Symmetric part only, one direction.* q_s is a quotient of the symmetric part of A along
  one direction. Stability is decided by the eigenvalues of A, so q_s < 0 does not imply
  divergence, and a second unstable mode is seen only once it dominates the drift.
- Momentum and the global scalar are ignored by the quotients; with the max backup d is
  discontinuous at argmax switches; ū mixes learning, noise and LayerNorm gauge directions.

Deviations from the proposal, each because the proposal was wrong or silent: (1) the gate
uses q_rP by default, because with a per-weight scale the proposal's claim that the mixed
operator's quotient is τ·q_r is false (it compares a P-scaled quantity with an unscaled
one); q_rP can be negative, and then φ = 0; (2) the outer scale D needed for w is previewed
from the unmixed update, since the real D depends on φ; (3) OBGD-type global bounds are
computed on the mixed direction, the one that is applied; (4) v is normalised before the
JVP instead of dividing by ⟨ū, ū⟩ + tiny, which underflows in float32.

**Evidence** (`tests/test_governor.py`, the real operator in float64; numbers below are from
`USRL_GOVERNOR_LONG=1 pytest -s tests/test_governor.py`: 300k steps, 10 seeds, τ 0.5,
b_u = b_q = 0.99 unless stated; the default test run uses 100k steps and 3 seeds).

- *Baird's counterexample* (7-state star, uniform sampling, γ 0.99, TD(0)). Semi-gradient TD
  exceeds |w| = 1e6 on 10/10 seeds, at steps 4215–4360 (α 0.01) and 420–465 (α 0.1). Forced
  residual gradient (φ = 1) never exceeds the initial max|w| = 10. Logging only: the gate is
  open on 98–100% of the first 3000 steps, so here the diagnostic does see the divergence.
  The governor stays below 1e6 in 18 of 20 settings (α ∈ {0.01, 0.1} × ten (τ, b_u, b_q)),
  including τ = 0.1, which the proposal reported as failing; but b_u = 0.9 diverges on 10/10
  seeds at both step sizes, and wherever it holds, max|w| first grows from 10 to 150–390
  (τ = 1: 160–210). At α 0.01 the values are still not at zero after 300k steps in several
  settings (final max|v| up to 0.2; with τ = 1 up to 250).
- *Convergent off-policy problems* (four random 8-state, 4-feature problems on which
  expected TD(0) converges but the symmetric part of A is indefinite; γ 0.95, α 0.005). The
  gate fires on 70%, 91%, 66% and 83% of steps although nothing is diverging. Acting on it
  moves the solution away from the TD fixed point: median relative distance 0.040, 0.812,
  0.050, 0.189 with the governor against 0.018, 0.057, 0.017, 0.010 for plain TD(0). This
  confirms the review's objection (it measured 99.8% on one such problem).
- *Healthy on-policy problems* (four random 10-state MRPs, γ 0.9, noisy rewards). TD(0): the
  gate fires on at most 0.01% of steps and the solution is unchanged. TD(0.8): 0.06%, 0.02%,
  20.9% and 11.8% of steps; on the two problems where it fires the mean φ is below 0.01 and
  the averaged solution moves by about 1%. The claim that the gate stays shut on-policy
  therefore does not hold with traces.
- *Deep agents: one preliminary look only* (CartPole, 4 seeds, CPU). Logging only, 40k
  steps: healthy `stream_q_2026` has the gate open on 36% of the first 10k steps and 84–97%
  afterwards (would-be φ ≈ 0.2); `stream_ac_2026`'s critic 9–29%. `q_lambda_classic` at step
  size 1e-2 goes non-finite after 150–700 steps; over the 50-step intervals before that the
  gate was open on 6%, 13%, 52% and 73% of steps (one value per seed), and at 1e-3, where it
  stays finite, on 1–5%. So on this one task the gate is open most of the time in the
  healthy deep run and does not reliably open before the diverging ones blow up, which
  is the outcome the proposal's own falsifier calls dead; four seeds of one task are far too
  little to settle the stage-0 question. `governed_q_lambda` ran without non-finite values
  and reached a mean return of 485 over the last 10k of 40k steps against 655 for
  `stream_q_2026` (not a performance comparison).

Reading the columns of a run that diverges: once a seed's state is non-finite its gate reads
0 and its quotients NaN, and the CSV holds interval means, so use a short `--log-interval`
(the sweep sets `log_interval: 1000`) and only the rows before the step in `status.json`.
