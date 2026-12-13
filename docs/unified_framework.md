# Streaming RL: method summary and a unified framework

Part 1 summarizes every implemented method: the problem it addresses, its contribution,
and its concrete modifications. Part 2 derives one framework that expresses all of them,
so that a new method is a new combination or a new component, not a new agent file.
Section 2.7 maps the framework onto the code. Section 2.8 describes an optional sixth stage
(per-layer rotation: logging, norm projection, rotation servo).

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

### 2.8 Optional stage 6: LayerNorm layers on a sphere (`core/rotation.py`)

Off by default; with the keys below unset every preset is unchanged bit for bit
(`tests/test_rotation.py`).

**The invariance.** Each torso layer is `y = W x + b` followed by a parameter-free LayerNorm
over all entries of `y`. Checked numerically, not assumed:

| Transformation of one torso layer | Network output |
|---|---|
| `(W, b) → c·(W, b)`: the whole layer, bias included | unchanged, up to LayerNorm's ε = 1e-5 (relative change ≤ 2.4e-4 for c ∈ {0.3, 3} on a 16-unit layer; larger when a layer is scaled down) |
| `W → c·W` with `b` fixed | changes once `b ≠ 0` (the repo initializes biases at zero, so this looks like a symmetry only at initialization) |
| rescaling some units and not others | changes: LayerNorm normalizes over the units jointly |
| dense: `W → W + 1uᵀ`, `b → b + c·1`; conv: `b → b + c·1` only | unchanged (the shift gauge; a common kernel shift of a conv layer is not a symmetry) |

So the scale-invariant object is θ_l = (W_l, b_l) per torso layer of a net with
`layer_norm: true`. Only its direction matters; its norm sets how far a given step rotates it.
Heads are not scale-invariant and are never touched.

**Step 0: logging (`rotation_log: true`).** No change to training. For every estimator `<e>`
with an operator and every torso layer `<l>`, `diagnostics.csv` gains interval means of

| Column | Meaning |
|---|---|
| `<e>_L<l>_norm` | ‖θ_l‖ after the step |
| `<e>_L<l>_rot` | realized rotation of the step, in radians: the angle between θ_l before and after |
| `<e>_L<l>_radial` | radial share of the operator's update Δ: ⟨Δ, θ⟩² / (‖Δ‖²‖θ‖²) ∈ [0, 1] |
| `<e>_L<l>_gain`, `<e>_L<l>_cap` | servo only: the gain s, and how often the hard cap bound |

`sweeps/rotation_logging.yaml` runs this on the existing Stream-X presets. It is the experiment
to run first: the stage below is only motivated if the layer norms grow substantially (about
1.5× or more) or the rotation per step drifts (about 2× or more) over a long stream. A
6 000-step CartPole run cannot tell (norm of the second layer +1%, rotation per step falling to
0.3–0.4× as the TD error falls); that is a sanity check of the logging, not evidence.

**The sphere stage (`sphere: project | tangent | servo`, options in `sphere_kwargs`).** Applied
in `Agent.apply` after an estimator's operator step, to the update Δ = θ′ − θ that the operator
made, whatever the preset. R_l is the layer's norm at initialization (`radius: init`) or the
norm of an unsparsified default init, √(n_out/3) (`radius: dense`; the layer is rescaled once,
which leaves the function as it is).

| Arm | Update | Status |
|---|---|---|
| `project` | θ ← R·θ′/‖θ′‖ | **Normalize-and-Project** (Lyle et al. 2024, arXiv 2407.01800), a published technique, here applied to streaming agents. It is the baseline arm. Difference from the paper: the paper removes bias terms; here biases stay and are part of the projected vector. |
| `tangent` | Δ_t = Δ − ⟨Δ,θ⟩θ/‖θ‖²; θ ← R·(θ + Δ_t)/‖θ + Δ_t‖ | the tangent projection of AdamP with a retraction; the control arm "sphere without the controller" |
| `servo` | as `tangent` with Δ_t scaled by a gain s that holds the RMS rotation per step at ω_t | **new and unvalidated**; see below |

Servo, per layer and step: rot = ‖Δ_t‖/R; r̄ = bias-corrected RMS of rot over *previous* steps
(EMA rate `beta`); s = clip(ω_t/r̄, `s_min`, `s_max`); s ← min(s, `omega_max_ratio`·ω_t/rot), a
hard cap so that no step rotates by more than arctan(`omega_max_ratio`·ω_t);
ω_t = `omega`·max(`f_min`, (1 + t/`T0`)^(−`schedule_p`)). The step then rotates the layer by
exactly arctan(s·rot). The gain is relative to the configured optimizer's own step (s = 1 is
that step), so `s_max` bounds the amplification of a small update.

**The trace.** After any of these the layer has moved along the sphere, so the eligibility
trace z_l has a component along the new θ_l. That component cannot change the function, but it
is part of the next raw update δ·z and of per-weight statistics such as StreamingOptimizer's
max. `transport_trace: true` removes it (z ← z − ⟨z,θ⟩θ/‖θ‖²); it is on by default for
`tangent`/`servo` and off for `project` (the published method has no trace). `center: true`
additionally removes the shift-gauge part of Δ; a critic measured that part at about 2% of the
squared norm, so it is an ablation and off by default.

**Sparse init and degenerate layers.** No mask is stored anywhere in the repo: the zeros of the
sparse init are ordinary weights. Projection, tangent projection and transport only add
multiples of θ_l, so a weight that is zero and that the optimizer did not move stays exactly
zero (`center` is the exception). A layer that is *entirely* zero after the sparse init (this
happens for small layers: the 2026 init at 95% zeroes both torso layers of a 32-unit MLP) has
R = 0 and no direction; the stage skips it permanently.

**What is and is not claimed.**

- `project` is NaP. `tangent` is AdamP's projection. Controlling the rotation per step
  explicitly, equal across layers, is Kosson et al. (Rotational Equilibrium, arXiv 2305.17212);
  a step proportional to the weight norm is a LARS trust ratio. The mechanism novelty of the
  servo is thin: what is new is the closed loop on the *measured* rotation under traced,
  per-weight-normalised streaming updates, and running any of these arms in a streaming agent.
- The servo has **no evidence in its favour**. In the review's toy (21-state walk, LayerNorm
  MLP, 100k steps, 2 seeds) the premise held (a layer norm grew 1.25–1.6× without projection),
  but baseline, plain projection and servo had the same error and the same re-adaptation after
  a reward-free phase; in that phase the baseline's rotation fell 10–30× while the servo raised
  its gain 9–51× to keep rotating on bootstrap noise, with a quiet-phase error 2–12× the
  baseline's, and at 3× the matched ω it was worse at the end of the run.
- `tests/test_rotation.py::test_report_servo_amplifies_noise_in_a_quiet_phase` reproduces the
  mechanism with the repo's StreamingOptimizer (signal = pure noise that becomes 30× smaller,
  12 000 steps, 2 seeds, ω matched to the baseline's rotation): over the quiet phase the servo
  moved the layer 7–8× further (path length) than plain projection with `s_max: 10`, and
  10–11× with the clip removed (gain up to 16–24); plain projection and `tangent` moved it like
  the baseline (within 20%). The ranges are over float32 and float64 runs of the test.
  `s_max` is the only thing that bounds this, and its default of 10 is a guess.
- The servo gives up the per-weight bound |Δ_i| < lr of StreamingOptimizer for a per-layer
  angle bound. The cap depends on the current update, so it is an error-dependent clip; its
  bind rate is logged. ω, `s_min`, `s_max` in the presets are untuned.
- Not covered: the gradient-TD critics (their critic step does not go through `Agent.apply`),
  the batch baselines (`dqn1`, `sac1`, `ppo1`, `sac`), and momentum buffers (not transported).

Presets: `stream_q_nap`, `stream_ac_nap`, `stream_q_servo`, `stream_ac_servo` are the 2026
presets plus these keys; any other preset takes them with `--set agent.sphere=project`.
