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

### 2.8 Overshoot measurement pass (and two removed step-size arms)

**The diagnostic (logging only).** `agent.overshoot_diagnostics: true` (off by default;
`stream_q` and `stream_ac`, any optimizer preset) measures, for the critic's update
θ → θ⁺ on each transition, how much of the TD error the update actually removed, and
compares it with what each step-size rule assumes. Parameters, traces and actions are
the same with the key on or off (`tests/test_overshoot.py`); the code is
`core/overshoot.py`.

    δ, δ⁺      TD error of the same transition before / after the update (same target definition)
    xi         (δ − δ⁺)/δ: 0 nothing removed, 1 removed exactly, >1 overshoot, <0 |δ| grew
    h(θ)       f_θ(s,a) − γ·c·B[f_θ](s′), differentiated through the bootstrap target
    xi_jvp     jvp(h, Δθ)/δ with Δθ the displacement the operator applied (first-order xi)
    κ          jvp(h, z ⊘ D): contraction per unit step along the traced direction
    xi_obgd    step·κ_obgd·max(|δ̃|,1)·‖z ⊘ D‖₁      ObGD's bound on |xi|
    xi_int     step·sqrt(σ̄·⟨z, z ⊘ D⟩)·δ̃/δ          Intentional's intended fraction
    xi_zz      step·⟨z, z ⊘ D⟩·δ̃/δ                  implicit TD(λ)
    xi_ks      step·k_s·δ̃/δ,  k_s = max(⟨w,g⟩, ⟨g,Pg⟩)  state-only floor (w = z ⊘ D)

Each surrogate is evaluated as "what this rule would predict for the step that was
taken", so the columns are comparable across presets. `diagnostics.csv` holds interval
means, and a mean of ratios is fragile (xi is undefined at δ = 0), so three things are
logged side by side:

| Columns | Meaning |
|---|---|
| `ov_valid` | fraction of steps with \|δ\| > `overshoot_tol` (1e-6). Ratios and rates below are 0 on the other steps: divide by this column for the mean over valid steps. |
| `ov_xi`, `ov_xi_jvp`, `ov_xi_obgd`, `ov_xi_int`, `ov_xi_zz`, `ov_xi_ks` | realized xi and each prediction, masked and clipped to ±`overshoot_clip` (10). |
| `ov_xi_sq`, `ov_xi_<k>_sq`, `ov_xi_<k>_x` | second moments and cross moments with the realized xi: Pearson correlation and RMSE of each surrogate against xi follow from interval means. |
| `ov_d2`, `ov_d_real`, `ov_d_jvp` | components δ², δ(δ − δ⁺), δ·jvp(h, Δθ). `ov_d_real/ov_d2` is the δ²-weighted xi, a ratio of sums with no per-step division. |
| `ov_kappa`, `ov_ks`, `ov_zz`, `ov_z_l1` | κ, k_s, ⟨z, z ⊘ D⟩, ‖z ⊘ D‖₁ (all steps). |
| `ov_rate_xi_gt1`, `ov_rate_xi_neg`, `ov_rate_jvp_gt1`, `ov_rate_xi_clipped` | indicator rates on valid steps, from unclipped values: overshoot, \|δ\| grew, predicted overshoot, clip active. |
| `ov_rate_kappa_neg`, `ov_rate_kappa_gt_ks` | κ < 0 (no step size along z ⊘ D reduces \|δ\|) and κ > k_s (all steps). |
| `ov_rate_obgd_violated` | \|xi_jvp\| > xi_obgd: ObGD's assumption ‖∇f(s,a) − γc∇B[f](s′)‖∞ ≤ κ_obgd·max(\|δ\|,1) failed on that step. |

`python -m usrl.analysis.overshoot <results>` prints mean, correlation with xi and RMSE
per surrogate and the rates, plus `eta_equiv` (mean `xi_int`: the Intentional target
fraction the applied step corresponds to), ObGD's bound over the realized xi (a lower
bound, the logged bound is clipped) and a blow-up count from `abs_td` and `value`;
`--split-step N` reports the intervals before and after step N separately. `sweeps/overshoot_widths.yaml` (+ `_control`) is the planned
measurement at widths 128/512/2048. Properties checked by the tests: for a linear value
function xi_jvp equals xi to 1e-10 in float64 under every optimizer preset; for a
LayerNorm MLP the gap is second order in the step. Limits: with a max backup the
bootstrap action can change between θ and θ⁺, which no first-order quantity sees (xi_jvp
is then off even for a linear q); the measurement concerns one transition, not other
states; it is not defined under PopArt; it replays the critic's update, so a step costs
about twice the critic's update plus three forward-mode passes.

**What changed after the first H100 screen. Everything below is unvalidated: the
evidence is one 30-seed screen of the removed arms and CPU pilots of 3 to 9 seeds.**

This section first shipped two GLOBAL stages next to the diagnostic. With w = z ⊘ D,
k_s = max(⟨w,g⟩, ⟨g,Pg⟩) and β = lr·α the applied step:

| Removed stage (preset) | Rule |
|---|---|
| `implicit_state` (`implicit_q_lambda_state`) | β = lr/(1 + lr·max(k_s, κ)/η), η = 0.5, lr = 1 |
| `implicit_jvp` (`implicit_q_lambda_jvp`) | β = lr/(1 + lr·k_s·r̄/η), r̄ an average of max(κ/k_s, 1) |

Both presets were `intentional_q` with only the GLOBAL stage replaced. Both stages, both
presets, the operator's `lin` argument and `Term.lin` are removed; no step-size rule
replaces them and no existing preset changed. The reasons:

* *The screen* (30 seeds, 81,920 steps, against `intentional_q`): both arms won on
  Acrobot (+377, +407) and Breakout (+0.4, +0.6) and lost on Asterix (−0.13, −0.18) and
  Seaquest (−0.08, −0.11); the two were indistinguishable at about 1.2× the time. On the
  tasks they won, `stream_q_2026` already scores as well (Acrobot −144 against −138 and
  −108) and is well ahead on Asterix, Seaquest and SpaceInvaders.
* *The step they took is Intentional's at a larger η.* With lr = 1 the rule is
  β ≈ η/max(k_s, κ). The diagnostic gives mean `xi_ks` = 0.50 and mean `xi_int`
  (`eta_equiv`) = 0.63 on Acrobot and 0.57 to 0.58 on Asterix and Seaquest: on average
  the step of `intentional_q` at η ≈ 0.6, about 2.4 times its preset 0.25.
* *The measured contraction was almost never used.* κ > k_s on about 4% of Acrobot steps
  and about 1% of Asterix and Seaquest steps, so κ rarely entered the step.
* *On Acrobot a change of η alone reproduces the gain* (CPU pilot, 8 seeds, 81,920 steps):
  `intentional_q` −504 at η = 0.25, −201 at 0.6, −129 at 1.5; the state arm −135.
  `intentional_q` at 0.25 is bimodal there (seeds near −100 to −250 or near −900).
* *The state-only floor is not safe, and on MinAtar the arm is not the same thing as a
  larger η.* k_s ignores the length of the trace along directions g does not see, so the
  step is not bounded where ⟨z, z ⊘ D⟩ is large and k_s small. On on-policy linear TD(0.8)
  the rule diverges at lr = 1 and lr = 100 on a random MRP where plain TD(λ) converges and
  where the trace floor ⟨z, z ⊘ D⟩ (published implicit TD(λ): Tamar et al. 2014; Kim et
  al. 2025) is stable (`test_state_only_floor_diverges_on_traced_linear_td`, which carries
  the rule in the test itself). In CPU pilots on Seaquest (20,000 steps) the value
  estimate of the state arm exceeded 10³, up to 10¹¹, in 6 of 9 seeds; `intentional_q` at
  η = 0.6 did so in 1 of 9 and at η = 0.25 in 0 of 4. On Asterix: 1 of 3 against 0 of 3.
  The screen flagged one diverged state-arm seed on Seaquest. Return at 20,000 steps did
  not separate the two (0.07 to 0.09 against 0.08 to 0.11).
* *The overshoot columns do not see that failure.* In those runs the rate of xi > 1 was 0
  and mean xi 0.06 to 0.07. xi concerns the same transition only. The analysis therefore
  also reports the largest interval mean of |δ| and |value| and counts blown-up seeds.

What the diagnostic measured on existing presets (CPU pilots, 3 to 4 seeds; Acrobot at
81,920 steps, Seaquest at 20,000 to 30,000):

| Preset | Mean realized xi | Mean first-order xi | ObGD bound / realized | Rate xi > 1 |
|---|---|---|---|---|
| `stream_q_2026` | 0.10 (Acrobot), 0.13 (Seaquest) | 0.10, 0.13 | ≥ 40, ≥ 27 | 0.1%, 0.5% |
| `intentional_q` | 0.05, 0.03 to 0.09 (target 0.25) | | | < 0.01% |

So the first-order prediction is an accurate instrument, the existing bounds are slack,
and overshoot of the same transition is rare after the first few thousand steps. The
slack is not headroom that a cap makes usable: in a pilot, `stream_q_2026` at 10 times
its lr with the step capped so that no step had xi > 1 still collapsed 1 of 3 Seaquest
seeds, and realized xi does not tell the task where a larger step helps (Acrobot) from
the one where it hurts (Seaquest). No cap or servo on xi is proposed.

**The control.** `intentional_q_eta06` is `intentional_q` with η = 0.6 and nothing else
changed (`--set agent.optimizer_kwargs.glob.eta=0.6` does the same). It is a retuned
baseline, not a method. It separates "the arms were a larger step" from "the arms'
rule mattered". Predictions for a 30-seed, 81,920-step screen against `intentional_q`,
each falsifiable:

| Task | Prediction for `intentional_q_eta06` − `intentional_q` | Refuted if |
|---|---|---|
| Acrobot | ≥ +200, interval above zero; candidate SD above 100 (some seeds still fail) | difference below +100 |
| Breakout | +0.2 to +0.8 | interval wholly below zero |
| Asterix, Seaquest | negative, but smaller than the arms' losses (above −0.13 and −0.08) | at or below the arms' losses: then the blow-ups cost the arms nothing in return; at or above zero on both: then their losses were not a step-size effect |
| CartPole, MountainCar, Freeway, SpaceInvaders | intervals include zero | |

With the diagnostic on (`--split-step 16384`), `intentional_q_eta06` should show
`eta_equiv` = 0.60 and no blown-up seed on the classic tasks, and at most a few of 30 on
Seaquest. None of this makes η = 0.6 a recommended setting: `stream_q_2026` is the
reference these numbers have to be read against.
