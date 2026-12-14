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
| FSD + guard (new, unvalidated; §2.3.1) | α/√EMA(g²), NLMS-guarded | λ | – | 1 | 1 |
| BMG (new, unvalidated; §2.3.1) | α/max-EMA(\|g\|), floored, NLMS-guarded | λ | – | 1 | 1 |
| TO-BIT (ablation of BMG; §2.3.1) | as BMG | λ, dutch, + dV correction | – | 1 | 1 |
| Adam (DQN, C51, AVG, actors) | 1 | λ = 0 | β₁ | √EMA(u²) | α |

The table shows the design space directly: three sources for the per-weight statistic (g, u, none),
two placements (inside or outside the trace), three kinds of global factor (constant, overshoot bound,
intended output change), and momentum on or off. The implemented methods occupy 8 of the
combinations.

#### 2.3.1 Guarded inside-placement steps: FSD + guard, BMG, and the true-online option (TO-BIT)

**Status: new and unvalidated. Everything below the H100 table is from small CPU pilots
and is a hypothesis for the next screen, not a result.**

Three rules share one idea, a scalar *guard* on an FSD-style step inside the trace. With
g = ∇f(s,a), α = `lr` and a per-weight unit step P̄:

    n = α·⟨g, P̄ ⊙ g⟩            first-order relative change of f at the current input per unit δ
    P = P̄ / max(1, n/η)          NLMS guard, η = `eta_n` = 0.5 (`guard: smooth`: P̄/(1 + n/η); `none`: P̄)
    z ← ρ·γλ·z + P ⊙ g,   θ ← θ + α·δ·z

n depends on s and the past only, so the step stays predictable. When the guard binds, the
step is η·P̄ ⊙ g/⟨g, P̄ ⊙ g⟩, which does not contain α. The guard bounds the one-step move
only: along a trace of repeated gradients the move can reach η/(1 − γλ).

| Operator preset | P̄ | Trace | lr | Method presets |
|---|---|---|---|---|
| `fsd` (baseline) | 1/√EMA(g²) | accumulating | 1e-4 | `q_lambda_fsd`, `ac_lambda_fsd` |
| `fsd_guard` | 1/√EMA(g²), guarded | accumulating | 1e-4 | `q_lambda_fsd_guard`, `ac_lambda_fsd_guard` |
| `bmg` | 1/M, M ← max(β·M, \|g\|, 10⁻³·ā_layer), guarded | accumulating | 1e-3 | `q_lambda_bmg`, `ac_lambda_bmg` |
| `tobit` | as `bmg` | dutch + dV | 1e-4 | `q_lambda_tobit`, `ac_lambda_tobit` |
| `tobit_rms` | as `fsd_guard` | dutch + dV | 1e-4 | by override |

- `fsd_guard` is FSD with the guard and nothing else changed, lr included; it is
  bit-identical to FSD on every step where n ≤ η.
- `bmg` replaces the RMS by a leaky max (β = 0.9999) with a per-layer floor (ā_layer is a
  running mean of the layer's mean \|g\|), so \|P̄ ⊙ g\| ≤ 1 for every weight. This makes the
  update 4–8× smaller in L1 than FSD's at equal lr (`*_trace_l1`), which is why its lr is
  1e-3. **The lr was chosen from CPU pilots on two of the screen's tasks.**
- `tobit` is what was screened first; see below.

**What the H100 screen showed (30 seeds, 81,920 steps, 8 tasks).** `q_lambda_tobit` against
`q_lambda_fsd`: 2 positive intervals (Asterix, Seaquest), 4 negative (Acrobot, CartPole,
Breakout, SpaceInvaders). `ac_lambda_tobit` against `ac_lambda_fsd`: 1 positive (Freeway), 4
negative (Asterix, Breakout, Seaquest, SpaceInvaders), with the seed SD collapsing in the
losses. Both presets ran at FSD's lr 1e-4.

**What changed afterwards, and why (CPU pilots only).**

1. *The losses are a step-size effect.* At lr 1e-4 the guard binds on under 2% of steps,
   but the trace is 4–8× smaller in L1 than FSD's. At lr 1e-3 the Acrobot and Breakout
   losses disappear, with or without the dutch trace and dV.
2. *The dutch trace and dV are dropped from the proposal.* On Acrobot (16 seeds), Breakout
   Q and Breakout AC they made no measurable difference at either lr, and the actor's
   dutch factor was clipped at 0 on 35–51% of steps. They remain as operator options and
   the `*_tobit` presets remain, unchanged, as the ablation arm.
3. *A retuned FSD does the same at its best lr.* On Acrobot, FSD at lr 2e-4 reached the
   level of `bmg` at 1e-3 (table below); on Breakout, FSD at 3e-4 did. So "BMG beats FSD at
   1e-4" would be a retuning result, and no rule here is claimed to beat a tuned FSD.
4. *What is left is the lr range, and the guard is the part with evidence.* In the pilots
   FSD degraded quickly above its best lr and the guarded rules did not. On Acrobot the
   guard was necessary (max without guard collapsed at 3e-3 and 1e-2) and sufficient
   (`fsd_guard` was flat from 3e-4 to 1e-2). The max statistic added nothing on Acrobot
   and was not separable from the guard on Breakout.

Pilot numbers behind points 3 and 4. Mean ± SD over seeds of the mean return of episodes
ending in the last 20% of steps; arms unpaired; the runs were made before the method
presets existed, as overrides of `q_lambda_tobit` / `q_lambda_fsd`.

Acrobot-v1, Q arm, 16 seeds, the screen's 81,920 steps (most cells stop at step 80,000):

| lr | 1e-4 | 2e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|---|---|
| FSD | −200 ± 197 | −120 ± 34 | −163 ± 214 | −396 ± 413 | −781 ± 321 | – |
| FSD + guard | −206 ± 114 | – | −119 ± 27 | −116 ± 11 | −121 ± 11 | −122 ± 16 |
| BMG (max + guard) | −894 ± 290 | – | −166 ± 64 | −118 ± 14 | −224 ± 205 | −210 ± 121 |
| max, no guard | – | – | – | −122 ± 31 | −513 ± 393 | −705 ± 370 |
| TO-BIT (BMG + dutch + dV) | −788 ± 382 | – | – | −115 ± 13 | – | – |

Breakout-MinAtar, Q arm, 4–5 seeds, 40,000 steps (too few seeds to separate most cells):

| lr | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|---|
| FSD | 4.51 ± 1.65 | 5.66 ± 0.72 | 5.05 ± 1.02 | 3.71 ± 1.83 | – |
| FSD + guard | 5.11 ± 1.14 | 5.68 ± 0.99 | 4.52 ± 1.13 | 5.35 ± 0.56 | – |
| BMG (max + guard) | – | – | 5.76 ± 0.59 | 5.48 ± 0.25 | – |
| max, no guard | – | – | – | 5.64 ± 0.36 | 5.19 ± 0.62 |
| TO-BIT (BMG + dutch + dV) | 3.41 ± 0.53 | – | 5.40 ± 0.25 | 5.89 ± 0.36 | 5.50 ± 0.46 |

Breakout-MinAtar, AC arm, 3 seeds, 40,000 steps:

| lr | 1e-4 | 1e-3 | 3e-3 |
|---|---|---|---|
| FSD | 4.86 ± 0.58 | 4.67 ± 1.02 | – |
| FSD + guard | 4.70 ± 0.46 | 5.66 ± 0.21 | – |
| BMG (max + guard) | – | 5.46 ± 0.11 | 4.48 ± 0.66 |
| TO-BIT (BMG + dutch + dV) | 2.57 ± 0.18 | 5.00 ± 0.16 | – |

Guard bind rate (`q_guard_bind`): `fsd_guard` 7% / 44% / 90% on Acrobot and 11% / 87% /
100% on Breakout at lr 1e-4 / 1e-3 / 3e-3; `bmg` 20% / 37% on Acrobot and 16% / 53% on
Breakout at 1e-3 / 3e-3. So FSD at its published lr already moves its prediction by more
than half of δ at the current input on roughly a tenth of steps.

**Claim to be tested** (not shown): a guarded rule keeps, at 10× and 30× FSD's lr, the
return FSD has at its best lr, where unguarded FSD loses it. No claim of a higher return
than FSD at its best lr. The comparison that tests it, each lr as its own job:

    q_lambda_fsd, q_lambda_fsd_guard         lr 1e-4 (presets), 3e-4, 1e-3, 3e-3   (agent.optimizer_kwargs.lr=...)
    q_lambda_bmg                             lr 1e-3 (preset), 3e-3
    q_lambda_bmg, inner.guard=none           lr 3e-3                               max statistic alone
    q_lambda_tobit                           lr 1e-3                               dutch trace + dV on top of BMG
    the same for ac_lambda_*

Report `*_trace_l1` and `*_guard_bind` for every arm. The idea should be closed if
`fsd_guard` at 1e-3 and 3e-3 is not better than FSD at the same lr on most tasks, or if it
is worse than FSD at 1e-4 on more tasks than it is better.

Not tested anywhere: the actor-critic arm beyond three seeds on Breakout, five of the eight
screen tasks, horizons beyond 82k steps (the leaky max has a half-life of about 6.9k
steps and can keep steps small long after gradients shrink), and λ other than 0.8. The
guard is an NLMS-style rate bound, close to the step-size bound of SwiftTD for linear
true-online TD(λ), and its saturated form is close in spirit to the intentional update
(`intentional_q`); the max statistic is AdaMax-like. No novelty check has been done.

**The true-online option.** For inside-placement operators (inner scale only: no outer D,
no global factor, no momentum) the trace and raw update have a second form, used by the
`tobit` presets:

    2. dutch trace    k = clip(α·⟨z, g⟩, 0, 1/γλ),  z ← ρ·γλ·z + (1 − ρ·γλ·k)·P ⊙ g
    3. raw update     u = (Ψ(δ) + dv)·z − dv·P ⊙ g + P ⊙ Σ untraced terms

- dV = f_θt(x_t) − f_old is the correction term of true-online TD(λ) (its "V_old" term).
  f_old is the bootstrap value from the previous step: the same normalised input, the
  parameters *before* the previous update, and for Q-learning the action actually taken
  (the agent caches q(s′,·), not the max). dV is 0 at an episode start and after a trace
  cut. It is passed through the operator argument `corr`, after Ψ, so error statistics
  see δ only; dv is dV capped at Ψ's current bound (no cap when Ψ is the identity).
- The trace is stored without α, as for FSD; the dot product in k carries it.

What is proved and what is heuristic:

| Claim | Status |
|---|---|
| Linear f, k clip and dv cap inactive: the update equals the online λ-return algorithm (van Seijen et al. 2016) with per-weight step α·P_t, for any P_t that depends on the past and s_t only | Exact; checked to 1e-10 against a brute-force forward view, with both guards and both statistics (`tests/test_tobit.py`). The accumulating trace with the same P does not have this property. |
| \|α·z_i\| ≤ α/(1−γλ) and \|Δθ_i\| ≤ α·((\|Ψ(δ)\|+\|dv\|)/(1−γλ) + \|dv\|) with the max statistic | Exact for any gradient stream, because the clip keeps the dutch factor in [0, 1]. Not true for `tobit_rms` (constant 1/√(1−β) larger). |
| A repeated gradient gives α⟨z,g⟩ → n/(1 − γλ(1−n)) ≤ 1 instead of n/(1−γλ) | Exact. |
| ρ = 0 gives one-step TD with the same inner step | Exact. |
| Deep networks | **Heuristic.** The true-online derivation needs linearity: old trace components are gradients at old parameters, and k mixes them. The clip of k and the dv cap break the equivalence whenever they bind; with decorrelated gradients k < 0 is frequent. Both bind rates and \|dV\|/\|δ\| are logged per step. |
| Actor | **Heuristic.** Only the inner scale and the dutch factor carry over; a log-π trace has no dV term. |
| Benefit of the dutch trace and dV | **None found.** Negative on the H100 screen at lr 1e-4 (confounded with the step size); no measurable difference from the accumulating trace in CPU pilots at lr 1e-4 or 1e-3. |

Not supported with `trace: dutch`: outer or global stages, momentum, PopArt, reward
centering, error transforms other than clips. `fsd_guard` and `bmg` have none of these
restrictions beyond FSD's own. The gradient-TD critics do not use the operator, so they are
unaffected.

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

The rules of §2.3.1 are examples of the second kind. `fsd_guard` and `bmg` are one inner
stage each; TO-BIT touched three places, which shows what each extension point is for:
- a new **inner stage** (`bmax_nlms`, `rms_nlms`): a per-weight step that must be seen by the trace, by
  untraced terms and by the correction alike, so the guard lives in the stage, not after it;
- a new **trace form** (`trace: dutch`): an operator option, because it changes how the
  scaled gradient enters z;
- a new **operator argument** (`corr`): a second scalar that multiplies z but must bypass
  the error transforms. It is not an untraced term, so it does not go through `extra`.

The agent's part is one cached value per critic (`true_online_corr` in `core/agent.py`).

### 2.7 The framework in the code

| Framework | Code |
|---|---|
| Experience row (interface, input normalization) | `core/agent.py`: `observe`, `reset_obs` |
| Block 1, signal: backup, value map, TD error | `core/signals.py`: `BACKUPS`, `td_error`; an agent's `signal` hook |
| Block 2, estimators and their terms | an agent's `add(...)` and `terms` hook |
| Block 3, update operator | `core/operator.py`: stage registries `ERROR`, `INNER`, `OUTER`, `GLOBAL`; options `trace`, `corr`; `PRESETS` |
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
