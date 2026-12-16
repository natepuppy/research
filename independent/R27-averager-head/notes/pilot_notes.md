# R27 pilot notes

Run: `code/r27_averager.py`.
- Part 1: 44 configurations × 5 000 random instances, exact eigenvalues.
- Part 2: 20 unstable instances × 32 seeds × 20 000 sampled TD steps, both losses.
- Part 3: 5 arms × 2 γ × 2 learning rates × 10 seeds = 200 deep runs, 20 000 Adam updates each, no target network. γ = 0.9 and γ = 0.99 were run in parallel.

All on CPU. Logs in `logs/`.

## Verdict (pre-registered)

**SUPPORTED.**
- K1:
  - the averager loss is unstable in 0 of 44 configurations (220 000 instances);
  - semi-gradient TD on simplex features is unstable in 4.1 % of instances pooled, and in > 0 in every simplex configuration;
  - non-negative sparse features: 21.9 %; hard one-hot: 0 %.
- K2: semi-gradient TD diverged in 100 % of seeds on all 20 unstable instances. The averager stayed within R_max/(1 − γ) in 100 %.
- K3 (γ = 0.99): divergence was dense 50 %, top-k 65 %, LayerNorm 0 %, SEM semi-gradient 0 %, SEM averager 0 %. The averager exceeded R_max/(1 − γ) in 0 of 40 runs.

## What happened

- **Simplex features are not a structural cure.** Exact instability rates for semi-gradient TD under off-policy weighting (`results/exact.csv`):
  - hard aggregation 0 %, always;
  - soft simplex 0.3–11 % (by temperature: τ = 0.05 2.0–3.7 %, τ = 0.1 3.5–6.4 %, τ = 0.3 1.6–10.9 %, τ = 1 0.3–9.1 %, τ = 3 0.3–5.2 %), so not monotone in temperature;
  - two simplices 2.8–12.9 %;
  - dense Gaussian 1.3–17.3 %;
  - non-negative sparse 12.7–28.5 %, the worst.

  Sparsity without normalisation is the *least* safe geometry. The averager loss on the same features is safe in every instance. The largest eigenvalue it reached in any instance was −4·10⁻¹³, which is ≤ 0 to machine precision, as the Gershgorin argument requires; the marginal cases are hard features, where some aggregates are nearly unvisited.
- **In the deep test, stability follows feature normalisation, not sparsity.** LayerNorm and SEM never diverged. The unnormalised arms did, dense or sparse. The two normalised arms reach the same accuracy at γ = 0.99 (Q-RMSE 4.6 vs 5.0, normalised policy value 0.95 vs 0.87). The sparse unnormalised arm is the worst of all: 65 % divergence, median peak |Q| at 10× the bound. This is the PQN account (LayerNorm bounds the off-policy term) applied to SEM. Softmax outputs have bounded norm (‖φ‖₂ ≤ √L) whatever the pre-activations do.
- **The averager's guarantee is real and it is not free.** Its peak |Q|/bound stayed at 0.38–0.47 in every run. But it is biased: Q-RMSE 34 vs 5 for the same features with semi-gradient TD at γ = 0.99, and 2.5 vs 0.3 at γ = 0.9. Its greedy-policy value is 0.71 vs 0.87 at γ = 0.99. Over the smoke runs, the bias did not shrink with lower temperature (τ = 0.3, 0.1) or with a value-scale reparametrisation. It is the soft-aggregation bias: the torso does not learn features sharp enough to remove it.

## Honest reading

- The K3 predictions for `dense_ln` and `topk` were written after a 4-seed sanity run that had already shown `sem_semi` stable and `dense` divergent (stated in the README). The pre-registered 10-seed pilot confirmed them at 20 runs per arm. A clean confirmation needs a second environment chosen in advance; see the paper-version list.
- The mechanism claim, that SEM is stable *because* of bounded feature norm, is supported by one discriminating arm, top-k: sparse, unbounded, unstable. It is not yet supported by a manipulation of the norm bound inside SEM. The obvious one is SEM features multiplied by a learned unbounded scale. If the bounded-norm account is right, that should bring divergence back.
- The averager loss is a guaranteed-safe head with a large accuracy cost in this setting. It is useful as a safe fallback and a theoretical anchor. As a method it does not beat SEM or LayerNorm here, and the paper must not sell it as one.

## For the paper version

1. **Scale manipulation:** SEM × learned scale s(x) (unbounded), and LayerNorm with an unbounded learned gain. Prediction: divergence returns as the norm bound is removed.
2. **A second, pre-chosen environment:** Baird's 7-star with learned torso features and off-policy MinAtar (Breakout, Asterix) with no target network, PQN-style. Measure divergence for dense / LN / top-k / SEM.
3. **Reducing averager bias:** sharper features (sparsemax instead of softmax), more vertices, or annealed temperature. Predicted: the bias falls toward the semi-gradient solution as the features approach hard aggregation, where the two losses coincide.
4. **A theorem for the claim the deep test suggests:** with bounded features and Adam, a bound on the growth of |Q| as a function of ‖φ‖ and the learning rate (the PQN-style argument). Then whether SEM's bound √L predicts its stability margin relative to LayerNorm's √H.

## Odds

- **Novel:** the counterexample to the "simplex = averager" reading; the averager head and its bounded-value theorem for any torso; the sparsity-versus-normalisation dissociation, which contradicts SEM's stated mechanism ("sparse and discrete features").
- **Weaker:** the mechanism rests on a single discriminating arm, and the method half is a negative result on accuracy.

25–35 % at RLC as a scientific-understanding paper. Higher with item 1, which would make the mechanism causal.

## Follow-up 1 result (7 Dec 2026): manipulating the norm bound

**SUPPORTED** (`results/norm_verdict.txt`). K7: 8/8 arms on the predicted side in the random family. K8: in the pre-chosen ring family, the maximum normalised divergence (0.00) is below the minimum unnormalised divergence (0.50).

Divergence rate, random | ring (20 runs each, γ = 0.99, no target network):

| arm | random | ring |
|---|---|---|
| LayerNorm | 0.00 | 0.00 |
| SEM | 0.00 | 0.00 |
| **top-k → L2-normalised** | **0.00** (top-k alone 0.60) | **0.00** (0.65) |
| **dense → L2-normalised** | **0.00** (dense alone 0.65) | **0.00** (0.50) |
| **SEM × unbounded scale** | **1.00** | **0.95** |
| **LayerNorm × unbounded scale** | **0.30** | **0.75** |

The norm bound now moves stability in both directions, inside every architecture and in two environment families. Normalising sparse or dense features removes divergence completely. Removing the bound from SEM (one learned scalar per input) makes it the *most* divergent arm. The mechanism is causal: SEM is stable because softmax outputs have bounded norm, not because of sparsity or convexity.

Accuracy among the stable arms differs little (Q-RMSE 6–13 random, 11–23 ring), so the norm bound alone buys stability, not accuracy.

**Odds revision.** 35–45 % (from 25–35 %). The pilot's weakest point, one discriminating arm, is replaced by a two-way manipulation that replicates in a second family.

## Follow-up 2 result (7 Dec 2026): dose-response in the norm, and target networks

**KILLED** (`results/dose_verdict.txt`). Both kill tests failed as pre-registered.

**K9 (dose-response): failed.** With features L2-normalised to a fixed norm c, nothing diverged at any c ∈ {0.5, 1, 2, 4, 8, 16}, for top-k or SEM, at either learning rate (0/20 in every cell). There is no threshold in the tested range. The prediction that divergence rises with c and passes 50 % by c = 16 was wrong.

Accuracy improves with c and levels off. Median Q-RMSE was 35 → 11–12 (top-k) and 13 → 4–5 (SEM), and peak |Q| stays below the R/(1−γ) bound in every run.

**K10 (target network): failed on its gap clause.**
- (i) Every bounded arm with a target network diverged in 0 %: passed.
- (iii) A target network cuts divergence in the unbounded arms from 0.575 to 0.062 on the same seeds: passed.
- (ii) The bounded vs unbounded gap with a target network is 0.062, not the required ≥ 0.20: failed.

| unbounded arm | no target | target every 500 |
|---|---|---|
| dense | 0.65 | 0.00 |
| top-k | 0.55 | 0.00 |
| SEM × learned scale | 1.00 | 0.25 |
| LayerNorm × learned scale | 0.10 | 0.00 |

**Reading.**
1. **The mechanism, refined.** Follow-up 1 showed that removing normalisation causes divergence. This follow-up shows that the *size* of a fixed bound does not matter over a 32× range. What prevents divergence is that the feature norm cannot grow: with free features, the torso and head can jointly inflate ‖φ‖ along the off-policy unstable direction. The right statement is "stability follows a fixed feature norm, not a small one". That is closer to PQN's argument (LayerNorm removes the torso's ability to scale features) than to a step-size condition. A reviewer would have asked about the bound's size, and this is the answer.
2. **Scope.** A target network (hard copy every 500) removes most of the instability by itself. Only SEM with a learned scale still diverges, at 25 %. The finding therefore matters most in the target-free regime that PQN and its successors use, which is how the paper is already framed. Measured at 20 000 updates, the target-network arms are much less accurate (Q-RMSE about 45 against 4–12), so a lag cost is still in those numbers.
3. **Reachability bound (reported).** Adam's per-step cap guarantees no divergence below c ≈ 2 (lr = 10⁻³) and c ≈ 0.66 (lr = 3·10⁻³). The observed stability goes far beyond that bound, so the bound is not the explanation.

**Odds revision.** 30–40 % (from 35–45 %). The causal story survives in a sharper form: fixed, not small. But the dose-response test failed, and the target-network result narrows the practical scope to target-free critics. The paper must state both.

## Follow-up 3 result (7 Dec 2026): fixed vs bounded vs growing norm, and growth as a predictor

**INCONCLUSIVE** (`results/growth_verdict.txt`). K11 failed and K12 held, as pre-registered. Settings: lr = 3·10⁻³, γ = 0.99, no target network, random family, fresh seeds 400–419, 20 runs per cell.

**K11: failed on clause (a).**
- (a) Every ball cell ≤ 5 %: failed. The maximum was 0.30 (top-k, c = 32).
- (b) Mean grow minus mean ball ≥ 0.20: passed (0.408 − 0.067 = 0.342).

Divergence rate (top-k | dense; 20 runs each):

| c | fixed ‖φ‖ = c | ball ‖φ‖ ≤ c | growing cap c(1 + t/2000) |
|---|---|---|---|
| 1 | 0.00 \| 0.00 | 0.00 \| 0.00 | 0.15 \| 0.00 |
| 8 | 0.00 \| 0.00 | 0.00 \| 0.00 | 0.45 \| 0.50 |
| 32 | **0.15 \| 0.05** | **0.30 \| 0.10** | 0.65 \| 0.70 |
| unconstrained | 0.65 \| 0.75 | | |

The initial mean ‖φ‖ is about 6.5 (top-k) and 7.8 (dense). The ball arms at c = 1 and c = 8 end pinned at their cap: final median ‖φ‖ is 1.0 and 8.0, and the c = 1 ball runs are numerically identical to fixed c = 1. In practice those arms are fixed-norm arms. Only at c = 32 does the ball let the norm move, and it climbs to the cap (median final 31–32).

Growing-cap runs at c = 8 and 32 diverged once the cap had reached about 30–250. The median cap at divergence was about 65 (dense) and about 85 (top-k). The three top-k runs that diverged at c = 1 did so late (updates 18 700–19 900), with the cap at 10–11.

**K12: held.**
- Pooled over `dense`, `topk` and `sem_semi+scale` (60 runs, 48 diverged), the AUC of G = ‖φ‖(500)/‖φ‖(0) was 0.856 (≥ 0.80).
- Precedence: the norm doubled before |Q| passed R/(1−γ) in 48/48 diverging runs. Median t_φ was 200 vs t_Q 350 (dense), 200 vs 650 (top-k) and 50 vs 150 (SEM × scale).

Caveats (reported, not part of the verdict):
- The pooled AUC is helped by `sem_semi+scale`. All 20 of those runs diverged, with G ≈ 140–220 against 3–5 for the others. Within arm, AUC was 0.91 for dense and 0.69 for top-k. Pooled over dense and top-k only, it was 0.75.
- Precedence is not specific. All 12 stable unconstrained runs also doubled their feature norm. Growth is necessary in these data, but early growth alone does not separate top-k runs well.

**Reading.**
1. **Follow-up 2's "fixed, not small" was too strong.** A fixed norm of 32 diverges (0.15 top-k, 0.05 dense). Follow-up 2 tested only up to 16, where nothing diverged. So size matters, with a threshold between 16 and 32 at lr = 3·10⁻³. Bounding the norm does not help if the bound is large: ball at 32 behaves like fixed at 32, or slightly worse (0.30 / 0.10).
2. **"Cannot grow" is not the mechanism by itself; "cannot get large" is.** The growing cap is unstable roughly in proportion to how high the cap gets before the run ends (c = 1 → 11: 0.15 / 0.00; c = 8 → 88: 0.45 / 0.50; c = 32 → 352: 0.65 / 0.70, about the unconstrained rate). Unconstrained critics diverge because their features grow quickly, about 3–4× in 500 updates, to norms of 50–100, which is the range where even fixed or capped features become unsafe.
3. **Revised claim.** In target-free critics, stability follows a feature norm that is held at a moderate level (here ≤ 8–16, against an initial norm of about 7). Free features grow past that level within a few hundred updates, before Q blows up. This is a dose-response in the norm, as follow-up 2 originally predicted, but its transition lies above the range follow-up 2 tested. It is consistent with the PQN-style reading that normalisation works by capping the norm's scale.

**Odds revision.** 30–40 % (unchanged). The verdict is mixed and the claim moves again. That costs credibility unless the paper presents the three follow-ups as one dose-response story. On the other side, the mechanism is now cleaner: a threshold in ‖φ‖, early growth that precedes blow-up in every diverging run, and a growing cap that reproduces unconstrained divergence.
