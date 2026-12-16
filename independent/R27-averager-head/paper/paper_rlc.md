# Simplex Features Do Not Make TD Safe: Normalisation, Not Sparsity, Stabilises Simplicial Critics

*RLC-length draft; every number is from this folder's results.*

## Abstract

Simplicial embeddings (SEM) and SimNorm map critic features onto products of simplices. They are credited with stabilising bootstrapped value learning through "sparse and discrete features". A linear head on simplex-valued features looks like soft state aggregation, the classical setting in which off-policy TD is safe. We show this reading is wrong for the semi-gradient TD that deep critics use. On random off-policy problems, the expected TD update on soft simplex features is unstable in 4.1% of instances, and in every one of the 24 simplex configurations tested. Only hard one-hot aggregation is always stable. Sampled TD diverges on every unstable instance we built.

Changing the loss, not the features, restores the classical guarantee. The averager loss Σᵢφᵢ(s)(y − vᵢ)² is stable in all 220,000 instances. With a step size of at most 1 it keeps |Q| ≤ R_max/(1−γ) for any learned torso, any data distribution, and no target network. Its price is soft-aggregation bias.

If geometry does not explain SEM's stability, what does? In offline Q-learning without a target network at γ = 0.99, plain and top-k-sparse critics diverge in 50% and 65% of runs. LayerNorm and SEM critics never diverge and reach the same accuracy. Stability follows bounded feature norm, as PQN proves for LayerNorm, and not sparsity: the sparse, unnormalised critic is the least stable of all. A causal follow-up confirms this in two environment families. L2-normalising sparse or dense features eliminates divergence (50–65% → 0%). Giving SEM a learned unbounded scale makes it diverge in 95–100% of runs. Both pre-registered verdicts are **supported**. A third pre-registered test was killed: any fixed norm from 0.5 to 16 is stable, and a target network removes most of the instability. A fourth was inconclusive. A fixed or capped norm of 32 does diverge (5–30%), and a slowly growing cap diverges in proportion to how far it grows. Unconstrained features grow 3–4× within 500 updates, and in every diverging run the norm doubled before |Q| exceeded R_max/(1−γ). Stability therefore follows a feature norm held at a moderate level; unnormalised critics fail because their features grow past it.

## 1 Introduction

The deadly triad of off-policy data, bootstrapping and function approximation is the standing obstacle to stable value learning. Two architectural fixes now dominate practice: LayerNorm in the critic (PQN; Gallici et al. 2025) and projecting features onto simplices (SimNorm in TD-MPC2; SEM, Obando-Ceron et al. 2026). For LayerNorm there is a theorem. For SEM there is an explanation in words: the features are sparse and discrete.

A precise reading suggests itself. If φ(s) lies on a simplex, the head Σᵢφᵢ(s)wᵢ is a convex combination of vertex values, a soft state aggregation. Aggregation and other averagers are exactly the cases in which off-policy dynamic programming with function approximation is a contraction (Gordon 1995; Singh, Jaakkola & Jordan 1995; Tsitsiklis & Van Roy 1996). If that were the mechanism, SEM would be a structural cure.

It is not. The classical guarantees cover updates that move each aggregate *toward the target*. A linear head trained by semi-gradient TD instead regresses the *mixture* onto the target, and that update can be unstable even on simplex features.

**Contributions.**
1. Exact counterexamples. Semi-gradient TD on soft simplex features is unstable off-policy, while hard aggregation is not.
2. The averager loss on the same features. Its expected update is always stable, and it keeps values bounded for any learned representation.
3. A deep dissociation. Normalised critics (LayerNorm, SEM) are stable; unnormalised ones (dense, top-k sparse) are not, whatever their sparsity.

## 2 Theory

**Semi-gradient TD.** For features Φ, off-policy weighting D and transitions P, the expected update is A = Φᵀ D(γP − I)Φ. With hard features (one-hot rows), ΦᵀDΦ is diagonal and A is row-diagonally dominant after scaling, so it is Hurwitz. With soft rows that argument fails, and nothing replaces it.

**Averager TD.** Predict Q(s) = Σᵢφᵢ(s)vᵢ (divided by L for L simplices) and minimise Σᵢφᵢ(s)(y − vᵢ)²/2. The expected update is M(γB − I), where M = diag(ΦᵀD𝟙) and B = M⁻¹ΦᵀDPΦ is row-stochastic. By Gershgorin every eigenvalue has real part at most max mᵢ(γ − 1) < 0.

Sample-wise, each vᵢ moves toward a target y with |y| ≤ R_max + γ maxⱼ|vⱼ|, with weight α·φᵢ ≤ 1. So maxᵢ|vᵢ| never exceeds max(maxᵢ|vᵢ⁽⁰⁾|, R_max/(1−γ)). Nothing in this argument involves how φ is produced. It holds for a learned torso, any data, and Q-learning's max, with no target network.

## 3 Pre-registered study

**Part 1, exact.** Random off-policy problems (Dirichlet(0.3) transitions and state weights; nS ∈ {6, 20}; γ ∈ {0.9, 0.99}), 5,000 instances per configuration. Feature types: dense Gaussian; non-negative sparse; hard; simplex softmax(z/τ) with τ ∈ {0.05, 0.1, 0.3, 1, 3}; two simplices.

| features | unstable (semi-gradient) | unstable (averager) |
|---|---|---|
| hard one-hot | 0 | 0 |
| simplex, τ = 0.05 / 0.1 / 0.3 / 1 / 3 | 2.0–3.7% / 3.5–6.4% / 1.6–10.9% / 0.3–9.1% / 0.3–5.2% | 0 |
| two simplices | 2.8–12.9% | 0 |
| dense Gaussian | 1.3–17.3% | — |
| non-negative sparse | 12.7–28.5% | — |

The largest averager eigenvalue in any instance was −4·10⁻¹³.

**Part 2, sampled.** 20 instances with semi-gradient max Re eig > 0.01; sampled TD(0), step 0.2, 32 seeds, 20,000 steps. Semi-gradient TD diverged in 100% of seeds. The averager stayed within R_max/(1−γ) in 100%.

**Part 3, deep.** Offline Q-learning on random 40-state, 4-action MDPs with random 16-d state embeddings; 5,000 transitions from a skewed state distribution; no target network; Adam; 20,000 updates; 10 seeds × 2 learning rates.

| γ = 0.99 | diverged | Q-RMSE (finite) | policy value | peak \|Q\| / bound |
|---|---|---|---|---|
| dense | 50% | 79.8 | 0.73 | 8.5 |
| top-k sparse (8 of 64) | 65% | 103.6 | 0.62 | 10.1 |
| LayerNorm | 0% | 4.6 | 0.95 | 0.69 |
| SEM, semi-gradient | 0% | 5.0 | 0.87 | 0.70 |
| SEM, averager loss | 0% | 34.0 | 0.71 | 0.38 |

At γ = 0.9 no arm diverged. Q-RMSE was 0.30 (SEM), 0.34 (LayerNorm), 0.65 (top-k), 0.73 (dense) and 2.46 (averager).

All three pre-registered tests passed. The K3 predictions for the LayerNorm and top-k arms were written after a four-seed sanity run.

### 3.4 Causal test: manipulating the bound (pre-registered follow-up)

We crossed normalisation with architecture. In one direction, top-k and dense features were L2-normalised before the head. In the other, the bound was removed from SEM and LayerNorm with a learned unbounded per-feature scale. Environments: the random family (fresh seeds) and a pre-chosen ring family; 20 runs per arm, γ = 0.99, no target network.

| arm | diverged (random) | diverged (ring) |
|---|---|---|
| top-k / top-k + L2 | 60% → **0%** | 65% → **0%** |
| dense / dense + L2 | 65% → **0%** | 50% → **0%** |
| SEM / SEM × scale | 0% → **100%** | 0% → **95%** |
| LayerNorm / LayerNorm × scale | 0% → **30%** | 0% → **75%** |

K7 (every arm on its predicted side of the stable/unstable split): 8/8. K8 (ring: maximum normalised divergence below minimum unnormalised): 0.00 < 0.50. Both passed. With the bound removed, SEM becomes the *least* stable architecture.

### 3.5 Size of the bound, and target networks (pre-registered follow-up; killed)

We fixed ‖φ‖ = c for c ∈ {0.5, 1, 2, 4, 8, 16} (top-k and SEM torsos; lr ∈ {10⁻³, 3·10⁻³}; 20 runs per cell). We predicted that divergence would rise with c and exceed 50% by c = 16. It was 0% in every cell, so there is no threshold in a 32× range. Accuracy improved with c: Q-RMSE fell from 35 to 12 (top-k) and from 13 to 5 (SEM).

Adding a hard-copied target network (every 500 updates) cut divergence in the unbounded arms from 57.5% to 6.2% on the same seeds. Only SEM with a learned scale still diverged (25%), and no bounded arm diverged. The pre-registered gap of ≥ 0.20 between unbounded and bounded arms with a target network was not met (0.06). Both tests failed.

What prevents divergence in this range is that the feature norm is *fixed*, not that it is small. §3.6 qualifies this: at c = 32 a fixed norm does diverge. With free features, the torso can inflate ‖φ‖ along the off-policy unstable direction. Target networks largely remove the problem, so the result concerns target-free critics.

### 3.6 Fixed, bounded or growing norm (pre-registered follow-up; inconclusive)

At lr = 3·10⁻³ (20 runs per cell) we compared four arms on top-k and dense torsos: a fixed norm ‖φ‖ = c; a ball projection ‖φ‖ ≤ c; a cap that grows as c(1 + t/2000); and no constraint. The initial feature norm is about 7.

| c | fixed | ball | growing cap |
|---|---|---|---|
| 1 | 0% / 0% | 0% / 0% | 15% / 0% |
| 8 | 0% / 0% | 0% / 0% | 45% / 50% |
| 32 | 15% / 5% | 30% / 10% | 65% / 70% |

(top-k / dense; unconstrained 65% / 75%.)

We predicted that the ball would be stable at every c. It was not: at c = 32 the features climb to the cap and the critic diverges. At c ≤ 8 the ball arms sit on their cap and behave like fixed-norm arms. The growing cap diverged more than the ball, as predicted (mean 41% vs 7%). Its rate rises with how large the cap becomes, and the runs diverged once the cap had passed about 30–250.

The second test was whether early growth predicts divergence. In the unconstrained arms (dense, top-k, SEM × learned scale; 60 runs), the ratio G = ‖φ‖(500)/‖φ‖(0) predicted eventual divergence with AUC 0.86. The norm doubled before |Q| passed R_max/(1−γ) in all 48 diverging runs. Two caveats apply. First, the pooled AUC is helped by SEM × scale, which always diverges with very large G; within-arm AUC is 0.91 for dense and 0.69 for top-k. Second, the stable runs grew too.

The two results correct §3.5. The size of the norm does matter, but the threshold lies between 16 and 32 at these settings. The best-supported reading is that stability requires the feature norm to be held at a moderate level. Unnormalised critics leave that range within a few hundred updates, before their values blow up.

## 4 Discussion

**What SEM's stability is.** Not convexity: soft simplex features admit unstable TD. Not sparsity: sparse, unnormalised features are the least stable, both exactly (Part 1) and in the deep test (Part 3). The account consistent with all three parts is the one PQN proves for LayerNorm. A normalised feature vector bounds the off-policy amplification term. The softmax bounds ‖φ‖ by √L whatever the torso computes. §3.4 runs the causal test: removing the bound inside SEM brings divergence back, and adding it to sparse features removes it.

**When to use the averager loss.** It is the only option here with a guarantee that does not depend on the torso. It is the right choice when divergence is unacceptable, or as an anchor for theory. In this test it cost a factor of about 7 in Q error. Sharper features shrink the gap, since the two losses coincide for hard aggregation.

**Limits.** Two small deep environment families. The result is about target-free critics: with a target network the gap mostly closes (§3.5). The stable norm range was measured at one learning rate (§3.6); its dependence on lr and on the environment is untested. The bound buys stability, not accuracy: Q-RMSE among stable arms is similar.

## References

Obando-Ceron, Mayor, Lavoie, Fujimoto, Courville & Castro 2026 (2510.13704, SEM); Hansen et al. 2024 (TD-MPC2, SimNorm, 2310.16828); Gallici et al. 2025 (PQN, 2407.04811); Gordon 1995; Singh, Jaakkola & Jordan 1995; Tsitsiklis & Van Roy 1996, 1997; Szepesvári & Smart 2004; Baird 1995; Sutton & Barto 2018 ch. 11.
