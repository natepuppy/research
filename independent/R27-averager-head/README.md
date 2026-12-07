# R27: What makes simplicial-embedding critics stable? Not averaging, not sparsity

**Question.** Simplicial embeddings (SEM; Obando-Ceron, Mayor, Lavoie, Fujimoto, Courville & Castro, ICLR 2026, 2510.13704) map critic features onto products of simplices. They report more stable bootstrapping in FastTD3, FastSAC and PPO, and attribute it to "sparse and discrete features". TD-MPC2's SimNorm does the same thing. There is a natural theoretical reading, and the deep-RL papers do not state it. A linear head on row-stochastic features looks like **soft state aggregation**. Aggregation and other averagers are the classical cases where off-policy TD is safe (Gordon 1995; Singh, Jaakkola & Jordan 1995; Tsitsiklis & Van Roy 1996; Szepesvári & Smart 2004). If that reading were right, SEM would be a structural cure for the deadly triad.

It is not. The safety theorems cover updates that move each aggregate *toward the target* (an averager), not the semi-gradient regression of the *mixture* onto the target that a linear head performs. For semi-gradient TD the expected update is A = Φᵀ D(γP − I)Φ, and with soft simplex features A can have eigenvalues with positive real part under off-policy D. Only hard one-hot aggregation is safe. Two consequences follow.

1. **The averager loss.** On the *same* features, use the loss Σᵢ φᵢ(s)(y − vᵢ)²/2 with prediction Q = Σᵢ φᵢ vᵢ (divided by L for L simplices). This is provably safe:
   - Its expected update is M(γB − I) with B row-stochastic, so it is Hurwitz for every off-policy distribution.
   - Each vertex value moves toward a target bounded by R_max + γ·max|v|. So with SGD and step·φ ≤ 1, sup|Q| ≤ max(sup|v₀|, R_max/(1 − γ)) **for any learned torso, any data, with no target network.**
   - The price is soft-aggregation bias.
2. **If SEM is stable in practice, the reason must lie elsewhere.** Our hypothesis is the one PQN proves for LayerNorm (Gallici et al. 2025): **bounded feature norm**. The prediction is that a dense LayerNorm critic is as stable as SEM, and that a sparse but unnormalised (top-k ReLU) critic is as unstable as a plain one.

**Status.** Laptop pilot run 7 Dec 2026. **SUPPORTED**.
- K1: the averager is unstable in 0 of 220 000 instances. Semi-gradient TD on simplex features is unstable in 4.1 % (> 0 in every configuration). Non-negative sparse features: 21.9 %; hard aggregation: 0 %.
- K2: semi-gradient diverged in 100 % of seeds on 20 unstable instances; the averager stayed within R/(1−γ) in 100 %.
- K3, deep at γ = 0.99 with no target network: divergence was dense 50 %, top-k sparse 65 %, LayerNorm 0 %, SEM 0 %, averager 0 %, and the averager never exceeded R/(1−γ).

**Follow-up 1 (norm manipulation): SUPPORTED, 8/8 arms on the predicted side, and replicated in a pre-chosen ring family.**
- L2-normalising top-k or dense features takes divergence from 50–65 % to 0 %.
- Giving SEM a learned unbounded scale takes it from 0 % to 95–100 %.

The norm bound is causal. Stability tracks feature normalisation, not sparsity.

**Follow-up 2 (dose-response and target networks): KILLED as pre-registered.**
- A fixed feature norm c from 0.5 to 16 never diverged (0/20 in every cell). The size of the bound does not matter; what stops divergence is that the norm is fixed and cannot grow.
- A target network alone cuts unbounded-arm divergence from 0.575 to 0.062. The bounded vs unbounded gap with a target network is 0.06, below the pre-registered 0.20.
- The claim is now: stability follows a *fixed* feature norm, in target-free critics. LayerNorm and SEM match (Q-RMSE 4.6 vs 5.0). The averager's guarantee costs accuracy (Q-RMSE 34, policy value 0.71 vs 0.87). The K3 predictions for the LayerNorm and top-k arms followed a 4-seed sanity run (see the smoke-test notes). See `notes/pilot_notes.md`.

Prior work:
- 2510.13704 (SEM: credits sparsity, discreteness, effective rank, fewer dormant units).
- TD-MPC2 2310.16828 (SimNorm).
- Gallici et al. 2025, PQN 2407.04811 (LayerNorm + L2 make TD stable).
- Gordon 1995 (averagers, fitted value iteration); Singh, Jaakkola & Jordan 1995 (soft state aggregation, sampled-cluster update); Tsitsiklis & Van Roy 1996; Szepesvári & Smart 2004 (interpolation-based Q-learning).
- Baird 1995; Sutton & Barto ch. 11 (deadly triad).
- Lab: N1-1 (off-policy TD divergence spectrum, a different object: which part of A diverges, not which feature geometry prevents it).

A novelty check (7 Dec 2026, 4 queries plus reading the SEM abstract) found no paper linking SEM or SimNorm to aggregation or averagers. The check independently found the same counterexample: about 10 % of random Dirichlet-feature instances are unstable.

## Pre-registered kill test (written before the pilot ran)

**Part 1, exact.** Random off-policy MDPs: Dirichlet(0.3) transitions and Dirichlet(0.3) state weighting, nS ∈ {6, 20}, k ∈ {3, 8}, γ ∈ {0.9, 0.99}, 5 000 instances per configuration. Features:
- dense Gaussian;
- non-negative sparse (unnormalised);
- hard one-hot;
- simplex softmax(z/τ), τ ∈ {0.05, 0.1, 0.3, 1, 3};
- two simplices (L = 2).

A configuration is unstable if max Re eig(A) > 1e-10.

**Part 2, sampled.** 20 instances (nS = 4, k = 2, γ = 0.99) with semi-gradient max Re eig > 0.01. Sampled TD(0), step 0.2, 32 seeds, 20 000 steps, under both losses.

**Part 3, deep.** Offline Q-learning on random 40-state, 4-action MDPs: random 16-d state embeddings, 5 000 transitions from a skewed state distribution and uniform actions, **no target network**, Adam, batch 64, 20 000 updates, γ ∈ {0.9, 0.99}, lr ∈ {1e-3, 3e-3}, 10 seeds. Torso: 16 → 64 ReLU. Arms:
- `dense`: linear head;
- `dense_ln`: LayerNorm before ReLU;
- `topk`: keep the top 8 of 64 ReLU units;
- `sem_semi`: 8 simplices × 8 vertices, τ = 1, linear head, semi-gradient;
- `sem_avg`: same features, averager loss, vertex-value scale 30.

Diverged means max |Q| > 10·R_max/(1 − γ) at any check.

- **K1.**
  - The averager is unstable in 0 configurations.
  - Semi-gradient on simplex features is unstable in ≥ 1 % of instances pooled, and in > 0 in ≥ 80 % of simplex configurations.
  - Non-negative sparse features are at least as unstable as simplex ones (sparsity is not the cure).
- **K2.** Semi-gradient diverges in ≥ 90 % of seeds on the part-2 instances. The averager stays within R_max/(1 − γ) in 100 %.
- **K3 (mechanism, γ = 0.99).**
  - `dense` and `topk` diverge in ≥ 20 % of runs each.
  - `dense_ln` and `sem_semi` diverge in ≤ 5 % each.
  - `sem_avg` diverges in 0 % and never exceeds R_max/(1 − γ) in any run, at either γ.

SUPPORTED if K1, K2 and K3. INCONCLUSIVE if two. KILLED otherwise. Reported (K4): Q error against Q* and the normalised value of the greedy policy per arm. This is the price of the averager's guarantee.

**Smoke-test changes (before this README).**
- The two-simplex averager analysis had omitted the 1/L in the prediction, which made it look unstable. That was a bug, fixed.
- Part-2 instances first had eigenvalues of only about 0.005 and did not diverge in 3 000 steps. The threshold was raised to 0.01 and the step to 0.2.
- The deep divergence threshold was lowered from 100× to 10× the bound; dense critics at Q errors of about 3 000 were not being flagged.
- The averager plateaued at about half the true value scale at τ ∈ {1, 0.3, 0.1}. Under Adam a vertex value moves about lr per step, so the vertex scale is set to 30. It still plateaus at about 50 %, which is bias, not speed. That is reported as the cost, not tuned away.
- The `dense_ln` and `topk` arms were added after a 4-seed sanity run in which `sem_semi` did not diverge while `dense` did. That run informed the K3 predictions, and this is stated here.

## Layout

| folder | contents |
|---|---|
| `code/` | `r27_averager.py`; `code/lib/io_utils.py` |
| `results/` | `exact.csv`, `sampled.csv`, `deep_g0.9.csv`, `deep_g0.99.csv`, `verdict.txt`, `details.txt` |
| `logs/` | `exact_sampled.log`, `deep_g0.9.log`, `deep_g0.99.log` |
| `notes/` | `pilot_notes.md` |
| `paper/` | `paper_rlc.md` draft |

## Run

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python code/r27_averager.py --smoke
.venv/bin/python code/r27_averager.py --exact --sampled
.venv/bin/python code/r27_averager.py --deep --gamma 0.99   # and --gamma 0.9 (run in parallel)
.venv/bin/python code/r27_averager.py --summarize
```

## Follow-up 1: manipulating the norm bound (pre-registered 7 Dec 2026, before running)

The pilot's mechanism claim (stability follows bounded feature norm, not sparsity) rested on one discriminating arm. This follow-up moves the norm bound *within* each architecture, in both directions. Script: `code/followup_norm.py`; same learner as part 3 (semi-gradient offline Q-learning, no target network, Adam, 20 000 updates); γ = 0.99, lr ∈ {1e-3, 3e-3}, 10 seeds.

- **Normalised arms:**
  - `dense_ln`, `sem_semi` (controls);
  - `topk+l2`: top-k sparse features rescaled to norm 4;
  - `dense+l2`: dense ReLU features rescaled to norm 4.
- **Unnormalised arms:**
  - `dense`, `topk` (controls);
  - `sem_semi+scale`: SEM features × s(x), a learned, unbounded softplus scale;
  - `dense_ln+scale`: LayerNorm features × s(x).

  The scale's input is the torso hidden layer, with stop-gradient.
- **Environments.**
  - `random`: the pilot generator with fresh seeds 100+.
  - `ring`: a structurally different family chosen before running. 40 states on a ring; actions −1/+1/stay/jump to a fixed random state; slip 0.2; smooth rewards plus one goal; 16-d Fourier state features.

A 1-seed, 1 500-update crash check was run before this section was written. It is not counted.

- **K7 (random family).** ≥ 7 of 8 arms on the predicted side: each normalised arm diverges in ≤ 5 % of runs, each unnormalised arm in ≥ 20 %.
- **K8 (ring family).** The maximum divergence among normalised arms is below the minimum among unnormalised arms. If no unnormalised arm diverges in ≥ 10 % of ring runs, K8 is declared uninformative and the verdict rests on K7.

SUPPORTED if K7, and K8 is either true or uninformative. INCONCLUSIVE if exactly one of K7 and K8 holds. KILLED if both fail.

## Follow-up 2: dose-response in the norm, and target networks (pre-registered 7 Dec 2026 14:26, before running)

Follow-up 1 moved the norm bound in one binary step (fixed norm 4 vs a learned unbounded scale), always without a target network. This follow-up asks two things. Is there a dose-response in the norm itself? Does the effect survive a standard target network? Script: `code/followup_dose.py`. It uses the same learner as follow-up 1: semi-gradient offline Q-learning, linear head, Adam, 20 000 updates, γ = 0.99, lr ∈ {1e-3, 3e-3}, random family. Divergence again means max |Q| > 10·R_max/(1 − γ) at any check.

- **Dose part.** Torsos `topk` and `sem_semi`. Their features are L2-normalised, then multiplied by a **fixed** scale c ∈ {0.5, 1, 2, 4, 8, 16}, so ‖φ‖ = c exactly. Nothing is learned in the scale. Fresh seeds 200–209 × 2 learning rates = 20 runs per cell, 240 runs.
- **Target-network part.** Bootstrap targets come from a frozen copy of all parameters, hard-copied every N = 500 updates (40 copies per run).
  - Bounded arms: `dense_ln`, `sem_semi`, `topk+l2`, `dense+l2` (norm 4). These run with the target network only, because all four diverged in 0 % of runs without one, in both families.
  - Unbounded arms: `dense`, `topk`, `sem_semi+scale`, `dense_ln+scale`. These run both with and without the target network on the same seeds, so the reduction is measured within seeds.
  - Fresh seeds 300–309 × 2 learning rates = 20 runs per cell, 240 runs.
- **A derived bound.** With ‖φ‖ = c, |Q| ≤ c‖w‖. Adam moves each head coordinate by at most (1 − β₁)/√(1 − β₂)·lr = 3.16·lr per step (Kingma & Ba). With K = 64 features, |Q| ≤ c·8·3.16·lr·T after T updates, plus an initial term of about 0.08c. Divergence (|Q| > 10·R_max/(1 − γ) ≈ 1 000) is therefore **impossible** for c below c_reach ≈ 1.98 at lr = 1e-3 and ≈ 0.66 at lr = 3e-3. A heuristic version assumes a typical Adam step of lr rather than 3.16·lr. It gives c ≈ 6.3 and ≈ 2.1. The bound is only a necessary condition. Follow-up 1 already found `topk+l2` stable at c = 4, so the transition should lie above the bound.
  - Prediction: the critical c (the first c at which pooled divergence reaches 50 %) lies in (4, 16] for both torsos.
  - Note: c = 0.5 lies below c_reach at both learning rates. The low end of K9(b) is therefore guaranteed by the bound, unless the code has a bug. K9's real tests are monotonicity and the high end.
- **K9 (dose-response).** For **each** of `topk+l2@c` and `sem_semi+l2@c`, with pooled divergence over 20 runs per c:
  - (a) monotone: each c's rate ≥ the previous c's rate − 0.10;
  - (b) transition: c = 0.5 diverges in ≤ 5 %, and c = 16 in ≥ 50 %.

  K9 holds if (a) and (b) hold for both torsos.
- **K10 (target networks reduce but do not remove the gap).** With the target network:
  - (i) every bounded arm diverges in ≤ 5 %;
  - (ii) mean unbounded divergence minus mean bounded divergence ≥ 0.20;
  - (iii) mean unbounded divergence with the target network ≤ mean unbounded divergence without it (same seeds) − 0.10.

  K10 holds if (i), (ii) and (iii) all hold.

SUPPORTED if K9 and K10 both hold. INCONCLUSIVE if exactly one holds. KILLED if neither holds. The critical-c prediction and the bound check are reported but do not enter the verdict.

**Probe (disclosed).** Before this section was written, one probe ran on seed 999, which the study does not use.
- It checked that `followup_dose.run` with c = 4 and no target network reproduces `followup_norm.run` bit-for-bit (T = 1 500; `topk+l2`, `sem_semi+scale`, `dense_ln`).
- It timed one full run (`topk+l2`, c = 1, N = 500): 8 s.

The probe informed no threshold. The c grid, N = 500 and the thresholds were chosen before it ran. The (4, 16] prediction uses only follow-up 1's published c = 4 result.
