# R25: Weight decay is a value prior, and AdamW makes it a risk preference

**Question.** Weight decay is now standard in value-based deep RL: BBF uses AdamW with decay 0.1, SimBa and BRO use AdamW, and PQN needs L2 for convergence without a target network (Gallici et al. 2025, "use sparingly"). It is treated as a plasticity or stability regulariser. But a penalty on parameters is a prior on values, and the prior a TD learner ends up with depends on how the penalty enters the optimiser. For a parameter that only one (state, action) uses (tabular, one-hot, or the last layer of a sparse code), the equilibrium of the update gives two different laws.

- **Coupled L2** (SGD, or Adam with λ‖w‖²/2 in the loss): the expected gradient vanishes at  q = p·ȳ / (p + λ),  where p is the chance a minibatch sample hits that (s, a) and ȳ the mean target. The shrinkage depends on **how rarely** the pair is sampled and not on noise. Along a path it compounds: a per-state discount γ·p_s/(p_s + λ). Amit, Meir & Ciosek (2020) proved the global version (L2 ≡ smaller discount under orthonormal features); the per-state, visitation-weighted form and its policy consequences are not stated there.
- **Decoupled AdamW**: Adam's step is m/√v, so the equilibrium is E[g]/√E[g²] = wd·q. With E[g] = −p·b and E[g²] = (p(σ²+b²) − p²b²)/B + p²b² (b = ȳ − q, σ the std of the target, B the batch), the bias is  b ≈ wd·q·σ/√(Bp) for b ≪ σ. It depends on **how noisy** the target is. With σ = 0 there is no bias (until a cap |q| < √(Bp/(1+(B−1)p))/wd). The learning rate cancels.

So the same "weight decay" makes an L2 agent averse to rarely sampled actions and an AdamW agent averse to noisy ones. The second is a risk preference that nobody chose. With BBF-scale decay (0.1) and a rare, noisy action it is not small. A single-parameter probe confirmed both laws before this README was written (`notes/pilot_notes.md`).

**Status.** Laptop pilot run 7 Dec 2026. **SUPPORTED**:
- K1: r = 1.0000, median error 0.03 % over 144 coupled-L2 cells.
- K2: r = 0.9997 for the AdamW bias; ≤ 0.31 % bias without noise.
- K3: the greedy choice matches the predicted prior in 205/205 cells.

There is a double dissociation. Coupled-L2 bias is flat in noise (26 %) and grows with rarity (16 → 37 %) and depth (7 → 45 %). AdamW bias grows with noise (0 → 4 → 9 %) and barely depends on rarity or depth. Adam+L2 equals SGD+L2. Weight decay flips the greedy action to the wrong arm in 41/216 cells: always rare-action cells under L2, always noisy-reward cells under AdamW.

**Follow-up 1 (k-sparse features): INCONCLUSIVE as recorded.**
- K9 passed: the mean-field AdamW law predicts the bias with r = 0.981 and slope 1.02 over 240 runs, across sharing from tabular to 16-of-32 features. The prior shrinks 2–3× as features densify, as predicted.
- K10 (monotone decline in k) has a median Spearman of exactly −0.80 against a threshold of ≤ −0.8. In floating point it is −0.7999…, so the script recorded False, and that verdict was not overruled.

**Follow-up 2 (learned embedding-table networks): INCONCLUSIVE as recorded.**
- K11 failed (0/8): a per-state embedding table (e = 8, 16) gives no more AdamW prior than K4's dense MLP; the gap is 0.000–0.003 against a threshold of 0.02.
- K12 passed (3/3 arms): with a paired measurement, the noise-induced bias in every network arm is the tabular law scaled by 0.10–0.12, with Pearson 0.997–0.998 across (ρ, wd).

K4's "absent" prior was therefore a precision null. The prior survives in learned networks with the right dependence on noise, rarity and wd, but about 10× smaller, and here it does not move the greedy policy. See `notes/pilot_notes.md`.

**Follow-up 3 (predicting the attenuation): INCONCLUSIVE as recorded.** The "L1 law" contracts AdamW's per-parameter equilibrium with the Jacobian. It predicts that the network NIB is the tabular law with wd scaled by α = (Jθ)_n/(Q_n‖J_n‖₁) ≈ (L+1)/‖J_n‖₁, measured on the noise-free network.
- K13 failed: over 16 cells in 8 new configs, Pearson is 0.864 (threshold 0.9), though the measured-to-predicted ratio, 0.93, is inside [0.6, 1.5].
- K14 passed: across configs, α orders the measured attenuation with Spearman 0.74.
- The law beats follow-up 2's constant factor (RMSE 0.0061 vs 0.0103). It explains why attenuation falls with width, from 0.15 at H = 16 to ≈ 0.01 at H = 256.
- It misses a learning-rate effect: at lr 2e-3 the measured attenuation is 2× α. It also over-predicts at H = 256.

See `notes/pilot_notes.md`.

**Caveat (K4, reported):** in a dense one-hidden-layer MLP the AdamW noise prior is absent at wd ≤ 0.3, and coupled L2 instead erases the gap between arms. The claim is therefore scoped to parameters private to an (s, a); see `notes/pilot_notes.md`.

Prior work: Amit et al. 2020 (2007.02040, L2 ≡ discount, orthonormal features); Loshchilov & Hutter 2019 (AdamW); Gallici et al. 2025 PQN (2407.04811); Schwarzer et al. 2023 BBF; Lee et al. 2025 SimBa/SimbaV2 (2502.15280, replaces decay by projection); Lyle et al. 2024 (2402.18762) and NaP (2407.01800) on decay and plasticity; Manek & Kolter 2022 (regularisation pitfalls in off-policy TD). Lab: R16 (Huber as risk preference: a different mechanism, the loss; here it is the optimiser), R23 (support as horizon).

## Pre-registered kill test (written before the pilot ran)

Design. A fork. s₀ has `Safe` and `Risky`; each enters its own corridor of D ∈ {0, 3} states ending in a reward: Safe pays μ_S = 1 deterministically, Risky pays μ_R + σ·N(0,1), μ_R ∈ {1.1, 1.3}, σ ∈ {0, 0.5, 1}. Fixed dataset of 4 000 transitions per run; a share ρ ∈ {0.5, 0.1} of episodes take Risky. Tabular Q (= linear on one-hot), uniform replay, batch 32, γ = 0.99, hard target every 1 000 updates, 60 000 updates, Q averaged over the last 25 %. Optimisers: SGD+L2 (lr 0.5) and Adam+L2 (lr 3e-3) with λ ∈ {1e-3, 1e-2, 3e-2}; AdamW (lr 3e-3) with wd ∈ {0.03, 0.1, 0.3}. 216 cells × 8 seeds = 1 728 learners. Prediction: the fixed point of the optimiser-specific biased Bellman operator, computed from each dataset's empirical p, ȳ, σ per (s, a) (`predict_Q`), no fitted constants.

- **K1 (coupled-L2 law).** Over the SGD+L2 and Adam+L2 cells, learned Q(s₀, ·) vs predicted: Pearson r ≥ 0.95 and median relative error ≤ 5 %.
- **K2 (AdamW noise law).** Over the AdamW cells, the bias of Q(s₀, Risky) against its true value, measured vs predicted: Pearson r ≥ 0.90; and in σ = 0 cells below the cap the relative bias is ≤ 2 %.
- **K3 (the policy follows the prior).** In cells where the predicted margin Q(s₀,R) − Q(s₀,S) exceeds 0.02 in absolute value, the majority-of-seeds greedy choice at s₀ has the predicted sign in ≥ 85 %. (True values always favour Risky, so every predicted-Safe cell is a weight-decay-induced policy error.)
- **K4 (reported, shared parameters).** One-hidden-layer ReLU MLP (64 units) on the D = 3, ρ = 0.5, μ_R = 1.1 fork, σ ∈ {0, 0.5, 1, 2}: under AdamW, Q(s₀,R) − Q(s₀,S) should fall with σ; under SGD+L2 it should not depend on σ.

SUPPORTED if K1, K2 and K3. INCONCLUSIVE if two of three. KILLED otherwise. K4 reported.

**Smoke-test changes.** None. The 24-learner smoke run (`--smoke`, 20 000 updates) matched predictions within 1 % in 10 of 12 printed cells; the rare, deep, noisy coupled-L2 cell was 10 % off at 20 000 updates, so the pilot keeps the planned 60 000.

## Layout

| folder | contents |
|---|---|
| `code/` | `r25_weight_decay.py`; `code/lib/io_utils.py` |
| `results/` | `runs.csv`, `summary.csv`, `mlp_runs.csv`, `verdict.txt`, `details.txt` |
| `logs/` | `pilot.log`, `mlp.log` |
| `notes/` | `pilot_notes.md` |
| `paper/` | `paper_rlc.md` draft |

## Run

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python code/r25_weight_decay.py --smoke
.venv/bin/python code/r25_weight_decay.py            # tabular pilot
.venv/bin/python code/r25_weight_decay.py --mlp      # K4
.venv/bin/python code/r25_weight_decay.py --summarize
```

## Follow-up 1: does the AdamW prior return, by the predicted amount, as features become sparse? (pre-registered 7 Dec 2026, before running)

K4 found no AdamW noise prior in a dense learned-torso MLP. The per-parameter law says why the effect should fade with sharing: a shared parameter is sampled more often (higher p), and its gradient noise is diluted by deterministic pairs. This follow-up tests that quantitatively.

**Design.** The pilot's fork (D = 3, μ_R = 1.1). Each (state, action) pair gets a random binary code with k ∈ {1, 2, 4, 8, 16} active units out of 32, scaled by 1/√k. Q = Φw is linear and fully representable (8 used pairs, 32 features), so any bias comes from the optimiser alone. Grid: σ ∈ {0, 1}, ρ ∈ {0.5, 0.1}, wd ∈ {0.1, 0.3}, 6 seeds: 240 runs. AdamW (lr 3e-3, batch 32, target every 1 000), 60 000 updates, weights averaged over the last 25 %.

**Prediction, with no Adam dynamics.** The mean-field AdamW equilibrium E[g_j]/√E[g_j²] = −wd·w_j for every parameter, solved deterministically from per-pair target statistics (frequency, mean, variance) within an outer loop of target refreshes. Reference: the same with wd = 0. Outcome: bias of Q(s₀, Risky) = reference − learned.

**Design probe (not counted).** One seed, ρ = 0.1, wd = 0.3, σ = 1:

| k | predicted | measured |
|---|---|---|
| 1 | +0.307 | +0.310 |
| 4 | +0.196 | +0.200 |
| 16 | +0.060 | +0.090 |

The mean-field law under-predicts at high k, plausibly from Adam's E[m/√v] ≠ E[m]/√E[v].

- **K9.** Pearson(measured bias, predicted bias) ≥ 0.9 over the 240 runs, with regression slope in [0.7, 1.3].
- **K10.** The noise-induced bias (mean bias at σ = 1 minus at σ = 0) falls with k: median over the four (ρ, wd) cells of Spearman(k, noise-induced bias) ≤ −0.8.

SUPPORTED if both. INCONCLUSIVE if one. KILLED if neither. Script: `code/followup_sparse.py`.

## Follow-up 2: does the AdamW prior appear in a learned network with a per-state embedding table? (pre-registered 7 Dec 2026 14:34, before running)

Follow-up 1 showed the prior shrinks predictably as fixed features are shared. The open case is a learned network whose input is a per-state embedding table, as in embedding- or token-based agents. The table's rows are private to a state and sampled at that state's frequency, so the hypothesis is that AdamW's per-parameter equilibrium acts on them and a rare, noisy state's value is shrunk more than in K4's dense MLP.

Note on the arms: K4's first layer on one-hot input is already algebraically a 64-wide per-state embedding, plus a shared constant row. The embedding arms differ by having a low-dimensional private row, then a shared linear layer, and no constant row.

**Design.** K4's fork and settings: D = 3, μ_R = 1.1, batch 32, γ = 0.99, hard target every 1 000, Adam(W) lr 1e-3, 40 000 updates, Q(s₀, ·) averaged over the last 25 %. All parameters are decayed. Arms:
- **dense:** K4's network, [one-hot(s), 1] → 64 ReLU → 2 outputs.
- **emb8 / emb16:** a learned table E[s] ∈ ℝᵉ (e = 8, 16; N(0,1) init) → Linear(e, 64) → ReLU → 2 outputs.
- **tab:** the pilot's closed-form `predict_Q` on the same datasets.

Grid: σ ∈ {0, 1}, ρ ∈ {0.5, 0.1}, wd ∈ {0, 0.1, 0.3}, seeds 0–7. That is 3 arms × 96 = 288 learners. Within a group (arm, σ, ρ, seed), the dataset, the initialisation and the minibatch sequence are shared across wd. The datasets are also shared across arms. The outcome is therefore paired: bias = Q_R(wd = 0) − Q_R(wd), for Q_R = Q(s₀, Risky). Noise-induced bias (NIB) = mean bias at σ = 1 minus at σ = 0, per (arm, ρ, wd). Also reported: greedy flips (Q_R < Q_S) per arm and wd.

**Design probe (not counted; seed 999, ρ = 0.1).** Paired bias at σ = 1, against the tabular law:

| arm | wd = 0.1 | wd = 0.3 |
|---|---|---|
| dense | +0.010 | +0.027 |
| emb8 | +0.007 | +0.022 |
| emb16 | +0.002 | +0.024 |
| tabular law | +0.094 | +0.245 |

All σ = 0 biases were ≤ 0.002. So at this precision K4's "absent" prior looks attenuated about 10×, not absent, and the embedding arms do not look larger. The probe also tried a tangent-space mean-field prediction: the follow-up-1 equilibrium applied to the network linearised at its wd = 0 solution. It was unreliable (it gave −0.11 to +0.14 at σ = 0), so it is dropped and not a test. K12's band is centred on the probe's ratio of about 0.1, with a factor of 3 either side.

- **K11 (the hypothesis).** In ≥ 6 of the 8 (e, ρ, wd) cells (e ∈ {8, 16}, ρ ∈ {0.5, 0.1}, wd ∈ {0.1, 0.3}), the embedding arm's NIB is > 0 and exceeds the dense arm's NIB by ≥ 0.02.
- **K12 (the tabular law's shape survives, attenuated).** In each of the three network arms, across the 4 (ρ, wd) cells, Pearson(network NIB, tabular NIB) ≥ 0.9, and the through-origin ratio Σ net·tab / Σ tab² lies in [0.03, 0.3].

SUPPORTED if both pass. INCONCLUSIVE if one passes. KILLED if neither. The probe makes K11 unlikely to pass; it is kept because it is the stated hypothesis. Script: `code/followup_embed.py` (`--part 0/1/2`, then `--summarize`). Outputs: `results/embed.csv`, `results/embed_verdict.txt`, `logs/embed_part*.log`.

## Follow-up 3: can the ≈ 0.1 attenuation in learned networks be predicted? (pre-registered 7 Dec 2026 16:05, before running)

Follow-up 2 found the noise-induced bias (NIB) in learned networks has the tabular law's shape at 0.10–0.12× its size. That factor was measured, not derived. This follow-up proposes a law for it and tests the law on network configurations not used before.

**The law ("L1 law").** At AdamW's mean-field equilibrium each parameter satisfies θ_j = −r_j / wd, with r_j = E[g_j]/√E[g_j²]. Contract this with the Jacobian J_ij = ∂Q_i/∂θ_j:

  Σ_j J_ij r_j(b) = −wd·(Jθ)_i  for every data pair i,

where b_i is pair i's mean TD error. For a ReLU network with biases, Jθ = (L+1)·Q − b_out (Euler's theorem, L hidden layers). In the fork only one pair n has target noise: the last Risky state. Suppose the other pairs fit their targets (b ≈ 0). Then every parameter that n touches gets its gradient noise from n alone, so r_j = sign(J_nj)·r_tab(b_n). Pair n's equation becomes the pilot's tabular law with an effective decay

  wd_eff = α·wd,  α = (Jθ)_n / (Q_n·‖J_n‖₁) ≈ (L+1)/‖J_n‖₁.

The bias reaches Q(s₀, Risky) discounted by γ^D. For one-hot features α = 1, which recovers the tabular law. Intuitively, Adam moves each parameter by about the same step, so a value that depends on many parameters (large ‖J_n‖₁) needs only a small error to balance the decay. α is a property of the trained network and has no fitted constant.

**Pre-registered predictor.** α is measured on the *noise-free* network: σ = 0, with the same config, seed and wd, using its last-quarter mean parameters. The predicted bias of a σ = 1 run is γ^D·`adamw_bias`(Q_n, σ_n, f_n, α·wd). Here Q_n comes from the σ = 1, wd = 0 network, and σ_n and f_n are the noisy pair's empirical target std and frequency. The predicted NIB of a (config, wd) cell is the seed mean, since the prediction at σ = 0 is 0.

**Design probe (disclosed, not counted; seed 999, σ ∈ {0, 1}, wd ∈ {0, 0.3}, ρ = 0.1, D = 3 unless stated; `logs/atten_probe.log`, `results/atten_probe.csv`).**
- Measured attenuation (NIB / tabular NIB):

  | config | measured | α, σ = 0 net | α, wd = 0 net |
  |---|---|---|---|
  | H = 32 | 0.107 | 0.102 | 0.133 |
  | H = 64 (base) | 0.073 | 0.075 | 0.112 |
  | H = 128 | 0.040 | 0.057 | 0.105 |
  | 2 hidden layers, H = 64 | 0.040 | 0.055 | 0.129 |
  | lr 3e-4 | 0.095 | 0.072 | 0.070 |
  | lr 3e-3 | 0.127 | 0.094 | 0.379 |
  | 20 k updates | 0.061 | 0.075 | 0.089 |
  | ρ = 0.5 | 0.079 | 0.071 | 0.117 |

- Across the 8 probe configs, α from the σ = 0, wd > 0 network predicts the NIB with Pearson 0.88 and through-origin ratio 1.06. Its Spearman with the measured attenuation is 0.77.
- Width is the main lever: attenuation goes 0.107 → 0.073 → 0.040 as H goes 32 → 128. The learning rate shows a residual effect that the law does not capture: lr 3e-3 measured 0.127 against α = 0.094.
- Alternatives that were tried and dropped:
  - The full 8-equation version of (*), solved by least squares on the frozen wd = 0 Jacobian, had no consistent solution: residuals 0.5–15, and nonzero predictions at σ = 0.
  - α taken from the wd = 0 network was too noisy. Noise-trained ReLU nets can nearly switch off the noisy state's units (lr 3e-3: α = 0.38).
  - α from the σ = 1 wd network itself gave Pearson 0.83 and ratio 0.86. It was not chosen because it reads the network whose bias is being predicted.
- So the probe informed both the choice of the noise-free wd network as the source of α and the thresholds below.

**Design (main run).** K4's fork and training (μ_R = 1.1, batch 32, γ = 0.99, hard target every 1 000, AdamW, all parameters decayed, Q(s₀, ·) averaged over the last 25 %). There are 8 configs, and no (H, L, lr, D, ρ) combination among them was run in the probe or in follow-up 2:

| config | H | L | lr | D | ρ |
|---|---|---|---|---|---|
| H16 | 16 | 1 | 1e-3 | 3 | 0.1 |
| H256 | 256 | 1 | 1e-3 | 3 | 0.1 |
| H32_L2 | 32 | 2 | 1e-3 | 3 | 0.1 |
| H128_lr5e-4 | 128 | 1 | 5e-4 | 3 | 0.1 |
| H64_lr2e-3_rho0.3 | 64 | 1 | 2e-3 | 3 | 0.3 |
| H64_D1 | 64 | 1 | 1e-3 | 1 | 0.1 |
| H32_D5_rho0.2 | 32 | 1 | 1e-3 | 5 | 0.2 |
| H128_L2_rho0.5 | 128 | 2 | 1e-3 | 3 | 0.5 |

All configs use 40 000 updates. The grid is σ ∈ {0, 1} × wd ∈ {0, 0.1, 0.3} × fresh seeds 100–105, giving 8 × 36 = 288 learners. The measurement is paired as in follow-up 2: dataset, initialisation and minibatches are shared across wd, bias = Q_R(wd = 0) − Q_R(wd), and NIB = mean bias at σ = 1 minus at σ = 0, per (config, wd).

- **K13 (the law predicts the size).** Over the 16 (config, wd > 0) cells: Pearson(predicted NIB, measured NIB) ≥ 0.9, and the through-origin ratio Σ meas·pred / Σ pred² lies in [0.6, 1.5].
- **K14 (the law orders the attenuation).** Over the 8 configs: Spearman(mean predicted α, measured attenuation) ≥ 0.7. Measured attenuation is the through-origin ratio of measured NIB to the tabular law's NIB over the config's two wd cells.

SUPPORTED if both pass. INCONCLUSIVE if one passes. KILLED if neither. Also reported, not tested:
- a constant-factor baseline (0.102 × tabular, follow-up 2's dense ratio), which K13 alone cannot distinguish from the law;
- the same-network α variant;
- greedy flips.

K14 is the test that separates the law from a constant factor. Script: `code/followup_atten.py` (`--part 0/1/2`, then `--summarize`). Outputs: `results/atten.csv`, `results/atten_verdict.txt`, `logs/atten_part*.log`.

**Execution note (added during the run, 7 Dec 2026 16:37; the design is unchanged).** The machine's load average rose to about 350 from other jobs. Part 1 (H128_L2_rho0.5, then H128_lr5e-4) had reached 10 000 of 40 000 updates of its first config after 742 s, so it was stopped and restarted as two processes, one config each (`--part 1 --only <config>`, outputs `results/atten_part1_<config>.csv`). The seeds and code paths are the same, so the results are identical to an unsplit run. Wall-clock time overran the planned ~45 min because of this load.
