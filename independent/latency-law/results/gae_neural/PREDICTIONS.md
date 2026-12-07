# Neural GAE: predictions written before the main grid

Written after one 8-run smoke test (`results/gae_neural/smoke/`, used only for timing) and before
`main` and `strong` were run. The analysis script (`code/analyse_gae_neural.py`) applies these tests
as written.

Grid: D ∈ {32, 64, 128}, λ ∈ {0, 0.5, 0.8, 0.9, 0.95, 0.99, 1}, segment T ∈ {16, 64, episode cap},
8 seeds, two critic budgets: `main` (CleanRL-like, 4 epochs × 4 minibatches, lr 2.5e-4) and
`strong` (16 epochs × 4 minibatches, lr 1e-3). λ ∈ {0.8 … 1} is the brief's grid; λ ∈ {0, 0.5}
are added to give the fit a range of D(1 − λ) wider than 0–26.

- **G1 (no cap).** For T = cap, the median t_V is linear in D(1 − λ) with R² ≥ 0.9. The law counts
  critic *fits*; a neural critic that does not fit its targets in one iteration multiplies the
  slope. Predicted slope ≥ 1 (the exact critic of R19 gave 1.25), larger for `main` than `strong`.
  The intercept is the neural fit delay and is reported, not predicted.
- **G2 (λ = 1, no cap).** t_V does not grow with D: slope of log t_V on log D below 0.3.
- **G3 (segments).** With T = 16, λ = 1 grows with D (log–log slope in [0.7, 1.3]). The joint fit
  t = a·D(1 − λ) + b_T·D·[T finite] + c gives T_eff = a/b_T, larger for T = 64 than for T = 16.
- **G4 (policy).** The policy arrival follows the value arrival: Spearman(t_pi, t_V) ≥ 0.8 across
  cells in which both arrive.

## Amendment, written after the first `main` grid and before the reruns

The first `main` grid (kept as `results/gae_neural/main_v1/`, with λ = 0) showed that the success
measure t_pi has a floor of 15–25 iterations set by the actor's step size, and that with γ = 1 the
corridor steps carry no advantage, so t_pi also measures drift of the corridor policy. A fifth
measure was added post hoc: t_choice, the first iteration with π(A | s0) ≥ 0.75, i.e. the decision
itself has moved. G4 is reported for both t_pi and t_choice; t_choice is a post-hoc measure.
λ = 0 was dropped from the reruns (censored at D ≥ 64 with the `main` critic, and the costliest
cells). The reruns use the same seeds; on CPU with one thread the value measurements reproduce.
