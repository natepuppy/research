# R26: The difficulty clock of group-normalised policy gradient

**Companion study: [R33 — fixation and drift](R33-fixation-drift/README.md).** The [transformer](R33-fixation-drift/code/lib/tiny_lm.py) tests rare-mode survival under shared parameters. Its calibration test was inconclusive. Use the same model to test optimizer effects on solve time; the current R26 clock results are simulations.

**Question.** RLVR trains on prompts of very different difficulty, and two families of advantage disagree about what to do with them. GRPO divides each group's centred rewards by the group std; Dr. GRPO (Liu et al. 2025) removes the division as a bias. 2601.23135 (Ge et al.) argues the division is an adaptive step that speeds convergence; 2607.00152 (Bay & Yearick) writes the expected per-prompt gradient for finite G, E[g] = E[√(k(G−k))]/G, and its large-G expansion, which "loses accuracy near p ∈ {0, 1}"; 2609.40115 finds empirically that hard prompts are starved by all-wrong groups, not by scale. None of them gives the quantity a curriculum needs: **how many updates a prompt of initial pass rate p₀ takes to be solved, as a function of G and the normaliser.**

For a prompt with success probability p = σ(θ) and k ~ Bin(G, p) correct samples, the update is θ += η·k(G−k)/G² (Dr. GRPO) or θ += η·√(k(G−k))/G (GRPO). Integrating the expected drift gives a clock with no free constant:

- **Dr. GRPO:** dθ/dt = η p(1−p)(1 − 1/G), so T ≈ 1/(η p₀). The difficulty exponent is −1, and G does not matter.
- **GRPO, easy prompts** (p₀ ≫ 1/(4G)): dθ/dt ≈ η√(p(1−p)), so T ≈ 2/(η√p₀). The exponent is −½, and G does not matter.
- **GRPO, hard prompts** (p₀ ≪ 1/(4G)): almost every useful group has exactly one success, and that success carries advantage √(G−1). So dθ/dt ≈ η√G·p, and T ≈ 1/(η√G·p₀). **The exponent returns to −1**, and the speed-up over Dr. GRPO is √G, not 1/√p₀.

So the std normaliser buys a 1/√p₀ clock only on prompts with p₀ above about 1/(4G). Below that point, everything it buys is a factor √G. The crossover moves with group size. Practical readings are a difficulty-filter threshold of p₀ ≈ 1/(4G), and a statement of what larger groups are worth on hard prompts (√G fewer updates, √G more samples).

**Status.** Laptop pilot run 7 Dec 2026. **SUPPORTED**:
- K1: 70/70 cells within [0.8, 1.25] (range 0.989–1.022, median 1.004, Spearman 1.000).
- K2: 60/60 local exponents within 0.15.
- K3: the G-slope at p₀ = 3·10⁻⁴ is −0.538 for GRPO (predicted −0.533) and −0.098 for Dr. GRPO (−0.093).

The clock also holds at η = 0.5 (median 1.028) and in the 8-answer softmax (0.987–1.012). On hard prompts the GRPO/Dr. GRPO speed-up is 2.32, 2.99, 4.06, 5.66, 7.77 for G = 4…64, against √G. The asymptotic −½ exponent is visible only at large G (−0.62 at G = 64), because the window between 1/(4G) and p = ½ is short; the paper states the ratio, not the −½. See `notes/pilot_notes.md` and `results/posthoc.txt`.

**Follow-up 1 (sharing dose-response): INCONCLUSIVE.**
- K12 passed: the clock degrades monotonically with sharing (in-band fraction 0.92, 0.61, 0.33, 0.08 at λ = 0, 0.1, 0.3, 1).
- K11 failed: the clock already breaks at λ = 0.1, where hard prompts are solved 1.3–2× early and the G = 64 speed-up is 4.1 rather than 8.
- Reported: under Adam the GRPO/Dr. GRPO speed-up is about 1 at every G, so Adam removes the √G effect. The clip does not bind at this step size.

The clock is a private-parameter, SGD law. See the notes for the revised odds (15–20 %).

**Follow-up 2 (the Adam clock): SUPPORTED on fresh seeds, new G, new lr and new β₂.**
- Iterating Adam's recursion on the expected binomial moments predicts solve times with no fitted constant: 96.7 % of cells within [0.8, 1.25].
- Under Adam the GRPO/Dr. GRPO speed-up is 0.97–1.00 at every G, and both methods follow T ∝ 1/√(G·p₀).
- The optimiser decides what the std division does.
**Follow-up 3 (a mean-field clock for shared parameters): SUPPORTED on fresh seeds, for SGD and Adam.**
- Integrating the expected dynamics of all prompts jointly, with no fitted constant, predicts:
  - median solve times (93.3 % of cells within [0.8, 1.25]);
  - each configuration's solved fraction (to within 0.021);
  - which individual prompts starve (93.6 % agreement).
- Under full sharing, the √G ratio collapses to about 2 because the shared vector is driven by mid-difficulty prompts.

Prior work: Shao et al. 2024 (GRPO); Liu et al. 2025 (Dr. GRPO, 2503.20783); Yu et al. 2025 (DAPO dynamic sampling); Ge et al. 2026 (2601.23135); Bay & Yearick 2026 (2607.00152, finite-G gradient); 2609.40115 (difficulty labels and starvation); Mei et al. 2020 (softmax PG rates). Lab: R33 (fixation of rare modes vs G, a different question: fate, not time); R13 (mismatch coefficient and PG speed).

## Pre-registered kill test (written before the pilot ran)

Design. Independent prompts with a Bernoulli-logit policy, p₀ ∈ {3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3}, G ∈ {4, 8, 16, 32, 64}, normaliser ∈ {GRPO (population std; zero advantage when the group is uniform), Dr. GRPO}, η ∈ {0.05 (main), 0.5 (reported, jump regime)}, 200 prompts per cell, up to 120 000 updates. T = first update with p ≥ ½. Prediction: T_pred = ∫ dθ / (η·E_k[drift]) from logit(p₀) to 0, with the exact binomial expectation (`predict_T`), no fitted constants.

- **K1 (the clock).** At η = 0.05, the median T over prompts divided by T_pred lies in [0.8, 1.25] in ≥ 85 % of cells, and Spearman(median T, T_pred) ≥ 0.95.
- **K2 (the exponents).** For every (normaliser, G), the measured local log–log slope of median T on p₀ between adjacent grid points is within 0.15 of the predicted slope in ≥ 80 % of the pairs. This covers the −1 → −½ crossover for GRPO and the flat −1 for Dr. GRPO.
- **K3 (what G buys on hard prompts).** At p₀ = 3e-4, the slope of log median T on log G is within 0.1 of the prediction for both normalisers, and is ≤ −0.3 for GRPO.

SUPPORTED if K1 and K2. INCONCLUSIVE if exactly one. KILLED if neither. K3 reported with the verdict. Also reported: η = 0.5 (the mean-field clock should break when one success moves θ by O(1)), and **K4**, an 8-answer softmax with one correct answer, where the same clock holds with η·M/(M−1).

**Smoke-test changes.** The first smoke run showed measured/predicted = 2.00 in every cell. The cause was that `predict_T` applied the softmax factor M/(M−1) to the single-logit model. That was fixed. After the fix, all eight smoke cells were within 2.5 %. Also, before the pilot and after printing the ODE table, K2 changed from "slopes over hard/easy windows" to "local slopes between adjacent p₀". The easy window p₀ ≥ 1/G contains at most one grid point for G ≤ 32.

## Layout

| folder | contents |
|---|---|
| `code/` | `r26_clock.py`; `code/lib/io_utils.py` |
| `results/` | `runs.csv`, `softmax_runs.csv`, `verdict.txt`, `details.txt` |
| `logs/` | `pilot.log` |
| `notes/` | `pilot_notes.md` |
| `paper/` | `paper_rlc.md` draft |

## Run

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python code/r26_clock.py --ode        # predicted clock table
.venv/bin/python code/r26_clock.py --smoke
.venv/bin/python code/r26_clock.py              # pilot
.venv/bin/python code/r26_clock.py --softmax    # K4
.venv/bin/python code/r26_clock.py --summarize
```

## Follow-up 1: how much parameter sharing does the clock survive? (pre-registered 7 Dec 2026, before running)

The pilot's prompts were independent. In an LLM they share parameters.

**Probe (seed 999, not counted), with fully shared random features:** logit_x = c_x + θ·f(x), 512 prompts, 64 shared dimensions, G = 16. The clock failed badly:
- hard prompts solved about 25× faster than their own clock, carried along by the random projection of the shared update;
- a third of prompts never solved;
- the hard-prompt GRPO/Dr. GRPO speed-up was about 2, not √16 = 4;
- only easy prompts followed the clock (ratio 1.0).

The follow-up therefore asks how much sharing the clock tolerates.

**Design.** logit_x = c_x + θ_x + θ_s·f(x). A share λ of each prompt's own expected drift is routed through the shared vector θ_s (step λ·η·M) and the rest through its private θ_x (step (1 − λ)·η·M). So the prompt's own drift is unchanged, and the clock predicts with η_eff = η((1 − λ) + λ‖f_x‖²), η = 0.05. Settings:
- 512 prompts, p₀ log-uniform in [3·10⁻⁴, 0.3], 64 prompts per update;
- G ∈ {4, 16, 64}; λ ∈ {0, 0.1, 0.3, 1}; GRPO and Dr. GRPO; 3 seeds (100–102);
- solve times binned by p₀ (6 log bins).

Script: `code/followup_shared.py`.

- **K11.** Under SGD at λ = 0 and λ = 0.1, for every G: ≥ 80 % of (bin, normaliser) cells have median T/T_pred in [0.8, 1.25], and the hardest-bin speed-up T_Dr/T_GRPO is within 25 % of √G.
- **K12.** The clock degrades monotonically with sharing. The mean fraction of cells within [0.8, 1.25] is non-increasing in λ and below 0.5 at λ = 1. The λ = 1 part is informed by the probe, which is stated here.

SUPPORTED if both, INCONCLUSIVE if one, KILLED if neither. Reported, not tested: the largest λ at which the clock holds; Adam (λ ∈ {0, 1}); the PPO clip (ε = 0.2, 4 epochs; λ ∈ {0, 1}). **The LLM check from the pilot notes still needs a GPU and PyTorch, which this machine does not have; it was not attempted.**

## Follow-up 2: the Adam clock (pre-registered 7 Dec 2026, before running)

Follow-up 1 found that Adam on private parameters removes the √G effect: the GRPO/Dr. GRPO speed-up was 0.90–1.00. That leaves Adam, the optimiser actually used, without a clock. This follow-up states one and tests it.

**Law (no fitted constant).** A sampled prompt's scalar parameter takes one Adam step on g = Δ/B. Iterate Adam's recursion on the *expected* moments, m ← β₁m + (1−β₁)E[Δ] and v ← β₂v + (1−β₂)E[Δ²], with bias correction and E over k ~ Bin(G, σ(θ)), from logit(p₀) until θ ≥ 0. Then T_pred = steps × M/B.
- **Corollary.** On hard prompts almost every informative group has k = 1, so E[Δ]/√E[Δ²] ≈ √(Gp) for *both* normalisers. Dividing by the group std then does nothing, and T ∝ 1/√(G·p₀): the exponent in p₀ becomes −½ rather than −1, and *both* methods gain √G from the group size.
- **Reported only:** the quasi-static form dθ/dt = lr·(B/M)·E[Δ]/√E[Δ²].

**Disclosure.** I derived the law after seeing follow-up 1's Adam runs (seeds 100–102, G ∈ {4, 16, 64}, lr = 10⁻², β₂ = 0.999).
- On those runs the recursion gives median T/T_pred of 1.01–1.15 per bin.
- The quasi-static form gives 0.60–0.96, because v lags as p rises.

Those runs are therefore not evidence. The test uses fresh seeds (200–202), two new group sizes (G = 8, 32), a new step size (lr = 3·10⁻²) and a new β₂ (0.99).

**Design.** λ = 0 (private parameters), M = 512, B = 64, p₀ log-uniform in [3·10⁻⁴, 0.3], 6 bins, GRPO and Dr. GRPO, 3 seeds per configuration. The configurations (G, lr, β₂) are:
- G ∈ {4, 8, 32, 64} at lr ∈ {10⁻², 3·10⁻²}, β₂ = 0.999;
- G ∈ {8, 32} at lr = 10⁻², β₂ = 0.99.

Script: `code/followup_adam.py`.

**Kill tests.**
- **K13.** At least 80 % of (configuration, normaliser, bin) cells have median T/T_pred in [0.8, 1.25].
- **K14.** (a) The hardest-bin Dr. GRPO/GRPO speed-up is in [0.8, 1.25] in every configuration. (b) At lr = 10⁻², β₂ = 0.999, the hardest-bin log-log slope of median T in G is within 0.1 of the predicted slope, for both normalisers.

SUPPORTED if both pass, INCONCLUSIVE if one, KILLED if neither.

## Follow-up 3: a mean-field clock for shared parameters (pre-registered 7 Dec 2026, before running)

Follow-ups 1 and 2 leave shared parameters without a law. The single-prompt clocks fail there because hard prompts are carried along by the shared vector, and about a third are never solved.

**Law (no fitted constant).** Replace every stochastic quantity in the follow-up-1 model by its expectation over prompt and answer sampling, and integrate the deterministic dynamics of all M prompts jointly.
- **SGD:** θ_x += η_p E[Δ_x]/M and θ_s += η_s (1/M) Σ_y E[Δ_y] f(y).
- **Adam:**
  - private parameters follow follow-up 2's expected-moment recursion, with sampled steps = t·B/M;
  - the shared parameters follow Adam's recursion on E[g], with E[g²] = E[g]² + Var[g] from batch sampling.
- **Prediction:** T_x is the first check (every 50 updates) at which c_x + θ_x + θ_s·f(x) ≥ 0. A prompt is predicted unsolved if this never happens by T_MAX.

**Disclosed probe.** Seed 999, G = 16, λ ∈ {0.3, 1}, SGD and Adam (`logs/mf_probe_*.log`).
- Per-bin median T/T_pred was 0.86–1.04.
- Solved fractions matched to within 0.01–0.04 per configuration.
- The hardest-bin GRPO/Dr. GRPO speed-up was poorly predicted under SGD (2.0 measured against 2.8–3.4 predicted). It is therefore reported, not tested.

The probe informed the choice of tests. I set the per-prompt agreement threshold below without having computed that statistic on the probe.

**Design.** Fresh seeds 300–302, M = 512, both normalisers.
- Optimisers: SGD and Adam (lr = 10⁻²).
- (G, λ) ∈ {(4, 0.1), (4, 1), (64, 0.1), (64, 1), (16, 0.3)}.

Script: `code/followup_meanfield.py`.

**Kill tests.**
- **K15.** At least 80 % of (configuration, normaliser, bin) cells have median T/T_pred in [0.8, 1.25], counting prompts solved in both the simulation and the prediction; a cell where fewer than half are solved counts as a miss.
- **K16.** At least 80 % of configurations have |solved fraction − predicted| ≤ 0.05, and the per-prompt solved/unsolved status agrees in at least 80 % of prompts.

SUPPORTED if both pass, INCONCLUSIVE if one, KILLED if neither.
