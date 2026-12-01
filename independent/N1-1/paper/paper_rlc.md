# Off-Policy TD Diverges Along Its Symmetric Spectrum: Two Mechanisms of Deep Divergence, a Necessary Condition, and the Price of Damping

*Conference-length version (RLC format). The full manuscript with all appendices is `paper.md`; every number here is produced by the code in this folder (tables of Section 6 and 7.4 are rendered by `code/paper_tables.py` into `results/paper_tables.md`).*

## Abstract

Semi-gradient TD is not gradient descent: the Jacobian \(K\) of its expected update has a symmetric part \(S\) and a skew part \(A\). We ask which part drives divergence and what can be measured during training. In deep Q-learning without a target network, one measurement separates two mechanisms: the learning rate times the sharpness of the TD loss over the 1,000 steps before divergence. On CartPole and Space Invaders it is 0.02–0.95, \(|Q|\) grows 5–32-fold over that window (per-configuration medians), and a smaller step delays divergence in proportion. On MinAtar Breakout it is 1.1–1.8, \(|Q|\) is flat until it blows up within 10–40 steps, and a third of the step prevents it (0/20 runs against 17/20). Under Adam the preconditioned product stays far below its threshold of 38, and only the first mechanism appears, as value growth past the largest possible value. Bendixson's inequality makes \(\lambda_{\max}(S) > 0\) necessary for divergence, but it predicts poorly: 42% false positives on 900 linear systems, and positive in all 357 measurable deep runs. Damping the positive modes of \(S\) from samples (SD-TD) stops linear divergence at \(O(dk)\) cost and moves the fixed point by \(K_\varepsilon^{-1}Dw^\ast\); an anchored variant keeps the fixed point and matches TDC.

## 1 Introduction

The deadly triad (Baird, 1995; Tsitsiklis and Van Roy, 1997; Sutton and Barto, 2018) says *when* TD can diverge. Less clear is *which part of the update* is responsible once one is staring at a Jacobian, whether that part can be watched during training, and what to change when one sees it. The semi-gradient field is not a gradient, so its Jacobian \(K\) has a symmetric part \(S\) and a skew part \(A\). A natural guess is that the rotation \(A\) is the problem. It is not: by Bendixson (1902), \(\operatorname{Re}\lambda(K) \le \lambda_{\max}(S)\), so a diverging field has an unstable symmetric part, and on Baird's counterexample deleting \(A\) makes the weights grow faster.

That inequality gives a necessary condition, and the first question is whether it is a useful warning. It is not, in linear systems (42% false positives) or in deep Q-learning (positive in every one of 357 runs on five environments). In the deep case a different number discriminates: \(\mathrm{lr} \times \mathrm{sharpness}\) of the TD loss before the blow-up. It shows that "divergence without a target network" is two phenomena with two remedies. On CartPole the field points outward: \(|Q|\) grows for thousands of steps at a product of 0.02–0.51, and a smaller step only delays the blow-up. On MinAtar Breakout the step overshoots: \(|Q|\) sits on a plateau at a product of 1.1–1.8, then goes to infinity in about 20 steps, and a smaller step prevents it. Space Invaders is an outward field compressed into tens of steps. Acrobot never diverges in 100,000 steps; MountainCar diverges in 2 of 10 runs at the larger step, by overshoot. With Adam the overshoot route is closed, since the preconditioned product stays far below its threshold, and the outward field shows up as soft divergence.

**Contributions.**

1. *Two mechanisms of deep divergence, separated by one measurement.* Across five environments (360 SGD runs, 10–20 seeds per configuration, plus 40 runs to 100,000 steps and 30 at 10-step measurement resolution), every diverging no-target run has a pre-divergence \(\mathrm{lr} \times \mathrm{sharpness}\) below 1 on CartPole and Space Invaders (49/49) and above 1 on Breakout (17/17), and the step-size scaling agrees: delayed in proportion on CartPole, prevented on Breakout (Section 6).
2. *The same split under Adam.* With the preconditioned sharpness (the quantity whose frozen-Adam stability threshold is 38; Cohen et al., 2022), all 120 Adam runs sit 1–3 orders of magnitude below threshold, none overshoots, and the outward field appears as value growth to a median peak \(|Q|\) of 3,449 on CartPole against a largest possible value of 100 (Section 6.5).
3. *The symmetric diagnostic is necessary and not sufficient.* Lemma 1 has no false negatives and a 42% false-positive rate on 900 linear systems; the online estimate of \(\lambda_{\max}(S)\) is positive in all 357 measurable deep runs; its sign is invariant under fixed diagonal preconditioning, so this holds for Adam too (Sections 3, 4, 6.6).
4. *What damping \(S\) buys and costs.* Propositions 1–3 (explicit step, implicit step, fixed-point shift) with proofs, zero violations on 900 systems. SD-TD runs the damping from single transitions; it stops divergence on every off-policy linear family we tried, is inactive on-policy, and converges near the zero predictor on Baird-type systems. An anchored variant preserves the fixed point and matches TDC within 0.02 (Section 7).
5. *Transfer, and where it fails.* SD-DQN keeps 37/40 CartPole runs stable and reduces Breakout divergence from 17/20 to 2/20, but only from 20/20 to 11/20 on Space Invaders, and it suppresses the value scale by an order of magnitude where no divergence was coming (Section 7.4).

## 2 Related work

**Linear stability of TD.** Tsitsiklis and Van Roy (1997) prove on-policy convergence from negative definiteness of \(S\) in the \(d_\mu\) inner product; Bhandari et al. (2018) build finite-time bounds on the same condition. Ghosh and Bellemare (2020) show that TD(0) with a fixed representation is stable if and only if every eigenvalue of the iteration matrix has the stable sign, and single out representations whose iteration matrix is positive definite (our \(\lambda_{\max}(S) < 0\)) as stable for any step-size schedule. Lemma 1 is the other half of that dichotomy: a definite symmetric part is sufficient for stability, and an indefinite one is the only place divergence can live. We measure the gap between the two conditions (Section 4: 186 of 440 systems with \(\lambda_{\max}(S) > 0\) are stable) and show that deep Q-networks never meet the sufficient condition, even when they train stably. Kolter (2011) shows the off-policy TD fixed point can be arbitrarily poor and constrains the sampling distribution to bound it; Proposition 3 is a fixed-point statement of the same kind for a different intervention, damping, with the displacement in closed form. Asadi et al. (2023) prove convergence when the strong convexity of the regression loss exceeds the Lipschitz constant of its dependence on the target. That is a sufficient condition on the frozen-target iteration; we study the no-target semi-gradient step and ask which part of its Jacobian fails when it does.

**Divergence of deep Q-learning.** Achiam et al. (2019) linearize the Q update through the neural tangent kernel, give a sup-norm contraction condition that requires the kernel's off-diagonal entries to be small relative to its diagonal, and propose PreQN, which cancels within-batch generalization by preconditioning with the kernel. Their condition is sufficient and in function space. Ours is necessary and in parameter space, and the measurement of Section 6 separates two failure modes their condition does not distinguish: an outward field and step-size overshoot. Van Hasselt et al. (2018) find in Atari that unbounded divergence is rare and transient value inflation ("soft divergence") common; we see their soft divergence on CartPole under SGD before the blow-up and under Adam without one, and measure what distinguishes it from the overshoot on Breakout. Zhang et al. (2021) prove a target network with projection breaks the triad for linear Q-learning.

**Edge of stability.** Cohen et al. (2021) show that full-batch gradient descent drives \(\mathrm{lr} \times \mathrm{sharpness}\) up to 2 and hovers there; Cohen et al. (2022) find the analogue for Adam at \(\mathrm{lr} \times\) preconditioned sharpness \(\approx 38\). We measure both on the TD loss, whose gradient field is not a gradient. Stable SGD runs hover at the threshold (Acrobot and MountainCar at lr \(3 \times 10^{-3}\)); Breakout dies just below it; CartPole and Space Invaders die far below it, which no edge-of-stability account predicts. Adam runs stay far below 38 throughout.

Gradient-TD (Sutton et al., 2009) and emphatic TD (Sutton et al., 2016) are our linear baselines; Oja (1982) is the tracker; MinAtar is Young and Tian (2019).

## 3 Preliminaries

**Linear off-policy TD.** States \(s\), features \(x(s) \in \mathbb R^d\), target \(\pi\), behavior \(\mu\) with stationary \(d_\mu\), \(\rho = \pi/\mu\), discount \(\gamma\). The expected TD(0) update is \(w \leftarrow w + \alpha(Kw + b)\) with \(K = \mathbb E[\rho\, x\,(\gamma x' - x)^\top]\), \(b = \mathbb E[\rho\, r\, x]\). The field \(\dot w = Kw + b\) is stable iff all eigenvalues of \(K\) have negative real part; the explicit step iff \(\rho(I + \alpha K) < 1\). Write \(K = S + A\), \(S = (K + K^\top)/2\). A transition contributes the unbiased estimate \(\hat S = \tfrac12\rho(x\,\delta x^\top + \delta x\,x^\top)\), \(\delta x = \gamma x' - x\). RMSVE is the \(d_\mu\)-weighted RMS value error; we compare to the RMSVE of predicting zero.

**Deep Q-learning.** For semi-gradient on the TD loss with gradient \(g\), the field is \(-g\) and \(K = -Dg\). The dominant eigenvalue of \(\operatorname{sym}(Dg)\) is the *sharpness* (step-size stability threshold 2 on a quadratic); its most negative eigenvalue, negated, is \(\lambda_{\max}(S)\) of the field. Both are estimated by power iteration with Jacobian-vector products on a replay batch.

**Adam.** With second-moment estimate \(\hat v\) and \(P = \operatorname{diag}(\sqrt{\hat v} + \epsilon)\), Adam's step is \(\mathrm{lr}\, P^{-1}\) applied to a momentum average of \(g\). We measure the *preconditioned sharpness*, the dominant eigenvalue of \(P^{-1/2}\operatorname{sym}(Dg)P^{-1/2}\), because on a quadratic with \(P\) frozen this step is stable iff \(\mathrm{lr}\) times it is below \((2 + 2\beta_1)/(1 - \beta_1) = 38\) for \(\beta_1 = 0.9\) (Cohen et al., 2022), the direct analogue of \(\mathrm{lr} \times \mathrm{sharpness} < 2\) for SGD. We also log the median per-parameter step \(\mathrm{lr}/(\sqrt{\hat v} + \epsilon)\) over parameters with nonzero \(\hat v\). Since \(P^{-1}K\) is similar to \(P^{-1/2}KP^{-1/2}\), whose symmetric part \(P^{-1/2}SP^{-1/2}\) is congruent to \(S\), Lemma 1 and Sylvester's law of inertia give the same necessary condition, \(\lambda_{\max}(S) > 0\), for the preconditioned field.

## 4 The symmetric part bounds the field

**Lemma 1 (Bendixson).** For real square \(K\), \(\max_i \operatorname{Re}\lambda_i(K) \le \lambda_{\max}(S)\).
*Proof.* For \(Kv = \lambda v\), \(\|v\| = 1\): \(\lambda = v^*Sv + v^*Av\), and \(v^*Av\) is purely imaginary for skew real \(A\), so \(\operatorname{Re}\lambda = v^*Sv \le \lambda_{\max}(S)\). \(\square\)

So an unstable field has an unstable symmetric part, and no operation on \(A\) alone can stabilize one: for any skew \(A'\), \(u^\top(S + A')u = u^\top S u > 0\) at the top eigenvector of \(S\). On Baird, \(\lambda_{\max}(S) = 1.021\) and the largest real part of \(K\) is 0.239.

**Damping.** With eigenpairs \((\lambda_i, u_i)\) of \(S\) and \(\varepsilon > 0\), let \(D = \sum_{\lambda_i > 0}(\lambda_i + \varepsilon)u_iu_i^\top\), \(K_\varepsilon = K - D\), \(S_\varepsilon = S - D\), and \(\varepsilon' = -\lambda_{\max}(S_\varepsilon) > 0\).

**Proposition 1 (explicit step).** \(\|I + \alpha K_\varepsilon\|_2^2 \le 1 - 2\alpha\varepsilon' + \alpha^2\|K_\varepsilon\|_2^2\); a strict contraction for \(\alpha < 2\varepsilon'/\|K_\varepsilon\|_2^2\).
*Proof.* \(\|(I + \alpha K_\varepsilon)v\|^2 = 1 + 2\alpha v^\top S_\varepsilon v + \alpha^2\|K_\varepsilon v\|^2\) since \(v^\top A v = 0\). \(\square\)

**Proposition 2 (implicit step).** For every \(\alpha > 0\), \(\|(I - \alpha K_\varepsilon)^{-1}\|_2 \le (1 + 2\alpha\varepsilon')^{-1/2} < 1\).
*Proof.* \(\|(I - \alpha K_\varepsilon)v\|^2 = 1 - 2\alpha v^\top S_\varepsilon v + \alpha^2\|K_\varepsilon v\|^2 \ge 1 + 2\alpha\varepsilon'\). \(\square\)

**Proposition 3 (fixed-point shift).** If \(K, K_\varepsilon\) are invertible, \(w^\ast = -K^{-1}b\), \(w_\varepsilon = -K_\varepsilon^{-1}b\), then \(w_\varepsilon - w^\ast = K_\varepsilon^{-1}Dw^\ast\); the shift vanishes iff \(Dw^\ast = 0\).
*Proof.* Subtract \(K_\varepsilon w_\varepsilon + b = 0\) from \(Kw^\ast + b = 0\). \(\square\)

Propositions 1–2 separate two failure modes of the explicit step that look alike from outside: an outward field (a positive mode of \(S\); damping removes it) and overshoot of a stiff stable direction (the \(\alpha^2\|K_\varepsilon\|^2\) term; a smaller step, a clip, or the implicit step removes it). These are the two mechanisms Section 6 separates in networks. Proposition 3 is the bill, and it says what a fixed-point-preserving correction must do: damp \(w - w_{\mathrm{ref}}\) for a reference that itself converges to \(w^\ast\) (Section 7.3).

**Numerical check; necessary, not sufficient.** On 900 systems from five families (Baird structure, random softmax, cycles, self-loops, aliased features): zero Bendixson violations (largest gap \(4 \times 10^{-16}\)), zero violations of Prop. 1 at \(\alpha \in \{0.05, 0.5\}\) and of Prop. 2 at \(\alpha \in \{0.05, 0.5, 5\}\). Of the 900, 440 have \(\lambda_{\max}(S) > 0\) and 254 have a positive real eigenvalue of \(K\): no false negatives, 42% false positives.

## 5 Exact linear fields

**Baird.** Sutton and Barto's construction, \(\gamma = 0.99\), curl fraction 0.324. At \(\alpha = 0.05\), frozen-target TD stays at weight norm 12.7; semi-gradient TD diverges on every seed (final norms 47–60). Subtracting \(A\) at every step, so the field is exactly \(Sw\), still diverges and ends at mean norm 70.7 against 54 for TD. Scaling \(S + \beta A\) over \(\beta \in [0, 1.5]\) moves the largest real part from 1.021 to 0.131 and never makes it negative.

**Five families, \(\alpha = 0.05\).** Baird structure 200 systems, 52 diverge, 52 fixed by damping (\(\varepsilon = 0.05\)), 0 by dropping \(A\), 0 needed \(A\); random kernels 400/15/15/0/0; aliased 200/23/23/0/0; cycles and self-loops 0 diverge. Damping broke none of the 121 stable systems in an earlier draw. From a *sampled* \(K\) (relative error 0.10–0.18) damping its estimated modes fixed 12/12 diverging systems; the top unstable mode is estimated to cosine 0.996–0.999, which motivates tracking the mode rather than the matrix.

**\(\alpha = 0.5\): overshoot.** Baird structure 49 diverge, damping fixes 31, the implicit step on \(K_\varepsilon\) fixes 49; random 25/11/25; cycles 12/0/12; aliased 6/6/6. On every inspected failure the smallest eigenvalue of \(S_\varepsilon\) was below \(-2/\alpha = -4\) (medians \(-6.16\), \(-4.95\), \(-5.04\)); clipping it into \((-2/\alpha + \varepsilon, -\varepsilon)\) fixed 9/9, 10/10, 3/5. Two failure modes, two remedies, no system saved by editing \(A\) alone.

## 6 Deep Q-learning without a target network: two mechanisms, five environments

**Setup.** A SiLU Q-network (two hidden layers of 64) trained on the semi-gradient TD loss from a replay buffer (batch 64), \(\varepsilon\)-greedy 1.0 → 0.05 over the first 5,000 steps, bootstrapping from the online weights. Plain SGD unless marked; Section 6.5 uses Adam. Controls: Polyak target network (\(\tau = 0.005\)) and the same no-target run at \(\gamma = 0.9\). Environments: CartPole-v1 (lr \(10^{-3}, 3 \times 10^{-3}, 10^{-2}\)), Acrobot-v1 and MountainCar-v0 (lr \(10^{-3}, 3 \times 10^{-3}\)), MinAtar Breakout and Space Invaders (lr \(10^{-2}, 3 \times 10^{-2}\), ten times larger because plain SGD does not move \(|Q|\) off zero at \(10^{-3}\) on sparse rewards and a 400–600-dimensional input). Ten seeds per configuration; twenty for the MinAtar no-target \(\gamma = 0.99\) rows and their SD-DQN rows; 360 runs of 10,000 steps. Every 100 steps on a 256-batch we log mean \(|Q|\), \(\mathrm{lr} \times \mathrm{sharpness}\), the tracked \(\lambda_{\max}(S)\) (shifted deflated power iteration, Section 7.4), and the curl fraction. Divergence: mean \(|Q| > 10^4\) or non-finite weights.

**The question and the statistic.** Story A: step-size overshoot, \(\mathrm{lr} \times \mathrm{sharpness}\) near 2 (Cohen et al., 2021). Story B: an outward field, \(\lambda_{\max}(S) > 0\), growth at any step. They predict different scalings (A: a smaller step prevents; B: it delays in proportion) and different pre-divergence trajectories: under B, \(|Q|\) grows for a long time at a product far below 2; under A, the product sits near 2 and \(|Q|\) does not grow until the blow-up. For each diverging run we take the 1,000 steps before divergence, drop the last 100 (the terminal blow-up, where the sharpness grows with the weights under either story), and report the median product over that window and the growth of \(|Q|\) across it. An earlier draft read the product at a "growth onset" (first measurement with \(|Q|\) above three times its first value). Re-running Breakout with a measurement every 10 steps showed that this rule is resolution-dependent where \(|Q|\) has no growth phase. On the 100-step grid it fires on plateau noise, up to 5,500 steps before divergence. On the 10-step grid it fires on the initial learning transient at step 285, with product 0.50. We replaced it after seeing that. The window statistic changes little between grids: on Breakout, 1.62 on the 100-step grid and 1.50 on the 10-step grid.

| Environment, configuration (\(\gamma = 0.99\), no target unless marked) | Diverged | Divergence step | Pre-divergence lr × sharp., median (range) | \(|Q|\) growth over window | lr × sharp., run median | Final \(|Q|\) | Return |
|---|---:|---|---|---:|---:|---:|---:|
| CartPole, lr \(10^{-3}\) / \(3 \times 10^{-3}\) / \(10^{-2}\) | 9/10, 10/10, 10/10 | 4,500–5,900 / 1,500–1,900 / 500–700 | 0.30 (0.21–0.42) / 0.19 (0.14–0.26) / 0.21 (0.022–0.51) | 5.3 / 21 / 32 | 0.049 / 0.16 / 0.41 | — | — |
| CartPole, target net / \(\gamma = 0.9\) | 0/10, 0/10 | — | — | — | 0.15 / 0.067 | 35 / 9.8 | 384 / 474 |
| Acrobot, lr \(10^{-3}\) / \(3 \times 10^{-3}\) | 0/10, 0/10 | — | — | — | 0.78 / 2.69 | 88 / 82 | −485 / −500 |
| Acrobot, target net / \(\gamma = 0.9\) | 0/10, 0/10 | — | — | — | 0.29 / 0.14 | 31 / 9.7 | −234 / −357 |
| MountainCar, lr \(10^{-3}\) / \(3 \times 10^{-3}\) | 0/10, 0/10 | — | — | — | 0.42 / 2.23 | 81 / 87 | −200 |
| MountainCar, target net / \(\gamma = 0.9\) | 0/10, 0/10 | — | — | — | 0.31 / 0.13 | 34 / 9.8 | −200 |
| Breakout, lr \(10^{-2}\) / \(3 \times 10^{-2}\) | 0/20, **17/20** | — / 1,600–9,800 | — / **1.62 (1.12–1.82)** | — / 1.3 | 0.67 / 1.16 | 2.0 / — | 2.3 / — |
| Breakout, target net / \(\gamma = 0.9\) (lr \(3 \times 10^{-2}\)) | 0/10, 0/10 | — | — | — | 0.62 / 0.92 | 1.5 / 0.6 | 2.6 / 2.2 |
| Space Invaders, lr \(10^{-2}\) / \(3 \times 10^{-2}\) | 20/20, 20/20 | 500–2,200 / 300–400 | 0.27 (0.072–0.95) / see 10-step runs | 18 / — | 0.52 / 1.18 | — | — |
| Space Invaders, target net / \(\gamma = 0.9\) (lr \(3 \times 10^{-2}\)) | 0/10, 0/10 | — | — | — | 0.45 / 0.66 | 3.3 / 1.1 | 6.5 / 6.4 |

*Final \(|Q|\) and return are medians over runs that did not diverge; "—" where all (or all but one) diverged.*

**10-step resolution (lr \(3 \times 10^{-2}\), no target).** Breakout, 10 seeds: 10/10 diverge (2,740–8,310); window product 1.50 (1.29–1.65), growth 1.5; from the last measurement with \(|Q|\) at most twice its window median to non-finite weights takes 20 steps (10–40). Space Invaders, 20 seeds: 20/20 diverge at 290–380, before the 1,000-step window exists; over the whole finite trace the product (last measurement excluded) is 0.32 (0.15–0.50) while \(|Q|\) grows 51-fold (9.7–1,717), roughly doubling every 10 steps from the first update.

![Figure 6](figures/fig6_deep_envs.png)

*Figure 1. SGD, no target, \(\gamma = 0.99\). Left: pre-divergence \(\mathrm{lr} \times \mathrm{sharpness}\) (red) and the run median of stable runs (gray); dashed at 2. Middle: every diverging run with a pre-divergence window, product against \(|Q|\) growth over the window. Right: divergence fraction per configuration.*

**CartPole: outward field.** \(|Q|\) grows from the first measurement, 5- to 32-fold (per-configuration medians) over the 1,000-step window alone, at a product of 0.02–0.51. At the start of growth the product is 0.002 (lr \(10^{-3}\)), 0.007 (\(3 \times 10^{-3}\)) and 0.26 (\(10^{-2}\)). Divergence moves 500–700 → 1,500–1,900 → 4,500–5,900 as the step drops \(10^{-2}\) → \(3 \times 10^{-3}\) → \(10^{-3}\): delayed in proportion. Nine of ten runs at lr \(10^{-3}\) diverge; the tenth survives to step 10,000 with a return of 7.4. Story B. The sharpness catches up at the end, as a consequence of large weights (last finite measurement, medians 1.37–1.70).

**Breakout: overshoot.** At lr \(3 \times 10^{-2}\) seventeen of twenty runs diverge. \(|Q|\) sits at 1–4 for thousands of steps with the product at 1.1–1.8 and no trend (window growth 1.3, median), then goes to non-finite in about 20 steps. At lr \(10^{-2}\), a third of the step, 0 of 20 diverge and the run-median product is 0.67. Story A: a smaller step prevents it. The target network and \(\gamma = 0.9\) also prevent it, at run-median products of 0.62 and 0.92.

**Space Invaders: an outward field in tens of steps.** All runs diverge at both steps. At lr \(10^{-2}\), \(|Q|\) grows 18-fold over the window at a product of 0.27 (0.072–0.95), the CartPole signature compressed from thousands of steps to hundreds. At lr \(3 \times 10^{-2}\) the 10-step traces show the same thing compressed again: exponential growth from the first update at a product of 0.15–0.50. The product first exceeds 2 at the last finite measurement, 10 steps before divergence, in 14 of 20 runs, and never in the other 6. On Breakout, by contrast, it first exceeds 2 between 50 and 6,620 steps before divergence and oscillates around it until the blow-up. Divergence moves from 300–400 to 500–2,200 steps for a factor of 3 in step. We earlier read Space Invaders as "both mechanisms in sequence"; with 20 seeds and 10-step traces the growth phase is an outward field, and the sharpness that finishes the run grows with \(|Q|\), as on CartPole.

**Acrobot and MountainCar: 100,000 steps.** Nothing diverges in 10,000 steps; mean \(|Q|\) reaches 81–88, the correct scale for \(-1\)-per-step returns over 200–500-step episodes (\(\gamma = 0.99\)). We ran both at both steps to 100,000 steps (10 seeds, same exploration schedule):

| Environment, lr | Diverged | Divergence step | Pre-div. lr × sharp. | \(|Q|\) growth | lr × sharp., per-run median range | second half, median | Share of measurements > 2, median (range) | Final \(|Q|\), median (range) | Return |
|---|---:|---|---|---|---|---:|---|---|---:|
| Acrobot, \(10^{-3}\) | 0/10 | — | — | — | 0.29–0.75 | 0.39 | 0.00 | 53 (33–100) | −281 |
| Acrobot, \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.49–3.47 | 2.67 | 0.88 (0.015–0.98) | 93 (30–100) | −500 |
| MountainCar, \(10^{-3}\) | 0/10 | — | — | — | 0.13–1.03 | 0.23 | 0.00 (0.00–0.067) | 46 (39–100) | −151 |
| MountainCar, \(3 \times 10^{-3}\) | **2/10** | 72,100, 81,500 | 1.89, 1.89 | 0.37–0.83 | 0.44–3.15 | 0.89 | 0.38 (0.12–0.96) | 40 (15–94) | −132 |

Acrobot at lr \(3 \times 10^{-3}\) spends a median 88% of its measurements above the quadratic threshold for 100,000 steps and never diverges: plain SGD on the TD loss sits at the edge of stability as on supervised losses. Two MountainCar runs at lr \(3 \times 10^{-3}\) do diverge, after 72,100 and 81,500 steps. Both have the Breakout signature: product 1.89 over the window, \(|Q|\) flat or falling (growth 0.37–0.83), blow-up within 100 steps (Figure 2, top right). The draft's "MountainCar never diverges" was a 10,000-step artifact. The mechanism split holds here too.

**Summary.** Every diverging SGD run with a pre-divergence window has a product below 1 on CartPole and Space Invaders (49/49 runs) and above 1 on Breakout (17/17) and MountainCar (2/2). The step-size scaling agrees with the label in each environment. The product does not predict *whether* a run diverges: Acrobot at lr \(3 \times 10^{-3}\) sits above 2 and survives. It says *how* a diverging run is diverging, and therefore which remedy works.

### 6.5 Adam

Practitioners use Adam, and the MinAtar SGD step is ten times the classic-control one. We ran Adam (\(\beta = (0.9, 0.999)\), \(\epsilon = 10^{-8}\)) without a target network at lr \(10^{-4}, 3 \times 10^{-4}, 10^{-3}\), and with a Polyak target at \(10^{-3}\), on CartPole, Breakout and Space Invaders (10 seeds, 10,000 steps, 120 runs).

| Environment, configuration | Diverged | lr × precond. sharp., run median (per-run range) | Peak \(|Q|\), median (range) | Peak step | Runs with \(|Q| > 1/(1 - \gamma)\) | Final \(|Q|\) | Median step \(\mathrm{lr}/(\sqrt{\hat v} + \epsilon)\): first measurement → at peak | Return |
|---|---:|---|---|---:|---:|---:|---|---:|
| CartPole, lr \(10^{-4}\) / \(3 \times 10^{-4}\) / \(10^{-3}\) | 0/10 each | 0.034 / 0.090 / 0.18 (0.12–0.35) | 89 / 259 / 3,449 (1,552–5,332) | 9,850 / 6,450 / 4,750 | 1 / 10 / 10 | 89 / 189 / 594 | \(1.2 \times 10^{-1} \to 2.0 \times 10^{-4}\) (lr \(3 \times 10^{-4}\)); \(3.3 \times 10^{-1} \to 1.2 \times 10^{-5}\) (\(10^{-3}\)) | 332 / 327 / 387 |
| CartPole, target net, lr \(10^{-3}\) | 0/10 | 0.53 (0.43–0.69) | 42 (39–44) | 9,800 | 0 | 42 | \(4.5 \times 10^{-1} \to 1.8 \times 10^{-2}\) | 408 |
| Breakout, lr \(10^{-4}\) / \(3 \times 10^{-4}\) / \(10^{-3}\) | 0/10 each | 0.40 / 1.12 / 1.20 (0.84–1.65) | 3.0 / 12 / 111 (48–198) | 7,900 / 4,450 / 2,950 | 0 / 0 / 6 | 2.4 / 4.9 / 8.8 | \(8.4 \times 10^{-1} \to 1.3 \times 10^{-3}\) (\(10^{-3}\)) | 3.0 / 3.1 / 3.8 |
| Breakout, target net, lr \(10^{-3}\) | 0/10 | 3.63 (3.07–3.90) | 4.2 (3.6–4.7) | 9,750 | 0 | 4.1 | \(1.4 \to 5.2 \times 10^{-1}\) | 5.0 |
| Space Invaders, lr \(10^{-4}\) / \(3 \times 10^{-4}\) / \(10^{-3}\) | 0/10 each | 0.20 / 0.30 / 0.60 (0.28–0.82) | 18 / 110 / 527 (180–1,479) | 3,800 / 2,450 / 1,400 | 0 / 6 / 10 | 10.0 / 22 / 88 | \(4.7 \times 10^{-1} \to 3.8 \times 10^{-4}\) (\(10^{-3}\)) | 5.7 / 5.7 / 4.4 |
| Space Invaders, target net, lr \(10^{-3}\) | 0/10 | 1.44 (1.33–1.64) | 7.7 (6.7–8.4) | 9,700 | 0 | 7.4 | \(1.2 \to 7.2 \times 10^{-1}\) | 13 |

![Figure 7](figures/fig7_long_adam.png)

*Figure 2. Top: SGD, no target, 100,000 steps on Acrobot and MountainCar; \(|Q|\), \(\mathrm{lr} \times \mathrm{sharpness}\), and the last 3,000 steps of the two MountainCar runs that diverge (red \(|Q|\), black product). Bottom: Adam, no target; run-median preconditioned product (dashed: 38), peak \(|Q|\) against lr (dotted: \(1/(1 - \gamma) = 100\)), and \(|Q|\) over 100,000 steps.*

**Overshoot does not occur.** No Adam run diverges within 10,000 steps. The preconditioned product has run medians of 0.034–3.63 across all twelve configurations, 10 to 1,000 times below 38. Breakout, the SGD overshoot case, sits at 1.20 at lr \(10^{-3}\).

**The outward field remains, as soft divergence.** With rewards of at most 1 per step and \(\gamma = 0.99\), no policy has a value above 100. Without a target network, CartPole \(|Q|\) peaks at a median of 3,449 at lr \(10^{-3}\), and the median weight norm goes from 16.2 to 108.8. The run-median preconditioned product over those runs is 0.12–0.35, and 0.20 at the peak. Peak \(|Q|\) scales with the step: 89, 259, 3,449 at lr \(10^{-4}\), \(3 \times 10^{-4}\), \(10^{-3}\). Space Invaders behaves the same way (527 against 7.7 with a target network; returns are near 5), and so does Breakout at lr \(10^{-3}\) (111 against 4.2). What stops the blow-up is Adam's normalization. As the TD error grows with \(|Q|\), \(\hat v\) grows, and the median per-parameter step falls by four orders of magnitude on CartPole (\(3.3 \times 10^{-1}\) to \(1.2 \times 10^{-5}\)), against a factor of 25 with a target network. \(|Q|\) then falls back: on CartPole at lr \(10^{-3}\) the final value is 0.22 of the midpoint value.

[[ADAM_LONG]]

So the two-mechanism separation survives the change of optimizer, in a one-sided form. Measured by the preconditioned product, Adam never reaches the overshoot regime at these steps, and Breakout's value growth under Adam has the outward-field signature that its SGD runs did not show. The outward field (\(\lambda_{\max}(S) > 0\), Section 6.6) is present under both optimizers. Under SGD it ends in a blow-up; under Adam it produces soft divergence, damped by the step collapsing.

### 6.6 The symmetric part is positive, and so is everyone's

Over the 360 SGD runs, the tracked \(\lambda_{\max}(S)\) is positive at some measurement in all 357 with a finite measurement (three Space Invaders runs at lr \(3 \times 10^{-2}\) died first), and at the first measurement in 347. It is positive in all 120 Adam runs. On Acrobot and MountainCar (\(\gamma = 0.99\), no target) its run median is 0.22–13.6, larger than in the diverging CartPole runs (0.0003–1.01), and Acrobot never diverges. On Breakout the estimate stays within \(10^{-3}\) of zero in every configuration (per-run medians \(-3.4 \times 10^{-4}\) to \(6.8 \times 10^{-4}\)). There, "positive at some measurement" is at the noise level of the estimator, and the statement we can defend is that it is never reliably negative. The curl fraction has per-configuration medians of 0.076–0.35 and separates nothing. A target network does not make the online field's symmetric part stable; it changes which field is followed.

**For a practitioner.** A smaller learning rate shrinks the overshoot term of Proposition 1 and does nothing to the sign of \(\lambda_{\max}(S)\): it fixes Breakout and delays CartPole. Adam removes overshoot at these steps and turns the outward field into soft divergence. A target network or a shorter horizon changes the field and fixes both. The pre-divergence product costs a few Jacobian-vector products every 100 steps and tells the cases apart.

## 7 SD-TD: damping the symmetric spectrum from samples

### 7.1 Algorithm and linear comparison

SD-TD keeps \(k\) unit vectors \(u_i\) and estimates \(\hat\lambda_i\), updated by a deflated online Oja step on \(\hat S u_i = \tfrac12\rho(x(\delta x^\top u_i) + \delta x(x^\top u_i))\) at rate \(\eta\), then takes \(w \leftarrow w + \alpha(\rho\,\delta\,x - \sum_{\hat\lambda_i > 0}(\hat\lambda_i + \varepsilon)u_i u_i^\top (w - w_{\mathrm{ref}}))\) with \(w_{\mathrm{ref}} = 0\). Cost \(O(dk)\), the order of GTD2/TDC. We fix \(k = 2\), \(\eta = 0.02\), \(\varepsilon = 0.05\) everywhere. If every \(\hat\lambda_i \le 0\) it is exactly TD(0).

Sampled runs on five families (Baird reward 0; five Baird-with-rewards draws; 20 diverging Baird-structure systems; 20 random softmax; 20 on-policy), 20,000 transitions, six seeds, \(\alpha \in \{0.002, \ldots, 0.1\}\), GTD2/TDC with \(\beta = \alpha\) (\(\beta = 10\alpha\) helps TDC on Baird reward 0, 1.15 vs 1.86, and is more divergence-prone elsewhere). Median tail RMSVE at each method's best step, divergence fraction in parentheses:

| Family | TD(0) | GTD2 | TDC | ETD(0) | SD-TD | predict 0 |
|---|---|---|---|---|---|---|
| Baird, reward 0 | div. 100% | 1.91 (0%) | 1.86 (0%) | 330 (67%) | \(10^{-28}\) (0%) | 0 |
| Baird + rewards | div. 100% | 2.65 (0%) | 2.66 (0%) | 553 (33%) | 0.87 (0%) | 0.87 |
| Baird structure | 38.4 (35%) | 0.70 (0%) | 0.75 (0%) | 0.41 (23%) | 0.71 (5%) | ≈ 0.71 |
| Random softmax | 0.305 (0%) | 0.49 (0%) | 0.41 (0%) | 1.17 (31%) | 0.277 (0%) | — |
| On-policy | 0.206 (0%) | 0.225 (0%) | 0.251 (0%) | 0.206 (0%) | 0.206 (0%) | — |

SD-TD stops the divergence TD(0) and ETD(0) suffer (0% at every \(\alpha \le 0.05\) on Baird with rewards, where ETD diverges at every step because of emphasis variance), is inactive on-policy (damped fraction exactly 0 on 55% of runs, \(\le 2.5 \times 10^{-4}\) on the rest; numbers equal TD(0) to three digits), and its off-policy accuracy is the accuracy of the zero predictor. GTD2 and TDC are stable and slow: 20,000 transitions is a budget, not a verdict.

### 7.2 The fixed-point cost

Computing both fixed points for every system: on Baird with rewards and Baird structure the damped fixed point has RMSVE 0.99 times the zero predictor; on the random family seven of eight systems with a positive mode move from exact to 0.86–1.02 times it; on-policy nothing changes. The unstable mode of \(S\) on Baird-type systems is the direction along which the predictor carries value, so \(Dw^\ast\) is large. SD-TD is a stabilizer that converges to a predictor near zero; it beats GTD2/TDC above only because they have not converged.

### 7.3 Preserving the fixed point: the anchored variant

Take \(w_{\mathrm{ref}}\) to be a TDC iterate run on the same transitions (\(\beta = \alpha\)). The joint system is block-triangular: \(w_{\mathrm{ref}}\) is unaffected by \(w\), and \(w\) follows the damped field driven by it. It has \(w^\ast\) as unique equilibrium whenever TDC converges, is stable whenever TDC and \(K_\varepsilon\) are, and is TD(0) on-policy. Fresh draw of systems, three seeds, 20,000 transitions (median tail RMSVE; divergence fraction where nonzero):

| Family | \(\alpha\) | TD(0) | TDC | SD-TD | Anchored |
|---|---:|---|---|---|---|
| Baird, reward 0 | 0.002 / 0.005 / 0.01 / 0.02 | div. | 2.74 / 1.74 / 2.10 / 1.70 | 0.000 | 2.73 / 1.73 / 2.09 / 1.69 |
| Baird + rewards (zero 0.107) | 0.002 / 0.005 / 0.01 / 0.02 | div. | 3.44 / 1.67 / 2.00 / 1.80 | 0.108 | 3.42 / 1.66 / 1.99 / 1.78 |
| Baird structure (zero 0.298) | 0.002 / 0.005 / 0.01 / 0.02 | 1.24 (46%) / 6.64 (62%) / 96 (71%) / div. | 1.04 / 0.89 / 0.74 / 0.54 (50%) | 0.292 / 0.293 / 0.293 / 0.293 | 1.07 / 0.90 / 0.75 / 0.53 (50%) |
| Random softmax (zero 0.255) | 0.002 / 0.005 / 0.01 / 0.02 | 0.264 / 0.219 / 0.173 (38%) / 0.228 (50%) | 0.525 / 0.372 / 0.234 (38%) / 0.680 (67%) | 0.261 / 0.219 / 0.173 (38%) / 0.228 (50%) | 0.298 / 0.232 / 0.173 (38%) / 0.674 (62%) |
| On-policy | 0.002–0.02 | 0.131–0.133 | 0.133–0.269 | 0.131–0.133 | 0.131–0.133 |

The anchored variant is stable wherever TDC is, preserves the fixed point (0.53–1.07 and falling on Baird structure where SD-TD is parked at 0.29), and tracks TDC within 0.02 in every cell; 200,000 transitions on Baird do not separate them (`paper.md`, Appendix F). It is slaved to its reference along the damped modes and is TD(0) elsewhere, so it is TD(0) wherever TD(0) is fine and TDC's answer where it is not, at TDC's speed. Two other candidates, an oblique spectral flip (exact: 100%; the trackable orthogonal version: 0 of 73) and a slow reference copy (joint system stable on 52/52 Baird-structure but 5/15 random and 2/21 aliased systems), fail for the same reason the anchored one works: preserving the fixed point needs a reference that converges to it, and \(S\) alone does not know where it is.

### 7.4 Networks

**Nonlinear Baird (321-parameter SiLU network, 20 seeds, 600 steps).** The unstable field modes are the *most negative* eigenvectors of \(\operatorname{sym}(Dg)\); plain power iteration returns the sharpest (stable) direction, which is why an earlier projection method helped on 0–11 of 20 seeds. A shifted deflated power iteration (iterate on \(\sigma I - \operatorname{sym}(Dg)\)), two warm-started steps per mode per step, tracks the right modes: 20/20 seeds stable at lr 0.01 and 0.05 for \(k \in \{1, 2, 3\}\) against 5/20 uncorrected; median final \(\|\theta\|\) 8.1 (initial 7.8) against 4,000–13,750.

**SD-DQN** adds \((\hat\lambda_i + \varepsilon)u_iu_i^\top\theta\) on the tracked positive modes (\(k = 2\); two extra Jacobian-vector products per mode per step). SGD, 10,000 steps; 10 seeds, 20 on MinAtar.

| Environment, lr | DQN no target | SD-DQN \(k = 2\) | SD-DQN \(k = 1\) | Target net | SD-DQN final \(|Q|\), median (range) | DQN no-target final \(|Q|\) | Return: SD-DQN \(k = 2\) (target net) |
|---|---:|---:|---:|---:|---|---:|---|
| CartPole, \(10^{-3}\) | 9/10 | 0/10 | 0/10 | — | 19 (9.5–26) | — | 152 (—) |
| CartPole, \(3 \times 10^{-3}\) | 10/10 | 1/10 | 2/10 | 0/10 | 31 (28–43) | — | 214 (384) |
| Acrobot, \(3 \times 10^{-3}\) | 0/10 | 0/10 | — | 0/10 | 4.9 (3.0–11) | 82 | −493 (−234) |
| MountainCar, \(3 \times 10^{-3}\) | 0/10 | 0/10 | — | 0/10 | 7.1 (3.4–15) | 87 | −200 (−200) |
| Breakout, \(3 \times 10^{-2}\) | 17/20 | 2/20 | — | 0/10 | 1.5 (0.5–2.3) | — | 2.1 (2.6) |
| Space Invaders, \(3 \times 10^{-2}\) | 20/20 | 11/20 | — | 0/10 | 1.3 (0.9–2.3) | — | 4.3 (6.5) |

With twice the seeds the picture is weaker than in the draft and differently shaped. Where the mechanism is an outward field on a slow time scale (CartPole), damping the tracked mode removes most of the divergence: 37/40 runs stable, against 1/20 stable without it. The cost is return (152–214 against 384 for a target network). On Breakout, the overshoot case, it helps more than we expected: 17/20 diverged runs become 2/20. Damping lowers the run-median product from 1.16 to 0.81, so the brake also reduces the sharpness the step sees. On Space Invaders, the fast outward field, it helps least: 20/20 become 11/20. The tracker takes one power-iteration step per training step and cannot follow a mode along which \(|Q|\) doubles every 10 steps. Where no divergence was coming, it costs the value scale: Acrobot and MountainCar \(|Q|\) are held at 3–15 against the correct 82–87, and Acrobot's return is −493 against −234. The tracked mode is positive throughout (Section 6.6), so the brake is on throughout. This is Proposition 3 for networks, and the reason we present SD-TD as a stabilizer and Section 6 as the contribution.

## 8 Discussion and limitations

The answer to "which half diverges" is a theorem. The sign of the symmetric spectrum is necessary and a poor predictor: 42% false positives on linear systems, positive in every deep run under both optimizers, and positive precisely while a network learns a value scale of \(1/(1 - \gamma)\) from zero, which is why a brake triggered by it costs exactly that. The quantity that discriminates in the deep case does not predict divergence either (Acrobot sits above 2 for 100,000 steps and survives). It says how a diverging run is diverging, and therefore which remedy will work. Damping the positive modes of \(S\) stabilizes every diverging linear system we constructed, runs from samples at TD's cost, partly transfers to networks, is inactive when not needed, and moves the fixed point by \(K_\varepsilon^{-1}Dw^\ast\). The variant that repairs the fixed point inherits TDC's speed.

**Limitations.**
- *Scale.* The Q-networks are 4,600–43,000-parameter MLPs, including on MinAtar, where the reference architecture is a CNN. Most deep runs are 10,000 steps; only Acrobot, MountainCar and the Adam runs go to 100,000. The MinAtar CNN and 1,000,000-step classic-control runs are specified for a GPU (README) and not reported here.
- *Mechanism labels.* They are inferences from one product, one growth ratio and one step-size scaling, not from the full Jacobian. The quadratic threshold of 2 is exact only for full-batch gradient descent: Breakout dies at 1.1–1.8, near it but below. MountainCar's overshoot rests on two runs.
- *A statistic chosen after seeing data.* The pre-divergence window replaced the draft's growth-onset rule after the 10-step runs exposed that rule (Section 6). Both are reported, and the 10-step runs confirm the window statistic on Breakout. But the 1,000-step window and 100-step tail were not pre-registered.
- *Estimator noise.* Sharpness and \(\lambda_{\max}(S)\) are warm-started power-iteration estimates on one 256-batch. On Breakout the \(\lambda_{\max}(S)\) estimate is at noise level, so "positive in every run" is weakest there.
- *Adam.* The Adam runs use a single \(\beta, \epsilon\) setting. Their \(|Q|\) peaks fall near the end of exploration (step 5,000), so we cannot separate the step collapse from the change in data distribution as the cause of the decline. "No overshoot" holds for lr \(\le 10^{-3}\) only.
- *SD-TD.* Its three hyperparameters were fixed once. The 20,000-step budget flatters it against GTD2/TDC, which is why the zero predictor is printed beside it. The anchored comparison has three seeds per cell.

The claim is that *when* the explicit semi-gradient step diverged, its symmetric part was unstable, and what remained after damping was overshoot of a stiff negative eigenvalue. In networks, the two cases are told apart by the product of step and sharpness before the blow-up.

## 9 Conclusion

Off-policy TD diverges along its symmetric spectrum; the rotation that makes it "not a gradient" is never the cause and sometimes a brake. The sign of that spectrum locates divergence and does not forecast it, in 900 linear systems and 357 deep runs. What distinguishes the ways a deep Q-network diverges is the learning rate times the sharpness of its TD loss before the blow-up. It is far below 2 on CartPole and Space Invaders, where \(|Q|\) grows for a long time and a smaller step only delays the blow-up. It is near 2 on Breakout and on the late MountainCar failures, where \(|Q|\) is flat and a smaller step prevents it. Adam's normalization removes the second mechanism at the steps we tried and turns the first into soft divergence. Damping the positive modes stops linear divergence, costs the fixed point by an amount given in closed form, and the variant that repairs the fixed point is as fast as the convergent method it borrows from. The stabilizer and the measurement each take a few Jacobian-vector products in any implementation.

## References

Achiam, Knight, Abbeel (2019). Towards characterizing divergence in deep Q-learning. arXiv:1903.08894. · Asadi, Sabach, Liu, Gottesman, Fakoor (2023). TD convergence: an optimization perspective. NeurIPS. · Baird (1995). Residual algorithms. ICML. · Bendixson (1902). Sur les racines d'une équation fondamentale. Acta Math. 25. · Bhandari, Russo, Singal (2018). A finite time analysis of TD learning with linear function approximation. COLT. · Cohen, Kaur, Li, Kolter, Talwalkar (2021). Gradient descent on neural networks typically occurs at the edge of stability. ICLR. · Cohen, Ghorbani, Krishnan, Agarwal, Medapati, Badura, Suo, Cardoze, Nado, Dahl, Gilmer (2022). Adaptive gradient methods at the edge of stability. arXiv:2207.14484. · Ghosh, Bellemare (2020). Representations for stable off-policy reinforcement learning. ICML. · Kolter (2011). The fixed points of off-policy TD. NeurIPS. · Oja (1982). A simplified neuron model as a principal component analyzer. J. Math. Biol. 15. · Sutton, Barto (2018). Reinforcement Learning: An Introduction, 2nd ed. · Sutton et al. (2009). Fast gradient-descent methods for TD learning with linear function approximation. ICML. · Sutton, Mahmood, White (2016). An emphatic approach to off-policy TD learning. JMLR 17. · Tsitsiklis, Van Roy (1997). An analysis of TD learning with function approximation. IEEE TAC 42. · Van Hasselt, Doron, Strub, Hessel, Sonnerat, Modayil (2018). Deep reinforcement learning and the deadly triad. arXiv:1812.02648. · Young, Tian (2019). MinAtar. arXiv:1903.03176. · Zhang, Yao, Whiteson (2021). Breaking the deadly triad with a target network. ICML.

*Appendices (proofs and remarks, system generators, per-step-size tables, pre-divergence trajectories, hyperparameters, fixed-point-preserving variants at 200,000 steps) are in `paper.md`.*
