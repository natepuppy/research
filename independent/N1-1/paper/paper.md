# Off-Policy TD Diverges Along Its Symmetric Spectrum: A Necessary Condition, Two Mechanisms of Deep Divergence, and the Price of Damping

*Anonymous authors. Full manuscript. A conference-length version is in `paper_rlc.md`; the earlier condensed draft is `paper_short.md`.*

**Reproducibility.** Every number in this paper is produced by the code in `../code/`. `n1_td_curl.py`, `probes/push_further.py`, and `probes/push_again.py` produce the expected-update sweeps of Section 5 and Appendix G. `n1_extensions.py` produces the theory checks (`--part theory`), the sampled linear comparison against GTD2, TDC, and ETD (`--part linear`), the nonlinear Baird sweep (`--part nonlinear`), and the CartPole runs (`--part cartpole`); `n1_deep_envs.py` produces the Acrobot, MountainCar, and MinAtar runs; `n1_rlc_runs.py` produces the additional seeds, the 100,000-step runs, the 10-step-resolution runs and the Adam runs; `analyze_deep_envs.py` and `analyze_rlc_runs.py` produce the statistics of Section 6 and Figures 6–7, and `paper_tables.py` renders the Section 6 and 7.6 tables into `results/paper_tables.md`; `n1_gpu_runs.py` holds the runs left for a GPU (README); `n1_anchor.py` produces the anchored-variant comparison of Section 7.4; `make_figures.py` produces `figures/fig1–5`. All systems are small: linear value functions on at most eight states, a 321-parameter network on Baird's features, and 4,600–43,000-parameter Q-networks on classic control and MinAtar. Nothing here is Atari or MuJoCo.

---

## Abstract

Semi-gradient temporal-difference (TD) learning is not gradient descent: the Jacobian \(K\) of its expected update has a symmetric part \(S\) and a skew part \(A\). We ask which part drives divergence under the deadly triad, what can be measured during training, and what to change in the update. In deep Q-learning without a target network, one measurement separates two mechanisms: the learning rate times the sharpness of the TD loss over the 1,000 steps before divergence. On CartPole and Space Invaders it is 0.02–0.95, \(|Q|\) grows 5–32-fold over that window (per-configuration medians), and a smaller step delays divergence in proportion. On MinAtar Breakout it is 1.1–1.8, \(|Q|\) is flat until it blows up within 10–40 steps, and a third of the step prevents it (0/20 runs against 17/20). Two of ten MountainCar runs diverge at 100,000 steps with the Breakout signature; Acrobot sits above the threshold for 100,000 steps and survives. Under Adam the preconditioned product stays far below its threshold of 38, and only the first mechanism appears: as value growth past the largest possible value and, on CartPole at lr \(10^{-3}\), as divergence after 36,500–90,000 steps in 3 of 10 runs. Bendixson's inequality makes \(\lambda_{\max}(S) > 0\) necessary for divergence, and deleting \(A\) on Baird's counterexample makes the weights grow faster. But the sign predicts poorly: 42% false positives on 900 linear systems, and positive in all 357 measurable SGD runs and all 120 Adam runs. Three propositions say what damping the positive modes of \(S\) buys for the explicit and implicit step and what it costs: the fixed point moves by \(K_\varepsilon^{-1}Dw^\ast\). SD-TD runs the damping from single transitions at \(O(dk)\) cost. It stops the divergence of TD(0) and ETD(0) on every off-policy linear family we tried and is inactive on-policy, but on Baird-type systems its fixed point is near the zero predictor. An anchored variant keeps the fixed point and matches TDC within 0.02. In networks, SD-DQN keeps 37/40 CartPole runs stable and reduces Breakout divergence from 17/20 to 2/20, Space Invaders only from 20/20 to 11/20, and it suppresses the value scale where no divergence was coming.

---

## 1. Introduction

The deadly triad is standard: bootstrapping, off-policy sampling, and function approximation can make TD learning diverge even though the Bellman operator is a contraction (Baird, 1995; Tsitsiklis and Van Roy, 1997; Sutton and Barto, 2018, §11.2). The classical theory says *when* this can happen. What is less clear is *which part of the update* is responsible once one is staring at a Jacobian, whether that part can be watched during training, and what one should change in the update when one sees it.

The semi-gradient field \(f(w)\) is not the gradient of any objective, so its Jacobian \(K = \partial f/\partial w\) has a symmetric part \(S = (K + K^\top)/2\) and a skew part \(A = (K - K^\top)/2\). The squared Frobenius share of \(A\), \(\|A\|_F^2/\|K\|_F^2\), is a *curl fraction* between 0 and 1; a gradient field has curl fraction 0. A natural guess, and the one that motivated this project, is that the rotation is the problem: semi-gradient TD diverges because it is "not a gradient," so cancelling or shrinking \(A\) should be the correction, and the size of \(A\) should predict divergence. On Baird's counterexample the curl fraction is 0.324 and it separates the diverging run from a frozen-target run at the first checkpoint, before any weight has moved. The guess looks right.

It is wrong in a specific and useful way. Deleting \(A\) on Baird's problem makes the weights grow faster, not slower. Across five families of random off-policy linear systems, every system that diverged had an unstable symmetric part, and none needed its skew part to diverge. The reason is an inequality that is over a century old (Bendixson, 1902): the real part of every eigenvalue of \(K\) is bounded above by \(\lambda_{\max}(S)\). Rotation can only reduce the real part below the symmetric bound. On Baird it reduces it from 1.021 to 0.239, and the iteration diverges anyway.

That inequality reorganizes the question in two directions. One is diagnostic: \(\lambda_{\max}(S) > 0\) is a necessary condition, so is it a useful warning during training? It is not, in the linear case (42% false positives) or in deep Q-learning (positive in every one of 357 measurable runs on five environments, including the ones that never diverge). In the deep case a different number discriminates: \(\mathrm{lr} \times \mathrm{sharpness}\) of the TD loss before the blow-up. It shows that "divergence without a target network" is two phenomena with two remedies. On CartPole the field points outward: \(|Q|\) grows for thousands of steps at a product of 0.02–0.51, and a smaller step only delays the blow-up. On MinAtar Breakout the step overshoots: \(|Q|\) sits on a plateau at a product of 1.1–1.8, then goes to infinity in about 20 steps, and a smaller step prevents it. Space Invaders is an outward field compressed into tens of steps. Acrobot never diverges in 100,000 steps; MountainCar diverges in 2 of 10 runs at the larger step, by overshoot. With Adam the overshoot route is closed, since the preconditioned product stays far below its threshold, and the outward field shows up as soft divergence, which on CartPole still ends in divergence, later. The practitioner's rules of thumb ("lower the learning rate," "add a target network") treat these as one problem. The measurement says they are two.

The other direction is constructive: if divergence lives in \(S\), the correction is an operation on \(S\), damp its positive eigenmodes. We ask what that buys (Propositions 1–2), what it costs (Proposition 3), whether it can be run from single transitions at the cost of TD (SD-TD, Section 7), and whether the cost can be avoided. An anchored variant that damps toward a TDC reference preserves the fixed point and is stable wherever TDC is. Its error tracks TDC's to two decimals, so a fixed-point-preserving spectral correction exists and is no faster than the convergent method it borrows its reference from.

**Contributions.**

1. *Two mechanisms of deep divergence, separated by one measurement.* Across five environments, we ran 360 SGD runs with 10–20 seeds per configuration, plus 40 runs to 100,000 steps and 30 at 10-step measurement resolution. Every diverging no-target run has a pre-divergence \(\mathrm{lr} \times \mathrm{sharpness}\) below 1 on CartPole and Space Invaders (49/49) and above 1 on Breakout (17/17) and MountainCar (2/2). The step-size scaling agrees: divergence is delayed in proportion on CartPole and prevented on Breakout (Sections 6.3–6.5).
2. *The same split under Adam.* With the preconditioned sharpness (the quantity whose frozen-Adam stability threshold is 38; Cohen et al., 2022), all 120 Adam runs sit 1–3 orders of magnitude below threshold and none overshoots. The outward field appears as value growth, to a median peak \(|Q|\) of 3,449 on CartPole against a largest possible value of 100, and by 100,000 steps as divergence in 3 of 10 CartPole runs at lr \(10^{-3}\) (Section 6.6).
3. *The symmetric diagnostic is necessary and not sufficient, in linear and deep settings.* Lemma 1 has no false negatives and a 42% false-positive rate on 900 linear systems. The online estimate of \(\lambda_{\max}(S)\) is positive in all 357 measurable deep SGD runs, stable and unstable alike. Its sign is invariant under fixed diagonal preconditioning, so this holds for Adam too (Sections 4.3, 6.6, 6.7).
4. *A theorem-level answer to "which half diverges", and what damping \(S\) buys and costs.* Lemma 1 (Bendixson) and three propositions on the explicit step, the implicit step, and the fixed-point shift under damping, with proofs, verified on 900 systems with zero violations (Section 4). SD-TD tracks the top eigenmodes of \(S\) with an online Oja update from single transitions and damps them. Across 16,632 sampled runs on five linear families it stops the divergence of TD(0) and ETD(0), is inactive on-policy, and has the per-step cost of GTD2/TDC. On Baird-type systems its fixed point has RMSVE 0.99 times that of predicting zero (Section 7).
5. *The fixed-point-preserving variant exists and buys nothing.* Damping toward a TDC reference copy is stable wherever TDC is, preserves the fixed point, is inactive on-policy, and matches TDC's RMSVE within 0.02 at every step size on every family. Two other candidates (an oblique flip and a slow reference copy) fail from samples (Section 7.4).
6. *Transfer to networks, and where it fails.* The tracked damping stabilizes 20/20 seeds of a nonlinear Baird network and keeps 37/40 CartPole DQN runs stable without a target network. It reduces Breakout divergence from 17/20 to 2/20 but Space Invaders only from 20/20 to 11/20. Where no divergence was coming (Acrobot, MountainCar), it suppresses the value scale by an order of magnitude (Section 7.6).

---

## 2. Related work

**Linear stability of TD.** Baird (1995) gave the counterexample. Tsitsiklis and Van Roy (1997) proved on-policy convergence via the negative definiteness of the symmetric part of the TD Jacobian in the \(d_\mu\) inner product, and showed off-policy divergence is possible. Bhandari, Russo, and Singal (2018) give finite-time bounds that rest on the same condition. Ghosh and Bellemare (2020) show that TD(0) with a fixed representation is stable if and only if every eigenvalue of the iteration matrix has the stable sign. They single out representations whose iteration matrix is positive definite (in our sign convention, \(\lambda_{\max}(S) < 0\)) as stable for any step-size schedule. Lemma 1 is the other half of that dichotomy: a definite symmetric part is sufficient for stability, and an indefinite one is the only place divergence can live. We measure the gap between the two conditions (Section 4.3: 186 of 440 systems with \(\lambda_{\max}(S) > 0\) are stable), and show that deep Q-networks never meet the sufficient condition, even when they train stably. Kolter (2011) shows that the off-policy TD fixed point can be arbitrarily poor and constrains the sampling distribution to bound it. Proposition 3 is a fixed-point statement of the same kind for a different intervention, damping, with the displacement in closed form. Asadi et al. (2023) prove convergence when the strong convexity of the regression loss exceeds the Lipschitz constant of its dependence on the target. That is a sufficient condition on the frozen-target iteration; we study the no-target semi-gradient step and ask which part of its Jacobian fails when it does.

**Algorithms designed for the triad.** Gradient-TD methods (Sutton et al., 2009: GTD2 and TDC) replace the semi-gradient by the gradient of the projected Bellman error, whose Jacobian is symmetric and negative definite, at the cost of a second weight vector and a second step size. Emphatic TD (Sutton, Mahmood, and White, 2016) reweights updates with a followon trace so that the expected Jacobian is negative definite under the behavior distribution, at the cost of high-variance emphasis weights. These are our baselines. SD-TD differs in leaving the semi-gradient and its fixed-point structure alone except along the damped modes; the anchored variant of Section 7.4 borrows TDC's reference and inherits its speed. Zhang, Yao, and Whiteson (2021) prove that a target network with a projection step breaks the deadly triad for linear Q-learning.

**Divergence of deep Q-learning.** Achiam, Knight, and Abbeel (2019) linearize the Q update through the neural tangent kernel. They give a sup-norm contraction condition that requires the kernel's off-diagonal entries to be small relative to its diagonal, and propose PreQN, which cancels within-batch generalization by preconditioning with the kernel. Their condition is sufficient and in function space. Ours is necessary and in parameter space. The measurement of Section 6 separates two failure modes their condition does not distinguish: an outward field and step-size overshoot. Van Hasselt et al. (2018) find in Atari that unbounded divergence is rare and transient value inflation ("soft divergence") common. We see their soft divergence on CartPole under SGD before the blow-up and under Adam without one, and measure what distinguishes it from the overshoot on Breakout. Lyle et al. (2022, 2023) study capacity loss and plasticity in value-based deep RL, where growth of the value scale plays a role; our measurements of \(|Q|\) relative to \(1/(1-\gamma)\) are in the same spirit.

**Edge of stability.** Cohen et al. (2021) show that full-batch gradient descent drives \(\mathrm{lr} \times \mathrm{sharpness}\) up to 2 and hovers there. Cohen et al. (2022) find the analogue for Adam at \(\mathrm{lr} \times\) preconditioned sharpness \(\approx 38\). We measure both on the TD loss, whose gradient field is not a gradient. Stable SGD runs hover at the threshold (Acrobot and MountainCar at lr \(3 \times 10^{-3}\), for 100,000 steps). Breakout dies just below it. CartPole and Space Invaders die far below it, which no edge-of-stability account predicts. Adam runs stay far below 38 throughout.

**Online eigenvector tracking and benchmarks.** The Oja (1982) rule and its deflated variants are the standard way to track a few top eigenvectors of a streaming covariance; SD-TD applies them to an unbiased rank-two estimate of \(S\). MinAtar (Young and Tian, 2019) provides small Atari-like games on a \(10 \times 10 \times c\) grid. We use Breakout and Space Invaders as the two environments where plain-SGD DQN diverges fast enough to be studied in 10,000 steps.

**Bendixson's inequality** (Bendixson, 1902) is textbook numerical linear algebra. Its use to separate "which half of the Jacobian diverges" is, as far as we know, new in the TD literature.

---

## 3. Preliminaries

### 3.1 Linear off-policy TD

A linear system has states \(s \in \{1, \ldots, n\}\), features \(x(s) \in \mathbb R^d\), rewards \(r(s, a)\), a target policy \(\pi\), a behavior policy \(\mu\) with stationary distribution \(d_\mu\), transitions \(P(s' | s, a)\), and discount \(\gamma\). With \(\rho(s, a) = \pi(a|s)/\mu(a|s)\), the expected off-policy TD(0) update is \(w \leftarrow w + \alpha(Kw + b)\) with

\[
K = \mathbb E_{s \sim d_\mu,\, a \sim \mu,\, s' \sim P}\big[\rho\, x(s)\,(\gamma x(s') - x(s))^\top\big], \qquad
b = \mathbb E\big[\rho\, r(s,a)\, x(s)\big].
\]

The TD fixed point is \(w^\ast = -K^{-1} b\) when \(K\) is invertible; with full-rank features it is exact. The continuous-time field \(\dot w = Kw + b\) is stable iff every eigenvalue of \(K\) has negative real part. The explicit step is stable iff the spectral radius of \(I + \alpha K\) is below 1. On-policy (\(\mu = \pi\)), Tsitsiklis and Van Roy (1997) show \(S\) is negative definite and TD converges; off-policy, neither statement need hold.

### 3.2 Symmetric and skew parts

Write \(K = S + A\) with \(S = (K + K^\top)/2\) and \(A = (K - K^\top)/2\). For a transition \((x, \rho, x')\) with \(\delta x = \gamma x' - x\), the rank-one term \(\rho\, x\, \delta x^\top\) has symmetric part \(\tfrac12 \rho(x\,\delta x^\top + \delta x\, x^\top)\), which is what SD-TD estimates (Section 7). The curl fraction is \(\|A\|_F^2/\|K\|_F^2\).

### 3.3 Deep Q-learning and its two matrices

For a Q-network \(Q_\theta\) trained by semi-gradient on the TD loss \(\ell(\theta) = \tfrac12 \mathbb E[(r + \gamma \max_{a'} Q_{\bar\theta}(s', a') - Q_\theta(s, a))^2]\) with the bootstrap value treated as a constant, the update direction is \(-g(\theta)\) with \(g = \nabla_\theta \ell\) evaluated at \(\bar\theta = \theta\). The *field* is \(f = -g\) and its Jacobian is \(K = -Dg\). Two scalars of \(\operatorname{sym}(Dg)\) matter below. Its largest eigenvalue is the *sharpness* of the TD loss, the quantity whose product with the learning rate governs step-size stability of gradient descent (threshold 2 on a quadratic). Its most negative eigenvalue, negated, is \(\lambda_{\max}(S)\) of the field: the quantity Lemma 1 says must be positive for the field to point outward. Both are estimated by power iteration with Jacobian-vector products on a replay batch (Section 6.1).

### 3.4 Error metric

For linear systems we report the root-mean-square value error under the behavior distribution, \(\mathrm{RMSVE}(w) = \sqrt{\sum_s d_\mu(s)\,(x(s)^\top w - v_\pi(s))^2}\), and compare to the RMSVE of predicting zero everywhere, \(\sqrt{\sum_s d_\mu(s)\, v_\pi(s)^2}\), which is the natural reference for a method whose fixed point turns out to lie near zero.

---

## 4. The symmetric part bounds the field

### 4.1 Lemma

**Lemma 1 (Bendixson).** For any real square \(K\) with \(S = (K + K^\top)/2\),
\[
\max_i \operatorname{Re}\lambda_i(K) \;\le\; \lambda_{\max}(S).
\]

*Proof.* Let \(Kv = \lambda v\) with \(\|v\|_2 = 1\), \(v\) possibly complex. Then \(\lambda = v^* K v = v^* S v + v^* A v\). For skew-symmetric real \(A\), \((v^* A v)^* = v^* A^\top v = -v^* A v\), so \(v^* A v\) is purely imaginary, and \(\operatorname{Re}\lambda = v^* S v \le \lambda_{\max}(S)\) by the Rayleigh quotient bound for the Hermitian form of a real symmetric matrix. \(\square\)

The lemma says an unstable field has an unstable symmetric part, and the skew part can only reduce the real part below \(\lambda_{\max}(S)\). On Baird's problem \(\lambda_{\max}(S) = 1.021\) and the largest real part of \(K\) is \(0.239\): the rotation is slowing the instability by a factor of four and is not its source. Deleting \(A\) removes that slowing, which is why the weights grow faster without it (Section 5.1). The lemma also says there is no correction that acts on \(A\) alone and stabilizes an unstable field: if \(\lambda_{\max}(S) > 0\), then for any skew \(A'\), \(S + A'\) has a Rayleigh quotient \(u^\top(S + A')u = u^\top S u > 0\) at the top eigenvector \(u\) of \(S\), and the numerical range of \(S + A'\) contains a point with positive real part. (This does not by itself mean an eigenvalue has positive real part, which is exactly the gap between the diagnostic and divergence in Section 4.3.)

### 4.2 Damping and three propositions

**Definition (damped field).** Let \((\lambda_i, u_i)_{i=1}^d\) be the eigenpairs of \(S\) and \(\varepsilon > 0\). Define
\[
D = \sum_{i:\,\lambda_i > 0} (\lambda_i + \varepsilon)\, u_i u_i^\top, \qquad K_\varepsilon = K - D.
\]
Then \(S_\varepsilon := \operatorname{sym}(K_\varepsilon) = S - D\) has eigenvalues \(-\varepsilon\) in place of each positive \(\lambda_i\) and the nonpositive ones unchanged; the skew part is untouched. Write \(\varepsilon' = -\lambda_{\max}(S_\varepsilon) = \min(\varepsilon,\ -\max\{\lambda_i : \lambda_i \le 0\}) > 0\) for the realized margin.

**Proposition 1 (explicit step).** For every \(\alpha > 0\),
\[
\|I + \alpha K_\varepsilon\|_2^2 \;\le\; 1 - 2\alpha\varepsilon' + \alpha^2\|K_\varepsilon\|_2^2 .
\]
In particular the explicit damped step is a strict contraction in \(\|\cdot\|_2\) whenever \(\alpha < 2\varepsilon'/\|K_\varepsilon\|_2^2\).

*Proof.* For any unit \(v\), \(\|(I + \alpha K_\varepsilon)v\|^2 = 1 + 2\alpha\, v^\top K_\varepsilon v + \alpha^2\|K_\varepsilon v\|^2 = 1 + 2\alpha\, v^\top S_\varepsilon v + \alpha^2 \|K_\varepsilon v\|^2 \le 1 - 2\alpha\varepsilon' + \alpha^2\|K_\varepsilon\|_2^2\), using \(v^\top A v = 0\) and \(v^\top S_\varepsilon v \le -\varepsilon'\). Take the supremum over \(v\). \(\square\)

**Proposition 2 (implicit step).** For every \(\alpha > 0\), \(I - \alpha K_\varepsilon\) is invertible and
\[
\|(I - \alpha K_\varepsilon)^{-1}\|_2 \;\le\; (1 + 2\alpha\varepsilon')^{-1/2} < 1 .
\]

*Proof.* For unit \(v\), \(\|(I - \alpha K_\varepsilon)v\|^2 = 1 - 2\alpha\, v^\top S_\varepsilon v + \alpha^2\|K_\varepsilon v\|^2 \ge 1 + 2\alpha\varepsilon'\). So \(I - \alpha K_\varepsilon\) is bounded below and hence invertible, and its inverse has norm at most \((1 + 2\alpha\varepsilon')^{-1/2}\). \(\square\)

Both propositions are statements about \(S\) alone; the skew part enters only through \(\|K_\varepsilon\|_2\) in Proposition 1, which sets the step size at which the explicit step overshoots. The propositions are elementary. Their use is to say precisely what "damp the positive modes of \(S\)" buys, and to separate two failure modes of the explicit step, an outward field and overshoot of a stiff stable direction, that look the same from the outside. Section 5.3 exhibits both on exact matrices and Section 6 exhibits both in deep Q-learning.

**Proposition 3 (fixed-point shift).** Suppose \(K\) and \(K_\varepsilon\) are invertible, with \(w^\ast = -K^{-1} b\) and \(w_\varepsilon = -K_\varepsilon^{-1} b\). Then
\[
w_\varepsilon - w^\ast \;=\; K_\varepsilon^{-1} D\, w^\ast .
\]
In particular \(w_\varepsilon = w^\ast\) iff \(D w^\ast = 0\), i.e., iff \(w^\ast\) is orthogonal to every damped mode \(u_i\).

*Proof.* \(K_\varepsilon w_\varepsilon + b = 0\) and \(K w^\ast + b = 0\). Subtracting, \(K_\varepsilon(w_\varepsilon - w^\ast) = (K - K_\varepsilon) w^\ast = D w^\ast\). \(\square\)

Proposition 3 is the cost of the correction. Off-policy, the damped modes are not in general orthogonal to the fixed point, and Section 7.3 measures how far from it they are: on Baird-type systems the shift takes the exact fixed point almost to zero. On-policy \(D = 0\) and there is no shift, consistent with Tsitsiklis and Van Roy. The proposition also says what a fixed-point-preserving correction must do: damp \(w - w_{\mathrm{ref}}\) for some \(w_{\mathrm{ref}}\) that itself converges to \(w^\ast\), so that the damping term vanishes at the fixed point. Section 7.4 builds that variant and measures what it buys.

### 4.3 Numerical check, and the diagnostic is necessary but not sufficient

We checked Lemma 1 and Propositions 1–2 on 900 systems from the five families of Section 5.2 (150 Baird-structure, 300 random softmax, 150 cycle, 150 self-loop, 150 aliased): zero Bendixson violations (largest \(\operatorname{Re}\lambda(K) - \lambda_{\max}(S)\) over the 900 was \(4 \times 10^{-16}\)); zero violations of Proposition 1 at \(\alpha \in \{0.05, 0.5\}\); zero violations of Proposition 2 at \(\alpha \in \{0.05, 0.5, 5\}\) (`results/theory_checks.json`).

Of those 900 systems, 440 have \(\lambda_{\max}(S) > 0\) and 254 have an eigenvalue of \(K\) with positive real part. Lemma 1 guarantees the 254 are among the 440; the other 186 are stable fields whose symmetric part is nonetheless unstable. The sign of \(\lambda_{\max}(S)\) therefore has no false negatives and a 42% false-positive rate on this distribution. Among the 20 random-softmax systems of Section 7, eight have \(\lambda_{\max}(S) > 0\), five have a positive real eigenvalue of \(K\) (all below \(10^{-3}\)), and none diverges in 20,000 sampled steps at \(\alpha \le 0.005\). Section 6.7 repeats the exercise for deep Q-learning on five environments, with the same outcome: the tracked estimate is positive in every run that could be measured. A positive symmetric mode is where divergence lives when it happens. It is not a forecast that it will.

---

## 5. Exact linear fields: the curl marks divergence and does not cause it

### 5.1 Baird's counterexample

We use the construction of Sutton and Barto (2018, §11.2). Seven states; for upper state \(i \in \{0, \ldots, 5\}\) the feature vector has a 2 in coordinate \(i\) and a 1 in coordinate 7; the lower state has a 1 in coordinate 6 and a 2 in coordinate 7. The target policy always takes the solid action, which moves to the lower state; the behavior policy takes it with probability \(1/7\) and otherwise jumps uniformly to an upper state. Reward 0, \(\gamma = 0.99\), initial weights \((1, 1, 1, 1, 1, 1, 10, 1)\). The curl fraction of \(K\) is 0.324; a direct check of the Jacobian estimator in the code matches \(-2\) times the explicit Jacobian to \(10^{-16}\), so the curl number is not an artifact of stopping the gradient on the target.

With \(\alpha = 0.05\) and four seeds, frozen-target TD stays at weight norm 12.7 with curl fraction 0; semi-gradient TD diverges on every seed (final norms 47, 60, 59, 50). At step 0 the two conditions have identical TD error (7.629) and identical \(|Q|\) (4.286) and curl fractions 0 and 0.324, so curl "predicts" divergence with correlation 1 and the TD error cannot compete. That is a weak test, because the competing predictors have zero variance. The intervention is the real one. Subtracting \(A\) at every step, so the field is exactly \(Sw\), produces curl 0 and still diverges, ending at mean norm 70.7 against 54 for ordinary TD. Scaling the skew part in \(S + \beta A\) from \(\beta = 0\) to \(\beta = 1.5\) reduces the largest real part from 1.021 to 0.131 and never makes it negative. An adaptive rule that freezes the target the first time the curl exceeds 0.2 stays at norm 12.7, but it works because a frozen target is gradient descent on a quadratic, not because the curl was cancelled. Lemma 1 says this is the only thing \(A\) can do.

An on-policy deep network on an eight-state chain did not diverge under any of these conditions, including learning rates up to 0.5. That chain is representable by a table; it is a poor contrast and we do not use it as evidence.

### 5.2 Five families of linear systems

The same expected update defines \(K\) for any features, transitions, and pair of policies. We drew five families (Appendix B gives the exact generators):

- **Baird structure, random features.** Solid action to the last state, dashed uniform on the others, target always solid, behavior solid with probability \(1/n\), standard normal features, \(n \in \{4, \ldots, 7\}\), dimension \(n + 1\), \(\gamma = 0.99\).
- **Random kernels.** 3–7 states, dimension 2 to \(n + 1\), softmax transitions, target probability 0.95 on action 0, behavior 0.05, \(\gamma \in \{0.9, 0.99, 0.999\}\).
- **Cycles.** Target walks a directed cycle, behavior walks the other way, random features.
- **Self-loops.** Target jumps to one state, behavior stays put.
- **Aliased features.** Binary features of dimension about half the number of states, Baird or softmax backups.

Divergence of the expected explicit step means the spectral radius of \(I + \alpha K\) exceeds \(1 + 10^{-8}\).

| Family | Systems | Diverged at \(\alpha = 0.05\) | Fixed by damping (\(\varepsilon = 0.05\)) | Fixed by dropping \(A\) | Needed \(A\) to diverge |
|---|---:|---:|---:|---:|---:|
| Baird structure | 200 | 52 | 52 | 0 | 0 |
| Random kernels | 400 | 15 | 15 | 0 | 0 |
| Aliased features | 200 | 23 | 23 | 0 | 0 |
| Cycles | 200 | 0 | — | — | 0 |
| Self-loops | 200 | 0 | — | — | 0 |

"Needed \(A\) to diverge" counts systems where \(I + \alpha K\) is unstable but \(I + \alpha S\) is not. Damping did not destabilize anything that was stable: on an earlier draw of 150 Baird-structure systems, 29 diverged, damping fixed all 29 and broke 0 of the 121 stable ones.

The same holds for a *sampled* matrix. For 12 diverging Baird-structure systems we estimated \(K\) from importance-sampled TD updates (2,500 samples per standard-basis column; relative Frobenius error 0.10–0.18) and damped the eigenmodes of the estimate. All 12 explicit updates became stable at \(\alpha = 0.05\). The estimate of \(K\) is rough; the estimate of its top unstable mode is not (cosine with the true mode 0.996–0.999). This is the observation that motivates tracking the mode online rather than estimating the matrix.

### 5.3 A large step overshoots a stiff eigenvalue

At \(\alpha = 0.5\) damping alone is not enough, and Proposition 1 says why: the explicit step is only guaranteed below \(2\varepsilon'/\|K_\varepsilon\|_2^2\).

| Family | Diverged at \(\alpha = 0.5\) | Fixed by damping | Still diverges with \(A\) removed | Fixed by implicit step on \(K_\varepsilon\) |
|---|---:|---:|---:|---:|
| Baird structure | 49 | 31 | 18 | 49 |
| Random kernels | 25 | 11 | 14 | 25 |
| Cycles | 12 | 0 | 12 | 12 |
| Aliased features | 6 | 6 | 0 | 6 |

Wherever damping already worked, the largest stable scale on the skew part was 1: the rotation did not have to be reduced. Wherever damping failed, deleting \(A\) left the explicit step unstable. On every failure we inspected, the smallest eigenvalue of \(S_\varepsilon\) was below \(-2/\alpha = -4\): median \(-6.16\) on cycles (4 of 5 failures), \(-4.95\) on Baird structure (9 of 9), \(-5.04\) on random kernels (10 of 10). An explicit step of 0.5 on an eigenvalue of \(-5\) lands at \(1 + 0.5 \times (-5) = -1.5\), outside the unit interval: overshoot along a stiff *stable* direction after the unstable ones are gone. Clipping those eigenvalues into \((-2/\alpha + \varepsilon, -\varepsilon)\) and taking an explicit step fixed 9/9 Baird and 10/10 random failures and 3/5 cycle failures. The implicit step, as Proposition 2 promises for every \(\alpha\), fixed every diverging system in the table, and at \(\alpha = 0.05\) it left the damped systems stable.

So the explicit update fails in two symmetric ways. A positive eigenvalue of \(S\) makes the continuous-time field point outward, and damping removes it. A large negative eigenvalue makes the explicit step overshoot, and a smaller step, a clip on that eigenvalue, or an implicit step removes that. Neither sweep produced a system saved by editing \(A\) and not \(S\). Section 6 finds the same two failure modes, in different environments, in deep Q-learning.

---

## 6. Deep Q-learning without a target network: two mechanisms, five environments

The exact-matrix picture has two failure modes with two different remedies. In deep Q-learning they cannot be told apart by watching \(|Q|\) blow up, and the usual remedies (a smaller learning rate, a target network) are applied to both. This section measures which one is happening, in each of five environments, under SGD and under Adam, with the same instrument.

### 6.1 Setup

A SiLU Q-network is trained on the semi-gradient TD loss from a replay buffer (batch 64), \(\varepsilon\)-greedy from 1.0 to 0.05 over the first 5,000 environment steps. Training uses plain SGD except in Section 6.6, which uses Adam. "No target network" means bootstrapping from the online weights. The controls are a Polyak target network (\(\tau = 0.005\)) and the same no-target run at \(\gamma = 0.9\). SD-DQN (Section 7.6) is the no-target run with the tracked damping, \(k = 2\). Environments and architectures:

| Environment | Observation | Network | Params | lr (no target, SGD) | Reward scale | Seeds |
|---|---|---|---:|---|---|---:|
| CartPole-v1 | 4 (scaled) | 64–64 | 4,610 | \(10^{-3}, 3 \times 10^{-3}, 10^{-2}\) | +1/step, cap 500 | 10 |
| Acrobot-v1 | 6 (scaled) | 64–64 | 4,803 | \(10^{-3}, 3 \times 10^{-3}\) | −1/step, cap 500 | 10 |
| MountainCar-v0 | 2 (scaled) | 64–64 | 4,547 | \(10^{-3}, 3 \times 10^{-3}\) | −1/step, cap 200 | 10 |
| MinAtar Breakout | \(10 \times 10 \times 4\) | 64–64 | 30,019 | \(10^{-2}, 3 \times 10^{-2}\) | +1 per brick, cap 1,000 | 10 (20) |
| MinAtar Space Invaders | \(10 \times 10 \times 6\) | 64–64 | 42,884 | \(10^{-2}, 3 \times 10^{-2}\) | +1 per alien, cap 1,000 | 10 (20) |

MinAtar rewards are sparse and the network sees a 400–600-dimensional binary input. Plain SGD at \(10^{-3}\) does not move \(|Q|\) off zero there in 10,000 steps, so the MinAtar SGD grid is ten times larger. Every configuration has ten seeds. The MinAtar no-target \(\gamma = 0.99\) rows and their SD-DQN rows have twenty. That makes 360 SGD runs of 10,000 steps (`results/cartpole_runs*.json`, `results/deep_envs_runs*.json`). Three further sets follow. Acrobot and MountainCar run to 100,000 steps (40 runs, Section 6.5). The two MinAtar games at lr \(3 \times 10^{-2}\) are rerun with a measurement every 10 steps (30 runs). Adam runs at 10,000 steps (120 runs) and at 100,000 (60 runs, Section 6.6).

Every 100 steps (every 10 in the fine runs; every 500 in the 100,000-step Adam runs), on a 256-transition batch, we record four quantities. The first is mean \(|Q|\). The second is the learning rate times the *sharpness* of the TD loss, the dominant eigenvalue of \(\operatorname{sym}(Dg)\), by warm-started power iteration. The third is the tracked \(\lambda_{\max}(S)\) of the online TD field: the most negative eigenvalue of \(\operatorname{sym}(Dg)\), negated, by a shifted deflated power iteration (Section 7.5). The fourth is the curl fraction of the field Jacobian, estimated with three random probes. A run has diverged when mean \(|Q|\) exceeds \(10^4\) or the weights are non-finite.

### 6.2 The diagnostic question, and the statistic

Two stories explain divergence without a target network. **Story A** is step-size instability: the loss becomes too sharp for the learning rate and the update overshoots. This is the \(\mathrm{lr} \times \mathrm{sharpness} > 2\) threshold of gradient descent on a quadratic (Cohen et al., 2021). **Story B** is an outward field: the symmetric Jacobian of the TD field has a positive eigenvalue and \(Q\) grows along it at any learning rate. Lemma 1 says B requires \(\lambda_{\max}(S) > 0\); A does not. The two stories predict different scalings. Under A, a smaller step should prevent divergence; under B, it should delay it in proportion. They also predict different pre-divergence trajectories. Under B, \(|Q|\) grows for a long time at a product far below 2. Under A, the product sits near 2 and \(|Q|\) does not grow until the blow-up.

For each diverging run we take the 1,000 steps before divergence and drop the last 100. Those last steps are the terminal blow-up, where the sharpness grows with the weights under either story. We report the median product over the window and the ratio of \(|Q|\) at its end to \(|Q|\) at its start (the *growth*).

The earlier draft used a different statistic: the product at "growth onset", the first measurement at which \(|Q|\) exceeds three times its first value. Rerunning Breakout with a measurement every 10 steps showed that this rule is resolution-dependent wherever \(|Q|\) has no growth phase. On the 100-step grid it fires on plateau noise, up to 5,500 steps before divergence, and returned a product of 1.9. On the 10-step grid it fires on the initial learning transient at step 285, with product 0.50. We replaced it after seeing this, so the window statistic was chosen after seeing data (Section 9). It moves little between grids: on Breakout it is 1.62 on the 100-step grid (20 seeds) and 1.50 on the 10-step grid (10 seeds). `analyze_deep_envs.py` reports both statistics.

### 6.3 Results under SGD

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

"Pre-divergence" is the median (range) over diverging runs of the window median. The run median is the median over measurements and runs. Final \(|Q|\) and return are medians over runs that did not diverge, with "—" where all, or all but one, diverged. `results/paper_tables.md` renders this table from `results/deep_envs_summary.json`, which has every cell, including the growth-onset product of the earlier draft. SD-DQN rows are in Section 7.6.

**10-step resolution (lr \(3 \times 10^{-2}\), no target; `results/fine_onset_runs.json`).** Breakout, 10 seeds: 10/10 diverge (2,740–8,310). The window product is 1.50 (1.29–1.65) and the growth 1.5. From the last measurement with \(|Q|\) at most twice its window median to non-finite weights takes 20 steps (10–40). Space Invaders, 20 seeds: 20/20 diverge at 290–380, before the 1,000-step window exists. Over the whole finite trace, last measurement excluded, the product is 0.32 (0.15–0.50) while \(|Q|\) grows 51-fold (9.7–1,717), roughly doubling every 10 steps from the first update.

![Figure 6](figures/fig6_deep_envs.png)

*Figure 6. SGD, no target, \(\gamma = 0.99\). Left: pre-divergence \(\mathrm{lr} \times \mathrm{sharpness}\) per diverging run (red) and the run median of each stable run (gray); dashed at 2. Middle: every diverging run with a pre-divergence window, product against \(|Q|\) growth over the window. Right: fraction of runs diverged per configuration.*

![Figure 4](figures/fig4_cartpole.png)

*Figure 4. CartPole, ten seeds per group. Left to right: mean \(|Q|\); learning rate times sharpness of the TD loss (dashed line at 2); tracked \(\lambda_{\max}(S)\) of the online TD field; curl fraction. Red: no target network, \(\gamma = 0.99\), diverges. Blue: target network. Green: no target network, \(\gamma = 0.9\). Black: SD-DQN with \(k = 2\).*

**CartPole: an outward field.** In every uncorrected \(\gamma = 0.99\) run, \(|Q|\) grows from the first measurement. Over the 1,000-step window alone it grows 5- to 32-fold (per-configuration medians) at a product of 0.02–0.51. At the start of growth (the old onset rule, which is well defined here because there is a growth phase) the product is 0.002 at lr \(10^{-3}\), 0.007 at \(3 \times 10^{-3}\) and 0.26 at \(10^{-2}\). Appendix D gives trajectories. The growth is the "soft divergence" of Van Hasselt et al. (2018), and the sharpness catches up only at the end, as a consequence of large weights rather than a cause: at the last finite measurement the per-configuration median products are 1.37–1.70. Reducing the learning rate delays the blow-up roughly in proportion, from 500–700 steps at \(10^{-2}\) to 1,500–1,900 at \(3 \times 10^{-3}\) and 4,500–5,900 at \(10^{-3}\). It does not prevent it. That is what an outward field with growth rate proportional to the learning rate predicts, and what a step-size threshold does not. Nine of ten runs at lr \(10^{-3}\) diverge. The tenth survives to step 10,000 with a return of 7.4.

**Breakout: overshoot.** At lr \(3 \times 10^{-2}\) seventeen of twenty runs diverge, between steps 1,600 and 9,800, with no growth beforehand. \(|Q|\) sits at 1–4 for thousands of steps with the product at 1.1–1.8 and no trend (window growth 1.3, median), then goes to non-finite in about 20 steps. The product first exceeds 2 between 50 and 6,620 steps before divergence (10-step runs) and oscillates around it until the blow-up. At lr \(10^{-2}\), one third of the step, 0 of 20 runs diverge and the run-median product is 0.67. This is Story A: a smaller step prevents divergence, and the blow-up is a threshold crossing rather than a growth process. The target-network and \(\gamma = 0.9\) controls at lr \(3 \times 10^{-2}\) also do not diverge. They lower the sharpness (run-median products 0.62 and 0.92) rather than the step.

**Space Invaders: an outward field in tens of steps.** All runs diverge at both steps. At lr \(10^{-2}\), \(|Q|\) grows 18-fold over the window at a product of 0.27 (0.072–0.95): the CartPole signature, compressed from thousands of steps to hundreds. At lr \(3 \times 10^{-2}\) the 10-step traces show it compressed again: exponential growth from the first update at a product of 0.15–0.50. The product first exceeds 2 at the last finite measurement, 10 steps before divergence, in 14 of 20 runs, and never in the other 6. Divergence moves from 300–400 to 500–2,200 steps for a factor of 3 in step. The earlier draft read Space Invaders as "both mechanisms in sequence", from eight seeds on a 100-step grid. With twenty seeds and 10-step traces, the growth phase is an outward field, and the sharpness that finishes the run grows with \(|Q|\), as on CartPole.

**Acrobot and MountainCar at 10,000 steps: no divergence, at the edge of stability.** Nothing diverges in 10,000 steps at either learning rate. Mean \(|Q|\) reaches 81–88 at \(\gamma = 0.99\), and this is not a pathology. Both environments pay \(-1\) per step and their episodes run 200–500 steps under these policies, so the discounted return is \(-(1 - \gamma^T)/(1 - \gamma) \approx -87\) (\(T = 200\)) to \(-99\) (\(T = 500\)). The no-target runs are learning the correct value scale. The \(\gamma = 0.9\) controls sit at \(|Q| \approx 10 = 1/(1 - \gamma)\) for the same reason. The target-network runs reach only \(|Q| = 31\)–\(34\) in the same budget; they are slower, not more correct. At lr \(3 \times 10^{-3}\) the run-median product is 2.69 (Acrobot) and 2.23 (MountainCar), above the quadratic threshold, with no divergence.

### 6.4 Summary of the SGD runs

Every diverging SGD run with a pre-divergence window has a product below 1 on CartPole and Space Invaders (49/49 runs) and above 1 on Breakout (17/17) and on the two MountainCar runs that diverge at 100,000 steps (Section 6.5). The step-size scaling agrees with the label in each environment. The product does not predict *whether* a run diverges: Acrobot at lr \(3 \times 10^{-3}\) sits above 2 and survives. It says *how* a diverging run is diverging, and therefore which remedy works.

### 6.5 Acrobot and MountainCar to 100,000 steps

The earlier draft could not say whether Acrobot and MountainCar would diverge with a longer budget. We ran both at both steps to 100,000 steps: no target, \(\gamma = 0.99\), 10 seeds, the same exploration schedule, measurements every 100 steps (`n1_rlc_runs.py --parts long`, `results/long_runs.json`).

| Environment, lr | Diverged | Divergence step | Pre-div. lr × sharp. | \(|Q|\) growth | lr × sharp., per-run median range | second half, median | Share of measurements > 2, median (range) | Final \(|Q|\), median (range) | Return |
|---|---:|---|---|---|---|---:|---|---|---:|
| Acrobot, \(10^{-3}\) | 0/10 | — | — | — | 0.29–0.75 | 0.39 | 0.00 | 53 (33–100) | −281 |
| Acrobot, \(3 \times 10^{-3}\) | 0/10 | — | — | — | 0.49–3.47 | 2.67 | 0.88 (0.015–0.98) | 93 (30–100) | −500 |
| MountainCar, \(10^{-3}\) | 0/10 | — | — | — | 0.13–1.03 | 0.23 | 0.00 (0.00–0.067) | 46 (39–100) | −151 |
| MountainCar, \(3 \times 10^{-3}\) | **2/10** | 72,100, 81,500 | 1.89, 1.89 | 0.37–0.83 | 0.44–3.15 | 0.89 | 0.38 (0.12–0.96) | 40 (15–94) | −132 |

Acrobot at lr \(3 \times 10^{-3}\) spends a median 88% of its measurements above the quadratic threshold for 100,000 steps and never diverges. Plain SGD on the TD loss sits at the edge of stability as it does on supervised losses. Two MountainCar runs at lr \(3 \times 10^{-3}\) do diverge, after 72,100 and 81,500 steps. Both have the Breakout signature: product 1.89 over the window, \(|Q|\) flat or falling (growth 0.37–0.83), and a blow-up within 100 steps. The product first exceeds 2 at 71,500 and 80,900 steps (Figure 7, top right). The earlier draft's "MountainCar does not diverge" was a 10,000-step artifact. The mechanism split holds here too, on two runs.

![Figure 7](figures/fig7_long_adam.png)

*Figure 7. Top: SGD, no target, 100,000 steps on Acrobot and MountainCar: \(|Q|\), \(\mathrm{lr} \times \mathrm{sharpness}\), and the last 3,000 steps of the two MountainCar runs that diverge (red \(|Q|\), black product). Bottom: Adam, no target: run-median preconditioned product (dashed: 38), peak \(|Q|\) against lr (dotted: \(1/(1 - \gamma) = 100\)), and \(|Q|\) over 100,000 steps.*

### 6.6 Adam

Practitioners use Adam, and the MinAtar SGD step is ten times the classic-control one. Adam's step is \(\mathrm{lr}\, P^{-1}\) applied to a momentum average of the gradient, with \(P = \operatorname{diag}(\sqrt{\hat v} + \epsilon)\). We measure the *preconditioned sharpness*, the dominant eigenvalue of \(P^{-1/2}\operatorname{sym}(Dg)P^{-1/2}\). On a quadratic with \(P\) frozen, Adam's step is stable iff \(\mathrm{lr}\) times this quantity is below \((2 + 2\beta_1)/(1 - \beta_1) = 38\) for \(\beta_1 = 0.9\) (Cohen et al., 2022), so it plays the role of \(\mathrm{lr} \times \mathrm{sharpness}\) and 2 for SGD. We also log the median per-parameter step \(\mathrm{lr}/(\sqrt{\hat v} + \epsilon)\) over parameters with nonzero \(\hat v\). Since \(P^{-1}K\) is similar to \(P^{-1/2}KP^{-1/2}\), whose symmetric part \(P^{-1/2}SP^{-1/2}\) is congruent to \(S\), Lemma 1 and Sylvester's law of inertia give the same necessary condition, \(\lambda_{\max}(S) > 0\), for the field preconditioned by any fixed \(P\).

We ran Adam (\(\beta = (0.9, 0.999)\), \(\epsilon = 10^{-8}\)) without a target network at lr \(10^{-4}, 3 \times 10^{-4}, 10^{-3}\), and with a Polyak target at \(10^{-3}\), on CartPole, Breakout and Space Invaders (10 seeds, 10,000 steps, 120 runs; `n1_rlc_runs.py --parts adam`).

| Environment, configuration | Diverged | lr × precond. sharp., run median (per-run range) | Peak \(|Q|\), median (range) | Peak step | Runs with \(|Q| > 1/(1 - \gamma)\) | Final \(|Q|\) | Median step \(\mathrm{lr}/(\sqrt{\hat v} + \epsilon)\): first measurement → at peak | Return |
|---|---:|---|---|---:|---:|---:|---|---:|
| CartPole, lr \(10^{-4}\) / \(3 \times 10^{-4}\) / \(10^{-3}\) | 0/10 each | 0.034 / 0.090 / 0.18 (0.12–0.35) | 89 / 259 / 3,449 (1,552–5,332) | 9,850 / 6,450 / 4,750 | 1 / 10 / 10 | 89 / 189 / 594 | \(1.2 \times 10^{-1} \to 2.0 \times 10^{-4}\) (lr \(3 \times 10^{-4}\)); \(3.3 \times 10^{-1} \to 1.2 \times 10^{-5}\) (\(10^{-3}\)) | 332 / 327 / 387 |
| CartPole, target net, lr \(10^{-3}\) | 0/10 | 0.53 (0.43–0.69) | 42 (39–44) | 9,800 | 0 | 42 | \(4.5 \times 10^{-1} \to 1.8 \times 10^{-2}\) | 408 |
| Breakout, lr \(10^{-4}\) / \(3 \times 10^{-4}\) / \(10^{-3}\) | 0/10 each | 0.40 / 1.12 / 1.20 (0.84–1.65) | 3.0 / 12 / 111 (48–198) | 7,900 / 4,450 / 2,950 | 0 / 0 / 6 | 2.4 / 4.9 / 8.8 | \(8.4 \times 10^{-1} \to 1.3 \times 10^{-3}\) (\(10^{-3}\)) | 3.0 / 3.1 / 3.8 |
| Breakout, target net, lr \(10^{-3}\) | 0/10 | 3.63 (3.07–3.90) | 4.2 (3.6–4.7) | 9,750 | 0 | 4.1 | \(1.4 \to 5.2 \times 10^{-1}\) | 5.0 |
| Space Invaders, lr \(10^{-4}\) / \(3 \times 10^{-4}\) / \(10^{-3}\) | 0/10 each | 0.20 / 0.30 / 0.60 (0.28–0.82) | 18 / 110 / 527 (180–1,479) | 3,800 / 2,450 / 1,400 | 0 / 6 / 10 | 10.0 / 22 / 88 | \(4.7 \times 10^{-1} \to 3.8 \times 10^{-4}\) (\(10^{-3}\)) | 5.7 / 5.7 / 4.4 |
| Space Invaders, target net, lr \(10^{-3}\) | 0/10 | 1.44 (1.33–1.64) | 7.7 (6.7–8.4) | 9,700 | 0 | 7.4 | \(1.2 \to 7.2 \times 10^{-1}\) | 13 |

**Overshoot does not occur.** No Adam run diverges within 10,000 steps. The preconditioned product has run medians of 0.034–3.63 across all twelve configurations, 10 to 1,000 times below 38. Breakout, the SGD overshoot case, sits at 1.20 at lr \(10^{-3}\).

**The outward field remains, as soft divergence.** With rewards of at most 1 per step and \(\gamma = 0.99\), no policy has a value above 100. Without a target network, CartPole \(|Q|\) peaks at a median of 3,449 at lr \(10^{-3}\), and the median weight norm goes from 16.2 to 108.8. The run-median preconditioned product over those runs is 0.12–0.35, and 0.20 at the peak. Peak \(|Q|\) scales with the step: 89, 259, 3,449 at lr \(10^{-4}\), \(3 \times 10^{-4}\), \(10^{-3}\). Space Invaders behaves the same way (527 against 7.7 with a target network; returns are near 5), and so does Breakout at lr \(10^{-3}\) (111 against 4.2). What stops the blow-up within 10,000 steps is Adam's normalization. As the TD error grows with \(|Q|\), \(\hat v\) grows, and the median per-parameter step falls by four orders of magnitude on CartPole (\(3.3 \times 10^{-1}\) to \(1.2 \times 10^{-5}\)), against a factor of 25 with a target network. \(|Q|\) then falls back: on CartPole at lr \(10^{-3}\) the final value is 0.22 of the midpoint value.

**At 100,000 steps the outward field wins on CartPole.** We reran the no-target Adam configurations at lr \(3 \times 10^{-4}\) and \(10^{-3}\) to 100,000 steps (10 seeds, a measurement every 500 steps; `n1_rlc_runs.py --parts adam_long`). On Breakout and Space Invaders nothing diverges, and \(|Q|\) comes back down after an early peak: at lr \(10^{-3}\) the median peaks are 172 (step 3,000) and 517 (step 2,000), and the final values 13 and 14. On CartPole it does not come back down. At lr \(3 \times 10^{-4}\) the median peak is 973, reached at step 82,750, long after exploration ends. All 10 runs exceed \(1/(1 - \gamma)\), and the final median is 118. At lr \(10^{-3}\), 3 of 10 runs diverge, at 36,500, 78,500 and 90,000 steps, after \(|Q|\) has been in the thousands (median peak over the ten runs 5,491). Over the window before divergence the preconditioned product is 0.33–4.32, far below 38, and \(|Q|\) changes by a factor of 0.66–5.2. The median effective step at the peak is \(5.7 \times 10^{-6}\). Adam's normalization slows the outward field; it does not remove it. At 500-step resolution we cannot resolve the last few hundred steps of the three blow-ups.

| Environment, configuration | Diverged | Pre-divergence lr × precond. sharp. (growth) | lr × precond. sharp., run median (per-run range) | at peak \(|Q|\) | Peak \(|Q|\), median (range) | Peak step | Runs with \(|Q| > 1/(1-\gamma)\) | Final \(|Q|\) | \(|Q|\) final / midpoint | Median effective step: first measurement → at peak | Return |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---|---:|
| Breakout, lr \(3 \times 10^{-4}\) | 0/10 | — | 1.39 (1.11–1.88) | 1.09 | 12 (7.9–13) | 41,750 | 0/10 | 8.1 | 1.66 | 3.2e-01 → 2.4e-02 | 10 |
| Breakout, lr \(10^{-3}\) | 0/10 | — | 1.22 (0.80–1.90) | 1.57 | 172 (15–357) | 3,000 | 8/10 | 13 | 1.24 | 3.1e-01 → 5.6e-04 | 12 |
| CartPole, lr \(3 \times 10^{-4}\) | 0/10 | — | 0.43 (0.14–0.74) | 0.11 | 973 (228–2,218) | 82,750 | 10/10 | 118 | 1.13 | 5.5e-02 → 7.1e-05 | 446 |
| CartPole, lr \(10^{-3}\) | 3/10 (36,500, 78,500, 90,000) | 1.60 (0.33–4.32; growth 0.9) | 1.19 (0.30–2.07) | 0.12 | 5,491 (3,185–35,387) | 33,250 | 10/10 | 174 | 0.89 | 1.7e-02 → 5.7e-06 | 389 |
| Space Invaders, lr \(3 \times 10^{-4}\) | 0/10 | — | 0.84 (0.69–1.04) | 0.34 | 95 (52–169) | 2,500 | 5/10 | 11 | 1.09 | 9.8e-02 → 1.5e-03 | 18 |
| Space Invaders, lr \(10^{-3}\) | 0/10 | — | 1.17 (0.92–1.51) | 0.72 | 517 (248–1,690) | 2,000 | 10/10 | 14 | 0.73 | 5.0e-02 → 4.5e-04 | 14 |

*Pre-divergence statistics are over diverging runs; the 1,000-step window holds two measurements at this resolution. Rendered by `paper_tables.py`.*

So the two-mechanism separation survives the change of optimizer, in a one-sided form. Measured by the preconditioned product, Adam never reaches the overshoot regime at these steps, and Breakout's value growth under Adam has the outward-field signature that its SGD runs did not show. The outward field (\(\lambda_{\max}(S) > 0\), Section 6.7) is present under both optimizers. Under SGD it ends in a blow-up within thousands of steps. Under Adam it produces soft divergence that the collapsing step slows, and on CartPole at lr \(10^{-3}\) it still ends in a blow-up in 3 of 10 runs by step 100,000.

### 6.7 The symmetric part is positive, and so is everyone's

Over the 360 SGD runs, the tracked \(\lambda_{\max}(S)\) of the online field is positive at some measurement in all 357 runs with a finite measurement. Three Space Invaders runs at lr \(3 \times 10^{-2}\) died before the first measurement completed. It is positive at the first measurement in 347, and positive in all 120 Adam runs at 10,000 steps and all 60 at 100,000. On Acrobot and MountainCar (\(\gamma = 0.99\), no target) its run median is 0.22–13.6, larger than in the diverging CartPole runs (0.0003–1.01), and Acrobot never diverges. On Breakout the estimate stays within \(10^{-3}\) of zero in every configuration (per-run medians \(-3.4 \times 10^{-4}\) to \(6.8 \times 10^{-4}\)). There, "positive at some measurement" is at the noise level of the estimator, and the statement we can defend is that it is never reliably negative. This is Section 4.3 again, now in 357 SGD and 120 Adam runs. A target network does not make the online field's symmetric part stable; it changes which field is followed. An unstable symmetric part is where divergence lives when it happens, not a sign that it will. The curl fraction has per-configuration medians of 0.076–0.35 and separates nothing; here too the rotation is a bystander.

### 6.8 What the measurement says to a practitioner

The two remedies everyone uses act on different terms of Proposition 1. A smaller learning rate shrinks \(\alpha^2\|K_\varepsilon\|^2\), the overshoot term, and does nothing to the sign of \(\lambda_{\max}(S)\); it fixes Breakout and delays CartPole. Adam, at the steps we tried, removes overshoot and slows the outward field into soft divergence, which on CartPole still ends in a blow-up by 100,000 steps. A target network or a shorter horizon changes the field itself, and fixes both. The pre-divergence product costs a few Jacobian-vector products every 100 steps and can be logged in any DQN implementation. It changes the advice. If the product before divergence is far below 2 and \(|Q|\) is growing, lowering the learning rate will delay the divergence in proportion and not prevent it. If it is near 2 and \(|Q|\) is flat, lowering it will.

---

## 7. SD-TD: damping the symmetric spectrum from samples

Sections 4–5 operate on the exact matrix \(K\). The deadly triad happens in an algorithm that sees one transition at a time. This section asks whether the correction survives that, what it costs, whether the cost can be removed, and what it does to the networks of Section 6.

### 7.1 An unbiased rank-two estimate of \(S\), and the algorithm

Each transition \((x, \rho, r, x')\) with \(\delta x = \gamma x' - x\) gives an unbiased estimate \(\hat S = \tfrac12 \rho\,(x\,\delta x^\top + \delta x\, x^\top)\) of \(S\), and its product with a vector,
\[
\hat S v = \tfrac{1}{2}\rho\big(x\,(\delta x^\top v) + \delta x\,(x^\top v)\big),
\]
costs \(O(d)\) and needs no storage beyond \(x\) and \(x'\). SD-TD keeps \(k\) unit vectors \(u_1, \ldots, u_k\) and eigenvalue estimates \(\hat\lambda_1, \ldots, \hat\lambda_k\), initialized at random and 0, and updates them with a deflated online Oja step (Oja, 1982) with rate \(\eta\), then takes a TD(0) step with the positive tracked modes damped.

```
SD-TD(α, η, ε, k)
  initialize w, random unit u_1..u_k, λ̂_1..λ̂_k = 0
  for each transition (x, ρ, r, x'):
      δx = γ x' - x
      δ  = r + γ x'ᵀw - xᵀw                      # TD error
      for i = 1..k:                               # deflated Oja on Ŝ
          s  = ½ ρ ( x (δxᵀu_i) + δx (xᵀu_i) )     # Ŝ u_i
          s  = s - Σ_{j<i} λ̂_j u_j (u_jᵀ u_i)        # deflate tracked modes
          q  = u_iᵀ s                               # Rayleigh quotient
          λ̂_i = (1-η) λ̂_i + η q
          u_i = u_i + η (s - q u_i)
          u_i = normalize( u_i - Σ_{j<i} (u_jᵀu_i) u_j )
      damp = Σ_{i: λ̂_i > 0} (λ̂_i + ε) u_i (u_iᵀ (w - w_ref))    # w_ref = 0 for SD-TD
      w = w + α ( ρ δ x - damp )
```

The update is TD(0) plus \(-\alpha D_t (w - w_{\mathrm{ref}})\) with \(D_t\) the current estimate of the damping matrix \(D\) of Section 4.2 and \(w_{\mathrm{ref}} = 0\). Cost per step is \(O(dk)\): the same order as GTD2 and TDC (which carry one extra \(d\)-vector) and ETD (\(k = 0\) plus a scalar trace). We use \(k = 2\), \(\eta = 0.02\), \(\varepsilon = 0.05\) everywhere; nothing was tuned per family. If every \(\hat\lambda_i \le 0\), the update is exactly TD(0). GTD2 and TDC change the objective so that the Jacobian is negative definite everywhere and converge to the TD fixed point when it exists; ETD reweights the update and converges to a different (emphatic) fixed point. SD-TD changes nothing off the damped subspace. The price is that the brake moves the fixed point (Proposition 3), which the baselines do not pay.

### 7.2 Sampled linear comparison against TD(0), GTD2, TDC, and ETD(0)

Systems are *sampled*, not expected: transitions are drawn from the behavior policy. Five families with rewards: Baird's problem with reward 0 (one system); Baird's problem with Gaussian rewards (five draws); 20 Baird-structure systems with random features, kept only if the expected step at \(\alpha = 0.05\) diverges; 20 random softmax systems (\(\gamma \in \{0.9, 0.99\}\)); 20 on-policy systems (behavior equals target, \(\gamma = 0.95\)). Rewards are scaled by \(1 - \gamma\) so that true values are \(O(1)\) and 20,000 transitions is a meaningful horizon. Each (system, algorithm, \(\alpha\), seed) runs for 20,000 transitions, with six seeds and \(\alpha \in \{0.002, 0.005, 0.01, 0.02, 0.05, 0.1\}\); GTD2 and TDC are run with secondary step \(\beta = \alpha\) (main table) and \(\beta = 10\alpha\); the larger secondary step helps TDC on Baird with reward 0 (1.15 vs 1.86) and is otherwise within 0.1 in RMSVE and more divergence-prone over the step-size grid (30–79% of runs diverged over the whole \(\alpha\) grid, against 2–67% at \(\beta = \alpha\)). A run diverges if \(\|w\|\) exceeds \(10^3(1 + \|v_\pi\|)\). We report the RMSVE averaged over the last fifth of the run and, per (family, algorithm), the step size with the best median RMSVE with divergence counted as \(+\infty\). All 16,632 runs are in `results/linear_runs.json`; the per-step-size divergence table is Appendix C.

| Family | TD(0) | GTD2 | TDC | ETD(0) | SD-TD (\(k = 2\)) | predict 0 |
|---|---|---|---|---|---|---|
| Baird, reward 0 | diverged 100% | 1.91 (0%) | 1.86 (0%) | 330 (67%) | \(10^{-28}\) (0%) | 0 (exact) |
| Baird + rewards | diverged 100% | 2.65 (0%) | 2.66 (0%) | 553 (33%) | **0.87** (0%) | 0.87 |
| Baird structure (diverging) | 38.4 (35%) | 0.70 (0%) | 0.75 (0%) | 0.41 (23%) | 0.71 (5%) | ≈ 0.71 |
| Random softmax | 0.305 (0%) | 0.49 (0%) | 0.41 (0%) | 1.17 (31%) | 0.277 (0%) | — |
| On-policy | 0.206 (0%) | 0.225 (0%) | 0.251 (0%) | 0.206 (0%) | 0.206 (0%) | — |

Entries are median tail RMSVE at the best step size, with the fraction of runs diverged at that step size in parentheses. The last column is the RMSVE of the all-zero predictor (median over systems).

![Figure 1](figures/fig1_baird_curves.png)

*Figure 1. Median RMSVE over seeds and systems at each method's best step size. Left: Baird with reward 0 (true values 0). Right: Baird with Gaussian rewards; the dotted line is the error of predicting 0. SD-TD converges onto that line.*

![Figure 2](figures/fig2_family_summary.png)

*Figure 2. Divergence fraction and median RMSVE at the best step size, per family and method.*

**SD-TD stops the divergence that TD and ETD suffer.** On Baird with rewards, TD(0) diverges at every step size and ETD(0) at every step size (33% of runs even at \(\alpha = 0.002\), 100% above), because the emphasis weights on this problem have enormous variance. SD-TD diverges on 0% of runs at every \(\alpha \le 0.05\) and only at \(\alpha = 0.1\), where the explicit step overshoots exactly as in Section 5.3. On the diverging Baird-structure family, TD diverges in 35% of runs at its best step and 74% over all steps; SD-TD in 5% and 32%. GTD2 and TDC, by contrast, begin to diverge at \(\alpha \ge 0.01\) on that family (Appendix C), as a two-time-scale method does when its secondary step is too large.

**SD-TD is inactive on-policy.** The fraction of steps on which any mode was damped is exactly 0 on 55% of on-policy runs and at most \(2.5 \times 10^{-4}\) on the rest, and SD-TD's numbers coincide with TD(0) to three digits at every step size. It is TD(0) plus a correction that switches itself off, as Proposition 3 and Tsitsiklis–Van Roy together say it should.

**GTD2 and TDC are stable and slow.** Both have 0% divergence at their best steps on every off-policy family, as their theory says. On Baird with rewards both sit at RMSVE 2.65 after 20,000 transitions, three times worse than predicting zero; on Baird with reward 0 they are at 1.9, a 16% reduction of the initial error. This is the known slow convergence of gradient-TD on Baird's features (Sutton et al., 2009, ran the problem for an order of magnitude more sweeps). A 20,000-transition budget is a choice, not a verdict. ETD(0), when it does not diverge, is the most accurate method on Baird-structure (0.41 at its best step, below 0.01 at \(\alpha \ge 0.02\) where it diverges on 43–97% of runs), because its fixed point is exact there.

**SD-TD's accuracy on off-policy problems is the accuracy of the zero predictor.** The bold 0.87 is not a learning result: it equals the RMSVE of predicting zero everywhere (dotted line in Figure 1), and Section 7.3 shows why. On Baird with reward 0 the true values are zero, so \(10^{-28}\) is the trivial case of the same fact. On the random family SD-TD and TD(0) differ by a median of 0.000 across 120 paired runs at \(\alpha = 0.005\), with SD-TD better on 48% of them; the damping fires on tiny positive modes (median 3% of steps) and changes nothing within this horizon.

### 7.3 What damping does to the fixed point

Proposition 3 gives \(w_\varepsilon - w^\ast = K_\varepsilon^{-1} D w^\ast\). We computed both fixed points for every system in Section 7.2 (`results/linear_fixed_points.json`, Figure 3). The Baird-type systems have full-rank features, so the TD fixed point is exact (RMSVE 0) wherever TD would converge to it. The damped fixed point has RMSVE equal to 0.99 times that of the zero predictor on Baird with rewards (five systems) and 0.99 (median of 20) on Baird structure. On the random family, seven of the eight systems with a positive symmetric mode have an exact TD fixed point that damping replaces by one at 0.86–1.02 times the zero predictor; the twelve systems without a positive mode are unchanged. On-policy there is no damping and no change.

So on Baird-type problems the unstable mode of \(S\) is essentially the direction along which the predictor carries value, \(D w^\ast \approx \lambda_{\max} u u^\top w^\ast\) is large, and removing the mode removes the value. SD-TD on these systems is a stabilizer that converges to a predictor near zero. It beats GTD2 and TDC in the table above only because 20,000 transitions is not long enough for them, and it would lose to them at any horizon on which they have converged. The sampled SD-TD runs on the random family did not show the bias within 20,000 steps because the positive eigenvalues there are tiny (0.0003–0.044) and the tracker rarely fired; the fixed-point computation says that with exact modes the asymptote would be biased, so the agreement with TD(0) is a property of the horizon and of a noisy estimate of a small eigenvalue, not a guarantee.

![Figure 3](figures/fig3_fixed_points.png)

*Figure 3. RMSVE of the TD fixed point against RMSVE of the damped fixed point, both relative to the zero predictor, one marker per system. Off-policy systems with a positive mode move from the horizontal axis (exact) to the top (≈ zero predictor); on-policy systems and random systems without a positive mode sit on the diagonal.*

### 7.4 Preserving the fixed point: the anchored variant, and two that fail

Proposition 3 says the shift vanishes iff the damping term vanishes at \(w^\ast\). The direct way to arrange that is to damp \(w - w_{\mathrm{ref}}\) rather than \(w\), where \(w_{\mathrm{ref}}\) is any sequence that converges to \(w^\ast\) and does not depend on \(w\). The pseudocode above already allows it.

**Anchored SD-TD.** Take \(w_{\mathrm{ref}}\) to be a TDC iterate run alongside on the same transitions (secondary step \(\beta = \alpha\)). The joint system is block-triangular: \(w_{\mathrm{ref}}\) follows TDC's dynamics unaffected by \(w\), and \(w\) follows the damped field driven by \(w_{\mathrm{ref}}\). It therefore (i) has \(w^\ast\) as its unique equilibrium whenever TDC converges, (ii) is stable whenever TDC and the damped field \(K_\varepsilon\) are both stable, and (iii) coincides with TD(0) on-policy, where nothing is damped. The cost is one extra \(d\)-vector and a TDC update per step, i.e. SD-TD plus TDC.

We ran TD(0), TDC, SD-TD, and anchored SD-TD on Baird (reward 0), three Baird-with-rewards draws, eight diverging Baird-structure systems, eight random-softmax systems, and six on-policy systems, three seeds each, 20,000 transitions, \(\alpha \in \{0.002, 0.005, 0.01, 0.02\}\) (`n1_anchor.py`, `results/anchor_runs_20000.json`; this is a fresh draw of systems, so the zero-predictor levels differ from Section 7.2).

| Family | \(\alpha\) | TD(0) | TDC | SD-TD | Anchored SD-TD |
|---|---:|---|---|---|---|
| Baird, reward 0 | 0.002 | div. | 2.74 | 0.000 | 2.73 |
| | 0.005 | div. | 1.74 | 0.000 | 1.73 |
| | 0.01 | div. | 2.10 | 0.000 | 2.09 |
| | 0.02 | div. | 1.70 | 0.000 | 1.69 |
| Baird + rewards (zero pred. 0.107) | 0.002 | div. | 3.44 | 0.108 | 3.42 |
| | 0.005 | div. | 1.67 | 0.108 | 1.66 |
| | 0.01 | div. | 2.00 | 0.108 | 1.99 |
| | 0.02 | div. | 1.80 | 0.108 | 1.78 |
| Baird structure (zero pred. 0.298) | 0.002 | 1.24 (46%) | 1.04 | 0.292 | 1.07 |
| | 0.005 | 6.64 (62%) | 0.89 | 0.293 | 0.90 |
| | 0.01 | 96.0 (71%) | 0.74 | 0.293 | 0.75 |
| | 0.02 | div. | 0.54 (50%) | 0.293 | 0.53 (50%) |
| Random softmax (zero pred. 0.255) | 0.002 | 0.264 | 0.525 | 0.261 | 0.298 |
| | 0.005 | 0.219 | 0.372 | 0.219 | 0.232 |
| | 0.01 | 0.173 (38%) | 0.234 (38%) | 0.173 (38%) | 0.173 (38%) |
| | 0.02 | 0.228 (50%) | 0.680 (67%) | 0.228 (50%) | 0.674 (62%) |
| On-policy | 0.002–0.02 | 0.131–0.133 | 0.133–0.269 | 0.131–0.133 | 0.131–0.133 |

Median tail RMSVE over systems and seeds; divergence fraction in parentheses where nonzero.

Three things are true at once. The anchored variant is stable wherever TDC is (0% divergence on every Baird-type cell where TDC has 0%, and the same 50% at \(\alpha = 0.02\) on Baird structure, where TDC's secondary step is too large). It preserves the fixed point: on Baird structure it is at 0.53–1.07 and falling, where plain SD-TD is parked at the zero-predictor level 0.29 forever. And its error tracks TDC's to within 0.02 in every cell: 2.73 against 2.74, 1.66 against 1.67, 0.75 against 0.74. Running both for 200,000 transitions on Baird does not separate them either (Appendix F). The reason is the triangular structure: \(w\) is slaved to \(w_{\mathrm{ref}}\) along the damped modes and follows TD(0) elsewhere, so it can be no faster than its reference along the directions that mattered. On-policy it is TD(0) exactly (the damped fraction is 0.000 on every run); on the random family it is TD(0) wherever the tracker does not fire and slightly worse than TD(0) where it does (0.298 against 0.264 at \(\alpha = 0.002\)), because there it is pulled toward the slower TDC iterate.

This closes the question the earlier draft left open, in the modest direction. A sampled method that stabilizes TD and converges to the TD fixed point exists, is one line away from SD-TD, and inherits the speed of whatever convergent reference it is anchored to. It is a stabilizer for TD(0) that falls back to TDC's answer, not a faster path to that answer. A reader who wants the TD fixed point should run TDC; a reader who wants TD(0) wherever TD(0) is fine and TDC's answer only along the unstable directions has that here.

**Two that fail.** We also report the two fixes a reader would propose first. The *oblique spectral flip* \((I - 2P)K\), with \(P\) the spectral projector onto the unstable eigenspace of \(K\), negates the unstable eigenvalues and preserves the fixed point exactly; computed from the exact matrix it stabilized 100% of the diverging systems of Section 5.2. The version one can track online, the orthogonal flip \((I - (1 + c)UU^\top)K\) with \(U\) the top eigenvectors of \(S\), fixed 0 of 73 Baird-type systems for any \(c\) (median largest real part after the flip 0.001, essentially unchanged), and an online estimate of the oblique projector from single transitions did not converge in our hands. The *slow reference copy*, \(\dot w = Kw + b - D(w - \bar w)\), \(\dot{\bar w} = \tau(w - \bar w)\), keeps \(w^\ast\) as the unique equilibrium but is not block-triangular, and its stability is not implied by that of \(K_\varepsilon\): on exact matrices the joint system is stable on 52 of 52 diverging Baird-structure systems at \(\tau = 10^{-3}\) but only 5 of 15 random and 2 of 21 aliased systems at any \(\tau\) (Appendix F), and in sampled runs the slow time scale makes convergence within 20,000 steps the exception. Both fail for the same reason the anchored variant works: preserving the fixed point requires a reference that converges to it, and \(S\) alone does not know where it is.

### 7.5 A nonlinear value function, 20 seeds

The value function is a SiLU network with widths 8, 32, 1 (321 parameters) on Baird's features, reward 0, true values 0, trained by semi-gradient on the squared TD error with the bootstrap value stopped in the backward pass and refreshed every step. Divergence means \(\|\theta\| > 10^3\) within 600 steps.

The earlier draft projected the update off the top eigenvectors of the symmetric Jacobian of the *loss gradient*, re-estimated every 50 steps by plain power iteration, and reported that it worked on two seeds of four. That was the wrong set of eigenvectors. The loss gradient \(g\) is minus the field, so the unstable field modes are the *most negative* eigenvectors of \(\operatorname{sym}(Dg)\), and plain power iteration returns the eigenvector of largest magnitude, which on this network is usually a stable direction (the sharpest direction of the loss). The fix is a shifted, deflated power iteration: estimate the dominant eigenvalue \(\sigma\) of \(\operatorname{sym}(Dg)\), then iterate on \(\sigma I - \operatorname{sym}(Dg)\), whose top eigenvectors are the most negative of \(\operatorname{sym}(Dg)\) and hence the most positive of the field. The Oja step of SD-TD does this implicitly in the linear case because it maximizes the Rayleigh quotient of \(\hat S\) directly. Tracking the modes every step with two warm-started iterations costs two Jacobian-vector products per mode per step. This is also the estimator behind the \(\lambda_{\max}(S)\) traces of Section 6.

| Learning rate | No correction | Project top 1 (every 50) | Project top 3 (every 50) | Track and damp \(k = 1\) | \(k = 2\) | \(k = 3\) |
|---|---:|---:|---:|---:|---:|---:|
| 0.01 | 5 / 20 | 7 / 20 | 11 / 20 | **20 / 20** | **20 / 20** | **20 / 20** |
| 0.05 | 5 / 20 | 0 / 20 | 4 / 20 | **20 / 20** | **20 / 20** | **20 / 20** |

Seeds stable out of 20. Median final \(\|\theta\|\) for the tracked variants is 8.1 (initial norm 7.8); for the uncorrected runs 4,000 and 13,750. The old projection method is worse than nothing at lr 0.05 with one mode because it projects off a stable direction and leaves the unstable one untouched. One tracked mode is enough here.

![Figure 5](figures/fig5_nonlinear.png)

*Figure 5. Nonlinear Baird network, fraction of 20 seeds stable, by method and learning rate.*

### 7.6 SD-DQN on the five environments

SD-DQN is the DQN update plus \((\hat\lambda_i + \varepsilon)\, u_i u_i^\top\theta\) on the tracked positive modes, with one warm-started shifted power iteration per mode per step (two extra Jacobian-vector products per mode) and an exponential average of the eigenvalue estimate. The table uses \(k = 2\); CartPole also has \(k = 1\). SGD, 10,000 steps; 10 seeds, 20 on MinAtar.

| Environment, lr | DQN no target | SD-DQN \(k = 2\) | SD-DQN \(k = 1\) | Target net | SD-DQN final \(|Q|\), median (range) | DQN no-target final \(|Q|\) | Return: SD-DQN \(k = 2\) (target net) |
|---|---:|---:|---:|---:|---|---:|---|
| CartPole, \(10^{-3}\) | 9/10 | 0/10 | 0/10 | — | 19 (9.5–26) | — | 152 (—) |
| CartPole, \(3 \times 10^{-3}\) | 10/10 | 1/10 | 2/10 | 0/10 | 31 (28–43) | — | 214 (384) |
| Acrobot, \(3 \times 10^{-3}\) | 0/10 | 0/10 | — | 0/10 | 4.9 (3.0–11) | 82 | −493 (−234) |
| MountainCar, \(3 \times 10^{-3}\) | 0/10 | 0/10 | — | 0/10 | 7.1 (3.4–15) | 87 | −200 (−200) |
| Breakout, \(3 \times 10^{-2}\) | 17/20 | 2/20 | — | 0/10 | 1.5 (0.5–2.3) | — | 2.1 (2.6) |
| Space Invaders, \(3 \times 10^{-2}\) | 20/20 | 11/20 | — | 0/10 | 1.3 (0.9–2.3) | — | 4.3 (6.5) |

With twice the seeds, the picture is weaker than in the earlier draft and differently shaped.

**Where the mechanism is a slow outward field, damping the tracked mode removes most of the divergence.** On CartPole, SD-DQN keeps 37 of 40 runs stable across the four configurations, against 1 of 20 stable without it. It learns worse than a target network: median final return 152–214 against 384.

**On Breakout, the overshoot case, it helps more than we expected.** Seventeen of twenty diverged runs become 2 of 20. Damping lowers the run-median product from 1.16 to 0.81, so the brake also reduces the sharpness the step sees, although it does not target the sharpness directly.

**On Space Invaders, the fast outward field, it helps least.** Twenty of twenty diverged runs become 11 of 20. The tracker takes one power-iteration step per training step and cannot follow a mode along which \(|Q|\) doubles every 10 steps. The target network is 0/10 on both MinAtar games.

**Where no divergence was coming, it costs the value scale.** On Acrobot and MountainCar, SD-DQN holds mean \(|Q|\) at 3–15, where the uncorrected runs correctly reach 82–87 and the target network 31–34. Acrobot's return is −493 against −234 for the target network. The tracked mode is positive throughout (Section 6.7), so the brake is on throughout. It brakes the direction along which the network is learning that every step costs \(-1\). As in the linear case, damping toward zero along the mode that carries value is a brake, and the diagnostic that turns it on cannot tell a value-carrying mode from a diverging one. This is the deep-network version of Proposition 3, and it is the reason we present SD-TD as a stabilizer and the measurement of Section 6 as the contribution.

---

## 8. Discussion

**What the result is.** The answer to "which half of the Jacobian diverges" is the symmetric half, and that is a theorem rather than an observation. The rotation is visible before the weights move, it is a correlate of a positive symmetric mode, and on Baird it reduces the growth rate from 1.02 to 0.24 without changing its sign. The constructive statements are Propositions 1 and 2: damp the positive modes of \(S\), then take a step that tolerates the stiff negative ones, explicitly if \(\alpha < 2\varepsilon'/\|K_\varepsilon\|^2\) and implicitly otherwise. Proposition 3 is the bill.

**What the diagnostic is and is not.** \(\lambda_{\max}(S) > 0\) is necessary for divergence and that is all it is. In 900 linear systems it has a 42% false-positive rate. In the deep runs it is positive in every measurable one under both optimizers. On Acrobot and MountainCar the tracked value is larger than in the diverging CartPole runs, and Acrobot never diverges in 100,000 steps. A positive symmetric mode is also what a network has while it is learning a value scale of \(1/(1 - \gamma)\) from zero, which is why a brake triggered by it costs exactly that. The quantity that does discriminate in the deep case, the pre-divergence \(\mathrm{lr} \times \mathrm{sharpness}\), does not say whether a run will diverge: Acrobot sits above 2 for 100,000 steps and survives. It says *how* a run that is diverging is doing it, and therefore which remedy will work.

**Two mechanisms, two remedies.** On CartPole and Space Invaders, \(|Q|\) grows for the whole pre-divergence window at a product below 1. Lowering the learning rate delays divergence in proportion and does not prevent it; a target network or a shorter horizon does. On MinAtar Breakout and the two late MountainCar failures, \(|Q|\) is flat at a product of 1.1–1.9 and then blows up in tens of steps, and on Breakout a third of the step prevents it. Adam, at the steps we tried, never reaches the overshoot regime, and the outward field becomes soft divergence that its own step collapse slows; on CartPole it still diverges in 3 of 10 runs by step 100,000. We think the practical content of the paper is this measurement. It costs a few Jacobian-vector products every hundred steps, and it tells a practitioner whether "lower the learning rate" is a fix or a delay.

**What the algorithm is.** SD-TD runs the damping from single transitions at the cost of TD. When it does, it stops the divergence of TD(0) and ETD(0) on every off-policy linear family we tried, stabilizes 20 of 20 seeds of a nonlinear Baird network and 37 of 40 CartPole runs, and reduces divergence from 17/20 to 2/20 on Breakout and from 20/20 to 11/20 on Space Invaders. Its fixed point is not the TD fixed point, and on the classical counterexample family it is nearly the zero predictor. The anchored variant repairs the fixed point and inherits TDC's speed; it is TD(0) wherever TD(0) is stable and TDC's answer along the directions where it is not. A reader who wants a *corrected learner* should use GTD2/TDC (and wait) or ETD (and accept the variance). A reader who wants TD(0) with a guarantee that it will not blow up has SD-TD, and pays with the value scale on problems where the instability lives in a value-carrying direction, which, in the deep runs, is most of them.

**Why the obvious fixes fail and the anchored one works.** Preserving the fixed point requires knowing where it is, and \(S\) alone does not carry that information: the symmetric spectrum tells you where the field points outward, not how the fixed point sits relative to that direction. The oblique flip needs the spectral projector of \(K\); the slow reference copy needs the reduced dynamics \((K - D)^{-1}K\) to be stable, which they are not in general; the anchored variant borrows the information from a method that already has it, and inherits that method's speed along with it. Any sampled method that both stabilizes and *accelerates* convergence to the TD fixed point will need an estimate of the oblique geometry of \(K\) that is better than TDC's, and we do not have one.

---

## 9. Limitations

- *Scale.* Everything is small. The linear systems have at most eight states. The nonlinear results are one 321-parameter network and 4,600–43,000-parameter MLP Q-networks on classic control and MinAtar, where the reference architecture is a CNN. Most deep runs are 10,000 steps; only Acrobot, MountainCar and part of the Adam runs go to 100,000. The MinAtar CNN runs and the 1,000,000-step classic-control runs are specified (`code/n1_gpu_runs.py`, README) and not reported here.
- *Mechanism labels.* The labels (outward field, overshoot) are inferences from one product, one growth ratio and one step-size scaling, not from the eigenstructure of the full Jacobian, which we cannot compute for these networks. The quadratic threshold of 2 is exact only for full-batch gradient descent: Breakout dies at 1.1–1.8, near it but below. The MountainCar overshoot rests on two runs.
- *A statistic chosen after seeing data.* The pre-divergence window replaced the earlier growth-onset rule after the 10-step runs showed that rule to be resolution-dependent (Section 6.2). Both are reported, and the 10-step runs confirm the window statistic on Breakout, but the 1,000-step window and 100-step tail were not pre-registered.
- *Estimator noise.* Sharpness and \(\lambda_{\max}(S)\) are warm-started power-iteration estimates on one 256-transition batch. On Breakout the \(\lambda_{\max}(S)\) estimate is at noise level, so "positive in every run" is weakest there.
- *Adam.* The Adam runs use a single \(\beta, \epsilon\) setting, and "no overshoot" holds for lr \(\le 10^{-3}\) only. On Breakout and Space Invaders the \(|Q|\) peaks fall before the end of exploration (step 5,000), so there we cannot separate the step collapse from the change in data distribution as the cause of the decline; on CartPole the 100,000-step runs peak at steps 33,250 and 82,750 (medians), long after it. The 100,000-step Adam runs are measured every 500 steps, too coarse to resolve the last steps of the three CartPole blow-ups.
- *SD-TD.* Its three hyperparameters (\(k\), \(\eta\), \(\varepsilon\)) were fixed once and not swept. The Oja tracker needs the top eigengap of \(S\) to be resolvable from single transitions; the \(\alpha = 0.1\) divergences on Baird are where the explicit step outruns both the tracker and Proposition 1. The gradient-TD comparison uses a 20,000-step budget on which GTD2 and TDC have not converged. That flatters SD-TD's error numbers, which is why we print the zero-predictor baseline next to them. The anchored variant's 200,000-step check (Appendix F) is on Baird only, and the anchored comparison uses three seeds per cell. The oblique flip and the reference copy are negative results on our constructions, not proofs that no faster fixed-point-preserving spectral correction exists.
- *Scope.* The families that never diverged (self-loops, cycles at small steps, the random family at small steps) bound the scope. A claim that every off-policy backup has an unstable symmetric mode would be false. The claim we make is that *when* the explicit semi-gradient step diverged, its symmetric part was unstable, damping the positive modes removed that instability, and the failures that remained were explicit overshoot of a large negative eigenvalue. In networks, the two cases are told apart by the product of step and sharpness before the blow-up.

---

## 10. Conclusion

Off-policy TD diverges along its symmetric spectrum. That is Bendixson's inequality applied to the TD Jacobian, and it means that the rotation which makes semi-gradient TD "not a gradient" is never the cause of divergence and sometimes a brake on it. The sign of the symmetric spectrum is a necessary condition and a poor predictor, in 900 linear systems and in every measurable deep run. What distinguishes the ways a deep Q-network diverges is the learning rate times the sharpness of its TD loss before the blow-up. It is far below 2 on CartPole and Space Invaders, where \(|Q|\) grows for a long time and a smaller step only delays the blow-up. It is near 2 on Breakout and on the late MountainCar failures, where \(|Q|\) is flat and a smaller step prevents it. Adam's normalization removes the second mechanism at the steps we tried and slows the first into soft divergence, which on CartPole still ends in divergence by 100,000 steps. Damping the positive symmetric modes stabilizes every diverging linear system we constructed, can be done from single transitions at the cost of TD, partly transfers to networks, and is inactive when it is not needed. It also moves the fixed point by an amount we give in closed form, and the variant that repairs the fixed point inherits the speed of the convergent method it is anchored to. The spectral picture tells you where divergence is, how to stop it, and what stopping it costs; the sharpness measurement tells you which kind of divergence you have. Both are a few Jacobian-vector products away in any implementation.

---

## References

- Achiam, J., Knight, E., and Abbeel, P. (2019). Towards characterizing divergence in deep Q-learning. arXiv:1903.08894.
- Asadi, K., Sabach, S., Liu, Y., Gottesman, O., and Fakoor, R. (2023). TD convergence: An optimization perspective. *NeurIPS*.
- Baird, L. (1995). Residual algorithms: Reinforcement learning with function approximation. *ICML*.
- Bendixson, I. (1902). Sur les racines d'une équation fondamentale. *Acta Mathematica* 25.
- Bhandari, J., Russo, D., and Singal, R. (2018). A finite time analysis of temporal difference learning with linear function approximation. *COLT*.
- Cohen, J., Kaur, S., Li, Y., Kolter, J. Z., and Talwalkar, A. (2021). Gradient descent on neural networks typically occurs at the edge of stability. *ICLR*.
- Cohen, J. M., Ghorbani, B., Krishnan, S., Agarwal, N., Medapati, S., Badura, M., Suo, D., Cardoze, D., Nado, Z., Dahl, G. E., and Gilmer, J. (2022). Adaptive gradient methods at the edge of stability. arXiv:2207.14484.
- Ghosh, D. and Bellemare, M. G. (2020). Representations for stable off-policy reinforcement learning. *ICML*.
- Kolter, J. Z. (2011). The fixed points of off-policy TD. *NeurIPS*.
- Lyle, C., Rowland, M., and Dabney, W. (2022). Understanding and preventing capacity loss in reinforcement learning. *ICLR*.
- Lyle, C., Zheng, Z., Nikishin, E., Avila Pires, B., Pascanu, R., and Dabney, W. (2023). Understanding plasticity in neural networks. *ICML*.
- Oja, E. (1982). A simplified neuron model as a principal component analyzer. *Journal of Mathematical Biology* 15.
- Sutton, R. S. and Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press.
- Sutton, R. S., Maei, H. R., Precup, D., Bhatnagar, S., Silver, D., Szepesvári, C., and Wiewiora, E. (2009). Fast gradient-descent methods for temporal-difference learning with linear function approximation. *ICML*.
- Sutton, R. S., Mahmood, A. R., and White, M. (2016). An emphatic approach to the problem of off-policy temporal-difference learning. *JMLR* 17.
- Tsitsiklis, J. N. and Van Roy, B. (1997). An analysis of temporal-difference learning with function approximation. *IEEE Transactions on Automatic Control* 42.
- Van Hasselt, H., Doron, Y., Strub, F., Hessel, M., Sonnerat, N., and Modayil, J. (2018). Deep reinforcement learning and the deadly triad. arXiv:1812.02648.
- Young, K. and Tian, T. (2019). MinAtar: An Atari-inspired testbed for thorough and reproducible reinforcement learning experiments. arXiv:1903.03176.
- Zhang, S., Yao, H., and Whiteson, S. (2021). Breaking the deadly triad with a target network. *ICML*.

---

## Appendix A. Proofs and remarks

**A.1 Lemma 1 for the \(d_\mu\)-weighted inner product.** Tsitsiklis and Van Roy's on-policy argument is that \(K\) is negative definite in the inner product \(\langle u, v \rangle_{D} = u^\top \Phi^\top D_\mu \Phi v\). Lemma 1 holds in any inner product with \(S\) replaced by the symmetric part in that inner product. We use the Euclidean inner product throughout because SD-TD estimates \(S\) from samples, where the Euclidean symmetric part is the one with an unbiased rank-two estimator; the choice of inner product changes which matrix is called \(S\) but not the lemma.

**A.2 The numerical range remark after Lemma 1.** The set \(\{v^* K v : \|v\| = 1\}\) (numerical range) has real part exactly \([\lambda_{\min}(S), \lambda_{\max}(S)]\) and contains the spectrum. \(\lambda_{\max}(S) > 0\) says the numerical range reaches into the right half-plane; it does not say an eigenvalue does. The 186 systems of Section 4.3 are those where it does not.

**A.3 Proposition 1, tightness.** Equality in Proposition 1 requires a unit vector that is simultaneously a top eigenvector of \(S_\varepsilon\) (for the \(-2\alpha\varepsilon'\) term) and a top right-singular vector of \(K_\varepsilon\). Generically it is not tight; it is the bound we need, and it was never violated over 1,800 checks.

**A.4 Proposition 3 and ETD.** ETD's fixed point solves an emphasis-reweighted system \(K_M w + b_M = 0\). With full-rank features (Baird structure has \(d = n + 1 > n\)) both the TD and the emphatic fixed point are the exact value function, which is why ETD is exact on Baird structure in Section 7.2 whenever it converges. SD-TD's shift \(K_\varepsilon^{-1} D w^\ast\) is nonzero whenever \(D w^\ast \ne 0\), full-rank features or not.

**A.5 The anchored variant as a triangular system.** With \(w_{\mathrm{ref}}\) following TDC, the expected joint dynamics are \(\dot w_{\mathrm{ref}} = F(w_{\mathrm{ref}})\) (TDC's field, which does not involve \(w\)) and \(\dot w = Kw + b - D(w - w_{\mathrm{ref}}) = K_\varepsilon w + D w_{\mathrm{ref}} + b\). If \(w_{\mathrm{ref}} \to w^\ast\) then the second equation is a stable linear system (Proposition 1 or 2) driven by an input converging to \(D w^\ast\), so \(w \to -K_\varepsilon^{-1}(D w^\ast + b) = -K_\varepsilon^{-1}(D w^\ast - K w^\ast) = -K_\varepsilon^{-1}(-K_\varepsilon w^\ast) = w^\ast\). The rate along the damped modes is governed by the slower of \(\varepsilon'\) and TDC's rate; along the undamped modes it is TD(0)'s. The two-time-scale TDC analysis (Sutton et al., 2009) covers the sampled \(w_{\mathrm{ref}}\); we do not give a sampled proof for the joint system.

## Appendix B. System generators

All random draws use `numpy.random.default_rng` with the seeds in the scripts.

- **Baird (reward 0 / with rewards).** Features as in Section 5.1. Transitions: solid action to state 6, dashed uniform on states 0–5. Target solid w.p. 1, behavior solid w.p. \(1/7\). Rewards 0, or \(\mathcal N(0, 1) \times (1 - 0.99)\) per (state, action). \(\gamma = 0.99\). Initial weights \((1,1,1,1,1,1,10,1)\).
- **Baird structure.** \(n \in \{4,5,6,7\}\) states, features \(\mathcal N(0,1)^{n \times (n+1)}\); solid to the last state, dashed uniform on the rest; target solid, behavior solid w.p. \(1/n\); rewards \(\mathcal N(0,1) \times 0.01\); \(\gamma = 0.99\); initial weights \(\mathcal N(0, I)\). For Section 7 a draw is kept only if \(\rho(I + 0.05 K) > 1 + 10^{-8}\).
- **Random softmax.** \(n \in \{3, \ldots, 7\}\) states, dimension \(\in \{2, \ldots, n+1\}\), features \(\mathcal N(0,1)\), transitions softmax of \(\mathcal N(0,1)\) logits per (state, action), two actions, target \((0.95, 0.05)\), behavior \((0.05, 0.95)\), \(\gamma \in \{0.9, 0.99\}\), rewards \(\mathcal N(0,1)(1 - \gamma)\).
- **On-policy.** \(n \in \{4, \ldots, 8\}\), dimension \(\in \{2, \ldots, n-1\}\) (rank-deficient on purpose), transitions softmax of \(2\mathcal N(0,1)\), target = behavior = softmax of \(\mathcal N(0,1)\) per state, \(\gamma = 0.95\), rewards \(\mathcal N(0,1) \times 0.05\).
- **Cycles, self-loops, aliased** (Sections 4.3, 5.2, 5.3 only): as in `probes/push_further.py`.

Sampling (Section 7) draws \(s_0 \sim d_\mu\) and then 20,000 steps of the behavior chain; \(\rho = \pi(a|s)/\mu(a|s)\).

## Appendix C. Divergence fraction and median RMSVE by step size (Section 7.2)

Each cell is "fraction diverged / median tail RMSVE among non-diverged runs" (nan when all diverged). GTD2 and TDC at \(\beta = \alpha\).

| Family | Algorithm | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|---|---|---|
| Baird (reward 0) | TD | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – |
| | SD-TD | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 0 / 0.00 | 1.00 / – |
| | GTD2 | 0 / 1.93 | 0 / 1.93 | 0 / 1.92 | 0 / 1.91 | 1.00 / – | 1.00 / – |
| | TDC | 0 / 2.03 | 0 / 2.18 | 0 / 3.10 | 0 / 1.86 | 1.00 / – | 1.00 / – |
| | ETD | 0.67 / 330 | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – |
| Baird + rewards | TD | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – |
| | SD-TD | 0 / 0.87 | 0 / 0.87 | 0 / 0.87 | 0 / 0.87 | 0 / 0.87 | 1.00 / – |
| | GTD2 | 0 / 2.66 | 0 / 2.66 | 0 / 2.65 | 0 / 2.67 | 1.00 / – | 1.00 / – |
| | TDC | 0 / 2.66 | 0 / 2.73 | 0 / 2.68 | 0 / 2.80 | 1.00 / – | 1.00 / – |
| | ETD | 0.33 / 553 | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – | 1.00 / – |
| Baird structure | TD | 0.35 / 38.4 | 0.62 / 13.7 | 0.74 / 6.0 | 0.80 / 12.0 | 0.95 / 163 | 1.00 / – |
| | SD-TD | 0.05 / 0.71 | 0.10 / 0.55 | 0.10 / 0.56 | 0.15 / 0.73 | 0.57 / 0.28 | 0.95 / 0.28 |
| | GTD2 | 0 / 0.88 | 0 / 0.70 | 0.24 / 0.77 | 0.75 / 1.76 | 1.00 / – | 1.00 / – |
| | TDC | 0 / 0.75 | 0 / 0.76 | 0.03 / 0.79 | 0.25 / 0.82 | 0.87 / 1.90 | 1.00 / – |
| | ETD | 0.23 / 0.41 | 0.33 / 0.14 | 0.38 / 0.05 | 0.43 / 0.00 | 0.84 / 0.00 | 0.97 / 0.00 |
| Random softmax | TD | 0 / 0.30 | 0 / 0.31 | 0.20 / 0.36 | 0.70 / 0.53 | 1.00 / – | 1.00 / – |
| | SD-TD | 0 / 0.28 | 0 / 0.28 | 0.19 / 0.36 | 0.70 / 0.54 | 1.00 / – | 1.00 / – |
| | GTD2 | 0 / 0.49 | 0.31 / 0.59 | 0.76 / 0.58 | 0.95 / 8.19 | 1.00 / – | 1.00 / – |
| | TDC | 0 / 0.42 | 0 / 0.41 | 0.33 / 0.57 | 0.75 / 0.58 | 1.00 / – | 1.00 / – |
| | ETD | 0.31 / 1.17 | 0.51 / 2.20 | 0.74 / 2.87 | 0.97 / 5.01 | 1.00 / – | 1.00 / – |
| On-policy | TD | 0 / 0.24 | 0 / 0.25 | 0 / 0.23 | 0 / 0.21 | 0 / 0.21 | 0 / 0.21 |
| | SD-TD | 0 / 0.24 | 0 / 0.25 | 0 / 0.23 | 0 / 0.21 | 0 / 0.21 | 0 / 0.21 |
| | GTD2 | 0 / 0.34 | 0 / 0.28 | 0 / 0.22 | 0 / 0.25 | 0.03 / 0.25 | 0.35 / 0.19 |
| | TDC | 0 / 0.34 | 0 / 0.28 | 0 / 0.25 | 0 / 0.25 | 0 / 0.27 | 0.10 / 0.25 |
| | ETD | 0 / 0.21 | 0 / 0.21 | 0.34 / 0.24 | 0.70 / 0.21 | 0.91 / 0.41 | 1.00 / – |

The random-softmax family diverges for *every* method at \(\alpha \ge 0.05\), including SD-TD and TD(0), although the *expected* explicit step is stable at \(\alpha = 0.05\) on all 20 systems. This is the variance of the sampled update, not an outward expected field: the importance ratio reaches \(0.95/0.05 = 19\), so a single sampled step \(\alpha\rho\, x\,\delta x^\top\) can have norm well above 1. Damping the symmetric spectrum of the expected field does not and should not help there; it is the regime of step-size and variance control.

## Appendix D. Trajectories before divergence

Selected logged rows (every 100 steps), `results/cartpole_runs.json` and `results/deep_envs_runs.json` (seeds 0–4 on CartPole and 0–7 elsewhere, from the earlier draft; the per-seed lists below are for those seeds only, and Section 6 uses all 10–20). "lr·sh" is learning rate × sharpness; \(\hat\lambda\) is the tracked \(\lambda_{\max}(S)\) of the field.

**CartPole.**

| Config | step | mean \(|Q|\) | lr·sh | \(\hat\lambda\) | curl | \(\|\theta\|\) |
|---|---:|---:|---:|---:|---:|---:|
| lr \(10^{-3}\), seed 0 (NaN at 4,800) | 300 | 0.11 | 0.002 | 1.07 | 0.01 | 15.6 |
| | 1,000 | 1.76 | 0.003 | 1.54 | 0.01 | 15.8 |
| | 2,000 | 12.1 | 0.053 | 0.04 | 1.10 | 16.5 |
| | 3,000 | 16.6 | 0.064 | 0.01 | 0.18 | 17.4 |
| | 4,000 | 55.6 | 0.356 | 0.00 | 0.14 | 20.7 |
| | 4,500 | 91.9 | 0.797 | 0.24 | 0.17 | 23.6 |
| | 4,700 | 213 | 2.35 | 0.03 | 0.15 | 27.0 |
| lr \(3 \times 10^{-3}\), seed 0 (NaN at 1,600) | 300 | 0.27 | 0.007 | 1.04 | 0.00 | 15.6 |
| | 700 | 8.2 | 0.067 | 0.09 | 0.42 | 16.2 |
| | 1,000 | 13.1 | 0.142 | 0.01 | 0.33 | 16.9 |
| | 1,300 | 22.5 | 0.360 | 0.03 | 0.35 | 18.8 |
| | 1,500 | 65.6 | 1.09 | 0.00 | 0.33 | 21.8 |
| lr \(10^{-2}\), seed 0 (NaN at 700) | 300 | 0.97 | 0.027 | 1.00 | 0.00 | 15.7 |
| | 400 | 17.1 | 0.701 | 0.19 | 0.02 | 16.6 |
| | 600 | 38.3 | 2.16 | 0.02 | 0.28 | 19.9 |

In every case \(|Q|\) has grown by one to two orders of magnitude before lr·sh reaches 0.5. The first tracked \(\hat\lambda\) is near 1 in all configurations, including the stable ones; it is the tracked estimate on the first batch and decays as the network moves off initialization.

**MinAtar, last six measurements before divergence** (mean \(|Q|\) / lr·sh at each 100-step measurement).

| Config | Trajectory | NaN at |
|---|---|---:|
| Breakout, lr \(3 \times 10^{-2}\), seed 2 | 1.3/1.35, 2.4/1.84, 2.0/1.86, 2.2/1.88, 2.3/1.10, 4.3/2.67 | 1,800 |
| Breakout, lr \(3 \times 10^{-2}\), seed 1 | 2.2/1.48, 2.3/1.80, 3.4/2.25, 4.2/1.57, 3.7/1.94, 4.1/1.71 | 6,200 |
| Breakout, lr \(3 \times 10^{-2}\), seed 4 | 3.4/1.99, 2.0/1.24, 2.2/1.38, 2.8/1.77, 2.6/2.61, 4.1/2.38 | 7,500 |
| Breakout, lr \(3 \times 10^{-2}\), seed 0 | 3.0/3.01, 4.0/2.13, 3.9/1.48, 3.7/1.86, 3.2/1.65, 3.7/1.57 | 9,800 |
| Space Invaders, lr \(10^{-2}\), seed 0 | 0.54/0.09, 4.8/0.55 | 500 |
| Space Invaders, lr \(10^{-2}\), seed 3 | 0.22/0.03, 1.1/0.08, 6.4/0.59, 11/1.35 | 700 |
| Space Invaders, lr \(10^{-2}\), seed 7 | 5.4/0.51, 6.0/0.72, 6.6/0.86, 6.5/0.74, 9.5/1.12, 13/1.52 | 1,200 |
| Space Invaders, lr \(10^{-2}\), seed 2 | 5.9/0.50, 7.4/0.73, 6.7/0.53, 7.6/0.68, 8.2/1.57, 8.5/1.10 | 2,000 |

On Breakout, \(|Q|\) does not trend upward before the blow-up; lr·sh oscillates around 1.5–2.5 for thousands of steps and the run ends within 100–300 steps of a measurement above 2. On Space Invaders at lr \(10^{-2}\), \(|Q|\) grows by a factor of 5–20 over 200–400 steps while lr·sh rises from below 0.1 to above 1.

**Per-seed final returns (CartPole).** Target network 378, 354, 499, 439, 390; no-target \(\gamma = 0.9\) at lr \(3\times10^{-3}\): 471, 478, 500, 497, 433; SD-DQN \(k = 2\), lr \(3\times10^{-3}\): 217, 359, 185, 160, 242; SD-DQN \(k = 2\), lr \(10^{-3}\): 165, 224, 15, 154, 287; SD-DQN \(k = 1\), lr \(10^{-3}\): 70, 191, 229, 128, 74; SD-DQN \(k = 1\), lr \(3\times10^{-3}\): 223, (diverged), 258, 172, 134.

**Per-seed final mean \(|Q|\) (Acrobot and MountainCar, \(\gamma = 0.99\)).** Acrobot no target lr \(10^{-3}\): 52, 74, 74, 84, 93, 94, 95, 96; lr \(3 \times 10^{-3}\): 64, 73, 74, 82, 83, 89, 92, 93; target network: 28–37; SD-DQN \(k = 2\): 3.0, 3.2, 3.3, 3.6, 4.8, 4.9, 5.6, 11.3. MountainCar no target lr \(10^{-3}\): 78–95; lr \(3 \times 10^{-3}\): 77–94; target network: 32–35; SD-DQN \(k = 2\): 3.4, 4.7, 6.2, 7.0, 7.2, 9.5, 9.5, 15.1. Weight norms in the no-target runs end at 18.5–19.7 (initial ≈ 15.9): the values grow because the last layer learns the scale, not because the weights are blowing up.

## Appendix E. Hyperparameters

| Component | Setting |
|---|---|
| SD-TD | \(k = 2\), \(\eta = 0.02\), \(\varepsilon = 0.05\); modes initialized \(\mathcal N(0, I)\) normalized, \(\hat\lambda = 0\) |
| Anchored SD-TD | as SD-TD; \(w_{\mathrm{ref}}\) is a TDC iterate with \(\beta = \alpha\), initialized at \(w_0\), updated on the same transition before the SD-TD step |
| GTD2 / TDC | secondary weights initialized 0; \(\beta \in \{\alpha, 10\alpha\}\), better reported |
| ETD(0) | followon trace \(F_t = \gamma\rho_{t-1}F_{t-1} + 1\), interest 1, emphasis \(M_t = F_t\) |
| Linear runs | 20,000 transitions, 6 seeds (3 for the anchored comparison), \(\alpha \in \{0.002, 0.005, 0.01, 0.02, 0.05, 0.1\}\), divergence at \(\|w\| > 10^3(1 + \|v_\pi\|)\), tail = last 20% |
| Nonlinear Baird | SiLU MLP [8, 32, 1], 600 steps, lr \(\in \{0.01, 0.05\}\), 20 seeds; projection re-estimated every 50 steps with 12 power iterations; tracking: 2 warm-started iterations per step; damping margin 0.05 |
| Deep runs (all five environments) | SiLU MLP [obs, 64, 64, actions], buffer 20,000, batch 64, warm-up 256, \(\varepsilon\): 1.0 → 0.05 over 5,000 steps, 10,000 env steps, plain SGD; observation scales CartPole \((2.4, 3.0, 0.21, 3.0)\), Acrobot \((1,1,1,1,12.57,28.27)\), MountainCar \((1.2, 0.07)\), MinAtar none (binary); MinAtar sticky actions off, 1,000-step episode cap; SD-DQN: 1 warm-started shifted iteration per mode per step, \(\hat\lambda\) EMA 0.8/0.2, margin 0.05; measurements every 100 steps on a 256-batch; 3 curl probes; divergence at mean \(|Q| > 10^4\) or non-finite weights; 10 seeds per configuration, 20 for the MinAtar no-target \(\gamma = 0.99\) and SD-DQN rows |
| 100,000-step runs | as above, \(\varepsilon\) still annealed over the first 5,000 steps; SGD on Acrobot/MountainCar (measurements every 100 steps); Adam on CartPole/Breakout/Space Invaders (every 500) |
| 10-step-resolution runs | as above, measurements every 10 steps; lr \(3 \times 10^{-2}\), no target; Space Invaders seeds 0–19, Breakout 0–9 |
| Adam | \(\beta = (0.9, 0.999)\), \(\epsilon = 10^{-8}\), bias-corrected, no weight decay; preconditioned sharpness by 10 power iterations from a random start on \(P^{-1/2}\operatorname{sym}(Dg)P^{-1/2}\), \(P = \operatorname{diag}(\sqrt{\hat v} + \epsilon)\); effective step = median of \(\mathrm{lr}/(\sqrt{\hat v} + \epsilon)\) over coordinates with \(\hat v > 0\) |
| Theory checks | 900 systems; \(\varepsilon = 0.05\); matrices with \(\|K_\varepsilon\| < 10^{-6}\) skipped |

## Appendix F. Fixed-point-preserving variants: additional results

**F.1 Slow reference copy, joint-system stability.** Joint linear system \(\dot w = (K - D)w + D\bar w + b\), \(\dot{\bar w} = \tau(w - \bar w)\), stability by the eigenvalues of the \(2d \times 2d\) block matrix, and of its explicit Euler step at \(\alpha = 0.05\). "Diverging" counts systems whose undamped explicit step at \(\alpha = 0.05\) diverges.

| \(\tau\) | Baird structure (52 diverging) | Random (15) | Aliased (21) |
|---:|---:|---:|---:|
| 0.1 | 41 stable | 4 | 2 |
| 0.01 | 50 | 5 | 2 |
| 0.001 | 52 | 5 (6 for the explicit step) | 2 |

Sampled runs (20,000 steps, three seeds; RMSVE at the end): Baird with rewards, \(\alpha = 0.01\): SD-TD 0.279, 0.278, 0.277 (zero predictor 0.280); reference variant \(\tau = 0.01\): 1.59, 1.13, 1.00; \(\tau = 10^{-3}\): 11.0, 10.5, 9.6; \(\tau = 10^{-4}\): 10.5, 10.4, 10.3 (initial RMSVE 5.5). Baird-structure system 3 (\(\lambda_{\max}(S) = 0.68\), zero predictor 1.54): SD-TD 1.53, 1.52, 1.52; reference \(\tau = 0.01\), \(\alpha = 0.02\): 0.001, 0.001, 0.001 (converged to the true fixed point); system 1 (\(\lambda_{\max}(S) = 1.12\)): both variants diverged at \(\alpha = 0.005\) on all seeds.

**F.2 Anchored variant at 200,000 transitions.** TDC, SD-TD, and anchored SD-TD on Baird (reward 0) and one Baird-with-rewards draw, \(\alpha \in \{0.005, 0.02\}\), two seeds, RMSVE logged every 2,000 steps. Raw numbers in `results/anchor_long.txt` (`n1_anchor_long.py`).

| System | \(\alpha\) | seed | TDC at 20k / 100k / 198k | Anchored SD-TD at 20k / 100k / 198k | SD-TD |
|---|---:|---:|---|---|---|
| Baird, reward 0 | 0.005 | 0 | 2.17 / 2.13 / 2.11 | 2.16 / 2.13 / 2.11 | 0.000 |
| | 0.005 | 1 | 1.25 / 1.23 / 1.14 | 1.24 / 1.23 / 1.13 | 0.000 |
| | 0.02 | 0 | 0.59 / 0.54 / 0.47 | 0.59 / 0.54 / 0.47 | 0.000 |
| | 0.02 | 1 | 12.1 / 13.5 / 10.8 | 12.1 / 13.4 / 10.7 | 0.000 |
| Baird + rewards (zero pred. 0.104) | 0.005 | 0 | 2.06 / 2.03 / 2.01 | 2.05 / 2.03 / 2.01 | 0.104 |
| | 0.005 | 1 | 1.15 / 1.13 / 1.04 | 1.14 / 1.12 / 1.03 | 0.104 |
| | 0.02 | 0 | 0.69 / 0.63 / 0.55 | 0.69 / 0.63 / 0.55 | 0.103 |
| | 0.02 | 1 | 12.0 / 13.4 / 10.7 | 12.0 / 13.3 / 10.6 | 0.103 |

Initial RMSVE 5.3 (reward 0) and 5.2 (with rewards). Over 200,000 transitions TDC and the anchored variant never differ by more than 0.02; both are still far from the fixed point at \(\alpha = 0.005\), and one seed at \(\alpha = 0.02\) sits at RMSVE 11–13 for the whole run (TDC's slow mode on Baird's features, inherited by the anchored variant). Plain SD-TD is at the zero-predictor level from 20,000 steps on.

## Appendix G. Additional expected-update results from the earlier draft

- **Skew scaling on Baird.** Largest real part of \(S + \beta A\): \(\beta = 0\): 1.021; \(\beta = 1\): 0.239; \(\beta = 1.5\): 0.131. Decreasing in \(\beta\) over the range we scanned and never negative. Lemma 1 bounds this quantity above by \(\lambda_{\max}(S) = 1.021\) for every \(\beta\); it gives no lower bound, and we did not find a \(\beta\) at which the real part changed sign.
- **Adaptive freeze.** Freezing the target the first time the curl fraction exceeds 0.2 keeps the weights at norm 12.7 on all four seeds. It works because the frozen-target update is gradient descent on a quadratic.
- **Clip versus implicit on cycles at \(\alpha = 0.5\).** Clipping the eigenvalues of \(S_\varepsilon\) into \((-2/\alpha + \varepsilon, -\varepsilon)\) fixed 3 of 5 inspected cycle failures. Clipping the symmetric spectrum controls only the \(-2\alpha\varepsilon'\) term of Proposition 1, not the \(\alpha^2\|K_\varepsilon\|_2^2\) term, so it can fail when the skew part is large; we did not diagnose the two misses further. The implicit step fixed all 5.
- **Stable families.** Self-loops never diverged at either step size; cycles diverged only at \(\alpha = 0.5\), and all 12 were overshoot (fixed by the implicit step, not by damping).
