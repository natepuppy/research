"""Tests M1-M6 of results/minigrid/PREDICTIONS.md on the confirmation runs. Written before those runs.

    python code/confirm_minigrid.py            # reads conf10, conf12, long16 and the cross tags; writes results/minigrid/confirmation.md

The crossing() function (tests X1-X4 of the addendum) and the bootstrap intervals were added on 17 Dec 2026 while conf12
was running, after conf10's tests had been read. They add reported lines; no threshold of M1-M6 was changed.

The frozen fits are those of the 3-seed CPU runs (results/minigrid/analysis.txt, seeds 7000-7002).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_minigrid import RES, analyse, ols  # noqa: E402

FROZEN = {  # tag: (plain slope, plain intercept), (a, b, c) of a*law + b*K + c
    "conf10": ((1.129, 15177.0), (0.957, 2.92, 11986.0)),
    "conf12": ((1.244, 22686.0), (1.068, 3.81, 18597.0)),
}


def load(tag):
    rows = list(csv.DictReader(open(RES / tag / "runs.csv")))
    for r in rows:
        for k in r:
            if k not in ("lr", "reward", "obs"):
                r[k] = int(float(r[k]))
    return rows


def identity_r2(y, pred):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def verdict(ok):
    return "PASS" if ok else "FAIL"


def boot_fits(rows, cells, B=5000, seed=0):
    """95% percentile intervals for the fits on cell medians, resampling runs within each cell with replacement.
    Reported next to the tests; the tests themselves use the point estimates, as registered."""
    rng = np.random.default_rng(seed)
    post = {c: np.array([r["t_path"] - max(r["t_disc"], 0) for r in rows if (r["K"], r["n"]) == c], float) for c in cells}
    law = np.array([next(r["law"] for r in rows if (r["K"], r["n"]) == c) for c in cells], float)
    K = np.array([c[0] for c in cells], float)
    X2, X3 = np.column_stack([law, np.ones(len(cells))]), np.column_stack([law, K, np.ones(len(cells))])
    plain, three = [], []
    for _ in range(B):
        y = np.array([np.median(rng.choice(post[c], len(post[c]))) for c in cells])
        plain.append(np.linalg.lstsq(X2, y, rcond=None)[0])
        three.append(np.linalg.lstsq(X3, y, rcond=None)[0])
    q = lambda v: np.percentile(np.array(v), [2.5, 97.5], axis=0)
    return q(plain), q(three)


def room(tag, out):
    S, fits, D, size, _ = analyse(tag)
    rows = load(tag)
    c = [s for s in S if s["path_hit"] * 2 > s["seeds"]]
    law = np.array([s["law"] for s in c], float)
    K = np.array([s["K"] for s in c], float)
    y = np.array([s["path_post"] for s in c], float)
    res = {}
    out.append(f"## {tag}: {size}×{size}, D = {D}, {len(rows)} runs, {len(c)}/{len(S)} cells in the fits")
    out.append("")

    b, r2 = fits["path_post"]
    res["M1"] = 0.90 <= b[0] <= 1.45 and r2 >= 0.85
    out.append(f"- M1 {verdict(res['M1'])}: path front = {b[0]:.3f}·law + {b[1]:,.0f}, R² {r2:.3f} "
               "(needs slope in [0.90, 1.45], R² ≥ 0.85)")

    (ps, pi), (a, bk, cc) = FROZEN[tag]
    pred3, pred2 = a * law + bk * K + cc, ps * law + pi
    e3, e2 = np.median(np.abs(pred3 - y) / y), np.median(np.abs(pred2 - y) / y)
    r3, r2p = identity_r2(y, pred3), identity_r2(y, pred2)
    res["M2a"] = e3 <= 0.15 and r3 >= 0.85
    res["M2b"] = e3 < e2
    out.append(f"- M2 frozen three-term fit {verdict(res['M2a'])}: median |error| {100 * e3:.1f}%, identity R² {r3:.3f} "
               "(needs ≤ 15%, ≥ 0.85)")
    out.append(f"- M2 against the frozen plain fit {verdict(res['M2b'])}: plain fit median |error| {100 * e2:.1f}%, "
               f"identity R² {r2p:.3f} (three-term must be smaller)")

    X = np.column_stack([law, K, np.ones(len(c))])
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    rr = 1 - ((y - X @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    res["b"] = float(w[1])
    res["M3a"] = 1.5 <= w[1] <= 5.0
    out.append(f"- M3 {verdict(res['M3a'])}: refit {w[0]:.3f}·law + {w[1]:.2f}·K + {w[2]:,.0f}, R² {rr:.3f} "
               "(needs coefficient on K in [1.5, 5.0])")
    qp, q3 = boot_fits(rows, [(s["K"], s["n"]) for s in c])
    out.append(f"  reported, 95% bootstrap intervals (runs resampled within cells): plain slope [{qp[0, 0]:.3f}, {qp[1, 0]:.3f}], "
               f"intercept [{qp[0, 1]:,.0f}, {qp[1, 1]:,.0f}]; three-term law coefficient [{q3[0, 0]:.3f}, {q3[1, 0]:.3f}], "
               f"K coefficient [{q3[0, 1]:.2f}, {q3[1, 1]:.2f}], constant [{q3[0, 2]:,.0f}, {q3[1, 2]:,.0f}]")

    early = [r for r in rows if r["t_disc"] == 0]
    late = [r for r in rows if r["t_disc"] != 0]
    he, hl = sum(r["path_hit"] for r in early), sum(r["path_hit"] for r in late)
    res["M4a"] = len(early) > 0 and he / len(early) >= 0.95
    out.append(f"- M4 {verdict(res['M4a'])}: {he}/{len(early)} runs with the first reward during warm-up reached the start "
               f"(needs ≥ 95%); {hl}/{len(late)} of the others")
    res["late"] = (hl, len(late))

    if "greedy_post" in fits:
        gb, gr2 = fits["greedy_post"]
        res["M5a"] = gr2 < r2
        out.append(f"- M5 {verdict(res['M5a'])}: greedy success = {gb[0]:.3f}·law + {gb[1]:,.0f}, R² {gr2:.3f} "
                   f"(needs R² below the path front's {r2:.3f})")
    else:
        res["M5a"] = True
        out.append("- M5 PASS: greedy success arrived in too few cells to fit")
    both = [r for r in rows if r["greedy_hit"] and r["path_hit"]]
    res["greedy_first"] = (sum(r["t_greedy"] < r["t_path"] for r in both), len(both))
    out.append(f"  greedy success before the path front in {res['greedy_first'][0]}/{len(both)} runs where both arrived")
    out.append("")
    return res


def long16(tag, out):
    S, fits, D, size, _ = analyse(tag)
    rows = load(tag)
    hit = sum(r["path_hit"] for r in rows)
    maj = [s for s in S if s["path_hit"] * 2 > s["seeds"]]
    ok = hit * 2 < len(rows) and not maj
    out.append(f"## {tag}: {size}×{size}, D = {D}, {len(rows)} runs")
    out.append("")
    out.append(f"- M6 {verdict(ok)}: path front reached the start in {hit}/{len(rows)} runs; a majority of seeds arrived in "
               f"{len(maj)}/{len(S)} cells (needs fewer than half of the runs and no such cell)")
    for s in S:
        sel = [r for r in rows if (r["K"], r["n"]) == (s["K"], s["n"])]
        out.append(f"  K={s['K']} n={s['n']} law={s['law']}: arrived {s['path_hit']}/{s['seeds']}, final path fronts "
                   + ",".join(str(r["final_path_front"]) for r in sel) + f" of {D}, updates "
                   + ",".join(str(r["updates"]) for r in sel))
    if not ok and "path_post" in fits:
        b, r2 = fits["path_post"]
        out.append(f"- M1 applied to 16×16 {verdict(0.90 <= b[0] <= 1.60 and r2 >= 0.85)}: path front = {b[0]:.3f}·law + "
                   f"{b[1]:,.0f}, R² {r2:.3f} over {len(maj)} cells (needs slope in [0.90, 1.60], R² ≥ 0.85)")
    out.append("")
    return ok


def crossing(tag, out, last=False):
    """Tests X1-X4 of the addendum: rooms with walls."""
    S, fits, D, size, _ = analyse(tag)
    rows = load(tag)
    hit = sum(r["path_hit"] for r in rows)
    late = [r for r in rows if r["t_disc"] != 0]
    c = [s for s in S if s["path_hit"] * 2 > s["seeds"]]
    out.append(f"## {tag}: SimpleCrossing {size}×{size}, D = {D}, {len(rows)} runs, {len(c)}/{len(S)} cells in the fits")
    out.append("")
    out.append(f"- path front reached the start in {hit}/{len(rows)} runs; first reward after warm-up in {len(late)}/{len(rows)} runs, "
               f"of which {sum(r['path_hit'] for r in late)} reached the start")
    if last:
        ok = hit * 2 < len(rows)
        out.append(f"- X4 {verdict(ok)}: expected fewer than half of the runs to reach the start")
        lo, hi = 0.90, 1.60
        if ok or len(c) < 5:
            out.append("")
            return
    else:
        lo, hi = 0.90, 1.45
    if "path_post" not in fits:
        out.append("- X1 FAIL: too few cells arrived to fit")
        out.append("")
        return
    b, r2 = fits["path_post"]
    out.append(f"- X1 {verdict(lo <= b[0] <= hi and r2 >= 0.85)}: path front = {b[0]:.3f}·law + {b[1]:,.0f}, R² {r2:.3f} "
               f"(needs slope in [{lo:.2f}, {hi:.2f}], R² ≥ 0.85)")
    law = np.array([s["law"] for s in c], float)
    K = np.array([s["K"] for s in c], float)
    y = np.array([s["path_post"] for s in c], float)
    X = np.column_stack([law, K, np.ones(len(c))])
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    rr = 1 - ((y - X @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    if not last:
        out.append(f"- X2 {verdict(0.8 <= w[0] <= 1.2 and 1.5 <= w[1] <= 5.0)}: refit {w[0]:.3f}·law + {w[1]:.2f}·K + {w[2]:,.0f}, R² {rr:.3f} "
                   "(needs law coefficient in [0.8, 1.2] and K coefficient in [1.5, 5.0])")
    else:
        out.append(f"  reported: refit {w[0]:.3f}·law + {w[1]:.2f}·K + {w[2]:,.0f}, R² {rr:.3f}")
    qp, q3 = boot_fits(rows, [(s["K"], s["n"]) for s in c])
    out.append(f"  reported, 95% bootstrap intervals (runs resampled within cells): plain slope [{qp[0, 0]:.3f}, {qp[1, 0]:.3f}], "
               f"intercept [{qp[0, 1]:,.0f}, {qp[1, 1]:,.0f}]; three-term law coefficient [{q3[0, 0]:.3f}, {q3[1, 0]:.3f}], "
               f"K coefficient [{q3[0, 1]:.2f}, {q3[1, 1]:.2f}]")
    if not last:
        if "greedy_post" in fits:
            gb, gr2 = fits["greedy_post"]
            out.append(f"- X3 {verdict(gr2 < r2)}: greedy success = {gb[0]:.3f}·law + {gb[1]:,.0f}, R² {gr2:.3f} "
                       f"(needs R² below the path front's {r2:.3f})")
        else:
            out.append("- X3 PASS: greedy success arrived in too few cells to fit")
    both = [r for r in rows if r["greedy_hit"] and r["path_hit"]]
    out.append(f"  greedy success before the path front in {sum(r['t_greedy'] < r['t_path'] for r in both)}/{len(both)} runs where both "
               f"arrived; greedy success arrived in {sum(r['greedy_hit'] for r in rows)}/{len(rows)} runs")
    out.append("")


def main():
    out = ["# MiniGrid confirmation runs: tests of PREDICTIONS.md", ""]
    res = {}
    done = lambda tag: (RES / tag / "runs.csv").exists() and (RES / tag / "config.txt").exists()  # noqa: E731
    for tag in ("conf10", "conf12"):  # config.txt is written when a tag's runs are complete; partial tags are not read
        if done(tag):
            res[tag] = room(tag, out)
    if len(res) == 2:
        out.append("## Across the two rooms")
        out.append("")
        ok = res["conf12"]["b"] >= res["conf10"]["b"]
        out.append(f"- M3 {verdict(ok)}: coefficient on K {res['conf10']['b']:.2f} at 10×10 and {res['conf12']['b']:.2f} at 12×12 "
                   "(needs 12×12 ≥ 10×10)")
        hl, nl = res["conf12"]["late"]
        ok = nl == 0 or hl * 2 < nl
        out.append(f"- M4 {verdict(ok)}: 12×12 runs with the first reward after warm-up that reached the start: {hl}/{nl} "
                   "(needs fewer than half)")
        g = sum(res[t]["greedy_first"][0] for t in res)
        n = sum(res[t]["greedy_first"][1] for t in res)
        ok = n > 0 and 0.4 <= g / n <= 0.8
        out.append(f"- M5 {verdict(ok)}: greedy success preceded the path front in {g}/{n} runs ({100 * g / max(n, 1):.0f}%; needs 40–80%)")
        out.append("")
    if done("long16"):
        long16("long16", out)
    for tag in ("cross9n1", "cross9n2", "cross11n5"):
        if done(tag):
            crossing(tag, out, last=tag == "cross11n5")
    text = "\n".join(out) + "\n"
    (RES / "confirmation.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
