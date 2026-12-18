"""Markdown tables for paper/paper_rlc.md, generated from the results files. Writes results/tables.md.

Run after code/analyse_gae_neural.py, code/analyse_dqn_cpu.py and code/analyse_minigrid.py.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
R19 = ROOT / "R19-gae-speed-limit" / "results" / "summary.csv"
LAMS = ["0.5", "0.8", "0.9", "0.95", "0.99", "1.0"]


def load(p):
    return list(csv.DictReader(open(p)))


def fmt(v):
    v = float(v)
    return f"{v:,.0f}" if v == int(v) else f"{v:,.1f}"


def encoding_table():
    results = ROOT / "R22-generalisation-hops" / "results"
    times = {(r["enc"], int(r["K"])): float(r["T_p"]) for r in load(results / "summary.csv")}
    # Table 2 reports the rate from the fit across K, not the per-cell estimate.
    rates = {r["enc"]: float(r["eta"]) for r in load(results / "fits.csv")}
    out = [r"| encoding | \(K = 50\) | \(K = 200\) | \(K = 800\) | hops per sync |",
           "|---|---:|---:|---:|---:|"]
    for enc, label in (("onehot", "one-hot"), ("random", "random"), ("thermo", "thermometer"), ("coord", "coordinate")):
        cells = " | ".join(fmt(times[enc, k]) for k in (50, 200, 800))
        out.append(f"| {label} | {cells} | {rates[enc]:.2f} |")
    return "\n".join(out)


def gae_table():
    r19 = load(R19)
    out = ["| critic | segment | measure | " + " | ".join(f"λ = {l}" for l in LAMS) + " |",
           "|---|---|---|" + "---:|" * len(LAMS)]
    for T, tname in (("0", "episode"), ("16", "16")):
        row = [r for r in r19 if r["D"] == "128" and r["T"] == T]
        vals = [next((r["t_V"] for r in row if float(r["lam"]) == float(l)), "") for l in LAMS]
        out.append(f"| exact (R19) | {tname} | value | " + " | ".join(fmt(v) for v in vals) + " |")
        for tag, name in (("strong", "16 epochs, lr 1e-3"), ("main", "4 epochs, lr 2.5e-4")):
            S = [s for s in load(RES / "gae_neural" / tag / "summary.csv") if s["D"] == "128" and s["T"] == T]
            for key, m in (("t_V", "value"), ("t_choice", "decision")):
                vals = [next(s[key] for s in S if float(s["lam"]) == float(l)) for l in LAMS]
                out.append(f"| {name} | {tname} | {m} | " + " | ".join(fmt(v) for v in vals) + " |")
    return "\n".join(out)


def dqn_table():
    rows = load(RES / "dqn_cpu" / "runs.csv")
    fits = {(f["L"], f["kind"]): f for f in load(RES / "dqn_cpu" / "fits.csv")}
    out = ["| L | target | K = 50 / τ = 0.05 | K = 200 / τ = 0.01 | K = 800 / τ = 0.002 | slope (law) | R² | solved |",
           "|---|---|---:|---:|---:|---|---:|---:|"]
    for L in ("40", "80"):
        for kind, knobs, name in (("dqn", ["50", "200", "800"], "hard"), ("polyak", ["0.05", "0.01", "0.002"], "Polyak")):
            cells = []
            for k in knobs:
                T = [float(r["T"]) for r in rows if r["L"] == L and r["kind"] == kind and float(r["knob"]) == float(k)]
                x = float(k) if kind == "dqn" else 1 / float(k)
                cells.append(f"{np.median(T):,.0f} ({(int(L) - 1) * x:,.0f})")
            f = fits[(L, kind)]
            out.append(f"| {L} | {name} | " + " | ".join(cells)
                       + f" | {float(f['slope']):.1f} ({int(L) - 1}) | {float(f['r2']):.4f} | {f['n_solved']}/{f['n_runs']} |")
    return "\n".join(out)


def minigrid_table(tag):
    p = RES / "minigrid" / tag / "summary.csv"
    if not p.exists():
        return f"(no results for {tag})"
    S = load(p)
    out = ["| K | n | law | path front | start state | all-state front | greedy success |",
           "|---:|---:|---:|---:|---:|---:|---:|"]
    for s in S:
        cells = []
        for m in ("path", "start", "front", "greedy"):
            if int(s[m + "_hit"]) * 2 > int(s["seeds"]):
                cells.append(f"{float(s[m + '_post']):,.0f} ({s[m + '_hit']}/{s['seeds']})")
            else:
                cells.append(f"not reached ({s[m + '_hit']}/{s['seeds']})")
        out.append(f"| {s['K']} | {s['n']} | {int(s['law']):,} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def minigrid_sizes(tags):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from analyse_minigrid import analyse
    out = ["| room | D | runs | path front reached start | path-front fit on law | R² | post hoc a·law + b·K + c |",
           "|---|---:|---:|---:|---|---:|---|"]
    for tag in tags:
        if not (RES / "minigrid" / tag / "config.txt").exists():  # written when a tag's runs are complete
            continue
        S, fits, D, size, _ = analyse(tag)
        rows = list(csv.DictReader(open(RES / "minigrid" / tag / "runs.csv")))
        hit = sum(int(r["path_hit"]) for r in rows)
        if "path_post" in fits:
            b, r2 = fits["path_post"]
            c = [s for s in S if s["path_hit"] * 2 > s["seeds"]]
            X = np.column_stack([[s["law"] for s in c], [s["K"] for s in c], np.ones(len(c))])
            y = np.array([s["path_post"] for s in c])
            p, *_ = np.linalg.lstsq(X, y, rcond=None)
            fit, r2s, ph = f"{b[0]:.2f}·law + {b[1]:,.0f}", f"{r2:.2f}", f"{p[0]:.2f}·law + {p[1]:.2f}·K + {p[2]:,.0f}"
        else:
            fit, r2s, ph = "no cell arrived", "–", "–"
        out.append(f"| {size}×{size} ({tag}) | {D} | {len(rows)} | {hit}/{len(rows)} | {fit} | {r2s} | {ph} |")
    return "\n".join(out)


def main():
    parts = ["# Tables generated by code/make_tables.py", "",
             "## Fixed-dataset neural critic (R22), median updates (8 seeds)", "", encoding_table(), "",
             "## Neural GAE, D = 128, median iterations (8 seeds)", "", gae_table(), "",
             "## Online DQN corridor, CPU, one-hot, random resets, 8 seeds", "", dqn_table(), ""]
    mg = ("cpu8", "cpu8_mgreward", "cpu10", "cpu12", "cpu16", "cpu16_warm", "conf10", "conf12", "long16",
          "cross9n1", "cross9n2", "cross11n5")
    parts += ["## MiniGrid across rooms (binary reward unless tagged mgreward; conf and long: seeds 8000+; "
              "cross: SimpleCrossing layouts)", "", minigrid_sizes(mg), ""]
    for tag in [t for t in mg if (RES / "minigrid" / t / "summary.csv").exists() and (RES / "minigrid" / t / "config.txt").exists()]:
        parts += [f"## MiniGrid {tag}: median updates after the first reward (runs arrived)", "", minigrid_table(tag), ""]
    (RES / "tables.md").write_text("\n".join(parts), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
