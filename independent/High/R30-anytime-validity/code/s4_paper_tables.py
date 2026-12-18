"""Markdown tables and headline numbers for the paper, read from the results files (nothing typed by hand).

    python code/s4_paper_tables.py            # writes results/paper_tables.md

Sections:
  A  fresh-run nulls (genuine disjoint pairings)
  B  fresh-run power rows with a detectable gap, enlarged Breakout pool and the original pool
  C  Proposition 2 against the data, grouped by data source
  D  Proposition 2, per-row detail
  E  Breakout pools: original (40/30/30 seeds) against the enlarged pool (100 per agent)
  F  TD-MPC2 power rows, bound sweep, nulls; fresh bootstrap nulls
  G  every number quoted in the prose, with the rule that produced it
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RES = PROJECT / "results"
LABEL = {"dqn": "DQN", "ddqn": "Double DQN", "dqn_lr3e-4": r"lr \(3{\times}10^{-4}\)"}
ENV = {"cartpole": "CartPole", "acrobot": "Acrobot", "breakout": "Breakout", "space_invaders": "Space Invaders",
       "asterix": "Asterix", "freeway": "Freeway", "seaquest": "Seaquest"}


def fmt_n(s: dict, key: str, cap: int) -> str:
    n = s[key]["n80"]
    if n is not None:
        return str(n)
    rate = s[key].get("reject_rate", s[key].get("reject_rate_at_cap", 0.0))
    return f">{cap} ({rate:.0%})"


def hsd(s: dict) -> str:
    v = (s["bound"][1] - s["bound"][0]) / 2 / s["data_sd"]
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def load(name: str) -> dict:
    p = RES / name
    return {s["name"]: s for s in json.loads(p.read_text())["settings"]} if p.exists() else {}


def nulls_table(settings: dict) -> list[str]:
    out = ["| Null (pairs per path) | sd | peek t | Pocock | OBF | anytime t | betting | EB-CS | one-look t (\\(n = 10\\)) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for env in ENV:
        for agent in ("dqn", "ddqn"):
            s = settings.get(f"null_fresh_{env}_{agent}_genuine")
            if s is None:
                continue
            curve = s["t_fixed"]["reject_rate_curve"]
            out.append(f"| {ENV[env]}, {LABEL[agent]} ({s['cap']}) | {s['data_sd']:.3f} | {s['t_peek']['reject_rate']:.3f} | {s['gs_pocock']['reject_rate']:.3f} | "
                       f"{s['gs_obf']['reject_rate']:.3f} | {s['seq_t']['reject_rate']:.3f} | {s['bet_plugin']['reject_rate']:.3f} | {s['eb_cs']['reject_rate']:.3f} | {curve[9]:.3f} |")
    return out


def power_rows(settings: dict, envs: tuple[str, ...], pool_note: str = "") -> list[str]:
    out = []
    for env in envs:
        for left, right in (("dqn", "ddqn"), ("dqn", "dqn_lr3e-4"), ("ddqn", "dqn_lr3e-4")):
            g = settings.get(f"fresh_{env}_{left}_vs_{right}_genuine")
            b = settings.get(f"fresh_{env}_{left}_vs_{right}_bootstrap")
            if g is None or b is None:
                continue
            if g["t_fixed"]["n80"] is None and b["t_fixed"]["n80"] is None:
                continue
            for i, (s, kind) in enumerate(((g, "genuine"), (b, "bootstrap"))):
                cap = s["cap"]
                name = f"{ENV[env]}, {LABEL[left]} vs {LABEL[right]}{pool_note}" if i == 0 else ""
                out.append(f"| {name} | {s['data_mean']:+.3f} | {s['data_sd']:.3f} | {hsd(s)} | {kind} ({cap}) | {fmt_n(s, 't_fixed', cap)} | "
                           f"{fmt_n(s, 'gs_pocock', cap)} | {fmt_n(s, 'gs_obf', cap)} | {fmt_n(s, 'seq_t', cap)} | **{fmt_n(s, 'bet_plugin', cap)}** | "
                           f"{fmt_n(s, 'eb_cs', cap)} | {s['seq_t']['mean_n']:.0f} / {s['bet_plugin']['mean_n']:.0f} |")
    return out


def prop2_group(name: str) -> str:
    if name.startswith("beta"):
        return "synthetic beta"
    if name.startswith("bbf_vs") and "aggregate" in name:
        return "BBF aggregate (incl. bound sweep)"
    if name.startswith("bbf_vs"):
        return "BBF single game"
    if "subset5" in name:
        return "TD-MPC2 five-task slices"
    if name.startswith(("dmcontrol", "metaworld")):
        return "TD-MPC2 aggregate (incl. bound sweep)"
    if name.startswith("fresh"):
        return "fresh DQN (genuine and bootstrap)"
    return "other"


def prop2_tables(rows: list[dict]) -> tuple[list[str], list[str]]:
    main = [r for r in rows if r["file"] != "real_data_summary_pool_original.json"]
    groups: dict[str, list[dict]] = {}
    for r in main:
        groups.setdefault(prop2_group(r["name"]), []).append(r)
    out = ["| Data | settings | resolved | clip binds (resolved) | measured \\(\\ge\\) lower bound | first-passage within 10% | median under-prediction | lower bound > cap (unresolved) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for gname, g in groups.items():
        res = [r for r in g if r["measured_n80"] is not None]
        unres = [r for r in g if r["measured_n80"] is None]
        within = sum(abs(r["measured_n80"] - r["n_fp"]) <= 0.1 * r["measured_n80"] for r in res)
        med = np.median([(r["measured_n80"] - r["n_fp"]) / r["measured_n80"] for r in res]) if res else float("nan")
        out.append(f"| {gname} | {len(g)} | {len(res)} | {sum(r['binds'] for r in res)} | {sum(r['measured_n80'] >= r['n_lower'] for r in res)} | "
                   f"{within} | {med:.0%} | {sum(r['n_lower'] > r['cap'] for r in unres)} of {len(unres)} |")
    detail = ["| Setting | \\(\\delta\\) | sd | \\(h\\) | \\(\\lambda^\\ast\\) | \\(\\kappa\\) | \\(g/(c\\delta_u)\\) | leading term | lower bound | first-passage | measured | power bound at cap |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        tag = " (original pool)" if r["file"] == "real_data_summary_pool_original.json" else ""
        meas = str(r["measured_n80"]) if r["measured_n80"] is not None else f">{r['cap']} ({r['measured_reject_rate']:.0%})"
        detail.append(f"| {r['name']}{tag} | {r['delta']:.3f} | {r['sd']:.3f} | {r['h']:g} | {r['lambda_star']:.1f} | {r['kappa']:.2f} | {r['g_over_c_delta_u']:.2f} | "
                      f"{r['n_law']:.0f} | {r['n_lower']} | {r['n_fp']} | {meas} | {r['power_bound_at_cap']:.3f} |")
    return out, detail


def breakout_pools() -> list[str]:
    """The three Breakout pools: the first batch (40/30/30 seeds), the 100-seed pool trained run by run on CPU
    (s4_fresh_runs.py), and the 200-seed pool trained in batches on a GPU (s4_fresh_runs_gpu.py). The last two
    share seeds 0-99, the agents and the random streams, and differ in floating-point arithmetic."""
    from scipy import stats

    fresh = PROJECT / "data" / "fresh"
    old = pd.read_csv(fresh / "fresh_runs.csv")
    old = old[old["env"] == "breakout"]
    if not (fresh / "fresh_runs_breakout100.csv").exists():
        return ["(enlarged pool not present)"]
    cpu = pd.read_csv(fresh / "fresh_runs_breakout100.csv")
    cpu = cpu[cpu["env"] == "breakout"]

    def col(df, agent):
        return df[df["agent"] == agent].set_index("seed")["score"].sort_index()

    def desc(x):
        return f"{len(x)}, {x.mean():.3f} ± {x.std():.3f}"

    out = ["| Agent | original pool: n, mean ± sd | 100-seed pool (CPU, run by run): n, mean ± sd | same seeds 0–29: mean abs. score change | "
           "KS p (original vs 100-seed) | mean train time (s) |", "|---|---|---|---:|---:|---:|"]
    for agent in ("dqn", "ddqn", "dqn_lr3e-4"):
        a, b = col(old, agent), col(cpu, agent)
        common = sorted(set(a.index) & set(b.index))
        change = float(np.mean(np.abs(a.loc[common].to_numpy() - b.loc[common].to_numpy())))
        ks = stats.ks_2samp(a.to_numpy(), b.to_numpy()).pvalue
        secs = cpu[cpu["agent"] == agent]["seconds"].mean()
        out.append(f"| {LABEL[agent]} | {desc(a)} | {desc(b)} | {change:.3f} | {ks:.2f} | {secs:.0f} |")
    gpu_path = fresh / "fresh_runs_breakout200.csv"
    if gpu_path.exists():
        gpu = pd.read_csv(gpu_path)
        gpu = gpu[gpu["env"] == "breakout"]
        out += ["", "Batched GPU pool against the 100-seed CPU pool (same agents, seeds and random streams; floating-point arithmetic differs)", "",
                "| Agent | CPU pool: n, mean ± sd | GPU pool, seeds 0–99: n, mean ± sd | GPU pool, seeds 100–199: n, mean ± sd | "
                "seeds 0–99: mean abs. score change | KS p (CPU vs GPU, seeds 0–99) | KS p (GPU 0–99 vs GPU 100–199) | Welch t p (CPU vs GPU 0–99) |",
                "|---|---|---|---|---:|---:|---:|---:|"]
        for agent in ("dqn", "ddqn", "dqn_lr3e-4"):
            b, g = col(cpu, agent), col(gpu, agent)
            g1, g2 = g[g.index < 100], g[g.index >= 100]
            common = sorted(set(b.index) & set(g1.index))
            change = float(np.mean(np.abs(b.loc[common].to_numpy() - g1.loc[common].to_numpy()))) if common else float("nan")
            ks = stats.ks_2samp(b.to_numpy(), g1.to_numpy()).pvalue if len(g1) else float("nan")
            ks2 = stats.ks_2samp(g1.to_numpy(), g2.to_numpy()).pvalue if len(g1) and len(g2) else float("nan")
            tt = stats.ttest_ind(b.to_numpy(), g1.to_numpy(), equal_var=False).pvalue if len(g1) else float("nan")
            out.append(f"| {LABEL[agent]} | {desc(b)} | {desc(g1) if len(g1) else '–'} | {desc(g2) if len(g2) else '–'} | {change:.3f} | {ks:.2f} | {ks2:.2f} | {tt:.2f} |")
        out += ["", "Gaps between agents (mean score difference), CPU pool / GPU pool seeds 0–99 / GPU pool all seeds: "
                + "; ".join(f"{LABEL[l]} − {LABEL[r]}: {col(cpu, l).mean() - col(cpu, r).mean():+.3f} / "
                            f"{col(gpu, l)[col(gpu, l).index < 100].mean() - col(gpu, r)[col(gpu, r).index < 100].mean():+.3f} / "
                            f"{col(gpu, l).mean() - col(gpu, r).mean():+.3f}"
                            for l, r in (("dqn", "ddqn"), ("dqn", "dqn_lr3e-4"), ("ddqn", "dqn_lr3e-4")))]
    extra = fresh / "fresh_runs_minatar3_100.csv"
    if extra.exists():
        ex = pd.read_csv(extra)
        out += ["", "Additional MinAtar pools (batched GPU trainer)", "", "| Environment | Agent | n | mean ± sd | min | max |", "|---|---|---:|---|---:|---:|"]
        for env in sorted(ex["env"].unique()):
            for agent in ("dqn", "ddqn", "dqn_lr3e-4"):
                x = ex[(ex["env"] == env) & (ex["agent"] == agent)]["score"]
                if len(x):
                    out.append(f"| {ENV.get(env, env)} | {LABEL[agent]} | {len(x)} | {x.mean():.3f} ± {x.std():.3f} | {x.min():.3f} | {x.max():.3f} |")
    return out


TD_ROWS = [(f"{suite}_{l}_vs_{r}_{kind}", f"{'DMC' if suite == 'dmcontrol' else 'MW'}, {lab[l]} vs {lab[r]}{', 5-task slice' if kind == 'subset5' else ''}")
           for lab in [{"tdmpc2": "TD-MPC2", "dreamerv3": "DreamerV3", "sac": "SAC", "tdmpc": "TD-MPC"}]
           for kind in ("aggregate", "subset5")
           for suite in ("dmcontrol", "metaworld")
           for l, r in (("tdmpc2", "dreamerv3"), ("tdmpc2", "sac"), ("tdmpc2", "tdmpc"), ("dreamerv3", "sac"), ("tdmpc", "sac"))]


def tdmpc2_tables(settings: dict, prop2: dict) -> list[str]:
    out = ["| Suite, comparison | gap | sd | \\(h/\\mathrm{sd}\\) | one-look t | Pocock | OBF | anytime t | betting | EB-CS | Prop. 2 lower bound / first-passage | \\(\\mathbb E[n]\\): anytime t / betting |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for name, label in TD_ROWS:
        s = settings.get(name)
        if s is None:
            continue
        cap = s["cap"]
        p = prop2.get(name)
        p2 = f"{p['n_lower']} / {p['n_fp']}" if p else ""
        out.append(f"| {label} | {s['data_mean']:+.3f} | {s['data_sd']:.3f} | {hsd(s)} | {fmt_n(s, 't_fixed', cap)} | {fmt_n(s, 'gs_pocock', cap)} | "
                   f"{fmt_n(s, 'gs_obf', cap)} | {fmt_n(s, 'seq_t', cap)} | {fmt_n(s, 'bet_plugin', cap)} | {fmt_n(s, 'eb_cs', cap)} | {p2} | "
                   f"{s['seq_t']['mean_n']:.0f} / {s['bet_plugin']['mean_n']:.0f} |")
    out += ["", "Bound sweep (TD-MPC2 vs TD-MPC, aggregate): betting n80 and violation rate", "",
            "| Suite | h = 1 | 0.5 | 0.25 | 0.1 |", "|---|---|---|---|---|"]
    for suite in ("dmcontrol", "metaworld"):
        cells = []
        for half in ("", "_bound0.5", "_bound0.25", "_bound0.1"):
            s = settings.get(f"{suite}_tdmpc2_vs_tdmpc_aggregate{half}")
            cells.append(f"{fmt_n(s, 'bet_plugin', s['cap'])} ({s['violated_bound_rate']:.0%} violated)" if s else "")
        out.append(f"| {suite} | " + " | ".join(cells) + " |")
    out += ["", "TD-MPC2 nulls (1,000 paths, cap 200)", "",
            "| Null | sd | peek t | Pocock | OBF | anytime t | anytime t (g=0.3) | betting | EB-CS | one-look t (n=10) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in settings.items():
        if name.startswith("null_") and not name.startswith("null_fresh"):
            out.append(f"| {name} | {s['data_sd']:.3f} | {s['t_peek']['reject_rate']:.3f} | {s['gs_pocock']['reject_rate']:.3f} | {s['gs_obf']['reject_rate']:.3f} | "
                       f"{s['seq_t']['reject_rate']:.3f} | {s['seq_t_narrow']['reject_rate']:.3f} | {s['bet_plugin']['reject_rate']:.3f} | {s['eb_cs']['reject_rate']:.3f} | "
                       f"{s['t_fixed']['reject_rate_curve'][9]:.3f} |")
    boot = [s for n, s in settings.items() if n.startswith("null_fresh") and n.endswith("bootstrap")]
    if boot:
        rng = lambda k: f"{min(s[k]['reject_rate'] for s in boot):.3f}–{max(s[k]['reject_rate'] for s in boot):.3f}"  # noqa: E731
        out += ["", "Bootstrap nulls on the fresh pools (DQN vs itself, cap 200): " + ", ".join(f"{k} {rng(k)}" for k in ("t_peek", "gs_pocock", "gs_obf", "seq_t", "bet_plugin", "eb_cs"))]
    return out


def span(values, fmt: str = "{:.0f}") -> str:
    values = [v for v in values if v is not None]
    lo, hi = min(values), max(values)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)}–{fmt.format(hi)}"


def quoted_numbers(settings: dict, rows: list[dict]) -> list[str]:
    """Every number the paper's prose quotes, with the rule that produced it."""
    main = [r for r in rows if r["file"] == "real_data_summary.json" or r["file"] == "extensions_summary.json"]
    by = {r["name"]: r for r in main}
    res = [r for r in main if r["measured_n80"] is not None]
    unres = [r for r in main if r["measured_n80"] is None]
    q: list[tuple[str, str, str]] = []
    add = lambda k, v, how: q.append((k, v, how))  # noqa: E731

    add("P2_RESOLVED", str(len(res)), "power settings where the betting test reaches 80% power within its cap")
    add("P2_BINDS_RESOLVED", str(sum(r["binds"] for r in res)), "of those, clip binds (lambda* > c)")
    add("P2_UNRESOLVED", str(len(unres)), "unresolved power settings")
    add("P2_LB_VIOLATIONS", str(sum(r["measured_n80"] < r["n_lower"] for r in res)), "resolved settings with measured n80 below the lower bound")
    add("P2_LB_ABOVE_CAP", str(sum(r["n_lower"] > r["cap"] for r in unres)), "unresolved settings whose lower bound exceeds the cap")
    add("P2_POWER_ABOVE_BOUND", str(sum(r["measured_reject_rate"] > r["power_bound_at_cap"] + 0.03 for r in unres)),
        "unresolved settings rejecting more often at the cap than the part-3 bound allows (+0.03 Monte Carlo slack)")
    add("P2_LAMSTAR_RANGE", span([r["lambda_star"] for r in res], "{:.1f}"), "lambda* = |delta_u|/m2 over resolved settings")
    small = [r for r in res if r["kappa"] < 0.1]
    add("P2_LAW_SMALLKAPPA", f"{max((r['measured_n80'] - r['n_law']) / r['measured_n80'] for r in small):.0%}",
        f"max relative under-prediction of the leading term n0 on the {len(small)} resolved settings with kappa < 0.1")
    add("P2_LAW_MAXRATIO", f"{max(r['measured_n80'] / r['n_law'] for r in res):.1f}", "max measured / n0 over resolved settings")
    add("P2_LOWER_LOOSE", f"{max(r['measured_n80'] / r['n_lower'] for r in res):.1f}", "max measured / lower bound over resolved settings")
    strong = [r for r in res if r["delta_over_sd"] >= 1.0]
    weak = [r for r in res if r["delta_over_sd"] < 1.0]
    add("P2_FP_STRONG_ROWS", str(len(strong)), "resolved settings with |delta|/sd >= 1")
    add("P2_FP_STRONG_MAXSEEDS", str(max(abs(r["measured_n80"] - r["n_fp"]) for r in strong)), "max |measured - first-passage| on those, seeds")
    add("P2_FP_STRONG_WITHIN10", str(sum(abs(r["measured_n80"] - r["n_fp"]) <= 0.1 * r["measured_n80"] for r in strong)), "of those, within 10%")
    add("P2_FP_STRONG_MED", f"{np.median([r['measured_n80'] - r['n_fp'] for r in strong]):.0f}", "median measured - first-passage on those, seeds")
    add("P2_FP_WEAK_ROWS", str(len(weak)), "resolved settings with |delta|/sd < 1")
    add("P2_FP_WEAK_MED", f"{np.median([(r['measured_n80'] - r['n_fp']) / r['measured_n80'] for r in weak]):.0%}",
        "median relative under-prediction of first-passage on those")
    add("P2_FP_WEAK_MAX", f"{max((r['measured_n80'] - r['n_fp']) / r['measured_n80'] for r in weak):.0%}", "max relative under-prediction on those")
    td = [r for r in res if r["name"].startswith(("dmcontrol", "metaworld")) and r["name"].endswith("aggregate")]
    add("P2_TD_GAP", span([r["measured_n80"] - r["n_lower"] for r in td]), "TD-MPC2 aggregates, h = 1: measured - lower bound, seeds")
    add("P2_TD_FP_GAP", span([r["measured_n80"] - r["n_fp"] for r in td]), "TD-MPC2 aggregates, h = 1: measured - first-passage, seeds")

    from scipy import stats as st
    c = 0.99 / 0.5
    const = 2.0 * np.log(20.0) / (c * (st.norm.isf(0.025) + st.norm.isf(0.2)) ** 2)
    add("P2_MULT_CONST", f"{const:.2f}", "2 log(1/alpha) / (c (z_{0.975} + z_{0.8})^2)")
    off = [r for r in res if r["t_n80"] is not None and r["t_n80"] >= 8 and r["h"] == 1.0]
    ratio = {r["name"]: (r["measured_n80"] / r["t_n80"]) / (const * r["h_over_sd"] * r["delta_over_sd"]) for r in off}
    off_small = [r for r in off if r["kappa"] < 0.1]
    add("P2_MULT_ROWS_SMALLKAPPA", str(len(off_small)), "settings with one-look t n80 >= 8, h = 1, kappa < 0.1")
    add("P2_MULT_SMALLKAPPA", span([ratio[r["name"]] for r in off_small], "{:.2f}"), "measured / predicted multiplier on those")
    add("P2_MULT_ROWS", str(len(off)), "settings with one-look t n80 >= 8, h = 1")
    add("P2_MULT_MAX", f"{max(ratio.values()):.1f}", "max measured / predicted multiplier on those")
    sweep = ["", "_bound0.5", "_bound0.25", "_bound0.1", "_bound0.05"]
    add("SWEEP_FP", " / ".join(str(by[f"bbf_vs_RR2_BBF-SPR_aggregate{s}"]["n_fp"]) for s in sweep), "BBF-SPR aggregate bound sweep, first-passage")
    add("SWEEP_LOWER", " / ".join(str(by[f"bbf_vs_RR2_BBF-SPR_aggregate{s}"]["n_lower"]) for s in sweep), "BBF-SPR aggregate bound sweep, lower bound")

    nulls = [s for n, s in settings.items() if n.startswith("null_fresh") and n.endswith("genuine")]
    add("FRESH_NULLS", str(len(nulls)), "fresh genuine nulls")
    add("FRESH_NULL_PAIRS", span([s["cap"] for s in nulls]), "pairs per path")
    add("PEEK_FRESH", span([100 * s["t_peek"]["reject_rate"] for s in nulls]) + "%", "peeking t-test rejection, fresh genuine nulls")
    for k, lab in (("gs_pocock", "POCOCK"), ("gs_obf", "OBF"), ("seq_t", "SEQT"), ("bet_plugin", "BET"), ("eb_cs", "EB")):
        add(f"FRESH_NULL_{lab}", span([s[k]["reject_rate"] for s in nulls], "{:.3f}"), f"{k} rejection, fresh genuine nulls")
    add("FRESH_NULL_T10", span([s["t_fixed"]["reject_rate_curve"][9] for s in nulls], "{:.3f}"), "one-look t at n = 10, fresh genuine nulls")
    add("FRESH_NULL_SD", span([s["data_sd"] for s in nulls], "{:.3f}"), "sd, fresh genuine nulls")

    bo = [f"fresh_breakout_{a}_vs_dqn_lr3e-4_{k}" for a in ("dqn", "ddqn") for k in ("genuine", "bootstrap")]
    for k in ("genuine", "bootstrap"):
        ss = [settings[f"fresh_breakout_{a}_vs_dqn_lr3e-4_{k}"] for a in ("dqn", "ddqn")]
        K = k.upper()
        add(f"BO_{K}_BET", span([s["bet_plugin"]["n80"] for s in ss]), f"Breakout vs lr3e-4, {k}: betting n80")
        add(f"BO_{K}_T", span([s["t_fixed"]["n80"] for s in ss]), f"Breakout vs lr3e-4, {k}: one-look t n80")
        add(f"BO_{K}_SEQT", span([s["seq_t"]["n80"] for s in ss]), f"Breakout vs lr3e-4, {k}: anytime t n80")
        add(f"BO_{K}_POCOCK", span([s["gs_pocock"]["n80"] for s in ss]), f"Breakout vs lr3e-4, {k}: Pocock n80")
    add("BO_FP", span([by[n]["n_fp"] for n in bo if "genuine" in n]), "Breakout vs lr3e-4, genuine: first-passage")
    add("BO_LOWER", span([by[n]["n_lower"] for n in bo if "genuine" in n]), "Breakout vs lr3e-4, genuine: lower bound")
    add("BO_MULT_T", span([settings[n]["bet_plugin"]["n80"] / settings[n]["t_fixed"]["n80"] for n in bo if "genuine" in n], "{:.0f}"),
        "Breakout genuine betting / one-look t")
    add("BO_MULT_SEQT", span([settings[n]["bet_plugin"]["n80"] / settings[n]["seq_t"]["n80"] for n in bo if "genuine" in n], "{:.1f}"),
        "Breakout genuine betting / anytime t")
    add("BO_HSD", span([settings[n]["bound"][1] / settings[n]["data_sd"] for n in bo if "genuine" in n]), "Breakout genuine h/sd")
    add("BO_DSD", span([settings[n]["data_mean"] / settings[n]["data_sd"] for n in bo if "genuine" in n], "{:.1f}"), "Breakout genuine delta/sd")
    pairs = [(settings[n]["bet_plugin"]["n80"], settings[n.replace("genuine", "bootstrap")]["bet_plugin"]["n80"]) for n in bo if "genuine" in n]
    add("BO_GEN_BOOT_DIFF", span([abs(a - b) for a, b in pairs]), "Breakout betting n80, |genuine - bootstrap|, seeds")
    det = []
    for n, s in settings.items():
        if n.startswith("fresh_") and n.endswith("_genuine"):
            b = settings[n.replace("genuine", "bootstrap")]
            for k in ("t_fixed", "gs_pocock", "gs_obf", "seq_t", "bet_plugin"):
                if s[k]["n80"] is not None and b[k]["n80"] is not None:
                    det.append(abs(s[k]["n80"] - b[k]["n80"]))
    add("FRESH_GEN_BOOT_MAXDIFF", str(max(det)), "max |genuine - bootstrap| n80 over every test where both resolve, seeds")
    add("FRESH_GEN_BOOT_CELLS", str(len(det)), "number of (setting, test) cells compared")
    dd = [n for n in settings if n.startswith("fresh_breakout_dqn_vs_ddqn_genuine")]
    if dd:
        add("BO_DQN_DDQN_GAP", f"{settings[dd[0]]['data_mean']:+.3f}", "Breakout DQN vs DDQN gap (enlarged pool)")
        add("BO_DQN_DDQN_LOWER", str(by[dd[0]]["n_lower"]), "its Prop 2 lower bound")

    tda = [settings[n] for n, _ in TD_ROWS if n.endswith("aggregate") and n in settings]
    tds = [settings[n] for n, _ in TD_ROWS if n.endswith("subset5") and n in settings]
    for lab, group in (("TDA", tda), ("TDS", tds)):
        add(f"{lab}_GAP", span([abs(s["data_mean"]) for s in group], "{:.2f}"), f"{lab} |gap|")
        add(f"{lab}_SD", span([s["data_sd"] for s in group], "{:.3f}"), f"{lab} sd")
        add(f"{lab}_HSD", span([1 / s["data_sd"] for s in group]), f"{lab} h/sd")
        add(f"{lab}_T", span([s["t_fixed"]["n80"] for s in group]), f"{lab} one-look t n80")
        add(f"{lab}_SEQT", span([s["seq_t"]["n80"] for s in group]), f"{lab} anytime t n80")
        add(f"{lab}_BET", span([s["bet_plugin"]["n80"] for s in group]) + (" and >200" if any(s["bet_plugin"]["n80"] is None for s in group) else ""),
            f"{lab} betting n80")
        ok = [s for s in group if s["bet_plugin"]["n80"] is not None]
        add(f"{lab}_MULT_T", span([s["bet_plugin"]["n80"] / s["t_fixed"]["n80"] for s in ok]), f"{lab} betting / one-look t")
        add(f"{lab}_MULT_SEQT", span([s["bet_plugin"]["n80"] / s["seq_t"]["n80"] for s in ok]), f"{lab} betting / anytime t")
        add(f"{lab}_SEQT_OVER_T", span([s["seq_t"]["n80"] / s["t_fixed"]["n80"] for s in group if s["t_fixed"]["n80"]], "{:.1f}"), f"{lab} anytime t / one-look t")
    out = ["| key | value | rule |", "|---|---|---|"]
    out += [f"| {k} | {v} | {how} |" for k, v, how in q]
    return out


def main() -> None:
    enlarged = load("real_data_summary.json")
    original = load("real_data_summary_pool_original.json")
    lines = ["# Paper tables (generated by code/s4_paper_tables.py)", ""]
    lines += ["## A. Fresh-run exact nulls (enlarged Breakout pool)", ""] + nulls_table(enlarged) + [""]
    header = ["| Comparison | gap | sd | \\(h/\\mathrm{sd}\\) | stream (cap) | one-look t | Pocock | OBF | anytime t | betting | EB-CS | \\(\\mathbb E[n]\\): anytime t / betting |",
              "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    lines += ["## B. Fresh-run power rows with a detectable gap", ""] + header + power_rows(enlarged, tuple(ENV))
    if original:
        lines += power_rows(original, ("breakout",), pool_note=" (original pool)")
    lines += [""]
    p2 = RES / "prop2_check.json"
    if p2.exists():
        blob = json.loads(p2.read_text())
        grouped, detail = prop2_tables(blob["rows"])
        lines += ["## C. Proposition 2 against the data", ""] + grouped + ["", "Summary:", "", "```", json.dumps(blob["summary"], indent=1), "```", ""]
        lines += ["## D. Proposition 2, per row", ""] + detail + [""]
    lines += ["## E. Breakout pools", ""] + breakout_pools() + [""]
    prop2 = {}
    if p2.exists():
        prop2 = {r["name"]: r for r in json.loads(p2.read_text())["rows"] if r["file"] == "real_data_summary.json"}
    lines += ["## F. TD-MPC2 (DMControl and Meta-World)", ""] + tdmpc2_tables(enlarged, prop2) + [""]
    if p2.exists():
        lines += ["## G. Numbers quoted in the text", ""] + quoted_numbers(enlarged, json.loads(p2.read_text())["rows"]) + [""]
    (RES / "paper_tables.md").write_text("\n".join(lines), encoding="utf-8")
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
