"""Markdown tables and headline numbers for the paper, read from the results files (nothing typed by hand).

    python code/s4_paper_tables.py            # writes results/paper_tables.md

Sections:
  A  fresh-run nulls (genuine disjoint pairings)
  B  fresh-run power rows with a detectable gap, enlarged Breakout pool and the original pool
  C  Proposition 2 against the data, grouped by data source
  D  Proposition 2, per-row detail
  E  Breakout pools: original (40/30/30 seeds) against the enlarged pool (100 per agent)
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
                out.append(f"| {name} | {s['data_mean']:+.3f} | {s['data_sd']:.3f} | {1 / s['data_sd']:.0f} | {kind} ({cap}) | {fmt_n(s, 't_fixed', cap)} | "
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
    old = pd.read_csv(PROJECT / "data" / "fresh" / "fresh_runs.csv")
    old = old[old["env"] == "breakout"]
    path = PROJECT / "data" / "fresh" / "fresh_runs_breakout100.csv"
    if not path.exists():
        return ["(enlarged pool not present)"]
    new = pd.read_csv(path)
    from scipy import stats

    out = ["| Agent | original pool: n, mean ± sd | enlarged pool: n, mean ± sd | same seeds 0–29: mean abs. score change | KS p (original vs enlarged) | mean train time (s) |",
           "|---|---|---|---:|---:|---:|"]
    for agent in ("dqn", "ddqn", "dqn_lr3e-4"):
        a = old[old["agent"] == agent].set_index("seed")["score"]
        b = new[new["agent"] == agent].set_index("seed")["score"]
        common = sorted(set(a.index) & set(b.index))
        change = float(np.mean(np.abs(a.loc[common].to_numpy() - b.loc[common].to_numpy())))
        ks = stats.ks_2samp(a.to_numpy(), b.to_numpy()).pvalue
        secs = new[new["agent"] == agent]["seconds"].mean()
        out.append(f"| {LABEL[agent]} | {len(a)}, {a.mean():.3f} ± {a.std():.3f} | {len(b)}, {b.mean():.3f} ± {b.std():.3f} | {change:.3f} | {ks:.2f} | {secs:.0f} |")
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
    (RES / "paper_tables.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
