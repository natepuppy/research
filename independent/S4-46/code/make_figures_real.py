"""Figure 5: betting-test multiplier over the one-look t-test against h / sd, pooled over every real-data
power setting (BBF Atari-100k, TD-MPC2 DMControl and Meta-World, fresh DQN runs), plus the parametric
anytime e-process multiplier for reference, and Proposition 2's prediction (from results/prop2_check.json,
written by s4_prop2.py). Figure 6: Proposition 2 against the measured betting counts.

    python code/make_figures_real.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.colors  # noqa: F401
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent  # code/
PROJECT = HERE.parent
RES = PROJECT / "results"
FIG = PROJECT / "paper" / "figures"


def dataset_of(name: str) -> str | None:
    if name.startswith("null") or name.startswith("beta"):
        return None
    if name.startswith("bbf_vs") and "aggregate" in name and "bound" not in name:
        return "BBF aggregate (55 games)"
    if name.startswith("bbf_vs") and "aggregate" not in name:
        return "BBF single game"
    if name.startswith("dmcontrol") and "subset5" in name:
        return "DMControl, 5-task slice"
    if name.startswith("dmcontrol") and "bound" not in name:
        return "DMControl aggregate (39 tasks)"
    if name.startswith("metaworld") and "subset5" in name:
        return "Meta-World, 5-task slice"
    if name.startswith("metaworld") and "bound" not in name:
        return "Meta-World aggregate (50 tasks)"
    if name.startswith("fresh") and name.endswith("bootstrap"):
        return "fresh DQN runs (bootstrap pool)"
    return None


def main() -> None:
    settings = []
    for f in ("extensions_summary.json", "real_data_summary.json"):
        p = RES / f
        if p.exists():
            settings += json.load(open(p))["settings"]
    prop2 = {}
    if (RES / "prop2_check.json").exists():
        prop2 = {r["name"]: r for r in json.load(open(RES / "prop2_check.json"))["rows"] if r["file"] != "real_data_summary_pool_original.json"}
    markers = {"BBF aggregate (55 games)": "o", "BBF single game": "s", "DMControl aggregate (39 tasks)": "^", "DMControl, 5-task slice": "v",
               "Meta-World aggregate (50 tasks)": "D", "Meta-World, 5-task slice": "d", "fresh DQN runs (bootstrap pool)": "P"}
    colors = {k: c for k, c in zip(markers, plt.cm.tab10.colors)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    seen = set()
    for s in settings:
        ds = dataset_of(s["name"])
        if ds is None:
            continue
        t = s["t_fixed"]["n80"]
        b = s["bet_plugin"]["n80"]
        e = s["seq_t"]["n80"]
        if t is None or t == 0:
            continue
        h = (s["bound"][1] - s["bound"][0]) / 2
        ratio = h / s["data_sd"]
        lab = ds if ds not in seen else None
        seen.add(ds)
        if b is not None:
            axes[0].scatter(ratio, b / t, marker=markers[ds], color=colors[ds], s=36, label=lab, alpha=0.85)
        else:
            axes[0].scatter(ratio, 200 / t, marker=markers[ds], color=colors[ds], s=36, facecolors="none", alpha=0.85, label=lab)
        if e is not None:
            axes[1].scatter(ratio, e / t, marker=markers[ds], color=colors[ds], s=36, alpha=0.85, label=lab)
        # Proposition 2's first-passage prediction for the betting count, against the t-test's count.
        if s["name"] in prop2:
            axes[0].scatter(ratio, prop2[s["name"]]["n_fp"] / t, marker="_", color="k", s=40, alpha=0.5)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("declared half-width / sd of paired differences")
        ax.axhline(1, color="gray", lw=0.8, ls=":")
    axes[0].set_ylabel("n80 multiplier over one-look t-test")
    axes[0].set_title("anytime betting test (black ticks: Prop. 2 prediction;\nopen markers: not reached within 200 seeds, lower bound)", fontsize=9)
    axes[1].set_title("anytime t e-process", fontsize=9)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_multiplier_vs_ratio.png", dpi=150)
    print("wrote", FIG / "fig5_multiplier_vs_ratio.png")
    if prop2:
        prop2_figure(list(prop2.values()))
        regime_map(list(prop2.values()))


def regime_map(rows: list[dict]) -> None:
    """Figure 7: the regime map. Every real-data power setting at (h/sd, delta/sd), coloured by the betting
    test's n80 over the anytime t e-process's (settings whose declared bound was violated are left out); the curve is Proposition 2(1)'s clip-binding boundary
    h/sd = (c/2)(1 + r^2)/r with r = delta/sd; dotted lines are the leading-term multiplier over the
    one-look t-test, 0.39 (h/sd)(delta/sd), at 2x, 5x and 20x."""
    c = 1.98
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    pts = [r for r in rows if not r["name"].startswith("beta") and r.get("violated_bound_rate", 0.0) == 0.0]
    xs, ys, cs, filled = [], [], [], []
    for r in pts:
        e = r["seq_t_n80"]
        b = r["measured_n80"]
        if e is None:
            continue
        xs.append(r["h_over_sd"])
        ys.append(abs(r["delta_over_sd"]))
        cs.append((b if b is not None else r["cap"]) / e)
        filled.append(b is not None)
    xs, ys, cs, filled = map(np.asarray, (xs, ys, cs, filled))
    norm = matplotlib.colors.LogNorm(vmin=0.7, vmax=12)
    sc = ax.scatter(xs[filled], ys[filled], c=cs[filled], cmap="viridis", norm=norm, s=34, edgecolors="k", linewidths=0.4)
    ax.scatter(xs[~filled], ys[~filled], c=cs[~filled], cmap="viridis", norm=norm, s=34, marker="^", edgecolors="r", linewidths=0.8)
    r_grid = np.logspace(-1.3, 1.5, 200)
    ax.plot(c / 2 * (1 + r_grid**2) / r_grid, r_grid, color="k", lw=1.2, label="clip binds to the right (Prop. 2.1)")
    from scipy import stats

    const = 2 * np.log(20) / (c * (stats.norm.isf(0.025) + stats.norm.isf(0.2)) ** 2)
    for m in (2, 5, 20):
        ax.plot(m / (const * r_grid), r_grid, color="gray", lw=0.8, ls=":")
        x_lab = m / (const * 0.12)
        if x_lab < 150:
            ax.text(x_lab, 0.12, f"{m}x", fontsize=7, color="gray")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.5, 150)
    ax.set_ylim(0.08, 30)
    ax.set_xlabel("declared half-width / sd of paired differences  (h/sd)")
    ax.set_ylabel("standardized effect  |delta| / sd")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("betting n80 / anytime t n80")
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("regime map; triangles: betting test not resolved within the cap (ratio is a lower bound);\n"
                 "dotted: predicted betting / one-look t multiplier", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_regime_map.png", dpi=150)
    print("wrote", FIG / "fig7_regime_map.png")


def prop2_figure(rows: list[dict]) -> None:
    """Figure 6: Proposition 2 against every power setting. Left: measured betting n80 against the
    first-passage prediction (filled) and the Chebyshev-Doob lower bound (open). Right: the ratio of the
    measured count to the leading term 2h log(1/alpha)/(c delta), against kappa."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    strong = [r for r in rows if r["measured_n80"] is not None and r["delta_over_sd"] >= 1]
    weak = [r for r in rows if r["measured_n80"] is not None and r["delta_over_sd"] < 1]
    for group, color, lab in ((strong, "tab:blue", r"$\delta/\sigma \geq 1$"), (weak, "tab:orange", r"$\delta/\sigma < 1$")):
        meas = np.array([r["measured_n80"] for r in group])
        axes[0].scatter([r["n_fp"] for r in group], meas, color=color, s=24, label=f"first-passage prediction, {lab}")
        axes[0].scatter([r["n_lower"] for r in group], meas, facecolors="none", edgecolors=color, s=24, label=f"lower bound, {lab}")
        iid = [r for r in group if r["components"] == 1]
        axes[1].scatter([r["kappa"] for r in iid], np.array([r["measured_n80"] for r in iid]) / np.array([r["n_law"] for r in iid]), color=color, s=24, label=lab)
    lim = [4, 260]
    axes[0].plot(lim, lim, color="gray", lw=0.8, ls=":")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlim(lim)
    axes[0].set_ylim(lim)
    axes[0].set_xlabel("Proposition 2: predicted n80 (filled) or lower bound (open)")
    axes[0].set_ylabel("measured betting n80")
    axes[0].legend(fontsize=7, loc="upper left")
    axes[1].axhline(1, color="gray", lw=0.8, ls=":")
    axes[1].set_xscale("log")
    axes[1].xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].set_xticks([0.03, 0.1, 0.3, 1.0])
    axes[1].set_xlabel(r"$\kappa = (\sigma^2 + \delta^2) / (2 h \delta)$ (five-task slices omitted: mixtures)")
    axes[1].set_ylabel(r"measured n80 / $2h\log(1/\alpha)/(c\delta)$")
    axes[1].legend(fontsize=7, loc="upper left")
    axes[0].set_title("every resolved power setting; points left of the diagonal are under-predictions", fontsize=9)
    axes[1].set_title("the leading-term law is accurate when the clip binds hard (small kappa)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_prop2_check.png", dpi=150)
    print("wrote", FIG / "fig6_prop2_check.png")


if __name__ == "__main__":
    main()
