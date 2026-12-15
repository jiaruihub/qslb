"""Render the paper's PDR refinement phase comparison from 30 Main trials."""
from __future__ import annotations

import math

from paper_io import arguments, read_csv
from paper_style import BLUE, RED, GREEN, STYLE, panel_grid, export, mpl, plt
from matplotlib.ticker import NullLocator
import numpy as np

PHASES = np.arange(7)
TRIALS = range(30)
PANELS = (
    ("queries", "(a) Queries per Phase", r"$N_k$", BLUE, "o"),
    ("gap", "(b) Regret per Query", r"$\Delta R_k / N_k$", RED, "s"),
    ("regret", "(c) Regret per Phase", r"$\Delta R_k$ (millions)", GREEN, "D"),
)
DESCRIPTION = (
    "PDR on the Euclidean ball in the 2.1.0 Main study with d = 64, s = 2 and "
    "T = 10^16. Each point is a mean over 30 trials. Shading extends one sample "
    "SD above and below each mean and may be narrower than the line. Regret "
    "denotes pseudo-regret. Each trial contributes its query count N_k, the "
    "ratio of phase regret to N_k, and its phase regret. Panels (a) and (b) use "
    "logarithmic scales. Panel (c) uses a linear scale in millions. Only phases "
    "0 through 6 were completed. Initialization and the truncated phase 7 are excluded."
)


def read_phases(folder):
    rows = read_csv(folder, "figure-h1-data.csv")
    table = {(int(r["trial_id"]), int(r["k"])): r for r in rows}
    if len(table) != len(rows) or set(table) != {(t, k) for t in TRIALS for k in range(8)}:
        raise ValueError("Expected one record per trial and phase, including phase 7")
    for t in TRIALS:
        trial = [table[t, k] for k in range(8)]
        for k, row in enumerate(trial):
            q, r = int(row["queries"]), float(row["regret"])
            if row["complete"] != str(k < 7) or float(row["rho"]) != 2**-k / 11:
                raise ValueError(f"Unexpected phase record for trial {t}, phase {k}")
            if q <= 0 or r <= 0 or not math.isclose(r / q, float(row["gap"]), rel_tol=1e-13):
                raise ValueError(f"Unexpected per-query regret for trial {t}, phase {k}")
        total = float(trial[0]["initialization_regret"]) + math.fsum(float(r["regret"]) for r in trial)
        if not math.isclose(total, float(trial[0]["terminal"]), rel_tol=1e-13):
            raise ValueError(f"The phase regrets do not add up for trial {t}")
    stats = {}
    for key, *_ in PANELS:
        values = np.array([[float(table[t, k][key]) for t in TRIALS] for k in PHASES])
        stats[key] = values.mean(axis=1), values.std(axis=1, ddof=1)
    return stats


def draw_panel(ax, panel, stats):
    key, title, ylabel, color, marker = panel
    scale = 1e6 if key == "regret" else 1
    mean, sd = (v / scale for v in stats[key])
    if key == "regret":
        ax.set_ylim(0, 40)
        ax.set_yticks([0, 10, 20, 30, 40])
    else:
        ax.set_yscale("log", base=10)
        powers, limits = ((range(12, 16), (2e11, 5.5e15)) if key == "queries"
                          else (range(-8, -3), (6e-9, 1.6e-4)))
        ax.set_yticks([10.**p for p in powers], [rf"$10^{{{p}}}$" for p in powers])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(*limits)
    low, high = ax.get_ylim()
    if (mean - sd).min() <= low or (mean + sd).max() >= high:
        raise ValueError(f"Uncertainty band would be clipped for {key}")
    ax.set_xlim(-0.35, 6.35)
    ax.set_xticks(PHASES)
    ax.set_xlabel(r"Phase $k$", labelpad=2.5)
    ax.set_ylabel(ylabel, labelpad=2.5)
    ax.fill_between(PHASES, mean - sd, mean + sd, color=color, alpha=0.21, linewidth=0)
    ax.plot(PHASES, mean, color=color, linewidth=1.24, marker=marker, markersize=3.9,
            markeredgewidth=0.95, markerfacecolor="white")


def phases(args, stats):
    fig, axes = panel_grid([41, 213.3, 379], [30], 120.5, 106, 172.8)
    factors = []
    subtitles = []
    for ax, panel in zip(axes, PANELS):
        draw_panel(ax, panel, stats)
        key, title, _, color, _ = panel
        means = stats[key][0]
        ratios = means[1:]/means[:-1]
        factor = float(np.exp(np.log(ratios).mean()))
        factors.append(factor)
        ax.set_title(title, pad=25)
        subtitles.append(ax.annotate(
            rf"{factor:.3f}$\times$ per phase", xy=(0.5, 1), xycoords="axes fraction",
            xytext=(0, 10), textcoords="offset points", ha="center", va="bottom",
            color=color, fontsize=9.5, annotation_clip=False,
        ))
    fig.canvas.draw()
    boxes = [label.get_window_extent() for label in subtitles]
    if np.ptp([box.y0 for box in boxes]) > 0.1:
        raise ValueError("Multiplier baselines differ")
    for ax, box in zip(axes, boxes):
        if not ax.bbox.y1 < box.y0 < box.y1 < ax.title.get_window_extent().y0:
            raise ValueError("Insufficient space for the multiplier")
        np.testing.assert_allclose(box.x0 + box.x1, ax.bbox.x0 + ax.bbox.x1, atol=0.1)
    desc = DESCRIPTION + (
        " The multiplier in each panel is the geometric mean of six successive ratios "
        "of the plotted phase means. It summarizes the observed data."
    )
    export(fig, args, "figure-h1-aligned", "PDR query counts and regret by phase", desc)
    print("PDR multipliers over seven completed phases:", ", ".join(f"{x:.3f}" for x in factors))


def render_figure(args):
    stats = read_phases(args.data_dir)
    with plt.style.context("seaborn-v0_8-paper"), mpl.rc_context(
        {**STYLE, "svg.hashsalt": "pdr-phase-2.1.0"}
    ):
        phases(args, stats)


if __name__ == "__main__":
    render_figure(arguments(__doc__))
