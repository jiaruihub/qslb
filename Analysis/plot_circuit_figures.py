"""Render the three circuit figures from the fixed-request CircuitNoiseDense data."""
from __future__ import annotations

from collections import defaultdict
from itertools import product

from paper_io import arguments, read_csv, require
from paper_style import BLUE, RED, GREEN, GRAY, STYLE, panel_grid, export, mpl, plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import binomtest

SETTINGS = {64: (7, 0.50, 0.10), 128: (15, 0.25, 0.01)}
MEANS = (-0.5, 0.0, 0.5)
RATES = (0.0, 0.0001, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01)
LEVELS = [f"{1000*p:g}" for p in RATES]
COLORS = (BLUE, RED, GREEN)
NOISE = r"Two-qubit noise $p_2$ ($\times 10^{-3}$)"
STUDY = (
    "CircuitNoiseDense 2.1.0. Fixed, simulated QAE requests, with p1 = p2/10. "
    "Each configuration contains 2,000 complete estimates. Panels with M = 64 "
    "use 7 votes, epsilon = 0.50 and alpha = 0.10. Those with M = 128 use "
    "15 votes, epsilon = 0.25 and alpha = 0.01. "
)


def key(row):
    return int(row["M"]), float(row["mu"]), float(row["p2"])


def load_data(folder):
    observations = read_csv(folder, "dense-observations.csv")
    estimates = read_csv(folder, "dense-errors-summary.csv")
    obs = {key(r): r for r in observations}
    stats = {key(r): r for r in estimates}
    bins = defaultdict(list)
    for r in read_csv(folder, "dense-phase-bins.csv"):
        bins[key(r)].append(r)
    require(len(observations) == len(estimates) == 48 and
            set(obs) == set(stats) == set(bins) == set(product(SETTINGS, MEANS, RATES)),
            "Incomplete configuration grid")
    freq = {}
    for idx, r in obs.items():
        m, mu, p = idx
        votes = SETTINGS[m][0]
        s = stats[idx]
        rows = sorted(bins[idx], key=lambda b: int(b["k"]))
        require([int(b["k"]) for b in rows] == list(range(m)), f"Bin mismatch at {idx}")
        for b in (r, s, *rows):
            require(b["config_hash"] == r["config_hash"] and
                    (int(b["R"]), float(b["epsilon"]), float(b["alpha"])) == SETTINGS[m]
                    and np.isclose(float(b["p1"]), p/10, rtol=1e-12, atol=1e-16),
                    f"Setting mismatch at {idx}")
        require(int(r["median_n"]) == int(s["n"]) == 2000 and
                int(r["median_misses"]) == int(s["failures"]), f"Median mismatch at {idx}")
        counts = np.array([int(b["count"]) for b in rows])
        require(counts.sum() == int(r["vote_n"]) == 2000 * votes, f"Vote mismatch at {idx}")
        freq[idx] = counts / counts.sum()
        np.testing.assert_allclose(freq[idx], [float(b["frequency"]) for b in rows])
        pair = [int(r["bin_1"]), int(r["bin_2"])]
        require(pair == [int(obs[m, mu, 0][f"bin_{i}"]) for i in (1, 2)],
                "Inconsistent zero-noise reference")
        np.testing.assert_allclose(freq[idx][pair].sum(), float(r["pair_share"]))
        for outcome in ("vote", "median"):
            n, misses = (int(r[f"{outcome}_{k}"]) for k in ("n", "misses"))
            lo, hi = binomtest(misses, n).proportion_ci(0.95, method="exact")
            np.testing.assert_allclose(
                [misses/n, lo, hi],
                [float(r[f"{outcome}_{k}"]) for k in ("rate", "ci_low", "ci_high")],
                atol=1e-10,
            )
    return obs, freq, stats


def save(fig, args, stem, title, description):
    export(fig, args, stem, title, STUDY + description)


def by_setting(page_height):
    fig, axes = panel_grid([31.5, 193, 354.5], [156, 31.7], 144, 88.5, page_height)
    for i, (ax, (m, mu)) in enumerate(zip(axes, product(SETTINGS, MEANS))):
        ax.set_title(rf"({chr(97+i)}) $M={m},\ \ \mu={mu:g}$", pad=8.5)
    return fig, axes


def noise_ticks(ax):
    ax.set_xticks(np.arange(8), LEVELS)
    ax.set_xlim(-0.45, 7.45)


def phase(args, obs, freq):
    fig, axes = by_setting(289.03)
    # Pair two noise settings per hue, distinguishing them by dashes and fill.
    markers = "ooss^^DD"
    sizes = (4.35, 2.9, 3.6, 3.2, 3.65, 3.9, 3.1, 3.0)
    colors = (BLUE, GREEN, GRAY, RED)
    styles = []
    for j in range(len(LEVELS)):
        color = colors[j // 2]
        styles.append(dict(
            color=color, linewidth=0.86, linestyle=(0, (2.35, 1.2)) if j % 2 else "-",
            marker=markers[j], markersize=sizes[j],
            markeredgewidth=0.58 if j % 2 else 0.72,
            markerfacecolor=color if j % 2 else "white",
            markeredgecolor="white" if j % 2 else color,
        ))
    for i, (ax, (m, mu)) in enumerate(zip(axes, product(SETTINGS, MEANS))):
        r = obs[m, mu, 0]
        pair = [int(r["bin_1"]), int(r["bin_2"])]
        xpos = np.arange(m) / m
        for j, p in enumerate(RATES):
            y = 100 * freq[m, mu, p]
            ax.plot(xpos, y, markevery=pair, **styles[j], zorder=2)
        ax.set_xticks(np.arange(5)/4, ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_yticks(np.arange(0, 51, 10))
        ax.set_xlim(0, 1)
        ax.set_ylim(-1, 54)
        if i % 3 == 0:
            ax.set_ylabel("Observed frequency (%)")
    handles = [Line2D([], [], label=label, **style) for label, style in zip(LEVELS, styles)]
    fig.text(0.03, 0.965, NOISE, fontsize=9.5, va="center")
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.627, 0.965),
               ncol=8, handlelength=2.38, handletextpad=0.65, columnspacing=1.3,
               borderpad=0, borderaxespad=0)
    fig.supxlabel(r"Normalized phase bin $k/M$", y=0.008, fontsize=9.75)
    save(fig, args, "figure-i1", "Empirical phase distributions",
           "Each ordinate is the percentage of individual votes in a measured phase bin. "
           "Lines connect discrete bins without smoothing. Symbols mark the two most "
           "frequent bins at zero noise, held fixed within each panel.")


def error_series(ax, xs, rows, fields, color, marker, style, scale=1., hollow=False):
    mid, low, high = [scale * np.array([float(r[k]) for r in rows]) for k in fields]
    require(np.isfinite([low, mid, high]).all() and np.all(low <= mid) and np.all(mid <= high),
            f"Invalid interval for {fields[0]}")
    ax.errorbar(xs, mid, yerr=[mid - low, high - mid], color=color,
                linestyle=style, barsabove=True, linewidth=1.12, elinewidth=0.68, capsize=1.6, capthick=0.7,
                marker=marker, markersize=3.55, markeredgewidth=0.78,
                markerfacecolor="white" if hollow else color, zorder=3)


def median_detail(ax, rows, alpha):
    # Reserve space above the low-noise data for a view of the median estimates.
    zoom = ax.inset_axes([14 / 144, 53.5 / 88.5, 57 / 144, 33.8 / 88.5])
    mid, lo, hi = [100 * np.array([float(r[f"median_{k}"]) for r in rows[:5]])
                   for k in ("rate", "ci_low", "ci_high")]
    require(hi.max() <= 3, "Median detail exceeds its vertical scale")
    zoom.errorbar(np.arange(5), mid, yerr=[mid-lo, hi-mid], color=COLORS[1],
                  lw=0.95, barsabove=True, elinewidth=0.68, capsize=1.25, marker="s", ms=2.4, mew=0.78)
    if 100*alpha < 3:
        zoom.axhline(100*alpha, color=COLORS[2], ls=(0, (1, 2.1)), lw=1.05, zorder=1.8)
    zoom.set_xlim(-0.28, 4.28)
    zoom.set_xticks(np.arange(5), LEVELS[:5])
    zoom.set_ylim(-0.2, 3.1)
    zoom.set_yticks([0, 1, 2, 3])
    zoom.tick_params(labelsize=9, length=1.8, width=0.6, pad=1.0)


def misses(args, obs):
    fig, axes = by_setting(290.07)
    for i, (ax, (m, mu)) in enumerate(zip(axes, product(SETTINGS, MEANS))):
        rows = [obs[m, mu, p] for p in RATES]
        for j, tag in enumerate(("vote", "median")):
            fields = [f"{tag}_{k}" for k in ("rate", "ci_low", "ci_high")]
            error_series(ax, np.arange(8), rows, fields, COLORS[j], "os"[j],
                         ((0, (4.1, 2.1)), "-")[j], scale=100, hollow=j == 0)
        ax.axhline(100*SETTINGS[m][2], color=COLORS[2], ls=(0, (1, 2.1)), lw=1.05, zorder=2)
        median_detail(ax, rows, SETTINGS[m][2])
        noise_ticks(ax)
        ax.set_yticks(np.arange(0, 81, 20))
        ax.set_ylim(-4, 83)
        if i % 3 == 0:
            ax.set_ylabel("Miss rate (%)")
    handles = [
        Line2D([], [], color=COLORS[0], ls=(0, (4.1, 2.1)), lw=1.2, marker="o", markersize=4,
               markerfacecolor="white", label="Individual vote"),
        Line2D([], [], color=COLORS[1], lw=1.2, marker="s", markersize=4,
               label="Median estimate"),
        Line2D([], [], color=COLORS[2], lw=1.05, ls=(0, (1, 2.1)), label=r"Median target $\alpha$"),
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.972),
               ncol=3, columnspacing=3.05, handlelength=2.6, handletextpad=0.5,
               borderaxespad=0, borderpad=0)
    fig.supxlabel(NOISE, y=0.005, fontsize=9.75)
    save(fig, args, "figure-i2", "Observed miss rates",
           "A miss is an absolute error strictly greater than epsilon. Whiskers show "
           "pointwise 95% Clopper-Pearson intervals. The vote and median outcomes share "
           "observations. The dotted line marks the requested median failure probability. "
           "Insets show the median at the first five noise levels on a 0 to 3% scale. "
           "The eight noise settings are equally spaced categories.")


def accuracy(args, stats):
    fig, axes = panel_grid([40, 284], [176.4, 31.7], 212, 108.5, 332.19)
    styles = ("-", (0, (4, 2)), (0, (5, 1.65, 1.1, 1.65)))
    markers = ("o", "s", "D")
    for i, (ax, (metric, m)) in enumerate(zip(axes, product(("bias", "rmse"), SETTINGS))):
        r, eps, _ = SETTINGS[m]
        ax.set_title(rf"({chr(97+i)}) $M={m},\ \ R={r},\ \ \varepsilon={eps:.2f}$", pad=9.25)
        if metric == "bias":
            ax.set_ylim(-0.15, 0.15)
            ax.set_yticks(np.arange(-3, 4)/20)
            ax.axhline(0, color=GRAY, linewidth=0.65)
        else:
            ax.set_ylim(-0.018, 0.5)
            ax.set_yticks(np.arange(6)/10)
        noise_ticks(ax)
        if i % 2 == 0:
            ax.set_ylabel("Bias" if metric == "bias" else "RMSE")
            ax.yaxis.set_label_coords(-0.136, 0.5)

        for j, mu in enumerate(MEANS):
            rows = [stats[m, mu, p] for p in RATES]
            xs = np.arange(8) + (j - 1) * 0.18
            fields = [metric, metric+"_low", metric+"_high"]
            error_series(ax, xs, rows, fields, COLORS[j], markers[j], styles[j], hollow=True)
    handles = [
        Line2D([], [], color=COLORS[j], ls=styles[j], lw=1.2, marker=markers[j],
               markerfacecolor="white", markersize=4, label=rf"$\mu = {mu:g}$")
        for j, mu in enumerate(MEANS)
    ]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.975),
               ncol=3, columnspacing=3.8, handlelength=2.6, handletextpad=0.6,
               borderaxespad=0, borderpad=0)
    fig.supxlabel(NOISE, y=0.005, fontsize=9.75)
    save(fig, args, "figure-i3", "Bias and root mean squared error",
           "Mean signed error and root mean squared error of complete median estimates "
           "in reward units. Whiskers show pointwise 95% percentile bootstrap intervals "
           "from 4,000 resamples per configuration. Noise levels are equally spaced "
           "categories. Offsets of +/-0.18 separate markers within each category.")


def render_figures(args):
    observations, frequencies, estimates = load_data(args.data_dir)
    with plt.style.context("seaborn-v0_8-paper"), mpl.rc_context(
        {**STYLE, "svg.hashsalt": "circuit-dense-2.1.0", "lines.markeredgewidth": 0.85}
    ):
        phase(args, observations, frequencies)
        misses(args, observations)
        accuracy(args, estimates)
    print("Circuit figures verified against 1,056,000 votes and 96,000 estimates.")


if __name__ == "__main__":
    render_figures(arguments(__doc__))
