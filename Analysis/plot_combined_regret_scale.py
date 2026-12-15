"""Render the combined regret figure with normalized growth references.

The manuscript layout is specified in points at 72 points per inch.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from paper_io import arguments, read_csv, require
from paper_style import BLUE, RED, GREEN, GRAY, STYLE, export, mpl, plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.transforms import ScaledTranslation
import numpy as np

T = 10**16
GRID = np.array([0] + [i*10**j for j in range(16) for i in range(1, 10)] + [T], dtype=np.int64)
LEVELS = {"Sparsity": (1, 2, 4, 8), "Dimension": (16, 32, 64, 128, 256)}
GEOMETRIES = {"cube": ("Hypercube", "pb", 8), "ball": ("Euclidean Ball", "pdr", 10)}
LIMITS = (6e6, 2.8e13)
MAIN_TOP = 1.6e13
WIDTH, HEIGHT = 504, 240
DPI = 300
# Dash offsets let both classical methods show through when curves coincide.
STYLES = {
    "proposed": (BLUE, "-", "o", 2.85),
    "estc": (RED, (0, (4.4, 6)), "s", 4.55),
    "warm-popart": (GREEN, (4.6, (2.4, 1, 1, 6)), "D", 2.4),
}
PLOT_STYLE = {
    **STYLE, "axes.titlesize": 9.75, "axes.labelsize": 9.5,
    "axes.linewidth": 0.6, "axes.edgecolor": "black", "axes.labelcolor": "black",
    "legend.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "svg.hashsalt": "combined-regret-scale-210",
}
TITLE = "Cumulative regret by horizon, sparsity and dimension with growth references"
DESCRIPTION = (
    "Means of cumulative pseudo-regret over 30 paired trials per geometry and setting. "
    "Blue denotes PB on the hypercube (top) and PDR on the Euclidean ball (bottom). "
    "The left column shows observed prefixes of Main runs with fixed total budget "
    "10^16. Both axes are linear through 1 and logarithmic above 1. Insets use "
    "linear axes. Other columns show final regret at 10^16 queries, with a "
    "doubling horizontal scale and a common base-10 logarithmic vertical scale. "
    "Bands and error bars extend one sample standard deviation on each side of "
    "each mean. Some bars are smaller than the markers. ESTC and Warm-PopArt "
    "nearly coincide in panel (e) and in the insets. All three studies retain "
    "independent samples at d = 64, s = 2. PB and PDR use ideal QAE. "
    "Gray dashes show s squared in (b), log d in (c), s in (e), and the square "
    "root of d in (f). Each guide is normalized to the first measured blue "
    "mean in its panel. The guides are illustrative. No slopes are fitted. "
    "The time trajectories in panels (a) and (d) carry no growth reference."
)


def load_data(folder):
    paths, trajectories, paired = defaultdict(list), {}, {}
    for r in read_csv(folder, "main-supplement-trajectory-source.csv"):
        require(int(r["n"]) == 30, "Unexpected trajectory sample size")
        paths[r["geometry"], r["method"]].append(r)
    for group, records in paths.items():
        require([int(r["t"]) for r in records] == GRID.tolist(), f"Grid mismatch for {group}")
        mu, sd, lo, hi = np.array([[float(r[k]) for r in records] for k in
                                   ("mean_regret", "sample_sd_ddof1", "mean_minus_sd", "mean_plus_sd")])
        np.testing.assert_allclose([mu-sd, mu+sd], [lo, hi], rtol=1e-13)
        require(np.isfinite([mu, sd, lo, hi]).all() and min(lo.min(), sd.min()) >= 0
                and hi.max() < MAIN_TOP, "Invalid or clipped trajectory")
        trajectories[group] = mu, sd

    def sweep_key(r):
        return r["study"], r["geometry"], int(r["d"]), int(r["s"]), r["method"]

    means, raw = {}, defaultdict(dict)
    for r in read_csv(folder, "sweep-means.csv"):
        k = sweep_key(r)
        require(k not in means and int(r["T"]) == T and int(r["n"]) == 30, str(k))
        means[k] = (float(r["mean_regret"]), float(r["sd_regret"]))
    for name in ("main-endpoint-source.csv", "sweep-endpoints.csv"):
        for r in read_csv(folder, name):
            main = "study" not in r
            k = ("Main", r["geometry"], 64, 2, r["method"]) if main else sweep_key(r)
            i = int(r["trial_id"])
            require(i not in raw[k] and int(r["T"]) == T, f"Duplicate or wrong budget for {k}")
            raw[k][i] = (r["instance_id"], float(r["endpoint_regret" if main else "regret"]))

    sweeps = defaultdict(list)
    for g, (_, method, _) in GEOMETRIES.items():
        settings = [("Main", 64, 2)] + [("Sparsity", 64, s) for s in LEVELS["Sparsity"]]
        settings += [("Dimension", d, 2) for d in LEVELS["Dimension"]]
        for study, d, s in settings:
            for m in (method, "estc", "warm-popart"):
                k = study, g, d, s, m
                require(sorted(raw[k]) == list(range(30)), f"Trial mismatch for {k}")
                ids, regrets = zip(*(raw[k][i] for i in range(30)))
                require(paired.setdefault(k[:-1], ids) == ids, f"Unpaired instances for {k}")
                if study == "Main":
                    mu, sd = [v[-1] for v in trajectories[g, m]]
                else:
                    mu, sd = means[k]
                    require(LIMITS[0] < mu-sd <= mu+sd < LIMITS[1], f"Invalid sweep range for {k}")
                    sweeps[study, g, m].append((mu, sd))
                np.testing.assert_allclose([mu, sd], [np.mean(regrets), np.std(regrets, ddof=1)],
                                           rtol=1e-12, atol=1e-8, err_msg=str(k))
    require((len(paths), len(means), len(raw), len(paired)) == (6, 54, 60, 20), "Unexpected coverage")
    return trajectories, sweeps


def log_labels(powers):
    return [rf"$10^{{{p}}}$" for p in powers]


def trajectory_lines(ax, data, g, limit=T):
    keep = GRID <= limit
    for j, (m, style) in enumerate(zip((GEOMETRIES[g][1], "estc", "warm-popart"), STYLES.values())):
        color, dash, _, _ = style
        mu, sd = [v[keep] for v in data[g, m]]
        require((mu+sd).max() < ax.get_ylim()[1], f"Clipping in {g}/{m}")
        ax.fill_between(GRID[keep], mu-sd, mu+sd, color=color, alpha=0.2, lw=0, zorder=2)
        ax.plot(GRID[keep], mu, color=color, ls=dash, lw=1.25 if limit == T else 1.05, zorder=j+3)
        if limit == T:
            # Stagger decade markers and keep them above all three trajectories.
            indices = [9*p + 1 for p in range(j + 1, 16, 3)]
            ax.scatter(GRID[indices], mu[indices], marker=style[2], s=style[3]**2,
                       edgecolors=color, facecolors="white" if j == 1 else color,
                       linewidths=0.79, zorder=6)


def horizon(ax, data, g):
    ax.set_xscale("symlog", linthresh=1, linscale=1, base=10)
    ax.set_yscale("symlog", linthresh=1, linscale=1, base=10)
    for axis, powers in ((ax.xaxis, (4, 8, 12, 16)), (ax.yaxis, (3, 6, 9, 12))):
        axis.set_ticks([0, 1] + [10**p for p in powers], ["0", "1"] + log_labels(powers))
    ax.set_xlim(0, T)
    ax.set_ylim(0, MAIN_TOP)
    # Separate the two lowest tick labels without moving the ticks or changing the scale.
    for label, delta in zip(ax.get_yticklabels()[:2], (-1.20, 1.50)):
        label.set_transform(label.get_transform() +
                            ScaledTranslation(0, delta/72, ax.figure.dpi_scale_trans))
    ax.set_ylabel(r"Cumulative regret $R$", labelpad=0.3)
    trajectory_lines(ax, data, g)

    # Keep the zoom and its labels below the main curves.
    zoom = ax.inset_axes([0.66, 0.165, 0.263, 0.282], zorder=1.9)
    p = GEOMETRIES[g][2]
    unit = 10**p
    ticks = [0, unit, 2*unit]
    labels = ["0", rf"$10^{{{p}}}$", rf"$2\times10^{{{p}}}$"]
    zoom.set_xticks(ticks, [labels[0], "", labels[2]])
    zoom.set_yticks(ticks, labels)
    zoom.set_xlim(0, 2*unit)
    zoom.set_ylim(0, 2.05*unit)
    zoom.tick_params(labelsize=9, pad=1.0, length=1.55, width=0.55)
    trajectory_lines(zoom, data, g, limit=2*unit)
    return zoom


def marker_style(style, index):
    color, dash, marker, size = style
    return dict(color=color, linestyle=dash, lw=1.22, marker=marker, ms=size,
                mew=0.79, mfc="white" if index == 1 else color)

# Normalize each reference curve at the first measured mean in its panel.
REFERENCES = {
    "b": (r"s^2", np.square),
    "c": (r"\log d", np.log),
    "e": (r"s", lambda s: s),
    "f": (r"\sqrt{d}", np.sqrt),
}
INK = GRAY
DASHES = (2.6, 1.95)  # physical lengths in points


def dashed(width):
    # Matplotlib scales dash lengths by line width. Match both strokes exactly.
    return dict(ls=(0, tuple(v / width for v in DASHES)), lw=width, dash_capstyle="butt")


def add_reference(ax, letter, x, means):
    label, func = REFERENCES[letter]
    anchor = float(means[0])
    grid = np.geomspace(x[0], x[-1], 201)
    values = anchor * func(grid) / func(float(x[0]))
    require(np.isclose(values[0], anchor, atol=0, rtol=1e-14), "Reference origin mismatch")
    require(LIMITS[0] < values.min() <= values.max() < LIMITS[1], "Reference out of bounds")
    # The white under-stroke is confined to each dash. Only the blue connector
    # is behind it. Every observed point and every error bar stays in front.
    ax.plot(grid, values, color="white", zorder=3.2, **dashed(1.19))
    ax.plot(grid, values, color=INK, zorder=3.3, **dashed(0.73))
    ax.annotate("$"+label+"$", xy=(x[-1], values[-1]), xycoords="data",
                xytext=(4.5, 0), textcoords="offset points", va="center", ha="left",
                fontsize=9, color=INK, zorder=5.0,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3))


def sweep(ax, data, g, study, letter):
    x = LEVELS[study]
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, [str(v) for v in x])
    # Reserve just enough space to print each guide name at its final height.
    last = 0.877 if study == "Sparsity" else 0.810
    xmin = x[0]/1.13
    ax.set_xlim(xmin, xmin * (x[-1]/xmin)**(1/last))
    ax.set_yscale("log", base=10)
    ax.set_yticks(10.**np.arange(7, 14), log_labels(range(7, 14)))
    ax.set_ylim(*LIMITS)
    proposed = GEOMETRIES[g][1]
    for j, (m, style) in enumerate(zip((proposed, "estc", "warm-popart"), STYLES.values())):
        mu, sd = np.array(data[study, g, m]).T
        if j == 0:
            ax.plot(x, mu, color=style[0], lw=1.15, zorder=3.0)
            add_reference(ax, letter, x, mu)
            marker = marker_style(style, j)
            marker["linestyle"] = "none"
            ax.plot(x, mu, **marker, zorder=3.6)
        else:
            ax.plot(x, mu, **marker_style(style, j), zorder=3+j)
        ax.errorbar(x, mu, yerr=sd, fmt="none", ecolor=style[0], elinewidth=0.65,
                    capthick=0.6, capsize=2.2 if j == 0 else 1, zorder=3.7+j)


def render(trajectories, sweeps):
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72))
    labels = ["PB (top) / PDR (bottom)", "ESTC", "Warm-PopArt"]
    handles = [Line2D([], [], **marker_style(style, j)) for j, style in enumerate(STYLES.values())]
    handles[2].set_linestyle((0, STYLES["warm-popart"][1][1]))
    labels.append("Growth reference")
    handles.append(Line2D([], [], color=INK, **dashed(0.73)))
    leg = fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.99),
                     handlelength=3.0, borderaxespad=0, borderpad=0, columnspacing=2.4,
                     handletextpad=0.65)
    # The extra width in the first column is reserved for the two linear insets.
    columns = [(37, 144), (211, 128), (368, 129)]
    fixed = [r"$d=64,\,s=2$", r"$d=64,\,T=10^{16}$", r"$s=2,\,T=10^{16}$"]
    names = [r"Horizon $T$", r"Sparsity $s$", r"Dimension $d$"]
    panels, insets = [], []
    for row, (g, (name, _, _)) in enumerate(GEOMETRIES.items()):
        for col, (left, w) in enumerate(columns):
            ax = fig.add_axes([left/WIDTH, (133.5 if row == 0 else 24.3)/HEIGHT, w/WIDTH, 76/HEIGHT])
            panels.append(ax)
            ax.tick_params(length=2, width=0.55, pad=1.5)
            if col == 0:
                insets.append(horizon(ax, trajectories, g))
            else:
                letter = chr(97+3*row+col)
                sweep(ax, sweeps, g, list(LEVELS)[col-1], letter)
            ax.set_title(f"({chr(97+3*row+col)}) {name} ({fixed[col]})", pad=3.5)
            if row == 1:
                ax.set_xlabel(names[col], labelpad=1.8)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
    fig.canvas.draw()
    return fig, panels, insets, leg


def check_layout(fig, panels, insets, leg):
    renderer = fig.canvas.get_renderer()
    boxes = [leg.get_window_extent(renderer)]
    for ax in panels + insets:
        labels = [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts,
                  *ax.get_xticklabels(), *ax.get_yticklabels()]
        boxes.extend(t.get_window_extent(renderer) for t in labels if t.get_visible() and t.get_text())
    require(all(fig.bbox.contains(b.x0, b.y0) and fig.bbox.contains(b.x1, b.y1) for b in boxes),
            "Text extends beyond the canvas")
    require(not any(a.overlaps(b) for a, b in combinations(boxes, 2)), "Overlapping text")
    # All data and their caps end to the left of the formula for each guide.
    guide_gaps = []
    for i, ax in enumerate(panels):
        if i in (0, 3):
            require(len(ax.lines) == 3 and not ax.texts, "Unexpected horizon overlay")
            continue
        require(len(ax.texts) == 1, "Expected one guide name per sweep")
        text = ax.texts[0]
        region = text.get_bbox_patch().get_window_extent(renderer)
        require(ax.bbox.contains(region.x1, region.y1) and ax.bbox.contains(region.x0, region.y0),
                "Guide name extends beyond plot")
        # The largest possible cap or half-marker width is below 2.75 pt.
        end = max(ax.transData.transform(line.get_xydata())[:, 0].max() for line in ax.lines)
        guide_gaps.append(float((region.x0 - end)*72/DPI - 2.75))
    require(len(guide_gaps) == 4 and min(guide_gaps) > 1, "Crowded reference name")
    clearances = []
    for parent, inset in zip(panels[::3], insets):
        # Bound the zoom, including its tick labels, against the lower SD envelope.
        rect = inset.get_tightbbox(renderer)
        for band in parent.collections:
            if not isinstance(band, mpl.collections.PolyCollection):
                continue
            vertices = band.get_transform().transform(band.get_paths()[0].vertices)
            xs = np.unique(vertices[:, 0])
            low = np.array([vertices[vertices[:, 0] == x, 1].min() for x in xs])
            require((np.diff(low) >= -1e-7).all() or (low[xs >= rect.x0] > rect.y1).all(),
                    "Band intersects inset")
            y = min(np.interp(rect.x0, xs, low), low[xs >= rect.x0].min())
            clearances.append((y-rect.y1)*72/DPI)
    require(len(clearances) == 6 and min(clearances) > 1.0, "Insufficient inset clearance")
    row_gap = min(t.get_window_extent(renderer).y0 for ax in panels[:3] for t in ax.get_xticklabels())
    row_gap -= max(ax.title.get_window_extent(renderer).y1 for ax in panels[3:])
    require(row_gap > 4*DPI/72, "Insufficient space between rows")


def render_figure(args):
    data = load_data(args.data_dir)
    with plt.style.context("seaborn-v0_8-paper"), mpl.rc_context(PLOT_STYLE):
        fig, panels, insets, leg = render(*data)
        check_layout(fig, panels, insets, leg)
        export(fig, args, "combined-regret-scale", TITLE, DESCRIPTION)
    print("Combined figure verified against 1,800 endpoints and six 146-point curves.")


if __name__ == "__main__":
    render_figure(arguments(__doc__))
