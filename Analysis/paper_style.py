"""Shared plotting style and deterministic exports for the manuscript figures."""
from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREEN, GRAY = "#21558c", "#9c302f", "#195b42", "#535d65"
INK = "#17191b"

# STIXGeneral ships with Matplotlib and has metrics close to Times New Roman.
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.labelpad": 2.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2.4,
    "ytick.major.pad": 2.4,
    "legend.fontsize": 9.25,
    "legend.labelcolor": INK,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.axisbelow": True,
    "axes.grid": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
    "path.simplify": False,
}


def panel_grid(lefts, bottoms, width, height, page_height):
    """Place axes in typographic points on a 7-inch-wide canvas."""
    fig = plt.figure(figsize=(7, page_height / 72))
    axes = [fig.add_axes([x / 504, y / page_height, width / 504, height / page_height])
            for y in bottoms for x in lefts]
    return fig, axes


def export(fig, args, stem, title, description, **options):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for fmt in args.formats:
            meta = {"Title": title, "Subject" if fmt == "pdf" else "Description": description}
            if fmt == "pdf":
                meta["CreationDate"] = None
            if fmt == "svg":
                meta["Date"] = None
            fig.savefig(args.output_dir / f"{stem}.{fmt}", metadata=meta, **options)
    finally:
        plt.close(fig)
