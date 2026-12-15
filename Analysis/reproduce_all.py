"""Rebuild five published figures and two LaTeX tables from nine processed CSVs."""
from __future__ import annotations

from paper_io import FILES, arguments, read_csv


def main():
    args = arguments(__doc__)
    # Verify every source before creating output, including alternative input directories.
    for name in FILES:
        read_csv(args.data_dir, name)

    from generate_tables import generate_tables
    from plot_combined_regret_scale import render_figure as combined_regret
    from plot_scale_comparison import render_figure as phase_comparison
    from plot_circuit_figures import render_figures as circuit_figures
    from paper_style import STYLE
    from matplotlib.font_manager import FontProperties

    face = FontProperties(family=STYLE["font.serif"]).get_name()
    print(f"Using {face} and STIX math.")
    combined_regret(args)
    phase_comparison(args)
    circuit_figures(args)
    generate_tables(args)
    print(f"Wrote paper outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
