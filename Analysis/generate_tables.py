"""Generate Tables I.1 and J.1 as booktabs LaTeX fragments from processed CSVs."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean, stdev

from paper_io import arguments, read_csv, require, write_table

CAPTION = (
    "Logical resources for the binary reward source and QAE. Each complete estimate takes "
    "the median of $R$ votes. Depth is reported per vote and excludes measurement and reset."
)
SECTIONS = (
    ("Per vote", (
        (r"Phase bins $M$", "M"),
        ("Total qubits", "qubits"),
        ("Phase qubits", "phase_qubits"),
        ("Compiled depth", "compiled_depth_per_vote"),
        ("RZ gates", "rz_per_vote"),
        ("SX gates", "sx_per_vote"),
        ("X gates", "x_per_vote"),
        ("CX gates", "cx_per_vote"),
        ("Total basis gates", "basis_gates_per_vote"),
        (r"Source calls $2M-1$", "source_calls_per_vote"),
    )),
    ("Per complete estimate", (
        (r"Votes $R$", "votes_per_estimate"),
        ("CX gates", "cx_per_complete_estimate"),
        ("Total basis gates", "basis_gates_per_complete_estimate"),
        (r"Source calls $R(2M-1)$", "source_calls_per_estimate"),
    )),
)


def read_resources(folder):
    records = read_csv(folder, "qae-compiled-resources.csv")
    if [(float(r["epsilon"]), float(r["alpha"])) for r in records] != [(0.5, 0.1), (0.25, 0.01)]:
        raise ValueError("Unexpected request settings in the resource table")
    headings = [r"Request $(\varepsilon,\alpha)$"]
    columns = []
    for row in records:
        headings.append(f"$({float(row['epsilon']):.2f}, {float(row['alpha']):.2f})$")
        data = {k: int(v) for k, v in row.items() if k not in {"epsilon", "alpha"}}
        m, votes = data["M"], data["votes_per_estimate"]
        data["source_calls_per_vote"] = 2 * m - 1
        gates = sum(data[k + "_per_vote"] for k in ("rz", "sx", "x", "cx"))
        checks = (
            m == 2 ** data["phase_qubits"],
            data["qubits"] == data["phase_qubits"] + 1,
            gates == data["basis_gates_per_vote"],
            votes * gates == data["basis_gates_per_complete_estimate"],
            votes * data["cx_per_vote"] == data["cx_per_complete_estimate"],
            votes * data["source_calls_per_vote"] == data["source_calls_per_estimate"],
        )
        if not all(checks):
            raise ValueError("Inconsistent per-vote or complete-estimate resource counts")
        columns.append(data)
    sections = [(group, [[label, *(f"{c[key]:,}" for c in columns)] for label, key in fields])
                for group, fields in SECTIONS]
    return headings, sections


def resource_table(folder):
    headings, sections = read_resources(folder)
    # The active appendix already loads booktabs. Its own table counter sets the number.
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrr@{}}",
        r"\toprule",
        " & ".join(headings) + r" \\",
    ]
    for title, rows in sections:
        lines.extend([r"\midrule", rf"\multicolumn{{3}}{{@{{}}l}}{{\textit{{{title}}}}} \\"])
        lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        rf"\caption{{{CAPTION}}}",
        r"\label{tab:qae-resources}",
        r"\end{table}",
    ])
    return lines


def endpoint_table(folder):
    # Main, Sparsity and Dimension have separate samples at d = 64 and s = 2.
    values = defaultdict(dict)
    for name in ("main-endpoint-source.csv", "sweep-endpoints.csv"):
        for row in read_csv(folder, name):
            if row["method"] not in ("pb", "pdr"):
                continue
            key = (row.get("study", "Main"), int(row.get("d", 64)), int(row.get("s", 2)), row["method"])
            trial = int(row["trial_id"])
            require(int(row["T"]) == 10**16 and trial not in values[key], f"Invalid endpoint for {key}")
            values[key][trial] = float(row.get("endpoint_regret", row.get("regret")))

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}",
        r"\toprule",
        r"Study & $d$ & $s$ & PB $(10^7)$ & PDR $(10^9)$\\",
    ]
    settings = {
        "Main": [(64, 2)],
        "Sparsity": [(64, s) for s in (1, 2, 4, 8)],
        "Dimension": [(d, 2) for d in (16, 32, 64, 128, 256)],
    }
    for study, levels in settings.items():
        lines.append(r"\midrule")
        for i, (d, s) in enumerate(levels):
            cells = [study if i == 0 else "", str(d), str(s)]
            for method, divisor in (("pb", 1e7), ("pdr", 1e9)):
                group = values[study, d, s, method]
                require(sorted(group) == list(range(30)), f"Missing trials for {study}/{d}/{s}/{method}")
                sample = group.values()
                cells.append(f"{mean(sample)/divisor:.3f} ({stdev(sample)/divisor:.3f})")
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\caption{Terminal cumulative pseudo-regret in Figure~\ref{fig:regret-comparison} at $10^{16}$ queries. "
        "Each entry gives the mean and, in parentheses, the sample standard deviation over 30 trials. "
        "Multiply both numbers by the scale in the column heading. PB runs on the cube and PDR on the ball.}",
        r"\label{tab:endpoints}",
        r"\end{table}",
    ])
    return lines


def generate_tables(args):
    resources = resource_table(args.data_dir)
    endpoints = endpoint_table(args.data_dir)
    write_table(args.output_dir, "table-i1.tex", resources)
    write_table(args.output_dir, "table-j1.tex", endpoints)
    print("Generated both tables from circuit resources and trial endpoints.")


if __name__ == "__main__":
    generate_tables(arguments(__doc__, figures=False))
