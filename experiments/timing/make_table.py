"""Build the seconds-per-epoch table from the JSON files written by time_epochs.py.

Rows are benchmarks, columns are training methods. Each cell is the median seconds per epoch
followed by its ratio to the one-step baseline of the same regime: the fixed-step baseline for
every column except ASG-Data, which is compared with the step-conditioned baseline. With
--ratio-reference fixed, ASG-Data is compared with the fixed-step baseline as well. Missing
cells are printed as "--".

Cells whose recipe differs from the column heading in a way that changes how the number reads
carry a footnote letter, derived from the JSON: a recipe with more than one phase (only the
first is timed), a different number of model calls per data snapshot than the fixed-step
baseline of the row, ASG-Data trained by run.train_staged, MST on a trainer that has no
launch set (printed as "n/a"), and a GPU that was shared while timing.

  python experiments/timing/make_table.py --in-dir /path/to/timing --out /path/to/timing/timing_table

writes <out>.md and <out>.tex.
"""
import argparse
import glob
import json
import os

TASKS = [("advection_1d", "Adv-1D"), ("burgers_1d", "Burgers-1D"), ("cfd_1d", "CFD-1D"),
         ("diff_sorp_1d", "DS-1D"), ("cfd_2d", "NS-2D"), ("diff_react_2d", "DR-2D")]
ARMS = [("baseline", "Baseline"), ("mst", "MST"), ("asg_hyb", "ASG-Hyb"),
        ("baseline_delta", "Step-cond. baseline"), ("asg_data", "ASG-Data")]
STAGED = "run.train_staged"


def load(in_dir):
    cells = {}
    for path in sorted(glob.glob(os.path.join(in_dir, "*__*.json"))):
        with open(path) as f:
            d = json.load(f)
        cells[(d["task"], d["arm"])] = d
    return cells


def substeps(d):
    return None if d is None else d.get("trainer_args", {}).get("substeps")


def cell_notes(cells, task, arm):
    """Footnote texts that apply to one cell, in a fixed order."""
    d = cells[(task, arm)]
    notes = []
    if d.get("recipe_phases", 1) > 1:
        notes.append(f"First of {d['recipe_phases']} phases of the recipe; the continuation that "
                     "follows it is not timed.")
    own, ref = substeps(d), substeps(cells.get((task, "baseline")))
    if own is not None and ref is not None and own != ref:
        notes.append(f"Trained with {own} model calls per data snapshot; the fixed-step columns of "
                     f"the row use {ref}, so a ratio to the fixed-step baseline mixes the two settings.")
    if d.get("trainer") == STAGED:
        if arm == "asg_data":
            notes.append("Step-conditioned consistency loss of run.train_staged (endpoint-anchored "
                         "composed rollouts), not the multi_jump_data_cc loss of the other rows.")
        if arm == "mst":
            notes.append("Not applicable: the trainer of this row (run.train_staged) samples "
                         "independent single-launch windows and has no launch set to reduce. With one "
                         f"window per batch instead of four it takes {d['median_seconds']:.2f} s per epoch.")
    if d.get("gpu_shared") is not False:
        notes.append("GPU shared with other processes while timing, or its state not recorded; "
                     "not a clean measurement.")
    return notes


def not_applicable(d, arm):
    return arm == "mst" and d.get("trainer") == STAGED


def build(cells, reference):
    """Per-cell (text, ratio, footnote letters) and the ordered footnote list."""
    footnotes, table = [], {}
    for task, _ in TASKS:
        for arm, _ in ARMS:
            d = cells.get((task, arm))
            if d is None:
                table[(task, arm)] = ("--", None, [])
                continue
            letters = []
            for text in cell_notes(cells, task, arm):
                if text not in footnotes:
                    footnotes.append(text)
                letters.append(chr(ord("a") + footnotes.index(text)))
            if not_applicable(d, arm):
                table[(task, arm)] = ("n/a", None, letters)
                continue
            ref_arm = "baseline_delta" if reference == "regime" and arm == "asg_data" else "baseline"
            ref = cells.get((task, ref_arm))
            ratio = d["median_seconds"] / ref["median_seconds"] if ref else None
            table[(task, arm)] = (f"{d['median_seconds']:.2f}", ratio, letters)
    return table, footnotes


def fmt(entry, times, mark):
    text, ratio, letters = entry
    if ratio is not None:
        text += f" ({ratio:.1f}{times})"
    return text + (mark(",".join(letters)) if letters else "")


def markdown(table, footnotes):
    lines = ["| Task | " + " | ".join(label for _, label in ARMS) + " |",
             "|---|" + "---:|" * len(ARMS)]
    for task, label in TASKS:
        row = [fmt(table[(task, arm)], "x", lambda s: f" [{s}]") for arm, _ in ARMS]
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    if footnotes:
        lines.append("")
        lines += [f"[{chr(ord('a') + i)}] {text}" for i, text in enumerate(footnotes)]
    return "\n".join(lines)


def tex_escape(text):
    return text.replace("_", r"\_")


def latex(table, footnotes, caption):
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "r" * len(ARMS) + "}", r"\toprule",
             "Task & " + " & ".join(label for _, label in ARMS) + r" \\", r"\midrule"]
    for task, label in TASKS:
        row = [fmt(table[(task, arm)], r"$\times$", lambda s: f"$^{{{s}}}$") for arm, _ in ARMS]
        lines.append(f"{label} & " + " & ".join(row) + r" \\")
    notes = " ".join(f"$^{{{chr(ord('a') + i)}}}$" + tex_escape(text) for i, text in enumerate(footnotes))
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{" + tex_escape(caption) + (" " + notes if notes else "") + "}",
              r"\label{tab:seconds_per_epoch}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", required=True, help="directory holding <task>__<arm>.json")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--ratio-reference", choices=("regime", "fixed"), default="regime",
                    help="regime: ASG-Data relative to the step-conditioned baseline (default); "
                         "fixed: every column relative to the fixed-step baseline")
    a = ap.parse_args()

    cells = load(a.in_dir)
    if not cells:
        raise SystemExit(f"no timing JSON files in {a.in_dir}")
    first = next(iter(cells.values()))
    for key in ("gpu_name", "epochs", "backbone", "seed"):
        values = sorted({str(d[key]) for d in cells.values()})
        if len(values) > 1:
            raise SystemExit(f"timing files disagree on {key}: {values}")
    reference = "the fixed-step baseline of the same row"
    if a.ratio_reference == "regime":
        reference += ", except for ASG-Data, where it is relative to the step-conditioned baseline"
    setup = (f"{first['backbone'].upper()}, seed {first['seed']}, {first['gpu_name']}, median over "
             f"epochs {first['summary_epochs']} of a {first['epochs']}-epoch run; "
             f"the ratio in parentheses is relative to {reference}")
    caption = f"Seconds per training epoch ({setup})."
    missing = [f"{t}/{arm}" for t, _ in TASKS for arm, _ in ARMS if (t, arm) not in cells]
    table, footnotes = build(cells, a.ratio_reference)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    md = f"{caption}\n\n{markdown(table, footnotes)}\n"
    if missing:
        md += f"\nMissing cells: {', '.join(missing)}\n"
    with open(a.out + ".md", "w") as f:
        f.write(md)
    with open(a.out + ".tex", "w") as f:
        f.write(latex(table, footnotes, caption) + "\n")
    print(md)
    print(f"wrote {a.out}.md and {a.out}.tex")


if __name__ == "__main__":
    main()
