"""Tables of the measured Lipschitz constants written by estimate.py.

One Markdown and one LaTeX table per regime. Each row is a (task, backbone, method) cell and
reports, in the norm of the state as the model sees it:

  sigma1 true      max and median over the sampled test states of the top singular value of the
                   unit-step Jacobian
  sigma1 rollout   the same on the model's own rollout states
  amp              largest ratio ||F(u_hat_n) - F(u_n)|| / ||u_hat_n - u_n|| between the rollout
                   and the true trajectory
  rate             largest k-th root of the top singular value of D(F^k) from the first step,
                   at the deepest composition k that was evaluated

Each entry is the geometric mean over the seeds, followed by the [min, max] range over seeds when
more than one seed is present. Trailing marks:

  *   at least one sampled state, rollout or Jacobian product was not finite (those samples are
      excluded and counted in the JSON files)
  ^   on the rate: composition shallower than the rollout horizon
  ~   at least one of the singular-value solves behind the entry stopped at its step limit with
      a relative Ritz residual above --residual-flag; the entry is a lower estimate

With --theory the table also lists L_hat (the larger of the two sigma1 maxima), the plug-in factor
log10 sum_{i<K} L_hat^i and the measured log10 sum_{i<K} ||D(F^i)||. The notes under each table
list the cells whose unit step consists of several model calls and the tasks whose compositions
use fewer trajectories than the sigma1 columns, both read from the JSON files.

Usage:
  python experiments/lipschitz/make_table.py --in lipschitz --out-dir lipschitz/tables
Options: --regimes hybrid data --seeds 0 1 2 --methods baseline asg_hybrid asg_finetuned
         --exclude-step0-tasks diff_react_2d (tasks whose first state is excluded from the sigma1
         statistics and from L_hat; the diffusion-reaction initial condition is white noise; the
         compositions still start from it) --residual-flag 1e-3 --theory
"""
import argparse
import glob
import json
import math
import os

TASK_ORDER = ["advection_1d", "burgers_1d", "diff_sorp_1d", "cfd_1d", "diff_react_2d", "cfd_2d"]
BACKBONE_ORDER = ["fno", "rno", "tc_conv"]
METHOD_LABEL = {"baseline": "baseline", "asg_hybrid": "ASG", "asg_finetuned": "ASG (fine-tuned)"}
COLUMNS = [("true_max", "sigma1 true max", r"$\sigma_1$ true, max"),
           ("true_med", "sigma1 true med", r"$\sigma_1$ true, med."),
           ("roll_max", "sigma1 rollout max", r"$\sigma_1$ rollout, max"),
           ("roll_med", "sigma1 rollout med", r"$\sigma_1$ rollout, med."),
           ("amp", "amp max", r"amp., max"),
           ("rate", "rate", r"rate")]
THEORY_COLUMNS = [("l_hat", "L_hat", r"$\hat L$"),
                  ("lam_plugin", "log10 Lambda(L_hat)", r"$\log_{10}\Lambda_K(\hat L)$"),
                  ("lam_tilde", "log10 Lambda measured", r"$\log_{10}\tilde\Lambda_K$")]
LOG_COLUMNS = {"lam_plugin", "lam_tilde"}


def cell_values(res, exclude_step0, residual_flag):
    """Table entries of one result file and its marks: non-finite samples, a composition
    shallower than the horizon, and the columns that rest on an unconverged solve."""
    s = res["summary"]
    tag = "_excl_step0" if exclude_step0 else ""
    k = s.get("comp_start0_k")
    values = dict(
        true_max=s[f"sigma1_true_max{tag}"], true_med=s[f"sigma1_true_median{tag}"],
        roll_max=s[f"sigma1_rollout_max{tag}"], roll_med=s[f"sigma1_rollout_median{tag}"],
        amp=s["error_amplification_max"], rate=s.get("comp_start0_rate_max") if k else None,
        l_hat=s[f"L_hat{tag}"], lam_plugin=s[f"log10_lambda_plugin{tag}"],
        lam_tilde=s.get("comp_start0_log10_lambda_tilde") if k else None,
    )
    nonfinite = (s[f"sigma1_true_nonfinite{tag}"] + s[f"sigma1_rollout_nonfinite{tag}"]
                 + s["error_amplification_nonfinite"] + (s.get("comp_start0_nonfinite") or 0)
                 + sum(x is not None for x in s["first_nonfinite_rollout_step"]))
    shallow = k is None or k < s["horizon"]

    def loose(key):
        return (s.get(key) or 0.0) > residual_flag
    unconverged = set()
    if loose(f"sigma1_true_residual_max{tag}"):
        unconverged |= {"true_max", "true_med", "l_hat", "lam_plugin"}
    if loose(f"sigma1_rollout_residual_max{tag}"):
        unconverged |= {"roll_max", "roll_med", "l_hat", "lam_plugin"}
    if loose("comp_start0_residual_max"):
        unconverged.add("rate")
    if loose("comp_start0_residual_max_all_k"):
        unconverged.add("lam_tilde")
    return values, dict(bad=nonfinite > 0, shallow=shallow, unconverged=unconverged)


def aggregate(values, log_scale):
    """Mean over seeds and the [min, max] range; geometric mean unless the column is a log."""
    xs = [v for v in values if v is not None and math.isfinite(v)]
    if not xs:
        return None
    if log_scale:
        mean = sum(xs) / len(xs)
    elif min(xs) > 0:
        mean = math.exp(sum(math.log(x) for x in xs) / len(xs))
    else:
        mean = sum(xs) / len(xs)
    return mean, min(xs), max(xs), len(xs)


def num(x):
    if abs(x) >= 1e4:
        return f"{x:.2e}"
    if abs(x) >= 100:
        return f"{x:.1f}"
    if abs(x) >= 10:
        return f"{x:.2f}"
    return f"{x:.4f}"


def entry(agg, mark):
    if agg is None:
        return "n/a"
    mean, lo, hi, n = agg
    text = num(mean)
    if n > 1:
        text += f" [{num(lo)}, {num(hi)}]"
    return text + mark


def collect(in_dir, regime, seeds, methods, exclude_tasks, residual_flag):
    """Cells keyed by (task, backbone, method), and the setting differences between cells that a
    reader of the table needs: unit steps made of several model calls, and compositions that use
    fewer trajectories than the sigma1 statistics."""
    cells, substeps, comp_traj = {}, {}, {}
    for seed in seeds:
        for path in sorted(glob.glob(os.path.join(in_dir, regime, f"seed{seed}", "*.json"))):
            with open(path) as f:
                res = json.load(f)
            if res["method"] not in methods:
                continue
            key = (res["task"], res["backbone"], res["method"])
            cells.setdefault(key, []).append(
                (seed,) + cell_values(res, res["task"] in exclude_tasks, residual_flag))
            if res.get("substeps", 1) > 1:
                substeps[key] = res["substeps"]
            used = res["summary"].get("comp_start0_n_traj")
            if used and used < res["n_traj"]:
                comp_traj[res["task"]] = (used, res["n_traj"])
    return cells, substeps, comp_traj


def table_rows(cells, methods, columns):
    def order(key):
        task, backbone, method = key
        return (TASK_ORDER.index(task) if task in TASK_ORDER else len(TASK_ORDER), task,
                BACKBONE_ORDER.index(backbone) if backbone in BACKBONE_ORDER else len(BACKBONE_ORDER),
                backbone, methods.index(method))

    rows = []
    for key in sorted(cells, key=order):
        runs = cells[key]
        bad = any(r[2]["bad"] for r in runs)
        shallow = any(r[2]["shallow"] for r in runs)
        unconverged = set().union(*(r[2]["unconverged"] for r in runs))
        out = []
        for name, _, _ in columns:
            mark = (("*" if bad else "") + ("^" if shallow and name in ("rate", "lam_tilde") else "")
                    + ("~" if name in unconverged else ""))
            out.append(entry(aggregate([r[1][name] for r in runs], name in LOG_COLUMNS), mark))
        rows.append((key, sorted(r[0] for r in runs), out))
    return rows


def setting_notes(exclude_tasks, substeps, comp_traj):
    notes = []
    if exclude_tasks:
        notes.append("The first state is excluded from the sigma1 columns and from L_hat (the "
                     "compositions still start from it) for: " + ", ".join(sorted(exclude_tasks)) + ".")
    if substeps:
        notes.append("The unit step consists of several model calls for: " + ", ".join(
            f"{t}/{b}/{METHOD_LABEL.get(m, m)} ({n})" for (t, b, m), n in sorted(substeps.items())) + ".")
    if comp_traj:
        notes.append("The rate and the measured amplification factor use fewer trajectories for: "
                     + ", ".join(f"{t} ({u} of {n})" for t, (u, n) in sorted(comp_traj.items())) + ".")
    return notes


def write_markdown(path, regime, rows, columns, notes, residual_flag):
    lines = [f"Measured Lipschitz constants of the unit-step operator, regime `{regime}`.", "",
             "Geometric mean over seeds with the [min, max] range over seeds. `*`: some samples were "
             "not finite and are excluded. `^`: composition shallower than the rollout horizon. "
             f"`~`: a singular-value solve behind the entry stopped at its step limit with relative "
             f"Ritz residual above {residual_flag:g}; lower estimate.", ""]
    for note in notes:
        lines += [note, ""]
    head = ["task", "backbone", "method", "seeds"] + [c[1] for c in columns]
    lines.append("| " + " | ".join(head) + " |")
    lines.append("|" + "|".join(["---"] * 4 + ["---:"] * len(columns)) + "|")
    for (task, backbone, method), seeds, out in rows:
        lines.append("| " + " | ".join([task, backbone, METHOD_LABEL.get(method, method),
                                        ",".join(map(str, seeds))] + out) + " |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def tex(text):
    return (text.replace("_", r"\_").replace("^", r"$^{\dagger}$").replace("*", r"$^{*}$")
            .replace("~", r"$^{\ddagger}$"))


def write_latex(path, regime, rows, columns, notes, residual_flag):
    note = (r"Geometric mean over seeds, range over seeds in brackets. $^{*}$: some samples were not "
            r"finite and are excluded. $^{\dagger}$: composition shallower than the rollout horizon. "
            r"$^{\ddagger}$: a singular-value solve behind the entry stopped at its step limit with "
            f"relative Ritz residual above {residual_flag:g}; lower estimate.")
    for extra in notes:
        note += " " + tex(extra).replace("sigma1", r"$\sigma_1$").replace(r"L\_hat", r"$\hat L$")
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lll" + "r" * len(columns) + "}", r"\toprule",
             " & ".join(["task", "backbone", "method"] + [c[2] for c in columns]) + r" \\", r"\midrule"]
    previous = None
    for (task, backbone, method), _, out in rows:
        if previous is not None and task != previous:
            lines.append(r"\midrule")
        previous = task
        lines.append(" & ".join([tex(task), tex(backbone), METHOD_LABEL.get(method, method)]
                                + [tex(x) for x in out]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Measured Lipschitz constants of the learned unit-step operator, regime "
              + regime + ". " + note + "}",
              r"\label{tab:lipschitz_" + regime + "}", r"\end{table*}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_dir", required=True, help="--out folder of estimate.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--regimes", nargs="+", default=["hybrid", "data"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["baseline", "asg_hybrid", "asg_finetuned"])
    ap.add_argument("--exclude-step0-tasks", nargs="*", default=["diff_react_2d"])
    ap.add_argument("--residual-flag", type=float, default=1e-3,
                    help="relative Ritz residual above which an entry is marked as not converged")
    ap.add_argument("--theory", action="store_true", help="add L_hat and the two amplification factors")
    a = ap.parse_args()

    columns = COLUMNS + (THEORY_COLUMNS if a.theory else [])
    exclude = set(a.exclude_step0_tasks)
    os.makedirs(a.out_dir, exist_ok=True)
    for regime in a.regimes:
        cells, substeps, comp_traj = collect(a.in_dir, regime, a.seeds, a.methods, exclude,
                                             a.residual_flag)
        if not cells:
            print(f"[{regime}] no result files under {os.path.join(a.in_dir, regime)}")
            continue
        rows = table_rows(cells, a.methods, columns)
        notes = setting_notes(exclude & {key[0] for key in cells}, substeps, comp_traj)
        md = os.path.join(a.out_dir, f"lipschitz_{regime}.md")
        tx = os.path.join(a.out_dir, f"lipschitz_{regime}.tex")
        write_markdown(md, regime, rows, columns, notes, a.residual_flag)
        write_latex(tx, regime, rows, columns, notes, a.residual_flag)
        print(f"[{regime}] {len(rows)} rows -> {md}, {tx}")


if __name__ == "__main__":
    main()
