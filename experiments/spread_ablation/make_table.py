"""Build the route-spread ablation table from the JSON files of run.eval_step.

Rows are (task, backbone) cells, columns compare the spread weight 0.1 (arm=partner) with 0
(arm=ablation). Each entry is the arithmetic mean over seeds followed by the per-seed values.
Reported per cell: the rollout GMean (protocol of the main table) and the route disagreement, the mean
pairwise distance between endpoints of routes of equal total length, for the window launched at
t=0 (the launch state of the training term) and averaged over all test windows.

One table is written per checkpoint kind. final_model.pt is the comparison of the two weights.
best_model.pt is the checkpoint behind the main table; it is written at the minimum of the total loss,
which includes the ramped consistency term, so the table also lists the epoch it comes from and
marks runs where that epoch precedes the full consistency weight (there the two arms have barely
or not at all been separated by the spread term). Values affected by divergence (non-finite
rollout steps or route windows, which the metrics leave out) are marked as well. Runs trained in
several resumed stages are listed below the tables, followed by the reproducibility check
(arm=rerun against its partner) when present.

  python experiments/spread_ablation/make_table.py --eval-dir <out-root>/eval --out-dir <out-root>/tables

Writes <out-dir>/spread_ablation.md and <out-dir>/spread_ablation.tex.
"""
import argparse
import glob
import json
import math
import os

TASK_LABEL = {"advection_1d": "Adv-1D", "burgers_1d": "Burgers-1D", "cfd_1d": "CFD-1D",
              "cfd_2d": "NS-2D", "diff_react_2d": "DR-2D", "diff_sorp_1d": "DS-1D"}
BB_LABEL = {"fno": "FNO", "rno": "RNO", "tc_conv": "TC-Conv"}
ROW_ORDER = ["advection_1d", "burgers_1d", "cfd_1d", "cfd_2d", "diff_react_2d", "diff_sorp_1d"]
ARMS = [("partner", "0.1"), ("ablation", "0")]
ROUTE_KEYS = {"rel": "disagreement_rel", "mse": "spread_mse"}
DIV, EARLY = "{div}", "{early}"
MARKS = {"md": {DIV: "<sup>a</sup>", EARLY: "<sup>b</sup>"},
         "tex": {DIV: "$^{a}$", EARLY: "$^{b}$"}}
MARK_TEXT = {DIV: "a: the run produced non-finite rollout steps or route windows; they are left out "
              "of the value, and a seed without any finite value is left out of the mean.",
         EARLY: "b: best_model.pt was written before the consistency weight reached its full "
                "value (weight 0 means the data-only phase, where both arms are the same "
                "computation)."}


def load(eval_dir):
    """{(task, backbone, ckpt kind, arm): {seed: result}}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(eval_dir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        m = r.get("meta", {})
        if not {"arm", "seed", "ckpt"} <= set(m):
            continue
        out.setdefault((r["task"], r["backbone"], m["ckpt"], m["arm"]), {})[int(m["seed"])] = r
    return out


def cell_label(task, bb):
    return f"{TASK_LABEL.get(task, task)} / {BB_LABEL.get(bb, bb)}"


def num(x, digits):
    if x is None or not math.isfinite(x):
        return "div."
    return f"{x:.{digits}f}" if 1e-3 <= abs(x) < 1e4 else f"{x:.1e}"


def steps_dropped(r):
    return r.get("n_finite_steps", r["steps"]) < r["steps"]


def windows_dropped(r):
    return any(v is None for w in r["route"].get("windows", []) for v in w.values())


def t0_dropped(r):
    return any(v is None for v in r["route"].get("windows", [{}])[0].values())


def entry(runs, getter, digits, dropped):
    """'mean (seed values)' over the seeds of one arm."""
    if not runs:
        return "--"
    vals = [getter(runs[s]) for s in sorted(runs)]
    ok = [v for v in vals if v is not None and math.isfinite(v)]
    mean = sum(ok) / len(ok) if ok else None
    shown = [num(v, digits) + (DIV if dropped(runs[s]) else "") for v, s in zip(vals, sorted(runs))]
    return f"{num(mean, digits)} ({', '.join(shown)})"


def best_epochs(runs):
    """Per-seed epoch of best_model.pt, from the training record of the evaluation."""
    if not runs:
        return "--"
    shown = []
    for s in sorted(runs):
        t = runs[s].get("train", {})
        if "best_epoch" not in t:
            shown.append("?")
            continue
        early = t["lambda_cc_at_best"] < t["lambda_cc_max"]
        shown.append(f"{t['best_epoch']}" + (f" (w={t['lambda_cc_at_best']:g}){EARLY}" if early else ""))
    return ", ".join(shown)


def table(data, kind, route_key):
    cells = sorted({(t, b) for (t, b, k, _) in data if k == kind},
                   key=lambda c: (ROW_ORDER.index(c[0]) if c[0] in ROW_ORDER else 99, c[1]))
    getters = [("GMean", lambda r: r["gmean"], 3, steps_dropped),
               ("Route dis., t=0", lambda r: r["route"].get(route_key + "_t0"), 4, t0_dropped),
               ("Route dis., all windows", lambda r: r["route"].get(route_key), 4, windows_dropped)]
    head = ["Cell"] + [f"{name}, $\\lambda_{{\\mathrm{{spr}}}}={lam}$" for name, _, _, _ in getters
                       for _, lam in ARMS]
    if kind == "best":
        head += [f"Best epoch, $\\lambda_{{\\mathrm{{spr}}}}={lam}$" for _, lam in ARMS]
    rows = []
    for task, bb in cells:
        row = [cell_label(task, bb)]
        for _, getter, digits, dropped in getters:
            for arm, _ in ARMS:
                row.append(entry(data.get((task, bb, kind, arm), {}), getter, digits, dropped))
        if kind == "best":
            row += [best_epochs(data.get((task, bb, kind, arm), {})) for arm, _ in ARMS]
        rows.append(row)
    return head, rows


def render(head, rows, fmt):
    def put(text):
        for token, mark in MARKS[fmt].items():
            text = text.replace(token, mark)
        return text
    if fmt == "md":
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(put(c) for c in r) + " |" for r in rows]
    else:
        lines = [r"\begin{tabular}{l" + "c" * (len(head) - 1) + "}", r"\toprule",
                 " & ".join(head) + r" \\", r"\midrule"]
        lines += [" & ".join(put(c) for c in r) + r" \\" for r in rows]
        lines += [r"\bottomrule", r"\end{tabular}"]
    return lines


def staged(data):
    """Runs whose log shows more than one training stage (resumed and extended)."""
    seen, lines = set(), []
    for (task, bb, _, arm), runs in sorted(data.items()):
        for seed, r in sorted(runs.items()):
            t = r.get("train", {})
            if len(t.get("stages", [])) > 1 and (task, bb, arm, seed) not in seen:
                seen.add((task, bb, arm, seed))
                lines.append(f"- {cell_label(task, bb)} seed {seed} ({arm}): stages to epoch "
                             f"{', '.join(map(str, t['stages']))}, final learning rate "
                             f"{t['final_lr']:.1e}")
    return lines


def reproducibility(data, route_key):
    lines = []
    for (task, bb, kind, arm), runs in sorted(data.items()):
        if arm != "rerun":
            continue
        for seed, r in sorted(runs.items()):
            p = data.get((task, bb, kind, "partner"), {}).get(seed)
            if p is None:
                continue
            key = route_key + "_t0"
            lines.append(
                f"- {cell_label(task, bb)} seed {seed} {kind}_model.pt: GMean {num(p['gmean'], 4)} "
                f"(stored) vs {num(r['gmean'], 4)} (rerun); route disagreement at t=0 "
                f"{num(p['route'].get(key), 5)} vs {num(r['route'].get(key), 5)}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="folder with the run.eval_step JSON files")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--route-metric", default="rel", choices=sorted(ROUTE_KEYS),
                    help="route disagreement as relative L2 (rel) or as the training MSE (mse)")
    a = ap.parse_args()

    data = load(a.eval_dir)
    route_key = ROUTE_KEYS[a.route_metric]
    titles = {"final": "final_model.pt (comparison of the two spread weights)",
              "best": "best_model.pt (main-table checkpoint, minimum of the total training loss)"}
    md, tex, used = [], [], set()
    for kind in ("final", "best"):
        if not any(k == kind for (_, _, k, _) in data):
            continue
        head, rows = table(data, kind, route_key)
        used |= {tok for tok in (DIV, EARLY) for r in rows for c in r if tok in c}
        md += [f"### {titles[kind]}", ""] + render(head, rows, "md") + [""]
        tex += [f"% {titles[kind]}"] + render(head, rows, "tex") + [""]

    unit = "relative L2" if a.route_metric == "rel" else "MSE"
    notes = ["Entries are the arithmetic mean over seeds with the per-seed values in parentheses. "
             f"Route disagreement: mean pairwise {unit} distance between endpoints of routes of "
             "equal total length M, for the window launched at t=0 (the launch state of the "
             "training term) and averaged over all test windows [t, t+M]."]
    notes += [MARK_TEXT[tok] for tok in (DIV, EARLY) if tok in used]
    stages = staged(data)
    if stages:
        notes += ["Runs trained in resumed stages (each ablation run repeats the stages of its "
                  "partner; the step learning-rate schedule differs from a single-stage run):"]
    for n in notes:
        md += [n, ""]
    if stages:
        md[-1:] = stages + [""]
    tex += ["% " + n for n in notes + stages] + [""]
    rep = reproducibility(data, route_key)
    if rep:
        md += ["### Reproducibility of the stored checkpoint", ""] + rep + [""]
        tex += ["% Reproducibility of the stored checkpoint"] + ["% " + n for n in rep] + [""]

    os.makedirs(a.out_dir, exist_ok=True)
    for ext, lines in (("md", md), ("tex", tex)):
        path = os.path.join(a.out_dir, f"spread_ablation.{ext}")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {path}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
