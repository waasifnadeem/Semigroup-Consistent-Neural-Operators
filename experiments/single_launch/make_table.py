"""Appendix table: single-launch multi-step training (MST) against ASG-Hyb and the baseline.

MST is the hybrid objective with one launch per window (n_starts = 1); ASG-Hyb uses four. The
script reads the per-step relative L2 arrays written by eval_arms.py, recomputes the GMean over
the finite positive steps of each rollout and writes

  <out-dir>/mst_appendix.md     main block, paired comparison, secondary block, footnotes
  <out-dir>/mst_appendix.tex    the same blocks as booktabs tables with their footnotes

"best" is best_model.pt, the checkpoint with the lowest training loss (no validation data is
involved); "final" is final_model.pt, the last epoch.

MST and ASG-Hyb are compared per seed on three sets of pairs: all seeds that have both
checkpoints; the pairs without a known mismatch (equal epochs, equal step learning-rate period,
and for final checkpoints a final file that is not older than the best file of its run); and the
pairs for which both training records are readable as well.

--paper-runs adds the footnotes that describe the runs behind the table of the paper (results/).

  python experiments/single_launch/make_table.py --eval-dir <root>/eval --out-dir <root>/tables
"""
import argparse
import json
import os
from collections import Counter

import numpy as np

SEEDS = (0, 1, 2)
TASK = {"advection_1d": "Adv-1D", "burgers_1d": "Burgers-1D", "diff_sorp_1d": "DS-1D",
        "cfd_1d": "CFD-1D", "diff_react_2d": "DR-2D"}
BB = {"fno": "FNO", "rno": "RNO"}
KIND = {"best": "best", "final": "final", "paper": "best, else final"}
BOTH = ("best", "final")
MARKS = {"a": "checkpoint file is byte-identical to the one of the other launch setting (MST against ASG-Hyb), same seed",
         "b": "trained for a different number of epochs than the Epochs column says",
         "c": "no readable training record next to the checkpoint, epochs and schedule not verified",
         "d": "best_model.pt and final_model.pt of this run are the same file content",
         "e": "final_model.pt is older than best_model.pt, so the two files cannot be attributed to one run",
         "f": "step learning-rate period differs from the paired run of the other launch setting (one of the two was resumed from a shorter schedule)"}
PAIR_SETS = ("all", "no known mismatch", "record-verified")


def gmean(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[(x > 0) & np.isfinite(x)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def fmt(v):
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:.4f}" if abs(v) < 100 else f"{v:.2e}"


def load(eval_dir):
    with open(os.path.join(eval_dir, "index.json")) as f:
        index = json.load(f)
    cells = {}
    for rec in index.values():
        rel = np.load(os.path.join(eval_dir, rec["array"]))
        rec["gmean"] = gmean(rel)
        rec["last_step"] = float(rel[-1])
        rec["n_bad"] = int((~np.isfinite(rel) | (rel <= 0)).sum())
        cells[(rec["arm"], rec["task"], rec["backbone"], rec["seed"], rec["kind"])] = rec
    return cells


def pick(cells, arm, task, bb, seed, kind):
    """One cell; kind "paper" takes best_model.pt when the run kept one, else final_model.pt."""
    if kind == "paper":
        return cells.get((arm, task, bb, seed, "best")) or cells.get((arm, task, bb, seed, "final"))
    return cells.get((arm, task, bb, seed, kind))


def final_predates_best(cells, rec):
    """True when the final checkpoint of the run rec belongs to is older than its best checkpoint."""
    key = (rec["arm"], rec["task"], rec["backbone"], rec["seed"])
    best, final = cells.get(key + ("best",)), cells.get(key + ("final",))
    return bool(best and final and best["md5"] != final["md5"] and final["mtime"] < best["mtime"])


def block(cells, task, bb, rows, partner=None):
    """rows: (label, arm, kinds). Returns one table line per (row, checkpoint kind) that has data."""
    partner = partner or {}
    out = []
    for label, arm, kinds in rows:
        for kind in kinds:
            recs = [pick(cells, arm, task, bb, s, kind) for s in SEEDS]
            if not any(recs):
                continue
            known = [r["epochs"] for r in recs if r and r["epochs"] is not None]
            epochs = Counter(known).most_common(1)[0][0] if known else None
            vals, marks = [], []
            for s, r in zip(SEEDS, recs):
                m = ""
                if r:
                    other = pick(cells, partner.get(arm), task, bb, s, kind)
                    twin = cells.get((arm, task, bb, s, "final" if r["kind"] == "best" else "best"))
                    if other and other["md5"] == r["md5"]:
                        m += "a"
                    if r["epochs"] is None:
                        m += "c"
                    elif r["epochs"] != epochs:
                        m += "b"
                    if twin and twin["md5"] == r["md5"]:
                        m += "d"
                    elif final_predates_best(cells, r):
                        m += "e"
                    if other and None not in (r.get("lr_step"), other.get("lr_step")) and r["lr_step"] != other["lr_step"]:
                        m += "f"
                vals.append(r["gmean"] if r else None)
                marks.append(m)
            have = [v for v in vals if v is not None]
            out.append(dict(group=f"{TASK[task]} {BB[bb]}", label=label, kind=KIND[kind], epochs=epochs,
                            mean=float(np.mean(have)), n=len(have), vals=vals, marks=marks))
    return out


def mismatch(cells, m, a, kind):
    """Known reasons why an MST cell and an ASG-Hyb cell of one seed are not a like-for-like pair."""
    why = []
    if None not in (m["epochs"], a["epochs"]) and m["epochs"] != a["epochs"]:
        why.append(f"{m['epochs']} against {a['epochs']} epochs")
    if None not in (m.get("lr_step"), a.get("lr_step")) and m["lr_step"] != a["lr_step"]:
        why.append(f"step learning-rate period {m['lr_step']} against {a['lr_step']} epochs")
    if kind == "final":
        why += [f"{name} final checkpoint older than its best checkpoint"
                for name, r in (("MST", m), ("ASG-Hyb", a)) if final_predates_best(cells, r)]
    return why


def pairs(cells, task, kind, bb="fno"):
    """Per pair set: the (seed, MST, ASG-Hyb) triples; plus the reasons for every excluded seed."""
    sets, dropped = {k: [] for k in PAIR_SETS}, []
    for s in SEEDS:
        m, a = cells.get(("mst", task, bb, s, kind)), cells.get(("asg", task, bb, s, kind))
        if not (m and a):
            missing = " and ".join(n for n, r in (("MST", m), ("ASG-Hyb", a)) if not r)
            dropped.append((s, "all", [f"no {missing} checkpoint"]))
            continue
        t = (s, m["gmean"], a["gmean"])
        sets["all"].append(t)
        why = mismatch(cells, m, a, kind)
        if why:
            dropped.append((s, "no known mismatch", why))
            continue
        sets["no known mismatch"].append(t)
        if None in (m["epochs"], a["epochs"]):
            dropped.append((s, "record-verified", ["no readable training record for " + ("MST" if m["epochs"] is None else "ASG-Hyb")]))
            continue
        sets["record-verified"].append(t)
    return sets, dropped


def pair_stats(triples):
    if not triples:
        return None
    m, a = float(np.mean([x for _, x, _ in triples])), float(np.mean([y for _, _, y in triples]))
    return dict(seeds=", ".join(str(s) for s, _, _ in triples), n=len(triples), mst=m, asg=a, ratio=m / a,
                wins=sum(x <= y for _, x, y in triples))


def paired_rows(cells, tasks):
    rows, excluded = [], []
    for task in tasks:
        for kind in BOTH:
            sets, dropped = pairs(cells, task, kind)
            for name in PAIR_SETS:
                st = pair_stats(sets[name])
                rows.append([f"{TASK[task]} FNO", kind, name] + (
                    [st["seeds"], fmt(st["mst"]), fmt(st["asg"]), f"{st['ratio']:.2f}", f"{st['wins']} of {st['n']}"] if st
                    else ["none", "n/a", "n/a", "n/a", "n/a"]))
            excluded += [f"{TASK[task]} {kind}, seed {s}: left out of \"{name}\"" + (" and the narrower sets" if name != PAIR_SETS[-1] else "")
                         + f" ({'; '.join(why)})." for s, name, why in dropped]
    return rows, excluded


PAIRED_HEAD = ["Experiment", "Checkpoint", "Pairs", "Seeds", "MST", "ASG-Hyb", "MST / ASG-Hyb", "MST at or below"]
HEAD = ["Experiment", "Method", "Checkpoint", "Epochs", "Mean", "Seed 0", "Seed 1", "Seed 2"]


def md_rows(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def md_table(lines):
    rows = []
    for r in lines:
        mean = fmt(r["mean"]) + ("" if r["n"] == len(SEEDS) else f" (n={r['n']})")
        seeds = [fmt(v) + (f" ({m})" if m else "") for v, m in zip(r["vals"], r["marks"])]
        rows.append([r["group"], r["label"], r["kind"], str(r["epochs"] or "n/a"), mean] + seeds)
    return md_rows(HEAD, rows)


def tex_escape(s):
    for ch in "&%#_":
        s = s.replace(ch, "\\" + ch)
    out, opening = [], True
    for ch in s:
        if ch == '"':
            out.append("``" if opening else "''")
            opening = not opening
        else:
            out.append(ch)
    return "".join(out)


def tex_num(v):
    s = fmt(v)
    if "e" in s:
        m, e = s.split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return s


def tex_wrap(body, colspec, head, caption, label, notes):
    tex = ["\\begin{table*}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}"]
    if notes:
        tex += ["\\par\\smallskip", "\\begin{minipage}{\\linewidth}\\footnotesize\\raggedright"]
        tex += [n + ("\\\\" if i < len(notes) - 1 else "") for i, n in enumerate(notes)]
        tex += ["\\end{minipage}"]
    return tex + ["\\end{table*}", ""]


def grouped(rows, cells_of):
    body, prev = [], None
    for r in rows:
        group, rest = cells_of(r)
        if prev is not None and group != prev:
            body.append("\\midrule")
        body.append(" & ".join([group if group != prev else ""] + rest) + " \\\\")
        prev = group
    return body


def used_marks(lines):
    return sorted({m for r in lines for ms in r["marks"] for m in ms})


def tex_table(lines, caption, label, notes):
    def cells_of(r):
        mean = tex_num(r["mean"]) + ("" if r["n"] == len(SEEDS) else f" ($n{{=}}{r['n']}$)")
        seeds = [tex_num(v) + (f"\\textsuperscript{{{m}}}" if m else "") for v, m in zip(r["vals"], r["marks"])]
        return r["group"], [r["label"], r["kind"], str(r["epochs"] or "n/a"), mean] + seeds
    marks = [f"\\textsuperscript{{{m}}} {tex_escape(MARKS[m])}." for m in used_marks(lines)]
    return tex_wrap(grouped(lines, cells_of), "lllrrrrr", HEAD, caption, label, marks + [tex_escape(n) for n in notes])


def md_notes(lines, notes):
    return [f"- ({m}) {MARKS[m]}." for m in used_marks(lines)] + [f"- {n}" for n in notes]


def per_seed(cells, arm, task, kind, bb="fno"):
    return [r["gmean"] if (r := pick(cells, arm, task, bb, s, kind)) else None for s in SEEDS]


def sources(cells, task=None):
    """Counts of rolled-out and imported arrays, and the imported ones older than their checkpoint."""
    recs = [r for k, r in cells.items() if task is None or k[1] == task]
    stored = [r for r in recs if r["source"] != "rollout"]
    return len(recs) - len(stored), len(stored), [r for r in stored if not r.get("stored_after_checkpoint", False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="output folder of eval_arms.py (index.json and per-step arrays)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--paper-runs", action="store_true",
                    help="add the footnotes that describe the runs behind the table of the paper")
    a = ap.parse_args()

    def notes(*items):
        """items are (text, describes the paper runs only); the latter are kept with --paper-runs."""
        return [text for text, paper_only in items if a.paper_runs or not paper_only]

    cells = load(a.eval_dir)
    os.makedirs(a.out_dir, exist_ok=True)

    pair = {"mst": "asg", "asg": "mst"}
    main_tasks = ("advection_1d", "burgers_1d", "diff_sorp_1d")
    core = [("Base", "base", BOTH), ("MST", "mst", BOTH), ("ASG-Hyb", "asg", BOTH)]
    main_rows = [r for t in main_tasks for r in block(cells, t, "fno", core, pair)]
    cfd = [r for bb in BB for r in block(cells, "cfd_1d", bb, core, pair)]
    dr_rows = [("Base", "base", BOTH), ("MST, 400 ep.", "mst_400", BOTH), ("ASG-Hyb, 400 ep.", "asg_400", BOTH),
               ("MST, 400 + 100 ep.", "mst_500", BOTH + ("paper",)), ("ASG-Hyb, 400 + 100 ep.", "asg_500", BOTH + ("paper",))]
    dr = [r for bb in BB for r in block(cells, "diff_react_2d", bb, dr_rows,
                                        {"mst_400": "asg_400", "asg_400": "mst_400", "mst_500": "asg_500", "asg_500": "mst_500"})]
    wall_rows = [("MST", "mst", BOTH), ("MST, matched wall-clock", "mst_match", BOTH), ("MST, longer", "mst_wall", BOTH),
                 ("ASG-Hyb", "asg", BOTH), ("Physics only", "phys_only", BOTH), ("Base, matched wall-clock", "base_matched", BOTH)]
    wall = [r for t in main_tasks for r in block(cells, t, "fno", wall_rows)
            if not (t == "burgers_1d" and r["label"] in ("MST", "ASG-Hyb"))]
    paired, excluded = paired_rows(cells, main_tasks)

    def lr(arm, task, seed):
        r = pick(cells, arm, task, "fno", seed, "paper") or {}
        return f"period {r['lr_step']} epochs, last rate {r['last_lr']:.2g}" if r.get("last_lr") else "schedule not recorded"

    def worst(arm, task):
        v = [x for x in per_seed(cells, arm, task, "final") if x is not None]
        return f"seed {SEEDS[int(np.argmax(v))]} final {fmt(max(v))}" if len(v) == len(SEEDS) else "n/a"

    adv_asg = [r for r in main_rows if r["group"] == "Adv-1D FNO" and r["label"] == "ASG-Hyb"]
    resumed = [str(s) for s in SEEDS if any("f" in r["marks"][s] for r in adv_asg)]
    early = (pick(cells, "asg", "burgers_1d", "fno", 2, "paper") or {}).get("epochs", "n/a")
    main_notes = notes(
        ("Base uses its own epoch budget (Epochs column), not that of MST and ASG-Hyb.", False),
        ("Seed 0 of Base and ASG-Hyb are the main-table checkpoints, for which no training record was kept (mark c); seeds 1 and 2 are the "
         "separate runs of the same recipe. All MST runs were trained for this comparison as single runs without resume.", True),
        ("Adv-1D: the paper recipe trains ASG-Hyb for 300 epochs and then resumes to 500, which keeps the step learning-rate schedule of the "
         f"300-epoch launch. MST was trained as one 500-epoch run ({lr('mst', 'advection_1d', 2)}). ASG-Hyb seed(s) "
         f"{', '.join(resumed) or 'none'} carry the resumed schedule ({lr('asg', 'advection_1d', 2)}; mark f), seed 1 is a single "
         f"500-epoch run ({lr('asg', 'advection_1d', 1)}) and the schedule of seed 0 is not recorded. Seed 1 is the only Adv-1D pair "
         "verified to differ in the number of launch points alone.", True),
        ("Adv-1D and Burgers-1D, ASG-Hyb seed 0: the final checkpoint is older than its best checkpoint (mark e), so the final "
         "value may belong to an earlier run. It is shown but left out of the matched pairs below.", True),
        (f"Burgers-1D seed 2: the ASG-Hyb run was stopped after {early} of 2000 epochs (mark b) and has no final checkpoint, so that pair is "
         "not budget matched.", True),
        ("Adv-1D Base seed 2: the training record is unreadable; the training log of that run ends at epoch 510 of a 300-epoch run resumed "
         "toward 1000 epochs. The Adv-1D baseline GMean is the same for every seed and budget evaluated here.", True))
    paired_notes = [
        "all: every seed for which both checkpoints exist. no known mismatch: equal epochs, equal step learning-rate period, and for final "
        "checkpoints no final file older than the best file of its run. record-verified: in addition, both training records are readable"
        + (" (this drops seed 0, whose ASG-Hyb checkpoint has no training record)." if a.paper_runs else "."),
        "MST at or below: number of pairs in which the MST GMean is at most the ASG-Hyb GMean."] + excluded
    cfd_notes = [
        "Both launch settings were trained with the generic trainer at registry settings (4 substeps, width 64, 32 modes). The paper's CFD-1D "
        "ASG-Hyb uses a different recipe (1 substep, larger FNO), so these rows compare one launch against four under a common recipe and do "
        "not reproduce the paper cell.",
        "best_model.pt is selected inside the data-only curriculum phase, before the semigroup term is switched on, where the two launch "
        "settings are the same run (mark a). Only the final rows compare them."]
    n_roll, n_stored, stale = sources(cells, "diff_react_2d")
    dr_notes = notes(
        ("Most continuation runs kept only final_model.pt. Seed 0 of Base and ASG-Hyb are the main-table checkpoints (no separate "
         "400-epoch stage, no training record).", True),
        ("Rows \"best, else final\" follow the checkpoint selection of the paper pipeline: best_model.pt when the run kept one, otherwise "
         "final_model.pt.", False),
        ("The seed-0 best-checkpoint values of Base and ASG-Hyb equal the main-table values.", True),
        (f"Arrays: {n_roll} rolled out by eval_arms.py against the 200-step reference file, {n_stored} imported from an earlier "
         "evaluation of the same checkpoints" + (f" ({len(stale)} of them older than their checkpoint)." if n_stored else "."), True))
    wall_notes = notes(
        ("Matched wall-clock: MST trained for the number of epochs that costs the same time as 500 ASG-Hyb epochs on the same GPU; longer: a "
         "larger budget still. Each is a fresh run, not a continuation, because the step learning-rate schedule scales with the epoch count.",
         False),
        (f"Adv-1D: single-launch training is unstable at the longer budgets on one seed (matched wall-clock: {worst('mst_match', 'advection_1d')}; "
         f"longer: {worst('mst_wall', 'advection_1d')}).", True),
        ("Physics only: data loss plus one-step PDE residual, semigroup term off.", False),
        ("Base, matched wall-clock: the baseline trained for the wall-clock of the ASG-Hyb run of that seed.", False),
        ("The MST and ASG-Hyb rows at 500 epochs repeat the main block; its footnotes on seed 0 and on the Adv-1D schedule apply.", True))

    md = ["# Single-launch multi-step training (MST) against ASG-Hyb", "",
          "GMean of the per-step relative L2 error of an autoregressive rollout, over the finite positive steps (200 steps; 100 for "
          "CFD-1D). MST is the ASG-Hyb objective with one launch point (n_starts=1); ASG-Hyb uses four. Mean is the arithmetic mean over "
          "the seeds shown. best = best_model.pt (lowest training loss, no validation data), final = final_model.pt (last epoch). Epochs "
          "is the count read from the training record of the run, the most common one over the seeds.",
          "", "## Main block: FNO, MST and ASG-Hyb at the same epoch count", ""]
    md += md_table(main_rows) + [""] + md_notes(main_rows, main_notes) + ["", "### MST against ASG-Hyb per pair set (main block)", ""]
    md += md_rows(PAIRED_HEAD, paired) + [""] + [f"- {n}" for n in paired_notes] + [
        "", "## Secondary block", "", "### CFD-1D, 100-step rollout, registry recipe (not the paper recipe)", ""]
    md += md_table(cfd) + [""] + md_notes(cfd, cfd_notes) + [
        "", "### DR-2D, paper recipe in two stages (400 epochs, then 100 more at horizon 30)", ""]
    md += md_table(dr) + [""] + md_notes(dr, dr_notes) + ["", "### Longer single-launch budgets (FNO)", ""]
    md += md_table(wall) + [""] + md_notes(wall, wall_notes)
    with open(os.path.join(a.out_dir, "mst_appendix.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    lead = ("GMean of the per-step relative $L_2$ error of an autoregressive rollout. MST: one launch point; ASG-Hyb: four. "
            "best: checkpoint with the lowest training loss; final: last epoch.")
    tex = ["% requires booktabs"]
    tex += tex_table(main_rows, "Single-launch multi-step training (MST) against ASG-Hyb and the baseline at the same epoch count, FNO, "
                     "200-step rollout. " + lead, "tab:mst_main", main_notes)
    tex += tex_wrap(grouped(paired, lambda r: (r[0], r[1:])), "lllrrrrr", PAIRED_HEAD,
                    "MST against ASG-Hyb on the seed pairs of Table~\\ref{tab:mst_main}, by how well the two runs of a pair are matched.",
                    "tab:mst_paired", [tex_escape(n) for n in paired_notes])
    tex += tex_table(cfd, "MST against ASG-Hyb on CFD-1D, 100-step rollout, registry recipe. " + lead, "tab:mst_cfd", cfd_notes)
    tex += tex_table(dr, "MST against ASG-Hyb on DR-2D, two-stage paper recipe (400 epochs, then 100 more at horizon 30), 200-step "
                     "rollout. " + lead, "tab:mst_dr", dr_notes)
    tex += tex_table(wall, "Longer single-launch budgets, FNO, 200-step rollout. " + lead, "tab:mst_wall", wall_notes)
    with open(os.path.join(a.out_dir, "mst_appendix.tex"), "w") as f:
        f.write("\n".join(tex))
    print("\n".join(md))


if __name__ == "__main__":
    main()
