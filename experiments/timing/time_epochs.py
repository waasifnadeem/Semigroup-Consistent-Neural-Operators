"""Wall-clock seconds per training epoch of the training methods on one task.

Each arm runs the command that experiments/fixed_step/recipe.py or
experiments/step_conditioned/recipe.py gives for the (task, backbone) cell, through the
unmodified trainer (run.train, run.train_physics or run.train_staged), with only the epoch
count, the output location and the dataset cache location replaced. Arms:

  baseline        one-step data loss, fixed step
  mst             the asg_hyb cell with a single launch (--n-starts 1)
  asg_hyb         ASG-Hyb (first phase where the recipe has two)
  baseline_delta  step-conditioned one-step baseline
  asg_data        ASG-Data

An epoch is timed from the trainer's model.train() call at its start to the scheduler step that
follows its last batch, with torch.cuda.synchronize() before both time.perf_counter() stamps.
Checkpoint writes, validation rollouts and log lines fall outside that interval, as they do in
the trainers' own per-epoch timers. Epoch 1 carries cuDNN and FFT warmup, so the summary is the
median over epochs 2..N.

One JSON per arm is written to <out-root>/<task>__<arm>.json. Checkpoints and logs go to a
scratch directory under <out-root>/work that is removed afterwards. The dataset cache is read
through symlinks placed in that scratch directory, so the cache directory itself is never
written to.

Select the GPU with CUDA_VISIBLE_DEVICES and keep it free of other jobs. The GPU is queried with
nvidia-smi before the first arm and after every arm; the call stops if another process holds
memory on it or it is busy, unless --allow-shared is given. The observed state is stored in the
JSON (gpu_shared, gpu_before, gpu_other_processes_after). An existing JSON is kept only if it was
written for the same seed, backbone and epoch count on a GPU that was not shared; anything else
is timed again.

The dataset is loaded once and shared by all arms of a call, and it lives on the GPU, so the
reported peak memory (reset at the start of the first timed epoch) includes it;
gpu_mem_before_first_epoch_mb holds the part that is not training. run.train_physics sets
PYTORCH_CUDA_ALLOC_CONF before CUDA starts; the allocator reads it once, during the first arm of
a call (the value in effect is stored as cuda_alloc_conf), so pass one arm per call (--arms) to
reproduce the allocator setting of each trainer exactly.

  CUDA_VISIBLE_DEVICES=0 python experiments/timing/time_epochs.py --task advection_1d \
      --out-root /path/to/timing
"""
import argparse
import contextlib
import functools
import gc
import importlib
import inspect
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from unittest import mock

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import run.train as generic_trainer
import run.train_physics as physics_trainer
import run.train_staged as staged_trainer
import run.trainer as trainer_module
from setup import paths
from setup.registry import TASK_NAMES, get_task

# arm -> (recipe package, recipe method, flags replaced or added on the recipe command)
ARMS = {
    "baseline":       ("fixed_step", "baseline", {}),
    "mst":            ("fixed_step", "asg_hybrid", {"--n-starts": "1"}),
    "asg_hyb":        ("fixed_step", "asg_hybrid", {}),
    "baseline_delta": ("step_conditioned", "baseline", {}),
    "asg_data":       ("step_conditioned", "asg_hybrid", {}),
}
TRAINERS = {"run.train": generic_trainer, "run.train_physics": physics_trainer,
            "run.train_staged": staged_trainer}
BUSY_UTILIZATION_PCT = 10
BUSY_MEMORY_MB = 256


def gpu_state():
    """State of the selected GPU from nvidia-smi, or None if it cannot be queried.

    Returns utilization_pct, memory_used_mb (all processes) and other_processes, the
    (pid, memory in MB) pairs of compute processes other than this one.
    """
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]

    def query(what, fields):
        out = subprocess.run(["nvidia-smi", f"--query-{what}={fields}", "--format=csv,noheader,nounits",
                              "-i", device], capture_output=True, text=True, check=True, timeout=60).stdout
        return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]

    try:
        (utilization, memory), = query("gpu", "utilization.gpu,memory.used")
        others = [[int(pid), float(mem)] for pid, mem in query("compute-apps", "pid,used_memory")
                  if int(pid) != os.getpid()]
        return dict(utilization_pct=float(utilization), memory_used_mb=float(memory), other_processes=others)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def idle_gpu_state(attempts=5, wait=2.0):
    """(state, shared) before this process uses the GPU; polls briefly so that the utilisation
    sample left by a process that has just exited is not mistaken for a running job."""
    for attempt in range(attempts):
        state = gpu_state()
        shared = (state is None or bool(state["other_processes"])
                  or state["memory_used_mb"] > BUSY_MEMORY_MB
                  or state["utilization_pct"] > BUSY_UTILIZATION_PCT)
        if not shared or state is None or state["other_processes"]:
            break
        if attempt + 1 < attempts:
            time.sleep(wait)
    return state, shared


def reusable(path, a):
    """True if the JSON at path is a clean timing of the same cell settings."""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return False
    same = all(d.get(k) == v for k, v in (("seed", a.seed), ("backbone", a.backbone), ("epochs", a.epochs)))
    return same and (a.allow_shared or d.get("gpu_shared") is False)


def recipe_commands(package, task, backbone, methods, seed):
    """Shell commands of experiments/<package>/recipe.py for the given methods of one cell."""
    recipe = importlib.import_module(f"experiments.{package}.recipe")
    return {m: recipe.recipe(task, backbone, m, seed)["cmd"] for m in methods}


def split_command(cmd):
    """(trainer, argv, n_phases) of a recipe command; only the first '&&' phase is kept."""
    phases = cmd.split(" && ")
    tokens = shlex.split(phases[0])
    for i, tok in enumerate(tokens):
        if tok in TRAINERS:
            return tok, tokens[i + 1:], len(phases)
    raise ValueError(f"no known trainer in recipe command: {cmd}")


def set_flag(argv, flag, value):
    if flag in argv:
        argv[argv.index(flag) + 1] = value
    else:
        argv += [flag, value]


class EpochTimer:
    """Stamps each epoch between the outermost Module.train(True) and the next scheduler step."""

    def __init__(self):
        self.seconds, self.model, self.mem_at_start = [], None, None
        self._t0, self._depth = None, 0

    @staticmethod
    def _now():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def patches(self):
        timer = self
        module_train = torch.nn.Module.train
        scheduler_step = torch.optim.lr_scheduler.LRScheduler.step

        def train(module, mode=True):
            outermost = timer._depth == 0
            timer._depth += 1
            try:
                out = module_train(module, mode)
            finally:
                timer._depth -= 1
            if outermost and mode:
                if timer._t0 is not None:
                    raise RuntimeError("model.train() called twice within one epoch")
                if timer.model is None:
                    timer.model = module
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                        timer.mem_at_start = torch.cuda.memory_allocated()
                timer._t0 = timer._now()
            return out

        def step(scheduler, *args, **kwargs):
            if timer._t0 is not None:
                timer.seconds.append(timer._now() - timer._t0)
                timer._t0 = None
            return scheduler_step(scheduler, *args, **kwargs)

        return [mock.patch.object(torch.nn.Module, "train", train),
                mock.patch.object(torch.optim.lr_scheduler.LRScheduler, "step", step)]


def recording(fn, record):
    """fn, unchanged, with its scalar arguments (defaults included) copied into record."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        for name, value in bound.arguments.items():
            if name in ("save_dir", "device", "log_prefix"):
                continue
            if isinstance(value, (bool, int, float, str, type(None))):
                record[name] = value
            elif isinstance(value, (list, tuple)) and all(isinstance(v, (int, float)) for v in value):
                record[name] = list(value)
        return fn(*args, **kwargs)

    return wrapper


def link_cache(cache_roots, task, work):
    """Directory of symlinks to the cache files of `task`; returns (its parent, source directory)."""
    for root in cache_roots:
        src = os.path.join(root, task)
        if os.path.isdir(src) and any(f.endswith(".npz") for f in os.listdir(src)):
            dst = os.path.join(work, "dataset_cache", task)
            os.makedirs(dst)
            for name in os.listdir(src):
                os.symlink(os.path.join(os.path.abspath(src), name), os.path.join(dst, name))
            return os.path.dirname(dst), src
    raise FileNotFoundError(f"no <cache-root>/{task}/*.npz under any of {cache_roots}")


def share_dataset(spec, cache_dir):
    """Point the task's loader at cache_dir and load the dataset once for all arms."""
    loader, loaded = spec.data_loader, {}

    def data_loader(**kwargs):
        kwargs["cache_dir"] = cache_dir
        kwargs["device"] = "cuda"
        key = json.dumps(kwargs, sort_keys=True, default=str)
        if key not in loaded:
            loaded[key] = loader(**kwargs)
        return loaded[key]

    spec.data_loader = data_loader


def run_arm(trainer, argv, run_dir, cache_root, task, record):
    """Call the trainer's main() on argv with every output redirected into run_dir."""
    argv = list(argv)
    module = TRAINERS[trainer]
    patches = [mock.patch.object(trainer_module, "train", recording(trainer_module.train, record))]
    if trainer == "run.train":
        argv += ["--out-root", run_dir, "--cache-dir", os.path.join(cache_root, task),
                 "--no-resume", "--device", "cuda"]
        patches.append(mock.patch.object(module, "train", recording(module.train, record)))
    elif trainer == "run.train_physics":
        argv += ["--out-root", run_dir, "--cache-root", cache_root,
                 "--gpu", os.environ.get("CUDA_VISIBLE_DEVICES", "0")]
    else:
        argv += ["--out-root", run_dir, "--cache-dir", os.path.join(cache_root, task), "--device", "cuda"]
        patches += [mock.patch.object(module, "train_loop_baseline",
                                      recording(module.train_loop_baseline, record)),
                    mock.patch.object(module, "train_loop_asg", recording(module.train_loop_asg, record))]
    timer = EpochTimer()
    stdout, stderr = sys.stdout, sys.stderr
    with contextlib.ExitStack() as stack:
        for p in patches + timer.patches() + [mock.patch.object(sys, "argv", [trainer] + argv)]:
            stack.enter_context(p)
        try:
            module.main()
        finally:
            sys.stdout, sys.stderr = stdout, stderr
    return timer, argv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=TASK_NAMES)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--backbone", default="fno")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out-root", required=True, help="JSON files and the scratch directory go here")
    ap.add_argument("--cache-root", nargs="+", default=[paths.CACHE_ROOT],
                    help="dataset cache roots holding <task>/*.npz; the first one that has the task is used "
                         "(default: ASG_CACHE_ROOT)")
    ap.add_argument("--keep-work", action="store_true", help="keep the scratch directory (checkpoints, logs)")
    ap.add_argument("--force", action="store_true", help="re-time arms whose JSON already exists")
    ap.add_argument("--allow-shared", action="store_true",
                    help="run although other processes use the GPU; the JSON is marked gpu_shared")
    a = ap.parse_args()
    gpu_before, shared_before = idle_gpu_state()
    if shared_before and not a.allow_shared:
        sys.exit(f"[time_epochs] the GPU is in use or could not be queried ({gpu_before}); "
                 "timings would not be clean. Pick an idle GPU or pass --allow-shared.")
    if not torch.cuda.is_available():
        sys.exit("time_epochs.py needs a CUDA device")
    if a.epochs < 2:
        sys.exit("--epochs must be at least 2 (epoch 1 is excluded from the summary)")

    os.makedirs(os.path.join(a.out_root, "work"), exist_ok=True)
    work = tempfile.mkdtemp(prefix=f"{a.task}__", dir=os.path.join(a.out_root, "work"))
    cache_root, cache_src = link_cache(a.cache_root, a.task, work)
    share_dataset(get_task(a.task), os.path.join(cache_root, a.task))

    commands = {}
    for package in ("fixed_step", "step_conditioned"):
        methods = sorted({ARMS[arm][1] for arm in a.arms if ARMS[arm][0] == package})
        if methods:
            cmds = recipe_commands(package, a.task, a.backbone, methods, a.seed)
            commands.update({(package, m): c for m, c in cmds.items()})

    failed, contended, cuda_used, alloc_conf = [], [], False, None
    for arm in a.arms:
        out_json = os.path.join(a.out_root, f"{a.task}__{arm}.json")
        if os.path.exists(out_json) and not a.force:
            if reusable(out_json, a):
                print(f"[time_epochs] skip {a.task}/{arm}: {out_json} exists", flush=True)
                continue
            print(f"[time_epochs] {a.task}/{arm}: {out_json} is from other settings or a shared GPU, "
                  "timing again", flush=True)
        package, method, overrides = ARMS[arm]
        trainer, argv, n_phases = split_command(commands[(package, method)])
        set_flag(argv, "--epochs", str(a.epochs))
        for flag, value in overrides.items():
            set_flag(argv, flag, value)
        run_dir = os.path.join(work, arm)
        os.makedirs(run_dir)
        if cuda_used:
            gc.collect()
            torch.cuda.empty_cache()
        record = {}
        print(f"[time_epochs] {a.task}/{arm}: {trainer} {' '.join(argv)}", flush=True)
        try:
            timer, full_argv = run_arm(trainer, argv, run_dir, cache_root, a.task, record)
            if len(timer.seconds) != a.epochs:
                raise RuntimeError(f"timed {len(timer.seconds)} epochs, expected {a.epochs}")
        except (Exception, SystemExit):
            traceback.print_exc()
            failed.append(arm)
            continue
        finally:
            if not cuda_used:
                alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
            cuda_used = True
        gpu_after = gpu_state()
        others_after = None if gpu_after is None else gpu_after["other_processes"]
        shared = shared_before or others_after is None or bool(others_after)
        if shared:
            contended.append(arm)
        tail = timer.seconds[1:]
        result = dict(
            task=a.task, arm=arm, backbone=a.backbone, seed=a.seed, epochs=a.epochs,
            recipe=f"experiments/{package}/recipe.py:{method}", recipe_phases=n_phases,
            trainer=trainer, argv=[v.replace(work, "<work>") for v in full_argv],
            dataset_cache="/".join(os.path.abspath(cache_src).split(os.sep)[-2:]),
            epoch_seconds=timer.seconds,
            median_seconds=statistics.median(tail), min_seconds=min(tail), max_seconds=max(tail),
            summary_epochs=f"2..{a.epochs}",
            batch_size=record.get("batch_size"),
            batches_per_epoch=record.get("batches_per_epoch", record.get("bpe")),
            n_params=sum(p.numel() for p in timer.model.parameters()),
            gpu_name=torch.cuda.get_device_name(0),
            gpu_shared=shared, gpu_before=gpu_before, gpu_other_processes_after=others_after,
            peak_gpu_mem_mb=torch.cuda.max_memory_allocated() / 2**20,
            gpu_mem_before_first_epoch_mb=timer.mem_at_start / 2**20,
            torch_version=torch.__version__,
            cuda_alloc_conf=alloc_conf,
            trainer_args=record,
        )
        with open(out_json, "w") as f:
            json.dump(result, f, indent=1)
        print(f"[time_epochs] {a.task}/{arm}: median {result['median_seconds']:.3f} s/epoch "
              f"(epochs {result['summary_epochs']}) -> {out_json}", flush=True)
        del timer

    if not a.keep_work and not failed:
        shutil.rmtree(work)
    if failed:
        sys.exit(f"[time_epochs] failed arms: {' '.join(failed)} (scratch kept at {work})")
    if contended and not a.allow_shared:
        sys.exit(f"[time_epochs] another process used the GPU during: {' '.join(contended)}; "
                 "their JSON files are marked gpu_shared and will be timed again on the next call")


if __name__ == "__main__":
    main()
