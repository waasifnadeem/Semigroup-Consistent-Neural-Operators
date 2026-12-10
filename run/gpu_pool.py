"""Run a list of shell commands on a pool of GPU slots.

The job file has one job per line: <name><TAB><command>. The token {gpu} in a command is
replaced by the GPU index of the slot that runs it. Each job logs to <log-dir>/<name>.log and a
job whose log already ends with the marker line is skipped, so the runner can be restarted.

  python -m run.gpu_pool --jobs jobs.tsv --gpus 0 1 2 3 --per-gpu 2 --log-dir logs
"""
import argparse
import os
import queue
import subprocess
import threading
import time

MARK = "[gpu_pool] exit=0"


def done(log):
    if not os.path.exists(log):
        return False
    with open(log, errors="replace") as f:
        return MARK in f.read()[-200:]


def worker(gpu, jobs, log_dir):
    while True:
        try:
            name, cmd = jobs.get_nowait()
        except queue.Empty:
            return
        log = os.path.join(log_dir, name + ".log")
        if done(log):
            print(f"skip  {name}", flush=True)
            continue
        t0 = time.time()
        print(f"start {name} gpu={gpu}", flush=True)
        with open(log, "w") as f:
            rc = subprocess.call(cmd.replace("{gpu}", str(gpu)), shell=True, stdout=f, stderr=subprocess.STDOUT)
            f.write(f"\n[gpu_pool] exit={rc}\n")
        print(f"end   {name} gpu={gpu} exit={rc} {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpus", nargs="+", required=True)
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--log-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.log_dir, exist_ok=True)
    jobs = queue.Queue()
    with open(a.jobs) as f:
        for line in f:
            if line.strip():
                jobs.put(tuple(line.rstrip("\n").split("\t", 1)))
    threads = [threading.Thread(target=worker, args=(g, jobs, a.log_dir))
               for g in a.gpus for _ in range(a.per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
