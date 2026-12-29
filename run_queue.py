"""Runs the experiments listed in queue.txt one after another and waits for new lines.

Start it once from the repository root (caffeinate keeps the Mac awake):

    conda activate cs415-aid
    caffeinate -i python run_queue.py

Each line of queue.txt is one run, for example "B1_labels25 0" (model name and seed), or the name of a Python
script in this folder. Lines starting with # are ignored and finished runs are skipped. The output of every job
is written to logs/. Stop with Ctrl+C.

A run does not start while less than MIN_FREE_GB of disk space is free, and a running one is stopped below it.
"""

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

QUEUE = Path("queue.txt")
LOGS = Path("logs")
MIN_FREE_GB = 5

CONFIG = {
    "epochs": 20,
    "batch_size": 32,
    "lr": 1e-4,
    "head_lr": 1e-3,
    "weight_decay": 1e-4,
    "extra_ratio": 1.0,
    "scene_loss_weight": 1.0,
    "pretrained": True,
    "checkpoint_seeds": [0],  # weights are kept for the first seed only, to save disk space
}


def free_gb():
    return shutil.disk_usage(".").free / 1e9


def watch_disk():
    """Runs next to the training and ends the process when the disk is almost full."""
    while free_gb() >= MIN_FREE_GB:
        time.sleep(30)
    print(f"stopped: only {free_gb():.1f} GB of disk space left", flush=True)
    os._exit(3)


def train_one(model_name, seed):
    while free_gb() < MIN_FREE_GB:
        print(f"waiting: only {free_gb():.1f} GB of disk space left", flush=True)
        time.sleep(60)
    threading.Thread(target=watch_disk, daemon=True).start()

    from aidml import get_device, load_data, run_all

    data = load_data(Path("data/ucm")) if model_name.startswith("ucm-") else load_data()
    run_all(model_name, [seed], data, CONFIG, get_device())


def job_command(line):
    """Command and log name of one queue line."""
    parts = line.split()
    if len(parts) == 1 and Path(parts[0]).name == parts[0] and parts[0].endswith(".py"):
        return [sys.executable, "-u", parts[0]], Path(parts[0]).stem
    model_name, seed = parts[0], int(parts[1])
    return [sys.executable, "-u", "run_queue.py", model_name, str(seed)], f"{model_name}_seed{seed}"


def next_job(tried):
    for line in QUEUE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line in tried:
            continue
        parts = line.split()
        if len(parts) == 2 and Path(f"results/{parts[0]}_seed{parts[1]}.json").exists():
            continue
        return line
    return None


def main():
    LOGS.mkdir(exist_ok=True)
    QUEUE.touch()
    tried, done, last_change = set(), set(), QUEUE.stat().st_mtime
    print("Waiting for jobs in queue.txt (Ctrl+C to stop)")
    while True:
        # After an edit of queue.txt every unfinished line is tried again.
        if QUEUE.stat().st_mtime != last_change:
            tried, last_change = set(), QUEUE.stat().st_mtime
        line = next_job(tried | done)
        if line is None:
            time.sleep(15)
            continue
        tried.add(line)
        start = time.time()
        print(f"{time.strftime('%H:%M')} start  {line}", flush=True)
        try:
            command, log_name = job_command(line)
            with open(LOGS / f"{log_name}.log", "w") as log:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        except (ValueError, IndexError) as error:
            code = f"bad line: {error}"
        if code == 0:
            done.add(line)
        result = "done  " if code == 0 else f"FAILED ({code})"
        message = f"{time.strftime('%H:%M')} {result} {line} ({(time.time() - start) / 60:.1f} min)"
        print(message, flush=True)
        with open(LOGS / "queue.log", "a") as log:
            log.write(message + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        train_one(sys.argv[1], int(sys.argv[2]))
    else:
        main()
