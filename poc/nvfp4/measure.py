#!/usr/bin/env python3
"""Runs a command and records GPU memory and the RSS of its process tree to a CSV every second.

  python measure.py LOG_PREFIX -- COMMAND...

Writes LOG_PREFIX.csv (samples), LOG_PREFIX.log (the command's output) and LOG_PREFIX.summary.txt.
"""
import subprocess
import sys
import time

import psutil
import pynvml

prefix, cmd = sys.argv[1], sys.argv[3:]
pynvml.nvmlInit()
gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
MB = 1 << 20


def sample(root):
    try:
        procs = [root] + root.children(recursive=True)
    except psutil.NoSuchProcess:
        return None
    pids, rss = set(), 0
    for p in procs:
        try:
            rss += p.memory_info().rss
            pids.add(p.pid)
        except psutil.Error:
            pass
    own = 0
    for q in pynvml.nvmlDeviceGetComputeRunningProcesses(gpu):
        if q.pid in pids and q.usedGpuMemory:
            own += q.usedGpuMemory
    total = pynvml.nvmlDeviceGetMemoryInfo(gpu).used
    util = pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu
    vm = psutil.virtual_memory()
    return own / MB, total / MB, util, rss / MB, (vm.total - vm.available) / MB, psutil.swap_memory().used / MB


base_gpu = pynvml.nvmlDeviceGetMemoryInfo(gpu).used / MB
base_ram = (psutil.virtual_memory().total - psutil.virtual_memory().available) / MB
t0 = time.time()
rows = []
with open(prefix + ".log", "w") as log, open(prefix + ".csv", "w") as csv:
    csv.write("elapsed_s,gpu_proc_mb,gpu_total_mb,gpu_util_pct,rss_mb,sys_used_mb,swap_used_mb\n")
    child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    root = psutil.Process(child.pid)
    while child.poll() is None:
        s = sample(root)
        if s:
            rows.append(s)
            csv.write(f"{time.time() - t0:.0f}," + ",".join(f"{v:.0f}" for v in s) + "\n")
            csv.flush()
        time.sleep(1)
wall = time.time() - t0
col = lambda i: [r[i] for r in rows] or [0]
summary = (
    f"command: {' '.join(cmd)}\n"
    f"exit code: {child.returncode}\n"
    f"wall time: {wall:.1f} s ({wall / 60:.1f} min)\n"
    f"GPU memory, this process: peak {max(col(0)):.0f} MiB, mean {sum(col(0)) / len(col(0)):.0f} MiB\n"
    f"GPU memory, whole card:   peak {max(col(1)):.0f} MiB (before start {base_gpu:.0f} MiB)\n"
    f"GPU utilisation: mean {sum(col(2)) / len(col(2)):.0f} %\n"
    f"RAM, process tree RSS: peak {max(col(3)):.0f} MiB, mean {sum(col(3)) / len(col(3)):.0f} MiB\n"
    f"RAM, system used:      peak {max(col(4)):.0f} MiB (before start {base_ram:.0f} MiB)\n"
    f"swap used: peak {max(col(5)):.0f} MiB\n"
    f"samples: {len(rows)}\n"
)
open(prefix + ".summary.txt", "w").write(summary)
print(summary)
sys.exit(child.returncode)
