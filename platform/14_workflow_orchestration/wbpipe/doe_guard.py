"""Memory guard of the FE campaign (wbpipe.doe_fe): runs the DoE as one-process instances, as many as the free memory carries, and
keeps the Mac out of a memory panic.

On 21 Nov 2026 the Mac restarted (watchdog panic, compressor at 100 % of its segments, 41 swap files) while the DoE ran with 4
processes next to the other sessions. One M7 case takes 1-2 GB. The instances share the campaign through claims (work/claims), so
the guard can add one when memory is free (another job ended, e.g. a mesh study) and take one away when memory is short. It reads
the system-wide free memory of macOS (``memory_pressure``) every ``--every`` seconds:

    all instances > --hard GB      -> SIGTERM the newest instance (one case takes 3.5-5 GB, the largest 6.5 GB and more)
    an instance > --inst-max GB    -> SIGTERM it (footprint: resident + compressed + swapped); its case is listed in work/too_big.txt,
                                      a case listed twice is left out of the campaign
    swap rise > --swap-kill GB     -> SIGTERM the newest instance, one every 30 s (swap fills while "free" still looks fine); the rise
                                      counts from the lowest swap seen since the guard started, so swap of other jobs does not count
    free < kill                    -> SIGTERM the newest instance (its case is freed and solved later), one every 30 s
    free < pause                   -> SIGSTOP every instance (the cases stop growing and resume where they were)
    free >= resume                 -> SIGCONT
    paused longer than 15 min      -> SIGTERM the newest instance, so the others can go on
    free >= up for --up-hold s     -> one more instance (up to --max), at most one per --gap s: a new case needs minutes to grow;
                                      only while the instances' footprints plus --inst-need fit in --budget GB and the swap rise < --swap-kill / 2

22 Nov 2026: two instances whose persistent workers had grown to 20 GB each brought swap to 41 of 41 GB while memory_pressure still
read 35 % free; since then each case gets a fresh worker (wbpipe.doe_fe) and the guard watches footprints and swap.
    no instance and free >= restart -> launch one (not within 5 min of a stop)

The guard ends when the campaign is complete. Stopping the guard (SIGTERM, Ctrl-C) stops its instances.

    nohup caffeinate -i python -m wbpipe.doe_guard &
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

from .doe_fe import STAGE


def free_percent() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage:\s*(\d+)%", out).group(1))


def footprint_gb(pid: int) -> float:
    """The phys_footprint of a process (what Activity Monitor calls Memory: resident, compressed and swapped)."""
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB)", out)
    return float(m.group(1)) * {"KB": 2**-20, "MB": 2**-10, "GB": 1.0}[m.group(2)] if m else 0.0


def group_pids(p: subprocess.Popen) -> list[int]:
    try:
        root = psutil.Process(p.pid)
        return [p.pid] + [q.pid for q in root.children(recursive=True)]
    except psutil.Error:
        return []


def group_gb(p: subprocess.Popen) -> float:
    return sum(footprint_gb(q) for q in group_pids(p))


def rss_gb(p: subprocess.Popen) -> float:
    try:
        root = psutil.Process(p.pid)
        return sum(q.memory_info().rss for q in [root] + root.children(recursive=True)) / 2**30
    except psutil.Error:
        return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=2, help="instances at the start")
    ap.add_argument("--max", type=int, default=4, help="instances at most (4 x 3 threads on the 10 cores)")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--sets", default="reference,screening,validation,fill,test,noise")
    ap.add_argument("--kill", type=int, default=12); ap.add_argument("--pause", type=int, default=20)
    ap.add_argument("--resume", type=int, default=30); ap.add_argument("--restart", type=int, default=40)
    ap.add_argument("--up", type=int, default=45); ap.add_argument("--up-hold", type=int, default=300)
    ap.add_argument("--gap", type=int, default=900); ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--inst-max", type=float, default=10.0, help="GB footprint of one instance that stops it")
    ap.add_argument("--inst-need", type=float, default=3.0, help="GB a new instance is expected to need (one case: 1-2 GB)")
    ap.add_argument("--budget", type=float, default=10.0, help="GB footprint of all instances that no new instance may exceed")
    ap.add_argument("--hard", type=float, default=12.0, help="GB footprint of all instances that stops the newest one")
    ap.add_argument("--swap-kill", type=float, default=12.0, help="GB of swap rise that stops the newest instance")
    a = ap.parse_args()
    STAGE.mkdir(parents=True, exist_ok=True)
    log_doe = open(STAGE / "doe_log.txt", "a"); glog = open(STAGE / "doe_guard_log.txt", "a")
    runs: dict[str, subprocess.Popen] = {}                       # tag -> instance, in launch order
    paused, paused_since, last_change, last_kill, high_since = False, 0.0, 0.0, 0.0, None
    finished, sweep = False, None

    def say(msg):
        glog.write(f"{time.strftime('%d %b %H:%M:%S')} {msg}\n"); glog.flush()

    def launch():
        nonlocal last_change
        tag = next(t for t in "ABCDEFGH" if t not in runs)
        cmd = ["nice", "-n", "10", sys.executable, "-m", "wbpipe", "doe", "--processes", "1", "--threads", str(a.threads),
               "--sets", a.sets, "--tag", tag]
        p = subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1], stdout=log_doe, stderr=subprocess.STDOUT, start_new_session=True)
        runs[tag] = p; last_change = time.time()
        say(f"launch {tag} (pid {p.pid}): {len(runs)} instances, free {free_percent()} %")
        return tag

    def stop(tag, why):
        nonlocal last_change, last_kill
        p = runs.pop(tag)
        say(f"stop {tag} ({why}, footprint {group_gb(p):.1f} GB): {len(runs)} instances left")
        try:
            os.killpg(p.pid, signal.SIGCONT); os.killpg(p.pid, signal.SIGTERM); p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL); p.wait()
        except ProcessLookupError:
            pass
        last_change = last_kill = time.time()

    def signal_all(sig):
        for p in runs.values():
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass

    def quit_(*_):
        for t in list(runs):
            stop(t, "guard stopped")
        say("guard stopped"); sys.exit(0)

    signal.signal(signal.SIGTERM, quit_); signal.signal(signal.SIGINT, quit_)
    say(f"guard: {a.min}..{a.max} instances x {a.threads} threads; kill <{a.kill} %, pause <{a.pause} %, resume >={a.resume} %, "
        f"add >={a.up} % for {a.up_hold} s; instance <= {a.inst_max} GB, add while all + {a.inst_need} <= {a.budget} GB, stop newest > {a.hard} GB, swap rise <= {a.swap_kill} GB")
    swap_low = psutil.swap_memory().used / 2**30
    for _ in range(a.min):
        launch()
    n = 0
    while True:
        time.sleep(a.every); n += 1; now = time.time()
        for t, p in list(runs.items()):                              # instances that ended by themselves
            if p.poll() is None:
                continue
            runs.pop(t)
            if p.returncode == 0:
                say(f"{t} ended: nothing left for it to claim"); finished = True
                if t == sweep and now - last_change < 300:
                    say("campaign complete"); return
            else:
                say(f"{t} crashed with code {p.returncode} (see doe_log.txt)")
                if not runs:
                    say("no instance left after a crash: guard ends"); return
        if finished and not runs:                                    # a sweep picks up the cases of killed instances
            sweep = launch(); continue
        free = free_percent()
        swap = psutil.swap_memory().used / 2**30
        if swap < swap_low:                                          # the lowest swap seen: what other jobs had already
            swap_low = swap
        swap_rise = swap - swap_low
        fp = {t: group_gb(p) for t, p in runs.items()}
        if n % 30 == 0:
            say(f"free {free} %, swap {swap:.1f} GB (rise {swap_rise:.1f}), " + ", ".join(f"{t} {g:.1f} GB" for t, g in fp.items()) + (" (paused)" if paused else ""))
        big = [t for t, g in fp.items() if g > a.inst_max]
        if big:
            t = big[0]; pids = set(group_pids(runs[t]))
            for c in (STAGE / "work" / "claims").glob("*"):
                try:
                    if int(c.read_text() or 0) in pids:
                        with open(STAGE / "work" / "too_big.txt", "a") as fh:
                            fh.write(c.name + "\n")
                        say(f"{t} case {c.name} is over {a.inst_max} GB (listed in work/too_big.txt)")
                except (ValueError, FileNotFoundError):
                    pass
            stop(t, "over the limit"); continue
        if len(runs) > 1 and sum(fp.values()) > a.hard and now - last_kill > 30:
            stop(list(runs)[-1], f"all instances {sum(fp.values()):.1f} GB"); continue
        if runs and swap_rise > a.swap_kill and now - last_kill > 30:
            stop(list(runs)[-1], f"swap rose {swap_rise:.1f} GB")
            # the swap that is left now belongs to other jobs: count the next rise from here, else the guard stops and relaunches in a loop
            swap_low = psutil.swap_memory().used / 2**30
            continue
        if runs and free < a.kill and now - last_kill > 30:
            stop(list(runs)[-1], f"free {free} %")
        elif runs and free < a.pause and not paused:
            signal_all(signal.SIGSTOP); paused, paused_since = True, now
            say(f"pause all: free {free} %")
        elif paused and free >= a.resume:
            signal_all(signal.SIGCONT); paused = False
            say(f"resume all: free {free} %")
        elif paused and now - paused_since > 900 and len(runs) > 1:
            stop(list(runs)[-1], "paused 15 min"); paused_since = now
        elif not runs and not finished and free >= a.restart and now - last_kill > 300:
            # 23 Nov 2026: another job (scan pipeline, 2 x 15 GB) filled the swap; the guard relaunched every 10 s and the Mac
            # panicked. After a stop, wait 5 min: the memory may belong to another job.
            launch()
        high_since = (high_since or now) if (free >= a.up and not paused) else None
        if (high_since and now - high_since >= a.up_hold and now - last_change >= a.gap and len(runs) < a.max
                and not finished and not paused and sum(fp.values()) + a.inst_need <= a.budget and swap_rise < a.swap_kill / 2):
            launch(); high_since = None


if __name__ == "__main__":
    main()
