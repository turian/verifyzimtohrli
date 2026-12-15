"""Linux CPU evidence for one command. Child stdout passes through, only CPU_PROFILE goes to stderr.

Usage: python3 -I -B scripts/profile_cpu.py -- COMMAND [ARG ...]
The optional perf stat estimate covers the whole invocation, including staging
and inherited workers. It cannot establish exclusive hardware or physical clock
accuracy in a guest. See https://man7.org/linux/man-pages/man1/perf-stat.1.html
and https://docs.kernel.org/admin-guide/pm/cpufreq.html.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path


def read(path):
    try:
        return path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return ""


def span(samples):
    return {"count": len(samples), "min": min(samples), "max": max(samples)} if samples else None


def snapshot(allowed, info, root):
    """Filter to the initial affinity mask. Snapshots are never an effective clock."""
    models, mhz = set(), []
    for block in info.split("\n\n"):
        fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
        fields = {k.strip(): v.strip() for k, v in fields.items()}
        cpu = fields.get("processor", "")
        if not cpu.isdecimal() or int(cpu) not in allowed:
            continue
        if fields.get("model name"):
            models.add(fields["model name"])
        try:
            value = float(fields.get("cpu MHz", ""))
            if math.isfinite(value) and value > 0:
                mhz.append(value)
        except ValueError:
            pass

    def frequencies(name):
        values = []
        for cpu in allowed:
            text = read(root / f"cpu{cpu}" / "cpufreq" / name).strip()
            if text.isdecimal() and int(text) > 0:
                values.append(int(text))
        return span(values)

    return {
        "models": sorted(models),
        "nominal_base_khz": frequencies("base_frequency"),
        "cpuinfo_cur_khz_snapshot": frequencies("cpuinfo_cur_freq"),
        "proc_mhz_snapshot": span(mhz),
    }


def counters(text):
    """Accept one full-coverage cycle count and one task-clock in milliseconds."""
    rows = {}
    for line in text.splitlines():
        fields = [field.strip() for field in line.split(";")]
        if len(fields) < 5 or not fields[0]:
            continue
        raw, unit, event, runtime, percent = fields[:5]
        if event not in ("cycles:uk", "task-clock:uk") or event in rows:
            return None
        try:
            if int(runtime) <= 0 or float(percent) != 100.0:
                return None
            if event == "cycles:uk" and unit == "":
                value = int(raw)
            elif event == "task-clock:uk" and unit in ("msec", "ms"):
                value = float(raw)
            else:
                return None
            if not math.isfinite(value) or value <= 0:
                return None
        except (ValueError, OverflowError):
            return None
        rows[event] = value
    if len(rows) != 2:
        return None
    cycles, ms = rows["cycles:uk"], rows["task-clock:uk"]
    ghz = cycles / ms / 1e6
    if not math.isfinite(ghz) or ghz <= 0:
        return None
    return {"cycles": cycles, "task_clock_ms": ms, "effective_ghz": ghz}


def perf_prefix(log):
    """Probe a disposable command first. Never replay the requested workload."""
    perf = shutil.which("perf")
    if not perf or not log:
        return []
    prefix = [perf, "stat", "--log-fd", str(log.fileno()), "-x", ";", "--no-big-num"]
    prefix.extend(["-e", "cycles:uk,task-clock:uk", "--"])
    try:
        probe = subprocess.run(
            [*prefix, "/usr/bin/true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(log.fileno(),),
            timeout=5,
            check=False,
        )
        log.seek(0)
        ok = probe.returncode == 0 and counters(log.read()) is not None
        log.seek(0)
        log.truncate()
        return prefix if ok else []
    except (OSError, subprocess.TimeoutExpired):
        return []


def main(argv):
    if len(argv) < 2 or argv[0] != "--":
        print(json.dumps({"schema": "CPU_PROFILE", "status": "INVALID_ARGUMENTS"}), file=sys.stderr)
        return 2
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        allowed = set()
    report = {
        "schema": "CPU_PROFILE",
        "architecture": os.uname().machine,
        "affinity_logical_cpus": len(allowed) or None,
        "scope": "whole invocation including staging and inherited workers",
        "effective_clock": "UNMEASURED",
        **snapshot(allowed, read(Path("/proc/cpuinfo")), Path("/sys/devices/system/cpu")),
    }
    with ExitStack() as stack:
        try:
            log = stack.enter_context(
                tempfile.TemporaryFile("w+", encoding="ascii", errors="replace")
            )
        except OSError:
            log = None
        prefix = perf_prefix(log)
        fds = (log.fileno(),) if prefix else ()
        start = time.perf_counter()
        try:
            code = subprocess.run(
                [*prefix, *argv[1:]],
                stderr=subprocess.DEVNULL,
                pass_fds=fds,
                check=False,
            ).returncode
        except FileNotFoundError:
            code = 127
        except OSError:
            code = 126
        report["wall_seconds"] = time.perf_counter() - start
        if code == 0 and prefix:
            try:
                log.seek(0)
                values = counters(log.read())
            except OSError:
                values = None
            if values:
                report.update(effective_clock="perf cycles:uk / task-clock:uk", **values)
    report["returncode"] = code
    print(json.dumps(report, allow_nan=False), file=sys.stderr)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
