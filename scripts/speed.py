#!/usr/bin/env python3
"""How long a guest takes to start, to answer, and to be gone.

    python3 scripts/speed.py target/nautra-linux
"""
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

program = sys.argv[1]
RUNS = 15


def measured(name, *arguments):
    answered, gone = [], []
    for _ in range(RUNS):
        begun = time.perf_counter()
        guest = subprocess.Popen([program, "pipe", "--offline", "--distro", "none", *arguments, "--", "echo", "here"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
        assert guest.stdout.readline() == b"here\n"
        answered.append(time.perf_counter() - begun)
        assert guest.wait() == 0
        gone.append(time.perf_counter() - begun)
    print(f"{name:32} answers after {statistics.median(answered) * 1000:5.0f} ms, gone after {statistics.median(gone) * 1000:5.0f} ms", flush=True)


subprocess.run([program, "fetch", "--distro", "none"], check=True)
with tempfile.TemporaryDirectory() as scratch:
    ready = pathlib.Path(scratch) / "ready"
    measured("booted")
    measured("booted, with 512 MiB", "--mem", "512")
    for memory in ("128", "512"):
        subprocess.run([program, "checkpoint", "--offline", "--distro", "none", "--mem", memory, "-o", ready], check=True)
        measured(f"from a checkpoint, {memory} MiB", "--mem", memory, "--from", str(ready))
    subprocess.run([program, "exec", "--offline", "--distro", "none", "--times", "--", "true"], check=True)
