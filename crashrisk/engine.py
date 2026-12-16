"""Run the C++ engine from Python."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def binary() -> Path:
    for name in ("build/engine.exe", "build/engine"):
        if (ROOT / name).exists():
            return ROOT / name
    raise FileNotFoundError("Build the engine first: cmake -B build && cmake --build build")


def estimate(mean, scale, dof, k, x, trials=2_000_000, threads=None, seed=42, method="importance"):
    """Probability that at least k assets return less than -x. dof=0 means normal."""
    lines = [f"{len(mean)} {dof!r}", " ".join(repr(float(v)) for v in mean)]
    lines += [" ".join(repr(float(v)) for v in row) for row in scale]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text("\n".join(lines))
        args = [binary(), path, k, x, trials, threads or os.cpu_count(), seed, method]
        done = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if done.returncode:
        raise ValueError(done.stderr.strip())
    return json.loads(done.stdout)
