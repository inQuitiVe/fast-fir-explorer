#!/usr/bin/env python3
"""Constants and helpers shared by the P4 flow (p4_run) and the estimator.  They live here so that
editing the P4 driver does not change the estimator's model files, whose hash keys every stored row."""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "p4"
LIB = WORK / "lib" / "NangateOpenCellLibrary_typical.lib"
NB = 600  # blocks simulated (cost_model.NBLK)
WARM = 100  # blocks before the activity window

GROUPS = (("mul", "u_mul_"), ("add", "u_add_"))  # cell-name prefixes; everything else is "top"


def group_of(cell_name: str) -> str:
    n = cell_name.lstrip("\\")
    return next((g for g, pre in GROUPS if n.startswith(pre)), "top")


PLANS = {64: [["P2"] * 6, ["P2"] * 4 + ["T4"], ["F2h"] * 3 + ["P2"] * 3],
         48: [["P3"] + ["P2"] * 4, ["P3"] + ["P2"] * 2 + ["T4"], ["F3h"] + ["F2h"] * 2 + ["P2"] * 2],
         32: [["P2"] * 5, ["P2"] * 3 + ["T4"], ["F2h"] * 2 + ["P2"] * 3]}


def sh(cmd, cwd=None, log=None, timeout=None):
    # own process group, so a timeout also stops grandchildren (yosys-abc outlived yosys once)
    pr = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          start_new_session=True)
    try:
        out, err = pr.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(pr.pid, signal.SIGKILL)
        pr.communicate()
        raise
    if log:
        Path(log).write_text(out + "\n--- stderr ---\n" + err)
    if pr.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({pr.returncode}); see {log}\n{err[-2000:]}")
    return out
