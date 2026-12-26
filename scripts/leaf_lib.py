#!/usr/bin/env python3
"""Library of synthesized leaf modules: one multiplier or two-input adder per combination of widths.

P4's hierarchical synthesis maps every leaf module on its own and only then flattens, so a design is
exactly its leaves plus flip-flops.  Each leaf is therefore synthesized once, with the same Yosys flow
as p4_run.stage_syn minus the flattening, and kept in a JSON cache.  The cache is dropped when the
liberty file, the Yosys version, the flow or the leaf templates change (`stamp`)."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from emit_verilog import leaf_add_text, leaf_mul_text
from flow_const import LIB, ROOT, sh
from liberty import Cell, load_lib

LeafKey = tuple[str, int, int, int, int]  # ("mul" | "add", bits of a, bits of c, bits of y, +1 | -1: a - c)

FLOW = ["read_liberty -lib {lib}", "read_verilog {src}", "synth", "dfflibmap -liberty {lib}", "abc -liberty {lib}",
        "opt_clean -purge", "setundef -zero", "hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z", "check -assert",
        "write_verilog -noattr -noexpr {out}", ""]


def leaf_text(key: LeafKey) -> str:
    kind, wa, wc, wy, sign = key
    name = module_name(key)
    return leaf_mul_text(name, wa, wc, wy) if kind == "mul" else leaf_add_text(name, wa, wc, wy, "+" if sign > 0 else "-")


def module_name(key: LeafKey) -> str:
    kind, wa, wc, wy, sign = key
    return f"leaf_{kind}_{wa}_{wc}_{wy}_{'p' if sign > 0 else 'm'}"


@lru_cache(maxsize=None)
def current_stamp() -> str:
    h = hashlib.sha256(Path(LIB).read_bytes())
    h.update(subprocess.run(["yosys", "-V"], check=True, capture_output=True).stdout)
    h.update("\n".join(FLOW + [leaf_text(("mul", 2, 3, 4, 1)), leaf_text(("add", 2, 3, 4, 1)),
                               leaf_text(("add", 2, 3, 4, -1))]).encode())
    return h.hexdigest()


class Leaf:
    """Mapped cells of one leaf.  a, c, y: net name of each port bit; load: pin capacitance (fF) per net
    from the leaf's own cells; cells: (cell, {pin: net}) in topological order."""

    def __init__(self, key: LeafKey, cells: list, alias: dict[str, str], lib: dict[str, Cell]):
        def net(n):
            while n in alias:
                n = alias[n]
            return n
        port = lambda p, w: [f"{p}[{i}]" if w > 1 else p for i in range(w)]
        _, wa, wc, wy, _ = key
        self.a, self.c, self.y = port("a", wa), port("c", wc), [net(n) for n in port("y", wy)]
        rest = [(c, {p: net(n) for p, n in pins.items()}) for c, pins in cells]
        self.area = sum(lib[c].area for c, _ in rest)
        self.load: dict[str, float] = {}
        for c, pins in rest:
            for p, cap in lib[c].cap.items():
                self.load[pins[p]] = self.load.get(pins[p], 0.0) + cap
        known, self.cells = set(self.a + self.c), []
        while rest:
            ready = [q for q in rest if all(q[1][p] in known for p in lib[q[0]].cap)]
            assert ready, (key, "feedback or undriven net")
            self.cells += ready
            known.update(n for c, pins in ready for p, n in pins.items() if p in lib[c].fn)
            rest = [q for q in rest if q not in ready]
        assert set(self.y) <= known - set(self.a + self.c), (key, "output bit wired to an input")


def _synthesize(keys: list[LeafKey]) -> dict[LeafKey, dict]:
    with tempfile.TemporaryDirectory() as td:
        src, out, ys = (Path(td) / n for n in ("leaves.v", "mapped.v", "syn.ys"))
        src.write_text("".join(map(leaf_text, keys)))
        ys.write_text("\n".join(FLOW).format(lib=LIB, src=src, out=out))
        sh(["yosys", "-q", "-s", str(ys)], timeout=3600)
        text = out.read_text().replace("\\", "")
    res = {}
    for k in keys:
        body = text[text.index(f"module {module_name(k)}("):]
        body = body[: body.index("endmodule")]
        cells = [(c, {p: n.strip() for p, n in re.findall(r"\.(\w+)\((.*?)\)", conn)})
                 for c, _, conn in re.findall(r"\n  (\w+) (\S+) \(\n(.*?)\n  \);", body, re.S)]
        alias = dict(re.findall(r"\n  assign (\S+) = (\S+);", body))
        assert body.count("\n  assign ") == len(alias), (k, "assign form not understood")
        res[k] = {"cells": cells, "alias": alias}
    return res


class LeafLib:
    def __init__(self, path: Path = ROOT / "build" / "estimator" / "leaves.json"):
        self.path, self.lib, self.stamp = Path(path), load_lib(), current_stamp()
        self._leaf: dict[LeafKey, Leaf] = {}
        self._raw: dict[LeafKey, dict] = {}
        self._read()

    def _read(self) -> None:
        if self.path.exists():
            d = json.loads(self.path.read_text())
            if d["stamp"] == self.stamp:
                self._raw.update({tuple(k): v for k, v in d["leaves"]})

    def ensure(self, keys) -> None:
        """Synthesize the missing leaves in one Yosys run and add them to the cache (process-safe)."""
        if all(k in self._raw for k in keys):
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._read()  # another process may have added them meanwhile
            missing = sorted(k for k in set(keys) if k not in self._raw)
            if not missing:
                return
            self._raw.update(_synthesize(missing))
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"stamp": self.stamp, "leaves": sorted(self._raw.items())}))
            os.replace(tmp, self.path)

    def __getitem__(self, key: LeafKey) -> Leaf:
        if key not in self._leaf:
            r = self._raw[key]
            self._leaf[key] = Leaf(key, r["cells"], r["alias"], self.lib)
        return self._leaf[key]
