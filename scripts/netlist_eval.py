#!/usr/bin/env python3
"""Zero-delay energy of one mapped netlist, net by net.  The reference that checks the leaf estimator.

Every net is one Python integer whose bit k is the net's settled value in block k, so one pass over the
cells simulates all blocks.  Register outputs start at 0, as in rtl/tb.sv.  Energy, blocks WARM..NB-1:
  switching  1/2 C V^2 per transition, C = input-pin capacitance on the net
  internal   per output transition, the liberty internal_power groups averaged with the related pins'
             transitions as weights (CK: 1); each flip-flop adds two clock-pin transitions per block
  slew       (worst rise + worst fall) / 2 over all timing arcs; ports and the clock are ideal (0)
No wire load, no buffers, no glitches, no leakage.  A design with flip-flops must have no
combinational or registered feedback."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from envelope import BX
from flow_const import NB, WARM, group_of
from liberty import Cell, lookup1

VDD = 1.1


def compile_fn(expr: str, pins: list[str]):
    """Python function of the pins for a liberty expression; the caller masks the result."""
    e = expr.replace("!", "~").replace("*", "&").replace("+", "|").replace("\n", " ").strip()
    e = {"0": "0", "1": "-1"}.get(e, e)
    return eval(f"lambda {','.join(pins)}: {e}")


class Netlist:
    def __init__(self, path: Path, lib: dict[str, Cell]):
        text = Path(path).read_text()
        self.lib = lib
        norm = lambda s: s.replace("\\", "").replace(" ", "")
        cells = [(c, norm(nm), {p: norm(n) for p, n in re.findall(r"\.(\w+)\((.*?)\)", conn)})
                 for c, nm, conn in re.findall(r"\n  (\w+) (\S+) \(\n(.*?)\n  \);", text, re.S)]
        assert cells and all(c in lib for c, *_ in cells), "cell not in the library"
        assert not re.search(r"\n  assign ", text), "assign statements are not supported"
        self.L = (int(re.search(r"\n  input \[(\d+):0\] xbus;", text)[1]) + 1) // BX
        self.cells = self._order(cells)
        self.fns = {}
        self.load: dict[str, float] = {}
        for c, _, p in self.cells:
            for pin, cap in lib[c].cap.items():
                self.load[p[pin]] = self.load.get(p[pin], 0.0) + cap
            for o, e in lib[c].fn.items():
                if not lib[c].seq and (c, o) not in self.fns:
                    self.fns[c, o] = compile_fn(e, list(lib[c].cap))

    def _order(self, cells):
        """Topological order; flip-flops follow their D driver."""
        drv = {p[o]: k for k, (c, _, p) in enumerate(cells) for o in self.lib[c].fn if p.get(o)}
        fan, need = [[] for _ in cells], [0] * len(cells)
        for k, (c, _, p) in enumerate(cells):
            for pin in self.lib[c].cap:
                if pin != "CK" and p[pin] in drv:
                    fan[drv[p[pin]]].append(k)
                    need[k] += 1
        ready, out = [k for k, n in enumerate(need) if n == 0], []
        while ready:
            k = ready.pop()
            out.append(cells[k])
            for j in fan[k]:
                need[j] -= 1
                if need[j] == 0:
                    ready.append(j)
        assert len(out) == len(cells), "feedback loop in the netlist"
        return out

    def run(self, xq: np.ndarray, coef_bits: list[int]) -> None:
        full = (1 << NB) - 1
        x = np.asarray(xq[: NB * self.L]).reshape(NB, self.L)
        v = {"1'h0": 0, "1'h1": full}
        for j in range(self.L):
            for i in range(BX):
                bits = ((x[:, j] >> i) & 1).astype(np.uint8)
                v[f"xbus[{j * BX + i}]"] = int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little")
        v.update({f"cbus[{i}]": full if b else 0 for i, b in enumerate(coef_bits)})
        for c, _, p in self.cells:
            if self.lib[c].seq:
                q = (v[p["D"]] << 1) & full
                for pin, val in (("Q", q), ("QN", q ^ full)):
                    if p.get(pin):
                        v[p[pin]] = val
                continue
            for o in self.lib[c].fn:
                if p.get(o):
                    v[p[o]] = self.fns[c, o](*[v[p[i]] for i in self.lib[c].cap]) & full
        self.v = v

    def output(self, ywid: list[int]) -> np.ndarray:
        y, pos = np.zeros((NB, len(ywid)), np.int64), 0
        for j, w in enumerate(ywid):
            for i in range(w):
                raw = self.v[f"ybus[{pos + i}]"].to_bytes((NB + 7) // 8, "little")
                bit = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")[:NB].astype(np.int64)
                y[:, j] += bit * (-(1 << i) if i == w - 1 else 1 << i)
            pos += w
        return y

    def toggles(self) -> dict[str, int]:
        m = (1 << (NB - WARM)) - 1
        return {n: (((v ^ (v >> 1)) >> (WARM - 1)) & m).bit_count() for n, v in self.v.items()}

    def slews(self) -> dict[str, float]:
        s: dict[str, float] = {}
        memo = {}
        for c, _, p in self.cells:
            for o, arcs in self.lib[c].slew.items():
                if not p.get(o):
                    continue
                load, worst = self.load.get(p[o], 0.0), {"rise": 0.0, "fall": 0.0}
                for a, (rp, edge, tab) in enumerate(arcs):  # keyed by arc: a pin pair can have several
                    key = (c, o, a, load, s.get(p[rp], 0.0))
                    if key not in memo:
                        memo[key] = lookup1([tab], key[4], load)
                    worst[edge] = max(worst[edge], memo[key])
                s[p[o]] = (worst["rise"] + worst["fall"]) / 2
        return s

    def energy(self) -> dict[str, tuple[float, float]]:
        """{"mul"|"add"|"top": (internal, switching)} in pJ per block."""
        t, s, n = self.toggles(), self.slews(), NB - WARM
        out = {g: [0.0, 0.0] for g in ("mul", "add", "top")}
        memo = {}
        for c, name, p in self.cells:
            cell, acc = self.lib[c], out[group_of(name)]
            for o in cell.fn:
                if not p.get(o) or not t[p[o]]:
                    continue
                load, tog = self.load.get(p[o], 0.0), t[p[o]]
                acc[1] += 0.5 * load * VDD ** 2 * tog
                if cell.seq and o == "QN" and p.get("Q"):
                    continue  # the Q tables already cover the pair
                num = den = 0.0
                for a, (rp, tabs) in enumerate(cell.power[o]):
                    if not tabs:
                        continue
                    key = (c, o, a, load, s.get(p[rp], 0.0))
                    if key not in memo:
                        memo[key] = lookup1(tabs, key[4], load)
                    w = 1 if rp == "CK" else t[p[rp]]
                    num, den = num + memo[key] * w, den + w
                if den:
                    acc[0] += num / den * tog
            if cell.seq:
                acc[0] += 2 * n * clock_energy(cell)
        return {g: (i / n / 1e3, w / n / 1e3) for g, (i, w) in out.items()}


def clock_energy(cell: Cell) -> float:
    """fJ per clock-pin transition of one flip-flop with an ideal clock."""
    e = [lookup1(tabs, 0.0, 0.0) for _, tabs in cell.power["CK"] if tabs]
    return sum(e) / len(e)
