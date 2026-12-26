#!/usr/bin/env python3
"""Liberty reader for the estimator: area, pin capacitance, function, transition and internal-power tables.

Only what a zero-delay energy estimate needs; no setup/hold, leakage or conditional (`when`) selection:
every internal_power group is kept and the caller averages them.  Units are the library's own
(Nangate45: fF, ns, fJ, um^2)."""
from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from flow_const import LIB

Table = tuple  # (index_1 = input slew, index_2 = output load or None, values row by row)


@dataclass
class Cell:
    area: float
    seq: bool
    cap: dict[str, float] = field(default_factory=dict)  # input pin -> fF
    fn: dict[str, str | None] = field(default_factory=dict)  # output pin -> liberty expression
    slew: dict[str, list[tuple[str, str, Table]]] = field(default_factory=dict)  # output pin -> (related pin, edge, table)
    power: dict[str, list[tuple[str | None, list[Table]]]] = field(default_factory=dict)  # pin -> one entry per group


def _groups(text: str, name: str):
    """(argument, body) of every `name (argument) { body }` in text."""
    for m in re.finditer(r"\b" + name + r"\s*\(\s*\"?([\w ,]*)\"?\s*\)\s*\{", text):
        depth = 1
        for b in re.compile(r"[{}]").finditer(text, m.end()):
            depth += 1 if b[0] == "{" else -1
            if depth == 0:
                yield m[1], text[m.end(): b.start()]
                break


def _attr(text: str, name: str) -> str | None:
    m = re.search(r"\b" + name + r"\s*:\s*\"?([^\";]*)\"?\s*;", text)
    return m[1].strip() if m else None


def _table(body: str) -> Table:
    def nums(key):
        m = re.search(r"\b" + key + r"\s*\((.*?)\)", body, re.S)
        return tuple(float(v) for v in re.findall(r"-?[\d.]+(?:[eE][-+]?\d+)?", m[1])) if m else None
    i1, i2, v = nums("index_1"), nums("index_2"), nums("values")
    if i1 is None:  # `scalar` template: one value for every slew and load
        return (0.0, 1.0), None, v * 2
    assert len(v) == len(i1) * len(i2 or (0,)), (len(i1), len(i2 or ()), len(v))
    return i1, i2, v


@lru_cache(maxsize=None)
def load_lib(path: Path = LIB) -> dict[str, Cell]:
    out = {}
    for name, body in _groups(Path(path).read_text(), "cell"):
        c = Cell(float(_attr(body, "area")), bool(re.search(r"\bff\s*\(", body)))
        for pin, pb in _groups(body, "pin"):
            c.power[pin] = [(_attr(g, "related_pin"),
                             [_table(b) for k in ("fall_power", "rise_power") for _, b in _groups(g, k)])
                            for _, g in _groups(pb, "internal_power")]
            if _attr(pb, "direction") == "input":
                c.cap[pin] = float(_attr(pb, "capacitance"))
                continue
            c.fn[pin] = _attr(pb, "function")
            c.slew[pin] = [(rp, edge, t) for _, g in _groups(pb, "timing") if (rp := _attr(g, "related_pin"))
                           for edge in ("rise", "fall") for _, b in _groups(g, edge + "_transition")
                           if (t := _table(b))[1]]
        out[name] = c
    return out


@lru_cache(maxsize=None)
def _arrays(t: Table):
    return np.array(t[0]), None if t[1] is None else np.array(t[1]), np.array(t[2])


def _axis(ix, x):
    i = np.clip(np.searchsorted(ix, x, side="left") - 1, 0, len(ix) - 2)
    return i, np.maximum(0.0, (x - ix[i]) / (ix[i + 1] - ix[i]))


def lookup(tables: list[Table], slew, load) -> np.ndarray:
    """Mean over the tables of the bilinear value; clamped below the table range, extrapolated above."""
    slew, load = np.asarray(slew, float), np.asarray(load, float)
    r = 0.0
    for t in tables:
        i1, i2, v = _arrays(t)
        i, f = _axis(i1, slew)
        if i2 is None:
            r = r + v[i] * (1 - f) + v[i + 1] * f
            continue
        j, g = _axis(i2, load)
        k = i * len(i2) + j
        lo = v[k] * (1 - f) + v[k + len(i2)] * f
        hi = v[k + 1] * (1 - f) + v[k + 1 + len(i2)] * f
        r = r + lo * (1 - g) + hi * g
    return r / len(tables)


def lookup1(tables: list[Table], slew: float, load: float) -> float:
    """lookup() for one point without numpy: the netlist evaluator does one net at a time."""
    def axis(ix, x):
        i = min(max(bisect_left(ix, x) - 1, 0), len(ix) - 2)
        return i, max(0.0, (x - ix[i]) / (ix[i + 1] - ix[i]))
    r = 0.0
    for i1, i2, v in tables:
        i, f = axis(i1, slew)
        if i2 is None:
            r += v[i] * (1 - f) + v[i + 1] * f
            continue
        j, g = axis(i2, load)
        k, n = i * len(i2) + j, len(i2)
        r += (v[k] * (1 - f) + v[k + n] * f) * (1 - g) + (v[k + 1] * (1 - f) + v[k + 1 + n] * f) * g
    return r / len(tables)
