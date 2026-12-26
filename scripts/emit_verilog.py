#!/usr/bin/env python3
"""P4a: emit synthesizable Verilog for the filter datapath of one structure.

Design locked before any result was seen; see docs/method.md.
Written from this repository's own Graph model (ffa_model.Graph) and width rules
(envelope.node_widths); nothing else is used.

Rules (one-to-one with the P3 proxy, so the calibration compares like with like):
- every live node is one signed wire of its node_widths() width;
- an adder with a structurally-zero input is a wire (a negation if the zero input is the
  minuend: proxy treats it as free; it is counted in `meta["negations"]`);
- a multiplier is signed (x bits) x (coefficient bits); its coefficient is an input port
  (programmable: synthesis must not fold it), held constant by the testbench;
- a `reg` node is one positive-edge flip-flop word at the block clock, no reset;
- ports: clk, xbus = L lanes of BX bits (lane j at bits [j*BX +: BX]), cbus = the coefficient
  of every live multiplier (in `meta["coefs"]` order), ybus = L outputs (widths in meta).

hier=True (docs/method.md): the same arithmetic, but every multiplier and every
two-input adder is an instance (u_mul_n<k>, u_add_n<k>) of a leaf module named by its widths, so
synthesis optimizes each leaf on its own and cells keep the instance name as a prefix
(per-node-type area and energy).  Wires, negations and flip-flops stay in the top module.
"""
from __future__ import annotations

import numpy as np

from envelope import BX, node_widths
from ffa_model import Built


def leaf_mul_text(name: str, wx: int, wh: int, W: int) -> str:
    return "\n".join([
        f"module {name} (input wire signed [{wx - 1}:0] a, input wire signed [{wh - 1}:0] c,",
        f"  output wire signed [{W - 1}:0] y);",
        f"  wire signed [{wx + wh - 1}:0] p = a * c;",
        f"  assign y = p[{W - 1}:0];", "endmodule", ""])


def leaf_add_text(name: str, wa: int, wc: int, W: int, op: str) -> str:
    return "\n".join([
        f"module {name} (input wire signed [{wa - 1}:0] a, input wire signed [{wc - 1}:0] c,",
        f"  output wire signed [{W - 1}:0] y);",
        f"  assign y = a {op} c;", "endmodule", ""])


def emit(b: Built, active: np.ndarray, h: np.ndarray, top: str, hier: bool = False) -> tuple[str, dict]:
    """Verilog text and metadata for the live part of b (h: tap vector over b.N taps)."""
    g = b.g
    zero, live, width, mulw = node_widths(b, active)
    hz = np.where(active, h, 0)
    lines: list[str] = []
    decl: list[str] = []
    regs: list[str] = []
    coefs = []  # (node, coefficient width, integer value)
    cpos = 0
    negs = 0
    n_add = n_mul = n_reg = 0
    xpos = {n: j for j, n in enumerate(b.X)}
    leaves: dict[str, str] = {}  # hier: leaf module name -> text

    def leaf_mul(wx, wh, W):
        nm = f"{top}_mul_{wx}x{wh}_{W}"
        leaves.setdefault(nm, leaf_mul_text(nm, wx, wh, W))
        return nm

    def leaf_add(wa, wc, W, op):
        nm = f"{top}_{'add' if op == '+' else 'sub'}_{wa}_{wc}_{W}"
        leaves.setdefault(nm, leaf_add_text(nm, wa, wc, W, op))
        return nm

    def w(n):
        return width[n]

    for n, o in enumerate(g.op):
        if not live[n]:
            continue
        name = f"n{n}"
        if o == "in":
            j = xpos[n]
            decl.append(f"  wire signed [{BX - 1}:0] {name} = xbus[{j * BX + BX - 1}:{j * BX}];")
            continue
        W = w(n)
        if o == "mul":
            a = g.args[n][0]
            wx, wh, _ = mulw[n]
            assert wx == w(a), (n, wx, w(a))
            val = int(round(float(g.mul_row[n] @ hz)))
            assert -(1 << (wh - 1)) <= val < (1 << (wh - 1)), (n, val, wh)
            coefs.append((n, wh, val))
            decl.append(f"  wire signed [{wh - 1}:0] c{n} = cbus[{cpos + wh - 1}:{cpos}];")
            cpos += wh
            if hier:
                decl.append(f"  wire signed [{W - 1}:0] {name};")
                decl.append(f"  {leaf_mul(wx, wh, W)} u_mul_{name} (.a(n{a}), .c(c{n}), .y({name}));")
            else:
                decl.append(f"  wire signed [{wx + wh - 1}:0] p{n} = n{a} * c{n};")
                decl.append(f"  wire signed [{W - 1}:0] {name} = p{n}[{W - 1}:0];")
            n_mul += 1
        elif o == "add":
            a, c = g.args[n]
            s = g.sign[n]
            op = "+" if s > 0 else "-"
            if zero[a] and zero[c]:
                raise AssertionError(f"live add {n} with two zero inputs")
            if zero[c]:
                expr = f"n{a}"
            elif zero[a]:
                expr = f"n{c}" if s > 0 else f"-n{c}"
                negs += s < 0
            else:
                expr = f"n{a} {op} n{c}"
                n_add += 1
                if hier:
                    decl.append(f"  wire signed [{W - 1}:0] {name};")
                    decl.append(f"  {leaf_add(w(a), w(c), W, op)} u_add_{name} "
                                f"(.a(n{a}), .c(n{c}), .y({name}));")
                    continue
            decl.append(f"  wire signed [{W - 1}:0] {name} = {expr};")
        elif o == "neg":
            decl.append(f"  wire signed [{W - 1}:0] {name} = -n{g.args[n][0]};")
            negs += 1
        elif o == "reg":
            decl.append(f"  reg signed [{W - 1}:0] {name};")
            regs.append(f"    {name} <= n{g.args[n][0]};")
            n_reg += 1
        else:
            raise ValueError(o)

    ywid = [w(y) for y in b.Y]
    ypos = np.concatenate(([0], np.cumsum(ywid))).astype(int)
    for j, y in enumerate(b.Y):
        lines.append(f"  assign ybus[{ypos[j + 1] - 1}:{ypos[j]}] = n{y};")
    L = b.L
    head = [f"// generated by scripts/emit_verilog.py -- do not edit",
            f"module {top} (",
            "  input  wire clk,",
            f"  input  wire [{L * BX - 1}:0] xbus,",
            f"  input  wire [{max(cpos, 1) - 1}:0] cbus,",
            f"  output wire [{ypos[-1] - 1}:0] ybus",
            ");"]
    body = decl + lines
    if regs:
        body += ["  always @(posedge clk) begin"] + regs + ["  end"]
    text = "\n".join(list(leaves.values()) + head + body + ["endmodule", ""])
    meta = {"L": L, "BX": BX, "coefs": coefs, "cw": cpos, "ywid": ywid, "yw": int(ypos[-1]),
            "negations": negs, "mul": n_mul, "add": n_add, "reg": n_reg, "hier": hier,
            "leaf_modules": len(leaves),
            "ff_bits": sum(w(n) for n, o in enumerate(g.op) if live[n] and o == "reg")}
    return text, meta
