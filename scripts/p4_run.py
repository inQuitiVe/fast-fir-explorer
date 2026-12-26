#!/usr/bin/env python3
"""P4a: generate, simulate, synthesize and power-analyse the filter datapath of each design.

Design locked before any result was seen; see docs/method.md.

Run:  uv run --with numpy python scripts/p4_run.py [--points 32x32,16x64,32x64] [--stages rtl,syn,gate,power]
Work files go to build/p4/<design>/ (not committed); results to build/p4/results.json.

Stages per design (a failed check stops the design; no number is reported for it):
  rtl    emit Verilog, Verilator RTL sim, output == integer convolution bit for bit
  syn    Yosys + Nangate45 dfflibmap/abc, stat -liberty (um^2).  --synth hier (default since the
         pilot; see docs/method.md): leaf modules per multiplier/adder, mapped one by one,
         flattened only after mapping; --synth flat: the pilot's `synth -flatten` (build/p4/<design>)
  gate   Verilator zero-delay sim of the netlist, output == RTL output; SAIF activity
  power  OpenSTA commands in ORFS's openroad binary (Docker image): read_saif + report_power at a 1 ns block clock
  report fits and the locked gate over every complete design -> docs/generated/p4-calibration.md

--conds a,b,...  simulates several inputs (estimator.conditions: coefficients and samples) on one compiled
RTL and one compiled netlist, because compiling the netlist takes most of the time.  Each has its own folder
<design>/run_<name>/ and its own results under ["conds"][name]; the design has no result of its own then."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from math import ceil
from pathlib import Path

import numpy as np

from cost_model import build_direct, circuit_energy, make_data, model_toggles
from emit_verilog import emit
from envelope import BX, clog2, node_widths, structure_cost
from ffa_model import build
from flow_const import LIB, NB, PLANS, ROOT, WARM, WORK, group_of, sh

LIBDIR = LIB.parent
CELLS = LIBDIR / "cells_sim.v"
IMAGE = "openroad/orfs:26Q4-796-g1ee90fe7a"
OPENROAD = "/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/openroad"  # includes OpenSTA
PLAT = "/OpenROAD-flow-scripts/flow/platforms/nangate45"
LIB_IN_IMAGE = f"{PLAT}/lib/NangateOpenCellLibrary_typical.lib"
PERIOD_NS = 1.0
SIM_LIMIT = 12 * 3600  # seconds; compiling the (48, 64) direct netlist took 9 h 24 min

HIER = True  # set from --synth in main()

# ----------------------------------------------------------------------------- designs

def proxy_area(b, active) -> dict:
    """Filter-only first-order area of envelope.py, counted on this graph."""
    g = b.g
    zero, live, width, mulw = node_widths(b, active)
    fa_mul = fa_add = ff = 0
    for n, o in enumerate(g.op):
        if not live[n]:
            continue
        if o == "mul":
            wx, wh, _ = mulw[n]
            fa_mul += wx * wh
        elif o == "add":
            a, c = g.args[n]
            if not (zero[a] or zero[c]):
                fa_add += width[n]
        elif o == "reg":
            ff += width[n]
    return {"fa_mul": fa_mul, "fa_add": fa_add, "ff": ff}


def designs(N: int, L: int):
    xq, d, hq, *_ = make_data(N, L)
    Np = int(ceil(N / L)) * L
    out = [("direct", build_direct(hq, L), np.ones(N, bool), hq)]
    hpad = np.zeros(Np, np.int64)
    hpad[:N] = hq
    act = np.zeros(Np, bool)
    act[:N] = True
    for plan in PLANS[L]:
        name = "o".join(plan)
        b = build(plan, Np, h=hpad)
        sc = structure_cost(plan, N, L)
        pa = proxy_area(b, act)
        assert (pa["fa_mul"], pa["fa_add"], pa["ff"]) == (sc["fa_mul"], sc["fa_add"], sc["ff"]), name
        out.append((name, b, act, hpad))
    return xq, hq, out


# ----------------------------------------------------------------------------- stages

def to_hex_lanes(vals, widths) -> str:
    acc, pos = 0, 0
    for v, w in zip(vals, widths):
        acc |= (int(v) & ((1 << w) - 1)) << pos
        pos += w
    return format(acc, "x")


def coefficients(b, coefs) -> list[tuple[int, int, int]]:
    """(node, port width, value) of every coefficient input, for the taps now set in the graph."""
    out = []
    for n, w, _ in coefs:
        v = round(b.g.coef[n])
        assert -(1 << (w - 1)) <= v < (1 << (w - 1)), (n, w, v, "coefficient does not fit its port")
        out.append((n, w, v))
    return out


def write_stimulus(dd: Path, xq, L, meta):
    K = len(xq) // L
    assert K >= NB
    with open(dd / "x.hex", "w") as f:
        for k in range(NB):
            f.write(to_hex_lanes(xq[k * L:(k + 1) * L], [BX] * L) + "\n")
    c = meta["coefs"]
    (dd / "c.hex").write_text(to_hex_lanes([v for _, _, v in c], [w for _, w, _ in c]) + "\n"
                              if c else "0\n")


def read_y(path: Path, meta) -> np.ndarray:
    ws = meta["ywid"]
    rows = []
    for line in path.read_text().split():
        v = int(line, 16)
        r, pos = [], 0
        for w in ws:
            u = (v >> pos) & ((1 << w) - 1)
            r.append(u - (1 << w) if u >> (w - 1) else u)
            pos += w
        rows.append(r)
    return np.array(rows, dtype=np.int64)


def compile_tb(dd: Path, srcs: list[Path], top: str, meta, dump: str, tag: str,
               tb: Path = ROOT / "rtl" / "tb.sv") -> Path:
    """Testbench program; it reads and writes the folder it runs in."""
    obj = dd / f"obj_{tag}"
    if obj.exists():
        shutil.rmtree(obj)
    defs = [f"-DTOP={top}", f"-DXW={meta['L'] * BX}", f"-DCW={max(meta['cw'], 1)}",
            f"-DYW={meta['yw']}", f"-DNB={NB}", f"-DWARM={WARM}", f'-DDUMP="{dump}"']
    sh(["verilator", "--binary", "--timing", "--trace-saif", "--trace-underscore", "--trace-max-width", "1000000",
        "-j", "0", "-MAKEFLAGS", "OPT_FAST=-O0 OPT_SLOW=-O0 OPT_GLOBAL=-O0",
        "-Wno-fatal", "-Wno-lint", "-Wno-style", "--top-module", "tb", "--Mdir", str(obj),
        *defs, str(tb), *map(str, srcs)], cwd=dd, log=dd / f"verilate_{tag}.log",
       timeout=SIM_LIMIT)
    return obj / "Vtb"


def run_tb(exe: Path, dd: Path, tag: str):
    sh([str(exe)], cwd=dd, log=dd / f"run_{tag}.log", timeout=SIM_LIMIT)
    shutil.copy(dd / "y.hex", dd / f"y_{tag}.hex")


def write_rtl(dd: Path, b, act, h) -> dict:
    top = "dut_" + re.sub(r"\W", "_", dd.name)
    text, meta = emit(b, act, h, top, hier=HIER)
    (dd / "rtl.v").write_text(text)
    meta["top"] = top
    return meta


def check_convolution(dd: Path, meta, xq, hq):
    L = meta["L"]
    y = read_y(dd / "y_rtl.hex", meta)
    conv = np.convolve(xq, hq)[: NB * L].reshape(NB, L)
    if not np.array_equal(y, conv):
        bad = np.argwhere(y != conv)[:5]
        raise AssertionError(f"{dd.name}: RTL output != integer convolution at {bad.tolist()}")
    (dd / "rtl.saif").unlink(missing_ok=True)


def stage_rtl(dd: Path, name, b, act, h, xq, hq):
    meta = write_rtl(dd, b, act, h)
    write_stimulus(dd, xq, b.L, meta)
    exe = compile_tb(dd, [dd / "rtl.v"], meta["top"], meta, "rtl.saif", "rtl")
    run_tb(exe, dd, "rtl")
    shutil.rmtree(exe.parent)
    check_convolution(dd, meta, xq, hq)
    return meta


def ensure_lib():
    LIBDIR.mkdir(parents=True, exist_ok=True)
    if not LIB.exists():
        cid = sh(["docker", "create", "--platform", "linux/amd64", IMAGE]).strip()
        try:
            sh(["docker", "cp", f"{cid}:{LIB_IN_IMAGE}", str(LIB)])
        finally:
            subprocess.run(["docker", "rm", cid], capture_output=True)
    if not CELLS.exists():
        CELLS.write_text(liberty_to_verilog(LIB.read_text()))


def liberty_to_verilog(lib: str) -> str:
    """Zero-delay simulation models for every cell with a combinational `function` or a
    simple ff group (no async set/reset), written from the liberty text itself."""
    out = ["// generated by scripts/p4_run.py from NangateOpenCellLibrary_typical.lib", ""]
    for m in re.finditer(r'\n\s*cell\s*\(\s*"?(\w+)"?\s*\)\s*\{', lib):
        name = m.group(1)
        start = m.end()
        depth, i = 1, start
        while depth:
            depth += {"{": 1, "}": -1}.get(lib[i], 0)
            i += 1
        body = lib[start:i]
        pins = []
        for pm in re.finditer(r'\n\s*pin\s*\(\s*"?(\w+)"?\s*\)\s*\{', body):
            ps, depth, j = pm.end(), 1, pm.end()
            while depth:
                depth += {"{": 1, "}": -1}.get(body[j], 0)
                j += 1
            pb = body[ps:j]
            dirn = re.search(r"direction\s*:\s*(\w+)", pb)
            fn = re.search(r'function\s*:\s*"([^"]*)"', pb)
            pins.append((pm.group(1), dirn.group(1) if dirn else "", fn.group(1) if fn else None))
        ff = re.search(r'ff\s*\(\s*"?(\w+)"?\s*,\s*"?(\w+)"?\s*\)\s*\{([^}]*)\}', body)
        if ff and re.search(r"clear|preset", ff.group(3)):
            continue
        if ff:
            nxt = re.search(r'next_state\s*:\s*"([^"]*)"', ff.group(3)).group(1)
            clk = re.search(r'clocked_on\s*:\s*"([^"]*)"', ff.group(3)).group(1)
        if any(p[1] == "output" and p[2] is None for p in pins) or (not ff and re.search(
                r"\b(latch|statetable)\b", body)):
            continue
        ins = [p[0] for p in pins if p[1] == "input"]
        outs = [p for p in pins if p[1] == "output"]
        if not outs:
            continue
        cv = lambda e: re.sub(r"\s+", " ", e.replace("!", "~").replace("*", "&").replace("+", "|"))
        decl = [f"module {name} (" + ", ".join(ins + [p[0] for p in outs]) + ");"]
        decl += [f"  input {p};" for p in ins] + [f"  output {p[0]};" for p in outs]
        if ff:
            iq, iqn = ff.group(1), ff.group(2)
            decl += [f"  reg {iq} = 1'b0;", f"  wire {iqn} = ~{iq};",
                     f"  always @(posedge {cv(clk)}) {iq} <= {cv(nxt)};"]
        decl += [f"  assign {p[0]} = {cv(p[2])};" for p in outs]
        out += decl + ["endmodule", ""]
    return "\n".join(out)


def stage_syn(dd: Path, meta):
    ys = dd / "syn.ys"
    if HIER:  # map each leaf module once, then flatten (cell names keep the instance prefix)
        flow = [f"synth -top {meta['top']}", f"dfflibmap -liberty {LIB}", f"abc -liberty {LIB}",
                "opt_clean -purge",
                # public cell names, or write_verilog renames the flattened cells to _N_ and the
                # instance prefix (u_mul_n<k>_ / u_add_n<k>_) is lost; '_' keeps them plain identifiers
                "rename -enumerate -pattern c% t:*", "flatten -separator _", "opt_clean -purge"]
    else:
        flow = [f"synth -top {meta['top']} -flatten", f"dfflibmap -liberty {LIB}", f"abc -liberty {LIB}",
                "opt_clean -purge"]
    ys.write_text("\n".join([
        f"read_liberty -lib {LIB}",  # cell pin directions, so `check` sees cell outputs as drivers
        f"read_verilog {dd / 'rtl.v'}",
        *flow,
        "setundef -zero",
        "hilomap -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z",
        f"tee -o {dd / 'stat.txt'} stat -liberty {LIB}",
        "check -assert",
        f"write_verilog -noattr -noexpr {dd / 'netlist.v'}", ""]))
    sh(["yosys", "-q", "-s", str(ys)], log=dd / "yosys.log", timeout=4 * 3600)
    r = parse_stat(dd)
    r["area_group_um2"] = area_groups(dd)
    tot = sum(r["area_group_um2"].values())
    assert abs(tot / r["area_um2"] - 1) < 1e-6, (dd.name, tot, r["area_um2"])
    return r


def lib_areas() -> dict[str, float]:
    lib = LIB.read_text()
    out = {}
    cells = list(re.finditer(r'\n\s*cell\s*\(\s*"?(\w+)"?\s*\)\s*\{', lib))
    for m, nx in zip(cells, cells[1:] + [None]):
        am = re.search(r"\barea\s*:\s*([\d.]+)", lib[m.end(): nx.start() if nx else len(lib)])
        if am:
            out[m.group(1)] = float(am.group(1))
    return out


def area_groups(dd: Path) -> dict[str, float]:
    """Cell area of the netlist summed by instance-name group (liberty `area`)."""
    areas = lib_areas()
    g = {"mul": 0.0, "add": 0.0, "top": 0.0}
    for im in re.finditer(r"\n\s*(\w+)\s+(\S+)\s*\(", (dd / "netlist.v").read_text()):
        if im.group(1) in areas:
            g[group_of(im.group(2))] += areas[im.group(1)]
    return g


def parse_stat(dd: Path) -> dict:
    st = (dd / "stat.txt").read_text()
    area = float(re.search(r"Chip area for (?:top )?module.*?:\s*([\d.]+)", st).group(1))
    seq = re.search(r"of which used for sequential elements:\s*([\d.]+)", st)
    mc = re.search(r"\n\s*(\d+)\s+(?:\S+\s+)?cells\b", st)
    cells = int(mc.group(1)) if mc else None
    if re.search(r"\$_DLATCH|\$latch", st):
        raise AssertionError(f"{dd.name}: latch in netlist")
    return {"area_um2": area, "seq_um2": float(seq.group(1)) if seq else None, "cells": cells}


def activity_check(dd: Path, b, act, xq) -> int:
    """Every datapath net of the graph (n<k>[bit]) must toggle exactly as often in the SAIF window
    as in the integer model, where each node changes at most once per block.  Catches stimulus
    timing that makes logic settle twice per block (docs/method.md).  Verilator also counts
    0 -> initial value as one transition at $dumpvars, so the expected count is the model's
    transitions plus the net's value in block WARM-1 (exact on every net; at most 1 count in 500
    blocks, left in the SAIF).  Returns nets compared."""
    g = b.g
    zero, live, *_ = node_widths(b, act)
    tog, before = model_toggles(b, act, xq, WARM, NB)
    txt = (dd / "gate.saif").read_text()
    start = txt.index("(INSTANCE dut")
    seen = set()
    n_cmp, bad = 0, []
    for m in re.finditer(r"\n\s*\(n(\d+)(?:\\?\[(\d+)\\?\])? \(T0 .*?\(TC (\d+)\)", txt[start:]):
        n, i, tc = int(m.group(1)), int(m.group(2) or 0), int(m.group(3))
        seen.add(n)
        n_cmp += 1
        want = int(tog[n][i] + before[n][i])
        if tc != want:
            bad.append((f"n{n}[{i}]", tc, want))
    # nets that legitimately lose their n<k> name: outputs (kept as ybus) and adders with a zero
    # operand (aliases of the other operand); flat synthesis also renames nets inside the logic
    missing = [n for n, o in enumerate(g.op) if HIER and live[n] and not zero[n] and n not in seen
               and n not in b.Y and (o == "reg" or o == "add" and not any(zero[q] for q in g.args[n]))]
    if bad or missing or not n_cmp:
        raise AssertionError(f"{dd.name}: SAIF activity != one settling per block: {len(bad)} of {n_cmp} "
                             f"nets differ (net, SAIF, model) {bad[:5]}; nodes without nets {missing[:5]}")
    return n_cmp


def stage_gate(dd: Path, meta, b, act, xq):
    exe = compile_tb(dd, [CELLS, dd / "netlist.v"], meta["top"], meta, "gate.saif", "gate")
    r = gate_run(exe, dd, b, act, xq)
    shutil.rmtree(exe.parent)
    return r


def gate_run(exe: Path, dd: Path, b, act, xq) -> int:
    run_tb(exe, dd, "gate")
    fix_saif(dd / "gate.saif")
    yr = (dd / "y_rtl.hex").read_text().split()
    yg = (dd / "y_gate.hex").read_text().split()
    if [int(a, 16) for a in yr] != [int(a, 16) for a in yg]:
        raise AssertionError(f"{dd.name}: gate-level output != RTL output")
    return activity_check(dd, b, act, xq)


def fix_saif(path: Path):
    """Verilator's SAIF counts transitions (TC) and T1 only from $dumpvars (block WARM) but
    reports DURATION and T0 from time 0.  Set DURATION to the activity window and
    T0 = window - T1 - TZ - TX, so activity = TC / window.  Checked on the clock (TC = 2/block)."""
    win = (NB - WARM) * int(PERIOD_NS * 1000)  # ps (TIMESCALE 1ps asserted below)
    txt = path.read_text()
    assert "(TIMESCALE 1ps)" in txt, "unexpected SAIF timescale"
    txt = re.sub(r"\(DURATION \d+\)", f"(DURATION {win})", txt, count=1)

    def t0(m):
        t1, tz, tx = int(m.group(2)), int(m.group(3)), int(m.group(4))
        return f"(T0 {win - t1 - tz - tx}) (T1 {t1}) (TZ {tz}) (TX {tx})"
    txt = re.sub(r"\(T0 (\d+)\) \(T1 (\d+)\) \(TZ (\d+)\) \(TX (\d+)\)", t0, txt)
    clk = re.search(r"\n\s*\(clk \(T0 (-?\d+)\).*?\(TC (\d+)\)", txt)
    assert clk and int(clk.group(2)) == 2 * (NB - WARM) and int(clk.group(1)) >= 0, "SAIF window check"
    path.write_text(txt)


def switching_check(dd: Path, netlist: Path) -> tuple[float, float]:
    """Independent estimate of switching power (W), a second instrument for OpenSTA's column:
    sum over nets of 1/2 * C_load * V^2 * TC / window, C_load = input-pin capacitances of the
    cells on the net (liberty `capacitance`, fF), TC from the dut-level nets of the SAIF.
    Returns (cell-driven nets, input-port-driven nets).  OpenSTA counts only the first (a port
    has no driving cell); tiny test design: 3.727 mW here vs 3.706 mW OpenSTA."""
    lib = LIB.read_text()
    vdd = float(re.search(r"nom_voltage\s*:\s*([\d.]+)", lib).group(1))
    pincap: dict[tuple[str, str], float] = {}
    for m in re.finditer(r'\n\s*cell\s*\(\s*"?(\w+)"?\s*\)\s*\{', lib):
        cell = m.group(1)
        end = lib.find("\n  cell (", m.end())
        body = lib[m.end(): end if end > 0 else len(lib)]
        for pm in re.finditer(r"pin\s*\((\w+)\)\s*\{\s*direction\s*:\s*input;.*?\bcapacitance\s*:\s*([\d.]+)",
                              body, re.S):
            pincap[(cell, pm.group(1))] = float(pm.group(2))
    norm = lambda s: s.replace("\\", "").replace(" ", "")
    load: dict[str, float] = {}
    for im in re.finditer(r"\n\s*(\w+)\s+(\S+)\s*\((.*?)\);", netlist.read_text(), re.S):
        cell = im.group(1)
        for pm in re.finditer(r"\.(\w+)\(([^()]*)\)", im.group(3)):
            c = pincap.get((cell, pm.group(1)))
            if c is not None:
                n = norm(pm.group(2))
                load[n] = load.get(n, 0.0) + c
    txt = (dd / "gate.saif").read_text()
    win_ps = int(re.search(r"\(DURATION (\d+)\)", txt).group(1))
    start = txt.index("(INSTANCE dut")
    block = txt[start: txt.index("(INSTANCE ", start + 10)]
    p = [0.0, 0.0]
    for nm in re.finditer(r"\n\s*\((\S+) \(T0 .*?\(TC (\d+)\)", block):
        n = norm(nm.group(1))
        e = 0.5 * load.get(n, 0.0) * 1e-15 * vdd ** 2 * int(nm.group(2)) / (win_ps * 1e-12)
        p[n.startswith(("xbus[", "cbus["))] += e
    return p[0], p[1]


def stage_power(dd: Path, meta, netlist: Path | None = None):
    netlist = netlist or dd / "netlist.v"
    tcl = dd / "power.tcl"
    tcl.write_text("\n".join([
        # openroad's link_design needs a technology; LEFs only build the db (no placement,
        # no parasitics: power is from the liberty tables and pin capacitances alone)
        f"read_lef {PLAT}/lef/NangateOpenCellLibrary.tech.lef",
        f"read_lef {PLAT}/lef/NangateOpenCellLibrary.macro.mod.lef",
        "read_liberty /w/lib/NangateOpenCellLibrary_typical.lib",
        f"read_verilog /w/{netlist.relative_to(WORK)}",
        f"link_design {meta['top']}",
        f"create_clock -name clk -period {PERIOD_NS} [get_ports clk]",
        "set_input_delay 0 -clock clk [delete_from_list [all_inputs] [get_ports clk]]",
        "set_output_delay 0 -clock clk [all_outputs]",
        f"read_saif -scope tb/dut /w/{dd.relative_to(WORK)}/gate.saif",
        "report_activity_annotation",
        "report_power -digits 6",
        # per-group sums of sta::instance_power {internal switching leakage total}
        "array set k {}", "set scene [sta::parse_scene k]",
        "foreach g {mul add top} { set P($g) {0 0 0 0} }",
        "foreach inst [get_cells *] {",
        "  set n [get_full_name $inst]",
        "  if {[string match {u_mul_*} $n]} {set g mul} elseif {[string match {u_add_*} $n]} {set g add} else {set g top}",
        "  set P($g) [lmap a $P($g) b [sta::instance_power $inst $scene] {expr {$a + $b}}]",
        "}",
        "foreach g {mul add top} { puts \"GROUP $g $P($g)\" }",
        "report_checks -path_delay max -digits 4 -format end",
        "report_worst_slack -max -digits 4",
        "exit", ""]))
    out = sh(["docker", "run", "--rm", "--platform", "linux/amd64", "-v", f"{WORK}:/w", IMAGE,
              OPENROAD, "-no_init", "-no_splash", "-exit", f"/w/{dd.relative_to(WORK)}/power.tcl"],
             log=dd / "sta.log", timeout=4 * 3600)
    m = re.search(r"\nTotal\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)", out)
    if not m:
        raise RuntimeError(f"{dd.name}: no Total line in report_power; see sta.log")
    internal, switching, leakage, total = map(float, m.groups())
    un = re.search(r"\nunannotated\s+(\d+)", out)
    if not un or int(un.group(1)):
        raise AssertionError(f"{dd.name}: pins without SAIF activity ({un.group(1) if un else '?'}); "
                             "power would use default activities")
    ws = re.search(r"worst slack(?: max)?\s+([-\d.]+)", out)
    chk, port = switching_check(dd, netlist)
    if abs(chk / switching - 1) > 0.03:
        raise AssertionError(f"{dd.name}: switching power check {chk:.4g} W vs OpenSTA {switching:.4g} W")
    grp = {gm.group(1): list(map(float, gm.group(2).split()))
           for gm in re.finditer(r"\nGROUP (\w+) ([^\n]+)", out)}
    if set(grp) != {"mul", "add", "top"}:
        raise RuntimeError(f"{dd.name}: per-group power missing; see sta.log")
    for i, (nm, v) in enumerate((("internal", internal), ("switching", switching), ("leakage", leakage))):
        sg = sum(p[i] for p in grp.values())
        # switching: per-instance sums run slightly above report_power's total, growing with
        # design size (+0.04% .. +0.2% observed); see docs/method.md
        if abs(sg / v - 1) > (5e-3 if nm == "switching" else 1e-3):
            raise AssertionError(f"{dd.name}: group {nm} power {sg:.6g} != total {v:.6g}")
    return {"p_internal_W": internal, "p_switching_W": switching, "p_leakage_W": leakage,
            "p_group_W": grp,
            "p_switching_check_W": chk, "p_port_switching_W": port,
            "worst_slack_ns": float(ws.group(1)) if ws else None}


# ----------------------------------------------------------------------------- report

AREA_GATE, ENERGY_GATE = 0.05, 0.08  # locked before any result was seen; see docs/method.md


def report(res: dict) -> str:
    keys = [k for k, r in res.items() if "p_internal_W" in r and "area_um2" in r]
    if not keys:
        return "no complete design\n"
    R = [res[k] for k in keys]
    for r in R:
        r["FA"] = r["fa_mul"] + r["fa_add"]
        r["E_dyn_pJ"] = (r["p_internal_W"] + r["p_switching_W"]) * PERIOD_NS * 1e-9 * 1e12
        r["pJ_per_bit"] = r["E_dyn_pJ"] / (2 * r["L"])
        r["E_port_pJ"] = r.get("p_port_switching_W", float("nan")) * PERIOD_NS * 1e-9 * 1e12
        r["crit_ns"] = PERIOD_NS - r["worst_slack_ns"] if r.get("worst_slack_ns") is not None else None
    A = np.array([[r["FA"], r["ff"]] for r in R], float)
    y = np.array([r["area_um2"] for r in R])
    (a, bff), *_ = np.linalg.lstsq(A, y, rcond=None)
    ep = np.array([r["proxy_E_filter"] for r in R])
    es = np.array([r["E_dyn_pJ"] for r in R])
    c = float(ep @ es / (ep @ ep))
    out = ["# P4a calibration: filter datapath (generated)", "",
           "Generated by `scripts/p4_run.py`; design locked before any result was seen, see "
           "`docs/method.md`.", "",
           "- Library: Nangate45 `NangateOpenCellLibrary_typical.lib`; synthesis: Yosys "
           + ("`synth` on leaf modules (one per multiplier and per two-input adder) + `dfflibmap` + "
              "`abc -liberty`, flattened after mapping (see `docs/method.md`)"
              if HIER else "`synth -flatten` + `dfflibmap` + `abc -liberty`")
           + " (array multipliers, no extra pipelining).",
           f"- Power: OpenSTA from `{IMAGE}`, SAIF from a zero-delay gate-level Verilator sim "
           f"(blocks {WARM}–{NB - 1}), block clock {PERIOD_NS} ns.  Dynamic = internal + switching; "
           "no glitches, no wire capacitance [UNVERIFIED vs post-layout].",
           "- Checks passed for every row: RTL == integer convolution and netlist == RTL, bit for bit, "
           f"over {NB} blocks.", "",
           f"Fits over {len(R)} designs: area µm² = {a:.3f}·FA + {bff:.3f}·FF; "
           f"energy pJ = {c * 1e3:.4f}e-3 · toggle-eq.", "",
           "Input-port switching (`port pJ/blk`) is the energy of driving the input lanes' fan-out; "
           "OpenSTA does not count it (a port has no driving cell), so it is NOT in `E dyn` and is "
           "listed for information (added after the pilot, see `docs/method.md`).", "",
           "| design | FA | FF | area µm² | fit resid | proxy E | E dyn pJ/blk | fit resid "
           "| pJ/b | port pJ/blk | leak µW | crit ns | cells |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in zip(keys, R):
        ra = (a * r["FA"] + bff * r["ff"]) / r["area_um2"] - 1
        re_ = c * r["proxy_E_filter"] / r["E_dyn_pJ"] - 1
        crit = f"{r['crit_ns']:.3f}" if r.get("crit_ns") is not None else "–"
        cells = f"{r['cells']:,}" if r.get("cells") else "–"
        out.append(f"| {k} | {r['FA']:,} | {r['ff']:,} | {r['area_um2']:,.0f} | {ra:+.1%} "
                   f"| {r['proxy_E_filter']:,.0f} | {r['E_dyn_pJ']:,.1f} | {re_:+.1%} "
                   f"| {r['pJ_per_bit']:.3f} | {r['E_port_pJ']:,.1f} | {r['p_leakage_W'] * 1e6:,.1f} "
                   f"| {crit} | {cells} |")
    out += ["", "## Gate (locked): ratio to direct, synthesis vs proxy", "",
            f"Pass if |Δ| ≤ {AREA_GATE} (area, proxy = FA + FF) and ≤ {ENERGY_GATE} (energy), "
            "and 'better than direct' (ratio < 1) agrees.", "",
            "| point | structure | area proxy | area synth | Δ | energy proxy | energy synth | Δ | pass "
            "| energy synth + port (info) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    allpass = True
    for (N, L) in sorted({(r["N"], r["L"]) for r in R}):
        pts = {r["structure"]: r for r in R if (r["N"], r["L"]) == (N, L)}
        if "direct" not in pts:
            continue
        d = pts["direct"]
        for s, r in pts.items():
            if s == "direct":
                continue
            ap = (r["FA"] + r["ff"]) / (d["FA"] + d["ff"])
            asy = r["area_um2"] / d["area_um2"]
            epr = r["proxy_E_filter"] / d["proxy_E_filter"]
            esy = r["E_dyn_pJ"] / d["E_dyn_pJ"]
            ok = (abs(asy - ap) <= AREA_GATE and abs(esy - epr) <= ENERGY_GATE
                  and (asy < 1) == (ap < 1) and (esy < 1) == (epr < 1))
            allpass &= ok
            esp = (r["E_dyn_pJ"] + r["E_port_pJ"]) / (d["E_dyn_pJ"] + d["E_port_pJ"])
            out.append(f"| ({N}, {L}) | {s.replace('o', '∘')} | {ap:.2f} | {asy:.2f} | {asy - ap:+.2f} "
                       f"| {epr:.2f} | {esy:.2f} | {esy - epr:+.2f} | {'yes' if ok else '**no**'} "
                       f"| {esp:.2f} |")
    out += ["", f"**Gate: {'PASS' if allpass else 'FAIL'}** (over the designs above).", ""]
    if all("p_group_W" in r and "area_group_um2" in r for r in R):
        out += ["## By node type (hierarchical synthesis only)", "",
                "Cells are grouped by instance prefix: `mul` = multiplier leaves, `add` = two-input adder "
                "leaves, `top` = flip-flops, tie cells and anything outside a leaf.  Proxy units: area FA "
                "(mul wx·wh, add width) and FF bits; energy toggle-eq (the P3 terms mul / add / reg).  "
                "µm²/unit and fJ/unit are synthesis divided by proxy; a proxy with the right weights "
                "would give the same value in every row of a column.", "",
                "| design | mul µm²/FA | add µm²/FA | top µm²/FF | mul pJ/blk | add pJ/blk | top pJ/blk "
                "| mul fJ/toggle-eq | add fJ/toggle-eq | top(reg) fJ/toggle-eq |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for k, r in zip(keys, R):
            ag, pg, pe = r["area_group_um2"], r["p_group_W"], r["proxy_E"]
            e = {g: (pg[g][0] + pg[g][1]) * PERIOD_NS * 1e3 for g in pg}  # W*ns -> pJ
            f = lambda num, den: f"{num / den:.2f}" if den else "–"
            out.append(f"| {k} | {f(ag['mul'], r['fa_mul'])} | {f(ag['add'], r['fa_add'])} "
                       f"| {f(ag['top'], r['ff'])} | {e['mul']:.1f} | {e['add']:.1f} | {e['top']:.1f} "
                       f"| {f(e['mul'] * 1e3, pe['mul'])} | {f(e['add'] * 1e3, pe['add'])} "
                       f"| {f(e['top'] * 1e3, pe['reg'])} |")
        out.append("")
    return "\n".join(out)


# ----------------------------------------------------------------------------- driver

def synthesize(dd: Path, meta, r: dict, reuse: bool):
    fresh = ((dd / "netlist.v").exists() and (dd / "stat.txt").exists()
             and (dd / "netlist.v").stat().st_mtime > (dd / "rtl.v").stat().st_mtime)
    if fresh and reuse:
        r.update(parse_stat(dd))
        if HIER:
            r["area_group_um2"] = area_groups(dd)
        print("  syn (reused)", r["area_um2"], "um2", flush=True)
    else:
        r.update(stage_syn(dd, meta))
        print("  syn", r["area_um2"], "um2", flush=True)


def run_conds(dd: Path, b, act, h, N: int, names: list[str], stages: list[str], reuse: bool, r: dict, save):
    """All stages of one design for several conditions; each stage compiles once and then runs every condition."""
    from estimator import _set_taps, conditions
    conds = conditions(N, b.L, names)
    runs = {c.name: dd / f"run_{c.name}" for c in conds}
    if "rtl" in stages or not (dd / "meta.json").exists():
        meta = write_rtl(dd, b, act, h)
        exe = compile_tb(dd, [dd / "rtl.v"], meta["top"], meta, "rtl.saif", "rtl")
        for c in conds:
            runs[c.name].mkdir(exist_ok=True)
            _set_taps(b, c.h)
            write_stimulus(runs[c.name], c.xq, b.L, {**meta, "coefs": coefficients(b, meta["coefs"])})
            run_tb(exe, runs[c.name], "rtl")
            check_convolution(runs[c.name], meta, c.xq, c.h)
        shutil.rmtree(exe.parent)
        (dd / "meta.json").write_text(json.dumps(meta))
        print("  rtl ok", {k: meta[k] for k in ("mul", "add", "reg", "negations")}, *names, flush=True)
    meta = json.loads((dd / "meta.json").read_text())
    r.update({k: meta[k] for k in ("mul", "add", "reg", "negations", "ff_bits")})
    if "syn" in stages:
        synthesize(dd, meta, r, reuse)
    out = r.setdefault("conds", {})
    if "gate" in stages:
        exe = compile_tb(dd, [CELLS, dd / "netlist.v"], meta["top"], meta, "gate.saif", "gate")
        for c in conds:
            _set_taps(b, c.h)
            out[c.name] = {"activity_nets_checked": gate_run(exe, runs[c.name], b, act, c.xq)}
            print(f"  {c.name}: gate == rtl; activity ==", out[c.name]["activity_nets_checked"], "model nets", flush=True)
        shutil.rmtree(exe.parent)
        save()
    if "power" in stages:
        for c in conds:
            _set_taps(b, c.h)
            activity_check(runs[c.name], b, act, c.xq)  # no power from a stale SAIF
            out.setdefault(c.name, {}).update(stage_power(runs[c.name], meta, dd / "netlist.v"))
            print(f"  {c.name}: power", out[c.name]["p_internal_W"] + out[c.name]["p_switching_W"], "W dyn", flush=True)
            save()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="32x32,16x64,32x64")
    ap.add_argument("--stages", default="rtl,syn,gate,power")
    ap.add_argument("--only", default="", help="substring filter on design names")
    ap.add_argument("--reuse-syn", action="store_true", help="skip synthesis if the netlist is newer than the RTL")
    ap.add_argument("--synth", choices=("hier", "flat"), default="hier",
                    help="hier: leaf modules (docs/method.md); flat: the pilot's synth -flatten")
    ap.add_argument("--work", default="", help="keep designs, results and report in build/p4/WORK/ only")
    ap.add_argument("--plans", default="", help="fast structures instead of PLANS, e.g. P2oP2oT4,F2hoP2oP2")
    ap.add_argument("--conds", default="", help="conditions to simulate on one compiled netlist, e.g. sparse7,dense1")
    a = ap.parse_args()
    global HIER
    HIER = a.synth == "hier"
    stages = a.stages.split(",")
    base = WORK / a.work if a.work else WORK / "hier" if HIER else WORK
    base.mkdir(parents=True, exist_ok=True)
    resf = base / "results.json"
    res = json.loads(resf.read_text()) if resf.exists() else {}
    if any(s in stages for s in ("syn", "gate", "power")):
        ensure_lib()
    for pt in a.points.split(",") if stages != ["report"] else []:
        N, L = map(int, pt.split("x"))
        if a.plans:
            PLANS[L] = [p.split("o") for p in a.plans.split(",")]
        xq, hq, ds = designs(N, L)
        for name, b, act, h in ds:
            key = f"N{N}_L{L}_{name}"
            if a.only and a.only not in key:
                continue
            dd = base / key
            dd.mkdir(exist_ok=True)
            r = res.get(key, {})
            _, E, *_ = circuit_energy(b, act, xq)
            r.update({"N": N, "L": L, "structure": name, "proxy_E_filter": sum(E.values()),
                      "proxy_E": E, **proxy_area(b, act)})
            print(f"[{key}]", flush=True)
            if a.conds:
                def save():
                    res[key] = r
                    resf.write_text(json.dumps(res, indent=1))
                run_conds(dd, b, act, h, N, a.conds.split(","), stages, a.reuse_syn, r, save)
                save()
                continue
            if "rtl" in stages or not (dd / "meta.json").exists():
                meta = stage_rtl(dd, name, b, act, h, xq, hq)
                (dd / "meta.json").write_text(json.dumps(meta))
                print("  rtl ok", {k: meta[k] for k in ("mul", "add", "reg", "negations")}, flush=True)
            meta = json.loads((dd / "meta.json").read_text())
            r.update({k: meta[k] for k in ("mul", "add", "reg", "negations", "ff_bits")})
            if "syn" in stages:
                synthesize(dd, meta, r, a.reuse_syn)
            if "gate" in stages:
                r["activity_nets_checked"] = stage_gate(dd, meta, b, act, xq)
                print("  gate == rtl; activity ==", r["activity_nets_checked"], "model nets", flush=True)
            if "power" in stages:
                activity_check(dd, b, act, xq)  # also when the gate stage ran earlier: no power from a stale SAIF
                r.update(stage_power(dd, meta))
                print("  power", r["p_internal_W"] + r["p_switching_W"], "W dyn", flush=True)
            res[key] = r
            resf.write_text(json.dumps(res, indent=1))
    if "report" in stages:
        name = "p4-calibration.md" if HIER else "p4-calibration-flat.md"
        (base / "report.md" if a.work else ROOT / "docs" / "generated" / name).write_text(report(res))


if __name__ == "__main__":
    main()
