# Fast FIR Explorer

[![CI](https://github.com/inQuitiVe/fast-fir-explorer/actions/workflows/ci.yml/badge.svg)](https://github.com/inQuitiVe/fast-fir-explorer/actions/workflows/ci.yml)

![The 1,024 multipliers of a direct-form filter fold into 243, one fast-FIR layer at a time, while adders, area and energy shrink](docs/figures/fast-fir-folding.webp)

*A 32-tap filter that takes 32 samples per clock. Each layer lets two cross products share one multiplier.*

**Why it is needed.** A high-speed receiver samples faster than any digital clock, so its equalizer has to filter 16 to 128 samples in every clock cycle. In direct form, N taps and L samples per clock take L·N multipliers, and at the points studied here the multipliers burn 72–83% of the filter's energy. Fast FIR algorithms trade multipliers for adders. They can be nested in thousands of ways, and the best way changes with N, L and the taps.

**What it does.** The explorer builds every nesting as a circuit, prices it with synthesized parts, and searches 31 filter sizes with six sets of taps. **A fast structure beats direct form in energy in all 186 cases, by 17% to 68%.** At 64 taps and 64 samples per clock it needs 38% of the area and 32% of the energy.

**How far to trust it.** Eight designs were predicted first and synthesized afterwards. Every predicted energy was within 2% of gate-level simulation.

## At a glance

| Property | Value |
|---|---|
| Filter sizes | N = 8–64 taps, L = 16–64 samples per clock, plus (48, 128) |
| Structures searched | 84,599 distinct circuits, in 8 hours on one computer |
| Energy against direct form | 0.32–0.83 |
| Area of the same structures | 0.38–0.69 |
| Whole adaptive equalizer against direct form | energy 0.37–0.89, area 0.40–0.82 |
| Prediction error | at most 2.0% in energy, 22 synthesized designs and tap sets |
| Technology | Nangate45, typical corner, 7-bit samples, 9-bit taps |
| Tools | Python and NumPy, Yosys, Verilator, OpenSTA |

Energies are dynamic, without wires, glitches or leakage.

```mermaid
flowchart LR
    plan["Structure<br/>F2h³∘P2²"] --> circuit["Circuit graph<br/>multipliers, adders, registers"]
    circuit --> e0["E0: toggle counts<br/>under 1 s"]
    e0 -->|"10% kept"| e1["E1: nets inside<br/>synthesized leaf cells<br/>7–15 s"]
    e1 --> front["Best structure<br/>per filter size"]
    circuit --> v["Verilog"] --> e2["E2: synthesis, gate-level<br/>simulation, OpenSTA<br/>hours"]
    e2 -.->|"checks"| e1
```

## How it was built

| Stage | Work | Where |
|---|---|---|
| Model | Every structure as a graph, counted and simulated | `scripts/ffa_model.py` |
| RTL | A generator that writes Verilog for any structure | `scripts/emit_verilog.py` |
| Estimation | Energy from synthesized leaf cells, without fitted parameters | `scripts/estimator.py`, `leaf_lib.py` |
| Search | A screen that corrects itself while it runs | `scripts/search_run.py` |
| Adaptive equalizer | Gradient, accumulators and tap combination, bit-exact in closed loop | `scripts/adapt_*.py` |
| Reference | Synthesis, gate-level simulation and power analysis | `scripts/p4_run.py` |

## Method

**One layer.** Split the samples and the taps into even and odd halves. Direct form needs four sub-filters:

$$
Y_0 = H_0X_0 + z^{-1}H_1X_1,\qquad Y_1 = H_0X_1 + H_1X_0
$$

Fast-2 computes $Y_1 = (H_0+H_1)(X_0+X_1) - H_0X_0 - H_1X_1$ and reuses the two products $Y_0$ already needs, so three sub-filters are enough. Each sub-filter can be split again:

![A 4-parallel filter as Fast-2 inside Fast-2: three outer branches, each with three sub-filters](docs/figures/fig5-fast4-cascade.svg)

**Where the delay sits.** The transposed form (P) puts its register at the input, the Parker–Parhi form (F) behind the multipliers. A hybrid layer (F2h) also reuses the inputs that its neighbours have already prepared. Mixing the kinds is what the search exploits.

**Three estimators, each used only where it is accurate.** E0 counts toggles and only decides what deserves a closer look. E1 computes load, slew and energy of every net inside every leaf cell. E2 is the full flow and serves as the reference. [`docs/method.md`](docs/method.md) has the formulas, the acceptance limits and the search rule.

## Experiments

| What is tested | How | Result | Command |
|---|---|---|---|
| Filter output and counts | every structure against convolution and closed formulas | all agree | `check_ffa.py` |
| Changing taps | which structures use current taps, simulated against the formula | all agree | `check_adaptive.py` |
| E1 against E2 | 8 designs predicted before synthesis | energy within 2.0%, ratio within 0.011 | `check_estimator.py` |
| Search | 10 more predictions, 2 points where every circuit is known | energy within 0.9%, no best structure missed | `check_search.py` |
| Adaptive equalizer | 4 whole designs predicted before synthesis | energy within 1.1%, ratio within 0.003 | `check_adapt.py` |

CI runs the first two rows on every push.

## Results

**Fast FIR saves energy at every size, and more when the filter is large.** Each cell divides the energy of the best fast structure by that of direct form:

![Energy of the best fast structure over direct form for 30 filter sizes, with sparse and dense taps](docs/figures/fig10-search-energy-ratio.svg)

**Fewer multipliers do not have to mean more adders.** At (32, 32), five layers take the multipliers from 1,024 to 243 and the adders from 992 to 749:

| Fast-2 layers | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Multipliers | 1024 | 768 | 576 | 432 | 324 | **243** |
| Adders | 992 | 1024 | 944 | 856 | 758 | **749** |
| Area | 1.00 | 0.86 | 0.73 | 0.61 | 0.53 | **0.47** |
| Energy, dense taps | 1.00 | 0.76 | 0.67 | 0.57 | 0.52 | **0.46** |

**The order of the layers matters.** Hybrid layers outside and transposed layers inside give 749 adders at L = 32. The published hybrid, transposed only in the innermost layer, needs 779. For L = 4 and the hybrid at L = 8, an exhaustive search over circuits with up to three helper sums found nothing smaller.

**Padding has to be pruned.** With fewer taps than samples per clock, the structure is padded with zeros. At (32, 64) the same structure has 1.09 times the area of direct form with the padding and 0.56 times without it.

**The savings survive in an adaptive equalizer.** It also has to compute a gradient, and the gradient costs the same for both filters. A fast FIR run backward computes that gradient too: 1,024 multipliers become 243, which saves 14–50% of the whole circuit's energy.

![Energy of the whole adaptive equalizer, split by part, for direct form and the best fast structure](docs/figures/fig12-adapt-cost-split.svg)

**One structure is enough for many channels.** A single compromise structure per filter size stays within 7.3% of the best energy for all six sets of taps.

All tables: [search](docs/generated/search.md), [adaptive equalizer](docs/generated/adapt.md), [blind test](docs/generated/estimator-gates.md), [adder counts](docs/generated/adder-search.md), [synthesis](docs/generated/p4-calibration.md).

## Run it

[`uv`](https://docs.astral.sh/uv/) installs what the scripts need:

```bash
uv run --with numpy python scripts/check_ffa.py          # structures, about 1 minute
uv run --with numpy python scripts/check_adaptive.py     # changing taps
uv run --with numpy python scripts/estimator_run.py --help
uv run --with numpy python scripts/search_run.py search --points 32x32
uv run --with numpy python scripts/p4_run.py --points 32x32
```

The last two also need Yosys, Verilator and Docker, which brings OpenSTA and the Nangate45 library in the OpenROAD-flow-scripts image. The header of each script lists its options.

```
scripts/         model, Verilog generator, estimators, search, checks
rtl/             testbenches for the generated Verilog
docs/method.md   structures, estimators, acceptance limits
docs/generated/  every result table, written by the scripts
docs/figures/    figures, written by scripts/make_figures.py
```

## Credits

The Fast-2 and Fast-3 algorithms follow Parker and Parhi. The hybrid structure follows Parhi (ISCAS 2026). The study starts from the [FIR architecture slides](https://inquitive.github.io/assets/docs/fir-architecture-slides.pdf) by Hsiang-Chun Yang and Chi-Han Chiu, whose transposed matrix form is the P layer here.

Released under the [MIT License](LICENSE).
