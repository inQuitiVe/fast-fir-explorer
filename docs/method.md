# Method

How the numbers in [`docs/generated/`](generated/) are made: the structures, the three estimators, the checks each must pass, and the adaptive circuit.

## 1. Structures

An L-parallel FIR filter with N taps takes L samples per clock (one *block*) and returns L outputs. **Direct form** multiplies every sample by every tap it meets: $LN$ multipliers and $L(N-1)$ adders.

A fast FIR structure is written from the outer to the inner layer, for example F2h³∘P2². Each layer splits both the samples and the taps into 2, 3 or 4 interleaved groups.

| Layer | Splits by | Sub-filters | Pre- and post-adders per lane | What it is |
|---|---|---|---|---|
| T2, T3, T4 | 2, 3, 4 | 4, 9, 16 | 2, 6, 12 | traditional polyphase split, saves nothing |
| F2, F3 | 2, 3 | 3, 6 | 4, 10 | Parker–Parhi fast FIR; the delay sits after the multipliers |
| P2, P3 | 2, 3 | 3, 6 | 4, 12 | transposed fast FIR; the delay sits at the input |
| F2h, F3h | 2, 3 | 3, 6 | fewer than F2, F3 | hybrid: a branch whose input is the sum of two others reuses the leaf inputs of those branches |

With $L_i$, $M_i$, $A_i$, $D_i$ the split, sub-filters, adders and delays of layer $i$, and $n = N/\prod L_i$ taps left in each innermost sub-filter:

$$
M = n\prod_i M_i,\qquad
A = \sum_i A_i\prod_{k<i}M_k\prod_{j>i}L_j + (n-1)\prod_i M_i,\qquad
D = \sum_i D_i\prod_{k<i}M_k + (n-1)\prod_i M_i
$$

$M$ is the number of multipliers, $A$ of adders, $D$ of registers. A 2-way layer leaves 3/4 of the multipliers, a 3-way layer 2/3. `ffa_model.py` builds every structure as a graph and counts it. `check_ffa.py` compares the counts with these formulas and the output with a plain convolution.

Two layers combine into one matrix layer: with outer indices 1 and inner indices 2, input offset $o = L_1o_2 + o_1$, tap index $j = L_1j_2 + j_1$ and output index $c = L_1c_2 + c_1$, and the entries multiply.

**N smaller than L.** The innermost sub-filters are padded with zero taps, and every multiplier and adder fed only by padding is removed. At (32, 64), P2⁴∘T2² has an area ratio of 0.557 with this pruning and 1.085 without.

## 2. Three estimators

The space holds thousands of structures per point, and one synthesis-to-power run takes minutes to hours. Each layer therefore does only what it is accurate enough for.

| | Area | Energy | Used to |
|---|---|---|---|
| **E0** | sum of leaf modules, each synthesized once per word width | toggles of three groups (multipliers, adders, registers) in the integer model × one constant each | choose which structures deserve E1 |
| **E1** | same | every net inside every leaf: toggles from the integer model, load, slew, and the energy tables of the cell library. No fitted parameter | find the best structures and compare them with direct form |
| **E2** | synthesis of the whole design | gate-level simulation and OpenSTA | the reference |

`p4_run.py` is the E2 flow: generated Verilog → RTL simulation → Yosys (leaf modules, one per multiplier and per two-input adder) → gate-level simulation → OpenSTA. In its reports it is called P4a. A design reports a number only if

- RTL and netlist outputs equal the integer convolution bit for bit, over 600 blocks,
- every net toggles as often as the integer model says,
- a second calculation of the switching power (½·C·V²·toggles) agrees with OpenSTA within 3%.

`cost_model.py` is the first-order model that came before E1 (P3 in the reports): full adders and flip-flops times toggles. Against synthesis its area ratios were off by at most 0.01. Its energy ratios came out too low, because an adder spends more energy per toggle than a multiplier, and that is the reason E1 looks inside each leaf.

**Conditions of all energies.** Nangate45, typical corner. Samples 7 bits, taps 9 bits, 1 ns block clock. Dynamic energy (internal + switching) in pJ per block over blocks 100–599, zero delay, no wires, no leakage.

**Coefficient sets.** `sparse7`, `sparse11`, `sparse12`: the Wiener solution of an equaliser for a synthetic channel, three random seeds. `dense1`, `dense2`: uniform random taps. `long`: the Wiener solution for a longer synthetic channel.

## 3. Blind test of E1

The constants, limits and eight predictions were fixed before the eight designs were synthesized. The points (24, 48) and (48, 64) had never been synthesized before.

| Gate | Limit | Result |
|---|---|---|
| Energy error | 5% | at most 1.99% |
| Difference in energy ratio | 0.03 | at most 0.011 |
| Better or worse than direct | same answer | same for all six |
| Area difference | 0.1% | rounding error |

Energy ratios within 1 ± 0.03 count as a tie. Later rounds reuse the same limits: ten designs of the search and four adaptive designs, all passed ([search](generated/search.md), [adaptive](generated/adapt.md)).

## 4. Search

`search_run.py` covers N ∈ {8, 16, 24, 32, 48, 64} × L ∈ {16, 24, 32, 48, 64} plus (48, 128), all layer kinds in every order, and six coefficient sets: 84,599 distinct circuits by E0 and 8,856 of them by E1, 8 hours on one computer.

At each point it repeats three steps:

1. Fit the three E0 constants to the E1 results so far.
2. Run E1 on the 40 structures most likely to lie on the area-energy front.
3. Stop when the front has not changed for three rounds and every remaining structure is more than 3 standard deviations away from it.

The rule was accepted on two points where E1 is known for every circuit (4,647 circuits). From 16 random starts each, it missed no structure on the front.

`adder_search.py` asks whether the adders can shrink further once the multipliers are fixed. It raises a lower bound by exhaustive search over circuits with up to three helper sums.

## 5. Adaptive equaliser

`adapt_run.py` adds the update circuit: gradient, tap accumulators, and the adder tree that turns N taps into the M combined taps of the structure. A closed-loop integer model fixes every coefficient, error and output, and the circuit must reproduce them bit for bit.

| Update | Error | Output phases used | Every |
|---|---|---|---|
| LMS, all phases | 8 bits | L | block |
| LMS, 4 phases | 8 bits | 4 | block |
| sign-sign, all phases | sign only | L | block |
| sign-sign, 4 phases, K = 16 | sign only | 4 | 16 blocks |

**Step size.** Each design uses the largest power of two whose error stays within 1 dB of its own best (the *usable* step).

**Coefficient age.** A product that passes a register after its multiplier uses a tap that is one block old. In P structures every delay sits at the input, so all taps are current (*exact*). F and F2h structures mix ages, which costs stability margin only at large steps ([age table](generated/adaptive-age-table.md), [step sweep](figures/fig9-step-size-sweep.md)).

**Fast gradient.** Filtering is $y = Xh$ and the LMS gradient is $g = X^{\mathsf T}e$, so transposing a fast FIR gives a fast gradient circuit. One step, with $e_0, e_1$ the errors of even and odd phases:

$$
P_0 = X_0(e_0+e_1),\quad P_1 = (X_1-X_0)e_1,\quad P_2 = (X_{-1}-X_0)e_0,\qquad g_{2i} = P_0+P_1,\quad g_{2i+1} = P_0+P_2
$$

$X_k$ holds the samples whose phase minus tap index is $k$ modulo 2, shifted by $k$. Five steps at (32, 32) take the gradient from 1,024 to 243 multipliers.

## 6. Stored results

Each stored row carries a hash of the model sources, the Yosys build and the cell library, so a row never survives a change of the model. The hashes were renewed once, when comments and report texts were translated into English. The code itself did not change: its syntax trees are identical, and the reports rebuild to the same numbers.

The lock files (`estimator-lock.json`, `search-lock.json`, `adapt-lock.json`) hold the predictions as they were before E2 ran. Row data and leaf caches go to `build/`, which is not tracked. Recomputing them needs Yosys, Verilator, OpenSTA and the Nangate45 library.
