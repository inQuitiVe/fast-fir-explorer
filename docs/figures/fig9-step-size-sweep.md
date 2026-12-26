# Figure 9 data: LMS step-size sweep to divergence (generated)

L = 16, N = 32, synthetic PAM-4 channel `SYNTH_CH` (not measured), SNR 25 dB, training
mode, 4 seeds, 3000 blocks.  The D = 8 grid was refined after a first run (see code).  mu = 0.0004 x multiple.  Steady-state MSE = last 500 blocks.
diverged = MSE not finite or > 0 dB.  settled = last two 500-block windows within 0.3 dB.

| D | structure | max stable mu multiple | usable mu (within 1 dB of best) | best MSE (dB) | at mu multiple | settled at best |
|---:|---|---:|---:|---:|---:|---|
| 2 | reference (direct dot products; = P2⁴) | 16 | 13 | -20.88 | 1 | True |
| 2 | F2⁴ | 14 | 12 | -20.88 | 1 | True |
| 2 | F2h³∘P2 | 16 | 13 | -20.88 | 1 | True |
| 2 | T4∘T4 (slide form) | 14 | 12 | -20.88 | 1 | True |
| 8 | reference (direct dot products; = P2⁴) | 5.25 | 4.5 | -20.88 | 1 | True |
| 8 | F2⁴ | 4.5 | 4 | -20.88 | 1 | True |
| 8 | F2h³∘P2 | 5 | 4.5 | -20.88 | 1 | True |
| 8 | T4∘T4 (slide form) | 4.5 | 4 | -20.88 | 1 | True |
