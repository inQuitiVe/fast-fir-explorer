// P4a testbench (docs/method.md).
// Drives one block per 1 ns block clock (spec: DSP ~1 GHz), holds the coefficients constant,
// changes xbus at the same clock edge as the design's registers (as if x came from a register),
// so each net settles once per block (docs/method.md),
// writes every block's ybus to y.hex and dumps switching activity from block WARM to the end.
// Defines (from scripts/p4_run.py): TOP, XW, CW, YW, NB, WARM, DUMP (activity file name).
`timescale 1ns/1ps
module tb;
  reg clk = 1'b0;
  reg [`XW-1:0] xmem [0:`NB-1];
  reg [`CW-1:0] cmem [0:0];
  reg [`XW-1:0] xbus;
  reg [`CW-1:0] cbus;
  wire [`YW-1:0] ybus;
  integer k, fo;

  `TOP dut (.clk(clk), .xbus(xbus), .cbus(cbus), .ybus(ybus));

  initial begin
    $readmemh("x.hex", xmem);
    $readmemh("c.hex", cmem);
    cbus = cmem[0];
    fo = $fopen("y.hex", "w");
    for (k = 0; k < `NB; k = k + 1) begin
      if (k == `WARM) begin
        $dumpfile(`DUMP);
        $dumpvars(0, dut);
      end
      #0.05;
      clk = 1'b1;
      xbus <= xmem[k];  // same edge as the registers: flip-flops still sample the previous block
      #0.25;
      clk = 1'b0;
      #0.70;
      $fwrite(fo, "%h\n", ybus);
    end
    $fclose(fo);
    $finish;
  end
endmodule
