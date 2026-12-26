// Testbench of the adaptive equaliser (docs/method.md).
// tb.sv with a second stimulus: cbus carries the errors and the update enable, new in every block.
// Block 0 shows the initial state: it has no clock edge, so the accumulators keep their start values and all other
// registers are 0.  From block 1 on, xbus and cbus change with the clock edge, as if they came from registers.
// Defines (from scripts/p4_run.py): TOP, XW, CW, YW, NB, WARM, DUMP (activity file name).
`timescale 1ns/1ps
module tb;
  reg clk = 1'b0;
  reg [`XW-1:0] xmem [0:`NB-1];
  reg [`CW-1:0] cmem [0:`NB-1];
  reg [`XW-1:0] xbus;
  reg [`CW-1:0] cbus;
  wire [`YW-1:0] ybus;
  integer k, fo;

  `TOP dut (.clk(clk), .xbus(xbus), .cbus(cbus), .ybus(ybus));

  initial begin
    $readmemh("x.hex", xmem);
    $readmemh("c.hex", cmem);
    fo = $fopen("y.hex", "w");
    for (k = 0; k < `NB; k = k + 1) begin
      if (k == `WARM) begin
        $dumpfile(`DUMP);
        $dumpvars(0, dut);
      end
      #0.05;
      if (k > 0) clk = 1'b1;
      xbus <= xmem[k];
      cbus <= cmem[k];
      #0.25;
      clk = 1'b0;
      #0.70;
      $fwrite(fo, "%h\n", ybus);
    end
    $fclose(fo);
    $finish;
  end
endmodule
