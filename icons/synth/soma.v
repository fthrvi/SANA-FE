// Cell-body update rules as single-step datapaths, taken from the fixed-point
// arithmetic in plugins/{lif_soma,adlif_soma,silif_soma,silif_family}.cpp.
// Stored formats as in the pinned bit counts: 24-bit state (sign, 8 integer,
// 15 fraction), 12-bit parameters (sign, 1 integer, 10 fraction).
// State and parameters enter and leave through ports: on a Loihi-style core
// they live in memory and this logic is shared by every neuron on the core.
`define SW 24
`define PW 12
`define SF 15
`define PF 10

module sat #(parameter IN = 40) (input signed [IN-1:0] x, output signed [`SW-1:0] y);
  wire over  = ~x[IN-1] & |x[IN-2:`SW-1];
  wire under =  x[IN-1] & ~&x[IN-2:`SW-1];
  assign y = over ? {1'b0, {(`SW-1){1'b1}}} : under ? {1'b1, {(`SW-1){1'b0}}} : x[`SW-1:0];
endmodule

// parameter x state, rounded to nearest, saturated back to the state format
module pmul (input signed [`PW-1:0] p, input signed [`SW-1:0] s, output signed [`SW-1:0] y);
  wire signed [`SW+`PW-1:0] full = p * s;
  wire signed [`SW+`PW:0] rounded = full + (1 <<< (`PF-1));
  wire signed [`SW+`PW-`PF:0] shifted = rounded >>> `PF;
  sat #(`SW+`PW-`PF+1) s0 (shifted, y);
endmodule

module addsat (input signed [`SW-1:0] a, input signed [`SW-1:0] b, input sub, output signed [`SW-1:0] y);
  wire signed [`SW:0] r = sub ? a - b : a + b;
  sat #(`SW+1) s0 (r, y);
endmodule

// Loihi-style reference: a 24-bit accumulator (the unit Boyle et al. 2025 report as 146 cells)
module accumulator (input clk, input signed [`SW-1:0] i, output reg signed [`SW-1:0] u);
  always @(posedge clk) u <= u + i;
endmodule
module accumulator_comb (input signed [`SW-1:0] u, input signed [`SW-1:0] i, output signed [`SW-1:0] un);
  assign un = u + i;
endmodule

module lif (input signed [`SW-1:0] u, i, input spike, input signed [`PW-1:0] alpha, bias,
            output signed [`SW-1:0] un, output spike_n);
  wire signed [`SW-1:0] one = 1 <<< `SF, reset, drive, leak, inj;
  wire signed [`SW-1:0] bias_s = bias <<< (`SF-`PF);
  addsat a0 (u, spike ? one : `SW'd0, 1'b1, reset);
  addsat a1 (i, bias_s, 1'b0, drive);
  pmul m0 (alpha, reset, leak);
  pmul m1 ((`PW'sd1 <<< `PF) - alpha, drive, inj);
  addsat a2 (leak, inj, 1'b0, un);
  assign spike_n = un > one;
endmodule

// adLIF and SiLIF share this rule (they differ in how the parameters are trained)
module adlif (input signed [`SW-1:0] u, w, i, input spike, input signed [`PW-1:0] alpha, beta, a, b, bias,
              output signed [`SW-1:0] un, wn, output spike_n);
  wire signed [`SW-1:0] one = 1 <<< `SF, wb, wa, w1, reset, d0, drive, leak, inj;
  wire signed [`SW-1:0] bias_s = bias <<< (`SF-`PF), b_s = b <<< (`SF-`PF);
  pmul m0 (beta, w, wb);
  pmul m1 (a, u, wa);
  addsat a0 (wb, wa, 1'b0, w1);
  addsat a1 (w1, spike ? b_s : `SW'd0, 1'b0, wn);
  addsat a2 (u, spike ? one : `SW'd0, 1'b1, reset);
  addsat a3 (i, bias_s, 1'b0, d0);
  addsat a4 (d0, wn, 1'b1, drive);
  pmul m2 (alpha, reset, leak);
  pmul m3 ((`PW'sd1 <<< `PF) - alpha, drive, inj);
  addsat a5 (leak, inj, 1'b0, un);
  assign spike_n = un > one;
endmodule

module csilif (input signed [`SW-1:0] ur, ui, i, input spike, input signed [`PW-1:0] ar, ai, b, bias,
               output signed [`SW-1:0] urn, uin, output spike_n);
  wire signed [`SW-1:0] one = 1 <<< `SF, half = 1 <<< (`SF-1), reset, drive, ra, rb, rin, r0, ia, ib;
  wire signed [`SW-1:0] bias_s = bias <<< (`SF-`PF);
  addsat a0 (ur, spike ? half : `SW'd0, 1'b1, reset);
  addsat a1 (i, bias_s, 1'b0, drive);
  pmul m0 (ar, reset, ra);
  pmul m1 (ai, ui, rb);
  pmul m2 (b, drive, rin);
  addsat a2 (ra, rb, 1'b1, r0);
  addsat a3 (r0, rin, 1'b0, urn);
  pmul m3 (ai, reset, ia);
  pmul m4 (ar, ui, ib);
  addsat a4 (ia, ib, 1'b0, uin);
  assign spike_n = urn > half;           // 2*Re(u) > 1, as in the plugin
endmodule
