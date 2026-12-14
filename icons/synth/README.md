# Circuit size of the four cell-body rules (29 Nov 2026)

Question: how much logic does each cell-body rule need, in the same unit Boyle et al. (ICONS 2025)
used for the digital dendrite (Yosys standard cells: 146 for a 24-bit accumulator, 70,261 for the dendrite)?

Method: `soma.v` writes each rule as a single-step datapath (one multiplier per product, saturating adds),
following the fixed-point arithmetic in `plugins/*.cpp`. Formats: 24-bit state, 12-bit parameters, which
are the formats behind the pinned 49 / 109 / 97 stored bits. State and parameters are ports (memory is
counted separately). Synthesis: Yosys 0.71 (`yowasp-yosys`), `synth -top <module> -flatten; stat`.

Calibration: our 24-bit accumulator with its register is 144 cells; the paper reports 146.

| Rule | Multipliers | Cells |
|---|---:|---:|
| 24-bit accumulator (reference) | 0 | 144 |
| LIF | 2 | 4,051 |
| adLIF / SiLIF (same rule) | 4 | 8,203 |
| C-SiLIF | 5 | 9,813 |

Not done: the Verilog has not been simulated against the plugin outputs; no second reader; one design
point only (a design that reuses one multiplier over several steps would be smaller and slower); generic
gates, not a 14 nm library; the paper's exact Yosys script is not known to us.

Rerun: `.venv/bin/yowasp-yosys -p "read_verilog soma.v; synth -top lif -flatten; stat"`
