# SiLIF neuron plug-in results

## AUTORANGE outcome (2026-10-24)

`--format auto` is now the default. It measures checkpoint parameters and a
sequential float64 pass over the first 64 SHD **training** samples, applies
`ceil(log2(max_abs)) + 1` magnitude headroom bit plus a sign bit, and gives
state, decay, gain, folded bias, and summed-input/drive their own formats.
`a` and `b` share the measured gain-class allocation. Synaptic weights remain
float64. `--format manual` retains explicit integer-bit control.

### Trained status: FAIL

The trained SiLIF checkpoint is valid and the trained reference, G3a, G3b,
and generous-format G3c checks pass. The overall trained status is nonetheless
**FAIL**, because the fixed-width sweep's required `state_8` point cannot
represent the auto-selected drive range: it needs eight magnitude bits plus a
sign in an eight-bit word. The integer allocation was not clamped and no gate
or threshold was loosened. The sweep reporter now records such a point as
unrepresentable, retains the measurements for every representable point, and
fails `all_requested_points_representable`.

Checkpoint provenance: best validation epoch 73, 100 epochs completed, run
status `ok`. The checkpoint SHA-256 is
`3e5ae518a76788487c1f0464297427ffef6627ddade222ea7e9fa121a9149e32`.

The three exact trained commands were (the glob deliberately matches the real
`SiLIF-N512-s9*` directory naming):

```bash
checkpoint="$(ls -1t <icons-archive>/runs/SiLIF-N512-s9*/checkpoints/best_model.pth | head -n 1)"
run_json="${checkpoint%/checkpoints/best_model.pth}/run.json"

python icons/silif/reference.py \
  --checkpoint "$checkpoint" --run-json "$run_json" --trained-gate \
  --batch-size 64 --readout-samples 20 \
  --report icons/silif/results/reference_report.json

python icons/silif/spike_match.py \
  --checkpoint "$checkpoint" --format auto --calibration-samples 64 \
  --samples 100 --start 0 --mode fixed --mutation-check \
  --report icons/silif/results/spike_match_report.json

python icons/silif/spike_match.py \
  --checkpoint "$checkpoint" --format auto --calibration-samples 64 \
  --sweep --samples 2264 --start 0 --batch-size 64 \
  --report icons/silif/results/fixed_sweep_report.json
```

The first exact G3c invocation exposed the unrepresentable `state_8` point and
aborted before writing a report. The reporter was hardened without changing
the formats: its rerun measured the other nine points and recorded `state_8`
as unrepresentable. Final G3c status remains FAIL for the missing required
measurement.

### Trained reference and selected formats

The float64 zero-init reference classified 2,081/2,264 test samples correctly
(`91.916961%`). The training run recorded `91.938920%`, a zero-init difference
of `-0.021959` percentage points. This small difference is expected because
the hardware/reference contract starts hidden and readout state at zero while
the training class evaluates with `torch.rand` initialization. With identical
zero-initialized hidden spikes, the folded readout matched the original class
on 20/20 argmaxes; maximum absolute output difference was
`7.105427357601002e-15`.

Auto-ranging measured the first 64 sequential SHD training samples. Integer
counts exclude the sign bit.

| Class | Measured max abs | Total bits | Magnitude integer bits | Fraction bits | Representable range |
|---|---:|---:|---:|---:|---:|
| state (`u`, `w`) | 39.438550338 | 32 | 7 | 24 | `[-128, 127.9999999404]` |
| decay (`alpha`, `beta`) | 0.994868682 | 24 | 1 | 22 | `[-2, 1.9999997616]` |
| gain (`a`, `b`) | 2.000000000 | 24 | 2 | 21 | `[-4, 3.9999995232]` |
| folded bias | 1.458056355 | 24 | 2 | 21 | `[-4, 3.9999995232]` |
| summed input / drive | 96.675500669 | 32 | 8 | 23 | `[-256, 255.9999998808]` |

Layer-0 dynamic maxima were `|u|=39.438550338`, `|w|=21.296216418`, summed
input `96.459559257`, input plus bias `96.675500669`, and drive
`96.399878743`. Layer 1 measured `9.403686365`, `14.333158238`,
`34.111523558`, `33.851483526`, and `33.522213003`, respectively.

### Trained G3a/G3b

On test samples 0–99, compiled fixed vs fixed reference and auto-fixed vs
float64 double both matched every spike in both layers. Readout argmax matched
100/100, and saturation counts by class were
`[state=0, decay=0, gain=0, bias=0, drive=0]`.

| Comparison | Layer | Precision | Recall | Jaccard |
|---|---:|---:|---:|---:|
| compiled fixed vs fixed reference | 0 | 1.0 | 1.0 | 1.0 |
| compiled fixed vs fixed reference | 1 | 1.0 | 1.0 | 1.0 |
| auto-fixed vs float64 double | 0 | 1.0 | 1.0 | 1.0 |
| auto-fixed vs float64 double | 1 | 1.0 | 1.0 | 1.0 |

The drop-reset mutation was caught: combined precision `0.806859364`, recall
`0.344451778`, and Jaccard `0.318214197`.

### Trained G3c full-test sweep

All nine measured points processed the full 2,264-sample test set. Their
per-class saturation vector was always `[0, 0, 0, 0, 0]` in the order state,
decay, gain, bias, drive. Hidden agreement and readout argmax were
non-decreasing across the measured points on both axes. `state_8` is not a
measurement: retaining the trained allocation requests eight drive magnitude
bits plus a sign, which does not fit in eight total bits.

| Point | Status | Old agreement | L0 P / R / Jaccard | L1 P / R / Jaccard | Argmax vs double |
|---|---|---:|---:|---:|---:|
| state 8 | unrepresentable | — | — | — | — |
| state 12 | measured | 99.047190% | 0.763439474 / 0.819915866 / 0.653808918 | 0.510236160 / 0.566063440 / 0.366775533 | 1,599/2,264 (70.627208%) |
| state 16 | measured | 99.824496% | 0.986879570 / 0.983305441 / 0.970616654 | 0.889113696 / 0.883199663 / 0.795568772 | 2,226/2,264 (98.321555%) |
| state 24 | measured | 99.998851% | 0.999960351 / 0.999941599 / 0.999901955 | 0.999224510 / 0.999198732 / 0.998424484 | 2,264/2,264 (100.000000%) |
| state 32 | measured | 99.999921% | 0.999995178 / 0.999994374 / 0.999989552 | 0.999945898 / 0.999948653 / 0.999894556 | 2,264/2,264 (100.000000%) |
| params 6 | measured | 98.956867% | 0.717855202 / 0.782597561 / 0.598503304 | 0.488685653 / 0.506832197 / 0.331197680 | 1,894/2,264 (83.657244%) |
| params 8 | measured | 99.392630% | 0.892872985 / 0.894569353 / 0.807861173 | 0.657873347 / 0.660903662 / 0.491852646 | 2,163/2,264 (95.538869%) |
| params 12 | measured | 99.854397% | 0.987911167 / 0.987482162 / 0.975692302 | 0.905786599 / 0.905848082 / 0.827848377 | 2,224/2,264 (98.233216%) |
| params 16 | measured | 99.986500% | 0.999281773 / 0.999273206 / 0.998556022 | 0.990902282 / 0.990850161 / 0.981917423 | 2,257/2,264 (99.690813%) |
| params 24 | measured | 99.999921% | 0.999995178 / 0.999994374 / 0.999989552 | 0.999945898 / 0.999948653 / 0.999894556 | 2,264/2,264 (100.000000%) |

The generous 32-state/24-parameter gate itself passes: both layer Jaccards
exceed `0.99`, readout argmax is 2,264/2,264, and every saturation count is
zero. The sweep elapsed time was `346.306 s`. The trained outcome remains FAIL
solely because all requested sweep widths were not representable.

### Random-init calibration ranges and selected formats

Command:

```bash
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format auto --calibration-samples 64 --samples 100 --start 0 \
  --mode fixed --mutation-check \
  --report icons/silif/results/spike_match_report.json
```

The training calibration pass measured these maximum absolute values and chose
these generous widths. Integer counts below exclude the sign bit.

| Class | Measured max abs | Total bits | Magnitude integer bits | Fraction bits | Representable range |
|---|---:|---:|---:|---:|---:|
| state (`u`, `w`) | 10.466455530 | 32 | 5 | 26 | `[-32, 31.9999999851]` |
| decay (`alpha`, `beta`) | 0.990044008 | 24 | 1 | 22 | `[-2, 1.9999997616]` |
| gain (`a`, `b`) | 1.998307941 | 24 | 2 | 21 | `[-4, 3.9999995232]` |
| folded bias | 0.631566443 | 24 | 1 | 22 | `[-2, 1.9999997616]` |
| summed input / drive | 18.309552105 | 32 | 6 | 25 | `[-64, 63.9999999702]` |

The dynamic detail is also preserved in the JSON: layer-0 maxima were
`|u|=8.434896326`, `|w|=10.466455530`, summed input `13.559851573`, and drive
`12.614303894`; layer-1 maxima were `8.960965218`, `10.393250255`,
`18.309552105`, and `16.835909690`, respectively.

On test samples 0–99, G3a compiled fixed vs fixed reference is exact in both
layers (precision = recall = F1 = Jaccard = `1.0`) and readout argmax is
100/100. G3b auto-fixed vs double has Jaccard `0.9999878800` in layer 0 and
`0.9996125604` in layer 1, with 100/100 argmax and zero saturations in every
class. The drop-reset mutant is caught (combined Jaccard `0.5157217275`).

### Random-init full-test G3c

```bash
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format auto --calibration-samples 64 --sweep --samples 2264 \
  --start 0 --batch-size 64 \
  --report icons/silif/results/fixed_sweep_report.json
```

Every point keeps the auto integer allocations above and changes only total
width. Both hidden agreement and argmax are non-decreasing on both axes. The
per-class saturation vector is `[state=0, decay=0, gain=0, bias=0, drive=0]`
at every point; coarse points lose fractional precision, not range.

| Point | Old agreement | Layer 0 Jaccard | Layer 1 Jaccard | Argmax vs double |
|---|---:|---:|---:|---:|
| state 8 | 98.933331% | 0.466575 | 0.219955 | 23.056537% |
| state 12 | 99.732413% | 0.934819 | 0.668383 | 52.738516% |
| state 16 | 99.967698% | 0.996173 | 0.951642 | 84.098940% |
| state 24 | 99.999881% | 0.999988 | 0.999817 | 100.000000% |
| state 32 | 99.999931% | 0.999993 | 0.999893 | 100.000000% |
| params 6 | 99.330405% | 0.716069 | 0.392407 | 33.215548% |
| params 8 | 99.680463% | 0.911056 | 0.624462 | 50.132509% |
| params 12 | 99.949020% | 0.993135 | 0.925196 | 78.003534% |
| params 16 | 99.996391% | 0.999593 | 0.994473 | 97.393993% |
| params 24 | 99.999931% | 0.999993 | 0.999893 | 100.000000% |

The full-test generous gate passes: both per-layer Jaccards exceed `0.99`,
argmax matches 2,264/2,264, and all class saturation counts are zero. The raw
report elapsed time was `633.009 s`.

The offline build used the exact commands in `icons/BUILD-OFFLINE.md` and
completed successfully. `icons_gatefix_fixed_mode` passed in `1.18 s` and now
also proves that the new `drive_int_bits` control affects executed arithmetic.

The GATE-FIX and original agreement-era evidence below are retained as
historical, manually selected-format results.

## GATE-FIX outcome (2026-10-24)

All executable positive-class, fixed-format, mutation, and monotonicity gates
pass. Every retained raw spike comparison now reports TP/FP/FN/TN, precision,
recall, F1, Jaccard, both firing rates, the all-silent baseline, and the old
agreement value. Plug-in vs matching reference requires precision = recall =
`1.0`; generous fixed vs float64 double requires Jaccard >= `0.99` in each
layer.

At the time of the GATE-FIX run, the trained-model gate was ready but not run
because no trained SiLIF checkpoint was then present. The
`random_init_calibrated.pth` is deliberately random-init calibration evidence,
not a trained checkpoint, and was not mislabeled as one. See the trained
outcome above for the later checkpoint run.

### Positive-class plug-in gates

```bash
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 100 --start 0 --mode double \
  --report icons/silif/results/spike_match_report.json
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 100 --start 100 --mode double \
  --report icons/silif/results/spike_match_report.json
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 100 --start 0 --mode fixed --mutation-check \
  --report icons/silif/results/spike_match_report.json
```

For samples 0–99, compiled plug-in vs reference has precision = recall = F1 =
Jaccard = `1.0` in each layer in both double and fixed mode, plus 100/100
readout argmax. Double firing rates are `0.644586%` and `1.270094%`; the
all-silent baselines are therefore `99.355414%` and `98.729906%`. The disjoint
samples 100–199 are also exact, with firing rates `0.659063%` and `1.297406%`
and silent baselines `99.340938%` and `98.702594%`.

On samples 0–99, generous fixed vs double remains exactly `1.0` for precision,
recall, F1, and Jaccard in both layers. The old agreement was also 100%, but it
is retained only as a secondary statistic.

The dropped-reset mutant demonstrates the practical difference: its old
combined agreement is still `99.306066%`, while spike precision is `0.771959`,
recall `0.608429`, F1 `0.680508`, and Jaccard only `0.515734`. The mutation is
caught.

### Full-test generous gate and width sweep

```bash
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --sweep --samples 2264 --batch-size 64 \
  --report icons/silif/results/fixed_sweep_report.json
```

Full-test double firing rates are `0.639768%` and `1.255121%`; the all-silent
baselines are `99.360232%` and `98.744879%`. The generous format retains the
old combined agreement `99.99998136594523%`, while the meaningful per-layer
Jaccards are `0.9999978425` and `0.9999714073`. The new gate passes.

| Point | Old combined agreement | Layer 0 Jaccard | Layer 1 Jaccard |
|---|---:|---:|---:|
| state 8 | 98.310933% | 0.193231 | 0.090728 |
| state 12 | 99.325309% | 0.680461 | 0.357252 |
| state 16 | 99.836560% | 0.969725 | 0.780434 |
| state 24 | 99.999030% | 0.999895 | 0.998509 |
| state 32 | 99.999981% | 0.999998 | 0.999971 |
| params 6 | 99.542054% | 0.836160 | 0.510608 |
| params 8 | 99.777167% | 0.950027 | 0.717558 |
| params 12 | 99.974182% | 0.996866 | 0.961232 |
| params 16 | 99.998321% | 0.999807 | 0.997425 |
| params 24 | 99.999981% | 0.999998 | 0.999971 |

The old agreement metric would call several coarse formats excellent despite
poor spike overlap: state 8 scores `98.31%` agreement but only `0.090728`
Jaccard in layer 1; params 6 scores `99.54%` agreement but only `0.510608`
layer-1 Jaccard. The state and parameter sweeps remain non-decreasing under the
original agreement and argmax checks; only state 32 / params 24 is the
generous-format Jaccard gate.

### Automated fallback and knob test

```bash
ctest --test-dir build -R '^icons_gatefix_fixed_mode$' --output-on-failure
```

CTest passed in `1.73 s`. Tiny networks drive both compiled soma plug-ins and
assert that low-bit fixed differs from double and that changing every total-
and integer-bit architecture attribute changes the fixed potential trace.

### Trained-model gate readiness

```bash
python icons/silif/reference.py \
  --checkpoint /path/to/trained-silif.pth --run-json /path/to/run.json \
  --trained-gate --batch-size 64 --readout-samples 20 \
  --report icons/silif/results/reference_report.json
```

When supplied, this runs float64 zero-init accuracy on all 2,264 SHD test
samples, reads the training run's own `test_acc`, explains zero-init vs the
original class's `torch.rand` initialization, and compares the folded readout
against the original `SNN` readout on at least 20 identical hidden-spike
samples. Without `--checkpoint`, the report records `status: not_run` rather
than treating the calibrated random model as trained.

### Quantization boundary

Synaptic weights remain float64 in fixed mode. Only soma state, derived
parameters, folded bias, and the summed incoming current are quantized. The
hardware/reference contract uses zero initial state; the original training
class uses random initial hidden/readout tensors.

## Prior SiLIF outcome (agreement-era evidence retained)

The pinned `SiLIFLayer._rf_cell` equations are implemented by the independent
`libsilif_soma.so` plug-in in double and fixed-point modes. All required gates
passed. Raw machine-readable evidence is in `icons/silif/results/`.

At the time of this prior run, no trained SHD SiLIF checkpoint was available.
The two attempts then present had failed at epoch 0. The committed
`random_init_calibrated.pth` was therefore created from the original pinned
`SNN(..., neuron_type="SiLIF")` class with seed `20261024`. BatchNorm running
statistics were computed from the first 256 SHD training samples, using
zero-initialized SiLIF state between layers. Its SHA-256 is
`1444e581528e5b4e2dd45dfc3fc8e42493b8ae231ca1e08709d3e8018882aa82`.
Every Python tool accepts `--checkpoint`; the trained rerun is reported above.

The two P2 specification files named by `SPEC-PLUGIN.md` (`SPEC-P2.md` and
`SPEC-P2-FIX.md`) were not present in this worktree or its Git history.
`icons/RESULTS-P2.md` was present and was used as the repaired C-SiLIF pattern,
including its review findings.

## Build

No downloads were made. CMake used existing read-only ryml and Booksim source
caches while all generated build output stayed under this worktree's `build/`.

```bash
cmake -S . -B build \
  -DFETCHCONTENT_SOURCE_DIR_RYML=./build/_deps/ryml-src \
  -DFETCHCONTENT_SOURCE_DIR_BOOKSIM=./build/_deps/booksim-src \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DPYTHON_BUILD_ENABLED=ON -DSTANDALONE_BUILD_ENABLED=ON \
  -DPython_ROOT_DIR=/usr -DPython_EXECUTABLE=/usr/bin/python3.12 \
  -DPYTHON_EXECUTABLE=/usr/bin/python3.12 \
  -Dpybind11_DIR=./test_venv/lib/python3.12/site-packages/pybind11/share/cmake/pybind11
cmake --build build -j 8
```

The build completed with `sim`, `sanafecpp`, and `libsilif_soma.so` successful.

## Fixed-point contract

An `N`-bit signed format has one sign bit, a configurable number of integer
magnitude bits, and the remaining fractional bits. Conversion and multiply
rescaling round to nearest with ties away from zero. Every named state
operation saturates and the reference records saturation counts.

The generous format is:

| Variable class | Format | Range | Quantum |
|---|---:|---:|---:|
| `u`, `w`, synaptic current | signed Q8.23 | `[-256, 255.9999998808]` | `1.1920928955e-7` |
| `alpha`, `beta` | signed Q0.23 | `[-1, 0.9999998808]` | `1.1920928955e-7` |
| coupling `a` | signed Q0.23 | `[-1, 0.9999998808]` | `1.1920928955e-7` |
| coupling `b` | signed Q1.22 | `[-2, 1.9999997616]` | `2.3841857910e-7` |
| folded bias | signed Q4.19 | `[-16, 15.9999980927]` | `1.9073486328e-6` |

It covers the calibrated model extrema: alpha `[0.369090, 0.960601]`, beta
`[0.960853, 0.990044]`, `a` `[0.000207, 0.999833]`, `b`
`[0.002729, 1.998308]`, and folded bias `[-0.625487, 0.631566]`.

## Gates

All Python commands below were run with
`CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=` and
`HOME=/tmp/silif-home`.

### G0 — PASS: stock DVS regression

```bash
./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

Observed exactly `3.003142e-03 J` total energy and `1.893818e-02 s` simulated
time.

### G1 — PASS: BN fold and original pinned class

```bash
python icons/silif/reference.py \
  --bn-check --original-check --samples 4 \
  --save-checkpoint icons/silif/results/random_init_calibrated.pth \
  --report icons/silif/results/reference_report.json
```

- BN folded-vs-unfolded maximum absolute difference:
  `1.0302869668521453e-13` (limit `1e-9`).
- The float64 zero-init reference matched the original pinned `SiLIFLayer`
  class, independently executed in its native float32 spike path with its
  random initial tensors replaced by zeros: `1,024,000/1,024,000` hidden
  decisions (`100%`) over four samples.

### G2 — PASS: double plug-in on two disjoint cohorts

```bash
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 100 --start 0 --mode double \
  --report icons/silif/results/spike_match_report.json

python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 100 --start 100 --mode double \
  --report icons/silif/results/spike_match_report.json
```

Both samples 0–99 and samples 100–199 produced:

- hidden spikes: `25,600,000/25,600,000 = 100%`;
- readout argmax: `100/100 = 100%`.

### G3a/G3b — PASS: generous fixed correctness and quality

```bash
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 100 --start 0 --mode fixed --mutation-check \
  --report icons/silif/results/spike_match_report.json
```

- plug-in vs fixed reference hidden spikes: `25,600,000/25,600,000 = 100%`;
- plug-in vs fixed reference argmax: `100/100 = 100%`;
- fixed vs double hidden spikes: `25,600,000/25,600,000 = 100%`;
- fixed vs double argmax: `100/100 = 100%`;
- total saturation count: `0`.

On the full 2,264-sample test set, the same generous configuration reached
`99.99998136594523%` hidden-spike agreement and
`2263/2264 = 99.95583038869258%` argmax agreement vs double, with zero
saturations. This exceeds the required `99.5%` spike threshold.

### G3c — PASS: full-test width sweeps

```bash
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --sweep --samples 2264 --batch-size 64 \
  --report icons/silif/results/fixed_sweep_report.json
```

| Sweep | Hidden agreement vs double | Argmax vs double | Saturations |
|---|---:|---:|---:|
| state 8 | 98.310933% | 5.697880% | 0 |
| state 12 | 99.325309% | 34.805654% | 0 |
| state 16 | 99.836560% | 62.765018% | 0 |
| state 24 | 99.999030% | 99.381625% | 0 |
| state 32 | 99.999981% | 99.955830% | 0 |
| params 6 | 99.542054% | 44.567138% | 13,608 |
| params 8 | 99.777167% | 55.697880% | 396 |
| params 12 | 99.974182% | 86.395760% | 36 |
| params 16 | 99.998321% | 98.763251% | 0 |
| params 24 | 99.999981% | 99.955830% | 0 |

Hidden and argmax agreement are non-decreasing on both axes. Parameter
saturations are execution counts: parameters are quantized once per one of 36
batches, so the 13,608 param-6 events correspond to 378 clipped stored values.
State-8 has no clipping; its degradation is caused by its Q7.0 quantum.

### G4 — PASS: state width, parameter width, and equation mutations

```bash
python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 30 --start 2000 --mode fixed \
  --state-bits 8 --state-int-bits 7 --param-bits 24 \
  --report icons/silif/results/spike_match_report.json

python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 30 --start 2000 --mode fixed \
  --state-bits 32 --param-bits 6 \
  --report icons/silif/results/spike_match_param6_report.json
```

Both coarse runs retained `100%` plug-in-vs-fixed-reference hidden and argmax
agreement, proving the C++ arithmetic executed the selected formats. State-8
dropped to `98.479870%` hidden and `1/30 = 3.3333%` argmax agreement vs double.
Param-6 dropped to `99.574570%` hidden and `13/30 = 43.3333%` argmax agreement,
with 11,340 saturation events.

The `--mutation-check` G3 command independently removed the `u - spike` reset
term from the matching reference. The unmutated plug-in then disagreed on
`177,647/25,600,000` hidden decisions, so the equation mutant was caught.

## Export smoke test and qualifications

```bash
python icons/silif/export_snn.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --sample 0 --mode fixed --state-bits 32 --param-bits 24 \
  --arch icons/silif/results/silif_arch.yaml \
  --snn icons/silif/results/silif_snn.yaml
./build/sim icons/silif/results/silif_arch.yaml \
  icons/silif/results/silif_snn.yaml 252
```

The exported 1,164-neuron network loaded all three factories from
`libsilif_soma.so`, mapped to three cores, and completed all 252 steps.

- SHD preprocessing matches the pinned loader: 250 `linspace` bins,
  `np.digitize`, and groups of five input units into 140 features.
- A nonzero binned count is represented by one graded event. This is
  numerically exact for the affine input but understates event energy when the
  count exceeds one. Energy results are therefore inherited Loihi-cost
  placeholders, not a constituent-spike energy claim.
- Double bit-exactness depends on summing sources in ascending mapping order,
  as the sequential reference does. Reordered or parallel reductions are not
  claimed bit-exact.
- The reused graded-input registry is mutex protected, uses explicit global
  source IDs, and rejects overlapping ownership by concurrent live chips.
