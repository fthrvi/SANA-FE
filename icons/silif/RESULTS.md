# SiLIF neuron plug-in results

## AUTORANGE outcome (2026-10-24)

`--format auto` is now the default. It measures checkpoint parameters and a
sequential float64 pass over the first 64 SHD **training** samples, applies
`ceil(log2(max_abs)) + 1` magnitude headroom bit plus a sign bit, and gives
state, decay, gain, folded bias, and summed-input/drive their own formats.
`a` and `b` share the measured gain-class allocation. Synaptic weights remain
float64. `--format manual` retains explicit integer-bit control.

### Trained status: PENDING-TRAINED

There is still no trained SiLIF checkpoint under
`<icons-archive>/runs/`. The two matching run directories,
`SiLIF-N512-s9` and `SiLIF-N512-s15`, both failed at epoch 0 on 2026-10-24
because the CARC jobs attempted to open
`//Local/datasets/SHD//shd_train.h5`; each `run.json` has `checkpoint: null`.
Consequently trained G3a/G3b/G3c are honestly **PENDING-TRAINED**. The results
below use the committed calibrated random-init checkpoint and are labeled as
such; they are not evidence about a trained model.

When a matching checkpoint arrives, these are the exact trained commands (the
glob deliberately matches the real `SiLIF-N512-s9*` directory naming):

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

For a trained checkpoint, each JSON report records the selected checkpoint,
its sibling `run.json`, `best_valid_epoch`, and `epochs_done`; the current
failed runs have no best epoch to report.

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

The trained-model gate is ready but **not run** for SiLIF because no trained
SiLIF checkpoint is present. The only current SiLIF `run.json` files describe
the two epoch-0 failures documented above. The committed
`random_init_calibrated.pth` is deliberately random-init calibration evidence,
not a trained checkpoint, and is not mislabeled as one.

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
The archive still has none; the two newer attempts failed at epoch 0 as
documented in the AUTORANGE section. The committed
`random_init_calibrated.pth` was therefore created from the original pinned
`SNN(..., neuron_type="SiLIF")` class with seed `20261024`. BatchNorm running
statistics were computed from the first 256 SHD training samples, using
zero-initialized SiLIF state between layers. Its SHA-256 is
`1444e581528e5b4e2dd45dfc3fc8e42493b8ae231ca1e08709d3e8018882aa82`.
Every Python tool accepts `--checkpoint` so the same gates can be rerun on a
trained checkpoint later.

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
