# adLIF neuron plug-in results

## Outcome

The full offline SANA-FE build completed and the requested simulator gates ran
on CPU. G0, both disjoint G2 sets, G3a, and all three G4 mutations pass. G3b
and G3c remain **PENDING-TRAINED**: they were not loosened or relabeled based
on the unstable seeded random initialization.

The later `icons/SPEC-GATEFIX.md` positive-class review is also implemented.
Every spike comparison now reports per-layer precision, recall, F1, Jaccard,
both firing rates, and the all-silent baseline. Exact plug-in gates require
precision = recall = 1.0; trained G3b additionally requires Jaccard `>= 0.99`
on each layer while retaining the old aggregate `>= 99.5%` threshold.

The complete machine-readable simulator evidence is in
`icons/adlif/results/spike_match_report.json`. The full per-neuron instability
report, including every offending neuron and its exported `a`/`b`, is in
`icons/adlif/results/state_magnitude_report.json`.

The JSON simulator runs record Git SHA `a967b02` because the reports were
generated from the working tree before this results/guard/metric commit. The
reported simulator arithmetic is unchanged by the Python-only gate additions;
the exact report-producing code and JSON are committed together here.

## Full offline build

The commands from `icons/BUILD-OFFLINE.md` completed without downloads:

```bash
cmake -S . -B build \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_RYML=./build/_deps/ryml-src \
  -DFETCHCONTENT_SOURCE_DIR_BOOKSIM=./build/_deps/booksim-src \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<archive>/deps/googletest-src
cmake --build build -j 8
```

The first configure selected a Python 3.14 installation without `pybind11`.
The build cache was initialized once with the existing local Python 3.12
environment at `./test_venv/bin/python`; the literal
commands above were then rerun and completed. RapidYAML, BookSim2, the
simulator, the Python module, and every plug-in (including
`libadlif_soma.so`) built successfully. No external source tree was modified.

All Python commands below used:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python
```

## G0 — PASS: stock DVS regression

Command:

```bash
./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

Observed exactly:

- total energy: `3.003142e-03 J`
- simulated time: `1.893818e-02 s`
- timesteps: `1000`

## G1 — PASS: retained and rechecked after the guard change

Command:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/reference.py \
  --bn-check --original-check --samples 4
```

Observed:

- folded-vs-unfolded BN maximum absolute difference:
  `2.6645352591003757e-14` (limit `1e-9`)
- original pinned `_adlif_cell` versus the zero-initialized reference:
  layer 0 `0/512,000` mismatches and layer 1 `0/512,000` mismatches
- readout maximum absolute difference: `0.0`

The new original-readout check also compared the float64 zero-init reference
with the pinned `ReadoutLayer._readout_cell` on 20 samples: maximum absolute
difference `0.0`, argmax `20/20`.

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/reference.py \
  --readout-check --samples 20
```

## G2 — PASS: two disjoint 100-sample sets

Commands:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/spike_match.py \
  --start 0 --samples 100 --mode double \
  --report icons/adlif/results/spike_match_report.json

env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/spike_match.py \
  --start 100 --samples 100 --mode double \
  --report icons/adlif/results/spike_match_report.json
```

Observed:

| Samples | Layer 0 | Layer 1 | Combined hidden | Argmax | Time |
|---|---:|---:|---:|---:|---:|
| 0–99 | 12,800,000/12,800,000 | 12,800,000/12,800,000 | 25,600,000/25,600,000 (100%) | 100/100 (100%) | 261.123467 s |
| 100–199 | 12,800,000/12,800,000 | 12,800,000/12,800,000 | 25,600,000/25,600,000 (100%) | 100/100 (100%) | 270.218127 s |

Positive-class metrics (reference firing rate and silent baseline shown as
percentages; precision/recall/F1/Jaccard are fractions):

| Samples | Layer | Precision | Recall | F1 | Jaccard | Firing | Silent baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–99 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 11.797109% | 88.202891% |
| 0–99 | 1 | 1.0 | 1.0 | 1.0 | 1.0 | 10.354117% | 89.645883% |
| 100–199 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 11.658930% | 88.341070% |
| 100–199 | 1 | 1.0 | 1.0 | 1.0 | 1.0 | 10.345086% | 89.654914% |

## G3a — PASS: fixed plug-in equals fixed reference

Command:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/spike_match.py \
  --start 0 --samples 100 --mode fixed \
  --state-bits 32 --param-bits 24 \
  --report icons/adlif/results/spike_match_report.json
```

Observed on samples 0–99:

- plug-in versus fixed reference hidden spikes:
  `25,600,000/25,600,000 = 100%`
- plug-in versus fixed reference argmax: `100/100 = 100%`
- fixed versus double hidden spikes:
  `24,625,904/25,600,000 = 96.1949375%`
- fixed versus double argmax: `93/100 = 93%`
- total state/parameter saturation count: `9,151,278`
- total time: `231.947906 s`

Plug-in versus fixed reference, per layer:

| Layer | Precision | Recall | F1 | Jaccard | Firing | Silent baseline |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.0 | 1.0 | 1.0 | 1.0 | 11.801656% | 88.198344% |
| 1 | 1.0 | 1.0 | 1.0 | 1.0 | 10.353852% | 89.646148% |

Fixed versus double, per layer (new positive-class diagnostic):

| Layer | Precision | Recall | F1 | Jaccard | Double firing | Fixed firing | Silent baseline |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.878811 | 0.879149 | 0.878980 | 0.784090 | 11.797109% | 11.801656% | 88.202891% |
| 1 | 0.770427 | 0.770407 | 0.770417 | 0.626567 | 10.354117% | 10.353852% | 89.645883% |

The first two figures establish G3a. The latter figures do not meet G3b and
are not treated as evidence against the format: this seeded, untrained network
is dynamically unstable.

## Seeded random-init instability — finding

Command:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/reference.py \
  --state-diagnostics --start 0 --samples 30 \
  --report icons/adlif/results/state_magnitude_report.json
```

The check uses explicit ascending source accumulation and an absolute state
diagnostic bound of `1e6`. On samples 0–29, 232 layer-0 neurons and 176 layer-1
neurons crossed the bound. This is broad dynamical instability, not a single
outlier or insufficient fixed fractional precision.

The largest offenders (zero-based layer-local neuron IDs) are:

| Layer | Neuron | clamped `a` | clamped `b` | max `|u|` | max `|w|` |
|---:|---:|---:|---:|---:|---:|
| 0 | 241 | `-0.9932732582092285` | `1.057433843612671` | `3.6807332653263318e34` | `8.818662194637723e34` |
| 0 | 499 | `-0.9646487236022949` | `0.6037043333053589` | `3.6823632312154936e34` | `8.569047573584657e34` |
| 0 | 71 | `-0.948391318321228` | `1.645133137702942` | `3.2160729646863457e34` | `7.355648412360305e34` |
| 1 | 218 | `-0.9781626462936401` | `0.41530144214630127` | `1.105897863696524e34` | `2.7962677766093763e34` |
| 1 | 446 | `-0.909142017364502` | `1.7417832612991333` | `4.593279541022473e32` | `1.0416222460885681e33` |
| 1 | 234 | `-0.9816337823867798` | `1.0029876232147217` | `2.7294055180776246e32` | `7.10536392211588e32` |

The complete sets of 232 and 176 neuron IDs and their `a`/`b` values are in
`state_magnitude_report.json`. The pinned class initializes `a` in `[-1, 1]`
and `b` in `[0, 2]`; the table reports the exact clamped values exported to
the plug-in.

## Unstable-checkpoint refusal

`AdLIFReference` now refuses an unstable checkpoint before a gate can silently
pass or fail for the wrong reason:

- every supplied checkpoint gets a deterministic preflight on SHD test
  samples 0–29 with the immutable `1e6` absolute `u`/`w` bound;
- every subsequent checkpoint-backed double forward rechecks both state
  variables at every timestep, so instability outside the preflight range is
  also rejected;
- the exception identifies layer, state, timestep, batch row, neuron, value,
  `a`, `b`, and bound;
- random-init fallback diagnostics remain available, but the fallback is not
  mislabeled as a checkpoint and therefore does not block G2/G3a/G4 format
  implementation checks.

The guard was exercised against a checkpoint made from the reproduced
unstable seeded state and rejected it at layer 0 neuron 2 (`a =
-0.6411526203155518`, `b = 1.7857965230941772`, max `|u| =
1.4522276354925595e19`, max `|w| = 4.160238583953242e19`). A deliberately
stabilized checkpoint with both hidden-layer `a` tensors set to zero passed
the same preflight (layer maxima `5.612993593949524` and
`1.9771764278411865`).

## G3b — PENDING-TRAINED

The non-negotiable threshold remains fixed-vs-double hidden-spike agreement
`>= 99.5%`. It was not loosened. The random-init G3a diagnostic above reached
only `96.1949375%` because exploding double state is clipped by any finite
fixed representation. `fixed_sweep.py` now records the threshold and observed
endpoint in its JSON and exits nonzero when the generous endpoint is below
`99.5%` or either layer's Jaccard is below `0.99`; a one-sample guard test
rejected `96.412109375%` agreement with layer Jaccards `0.8223324213` and
`0.6211525254`, as expected.

## G3c — PENDING-TRAINED

The full-test state-bit and parameter-bit monotonicity sweep remains pending
the same trained checkpoint. The earlier 30-sample random-init sweep is only a
historical instability diagnostic and is not a G3c result.

## G4 — PASS: both width knobs and one equation term are caught

Commands:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/spike_match.py \
  --start 2000 --samples 30 --mode fixed \
  --state-bits 8 --state-int-bits 7 --param-bits 24 \
  --report icons/adlif/results/spike_match_report.json

env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/spike_match.py \
  --start 2000 --samples 30 --mode fixed \
  --state-bits 32 --param-bits 6 \
  --report icons/adlif/results/spike_match_report.json

env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/spike_match.py \
  --start 0 --samples 30 --mode double \
  --mutation-drop-reset --expect-mismatch \
  --report icons/adlif/results/spike_match_report.json
```

Observed:

| Mutation | Plug-in/reference | Hidden agreement vs double/reference | Argmax | Saturations |
|---|---:|---:|---:|---:|
| state 8 / params 24 | 7,680,000/7,680,000 (100%) | 87.10787760416666% vs double | 0/30 vs double | 429,677 |
| state 32 / params 6 | 7,680,000/7,680,000 (100%) | 92.34350260416667% vs double | 2/30 vs double | 2,612,283 |
| drop reset | intentionally mismatched | 6,527,777/7,680,000 = 84.99709635416667% vs reference | 9/30 vs reference | n/a |

Positive-class mutation evidence:

| Mutation | Layer | Precision | Recall | F1 | Jaccard | Reference firing | Mutated firing | Silent baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| state 8 / params 24 | 0 | 0.109422 | 0.048587 | 0.067293 | 0.034818 | 11.356432% | 5.042578% | 88.643568% |
| state 8 / params 24 | 1 | 0.422294 | 0.003919 | 0.007765 | 0.003898 | 10.473672% | 0.097188% | 89.526328% |
| state 32 / params 6 | 0 | 0.714728 | 0.652085 | 0.681971 | 0.517418 | 11.356432% | 10.361094% | 88.643568% |
| state 32 / params 6 | 1 | 0.617673 | 0.518075 | 0.563507 | 0.392280 | 10.473672% | 8.784818% | 89.526328% |
| drop reset | 0 | 0.485353 | 0.999941 | 0.653506 | 0.485339 | 11.873724% | 24.462656% | 88.126276% |
| drop reset | 1 | 0.364159 | 0.916205 | 0.521171 | 0.352421 | 10.344557% | 26.026380% | 89.655443% |

Both bit-width knobs materially changed executed fixed arithmetic while the
plug-in still matched its independently computed fixed reference exactly. The
equation mutation was strongly detected and `--expect-mismatch` exited zero.

## Anti-fallback automated test — PASS

`icons/adlif/test_fixed_controls.py` runs the real plug-in and simulator on one
SHD sample. It fails if default fixed spikes equal double spikes, or if changing
any of `state_bits`, `param_bits`, `state_int_bits`, `decay_int_bits`,
`coupling_int_bits`, `gain_int_bits`, or `bias_int_bits` leaves fixed plug-in
spikes unchanged.

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  /usr/bin/python3 -m pytest -q icons/adlif/test_fixed_controls.py
```

Observed: `1 passed in 32.47s` (under the two-minute limit).

## Fixed-mode and initialization qualifications

- Synaptic weights remain float64 in fixed mode. The soma state, decay and
  coupling parameters, gain, folded bias, and summed synaptic input are the
  quantities quantized by the fixed implementation.
- Hardware/reference inference is deterministically zero-initialized. The
  original pinned hidden layers and readout initialize state with
  `torch.rand`; comparisons with the original classes explicitly force those
  state tensors to zero. Any training-run `test_acc` using random state is not
  the same inference contract and is reported separately.

## Exact CARC checkpoint rerun for G3b/G3c

When CARC provides the trained checkpoint, this one line runs the unchanged
generous-format G3b endpoint and both full-test G3c sweeps (and first performs
the checkpoint stability preflight). It also reads the sibling `run.json`,
reports full-test float64 zero-init accuracy beside its `test_acc`, explains
their percentage-point delta through the initialization contracts above, and
checks the pinned original readout on 20 samples:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= python icons/adlif/fixed_sweep.py --checkpoint <icons-archive>/runs/adLIF-N512-s9/checkpoints/best_model.pth --batch-size 64 --report icons/adlif/results/fixed_sweep_trained_report.json
```

Do not mark G3b or G3c complete unless that command passes the existing
`>=99.5%` G3b threshold and the existing monotonicity assertions.
