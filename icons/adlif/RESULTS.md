# adLIF neuron plug-in results

## Outcome

The full offline SANA-FE build completed and the requested simulator gates ran
on CPU. G0, both disjoint G2 sets, random-model G3a, and all G4 mutations pass.
Trained adLIF G3a, G3b, and G3c are **FAIL**: the requested seed-9 checkpoint
and the required higher-accuracy seed-15 fallback both trip the immutable
`1e6` state-magnitude guard during deterministic preflight. No fixed-point
format is selected and no trained inference is run after that refusal.

Seed 15 is the headline trained result because its training `test_acc` is
`93.6316287878788%`, versus seed 9's `85.4403409090909%`, yet it still
diverges. This shows that seed 9's low task accuracy is not the reason for the
gate failure. Seed 17 (`92.02572601010102%`) was also checked as a
corroborating diagnostic and is rejected by the same guard.

The later `icons/SPEC-GATEFIX.md` positive-class review is also implemented.
Every spike comparison now reports per-layer precision, recall, F1, Jaccard,
both firing rates, and the all-silent baseline. Exact plug-in gates require
precision = recall = 1.0; trained G3b additionally requires Jaccard `>= 0.99`
on each layer while retaining the old aggregate `>= 99.5%` threshold.

The complete machine-readable simulator evidence is in
`icons/adlif/results/spike_match_report.json`. The full per-neuron instability
report, including every offending neuron and its exported `a`/`b`, is in
`icons/adlif/results/state_magnitude_report.json`.

The committed JSON simulator runs are retained historical random-model evidence
and record Git SHA `a967b02`. AUTORANGE did not overwrite or relabel them. A
post-change one-sample fixed run reproduced exact plug-in/reference agreement
(`256,000/256,000` hidden decisions and `1/1` argmax); its temporary report was
used only as a regression check because it is not a substitute for the
100-sample historical random run or a trained run that passes preflight.

## AUTORANGE implementation and validation

`--format auto` is now the default whenever a trained checkpoint is supplied
to a fixed-mode export, plug-in/reference comparison, or fixed-width sweep.
Manual format remains the default only for the labelled seeded random model.
Auto selection performs a deterministic pass over the first 64 SHD **TRAIN**
samples (configurable upward, never below 64) and records:

- raw checkpoint and effective clamped decay/coupling/gain maxima;
- folded-bias maxima;
- summed affine input and input-plus-bias drive maxima;
- membrane `u` and adaptation `w` maxima;
- the chosen signed Q format for state, drive, decay, coupling, gain, and bias.

For each class, magnitude bits (excluding sign) are
`max(0, ceil(log2(max_abs)) + 1)`. The final `+1` is the headroom bit; the
format report states the sign bit and remaining fractional bits explicitly.
G3c preserves these integer bits exactly and varies only total state/parameter
width. Every sweep point reports detailed and per-class saturation counts.

A stable synthetic-checkpoint exercise (random model with hidden `a=0`) ran
the full 64-sample TRAIN calibration and chose state Q4.27 from maximum
`5.264772635780922`, drive Q5.26 from `15.32472444822309`, decay Q1.22,
coupling Q0.23, gain Q2.21, and bias Q2.21. This is implementation evidence,
not trained-model G3 evidence.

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

### Synthetic checkpoint clamp mutation check — PASS

The check writes one temporary checkpoint whose four disjoint neuron groups
contain out-of-range `alpha=-0.5`, `beta=1.5`, `a=3.0`, and `b=5.0`. The
unmodified reference matches the pinned original `adLIFLayer`, which performs
the clamps internally. It then removes each reference clamp independently;
every removal must change spikes.

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/reference.py \
  --clamp-check
```

Observed on two synthetic 40-step traces: baseline `0` mismatches; clamp-drop
mismatches were alpha `3,840`, beta `256`, a `512`, and b `768`. The automated
test fails if the baseline differs or any mutation produces zero mismatches.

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

## G3a random model — PASS: fixed plug-in equals fixed reference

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

Trained-model G3a is **FAIL** because every available trained adLIF checkpoint
is rejected by the instability guard before plug-in/reference comparison. The
exact requested commands and guard events are recorded below with G3b/G3c.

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

## G3b trained model — FAIL: instability guard

The non-negotiable threshold remains fixed-vs-double hidden-spike agreement
`>= 99.5%`, with per-layer Jaccard `>= 0.99`; neither threshold was
loosened. The trained command exits nonzero during checkpoint preflight, before
the generous endpoint can be evaluated. Therefore trained agreement, per-layer
precision/recall/Jaccard, readout agreement, formats, and saturation counts are
not measured. Reporting zeros for any of them would incorrectly imply that the
gate ran.

The random-init G3a diagnostic above reached only `96.1949375%` because
exploding double state is clipped by any finite fixed representation.
`fixed_sweep.py` records the unchanged threshold and observed endpoint whenever
preflight succeeds; a one-sample guard test rejected `96.412109375%`
agreement with layer Jaccards `0.8223324213` and `0.6211525254`, as expected.

## G3c trained model — FAIL: instability guard

The full-test state-bit and parameter-bit monotonicity sweep cannot start on
either seed 9 or seed 15 because both checkpoints fail preflight. Every sweep
cell is consequently not measured:

| Sweep | Widths | Per-layer Jaccard | Readout agreement | Saturations |
|---|---|---|---|---|
| state | 8, 12, 16, 24, 32 | not measured | not measured | not measured |
| parameter | 6, 8, 12, 16, 24 | not measured | not measured | not measured |

The earlier 30-sample random-init sweep is only a historical instability
diagnostic and is not a trained G3c result.

The monotonicity gate now uses each layer's Jaccard and readout argmax
agreement, not aggregate hidden agreement. A `0.001` absolute fraction
tolerance (0.1 percentage point) permits sampling noise; all four series
(state/parameter by Jaccard/argmax) must be nondecreasing within that tolerance.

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

## Trained adLIF commands and observed failures

The sibling `run.json` is required and was checked before each model load. The
requested seed-9 commands were run first, followed by the same commands on seed
15 because seed 9 was unusable. All commands were CPU-only and used
`--format auto`; no thresholds or guard bounds were changed.

```bash
checkpoint=<icons-archive>/runs/adLIF-N512-s9/checkpoints/best_model.pth

# Trained G3a: plug-in versus independently computed fixed reference.
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/spike_match.py \
  --checkpoint "$checkpoint" --mode fixed --format auto \
  --calibration-samples 64 --start 0 --samples 100 \
  --report icons/adlif/results/spike_match_trained_report.json

# Trained G3b generous endpoint and full-test G3c state/parameter sweeps.
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/fixed_sweep.py \
  --checkpoint "$checkpoint" --format auto --calibration-samples 64 \
  --batch-size 64 \
  --report icons/adlif/results/fixed_sweep_trained_report.json
```

The seed-15 rerun substituted only this checkpoint path:

```text
<icons-archive>/runs/adLIF-N512-s15/checkpoints/best_model.pth
```

Checkpoint provenance and guard events:

| Seed | Epoch | SHA-256 | `run.json` test accuracy | First guard event on test samples 0–29 |
|---:|---:|---|---:|---|
| 9 | 9 | `d6327fcf96a1047795f4d020e787d90cff567d82b3b05720aedc2914cde31c0e` | 85.4403409090909% | layer 0 neuron 0; `a=-1.0`, `b=1.1014304161071777`; max `|u|=1.5434738619008406e17`, max `|w|=7.286577919712666e17` |
| 15 | 55 | `22b2381023e7714c0da7492834719356ba90ac78bdf8f859db2e86454bd89d18` | 93.6316287878788% | layer 0 neuron 6; `a=-1.0`, `b=0.0`; max `|u|=4.0647881854371993e37`, max `|w|=9.493694541126643e37` |
| 17 (corroborating) | 81 | `2eed553f68fd7c76866676e732c2041ce6684f5277bd1c5196a5066b2552880e` | 92.02572601010102% | layer 0 neuron 0; `a=-1.0`, `b=2.0`; max `|u|=3.1051098216929725e36`, max `|w|=7.131088553276746e36` |

Each event exceeded the unchanged bound of `1e6` with finite values. G3a and
the G3b/G3c sweep commands both exited at the same deterministic preflight.
Consequently the trained zero-init full-test accuracy comparison is also not
measured: inference was correctly refused before it could be compared with the
`run.json` test accuracy. Auto-format measured maxima/chosen formats,
saturations, per-layer precision/recall/Jaccard, and readout agreement are all
not available for the same reason. The checkpoint itself, rather than fixed
precision, is the blocker.
