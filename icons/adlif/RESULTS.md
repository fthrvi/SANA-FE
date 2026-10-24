# adLIF neuron plug-in results

## Outcome

The adLIF plug-in and its CPU reference/export/gate tools are implemented, but
the required gate sequence is **not complete and must not be described as a
pass**.  Two independent blockers were found:

1. This worktree has no populated RapidYAML or BookSim FetchContent source.
   A clean configure attempted to download RapidYAML, but this task explicitly
   prohibits downloads.  The only pre-existing build named in `_build.log` is
   under `.`, which the task explicitly prohibits touching.
   Consequently G0, G2, G3a, and the simulator half of G4 could not run.
2. The pinned class's seeded random initialization is unstable in double
   precision.  On samples 0--29, hidden-layer state reached approximately
   `8.82e34`.  The generous 32-bit fixed configuration therefore incurred
   2,736,403 state-operation saturations and reached only
   `96.23598958333334%` hidden-spike agreement with double, below G3b's
   non-negotiable `99.5%` threshold.  Per `icons/SPEC-PLUGIN.md`, testing
   stopped rather than loosening the gate.

No trained SHD adLIF checkpoint exists in the pinned tree.  The fallback model
uses the original pinned `SNN`/`adLIFLayer`/`ReadoutLayer` classes, seed 13,
two 512-neuron hidden layers, dropout 0.25, and BatchNorm statistics computed
in one calibration pass over SHD training samples 0--255 (calibration seed
14).  The resulting state hash is
`aefd8ca36d081ddd5ee92f0e98f9bbc7e92a44393c3e3bf4d035f26b61b5e89c`.
All scripts accept `--checkpoint` so the gates can be rerun once CARC provides
a trained model.

## Implementation

- `plugins/adlif_soma.cpp` implements the exact pinned step order with zero
  initialization:

  ```text
  w[t] = beta*w[t-1] + a*u[t-1] + b*s[t-1]
  u[t] = alpha*(u[t-1] - s[t-1])
       + (1-alpha)*(input[t] + folded_bias - w[t])
  s[t] = u[t] > 1
  ```

  `alpha`, `beta`, `a`, and `b` are exported after the pinned clamps.  Double
  and fixed paths use the same operation order.  Fixed mode has distinct
  signed Q formats for state, decay, coupling, gain, and folded bias; rounding
  is nearest with ties away from zero, and every named conversion/operation is
  saturation-counted.  The graded-input registry uses explicit global source
  IDs, ownership checks, and a mutex.  The input energy qualification is the
  same as C-SiLIF: a nonzero bin is one simulator event even when its grade is
  greater than one, so the inherited Loihi energy is not a count-spike energy
  estimate.
- `icons/adlif/reference.py` independently loads the pinned classes, performs
  deterministic BN calibration, folds BN in float64, provides matching fixed
  arithmetic, and checks the original `_adlif_cell` directly with zero state.
- `export_snn.py`, `spike_match.py`, and `fixed_sweep.py` are checkpoint-aware.
  The match tool supports two disjoint sample ranges and a reset-term mutation;
  the sweep independently mutates state and parameter widths and reports
  saturation counts.

`icons/SPEC-P2.md` and `icons/SPEC-P2-FIX.md`, named as prerequisites by the
task file, do not exist in this worktree or its Git history.  The committed
`icons/RESULTS-P2.md` was read and its listed review findings were applied.

## Checks run

All Python commands ran CPU-only with GPU visibility blanked and a temporary
`HOME`.  No download was authorized or performed successfully.

### Compile checks -- partial pass

Python syntax:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=/tmp/sf-adlif-home
python -m py_compile \
  icons/adlif/reference.py icons/adlif/export_snn.py \
  icons/adlif/spike_match.py icons/adlif/fixed_sweep.py
```

The standalone plug-in compiled cleanly with warnings as errors:

```bash
/usr/bin/c++ -std=c++17 -fPIC -shared -Wall -pedantic -Werror \
  -I src plugins/adlif_soma.cpp \
  -o build/plugins/libadlif_soma.so -ldl
```

The complete build could not configure:

```bash
/usr/bin/cmake -S . -B build -DSANAFE_BUILD_TESTS=ON
```

It failed while trying to clone `https://github.com/biojppm/rapidyaml.git`
because the dependency was absent and network access was unavailable.  Retrying
with network access would violate the task's `No downloads` instruction.

### G0 -- BLOCKED

Required command (not runnable because `build/sim` could not be built):

```bash
./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

The required `3.003142e-03 J` regression was therefore not re-established in
this worktree.

### G1 -- PASS

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=/tmp/sf-adlif-home
python \
  icons/adlif/reference.py --bn-check --original-check --samples 4
```

- Folded-vs-unfolded BN maximum absolute difference:
  `2.6645352591003757e-14` (limit `1e-9`).
- Original pinned `_adlif_cell` vs reference, zero initialization:
  layer 0 `0/512,000` mismatches; layer 1 `0/512,000` mismatches.
- Readout maximum absolute difference: `0.0`.
- Calibrated folded-bias range: `[-1.5190182412579636,
  1.5835181290997955]`.

The independent cell check supplies the exact same folded affine tensor to the
original pinned `_adlif_cell` and the reference.  BN algebra is verified by the
separate fold check.  This avoids treating insignificant fused-BLAS/BN rounding
as a different recurrent equation.

### G2 -- BLOCKED

The two required commands are implemented but were not runnable without the
SANA-FE Python module from this worktree:

```bash
python icons/adlif/spike_match.py \
  --start 0 --samples 100 --mode double
python icons/adlif/spike_match.py \
  --start 100 --samples 100 --mode double
```

No plug-in/reference spike or argmax claim is made.

### G3a -- BLOCKED

The fixed plug-in could not be compared with the fixed reference because the
simulator module was unavailable.  No 100% identity claim is made.

### G3b -- FAIL (30-sample diagnostic)

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=/tmp/sf-adlif-home
python icons/adlif/fixed_sweep.py \
  --samples 30 --batch-size 10 --report /tmp/adlif_fixed_sweep_30.json
```

For state 32 / params 24 (state signed Q8.23):

- fixed-vs-double hidden spikes: `96.23598958333334%` (**fail**, required
  `>=99.5%`);
- fixed-vs-double argmax: `29/30 = 96.66666666666667%`;
- double and fixed task accuracy: `3/30 = 10%` (accuracy is not meaningful for
  the documented random-init fallback);
- saturation count: `2,736,403` state operations.

An instrumented double pass on the same samples observed maxima:

| Layer | max abs membrane `u` | max abs adaptation `w` |
|---|---:|---:|
| 0 | `3.6823632312154936e34` | `8.818662194637723e34` |
| 1 | `1.075881286271613e34` | `2.7203707241123e34` |

This is structural range clipping, not insufficient fractional precision.

### G3c -- diagnostic only

Both 30-sample hidden-agreement sequences were monotone, with saturation
counts recorded at every point:

| Sweep | Hidden agreement vs double | Argmax vs double | Saturations |
|---|---:|---:|---:|
| state 8 | 87.393984% | 0.000000% | 488,677 |
| state 12 | 91.537995% | 3.333333% | 2,570,713 |
| state 16 | 94.902826% | 80.000000% | 2,737,492 |
| state 24 | 95.751654% | 93.333333% | 2,736,898 |
| state 32 | 96.235990% | 96.666667% | 2,736,403 |
| params 6 | 92.538099% | 6.666667% | 2,607,819 |
| params 8 | 94.474961% | 76.666667% | 2,752,131 |
| params 12 | 95.165156% | 90.000000% | 2,732,880 |
| params 16 | 95.540846% | 80.000000% | 2,739,382 |
| params 24 | 96.235990% | 96.666667% | 2,736,403 |

These are diagnostic numbers, not a G3c pass: the spec calls for the full test
set and the generous endpoint already fails G3b.

### G4 -- BLOCKED after G3b failure

Both bit-width mutations demonstrably change executed arithmetic in the table
above.  The plug-in also exposes the test-only `mutation_drop_reset` architecture
attribute, and `spike_match.py --mutation-drop-reset --expect-mismatch` rejects
an undetected mutation.  The equation mutation was not executed because the
simulator was unavailable and the spec requires stopping after a failed gate.

## Required rerun

Once a trained adLIF checkpoint and locally available build dependencies exist,
rerun G0 through G4 in order with `--checkpoint PATH`.  A trained checkpoint is
also expected to resolve the random initialization's unstable state range; that
must be measured rather than assumed.
