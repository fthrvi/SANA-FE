# LIF neuron-type plug-in results

## Outcome

The final chosen `lr=0.01`, dropout `0.25` checkpoint passes trained G3a and
G3b, but **G3c FAILS** its unchanged state-width monotonicity gate: legacy
hidden agreement falls from `97.94093359375%` at 11 state bits to
`97.30561328125%` at 12 bits. The parameter-width sweep is monotone, readout
agreement is non-decreasing on both axes, all three mutations are caught, the
generous endpoint passes its per-layer Jaccard gate, and every saturation count
is zero. No threshold was changed. The checkpoint is the epoch-57 best save
from `LIF-N512-s9-lr0.01-d0.25`; its SHA-256 is
`c66ad306071c792c7c28281a6ce9a8c38c8150fbf5a0125f9846ce20f25ac463`.

The trained full-test accuracy/readout gate also passes. Float64 zero-init
accuracy is `2026/2264 = 0.8948763250883393`, versus the completed run's
random-init `test_acc = 0.8923216540404041`. The earlier epoch-10 dropout-0.1
checkpoint result remains below, explicitly labelled superseded/partial.
Inference and hardware state use the required zero initialization.

The retained random model is the original pinned `LIFLayer` initialized with
seed `1729`, with BatchNorm statistics computed from the first 256 SHD training
samples in four batches of 64. BatchNorm running statistics are reset and
accumulated cumulatively; the calibration forward pass uses the original class
in training mode and seed `1730`.

All Python commands ran with GPU visibility blanked and a temporary `HOME`.
No downloads were made. Raw reports are in:

- `icons/lif/results/reference_report.json`
- `icons/lif/results/spike_match_report.json`
- `icons/lif/results/direct_soma_report.json`
- `icons/lif/results/trained_reference_report.json`
- `icons/lif/results/trained_spike_match_report.json`

The earlier random-model reports record their original pre-commit SHA. The
final trained reports record tested commit `616ffda`; the JSON retains the
superseded dropout-0.1 fixed run under its distinct format-keyed run name.

## Build and smoke checks

The repository's offline dependency note was used read-only; all build output
stayed in this worktree:

```bash
cmake -S . -B build \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_RYML=./build/_deps/ryml-src \
  -DFETCHCONTENT_SOURCE_DIR_BOOKSIM=./build/_deps/booksim-src \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<archive>/deps/googletest-src \
  -DENABLE_TESTING=ON
cmake --build build -j 8
```

The standalone simulator and `liblif_soma.so` built with `-Wall -pedantic
-Werror`. The Python extension was also built offline for the integration
gates, using the installed PyTorch copy of the pybind11 headers through a
temporary CMake package shim. `python -m py_compile` passed for all Python
tools. The compiled fixed-mode regression and the new autorange/sweep invariant
regression are registered with CTest:

```bash
ctest --test-dir build -R 'lif_(gatefix_fixed_mode|autorange)' --output-on-failure
```

Both pass in `1.77 s` total. The fixed-mode test observes these spike-trace
differences: low-bit fixed versus
double `74`; `state_bits` `74`; `param_bits` `72`; `state_int_bits` `42`;
`alpha_int_bits` `6`; `bias_int_bits` `5`. It therefore fails if fixed mode
falls back to double or if any width/integer-bits knob is ignored.

The final full `ctest --test-dir build --output-on-failure` run passed all
`152/152` tests in `2.30 s`.

An exported fixed network parsed, mapped, and ran for 252 steps:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/lif/export_snn.py \
  --sample 0 --mode fixed --state-bits 32 --param-bits 24 \
  --arch icons/lif/results/lif_arch.yaml \
  --snn icons/lif/results/lif_snn.yaml
./build/sim icons/lif/results/lif_arch.yaml \
  icons/lif/results/lif_snn.yaml 252
```

SANA-FE loaded all three factories, mapped 1,164 neurons to three cores, and
finished all 252 steps. Generated YAML files are intentionally not committed.

## Final trained checkpoint autorange and G3 — G3a/G3b PASS, G3c FAIL

The selected completed run was used read-only:

```text
<icons-archive>/runs/LIF-N512-s9-lr0.01-d0.25/checkpoints/best_model.pth
```

Its `run.json` reports status `ok`, best validation epoch `57`, 100 completed
epochs, and a checkpoint SHA-256 matching the independently measured value in
the Outcome section.

Auto selection measures checkpoint parameters and runs samples 0--63 of SHD
TRAIN in four CPU/float64 batches of 16. It assigns
`ceil(log2(max_abs)) + 1` magnitude bits for headroom plus one sign bit. LIF
has no gain parameter. State, source-ordered summed input, and bias-added drive
share a format, so their largest maximum selects the shared integer width.

| Class | Measured maximum absolute value | Integer magnitude bits | 32/24-bit chosen format |
|---|---:|---:|---:|
| state | `79.43069442692078` | 10 (shared) | signed Q10.21 |
| decay parameter (`alpha`) | `0.9607894391523232` | 1 | signed Q1.22 |
| gain parameter | N/A for LIF | N/A | N/A |
| folded bias | `5.48318287530655` | 4 | signed Q4.19 |
| summed input | `255.9796286167433` | 10 (shared) | signed Q10.21 |
| drive (summed input + bias) | `256.6228245764345` | 10 (shared) | signed Q10.21 |

The final trained G3a/G3b command was:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  HOME=/tmp/sf-lif-trained-home OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/lif/spike_match.py \
  --checkpoint <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.25/checkpoints/best_model.pth \
  --format auto --start 0 --samples 100 --batch-size 20 --mode fixed \
  --report icons/lif/results/trained_spike_match_report.json
```

G3a plug-in versus matching fixed reference is exact over
`25,600,000/25,600,000` decisions and `100/100` readout argmaxes. G3b
fixed-versus-double has `25,599,883/25,600,000 = 99.99954296875%` legacy
agreement and `100/100` readout argmaxes.

| Comparison | Layer | Precision | Recall | Jaccard |
|---|---:|---:|---:|---:|
| plug-in vs fixed reference | 0 | `1.0` | `1.0` | `1.0` |
| plug-in vs fixed reference | 1 | `1.0` | `1.0` | `1.0` |
| fixed vs double | 0 | `0.9999299422802231` | `0.9999299422802231` | `0.9998598943759267` |
| fixed vs double | 1 | `0.9997670017673769` | `0.9997726833592853` | `0.9995397910310385` |

All G3a/G3b saturation counts are zero: state `0`, decay `0`, gain `0`
(N/A), bias `0`, summed input `0`, and drive `0`.

The final trained G3c command was:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  HOME=/tmp/sf-lif-trained-home OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/lif/spike_match.py \
  --checkpoint <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.25/checkpoints/best_model.pth \
  --format auto --sweep --start 0 --samples 100 --batch-size 20 \
  --report icons/lif/results/trained_spike_match_report.json
```

The state/decay/bias integer allocations remain `10/1/4`; only total width
changes. Eleven bits is the smallest legal state width (ten magnitude bits plus
sign). The unchanged legacy-agreement monotonicity gate fails at state
11-to-12 bits. Parameter agreement is monotone; readout agreement is monotone
on both axes. State-width, parameter-width, and dropped-reset mutations are all
caught, and the generous endpoint passes both per-layer `Jaccard >= 0.99`
checks. Saturations are `0/0/0/0/0/0` (state/decay/gain/bias/input/drive) at
every point.

| Point | Legacy agreement | Combined P/R/J | Argmax | Saturations |
|---|---:|---:|---:|---:|
| state 11 | `97.94093359375%` | `.389324/.382828/.239195` | `27%` | `0/0/0/0/0/0` |
| state 12 | `97.30561328125%` | `.307642/.474492/.229461` | `27%` | `0/0/0/0/0/0` |
| state 16 | `98.7312890625%` | `.627856/.613164/.449720` | `98%` | `0/0/0/0/0/0` |
| state 24 | `99.9600234375%` | `.988243/.988115/.976634` | `100%` | `0/0/0/0/0/0` |
| state 32 | `99.99954296875%` | `.999864/.999866/.999730` | `100%` | `0/0/0/0/0/0` |
| params 6 | `97.95826953125%` | `.408757/.464579/.277861` | `67%` | `0/0/0/0/0/0` |
| params 8 | `98.320421875%` | `.503167/.536772/.350828` | `95%` | `0/0/0/0/0/0` |
| params 12 | `99.574671875%` | `.873465/.875273/.776780` | `100%` | `0/0/0/0/0/0` |
| params 16 | `99.934328125%` | `.980604/.980559/.961903` | `100%` | `0/0/0/0/0/0` |
| params 24 | `99.99954296875%` | `.999864/.999866/.999730` | `100%` | `0/0/0/0/0/0` |

The raw report includes per-layer metrics and operation-level saturation
counters at every point in addition to the summarized class counters above.

## Superseded/partial trained checkpoint: epoch 10, dropout 0.1 — PASS

This earlier checkpoint was the newest available while its training run was
still in progress. Its completed G3 results are retained for provenance, but
it was not the chosen grid winner and had no `run.json` for the full-test
accuracy comparison.

It was used read-only at:

```text
<icons-archive>/runs/LIF-N512-s9-lr0.01-d0.1/checkpoints/best_model.pth
```

The corresponding `train.log` records the save at epoch 10 with validation
accuracy `0.858822601010101`; epochs 11–13 did not replace it. The checkpoint
mtime is `2026-10-24 16:07:38.707098938 -0600`; its tested SHA-256 was
`0ce41b26fa61ef4ee1f82bd37548183fae394d2034da01fa99ad01bf0242c78b`.

`--format auto` is the default whenever `--checkpoint` is supplied. This
no-explicit-format command verified that default and wrote the complete range
selection report:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  HOME=/tmp/sf-lif-home \
  python icons/lif/reference.py \
  --checkpoint <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.1/checkpoints/best_model.pth \
  --report icons/lif/results/trained_reference_report.json
```

Auto selection measures checkpoint parameters and runs samples 0–63 of SHD
TRAIN in four CPU/float64 batches of 16. For each class it uses
`ceil(log2(max_abs)) + 1` magnitude bits for headroom, plus a sign bit. LIF has
no gain parameter, so that class is explicitly `not applicable`. State,
source-ordered summed input, and bias-added drive share the plugin's state
format; the largest of their three maxima therefore selects its integer width.

| Class | Measured maximum absolute value | Integer magnitude bits | 32/24-bit chosen format |
|---|---:|---:|---:|
| state | `64.89320382412868` | 9 (shared) | signed Q9.22 |
| decay parameter (`alpha`) | `0.9607894391523232` | 1 | signed Q1.22 |
| gain parameter | N/A for LIF | N/A | N/A |
| folded bias | `4.411650390703758` | 4 | signed Q4.19 |
| summed input | `209.71625009802034` | 9 (shared) | signed Q9.22 |
| drive (summed input + bias) | `210.33484665484835` | 9 (shared) | signed Q9.22 |

The trained G3a/G3b command was:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  HOME=/tmp/sf-lif-home \
  python icons/lif/spike_match.py \
  --checkpoint <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.1/checkpoints/best_model.pth \
  --format auto --start 0 --samples 100 --batch-size 20 --mode fixed \
  --report icons/lif/results/trained_spike_match_report.json
```

- G3a plug-in versus matching fixed reference: exact per-layer precision and
  recall `1.0`, `25,600,000/25,600,000` decisions, and `100/100` argmaxes.
- G3b fixed versus double: `25,599,982/25,600,000 = 99.9999296875%` legacy
  agreement and `100/100` argmaxes. Layer-0 Jaccard is
  `0.999931079162474`; layer-1 Jaccard is `0.9999177462471726`, both above
  the required `0.99` positive-class gate.
- Saturations by class are state `0`, decay `0`, gain `0` (N/A), bias `0`,
  summed input `0`, and drive `0`.

The trained G3c command was:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  HOME=/tmp/sf-lif-home \
  python icons/lif/spike_match.py \
  --checkpoint <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.1/checkpoints/best_model.pth \
  --format auto --sweep --start 0 --samples 100 --batch-size 20 \
  --report icons/lif/results/trained_spike_match_report.json
```

The state/decay/bias integer allocations stay fixed at `9/1/4`; only total
width changes. Ten bits is the smallest legal state width with nine magnitude
bits plus sign. Agreement and argmax are non-decreasing on both axes, the
state-width, parameter-width, and dropped-reset mutations are all caught, and
the generous endpoint passes the per-layer Jaccard gate. Positive-class
Jaccard is reported at every point; as expected for a finite spike trace, it is
not itself monotone at state 10→12 even though the established G3c legacy
agreement metric is monotone.

| Point | Legacy agreement | Combined Jaccard | Argmax | Saturations state/decay/gain/bias/input/drive |
|---|---:|---:|---:|---:|
| state 10 | `98.95294921875%` | `0.2363412070` | `31%` | `0/0/0/0/0/0` |
| state 12 | `99.0228046875%` | `0.2240584619` | `35%` | `0/0/0/0/0/0` |
| state 16 | `99.42925%` | `0.5329766220` | `99%` | `0/0/0/0/0/0` |
| state 24 | `99.989984375%` | `0.9894754557` | `100%` | `0/0/0/0/0/0` |
| state 32 | `99.9999296875%` | `0.9999257285` | `100%` | `0/0/0/0/0/0` |
| params 6 | `98.74339453125%` | `0.2366209148` | `56%` | `0/0/0/0/0/0` |
| params 8 | `98.98547265625%` | `0.3196656468` | `92%` | `0/0/0/0/0/0` |
| params 12 | `99.7790546875%` | `0.7912240423` | `98%` | `0/0/0/0/0/0` |
| params 16 | `99.972625%` | `0.9714917990` | `100%` | `0/0/0/0/0/0` |
| params 24 | `99.9999296875%` | `0.9999257285` | `100%` | `0/0/0/0/0/0` |

The raw report includes operation-level counters in addition to the required
per-class counts. The compiled soma also exposes the same six per-class trace
counters; the existing aggregate parameter/dynamic counters remain available.

## G0 — PASS: stock DVS regression

```bash
./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

Observed exactly:

- total energy: `3.003142e-03 J`
- simulated time: `1.893818e-02 s`

## Random-model G1 — PASS: BN fold and original pinned class

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/lif/reference.py \
  --bn-check --original-check --samples 4 \
  --report icons/lif/results/reference_report.json
```

- BN folded-vs-unfolded maximum absolute difference:
  `1.2789769243681803e-13` (limit `1e-9`).
- Independent comparison with the original pinned `LIFLayer._lif_cell`, with
  only its `torch.rand` initialization replaced by zeros:
  `1,024,000/1,024,000 = 100%` hidden spikes.
- Positive-class metrics are exact in both layers: precision = recall = F1 =
  Jaccard = `1.0`. Layer 0 fires at `0.85078125%`, versus a `99.14921875%`
  all-silent baseline; layer 1 fires at `0.2771484375%`, versus a
  `99.7228515625%` all-silent baseline.
- Calibrated hidden parameter extrema: alpha
  `[0.8190471529960632, 0.960534930229187]`; folded bias
  `[-0.6289866757001309, 0.6403976791015101]`.

All scripts accept `--checkpoint`; a supplied checkpoint is loaded strictly
into the same pinned `SNN(..., neuron_type="LIF")` class and skips random-model
BN calibration.

## Random-model G2 — PASS: double plug-in versus reference

```bash
python icons/lif/spike_match.py \
  --start 0 --samples 100 --mode double \
  --report icons/lif/results/spike_match_report.json

python icons/lif/spike_match.py \
  --start 100 --samples 100 --mode double \
  --report icons/lif/results/spike_match_report.json
```

Both disjoint sets produced `25,600,000/25,600,000 = 100%` legacy agreement
and `100/100` readout argmax identity. The positive-class gate is exact per
layer, rather than relying on agreement:

| Samples | Layer | Precision | Recall | F1 | Jaccard | Silent baseline | Reference/plugin firing rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–99 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 99.3591016% | 0.6408984% / 0.6408984% |
| 0–99 | 1 | 1.0 | 1.0 | 1.0 | 1.0 | 99.8083047% | 0.1916953% / 0.1916953% |
| 100–199 | 0 | 1.0 | 1.0 | 1.0 | 1.0 | 99.3553281% | 0.6446719% / 0.6446719% |
| 100–199 | 1 | 1.0 | 1.0 | 1.0 | 1.0 | 99.8109688% | 0.1890313% / 0.1890313% |

## Random-model G3a/G3b — PASS: fixed correctness and double quality

```bash
python icons/lif/spike_match.py \
  --start 0 --samples 100 --mode fixed \
  --state-bits 32 --param-bits 24 \
  --report icons/lif/results/spike_match_report.json
```

- plug-in versus fixed reference hidden spikes:
  `25,600,000/25,600,000 = 100%`
- plug-in versus fixed reference, each layer: precision = recall = F1 =
  Jaccard = `1.0` (the exact positive-class gate)
- plug-in versus fixed reference argmax: `100/100 = 100%`
- **old gate, retained:** fixed versus double legacy agreement
  `25,600,000/25,600,000 = 100%` (old requirement `>=99.5%`)
- **new gate:** fixed versus double Jaccard is `1.0` in both layers
  (required `>=0.99` per layer); precision, recall, and F1 are also `1.0`
- fixed/double firing rates are `0.6408984% / 0.6408984%` in layer 0 and
  `0.1916953% / 0.1916953%` in layer 1; the corresponding all-silent
  baselines are `99.3591016%` and `99.8083047%`
- fixed versus double argmax: `100/100 = 100%`
- total reference saturation count: `0`
- elapsed time: `102.624431 s`

The generous formats are:

| Class | Format | Range | Quantum |
|---|---:|---:|---:|
| state/current | signed Q4.27 | `[-16, 15.9999999925]` | `7.4505805969e-9` |
| alpha | signed Q0.23 | `[-1, 0.9999998808]` | `1.1920928955e-7` |
| folded bias | signed Q2.21 | `[-4, 3.9999995232]` | `4.7683715820e-7` |

Synaptic weights remain float64 even in `fixed` mode. Only state, alpha,
folded bias, and the source-ordered summed input are quantized. Every named
conversion, reset, drive, multiplication, and accumulation saturates; the
plug-in exposes per-neuron parameter and dynamic saturation traces.

## Random-model G3c — PASS: state and parameter sweeps

```bash
python icons/lif/spike_match.py \
  --sweep --samples 100 --batch-size 20 \
  --report icons/lif/results/spike_match_report.json
```

Both hidden-spike and argmax agreement are non-decreasing on both axes. The
old agreement numbers are retained and labelled below; the new columns are
`precision/recall/F1/Jaccard` on spikes, per layer.

| Sweep point | Legacy agreement (old gate) | L0 P/R/F1/J | L1 P/R/F1/J | Fixed firing rate L0/L1 | Argmax | Sat. |
|---|---:|---:|---:|---:|---:|---:|
| state 8 | 99.457086% | .3819/.3560/.3685/.2259 | .1701/.1508/.1599/.0869 | .5974%/.1700% | 37% | 0 |
| state 12 | 99.883879% | .9251/.9185/.9218/.8549 | .6578/.6452/.6515/.4831 | .6364%/.1880% | 72% | 0 |
| state 16 | 99.984547% | .9950/.9946/.9948/.9897 | .9368/.9365/.9366/.8808 | .6406%/.1916% | 85% | 0 |
| state 24 | 99.999953% | 1.0000/1.0000/1.0000/.99995 | .9998/.9999/.9998/.9997 | .6409%/.1917% | 100% | 0 |
| state 32 | 100% | 1/1/1/1 | 1/1/1/1 | .6409%/.1917% | 100% | 0 |
| params 6 | 99.554684% | .5323/.5373/.5348/.3650 | .2455/.2511/.2483/.1417 | .6470%/.1961% | 51% | 0 |
| params 8 | 99.780449% | .8128/.8148/.8138/.6860 | .4781/.4787/.4784/.3144 | .6425%/.1920% | 63% | 0 |
| params 12 | 99.964020% | .9852/.9852/.9852/.9708 | .8615/.8625/.8620/.7575 | .6409%/.1919% | 78% | 0 |
| params 16 | 99.997539% | .9993/.9993/.9993/.9986 | .9893/.9898/.9895/.9793 | .6409%/.1918% | 99% | 0 |
| params 24 | 100% | 1/1/1/1 | 1/1/1/1 | .6409%/.1917% | 100% | 0 |

The double reference firing rates are `0.6408984%` and `0.1916953%`; its
all-silent baselines are `99.3591016%` and `99.8083047%`. These make clear why
the low-width configurations look deceptively strong under legacy agreement.

Zero saturation is expected: these sweeps reduce fractional precision while
the Q-format ranges still cover the calibrated model.

## Random-model G4 — PASS: state, parameter, and equation mutations

```bash
python icons/lif/spike_match.py \
  --start 0 --samples 30 --mode fixed \
  --state-bits 8 --state-int-bits 4 --param-bits 24 \
  --expect-quality-drop \
  --report icons/lif/results/spike_match_report.json

python icons/lif/spike_match.py \
  --start 0 --samples 30 --mode fixed \
  --state-bits 32 --param-bits 6 --bias-int-bits 2 \
  --expect-quality-drop \
  --report icons/lif/results/spike_match_report.json

python icons/lif/spike_match.py \
  --start 0 --samples 30 --mode double --drop-reset \
  --report icons/lif/results/spike_match_report.json
```

| Mutation | Plug-in vs matching reference | Legacy agreement vs double | L0 P/R/F1/J | L1 P/R/F1/J | Argmax |
|---|---:|---:|---:|---:|---:|
| state 8 / params 24 | exact P=R=F1=J=1 | 99.467214% | .3813/.3570/.3688/.2261 | .1707/.1508/.1601/.0870 | 12/30 |
| state 32 / params 6 | exact P=R=F1=J=1 | 99.562539% | .5319/.5368/.5343/.3646 | .2466/.2541/.2503/.1431 | 16/30 |
| drop reset | deliberately mismatches | 91.732148% | .1352/1/.2381/.1352 | .0140/.9372/.0277/.0140 | 4/30 |

The 100-sample sweep independently catches all three mutations. Its dropped
reset comparison is `91.549855%` legacy agreement but only `0.046288` combined
Jaccard. The direct ABI test also drives the compiled soma at both low widths
and observes 28,742 layer-0 spike changes from the live `drop_reset` attribute
on four samples; that direct comparison has `94.3863%` legacy agreement but
only `0.131609` Jaccard.

The supplemental compiled-soma ABI report is reproducible with:

```bash
g++ -std=c++17 -fPIC -shared -Wall -Wextra -pedantic -Werror \
  -I src icons/lif/soma_bridge.cpp \
  -o build/plugins/liblif_soma_bridge.so -ldl
python \
  icons/lif/direct_soma_gate.py --samples 100 --batch-size 10 \
  --report icons/lif/results/direct_soma_report.json
```

## Final trained full-test accuracy gate — PASS

The completed chosen run supplied its matching `run.json`. The gate ran on CPU
with `--format auto` and the same read-only epoch-57 checkpoint:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  HOME=/tmp/sf-lif-trained-home OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/lif/reference.py \
  --checkpoint <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.25/checkpoints/best_model.pth \
  --format auto --trained-gate \
  --run-json <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.25/run.json \
  --batch-size 16 --readout-samples 20 \
  --report icons/lif/results/trained_reference_report.json
```

- Float64 zero-init full SHD test accuracy: `2026/2264 =
  0.8948763250883393`.
- Training run random-init `test_acc`: `0.8923216540404041`.
- Zero-init minus training accuracy: `0.002554671047935164` (about `0.2555`
  percentage points). These values are reported beside one another, not
  asserted equal, because the original evaluation initializes hidden and
  readout state with `torch.rand` while this hardware/reference gate uses
  zeros.
- Folded float64 reference versus the original pinned SNN class on 20 samples:
  maximum absolute readout difference `1.4210854715202004e-14`, allclose at
  `atol=1e-9`, and `20/20` exact argmax matches.

## Qualifications

- The older random-model sections are fixed-seed representation results, not
  accuracy results. Final G3 uses the chosen epoch-57 checkpoint but likewise
  measures implementation identity and numeric representation; task accuracy
  is reported separately in the full-test gate above.
- Hardware/reference inference uses zero initial membrane and spike state. The
  original pinned training code uses `torch.rand` for hidden and readout state;
  that zero-versus-random distinction is why trained-gate accuracy is reported
  beside, not asserted equal to, the training run's `test_acc`.
- SHD preprocessing matches the pinned loader: 250 bins from
  `np.linspace(0, 1, 250)`, its `np.digitize` offset, and groups of five input
  units summed into 140 features.
- A nonzero binned count is one SANA-FE event whose synapse current is scaled
  by the count. This is arithmetically exact, but its Loihi placeholder energy
  charges one event rather than one event per constituent spike and therefore
  understates count-spike communication energy.
- Double bit-exactness depends on source-ordered summation. The reference's
  sequential path uses the same mapping order; reordered parallel reduction is
  not claimed bit-exact.
- The graded-value registry is mutex protected, keyed by explicit global
  source IDs, and rejects two live chips claiming the same IDs. Neuron states
  and saturation counters are instance-owned rather than file-static.

## Decision on the G3c monotonicity FAIL (author, 2026-10-24)

The 11→12-bit state dip is kept on record as a FAIL. The gate is not changed after seeing the data. Both points are in the
broken regime (combined Jaccard ≈ 0.23, argmax 27% at both), so the paper does not claim monotonicity; it reports the
cliff (state ≥ 16–24 bits, params ≥ 8–12 bits) and the measured table as-is.
