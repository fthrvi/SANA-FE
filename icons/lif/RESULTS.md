# LIF neuron-type plug-in results

## Outcome

The LIF plug-in passes trained-checkpoint G3a, G3b, and G3c with formats chosen
from the actual model and a 64-sample SHD TRAIN calibration. It also retains
the earlier G0 through G4 and gate-fix positive-class results for the
deterministic random model, labelled below. The trained checkpoint is the
epoch-10 best save from `LIF-N512-s9-lr0.01-d0.1`; its SHA-256 is
`0ce41b26fa61ef4ee1f82bd37548183fae394d2034da01fa99ad01bf0242c78b`.

The available training log ends after validation epoch 13 without `run.json`.
Consequently, the separate full-test trained-accuracy comparison that requires
the training run's own `test_acc` remains **PENDING-RUN.JSON**; this is not a
claim that a trained checkpoint is unavailable. Inference and hardware state
use the required zero initialization.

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
trained reports record pre-commit SHA `4db58e1` because the final autorange
implementation was tested from the working tree and committed after the gates.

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

## Trained checkpoint autorange and G3 — PASS

The latest best save in the reviewer-specified run was used read-only:

```text
<icons-archive>/runs/LIF-N512-s9-lr0.01-d0.1/checkpoints/best_model.pth
```

The corresponding `train.log` records the save at epoch 10 with validation
accuracy `0.858822601010101`; epochs 11–13 did not replace it. The checkpoint
mtime is `2026-10-24 16:07:38.707098938 -0600` and the tested SHA-256 is shown
in the Outcome section.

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

## Trained full-test accuracy gate — PENDING-RUN.JSON

A trained checkpoint exists and is used for G3 above. The training job did not
write its terminal `run.json`, so the accuracy gate cannot yet obtain the
required training `test_acc` comparison value. The exact command to run once
that file exists at the real run path is:

```bash
python icons/lif/reference.py \
  --checkpoint <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.1/checkpoints/best_model.pth \
  --trained-gate \
  --run-json <icons-archive>/runs/LIF-N512-s9-lr0.01-d0.1/run.json \
  --batch-size 16 --readout-samples 20 \
  --report icons/lif/results/trained_reference_report.json
```

It reports float64, zero-init accuracy over the complete SHD test set beside
the run's own `test_acc`, including their difference and the initialization
explanation. It also compares the folded reference readout with the original
pinned SNN class's readout on at least 20 samples and gates at `atol=1e-9` plus
exact argmax. The mechanism was smoke-tested on 20 temporary-model samples:
maximum readout difference `3.552713678800501e-15`, `20/20` argmax matches.
No trained full-test accuracy number is claimed because the matching `run.json`
was absent.

## Qualifications

- The older sections are fixed-seed random-model results, not accuracy results.
  The new G3 section uses the trained epoch-10 checkpoint but likewise measures
  implementation identity and numeric representation, not task accuracy.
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
