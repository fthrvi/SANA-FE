# LIF neuron-type plug-in results

## Outcome

The LIF plug-in passes G0 through G4 for the deterministic temporary model.
No trained LIF checkpoint was available. The model is therefore the original
pinned `LIFLayer` initialized with seed `1729`, with BatchNorm statistics
computed from the first 256 SHD training samples in four batches of 64.
BatchNorm running statistics are reset and accumulated cumulatively; the
calibration forward pass uses the original class in training mode and seed
`1730`. Inference and hardware state use the required zero initialization.

All Python commands ran with GPU visibility blanked and a temporary `HOME`.
No downloads were made. Raw reports are in:

- `icons/lif/results/reference_report.json`
- `icons/lif/results/spike_match_report.json`
- `icons/lif/results/direct_soma_report.json`

The full reports record base SHA `eacaad3` because gates ran against the
uncommitted implementation. The tested files were committed after the gates
without changing their arithmetic.

## Build and smoke checks

The repository's offline dependency note was used read-only; all build output
stayed in this worktree:

```bash
cmake -S . -B build \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_RYML=./build/_deps/ryml-src \
  -DFETCHCONTENT_SOURCE_DIR_BOOKSIM=./build/_deps/booksim-src \
  -DSTANDALONE_BUILD_ENABLED=ON \
  -DPYTHON_BUILD_ENABLED=OFF \
  -DENABLE_TESTING=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

The standalone simulator and `liblif_soma.so` built with `-Wall -pedantic
-Werror`. The Python extension was also built offline for the integration
gates, using the installed PyTorch copy of the pybind11 headers through a
temporary CMake package shim. `python -m py_compile` passed for all four Python
tools. `ctest --test-dir build --output-on-failure` found no registered tests
in this configuration.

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

## G0 — PASS: stock DVS regression

```bash
./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

Observed exactly:

- total energy: `3.003142e-03 J`
- simulated time: `1.893818e-02 s`

## G1 — PASS: BN fold and original pinned class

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
- Calibrated hidden parameter extrema: alpha
  `[0.8190471529960632, 0.960534930229187]`; folded bias
  `[-0.6289866757001309, 0.6403976791015101]`.

All scripts accept `--checkpoint`; a supplied checkpoint is loaded strictly
into the same pinned `SNN(..., neuron_type="LIF")` class and skips random-model
BN calibration.

## G2 — PASS: double plug-in versus reference

```bash
python icons/lif/spike_match.py \
  --start 0 --samples 100 --mode double \
  --report icons/lif/results/spike_match_report.json

python icons/lif/spike_match.py \
  --start 100 --samples 100 --mode double \
  --report icons/lif/results/spike_match_report.json
```

Both disjoint sets produced:

- hidden layer 0: `12,800,000/12,800,000 = 100%`
- hidden layer 1: `12,800,000/12,800,000 = 100%`
- combined: `25,600,000/25,600,000 = 100%`
- readout argmax: `100/100 = 100%`

Elapsed times were `70.867607 s` and `70.937123 s`.

## G3a/G3b — PASS: fixed correctness and double quality

```bash
python icons/lif/spike_match.py \
  --start 0 --samples 100 --mode fixed \
  --state-bits 32 --param-bits 24 \
  --report icons/lif/results/spike_match_report.json
```

- plug-in versus fixed reference hidden spikes:
  `25,600,000/25,600,000 = 100%`
- plug-in versus fixed reference argmax: `100/100 = 100%`
- fixed versus double hidden spikes:
  `25,600,000/25,600,000 = 100%` (required at least `99.5%`)
- fixed versus double argmax: `100/100 = 100%`
- total reference saturation count: `0`
- elapsed time: `97.014404 s`

The generous formats are:

| Class | Format | Range | Quantum |
|---|---:|---:|---:|
| state/current | signed Q4.27 | `[-16, 15.9999999925]` | `7.4505805969e-9` |
| alpha | signed Q0.23 | `[-1, 0.9999998808]` | `1.1920928955e-7` |
| folded bias | signed Q2.21 | `[-4, 3.9999995232]` | `4.7683715820e-7` |

Synaptic weights remain double. The source-ordered accumulated current is
quantized to the state format. Every named conversion, reset, drive,
multiplication, and accumulation saturates; the plug-in exposes per-neuron
parameter and dynamic saturation traces.

## G3c — PASS: state and parameter sweeps

```bash
python icons/lif/spike_match.py \
  --sweep --samples 100 --batch-size 20 \
  --report icons/lif/results/spike_match_report.json
```

Both hidden-spike and argmax agreement are non-decreasing on both axes.

| Sweep point | Hidden agreement vs double | Argmax vs double | Saturations |
|---|---:|---:|---:|
| state 8 | 99.457086% | 37% | 0 |
| state 12 | 99.883879% | 72% | 0 |
| state 16 | 99.984547% | 85% | 0 |
| state 24 | 99.999953% | 100% | 0 |
| state 32 | 100% | 100% | 0 |
| params 6 | 99.554684% | 51% | 0 |
| params 8 | 99.780449% | 63% | 0 |
| params 12 | 99.964020% | 78% | 0 |
| params 16 | 99.997539% | 99% | 0 |
| params 24 | 100% | 100% | 0 |

Zero saturation is expected: these sweeps reduce fractional precision while
the Q-format ranges still cover the calibrated model.

## G4 — PASS: state, parameter, and equation mutations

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

| Mutation | Plug-in vs matching reference | Mutated vs double spikes | Mutated vs double argmax |
|---|---:|---:|---:|
| state 8 / params 24 | 100% spikes, 30/30 argmax | 99.467214% | 12/30 = 40% |
| state 32 / params 6 | 100% spikes, 30/30 argmax | 99.562539% | 16/30 = 53.3333% |
| drop reset | deliberately mismatches reference | 91.732148% | 4/30 = 13.3333% |

The 100-sample sweep independently catches all three mutations. Its dropped
reset comparison is `91.549855%` hidden agreement. The direct ABI test also
drives the compiled soma at both low widths and observes 28,742 layer-0 spike
changes from the live `drop_reset` attribute on four samples.

The supplemental compiled-soma ABI report is reproducible with:

```bash
g++ -std=c++17 -fPIC -shared -Wall -Wextra -pedantic -Werror \
  -I src icons/lif/soma_bridge.cpp \
  -o build/plugins/liblif_soma_bridge.so -ldl
python \
  icons/lif/direct_soma_gate.py --samples 100 --batch-size 10 \
  --report icons/lif/results/direct_soma_report.json
```

## Qualifications

- This is a fixed-seed random model, not an accuracy result. The gates measure
  implementation identity and numeric representation until a trained LIF
  checkpoint is supplied.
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
