# P2 results — C-SiLIF soma plugin and spike-match gate

## Build and implementation

- Branch: `icons/silif-soma`, base `aa92263099e46000ca4a40e6ead6ddc98ee61244`.
- Pinned checkpoint SHA-256 verified as
  `dc688833a9ac7ae848997c6e3860d948bd5cad76aa5241a4f0ade125b77d1bf6`.
- `icons/reference.py` loads the checkpoint into the pinned upstream
  `SNN`/`CSiLIFLayer` classes as a strict structural check, promotes inference
  tensors to CPU float64, folds
  each eval-mode BatchNorm into a per-output weight scale and bias, implements
  switchable zero/random state initialization, retains both hidden spike
  trains, and evaluates the trained readout in PyTorch.
- `plugins/silif_family.cpp` provides `CSiLIF`, `GradedInput`, and
  `CSiLIFSynapse`. `CSiLIF` implements the pinned `_lif_cell` update, zero
  initialization, double/fixed arithmetic, threshold `2*Re(u) > 1`, and the
  previous-spike reset term `0.5*s` inside the alpha multiplication.
- `icons/export_snn.py` exports 140 graded inputs, 512 + 512 C-SiLIF hidden
  neurons, all trained dense weights, per-neuron parameters, a three-core
  architecture, and the Loihi energy/latency constants. The copied
  architecture alone raises `max_neurons_supported` to 2048.
- `icons/spike_match.py` maps the network once, reprograms and resets input
  state between samples, aligns the two hardware pipeline delays, evaluates
  the off-chip readout, and writes
  `icons/results/spike_match_report.json`.
- Generated sample-0 descriptions are
  `icons/results/silif_arch.yaml` and `icons/results/silif_snn.yaml`.

Build command (all dependencies were local; nothing was downloaded):

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
/usr/bin/cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_SOURCE_DIR_RYML=./build/_deps/ryml-src \
  -DFETCHCONTENT_SOURCE_DIR_BOOKSIM=./build/_deps/booksim-src \
  -Dpybind11_DIR=./test_venv/lib/python3.12/site-packages/pybind11/share/cmake/pybind11 \
  -DPython_EXECUTABLE=python \
  -DENABLE_OPENMP=ON
/usr/bin/cmake --build build -j 8
```

Both configure and all 131 build steps completed successfully.

## Gate results

### G0 — PASS

Command:

```bash
./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

Observed exactly:

- total energy: `3.003142e-03 J`
- simulated time: `1.893818e-02 s`

These equal the specified stock baseline.

### G1 — PASS

Command:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/reference.py \
  --bn-check --accuracy --batch-size 64
```

Observed:

- maximum BN folded-vs-unfolded absolute difference:
  `1.5987211554602254e-14` (limit `1e-9`)
- zero initialization: `2138/2264 = 94.43462897526501%`
- seeded random initialization: `2140/2264 = 94.52296819787986%`
- absolute difference: `0.08833922261485` percentage points

The reported random result uses one CPU generator seeded with 9 across the
full ordered test set. Both modes use float64 inference; dropout is disabled.

### G2 (double) — PASS

Command:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/spike_match.py \
  --samples 100 --mode double
```

Observed on test samples 0–99:

- hidden layer 0: `12,800,000/12,800,000 = 100.0%`
- hidden layer 1: `12,800,000/12,800,000 = 100.0%`
- combined: `25,600,000/25,600,000 = 100.0%`
- readout argmax: `100/100 = 100.0%`
- report timing: network build/map `0.5936196330 s`, reference
  `11.7230616350 s`, SANA-FE `150.6182429139 s`, total `171.2666696660 s`

### G3 (fixed, state 24 / params 16) — PASS

Command:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/spike_match.py \
  --samples 100 --mode fixed --state-bits 24 --param-bits 16
```

Observed on test samples 0–99:

- hidden layer 0: `12,800,000/12,800,000 = 100.0%`
- hidden layer 1: `12,800,000/12,800,000 = 100.0%`
- combined: `25,600,000/25,600,000 = 100.0%` (required `>=99.5%`)
- readout argmax: `100/100 = 100.0%` (required `>=99%`)
- report timing: network build/map `0.5823342700 s`, reference
  `14.5089141241 s`, SANA-FE `127.0506140929 s`, total `148.9856745910 s`

### G4 (state-width mutation) — PASS

Command:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/spike_match.py \
  --samples 100 --mode fixed --state-bits 4 --param-bits 16 --reference double
```

Observed against the double reference on test samples 0–99:

- hidden layer 0: `10,495,246/12,800,000 = 81.994109375%`
- hidden layer 1: `9,732,685/12,800,000 = 76.0366015625%`
- combined: `20,227,931/25,600,000 = 79.01535546875%`
- readout argmax: `9/100 = 9.0%`
- report timing: network build/map `0.5764708880 s`, reference
  `11.6198411500 s`, SANA-FE `162.0113443020 s`, total `182.7065641170 s`

The large reduction from G3 confirms that `state_bits` changes executed
arithmetic rather than metadata only.

## Encoding and arithmetic decisions

- SHD preprocessing exactly follows the pinned loader: 250 bins from
  `np.linspace(0, 1, 250)`, `np.digitize` without subtracting one, and sums of
  five adjacent input units to make 140 features.
- Every nonzero binned input generates one SANA-FE network event. The
  `GradedInput` soma publishes that event's count to the companion
  `CSiLIFSynapse`, which multiplies the stored edge weight by the count. This
  avoids count-many duplicate messages while preserving the dense affine
  input exactly. Zero bins generate no event.
- SANA-FE buffers one timestep per layer. Hidden layer 0 therefore starts after
  one local simulator step and hidden layer 1 after two; comparisons remove
  those fixed pipeline offsets.
- Stored per-neuron parameters are derived `alpha_real`, derived `alpha_imag`,
  trained `b`, and the folded BN bias. Folded dense weights remain synaptic
  parameters.
- A signed `N`-bit value uses `N-2` fractional bits (range `[-2, 2)`), for both
  state and parameter formats. Conversion and multiply rescaling round to
  nearest with half away from zero and saturate. State is saturated after
  reset subtraction, input/bias addition, each rescaled product, and complex
  accumulation. Incoming weighted current is quantized to the state format;
  alpha, b, and folded bias use the parameter format.
- The gate reference sums source contributions in SANA-FE mapping order to
  avoid BLAS reduction-order differences. The readout remains a regular
  float64 PyTorch computation.

## Additional validation and unverified items

The generated YAML was independently parsed and simulated with:

```bash
./build/sim icons/results/silif_arch.yaml icons/results/silif_snn.yaml 252
```

It loaded all three plugin factories, mapped 1,164 neurons on three cores, and
completed 252 timesteps.

No GPU was exposed to any Python command, no model server was started, and no
downloads were performed. Fixed-point classification accuracy against labels
was not a gate and was not claimed; G3 measures plugin/reference identity and
readout argmax identity as specified.
