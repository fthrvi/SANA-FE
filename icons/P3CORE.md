# P3 memory-aware cores

## Result

SANA-FE now supports opt-in bit budgets on cores while preserving the original
count cap and stock behavior when the new attributes are absent.

- Core attributes: `memory_bits` and `memory_mode: split|unified`.
- Soma attributes: `neuron_bits`, `n_update_ops`,
  `energy_access_per_bit`, and `energy_update_per_op`.
- Synapse attribute: `weight_bits` (default 8), now used by unified memory
  accounting.
- Split charge: `neuron_bits`.
- Unified charge: `neuron_bits + sum(incoming connection weight_bits)`.
- Mapping errors identify the core, which limit bound, the bit budget, current
  usage, and rejected charge.
- The Python `Core` constructor accepts `memory_bits` and `memory_mode` and
  exposes them as read-only properties.

The accounting uses the synapse hardware actually selected for each incoming
connection, so mixed-width synapse units are charged without a fan-in
approximation. `clear_hw()` resets the accumulated bit charge.

## Pinned capacity matrix

The C++ unit test pins the stored neuron widths from the analytic model:
LIF 49, adLIF 109, SiLIF 109, and C-SiLIF 97 bits. Split budgets are the
49-bit or 64-bit calibration times 1,024. Unified uses the model's fixed
192 KiB budget, dense fan-in 140, and 8-bit weights. All results retain the
1,024-neuron simulator count ceiling.

| Calibration | Mode | LIF | adLIF | SiLIF | C-SiLIF |
|---:|---|---:|---:|---:|---:|
| 49-bit | split | 1,024 | 460 | 460 | 517 |
| 49-bit | unified | 1,024 | 1,024 | 1,024 | 1,024 |
| 64-bit | split | 1,024 | 601 | 601 | 675 |
| 64-bit | unified | 1,024 | 1,024 | 1,024 | 1,024 |

The uncapped unified analytic values remain 1,345, 1,279, 1,279, and 1,292;
they are not advertised as simulator capacities because the existing count
cap binds first.

## Energy calibration

The optional scaling equations are:

```text
access = neuron_bits * energy_access_per_bit
update = n_update_ops * energy_update_per_op
```

With `neuron_bits=49`, `n_update_ops=1`,
`energy_access_per_bit=51.2e-12/49`, and
`energy_update_per_op=21.6e-12`, the C++ calculation reproduces exactly:

```text
access: 51.2 pJ
update: 21.6 pJ
```

The fixed spike-energy term and all latency terms are unchanged.

## Verification

All commands ran in `.` with CUDA, HIP, and ROCR
visibility blanked. No dependency was downloaded.

### Offline build

The three dependency overrides are exactly those supplied in
`icons/BUILD-OFFLINE.md`. The first configure used that command verbatim (with
the required blank GPU environment):

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  cmake -S . -B build \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_RYML=./build/_deps/ryml-src \
  -DFETCHCONTENT_SOURCE_DIR_BOOKSIM=./build/_deps/booksim-src \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<archive>/deps/googletest-src
```

It found the three offline C++ sources but selected
`python3`, where pybind11 is not installed, and
stopped with `ERROR: Could not find pybind11`. The already-installed offline
environment `./test_venv` contains Python 3.12.3 and
pybind11 3.1.0. The successful clean configure selected it explicitly while
retaining the prescribed dependency overrides:

```bash
env PATH=./test_venv/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  cmake --fresh -S . -B build \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_RYML=./build/_deps/ryml-src \
  -DFETCHCONTENT_SOURCE_DIR_BOOKSIM=./build/_deps/booksim-src \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<archive>/deps/googletest-src \
  -DPython_ROOT_DIR=./test_venv \
  -DPYTHON_EXECUTABLE=./test_venv/bin/python

env PATH=./test_venv/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  cmake --build build -j 8
```

Observed: configure exited 0 and reported the local RapidYAML, Booksim2,
Python, and pybind11 paths above. The build exited 0 with both final targets:

```text
[100%] Built target sim
[100%] Built target sanafecpp
```

Testing was then enabled in the same build tree with the same disconnected
sources and Python selection:

```bash
env PATH=./test_venv/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  cmake -S . -B build -DENABLE_TESTING=ON \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_RYML=./build/_deps/ryml-src \
  -DFETCHCONTENT_SOURCE_DIR_BOOKSIM=./build/_deps/booksim-src \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<archive>/deps/googletest-src \
  -DPython_ROOT_DIR=./test_venv \
  -DPYTHON_EXECUTABLE=./test_venv/bin/python

env PATH=./test_venv/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  cmake --build build -j 8
```

Observed: both commands exited 0; the build finished with
`[100%] Built target unit`.

### Stock DVS regression — PASS

The absence check printed nothing, confirming that neither stock input uses a
new attribute:

```bash
rg -n \
  "memory_bits|memory_mode|neuron_bits|n_update_ops|energy_access_per_bit|energy_update_per_op" \
  arch/loihi.yaml snn/dvs.yaml || true
```

The stock simulation command was:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

Observed exactly:

```text
timesteps_executed: 1000
sim_time: 1.893818e-02
energy:
  synapse:1.239100e-03
  dendrite:0.000000e+00
  soma:1.317480e-03
  network: 4.465617e-04
  total: 3.003142e-03
```

### Full C++ suite — PASS

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ctest --test-dir build --output-on-failure
```

Observed:

```text
100% tests passed, 0 tests failed out of 156
Total Test time (real) = 0.45 sec
```

This is the complete CTest registration: all existing GoogleTests plus the new
P3 tests.

### New P3 C++ gates — PASS

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ./build/tests/unit/unit \
  --gtest_filter='MemoryAwareCoreTest.*:YamlArchTest.ParseMemoryAwareCoreAttributes'
```

Observed: all six tests passed. The two intentional rejection paths emitted:

```text
Error: Core 'memory_core' (id 7) memory limit bound: budget=98 bits, used=98 bits, charge=49 bits (mode=split).
Error: Core 'memory_core' (id 7) memory limit bound: budget=100 bits, used=90 bits, charge=90 bits (mode=unified).
[  PASSED  ] 6 tests.
```

`CapacityMatchesPinnedAnalyticModelMatrix` covers all 16 combinations in the
table above. `WeightWidthMutationOnlyChangesUnifiedCapacity` pins the 2x
weight-width mutation, `LifCalibrationReproducesStockEnergyExactly` uses
`EXPECT_DOUBLE_EQ` for 51.2/21.6 pJ, and the overflow test pins the core,
budget, charge, mode, and binding limit in the error.

### Full Python suite — PASS

The first real run exposed a binding mismatch inherited by the new optional
arguments: `buffer_position` was declared as a string parameter but its
default was a `BufferPosition` enum. The default is now the documented string
`"soma"`; no test was loosened. After rebuilding, the exact command was:

```bash
env PYTHONPATH=build:. \
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ./test_venv/bin/python \
  -m unittest discover -v -s tests/python -p test.py
```

Observed:

```text
Ran 49 tests in 0.065s
OK
```

The new Python test constructs a unified-memory core and verifies the exact
`memory_bits` and `memory_mode` properties.
