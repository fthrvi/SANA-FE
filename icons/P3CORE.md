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
approximation. `clear_hw()` resets the accumulated bit charge. The unused
analytic-capacity helper and its public API were removed; all capacity tests
now saturate the production `Core::map_neuron` path.

Every soma hardware unit that receives mapped neurons, including `model:
input`, must define `neuron_bits` on a memory-constrained core. Packing is
greedy first-fit in mapping order. The Lava conversion helper remains
count-only; this limitation and the resulting load-time rejection are now
documented in `sanafe/lava.py` and `docs/memory.rst`.

## Pinned capacity matrix

The C++ unit test pins the stored neuron widths from the analytic model:
LIF 49, adLIF 109, SiLIF 109, and C-SiLIF 97 bits. Split budgets are the
49-bit or 64-bit calibration times 1,024. Unified uses the model's fixed
192 KiB budget and 8-bit weights. The test covers dense fan-in 140, where the
1,024-neuron simulator count ceiling binds, and fan-in 700, where memory binds.

| Calibration | Mode | Fan-in | LIF | adLIF | SiLIF | C-SiLIF |
|---:|---|---:|---:|---:|---:|---:|
| 49-bit | split | 140 | 1,024 | 460 | 460 | 517 |
| 49-bit | unified | 140 | 1,024 | 1,024 | 1,024 | 1,024 |
| 49-bit | unified | 700 | 278 | 275 | 275 | 276 |
| 64-bit | split | 140 | 1,024 | 601 | 601 | 675 |
| 64-bit | unified | 140 | 1,024 | 1,024 | 1,024 | 1,024 |
| 64-bit | unified | 700 | 278 | 275 | 275 | 276 |

The uncapped unified analytic values remain 1,345, 1,279, 1,279, and 1,292;
they are not advertised as simulator capacities because the existing count
cap binds first.

### End-to-end matrix rows

The following headline rows are also exercised through the real architecture
and network YAML loaders followed by `SpikingChip::load`, rather than only by
calling `Core::map_neuron`:

| Calibration | Mode | Fan-in | Type | Capacity | End-to-end evidence |
|---:|---|---:|---|---:|---|
| 49-bit | unified | 700 | LIF | 278 | The 279th neuron is rejected after 278 map. |
| 64-bit | unified | 700 | LIF | 278 | Same fixed 192 KiB unified row; calibration does not change this budget. |
| 49-bit | split | 140 | LIF | 1,024 | All 1,024 neurons exactly fill the split budget. |

The unified fixture expands a dense 700-by-279 edge set from YAML and checks
the exact boundary (`used=1,570,422`, next `charge=5,649`,
`budget=1,572,864`). The split fixture expands fan-in 140 and checks 1,024
mapped LIF neurons with 50,176 bits charged on the 50,176-bit split row.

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

The fixed spike-energy term and all latency terms are unchanged. If either
scaled-energy attribute is present, parsing now requires the complete legacy
energy triplet (`energy_access_neuron`, `energy_update_neuron`, and
`energy_spike_out`) and reports the missing field directly.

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
100% tests passed, 0 tests failed out of 166
Total Test time (real) = 0.34 sec
```

This is the complete CTest registration: all existing GoogleTests plus the new
P3 tests.

### New P3 C++ gates — PASS

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ./build/tests/unit/unit \
  --gtest_filter='MemoryAwareCoreTest.*:YamlArchTest.ParseMemoryAwareCoreAttributes:YamlArchTest.RejectScaledEnergyWithoutLegacyTripletAtParseTime'
```

Observed: all 16 tests passed. Representative intentional rejection paths
emitted:

```text
Error: Core 'memory_core' (id 7) memory limit bound: budget=98 bits, used=98 bits, charge=49 bits (mode=split).
Error: Core 'memory_core' (id 7) memory limit bound: budget=48 bits, used=0 bits, charge=49 bits (mode=split).
Error: Core 'core0' (id 0) memory limit bound: budget=26 bits, used=1 bits, charge=26 bits (mode=unified).
Error: Core 'core1' (id 1) memory limit bound: budget=10 bits, used=0 bits, charge=26 bits (mode=unified).
Error: Core 'unified[0]' (id 1) memory limit bound: budget=1572864 bits, used=1570422 bits, charge=5649 bits (mode=unified).
[  PASSED  ] 16 tests.
```

`CapacityMatchesPinnedAnalyticModelMatrix` covers all 24 rows through
`Core::map_neuron`, including unified fan-in 700. The observed memory-bound
capacities are exactly 278/275/275/276 for both calibration rows.
`WeightWidthMutationOnlyChangesUnifiedCapacity` also saturates the mapper:
split 8/16 remain 1,024 while unified 8/16 are 60/31. The energy gates use
`EXPECT_DOUBLE_EQ` for 51.2/21.6 pJ and verify `n_update_ops=3` multiplies the
per-operation cost. `RealYamlUnifiedLifCapacityIs278PerCore` and
`RealYamlSplit49BitRowMaps1024LifNeurons` load the checked-in YAML fixtures and
exercise dense-edge parsing, mapping, and `SpikingChip::load`.

### Mutation tests — PASS

The original six mutations were applied alone in an isolated offline scratch
copy. M12 and M14 were each applied alone in this worktree, the `unit` target
was rebuilt, the focused test was run, and the mutation was immediately
reverted before the next case.

| ID | Mutant | Test that failed under mutant | Observed failure |
|---|---|---|---|
| — | Replace the fan-in synapse name with `""` | `FanInRejectsOneBitSmallerBudgetWithChargeDetails` | The expected one-bit-over rejection disappeared because the first, narrower synapse unit was selected. |
| M12 | Push the selected fan-in synapse name twice | `FanInExactlyFillsBudgetWithExplicitWideSynapse` | The exact-full 27-bit load was rejected with `used=1`, `charge=42`. |
| M14 | Push a nonexistent fan-in synapse name | `FanInExactlyFillsBudgetWithExplicitWideSynapse` | The positive load failed looking up `nonexistent` instead of mapping successfully. |
| — | Credit every edge to destination `.at(0)` | `FanInIsCreditedToActualPostNeuron` | Expected rejection on the constrained core disappeared. |
| — | Drop `memory_charge > budget` | `SingleNeuronLargerThanBudgetIsRejected` | A 49-bit neuron mapped into a 48-bit budget and usage became 49. |
| — | Ignore `n_update_ops` multiplier | `UpdateEnergyScalesByOperationCount` | Returned 7.2 pJ instead of 21.6 pJ for three operations. |
| — | Do not reset `memory_bits_used` in `clear_hw()` | `ReloadResetsMemoryAccounting` | The second load failed with used=10, charge=10, budget=10. |
| — | Change count-cap `>=` to `>` | `CountCapRejectsFirstNeuronPastBoundary` | The third neuron mapped into a two-neuron core. |

All eight focused runs exited nonzero with exactly one failed test for the
intended behavior. M12 and M14 were rerun against the new positive boundary
case in this polish round.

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
Ran 49 tests in 0.018s
OK
```

The new Python test constructs a unified-memory core and verifies the exact
`memory_bits` and `memory_mode` properties.
