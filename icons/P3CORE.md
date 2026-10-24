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

All commands blanked GPU visibility as required. Local dependency-free syntax
checks passed:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  g++ -std=c++17 -Isrc -fsyntax-only \
  src/pipeline.cpp src/core.cpp src/models.cpp

python3 -m py_compile tests/python/test.py sanafe/*.py
git diff --check
```

Observed: all three commands exited 0 with no output.

Two temporary, local C++ harnesses were also compiled inside `build-p3` with
`-ffunction-sections -Wl,--gc-sections`. They directly exercised the committed
C++ functions used by the tests. Observed output:

```text
LIF energy: 51.2 pJ access, 21.6 pJ update: PASS
mapping overflow and weight-width mutation: PASS
```

The committed GoogleTests additionally pin the complete capacity matrix,
count/memory error distinction, overflow message fields, exact LIF energy,
and the `weight_bits` mutation. The Python test pins constructor/property
exposure; the YAML test pins parsing of both core attributes.

### Full-build limitation

The repository has no populated dependency sources in this worktree. The
no-download configure command was:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  cmake -S . -B build-p3 \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DENABLE_TESTING=ON -DPYTHON_BUILD_ENABLED=ON \
  -DSTANDALONE_BUILD_ENABLED=ON
```

Observed: configuration stopped because `build-p3/_deps/ryml-src` and
`build-p3/_deps/booksim-src` do not exist, and PyBind11 is not installed for
the detected Python. Downloads are forbidden by the task, so the full unit
suite and simulator could not be built in this worktree.

Consequently, the required stock DVS regression was **not executed here**.
The required reference remains `3.003142e-03 J / 1.893818e-02 s`; those numbers
are not claimed as newly observed. Once dependencies are pre-populated, run:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  cmake -S . -B build-p3 -DENABLE_TESTING=ON
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  cmake --build build-p3 -j
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ctest --test-dir build-p3 --output-on-failure
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ./build-p3/sim -s arch/loihi.yaml snn/dvs.yaml 1000
```
