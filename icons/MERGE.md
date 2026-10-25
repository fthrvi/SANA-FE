# ICONS merged plug-ins + memory-aware cores

## Merge provenance

Base: `icons/p3core` at
`e592ddd01e15dd6fb39301685ed3243024e59d49`
(`icons: close P3 polish review gaps`). All work was
performed in `.` on `icons/merged`.

| Order | Source branch | Source SHA merged | Merge commit |
|---:|---|---|---|
| 1 | `icons/lif` | `5c0ee724ec0b2abed379d443a17259cad737b863` | `e93a0c3b5cff29880bd1825c6ac68b3d42753077` |
| 2 | `icons/silif` | `e5ab373576a39ed243dcf52d4f93c515858ea93b` | `11cb988a089d44de64e14907dce623fd6d5dd700` |
| 3 | `icons/adlif` | `354ae7c6f04c0401877322ba2c81c4332e46fe9b` | `bfef4c394fe6b246f8c5de147548f6b252a6a867` |

Commands, in the required order:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= git merge --no-edit icons/lif
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= git merge --no-edit icons/silif
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= git merge --no-edit icons/adlif
```

### Conflicts and resolutions

1. `icons/lif` merged without conflicts.
2. `icons/silif` conflicted in `plugins/CMakeLists.txt`. The conflict was
   between the already-merged `lif_soma` target and the incoming `silif_soma`
   target. The resolution retained both targets, their include paths, link
   libraries, Windows export properties, and the SiLIF reuse of
   `silif_family.cpp`.
3. `icons/adlif` conflicted in `plugins/CMakeLists.txt`. The conflict was
   between the retained LIF/SiLIF target block and the incoming `adlif_soma`
   target. The resolution retained all three blocks. Together with the
   pre-existing `silif_family` target, the merged build produces the four
   requested soma plug-ins.

No other merge conflict occurred.

### Post-merge integration repairs

- P3 moved `PipelineUnit::get_soma_access_energy()` and
  `get_soma_update_energy()` out of the header. Every dynamically loaded soma
  plug-in consequently had unresolved host symbols, and the LIF direct-link
  test failed at link time. The two accessors are now inline in
  `src/pipeline.hpp`, matching the plug-in ABI boundary; their single
  out-of-line definitions were removed from `src/pipeline.cpp`.
- `lif_autorange` originally selected the build-only Python environment, which
  has pybind11 but not PyTorch. CMake now selects the existing offline training
  Python for that Python-only test, as the other ICONS tests already do.
- The P3 base contained C-SiLIF before the later checkpoint-selection patch,
  while this merge specification requires `CSILIF_CHECKPOINT`. The narrow
  environment override and CARC `run.json` lookup (checkpoint parent or its
  parent) were ported to `icons/reference.py`.
- `SpikingChip.describe()` now reports mapped neuron count, count cap, memory
  budget/mode/usage, and mapped soma counts per core. The combined smoke uses
  these production mapper counters to identify the binding limit.

## Offline CPU build

No dependency was downloaded. CUDA, HIP, and ROCR visibility were blank for
all builds and gates.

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

Observed final targets included `sim`, `sanafecpp`, `unit`, `lif_soma`,
`silif_soma`, `silif_family` (C-SiLIF), and `adlif_soma`, all at 100% build
completion with the existing warning-as-error settings intact.

## Full CTest gate

```bash
env PATH=./test_venv/bin:/usr/bin:/bin \
  CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ctest --test-dir build --output-on-failure -j 8
```

Final result: **170/170 passed**, 0 failed, 0 skipped, and 0 disabled in
`1.45 s`. The branch-test union is 169 registrations: P3's 166 plus
`lif_gatefix_fixed_mode`, `lif_autorange`, and the shared
`icons_gatefix_fixed_mode`. The final count is one higher because
`icons_combined_memory_smoke` is also registered. Thus `170 >= 169`, and all
tests from every merged branch remain enabled.

## Stock DVS regression

The absence check produced no match:

```bash
rg -n 'memory_bits|memory_mode|neuron_bits|n_update_ops|energy_access_per_bit|energy_update_per_op' \
  arch/loihi.yaml snn/dvs.yaml
```

The CPU regression command was:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  ./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

The pinned values are byte-identical:

```text
timesteps_executed: 1000
total_spikes: 51366924
total_messages_sent: 3724738
total_neurons_updated: 15552561
total_neurons_fired: 364088
sim_time: 1.893818e-02
energy:
  synapse:1.239100e-03
  dendrite:0.000000e+00
  soma:1.317480e-03
  network: 4.465617e-04
  total: 3.003142e-03
```

## Python tests

```bash
env PYTHONPATH=.:build CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= \
  ROCR_VISIBLE_DEVICES= /usr/bin/python3 -m pytest -q tests/python/test.py

env PYTHONPATH=.:build CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= \
  ROCR_VISIBLE_DEVICES= /usr/bin/python3 -m pytest -q \
  icons/adlif/test_autorange.py icons/adlif/test_fixed_controls.py

env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python -m py_compile \
  icons/*.py icons/lif/*.py icons/silif/*.py icons/adlif/*.py
```

Results: core Python API `49/49` passed in `0.04 s`; adLIF `6/6` passed in
`32.79 s`; all Python files compiled. LIF's Python autorange regression and
the two-test shared SiLIF/C-SiLIF fixed-mode regression also passed inside the
170-test CTest run.

## Random-model equivalence gates

Exact G2 commands:

```bash
env HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/spike_match.py \
  --samples 100 --start 0 --mode double \
  --report /tmp/sf-merge-csilif-g2.json
env HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/lif/spike_match.py \
  --samples 100 --start 0 --mode double \
  --report /tmp/sf-merge-lif-g2.json
env HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 100 --start 0 --mode double \
  --report /tmp/sf-merge-silif-g2.json
env HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/adlif/spike_match.py \
  --start 0 --samples 100 --mode double \
  --report /tmp/sf-merge-adlif-g2.json
```

Every G2 result was exact: `25,600,000/25,600,000` plug-in/reference hidden
decisions, precision = recall = F1 = Jaccard = `1.0` in both layers, and
`100/100` readout argmaxes. Total measured times were C-SiLIF
`195.68289111199556 s`, LIF `65.52224974700948 s`, SiLIF
`60.3985647669906 s`, and adLIF `148.98738092499843 s`.

Exact G3a commands:

```bash
env HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/spike_match.py \
  --samples 100 --start 0 --mode fixed --state-bits 32 --param-bits 24 \
  --report /tmp/sf-merge-csilif-g3a.json
env HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/lif/spike_match.py \
  --samples 100 --start 0 --mode fixed --state-bits 32 --param-bits 24 \
  --report /tmp/sf-merge-lif-g3a.json
env HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/silif/spike_match.py \
  --checkpoint icons/silif/results/random_init_calibrated.pth \
  --format manual --samples 100 --start 0 --mode fixed --mutation-check \
  --report /tmp/sf-merge-silif-g3a.json
env HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/adlif/spike_match.py \
  --start 0 --samples 100 --mode fixed --state-bits 32 --param-bits 24 \
  --report /tmp/sf-merge-adlif-g3a.json
```

Every G3a plug-in/fixed-reference comparison was exact:
`25,600,000/25,600,000`, positive-class precision/recall/Jaccard `1.0` in
both layers, and `100/100` argmaxes.

| Plug-in | Fixed vs double hidden | Argmax | Layer Jaccards | Saturations | Total time |
|---|---:|---:|---|---:|---:|
| C-SiLIF | `25,586,867/25,600,000` (`99.94869921875001%`) | `100/100` | `0.9998299987206536`, `0.9951597682949438` | `0` | `214.4590224200074 s` |
| LIF | `25,599,985/25,600,000` (`99.99994140625%`) | `100/100` | `0.9999756210536581`, `0.9994703821396561` | `0` | `81.39304954899126 s` |
| SiLIF | `25,600,000/25,600,000` (`100%`) | `100/100` | `1.0`, `1.0` | `0` | `96.50422850099858 s` |
| adLIF | `24,635,835/25,600,000` (`96.23373046875%`) | `93/100` | `0.786086434048472`, `0.6294348707551951` | `9,149,232` | `171.85516857300536 s` |

The adLIF fixed-vs-double figures are the branch's documented random-model
instability diagnostic, not its G3a criterion; its plug-in still matches the
independent fixed reference exactly. SiLIF's reset mutation was caught
(`Jaccard 0.5157344658950272`, agreement `99.30606640625001%`).

## C-SiLIF trained gate

```bash
env CSILIF_CHECKPOINT=<icons-archive>/runs/CSiLIF-N512-s9/checkpoints/best_model.pth \
  HOME=/tmp CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python icons/reference.py \
  --trained-gate --batch-size 128 --readout-samples 20 \
  --report /tmp/sf-merge-csilif-trained.json
```

Result: **complete/pass**. Checkpoint SHA-256 is
`1766cb200db6f1a6228cc52e4e918a497fe0cd84ff249832e5084a0f42895154`.
Float64 zero-init full-test accuracy was `2127/2264 =
93.94876325088339%`. The CARC `run.json` was found and reports
`test_acc=0.9410905934343435` (`94.10905934343435%`), a zero-init delta of
`-0.16029609255096489` percentage points. Original-class readout comparison
was `20/20`, with maximum absolute difference
`1.4210854715202004e-14` against a `1e-9` tolerance.

## Combined four-plug-in memory smoke

```bash
env PYTHONPATH=.:build CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= \
  ROCR_VISIBLE_DEVICES= /usr/bin/python3 icons/combined_smoke.py \
  --report icons/results/combined_smoke_report.json
```

The single architecture uses `memory_mode: unified`, `memory_bits: 100000`,
`max_neurons_supported: 256`, and 8-bit weights. One `140 -> 64 -> 20`
network is mapped for each of LIF, SiLIF, C-SiLIF, and adLIF. Result:
**pass**, 12 cores used, 896 neurons mapped.

| Core | Plug-in/layer | Mapped | Bits used | Bits/neuron | Memory cap | Count cap | Binding limit |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | LIF input | 140 | 140 | 1 | 100,000 | 256 | count |
| 1 | LIF hidden | 64 | 74,816 | 1,169 | 85 | 256 | memory |
| 2 | LIF output | 20 | 11,220 | 561 | 178 | 256 | memory |
| 3 | SiLIF input | 140 | 140 | 1 | 100,000 | 256 | count |
| 4 | SiLIF hidden | 64 | 78,656 | 1,229 | 81 | 256 | memory |
| 5 | SiLIF output | 20 | 12,420 | 621 | 161 | 256 | memory |
| 6 | C-SiLIF input | 140 | 140 | 1 | 100,000 | 256 | count |
| 7 | C-SiLIF hidden | 64 | 77,888 | 1,217 | 82 | 256 | memory |
| 8 | C-SiLIF output | 20 | 12,180 | 609 | 164 | 256 | memory |
| 9 | adLIF input | 140 | 140 | 1 | 100,000 | 256 | count |
| 10 | adLIF hidden | 64 | 78,656 | 1,229 | 81 | 256 | memory |
| 11 | adLIF output | 20 | 12,420 | 621 | 161 | 256 | memory |

The reproducible machine-readable report is
`icons/results/combined_smoke_report.json`.

## Required follow-up: re-merge adLIF

Do not treat this as part of the completed three-merge sequence. As predicted
by the specification, `icons/adlif` advanced after it was merged. This tree
contains adLIF through `354ae7c6f04c0401877322ba2c81c4332e46fe9b`; the
branch now points at `04abd84b0e311c863f8f1f8161af17552ddea603`
(`icons: report trained adLIF gate failures`). **Re-merge `icons/adlif` in a
separate follow-up.** This run intentionally did not wait for or merge that
new commit.
