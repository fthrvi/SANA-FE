# ICONS neuron models for SANA-FE

Cell-body (soma) plug-ins for four spiking neuron models trained on SHD,
a memory-aware core change that charges per-neuron state and parameter
storage against core memory, a fixed-point reference ("checker") for each
model, and the sweep harness used for the class report.

## What was added

| Path | Contents |
|---|---|
| `plugins/lif_soma.cpp`, `adlif_soma.cpp`, `silif_soma.cpp`, `silif_family.cpp` | LIF, adaptive LIF, SiLIF and C-SiLIF soma plug-ins (float and fixed-point modes) |
| `src/`, `tests/unit/test_memory_aware_core.cpp`, `docs/memory.rst` | Memory-aware core: unified or split per-core memory accounting |
| `icons/{lif,silif,adlif}/`, `icons/reference.py` | Per-model checkpoint export (`export_snn.py`), fixed-point reference (`reference.py`) and SANA-FE vs reference spike comparison (`spike_match.py`). `icons/reference.py` is the C-SiLIF one. |
| `icons/sweep/` | Sweep harness (`run_sweep.py`), frontier and N=1024 experiments, summarizers, summary CSVs and `RESULTS*.md` write-ups |

The per-model `reference.py`, `export_snn.py` and `spike_match.py` files differ
in model math and checks, so they are kept separate.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTING=ON \
      -DPYTHON_EXECUTABLE="$(which python3)"
cmake --build build -j"$(nproc)"
ctest --test-dir build -j8
```

Set `ICONS_PYTHON_DIR` to a directory holding a Python with PyTorch if you
want the two Python-backed ctest cases (`lif_autorange`,
`icons_gatefix_fixed_mode`) to run. Offline builds can point
`FETCHCONTENT_SOURCE_DIR_{RYML,BOOKSIM,GOOGLETEST}` at local source trees.

Python tests: `python3 -m pytest icons/sweep icons/adlif/test_*.py icons/test_gatefix.py`
with `PYTHONPATH=build:.`

## Reproduce one run

The harness needs the trained checkpoints and the SHD data from the upstream
SiLIF training repository, which is not vendored here.

```bash
export SILIF_REPO=/path/to/SSM-inspired-LIF     # holds models/snns.py and data/SHD/*.h5
export ICONS_RUNS=/path/to/runs                 # <run>/checkpoints/best_model.pth, <run>/run.json
export PYTHONPATH=$PWD/build:$PWD CUDA_VISIBLE_DEVICES=

python3 icons/sweep/run_sweep.py --results /tmp/repro run \
    --name CSiLIF-N64-s9 --sample-ids icons/sweep/sample_ids.json --force
```

The output JSON holds energy, latency, spikes per inference, SANA-FE accuracy
and agreement with the fixed-point and float64 references. For the same
checkpoint and sample set these match the published numbers exactly. Run names
look like `LIF-N64-s9-lr0.01-d0.25`, `SiLIF-N128-s15`, `adLIF-N512-s9`.

## Results

Summary tables are `icons/sweep/*.csv` and `icons/sweep/RESULTS*.md`. The raw
per-run JSON (about 2,100 files) is not in this tree. It is archived as
`<icons-archive>/archives/sana-fe-icons-merged-2effc19-sweep-results.tar.gz`
and on branch `icons/merged` (commit `2effc19`) of the home code server.
Some of the small `icons/*/results/*.json` reports and `inventory.json` record
the absolute paths of the machine they were produced on.

## License

SANA-FE is GPL-3.0 (see `LICENSE`). The plug-in sources carry
`SPDX-License-Identifier: MIT` headers and are distributed here as part of the
GPL-3.0 combined work. The SiLIF training code
(`SSM-inspired-LIF`, MIT) is used only as an external checkout and is not
vendored.
