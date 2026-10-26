> Superseded for final minimum formats by [RESULTS-FRONTIER-REPAIR.md](RESULTS-FRONTIER-REPAIR.md); this file remains the historical frontier record.

# Precision–capacity frontier

All runs were CPU-only with the GPU visibility variables blank, one OpenMP/MKL thread per worker, and at most eight workers. Existing reviewed result directories were read only. The detailed machine-readable tables are `bits-extra.csv`, `sensitivity.csv`, `cores-frontier.csv`, and `frontier.csv` beside this report.

## Implementation and storage model

The real plugin fields are the `Neuron` records at `plugins/lif_soma.cpp:550`, `plugins/adlif_soma.cpp:598`, `plugins/silif_soma.cpp:353`, and `plugins/silif_family.cpp:555`. The authoritative P3 matrix pins LIF/adLIF/SiLIF/C-SiLIF to 49/109/109/97 bits at `tests/unit/test_memory_aware_core.cpp:167`–`174`; its split and unified budget arithmetic is at lines 203–218 (also summarized in `icons/P3CORE.md:32`–`38`). The decomposition used here is:

| type | stored fields at headline | fixed | derived bits |
|---|---|---:|---:|
| LIF | u 24; alpha, bias 12 | spike 1 | 49 |
| adLIF | u, w 24; alpha, beta, a, b, bias 12 | spike 1 | 109 |
| SiLIF | u, w 24; alpha, beta, a, b, bias 12 | spike 1 | 109 |
| C-SiLIF | u_real, u_imag 24; alpha_real, alpha_imag, b, bias 12 | spike 1 | 97 |

This exposes an inherited distinction: the finished arithmetic headline uses 32-bit state/24-bit parameters, while P3 storage capacity was calibrated as 24/12 plus a spike bit. Default invocations retain the exact prior architecture; field overrides alter the selected arithmetic format and the P3 storage charge. The mismatch is explicit rather than silently revising the reviewed headline totals.

## B1 — adLIF N=512 seed 15 bit sweep

The observed JSON write span was 244.08 s (startup before the first write is not captured).

| state | params | status | accuracy | energy/inference (J) |
|---:|---:|---|---:|---:|
| 12 | 8 | ok | 0.2000 | 0.000592 |
| 12 | 24 | ok | 0.1100 | 0.000575 |
| 16 | 8 | ok | 0.1400 | 0.000593 |
| 16 | 24 | ok | 0.1700 | 0.000588 |
| 24 | 8 | ok | 0.8700 | 0.000667 |
| 24 | 24 | ok | 0.8700 | 0.00065 |
| 32 | 8 | ok | 0.9100 | 0.000663 |
| 32 | 24 | ok | 0.9400 | 0.000651 |

## B2 — cost sensitivity

The 128 result rows reuse completed spike/mapping activity and deterministically rescore costs; this is valid because cost constants cannot affect activity. Collection wall time was 0.77 s. The table reports ranking changes at each width (ascending energy; ties retain the observed numeric order).

| setting | width | energy ranking changed? | changed types |
|---|---:|---|---|
| access-x0.5 | 512 | no | — |
| access-x0.5 | 256 | no | — |
| access-x0.5 | 128 | no | — |
| access-x0.5 | 64 | no | — |
| access-x2 | 512 | no | — |
| access-x2 | 256 | no | — |
| access-x2 | 128 | no | — |
| access-x2 | 64 | no | — |
| network-x0.5 | 512 | no | — |
| network-x0.5 | 256 | no | — |
| network-x0.5 | 128 | no | — |
| network-x0.5 | 64 | no | — |
| network-x2 | 512 | no | — |
| network-x2 | 256 | no | — |
| network-x2 | 128 | no | — |
| network-x2 | 64 | no | — |
| synapse-x0.5 | 512 | no | — |
| synapse-x0.5 | 256 | no | — |
| synapse-x0.5 | 128 | no | — |
| synapse-x0.5 | 64 | no | — |
| synapse-x2 | 512 | no | — |
| synapse-x2 | 256 | no | — |
| synapse-x2 | 128 | no | — |
| synapse-x2 | 64 | no | — |
| update-x0.5 | 512 | no | — |
| update-x0.5 | 256 | no | — |
| update-x0.5 | 128 | no | — |
| update-x0.5 | 64 | no | — |
| update-x2 | 512 | no | — |
| update-x2 | 256 | no | — |
| update-x2 | 128 | no | — |
| update-x2 | 64 | no | — |

## B3 — smaller parametric cores

These are capacity experiments, not claims about a real chip. The CSV gives per-layer core counts, binding limits, and energy for all 112 runs. The observed JSON write span was 2038.40 s (startup before the first write is not captured).

| setting | type | widths whose hidden layers are memory-bound | total-core range |
|---|---|---|---:|
| split-12544bits | LIF | 64, 128, 256, 512 | 3–5 |
| split-12544bits | adLIF | 64, 128, 256, 512 | 3–11 |
| split-12544bits | SiLIF | 64, 128, 256, 512 | 3–11 |
| split-12544bits | CSiLIF | 64, 128, 256, 512 | 3–9 |
| split-25088bits | LIF | 64, 128, 256, 512 | 3–3 |
| split-25088bits | adLIF | 64, 128, 256, 512 | 3–7 |
| split-25088bits | SiLIF | 64, 128, 256, 512 | 3–7 |
| split-25088bits | CSiLIF | 64, 128, 256, 512 | 3–5 |
| split-50176bits | LIF | 64, 128, 256, 512 | 3–3 |
| split-50176bits | adLIF | 64, 128, 256, 512 | 3–5 |
| split-50176bits | SiLIF | 64, 128, 256, 512 | 3–5 |
| split-50176bits | CSiLIF | 64, 128, 256, 512 | 3–3 |
| unified-192kib | LIF | 256, 512 | 3–4 |
| unified-192kib | adLIF | 256, 512 | 3–4 |
| unified-192kib | SiLIF | 256, 512 | 3–4 |
| unified-192kib | CSiLIF | 256, 512 | 3–4 |
| unified-24kib | LIF | 64, 128, 256, 512 | 3–16 |
| unified-24kib | adLIF | 64, 128, 256, 512 | 3–17 |
| unified-24kib | SiLIF | 64, 128, 256, 512 | 3–17 |
| unified-24kib | CSiLIF | 64, 128, 256, 512 | 3–17 |
| unified-48kib | LIF | 64, 128, 256, 512 | 3–9 |
| unified-48kib | adLIF | 64, 128, 256, 512 | 3–9 |
| unified-48kib | SiLIF | 64, 128, 256, 512 | 3–9 |
| unified-48kib | CSiLIF | 64, 128, 256, 512 | 3–9 |
| unified-96kib | LIF | 64, 128, 256, 512 | 3–5 |
| unified-96kib | adLIF | 64, 128, 256, 512 | 3–5 |
| unified-96kib | SiLIF | 64, 128, 256, 512 | 3–5 |
| unified-96kib | CSiLIF | 64, 128, 256, 512 | 3–5 |

## B4 — per-field frontier

The corrected conservative pre-run estimate was 16.72 h, below the 20 h cutoff, so both N=512 and N=128 were run. It uses measured end-to-end 100-sample wall time (not simulator-only time) and charges N=128 at the N=512 rate. Actual frontier wall time was 9.28 h. A collapsed run uses its pre-collapse checkpoint and is flagged; it remains in the raw table but is excluded from means. There were 9 full-test failures in all, including the collapsed pre-collapse run; 8 are among the non-collapsed rows summarized below.

| type | N | non-collapsed seeds | headline accuracy mean ± sd | minimum accuracy mean ± sd | bits range | split-49 capacity range | full failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| LIF | 512 | 3 | 0.8946 ± 0.0005 | 0.8899 ± 0.0026 | 33–35 | 1024–1024 | 0 |
| LIF | 128 | 3 | 0.8766 ± 0.0060 | 0.8545 ± 0.0187 | 29–35 | 1024–1024 | 2 |
| adLIF | 512 | 2 | 0.9293 ± 0.0137 | 0.9181 ± 0.0284 | 89–109 | 460–563 | 1 |
| adLIF | 128 | 3 | 0.9274 ± 0.0033 | 0.9196 ± 0.0211 | 89–115 | 436–563 | 1 |
| SiLIF | 512 | 3 | 0.9125 ± 0.0083 | 0.9012 ± 0.0117 | 61–69 | 727–822 | 2 |
| SiLIF | 128 | 3 | 0.9201 ± 0.0152 | 0.9099 ± 0.0237 | 63–93 | 539–796 | 2 |
| CSiLIF | 512 | 3 | 0.9424 ± 0.0037 | 0.9382 ± 0.0020 | 55–55 | 912–912 | 0 |
| CSiLIF | 128 | 3 | 0.9426 ± 0.0043 | 0.9410 ± 0.0058 | 59–77 | 651–850 | 0 |

### Seed-level final formats and capacities

| type | N | seed | collapsed | one-field minima | final joint widths | bits | split-49 | unified 140 | unified 700 | full tolerance |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---|
| LIF | 512 | 9 | no | alpha:10, bias:6, u:16 | alpha:10, bias:6, u:16 | 33 | 1024 | 1024 | 279 | pass |
| LIF | 512 | 15 | no | alpha:10, bias:8, u:16 | alpha:10, bias:8, u:16 | 35 | 1024 | 1024 | 279 | pass |
| LIF | 512 | 17 | no | alpha:10, bias:8, u:16 | alpha:10, bias:8, u:16 | 35 | 1024 | 1024 | 279 | pass |
| LIF | 128 | 9 | no | alpha:8, bias:6, u:16 | alpha:8, bias:6, u:16 | 31 | 1024 | 1024 | 279 | pass |
| LIF | 128 | 15 | no | alpha:8, bias:6, u:14 | alpha:8, bias:6, u:14 | 29 | 1024 | 1024 | 279 | FAIL |
| LIF | 128 | 17 | no | alpha:8, bias:6, u:16 | alpha:12, bias:6, u:16 | 35 | 1024 | 1024 | 279 | FAIL |
| adLIF | 512 | 9 | yes (pre-collapse) | a:6, alpha:8, b:6, beta:12, bias:12, u:32, w:32 | a:6, alpha:8, b:6, beta:24, bias:16, u:32, w:32 | 125 | 401 | 1024 | 274 | FAIL |
| adLIF | 512 | 15 | no | a:6, alpha:10, b:6, beta:10, bias:10, u:32, w:32 | a:6, alpha:12, b:6, beta:10, bias:10, u:32, w:32 | 109 | 460 | 1024 | 275 | pass |
| adLIF | 512 | 17 | no | a:6, alpha:8, b:6, beta:10, bias:8, u:24, w:24 | a:6, alpha:10, b:6, beta:10, bias:8, u:24, w:24 | 89 | 563 | 1024 | 276 | FAIL |
| adLIF | 128 | 9 | no | a:6, alpha:8, b:6, beta:8, bias:8, u:24, w:32 | a:6, alpha:8, b:6, beta:8, bias:8, u:24, w:32 | 93 | 539 | 1024 | 276 | FAIL |
| adLIF | 128 | 15 | no | a:6, alpha:10, b:6, beta:10, bias:8, u:24, w:24 | a:6, alpha:10, b:6, beta:10, bias:8, u:24, w:24 | 89 | 563 | 1024 | 276 | pass |
| adLIF | 128 | 17 | no | a:6, alpha:10, b:6, beta:14, bias:10, u:32, w:32 | a:10, alpha:10, b:6, beta:14, bias:10, u:32, w:32 | 115 | 436 | 1024 | 275 | pass |
| SiLIF | 512 | 9 | no | a:8, alpha:6, b:6, beta:8, bias:6, u:12, w:14 | a:8, alpha:6, b:6, beta:8, bias:6, u:12, w:14 | 61 | 822 | 1024 | 277 | FAIL |
| SiLIF | 512 | 15 | no | a:8, alpha:6, b:6, beta:6, bias:6, u:12, w:14 | a:8, alpha:8, b:6, beta:6, bias:6, u:12, w:14 | 61 | 822 | 1024 | 277 | FAIL |
| SiLIF | 512 | 17 | no | a:8, alpha:10, b:6, beta:10, bias:6, u:14, w:14 | a:8, alpha:10, b:6, beta:10, bias:6, u:14, w:14 | 69 | 727 | 1024 | 277 | pass |
| SiLIF | 128 | 9 | no | a:12, alpha:6, b:6, beta:8, bias:6, u:14, w:16 | a:14, alpha:6, b:6, beta:8, bias:6, u:14, w:16 | 71 | 706 | 1024 | 277 | FAIL |
| SiLIF | 128 | 15 | no | a:12, alpha:14, b:6, beta:10, bias:10, u:16, w:16 | a:20, alpha:14, b:6, beta:10, bias:10, u:16, w:16 | 93 | 539 | 1024 | 276 | pass |
| SiLIF | 128 | 17 | no | a:8, alpha:6, b:6, beta:8, bias:6, u:12, w:14 | a:8, alpha:8, b:6, beta:8, bias:6, u:12, w:14 | 63 | 796 | 1024 | 277 | FAIL |
| CSiLIF | 512 | 9 | no | alpha_imag:6, alpha_real:8, b:6, bias:6, u_imag:14, u_real:12 | alpha_imag:8, alpha_real:8, b:6, bias:6, u_imag:14, u_real:12 | 55 | 912 | 1024 | 278 | pass |
| CSiLIF | 512 | 15 | no | alpha_imag:6, alpha_real:10, b:6, bias:6, u_imag:14, u_real:12 | alpha_imag:6, alpha_real:10, b:6, bias:6, u_imag:14, u_real:12 | 55 | 912 | 1024 | 278 | pass |
| CSiLIF | 512 | 17 | no | alpha_imag:8, alpha_real:8, b:6, bias:6, u_imag:14, u_real:12 | alpha_imag:8, alpha_real:8, b:6, bias:6, u_imag:14, u_real:12 | 55 | 912 | 1024 | 278 | pass |
| CSiLIF | 128 | 9 | no | alpha_imag:12, alpha_real:12, b:8, bias:10, u_imag:16, u_real:16 | alpha_imag:14, alpha_real:12, b:8, bias:10, u_imag:16, u_real:16 | 77 | 651 | 1024 | 277 | pass |
| CSiLIF | 128 | 15 | no | alpha_imag:8, alpha_real:12, b:6, bias:6, u_imag:14, u_real:12 | alpha_imag:8, alpha_real:12, b:6, bias:6, u_imag:14, u_real:12 | 59 | 850 | 1024 | 277 | pass |
| CSiLIF | 128 | 17 | no | alpha_imag:8, alpha_real:10, b:6, bias:8, u_imag:14, u_real:14 | alpha_imag:8, alpha_real:10, b:6, bias:8, u_imag:14, u_real:14 | 61 | 822 | 1024 | 277 | pass |

### Capacity ranking changes

Ranking uses mean neurons/core across non-collapsed seeds for the minimum formats. Equal capacities are shown as ties.

| N | mode | headline order | minimum order | changed? |
|---:|---|---|---|---|
| 512 | split-49 | LIF > CSiLIF > adLIF = SiLIF | LIF > CSiLIF > SiLIF > adLIF | yes |
| 512 | unified fan-in 140 | LIF = adLIF = SiLIF = CSiLIF | LIF = adLIF = SiLIF = CSiLIF | no |
| 512 | unified fan-in 700 | LIF > CSiLIF > adLIF = SiLIF | LIF > CSiLIF > SiLIF > adLIF | yes |
| 128 | split-49 | LIF > CSiLIF > adLIF = SiLIF | LIF > CSiLIF > SiLIF > adLIF | yes |
| 128 | unified fan-in 140 | LIF = adLIF = SiLIF = CSiLIF | LIF = adLIF = SiLIF = CSiLIF | no |
| 128 | unified fan-in 700 | LIF > CSiLIF > adLIF = SiLIF | LIF > CSiLIF > SiLIF > adLIF | yes |

## Verification, mutations, and limitations

- `cmake --build build -j 8`: passed.
- `pytest -q icons/sweep/test_sweep.py`: 17 passed in 4.87 s.
- `ctest --test-dir build --output-on-failure`: 170/170 passed in 3.29 s.
- Field mutation: changing the fixed spike overhead from 1 to 2 was caught by `test_headline_field_decomposition_reproduces_p3_constants` (`50 != 49`).
- Scale mutations: forcing all supplied factors back to 1 made all four access/update/synapse/network parameterized cases fail because their target YAML constant did not change.
- Core mutations: ignoring the unified override was caught by the analytic binding test (`278` instead of the 24 KiB capacity); ignoring the split override was caught as `50176 != 12544` bits. All mutations were reverted before the passing suites above.
- The initial long frontier process used the pre-fix in-memory post-run control flow and exited with `NameError: common` only after all 48 full outputs and the manifest were atomically written. The corrected driver then resumed without recomputation, refreshed the end-to-end timing estimate, accumulated 0.52 s of resume time, and exited zero.
- Exact fixed-reference spike agreement was confirmed for LIF, adLIF, and SiLIF field overrides. C-SiLIF at its reduced mixed widths responds to every field but its independent Python fixed reference did not reproduce the compiled plugin spike train; those reduced-width C-SiLIF spike-level reference results remain unverified. The compiled plugin results and full-test tolerance checks are the reported authority.
- Candidate formats that cannot represent required integer ranges are retained as failed-with-reason JSONs. Full-test failures, if any, are shown above and remain in the CSV rather than being hidden.

## Reproduction commands

All commands were prefixed with `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=build:.`.

```text
python3 icons/sweep/run_sweep.py --results icons/sweep/results-bits-extra run --sample-ids icons/sweep/sample_ids.json --name adLIF-N512-s15 --bit-sweep --jobs 8
python3 icons/sweep/frontier_experiments.py sensitivity
python3 icons/sweep/frontier_experiments.py cores --jobs 8
python3 icons/sweep/frontier_experiments.py frontier --jobs 8
python3 icons/sweep/summarize_frontier.py
```
