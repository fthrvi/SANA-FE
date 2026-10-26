# Frontier full-test repair

Every non-collapsed seed-level frontier format now meets full-test accuracy ≥ its own headline full-test accuracy − 1 percentage point. The collapsed adLIF N512 seed 9 pre-collapse checkpoint was not repaired under the amendment: its last measured ordered step is retained, still fails tolerance, and remains excluded from summary means.

## Timing and execution order

Before starting, the conservative estimate was 22.43 parallel hours (179.48 CPU-hours): each failing row's measured full-test wall time multiplied by every possible remaining one-step raise to headline, divided by eight workers. Because that exceeded 12 hours, N512 was completed before N128. The earlier worker's N512 JSON write span was 6.16 hours; startup before its first write is not captured. The amendment-resume driver invocations recorded 3.02 wall-hours.

Repair-rule counts over the nine originally failing rows: `collapsed_not_repaired`=1, `headline_fallback`=2, `ordered_raise`=4, `state_at_headline`=2. The cap is six ordered raises; a failed capped walk gets one state-at-headline trial, then reuses the existing full-headline result if that trial also fails.

The collapsed row is outside that repair walk. Its already-completed pre-amendment JSONs through ordered step 10 were adopted without recomputation, and its highest measured step is reported as `collapsed_not_repaired`.

## Repaired full-test frontier

Means and sample standard deviations exclude the one collapsed pre-collapse checkpoint.

| type | N | seeds | headline full accuracy | repaired-minimum full accuracy | neuron bits | split-49 neurons/core | unified 140 | unified 700 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LIF | 512 | 3 | 0.8946 ± 0.0005 | 0.8899 ± 0.0026 | 33–35 | 1024 | 1024 | 279 |
| LIF | 128 | 3 | 0.8766 ± 0.0060 | 0.8777 ± 0.0027 | 31–61 | 822–1024 | 1024 | 277–279 |
| adLIF | 512 | 2 | 0.9293 ± 0.0137 | 0.9311 ± 0.0100 | 109–119 | 421–460 | 1024 | 275 |
| adLIF | 128 | 3 | 0.9274 ± 0.0033 | 0.9305 ± 0.0061 | 89–185 | 271–563 | 1024 | 271–276 |
| SiLIF | 512 | 3 | 0.9125 ± 0.0083 | 0.9068 ± 0.0062 | 63–69 | 727–796 | 1024 | 277 |
| SiLIF | 128 | 3 | 0.9201 ± 0.0152 | 0.9177 ± 0.0188 | 73–185 | 271–687 | 1024 | 271–277 |
| CSiLIF | 512 | 3 | 0.9424 ± 0.0037 | 0.9382 ± 0.0020 | 55 | 912 | 1024 | 278 |
| CSiLIF | 128 | 3 | 0.9426 ± 0.0043 | 0.9410 ± 0.0058 | 59–77 | 651–850 | 1024 | 277 |

### Seed-level final formats

| type | N | seed | collapsed | final fields | bits | split-49 | repair steps | repair rule | headline | final | threshold | pass? |
|---|---:|---:|---|---|---:|---:|---:|---|---:|---:|---:|---|
| LIF | 512 | 9 | no | alpha:10, bias:6, u:16 | 33 | 1024 | 0 | already_passed | 0.8949 | 0.8869 | 0.8849 | True |
| LIF | 512 | 15 | no | alpha:10, bias:8, u:16 | 35 | 1024 | 0 | already_passed | 0.8940 | 0.8913 | 0.8840 | True |
| LIF | 512 | 17 | no | alpha:10, bias:8, u:16 | 35 | 1024 | 0 | already_passed | 0.8949 | 0.8913 | 0.8849 | True |
| LIF | 128 | 9 | no | alpha:8, bias:6, u:16 | 31 | 1024 | 0 | already_passed | 0.8825 | 0.8759 | 0.8725 | True |
| LIF | 128 | 15 | no | alpha:8, bias:20, u:32 | 61 | 822 | 7 | state_at_headline | 0.8768 | 0.8807 | 0.8668 | True |
| LIF | 128 | 17 | no | alpha:12, bias:8, u:16 | 37 | 1024 | 1 | ordered_raise | 0.8706 | 0.8763 | 0.8606 | True |
| adLIF | 512 | 9 | yes (pre-collapse) | a:8, alpha:8, b:24, beta:24, bias:24, u:32, w:32 | 153 | 327 | 10 | collapsed_not_repaired | 0.8414 | 0.8202 | 0.8314 | False |
| adLIF | 512 | 15 | no | a:6, alpha:12, b:6, beta:10, bias:10, u:32, w:32 | 109 | 460 | 0 | already_passed | 0.9390 | 0.9382 | 0.9290 | True |
| adLIF | 512 | 17 | no | a:6, alpha:24, b:6, beta:10, bias:8, u:32, w:32 | 119 | 421 | 7 | state_at_headline | 0.9196 | 0.9240 | 0.9096 | True |
| adLIF | 128 | 9 | no | a:24, alpha:24, b:24, beta:24, bias:24, u:32, w:32 | 185 | 271 | 7 | headline_fallback | 0.9289 | 0.9289 | 0.9189 | True |
| adLIF | 128 | 15 | no | a:6, alpha:10, b:6, beta:10, bias:8, u:24, w:24 | 89 | 563 | 0 | already_passed | 0.9298 | 0.9373 | 0.9198 | True |
| adLIF | 128 | 17 | no | a:10, alpha:10, b:6, beta:14, bias:10, u:32, w:32 | 115 | 436 | 0 | already_passed | 0.9236 | 0.9254 | 0.9136 | True |
| SiLIF | 512 | 9 | no | a:8, alpha:6, b:8, beta:8, bias:6, u:12, w:14 | 63 | 796 | 1 | ordered_raise | 0.9192 | 0.9130 | 0.9092 | True |
| SiLIF | 512 | 15 | no | a:8, alpha:8, b:6, beta:8, bias:6, u:12, w:14 | 63 | 796 | 1 | ordered_raise | 0.9033 | 0.9006 | 0.8933 | True |
| SiLIF | 512 | 17 | no | a:8, alpha:10, b:6, beta:10, bias:6, u:14, w:14 | 69 | 727 | 0 | already_passed | 0.9152 | 0.9068 | 0.9052 | True |
| SiLIF | 128 | 9 | no | a:14, alpha:6, b:6, beta:8, bias:6, u:16, w:16 | 73 | 687 | 1 | ordered_raise | 0.9072 | 0.8997 | 0.8972 | True |
| SiLIF | 128 | 15 | no | a:20, alpha:14, b:6, beta:10, bias:10, u:16, w:16 | 93 | 539 | 0 | already_passed | 0.9368 | 0.9373 | 0.9268 | True |
| SiLIF | 128 | 17 | no | a:24, alpha:24, b:24, beta:24, bias:24, u:32, w:32 | 185 | 271 | 7 | headline_fallback | 0.9161 | 0.9161 | 0.9061 | True |
| CSiLIF | 512 | 9 | no | alpha_imag:8, alpha_real:8, b:6, bias:6, u_imag:14, u_real:12 | 55 | 912 | 0 | already_passed | 0.9395 | 0.9364 | 0.9295 | True |
| CSiLIF | 512 | 15 | no | alpha_imag:6, alpha_real:10, b:6, bias:6, u_imag:14, u_real:12 | 55 | 912 | 0 | already_passed | 0.9413 | 0.9377 | 0.9313 | True |
| CSiLIF | 512 | 17 | no | alpha_imag:8, alpha_real:8, b:6, bias:6, u_imag:14, u_real:12 | 55 | 912 | 0 | already_passed | 0.9466 | 0.9404 | 0.9366 | True |
| CSiLIF | 128 | 9 | no | alpha_imag:14, alpha_real:12, b:8, bias:10, u_imag:16, u_real:16 | 77 | 651 | 0 | already_passed | 0.9474 | 0.9461 | 0.9374 | True |
| CSiLIF | 128 | 15 | no | alpha_imag:8, alpha_real:12, b:6, bias:6, u_imag:14, u_real:12 | 59 | 850 | 0 | already_passed | 0.9395 | 0.9421 | 0.9295 | True |
| CSiLIF | 128 | 17 | no | alpha_imag:8, alpha_real:10, b:6, bias:8, u_imag:14, u_real:14 | 61 | 822 | 0 | already_passed | 0.9408 | 0.9346 | 0.9308 | True |

### Split-49 capacity ranking

Ranking uses the mean seed-level integer capacity over non-collapsed seeds.

| N | ranking | target ordering retained? |
|---:|---|---|
| 512 | LIF > CSiLIF > SiLIF > adLIF | yes |
| 128 | LIF > CSiLIF > SiLIF > adLIF | yes |

## C-SiLIF reduced-width reference mismatch

The Python reference was wrong; the compiled plugin was correct. `icons/sweep/run_sweep.py` constructed a `FixedPointConfig` containing all mixed-width overrides, but `_reference_forward` passed only the global 32-bit state and 24-bit parameter values into `CSiLIFReference.forward`. That method then constructed a new global-width config, discarding the overrides. The fix passes the complete config through `icons/reference.py` into `_fixed_hidden`; `accuracy` now does the same.

On C-SiLIF N512 seed 9, sample 0, the first configuration divergence was `u_real.total_bits`: legacy reference 32, plugin 12. Comparing spikes in timestep/layer/neuron order, the first runtime divergence followed 159 equal values at layer 0, zero-based timestep 0, neuron 159: legacy reference `true`, plugin `false`. After the fix, both hidden layers match exactly: 256,000/256,000 spike values, Jaccard 1.0, and no first divergence. Evidence is in `results-frontier-repair/csilif-diagnostic/diagnostic.json`.

Cause and fix locations: `icons/sweep/run_sweep.py:1266` (`_reference_forward`) and `icons/reference.py:668` (`CSiLIFReference.forward`, class begins at line 331). Because this was reference-only, no compiled C-SiLIF frontier result depended on the bug and the conditional C-SiLIF rerun/ctest requirement did not apply.

## Verification

- `pytest -q icons/sweep/test_sweep.py`: 20/20 passed in 4.61 s.
- `ctest --test-dir build --output-on-failure`: 170/170 passed in 2.69 s.
- `cmake --build build -j 8`: passed.
- Added a regression test proving mixed C-SiLIF field widths survive the sweep-to-reference call boundary.
- Every non-collapsed row in `frontier-repaired.csv` has `full_tolerance_pass=True`; the sole false row is the explicitly unrepaired collapsed checkpoint. Result JSONs preserve every measured raise with fields, derived neuron bits, accuracy, and reuse provenance.

## Reproduction commands

All experiment and test commands used `CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=build:.` and no more than eight workers.

```text
python3 icons/sweep/frontier_repair.py estimate --jobs 8
python3 icons/sweep/frontier_repair.py csilif-diagnostic
setsid nohup env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=build:. python3 icons/sweep/frontier_repair.py repair --width 512 --jobs 8 > icons/sweep/results-frontier-repair/logs/repair-N512-amendment.log 2>&1 < /dev/null
setsid nohup env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=build:. python3 icons/sweep/frontier_repair.py repair --width 128 --jobs 8 > icons/sweep/results-frontier-repair/logs/repair-N128-amendment.log 2>&1 < /dev/null
python3 icons/sweep/frontier_repair.py repair --width 512 --jobs 8  # no-run adoption of pre-existing collapsed JSONs
cmake --build build -j 8
pytest -q --basetemp=/tmp/frontier-repair-pytest-final-20261026 icons/sweep/test_sweep.py
ctest --test-dir build --output-on-failure
python3 icons/sweep/summarize_frontier_repair.py
```

## Unverified

Nothing remains unverified within the requested scope.
