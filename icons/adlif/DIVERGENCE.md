# Trained adLIF state divergence

## Result

The guard is correct: all three N512 checkpoints contain genuinely unstable
adLIF modes, and the unchanged `1e6` default preflight must continue to refuse
them.  The float classifier nevertheless works because the spike threshold
collapses the unbounded state into a stable binary code.  After the first
excursion, every divergent neuron/sample pair observed on the full SHD test
set was either always firing or never firing; none alternated.  Those binary
codes are useful: forcing every divergent neuron's output to zero reduces the
float64 accuracy to 35.78%, 49.34%, and 48.72% for seeds 9, 15, and 17.

An explicitly selected `--overflow saturate` mode now measures
chip-realistic fixed arithmetic without weakening the default refusal.  With
24-bit parameters, 32-bit saturating state retains 84.14%, 93.90%, and 91.96%
accuracy.  A 24-bit state is checkpoint-dependent (79.55%, 88.83%, 90.11%).
A 16-bit state destroys accuracy (6.54%, 14.93%, 11.31%).  Thus these models
are plausible on a 32-bit saturating implementation, not on the tested
16-bit implementation.  This is a fixed-point soma-model result, not physical
silicon validation.

The complete per-neuron records and operation-level saturation counters are
in `icons/adlif/results/divergence_*.json`.

| Seed | Epoch | Checkpoint SHA-256 |
|---:|---:|---|
| 9 | 9 | `d6327fcf96a1047795f4d020e787d90cff567d82b3b05720aedc2914cde31c0e` |
| 15 | 55 | `22b2381023e7714c0da7492834719356ba90ac78bdf8f859db2e86454bd89d18` |
| 17 | 81 | `2eed553f68fd7c76866676e732c2041ce6684f5277bd1c5196a5066b2552880e` |

## Why the state diverges

Ignoring bounded input and reset terms, one neuron has the homogeneous
recurrence

```text
[w_t]   [ beta              a                 ] [w_(t-1)]
[u_t] = [-(1-alpha) beta    alpha-(1-alpha) a ] [u_(t-1)].
```

Its determinant is `alpha*beta` and its trace is
`alpha + beta - (1-alpha)*a`.  The larger eigenvalue exceeds one when
`a < beta - 1`.  The effective beta range is 0.967216–0.991701, so a negative
coupling below about -0.033 to -0.0083 is unstable.  Every observed divergent
neuron satisfies this condition.  The condition identifies more unstable
modes than cross `1e6` within a 250-step sample, as expected:

| Seed | Layer | `a < beta-1` | Crossed `1e6` |
|---:|---:|---:|---:|
| 9 | 0 | 247 | 207 |
| 9 | 1 | 251 | 206 |
| 15 | 0 | 257 | 233 |
| 15 | 1 | 259 | 224 |
| 17 | 0 | 287 | 261 |
| 17 | 1 | 256 | 219 |

The hard threshold explains the apparently contradictory accuracy.  A state
running toward positive infinity emits one on every later step; a state
running negative emits zero.  Even float32 infinities therefore produce
finite Boolean spikes (`+inf > 1`, `-inf <= 1`).  No NaNs reached a hidden
state or readout.  The downstream layer and readout consume the binary spike
pattern, not the state magnitude.

## Full-test divergence census

This census uses float64, zero initial state, all 2,264 SHD test samples, and
the unchanged `1e6` criterion.  `Always`, `never`, and `mixed` classify all
post-excursion decisions for a neuron across the test set.  Every `mixed`
neuron was sample-dependent—some sample traces became always-on and others
always-off.  There were zero alternating or temporally mixed post-excursion
sample traces.

| Seed | Layer | Divergent | `u` | `w` | First step range | Max `|u|` | Max `|w|` | Always / never / mixed | Mean firing rate of divergent neurons |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 0 | 207/512 | 207 | 207 | 37–220 | 8.248e37 | 1.926e38 | 52 / 96 / 59 | 0.398485 |
| 9 | 1 | 206/512 | 205 | 206 | 34–243 | 3.019e38 | 7.052e38 | 31 / 173 / 2 | 0.152204 |
| 15 | 0 | 233/512 | 231 | 233 | 34–249 | 2.578e38 | 6.022e38 | 68 / 89 / 76 | 0.457915 |
| 15 | 1 | 224/512 | 221 | 224 | 34–246 | 2.479e38 | 5.790e38 | 10 / 212 / 2 | 0.050574 |
| 17 | 0 | 261/512 | 261 | 261 | 35–233 | 2.219e38 | 5.183e38 | 71 / 110 / 80 | 0.412329 |
| 17 | 1 | 219/512 | 217 | 219 | 34–244 | 3.237e38 | 7.560e38 | 15 / 204 / 0 | 0.068867 |

The JSON records each divergent neuron's ID, `a`, `b`, `alpha`, `beta`, first
sample/timestep/state to cross the bound, both maxima, full firing rate,
post-excursion firing rate and behavior, and non-finite flags.  Parameter
ranges are summarized here:

| Seed | Layer | `a` range | `a=-1` | `b` range | `b=0` / `b=2` | alpha range | beta range |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 0 | -1.0…-0.091162 | 101 | 0…2 | 90 / 31 | 0.818731…0.960789 | 0.967216…0.991701 |
| 9 | 1 | -1.0…-0.083938 | 32 | 0…2 | 49 / 24 | 0.818731…0.960789 | 0.967216…0.991701 |
| 15 | 0 | -1.0…-0.088941 | 179 | 0…2 | 151 / 48 | 0.818731…0.960789 | 0.967216…0.991701 |
| 15 | 1 | -1.0…-0.113635 | 31 | 0…2 | 63 / 33 | 0.818731…0.960789 | 0.967216…0.991701 |
| 17 | 0 | -1.0…-0.083134 | 222 | 0…2 | 165 / 69 | 0.818731…0.960789 | 0.967216…0.991701 |
| 17 | 1 | -1.0…-0.082853 | 37 | 0…2 | 72 / 32 | 0.818731…0.960789 | 0.967216…0.991701 |

## Float accuracy and non-finite states

The original float32 random-init column is a deterministic fresh replay of
the pinned `torch.rand` initialization, seeded with the checkpoint's training
seed.  It is bit-for-bit equal to the pinned ORIGINAL class for the same RNG
state.  The exact post-training RNG state and shuffled loader order were not
archived, so it should not be expected to equal `run.json` exactly.  The
float32 zero-init column uses the same ORIGINAL equations with all four random
state initializers replaced by zero.  Float64 is the independent folded-BN,
zero-init reference.

| Seed | `run.json` | float32 `torch.rand` | float32 zero | float64 zero | float32 inf? | float64 inf/nan? |
|---:|---:|---:|---:|---:|---|---|
| 9 | 85.4403% | 85.4240% | 84.1873% | 83.8339% | yes | no / no |
| 15 | 93.6316% | 93.2420% | 93.6837% | 93.7721% | yes | no / no |
| 17 | 92.0257% | 91.8728% | 92.4912% | 92.5795% | yes | no / no |

No float32 path produced a NaN, and every readout probability remained
finite.  The counts below are occurrences of infinity in `u`; the matching
`w` counts are identical.

| Seed | Random-init inf `u`, L0 / L1 | Zero-init inf `u`, L0 / L1 |
|---:|---:|---:|
| 9 | 1 / 14,627 | 0 / 12,338 |
| 15 | 1,272 / 7,214 | 819 / 4,417 |
| 17 | 3,639 / 13,021 | 2,429 / 12,810 |

## Explicit saturating fixed point

`--overflow` defaults to `refuse`.  On an unstable checkpoint that mode exits
nonzero after the unchanged 30-sample/`1e6` preflight and does not write a
report.  `--overflow saturate` runs the labelled experiment.

Auto-range uses the **maximum**, not a percentile, of `|u|` or `|w|` among
non-divergent neurons on the first 64 SHD TRAIN samples.  It excludes the
union of full-test divergent neurons and any additional calibration neuron
crossing `1e6`.  The maxima are 773,510 (s9), 854,302 (s15), and 781,248
(s17), which require 21 integer-magnitude bits under the existing one-headroom
bit rule.  Therefore:

- 32-bit state is Q21.10 and 24-bit state is Q21.2.
- 16 bits cannot represent the measured auto-range; it is explicitly capped
  at Q15.0, and each report marks `auto_range_truncation.state=true`.
- Parameters remain 24 bits.  Drive, decay, coupling, gain, and bias formats
  are independently auto-ranged and recorded in each JSON report.

Accuracy and saturation-event counts are:

| Seed | State bits | Saturating accuracy | Forced zero | Forced float64 pattern | Divergent saturation events | Other saturation events |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 16 | 6.5371% | 9.1873% | 9.8057% | 167,602,748 | 288,853 |
| 9 | 24 | 79.5495% | 26.3251% | 82.2880% | 195,899,473 | 155,947 |
| 9 | 32 | 84.1431% | 35.5124% | 83.4364% | 212,756,148 | 0 |
| 15 | 16 | 14.9293% | 18.1979% | 16.2986% | 231,206,542 | 306,820 |
| 15 | 24 | 88.8251% | 40.2385% | 88.8251% | 273,459,433 | 183,025 |
| 15 | 32 | 93.9046% | 49.3375% | 93.9488% | 296,415,164 | 0 |
| 17 | 16 | 11.3074% | 12.8534% | 15.0618% | 251,556,407 | 9,152 |
| 17 | 24 | 90.1060% | 50.3534% | 89.5760% | 288,613,515 | 110 |
| 17 | 32 | 91.9611% | 48.9399% | 92.5353% | 310,225,053 | 0 |

A saturation event is one out-of-range value at an integer quantize/clamp
operation; multiple operations in one neuron/timestep can each count.  The
JSON separates every operation and layer as well as divergent versus other
neurons.  At 32 bits, all events are confined to neurons identified as
divergent by the full-test float64 census.

Replacing only the divergent fixed spikes with their float64 pattern restores
near-float accuracy at 32 bits.  Conversely, forcing them to zero is strongly
destructive.  The pure float64 zero-output ablation is 35.7774% (s9), 49.3375%
(s15), and 48.7191% (s17).  These results show that classification depends on
the divergent neurons' saturated binary outputs, not on preserving enormous
state magnitudes.

## Width dependence

The requested archive glob found adLIF-N256-s9 and all three adLIF-N128
checkpoints.  The N128 directories contain no `run.json`; their checkpoints
were still usable for the census.  Divergence affects a similar fraction at
every tested width, so it is not N512-specific.

| Width | Seed | Layer 0 divergent | Layer 1 divergent | float64 zero accuracy |
|---:|---:|---:|---:|---:|
| 512 | 9 | 207/512 (40.43%) | 206/512 (40.23%) | 83.8339% |
| 256 | 9 | 100/256 (39.06%) | 94/256 (36.72%) | 93.6396% |
| 128 | 9 | 50/128 (39.06%) | 41/128 (32.03%) | 92.2261% |
| 128 | 15 | 54/128 (42.19%) | 49/128 (38.28%) | 91.1219% |
| 128 | 17 | 55/128 (42.97%) | 39/128 (30.47%) | 90.9452% |

## Exact commands

All commands were offline and CPU-only.  The three full N512 commands differed
only in seed and report name:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/divergence.py \
  --checkpoint <icons-archive>/runs/adLIF-N512-s9/checkpoints/best_model.pth \
  --overflow saturate --batch-size 128 --calibration-samples 64 \
  --state-bits 16 24 32 --param-bits 24 \
  --report icons/adlif/results/divergence_n512_s9.json

env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/divergence.py \
  --checkpoint <icons-archive>/runs/adLIF-N512-s15/checkpoints/best_model.pth \
  --overflow saturate --batch-size 128 --calibration-samples 64 \
  --state-bits 16 24 32 --param-bits 24 \
  --report icons/adlif/results/divergence_n512_s15.json

env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/divergence.py \
  --checkpoint <icons-archive>/runs/adLIF-N512-s17/checkpoints/best_model.pth \
  --overflow saturate --batch-size 128 --calibration-samples 64 \
  --state-bits 16 24 32 --param-bits 24 \
  --report icons/adlif/results/divergence_n512_s17.json
```

The width census commands were:

```bash
env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
  HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/divergence.py \
  --checkpoint <icons-archive>/runs/adLIF-N256-s9/checkpoints/best_model.pth \
  --overflow saturate --census-only --batch-size 128 \
  --report icons/adlif/results/divergence_n256_s9.json

for seed in 9 15 17; do
  env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
    HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
    python icons/adlif/divergence.py \
    --checkpoint "<icons-archive>/runs/adLIF-N128-s${seed}/checkpoints/best_model.pth" \
    --overflow saturate --census-only --batch-size 128 \
    --report "icons/adlif/results/divergence_n128_s${seed}.json"
done
```

Default-refusal check:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  python icons/adlif/divergence.py \
  --checkpoint <icons-archive>/runs/adLIF-N512-s9/checkpoints/best_model.pth \
  --samples 1 --batch-size 1 --report /tmp/should-not-exist.json
```

It exited 1 with `unstable checkpoint refused by unchanged 1e6 preflight` and
did not create the report.

Regression tests:

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  /usr/bin/python3 -m pytest -q \
  icons/adlif/test_divergence.py icons/adlif/test_autorange.py
```

Observed: `8 passed in 4.79s`.
