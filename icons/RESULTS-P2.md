# P2-FIX results — C-SiLIF fixed-point representation repair

## Outcome

P2-FIX is implemented in commits `ef7b2a7` and `a38f575` on
`icons/silif-soma`.
The fixed implementation now uses separate signed Q formats for state,
alpha/decay, gain `b`, and folded bias. The generous configuration represents
the trained network without parameter clipping and passed the new correctness
and quality gates. The full raw reports are:

- `icons/results/spike_match_report.json`
- `icons/results/fixed_sweep_report.json`

All Python commands below ran with GPU visibility blanked and a temporary
`HOME`. No downloads or model servers were used.

## What changed

- `icons/reference.py` and `plugins/silif_family.cpp` now implement the same
  per-class Q formats. An `N`-bit signed format has one sign bit, a configurable
  number of integer magnitude bits, and the remaining fractional bits.
  Conversion and multiply rescaling round to nearest with ties away from zero;
  every named state operation saturates.
- The generous format is:

  | Class | Q format | Representable range | Quantum |
  |---|---:|---:|---:|
  | state | signed Q8.23 (32 total) | `[-256, 255.9999998808]` | `1.1920928955e-7` |
  | alpha real/imag | signed Q0.23 (24 total) | `[-1, 0.9999998808]` | `1.1920928955e-7` |
  | gain `b` | signed Q1.22 (24 total) | `[-2, 1.9999997616]` | `2.3841857910e-7` |
  | folded bias | signed Q2.21 (24 total) | `[-4, 3.9999995232]` | `4.7683715820e-7` |

  These ranges cover the trained parameter extrema: `|alpha| <= 0.995939`,
  `b` in `[-0.147471, 1.212242]`, and folded bias in
  `[-2.351112, 2.948987]`. The full-test generous run recorded zero parameter,
  input, conversion, or state-operation saturations.
- `state_bits`, `param_bits`, `state_int_bits`, `alpha_int_bits`,
  `gain_int_bits`, and `bias_int_bits` are architecture attributes. Synaptic
  weights remain double values; the accumulated incoming current is quantized
  to the state format. Stored soma parameters are derived alpha real/imag,
  trained gain `b`, and folded bias.
- `icons/fixed_sweep.py` performs one double pass and the two five-point fixed
  sweeps over the full test set, reporting task accuracy, fixed-vs-double hidden
  spikes and argmax, Q formats, and saturation counts.
- `icons/spike_match.py` now reports both plugin-vs-matching-reference
  correctness and fixed-vs-double network quality for every fixed run.
- Graded inputs carry an explicit global `source_id`. The shared grade registry
  is mutex protected, and ownership checks reject two live chips claiming the
  same IDs. The plugin no longer assumes unit-local input addresses are global
  neuron IDs.

Incremental build command:

```bash
/usr/bin/cmake --build build -j 8
```

The plugin rebuilt and linked successfully. `python -m py_compile` also
completed for all four Python tools. `ctest --test-dir build` reported that this
build configuration contains no registered CTest tests.

## Gate results

### G0 — PASS: stock DVS regression

Command:

```bash
./build/sim arch/loihi.yaml snn/dvs.yaml 1000
```

Observed exactly:

- total energy: `3.003142e-03 J`
- simulated time: `1.893818e-02 s`

### G1 — PASS: BN fold and initialization investigation

Command:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/reference.py \
  --bn-check --accuracy --original-float32-accuracy --batch-size 128
```

Observed:

- BN folded-vs-unfolded maximum absolute difference:
  `1.5987211554602254e-14` (limit `1e-9`).
- float64 zero init: `2138/2264 = 94.43462897526501%`.
- float64 seeded random init: `2145/2264 = 94.74381625441696%`.
- unchanged pinned classes in float32 eval, using their own random
  initialization with seed reset immediately before evaluation:
  `2144/2264 = 94.69964664310955%` sample-weighted; the pinned evaluator's
  mean-of-batch-accuracies metric is `94.65356691919193%`.

The earlier `94.43%` value was the deliberate zero-init float64 inference path,
not the original evaluation path. The recorded `94.80%` is `0.1464 pp` from
this rerun under the pinned evaluator's metric. The remaining difference
is expected from upstream evaluation nondeterminism: both hidden layers and the
readout call `torch.rand` on every batch, so the result depends on the RNG state
left by model construction/training and on batching. The checkpoint therefore
does not have one deterministic rand-init accuracy. Zero init remains the
deterministic hardware/reference contract.

### G2 — PASS: double plugin correctness

Command:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/spike_match.py \
  --samples 100 --mode double \
  --report icons/results/spike_match_report.json
```

Observed on samples 0–99:

- hidden layer 0: `12,800,000/12,800,000 = 100%`
- hidden layer 1: `12,800,000/12,800,000 = 100%`
- combined: `25,600,000/25,600,000 = 100%`
- readout argmax: `100/100 = 100%`
- total report time: `199.8817268630 s`

### G3a — PASS: plugin equals fixed reference

Command:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/spike_match.py \
  --samples 100 --mode fixed --state-bits 32 --param-bits 24 \
  --report icons/results/spike_match_report.json
```

Observed on samples 0–99:

- plugin-vs-fixed-reference hidden spikes:
  `25,600,000/25,600,000 = 100%`
- plugin-vs-fixed-reference readout argmax: `100/100 = 100%`
- fixed-vs-double hidden spikes:
  `25,586,867/25,600,000 = 99.94869921875%`
- fixed-vs-double readout argmax: `100/100 = 100%`
- total report time: `223.1515813290 s`

### G3b — PASS: generous format represents the trained network

Command:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/fixed_sweep.py \
  --batch-size 64 --report icons/results/fixed_sweep_report.json
```

Full test set, state 32 / params 24:

- fixed-vs-double hidden spikes:
  `99.96947017170936%` (required `>= 99.5%`)
- fixed-vs-double argmax:
  `2263/2264 = 99.95583038869258%`
- fixed task accuracy:
  `2137/2264 = 94.3904593639576%`
- double zero-init task accuracy:
  `2138/2264 = 94.43462897526501%`
- accuracy delta: `-0.04416961130741 pp` (allowed magnitude `<= 0.2 pp`)
- total saturation count: `0`
- sweep elapsed time: `359.1727550980 s`

### G3c — PASS: full-test width sweeps

The state sweep holds parameters at 24 bits. State 8 uses signed Q7.0 because
only seven magnitude bits fit beside the sign; state 12 and above reserve eight
magnitude bits. The parameter sweep holds state at signed Q8.23 and retains the
per-class integer allocations above.

| Sweep point | Accuracy | Hidden agreement vs double | Argmax vs double | Saturation |
|---|---:|---:|---:|---:|
| state 8 | 7.553004% | 67.186182% | 7.950530% | 6,110 dynamic operations |
| state 12 | 67.137809% | 88.825679% | 65.061837% | 0 |
| state 16 | 94.213781% | 94.487682% | 99.249117% | 0 |
| state 24 | 94.390459% | 99.532177% | 99.734982% | 0 |
| state 32 | 94.390459% | 99.969470% | 99.955830% | 0 |
| params 6 | 54.681979% | 88.845567% | 55.212014% | 240/1,024 stored alpha-real values |
| params 8 | 93.286219% | 92.528719% | 97.482332% | 0 |
| params 12 | 94.169611% | 95.501581% | 99.337456% | 0 |
| params 16 | 94.213781% | 98.425966% | 99.558304% | 0 |
| params 24 | 94.390459% | 99.969470% | 99.955830% | 0 |

Accuracy, hidden-spike agreement, and argmax agreement are non-decreasing on
both axes. At state 8 the 6,110 clips comprise 4,251 layer-0 imaginary
accumulations, 35 layer-0 real/input accumulations, and 1,824 layer-1 imaginary
accumulations. At params 6, 133 layer-0 and 107 layer-1 alpha-real values exceed
Q0.5's maximum `0.96875`; the JSON execution counter is 8,640 because those 240
stored values are re-quantized in each of 36 reference batches.

### G4 — PASS: both width knobs mutate executed arithmetic

Commands:

```bash
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
export HOME=$(mktemp -d)
python icons/spike_match.py \
  --start 2000 --samples 30 --mode fixed \
  --state-bits 8 --state-int-bits 7 --param-bits 24 \
  --report icons/results/spike_match_report.json

python icons/spike_match.py \
  --start 2000 --samples 30 --mode fixed \
  --state-bits 32 --param-bits 6 \
  --report icons/results/spike_match_report.json
```

Observed on samples 2000–2029:

| Mutation | Plugin vs fixed reference | Fixed vs double spikes | Fixed vs double argmax | Fixed task accuracy |
|---|---:|---:|---:|---:|
| state 8 / params 24 | 100% spikes, 30/30 argmax | 67.399336% | 3/30 = 10.0% | 3/30 = 10.0% |
| state 32 / params 6 | 100% spikes, 30/30 argmax | 88.891159% | 20/30 = 66.6667% | 20/30 = 66.6667% |

Both knobs produce large, independently measured degradation while preserving
plugin/reference identity.

## Superseded P2 fixed result and reviewer finding

The original P2 G3 result (`state_bits=24`, `param_bits=16`) established only
plugin-vs-fixed-reference identity: 100% hidden-spike and argmax agreement on
samples 0–99. It did not establish that the fixed format represented the double
network. That old format forced every value class into `[-2, 2)`.

The independent review correctly found, on samples 2000–2029, only `86.33%`
hidden agreement and `3/30` argmax agreement against double; 30/30 bits remained
about 86%, proving structural clipping rather than insufficient precision. The
old numbers are retained here as historical self-consistency evidence only and
are superseded by G3a–G3c above.

## Encoding and simulator qualifications

- SHD preprocessing remains identical to the pinned loader: 250 bins from
  `np.linspace(0, 1, 250)`, its `np.digitize` indexing, and sums of five adjacent
  input units to produce 140 features.
- Each nonzero binned count generates one SANA-FE event. `GradedInput` publishes
  the count and `CSiLIFSynapse` multiplies its weight by that grade. This is
  numerically exact for the affine input, but it charges one synapse event for a
  count greater than one. Energy is therefore understated relative to hardware
  that would transmit one event per constituent spike. The energy figures are
  retained only as inherited Loihi-cost placeholders, not a count-spike energy
  claim.
- Double bit-exactness depends on the reference summing sources in the same
  ascending mapping order as SANA-FE's accumulator. A reordered or parallel
  reduction can change floating-point rounding and is not claimed bit-exact.
- The explicit grade registry is safe across simulator worker threads. It also
  rejects concurrent live chips that reuse the same global source IDs instead
  of silently cross-coupling their grades.
- Exported sample 0 was regenerated in generous fixed mode and parsed/simulated
  successfully for 252 timesteps:

  ```bash
  export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
  export HOME=$(mktemp -d)
  python icons/export_snn.py \
    --sample 0 --mode fixed --state-bits 32 --param-bits 24 \
    --arch icons/results/silif_arch.yaml \
    --snn icons/results/silif_snn.yaml
  ./build/sim icons/results/silif_arch.yaml icons/results/silif_snn.yaml 252
  ```

  SANA-FE loaded all three plugin factories, mapped 1,164 neurons to three
  cores, and completed all 252 steps.

The raw JSON reports record base Git SHA `5220d83` because the gate commands
were run against the uncommitted P2-FIX working tree; those exact tested changes
were then committed without arithmetic or gate-code modification as `ef7b2a7`.
Commit `a38f575` subsequently corrected only the investigation helper so the
pinned run's implicit random tensors also inherit the original float32 process
default; the corrected G1 number above was rerun after that change.
