# ICONS split-memory SANA-FE sweep

## Scope

Both split calibrations use the unchanged `shd-test-stratified-5-per-class-seed-20261024` sample set (100 SHD test samples). This rerun contains headline state-32/parameter-24 points only; no bit sweep or full-test rerun was performed.

## 1. Split headline by type and width

Means and sample standard deviations use non-collapsed successful seeds only. Collapsed and failed counts remain visible.

| Calibration | Type | Width | n | Failed | Collapsed | Cores | Energy/inference (J) | Spikes/inference | Latency (s) | SANA-FE accuracy | Float64 argmax agreement |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | LIF | 512 | 3 | 0 | 0 | 3 ± 0 | 0.000144133 ± 3.23e-06 | 4581.77 ± 270 | 0.0104285 ± 0.000251 | 0.876667 ± 0.0153 | 1 ± 0 |
| 64 | LIF | 256 | 3 | 0 | 0 | 3 ± 0 | 6.77814e-05 ± 1.77e-06 | 3659.01 ± 350 | 0.00510664 ± 0.000144 | 0.863333 ± 0.0231 | 1 ± 0 |
| 64 | LIF | 128 | 3 | 0 | 0 | 3 ± 0 | 3.20656e-05 ± 7.52e-07 | 2829.16 ± 196 | 0.00258566 ± 5.57e-05 | 0.853333 ± 0.0115 | 1 ± 0 |
| 64 | LIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.53622e-05 ± 2.74e-07 | 2170.66 ± 179 | 0.00137079 ± 2.36e-05 | 0.85 ± 0.03 | 1 ± 0 |
| 64 | adLIF | 512 | 2 | 0 | 1 | 3 ± 0 | 0.000653174 ± 7.5e-06 | 35958.3 ± 866 | 0.0599941 ± 0.000791 | 0.93 ± 0.0141 | 0.995 ± 0.00707 |
| 64 | adLIF | 256 | 2 | 0 | 1 | 3 ± 0 | 0.00014827 ± 3.09e-06 | 13314.1 ± 52.6 | 0.0111146 ± 0.000312 | 0.925 ± 0.0212 | 0.99 ± 0 |
| 64 | adLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 5.69705e-05 ± 4.08e-06 | 8644.94 ± 210 | 0.00420082 ± 0.00033 | 0.91 ± 0.0346 | 0.983333 ± 0.0208 |
| 64 | adLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.73955e-05 ± 3.53e-07 | 2932 ± 49.1 | 0.00146617 ± 1.16e-05 | 0.913333 ± 0.0208 | 0.99 ± 0.01 |
| 64 | SiLIF | 512 | 3 | 0 | 0 | 3 ± 0 | 0.0001199 ± 2.47e-06 | 3144.16 ± 175 | 0.00879143 ± 2.73e-05 | 0.896667 ± 0.0252 | 1 ± 0 |
| 64 | SiLIF | 256 | 3 | 0 | 0 | 3 ± 0 | 5.56226e-05 ± 9.16e-07 | 1995.84 ± 182 | 0.00445758 ± 3.31e-05 | 0.883333 ± 0.0115 | 1 ± 0 |
| 64 | SiLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 2.70684e-05 ± 7.76e-07 | 1598.3 ± 235 | 0.00233714 ± 1.75e-05 | 0.91 ± 0.0265 | 1 ± 0 |
| 64 | SiLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.3467e-05 ± 2.48e-07 | 1233.16 ± 165 | 0.00127247 ± 4.77e-06 | 0.916667 ± 0.0115 | 1 ± 0 |
| 64 | CSiLIF | 512 | 3 | 0 | 0 | 3 ± 0 | 0.000523576 ± 2.04e-05 | 50298.8 ± 1.49e+03 | 0.0459878 ± 0.00218 | 0.91 ± 0.01 | 1 ± 0 |
| 64 | CSiLIF | 256 | 3 | 0 | 0 | 3 ± 0 | 0.000158587 ± 3.51e-06 | 24789.1 ± 541 | 0.0120154 ± 0.000371 | 0.933333 ± 0.00577 | 1 ± 0 |
| 64 | CSiLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 5.27388e-05 ± 6.45e-07 | 12735.5 ± 365 | 0.00362771 ± 7.11e-05 | 0.93 ± 0.0173 | 1 ± 0 |
| 64 | CSiLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.97614e-05 ± 4.24e-07 | 6455.33 ± 149 | 0.001548 ± 2.28e-05 | 0.913333 ± 0.0289 | 1 ± 0 |
| 49 | LIF | 512 | 3 | 0 | 0 | 3 ± 0 | 0.000144133 ± 3.23e-06 | 4581.77 ± 270 | 0.0104285 ± 0.000251 | 0.876667 ± 0.0153 | 1 ± 0 |
| 49 | LIF | 256 | 3 | 0 | 0 | 3 ± 0 | 6.77814e-05 ± 1.77e-06 | 3659.01 ± 350 | 0.00510664 ± 0.000144 | 0.863333 ± 0.0231 | 1 ± 0 |
| 49 | LIF | 128 | 3 | 0 | 0 | 3 ± 0 | 3.20656e-05 ± 7.52e-07 | 2829.16 ± 196 | 0.00258566 ± 5.57e-05 | 0.853333 ± 0.0115 | 1 ± 0 |
| 49 | LIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.53622e-05 ± 2.74e-07 | 2170.66 ± 179 | 0.00137079 ± 2.36e-05 | 0.85 ± 0.03 | 1 ± 0 |
| 49 | adLIF | 512 | 2 | 0 | 1 | 5 ± 0 | 0.00065701 ± 7.54e-06 | 35958.3 ± 866 | 0.0539556 ± 0.000716 | 0.93 ± 0.0141 | 0.995 ± 0.00707 |
| 49 | adLIF | 256 | 2 | 0 | 1 | 3 ± 0 | 0.00014827 ± 3.09e-06 | 13314.1 ± 52.6 | 0.0111146 ± 0.000312 | 0.925 ± 0.0212 | 0.99 ± 0 |
| 49 | adLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 5.69705e-05 ± 4.08e-06 | 8644.94 ± 210 | 0.00420082 ± 0.00033 | 0.91 ± 0.0346 | 0.983333 ± 0.0208 |
| 49 | adLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.73955e-05 ± 3.53e-07 | 2932 ± 49.1 | 0.00146617 ± 1.16e-05 | 0.913333 ± 0.0208 | 0.99 ± 0.01 |
| 49 | SiLIF | 512 | 3 | 0 | 0 | 5 ± 0 | 0.000120513 ± 2.48e-06 | 3144.16 ± 175 | 0.00792134 ± 2.35e-05 | 0.896667 ± 0.0252 | 1 ± 0 |
| 49 | SiLIF | 256 | 3 | 0 | 0 | 3 ± 0 | 5.56226e-05 ± 9.16e-07 | 1995.84 ± 182 | 0.00445758 ± 3.31e-05 | 0.883333 ± 0.0115 | 1 ± 0 |
| 49 | SiLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 2.70684e-05 ± 7.76e-07 | 1598.3 ± 235 | 0.00233714 ± 1.75e-05 | 0.91 ± 0.0265 | 1 ± 0 |
| 49 | SiLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.3467e-05 ± 2.48e-07 | 1233.16 ± 165 | 0.00127247 ± 4.77e-06 | 0.916667 ± 0.0115 | 1 ± 0 |
| 49 | CSiLIF | 512 | 3 | 0 | 0 | 3 ± 0 | 0.000523576 ± 2.04e-05 | 50298.8 ± 1.49e+03 | 0.0459878 ± 0.00218 | 0.91 ± 0.01 | 1 ± 0 |
| 49 | CSiLIF | 256 | 3 | 0 | 0 | 3 ± 0 | 0.000158587 ± 3.51e-06 | 24789.1 ± 541 | 0.0120154 ± 0.000371 | 0.933333 ± 0.00577 | 1 ± 0 |
| 49 | CSiLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 5.27388e-05 ± 6.45e-07 | 12735.5 ± 365 | 0.00362771 ± 7.11e-05 | 0.93 ± 0.0173 | 1 ± 0 |
| 49 | CSiLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.97614e-05 ± 4.24e-07 | 6455.33 ± 149 | 0.001548 ± 2.28e-05 | 0.913333 ± 0.0289 | 1 ± 0 |

## 2. Split core binding limits

| Calibration | Type | Width | Layer | Cores/run | Binding core counts |
|---|---|---|---|---|---|
| 64 | LIF | 512 | hidden0 | 1 ± 0 | count:3 |
| 64 | LIF | 512 | hidden1 | 1 ± 0 | count:3 |
| 64 | LIF | 512 | input | 1 ± 0 | count:3 |
| 64 | LIF | 256 | hidden0 | 1 ± 0 | count:3 |
| 64 | LIF | 256 | hidden1 | 1 ± 0 | count:3 |
| 64 | LIF | 256 | input | 1 ± 0 | count:3 |
| 64 | LIF | 128 | hidden0 | 1 ± 0 | count:3 |
| 64 | LIF | 128 | hidden1 | 1 ± 0 | count:3 |
| 64 | LIF | 128 | input | 1 ± 0 | count:3 |
| 64 | LIF | 64 | hidden0 | 1 ± 0 | count:3 |
| 64 | LIF | 64 | hidden1 | 1 ± 0 | count:3 |
| 64 | LIF | 64 | input | 1 ± 0 | count:3 |
| 64 | adLIF | 512 | hidden0 | 1 ± 0 | memory:2 |
| 64 | adLIF | 512 | hidden1 | 1 ± 0 | memory:2 |
| 64 | adLIF | 512 | input | 1 ± 0 | count:2 |
| 64 | adLIF | 256 | hidden0 | 1 ± 0 | memory:2 |
| 64 | adLIF | 256 | hidden1 | 1 ± 0 | memory:2 |
| 64 | adLIF | 256 | input | 1 ± 0 | count:2 |
| 64 | adLIF | 128 | hidden0 | 1 ± 0 | memory:3 |
| 64 | adLIF | 128 | hidden1 | 1 ± 0 | memory:3 |
| 64 | adLIF | 128 | input | 1 ± 0 | count:3 |
| 64 | adLIF | 64 | hidden0 | 1 ± 0 | memory:3 |
| 64 | adLIF | 64 | hidden1 | 1 ± 0 | memory:3 |
| 64 | adLIF | 64 | input | 1 ± 0 | count:3 |
| 64 | SiLIF | 512 | hidden0 | 1 ± 0 | memory:3 |
| 64 | SiLIF | 512 | hidden1 | 1 ± 0 | memory:3 |
| 64 | SiLIF | 512 | input | 1 ± 0 | count:3 |
| 64 | SiLIF | 256 | hidden0 | 1 ± 0 | memory:3 |
| 64 | SiLIF | 256 | hidden1 | 1 ± 0 | memory:3 |
| 64 | SiLIF | 256 | input | 1 ± 0 | count:3 |
| 64 | SiLIF | 128 | hidden0 | 1 ± 0 | memory:3 |
| 64 | SiLIF | 128 | hidden1 | 1 ± 0 | memory:3 |
| 64 | SiLIF | 128 | input | 1 ± 0 | count:3 |
| 64 | SiLIF | 64 | hidden0 | 1 ± 0 | memory:3 |
| 64 | SiLIF | 64 | hidden1 | 1 ± 0 | memory:3 |
| 64 | SiLIF | 64 | input | 1 ± 0 | count:3 |
| 64 | CSiLIF | 512 | hidden0 | 1 ± 0 | memory:3 |
| 64 | CSiLIF | 512 | hidden1 | 1 ± 0 | memory:3 |
| 64 | CSiLIF | 512 | input | 1 ± 0 | count:3 |
| 64 | CSiLIF | 256 | hidden0 | 1 ± 0 | memory:3 |
| 64 | CSiLIF | 256 | hidden1 | 1 ± 0 | memory:3 |
| 64 | CSiLIF | 256 | input | 1 ± 0 | count:3 |
| 64 | CSiLIF | 128 | hidden0 | 1 ± 0 | memory:3 |
| 64 | CSiLIF | 128 | hidden1 | 1 ± 0 | memory:3 |
| 64 | CSiLIF | 128 | input | 1 ± 0 | count:3 |
| 64 | CSiLIF | 64 | hidden0 | 1 ± 0 | memory:3 |
| 64 | CSiLIF | 64 | hidden1 | 1 ± 0 | memory:3 |
| 64 | CSiLIF | 64 | input | 1 ± 0 | count:3 |
| 49 | LIF | 512 | hidden0 | 1 ± 0 | memory:3 |
| 49 | LIF | 512 | hidden1 | 1 ± 0 | memory:3 |
| 49 | LIF | 512 | input | 1 ± 0 | count:3 |
| 49 | LIF | 256 | hidden0 | 1 ± 0 | memory:3 |
| 49 | LIF | 256 | hidden1 | 1 ± 0 | memory:3 |
| 49 | LIF | 256 | input | 1 ± 0 | count:3 |
| 49 | LIF | 128 | hidden0 | 1 ± 0 | memory:3 |
| 49 | LIF | 128 | hidden1 | 1 ± 0 | memory:3 |
| 49 | LIF | 128 | input | 1 ± 0 | count:3 |
| 49 | LIF | 64 | hidden0 | 1 ± 0 | memory:3 |
| 49 | LIF | 64 | hidden1 | 1 ± 0 | memory:3 |
| 49 | LIF | 64 | input | 1 ± 0 | count:3 |
| 49 | adLIF | 512 | hidden0 | 2 ± 0 | memory:4 |
| 49 | adLIF | 512 | hidden1 | 2 ± 0 | memory:4 |
| 49 | adLIF | 512 | input | 1 ± 0 | count:2 |
| 49 | adLIF | 256 | hidden0 | 1 ± 0 | memory:2 |
| 49 | adLIF | 256 | hidden1 | 1 ± 0 | memory:2 |
| 49 | adLIF | 256 | input | 1 ± 0 | count:2 |
| 49 | adLIF | 128 | hidden0 | 1 ± 0 | memory:3 |
| 49 | adLIF | 128 | hidden1 | 1 ± 0 | memory:3 |
| 49 | adLIF | 128 | input | 1 ± 0 | count:3 |
| 49 | adLIF | 64 | hidden0 | 1 ± 0 | memory:3 |
| 49 | adLIF | 64 | hidden1 | 1 ± 0 | memory:3 |
| 49 | adLIF | 64 | input | 1 ± 0 | count:3 |
| 49 | SiLIF | 512 | hidden0 | 2 ± 0 | memory:6 |
| 49 | SiLIF | 512 | hidden1 | 2 ± 0 | memory:6 |
| 49 | SiLIF | 512 | input | 1 ± 0 | count:3 |
| 49 | SiLIF | 256 | hidden0 | 1 ± 0 | memory:3 |
| 49 | SiLIF | 256 | hidden1 | 1 ± 0 | memory:3 |
| 49 | SiLIF | 256 | input | 1 ± 0 | count:3 |
| 49 | SiLIF | 128 | hidden0 | 1 ± 0 | memory:3 |
| 49 | SiLIF | 128 | hidden1 | 1 ± 0 | memory:3 |
| 49 | SiLIF | 128 | input | 1 ± 0 | count:3 |
| 49 | SiLIF | 64 | hidden0 | 1 ± 0 | memory:3 |
| 49 | SiLIF | 64 | hidden1 | 1 ± 0 | memory:3 |
| 49 | SiLIF | 64 | input | 1 ± 0 | count:3 |
| 49 | CSiLIF | 512 | hidden0 | 1 ± 0 | memory:3 |
| 49 | CSiLIF | 512 | hidden1 | 1 ± 0 | memory:3 |
| 49 | CSiLIF | 512 | input | 1 ± 0 | count:3 |
| 49 | CSiLIF | 256 | hidden0 | 1 ± 0 | memory:3 |
| 49 | CSiLIF | 256 | hidden1 | 1 ± 0 | memory:3 |
| 49 | CSiLIF | 256 | input | 1 ± 0 | count:3 |
| 49 | CSiLIF | 128 | hidden0 | 1 ± 0 | memory:3 |
| 49 | CSiLIF | 128 | hidden1 | 1 ± 0 | memory:3 |
| 49 | CSiLIF | 128 | input | 1 ± 0 | count:3 |
| 49 | CSiLIF | 64 | hidden0 | 1 ± 0 | memory:3 |
| 49 | CSiLIF | 64 | hidden1 | 1 ± 0 | memory:3 |
| 49 | CSiLIF | 64 | input | 1 ± 0 | count:3 |

## 3. Unified vs split comparison

| Type | Width | Unified cores | Unified binding | Unified energy (J) | Split-64 cores | Split-64 binding | Split-64 energy (J) | Split-49 cores | Split-49 binding | Split-49 energy (J) |
|---|---|---|---|---|---|---|---|---|---|---|
| LIF | 512 | 4 ± 0 | hidden0 count; hidden1 memory; input count | 0.000144441 ± 3.25e-06 | 3 ± 0 | hidden0 count; hidden1 count; input count | 0.000144133 ± 3.23e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.000144133 ± 3.23e-06 |
| LIF | 256 | 3 ± 0 | hidden0 count; hidden1 memory; input count | 6.77814e-05 ± 1.77e-06 | 3 ± 0 | hidden0 count; hidden1 count; input count | 6.77814e-05 ± 1.77e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 6.77814e-05 ± 1.77e-06 |
| LIF | 128 | 3 ± 0 | hidden0 count; hidden1 count; input count | 3.20656e-05 ± 7.52e-07 | 3 ± 0 | hidden0 count; hidden1 count; input count | 3.20656e-05 ± 7.52e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 3.20656e-05 ± 7.52e-07 |
| LIF | 64 | 3 ± 0 | hidden0 count; hidden1 count; input count | 1.53622e-05 ± 2.74e-07 | 3 ± 0 | hidden0 count; hidden1 count; input count | 1.53622e-05 ± 2.74e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 1.53622e-05 ± 2.74e-07 |
| adLIF | 512 | 4 ± 0 | hidden0 count; hidden1 memory; input count | 0.000656559 ± 7.54e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.000653174 ± 7.5e-06 | 5 ± 0 | hidden0 memory; hidden1 memory; input count | 0.00065701 ± 7.54e-06 |
| adLIF | 256 | 3 ± 0 | hidden0 count; hidden1 memory; input count | 0.00014827 ± 3.09e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.00014827 ± 3.09e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.00014827 ± 3.09e-06 |
| adLIF | 128 | 3 ± 0 | hidden0 count; hidden1 count; input count | 5.69705e-05 ± 4.08e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 5.69705e-05 ± 4.08e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 5.69705e-05 ± 4.08e-06 |
| adLIF | 64 | 3 ± 0 | hidden0 count; hidden1 count; input count | 1.73955e-05 ± 3.53e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 1.73955e-05 ± 3.53e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 1.73955e-05 ± 3.53e-07 |
| SiLIF | 512 | 4 ± 0 | hidden0 count; hidden1 memory; input count | 0.000120062 ± 2.48e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.0001199 ± 2.47e-06 | 5 ± 0 | hidden0 memory; hidden1 memory; input count | 0.000120513 ± 2.48e-06 |
| SiLIF | 256 | 3 ± 0 | hidden0 count; hidden1 memory; input count | 5.56226e-05 ± 9.16e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 5.56226e-05 ± 9.16e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 5.56226e-05 ± 9.16e-07 |
| SiLIF | 128 | 3 ± 0 | hidden0 count; hidden1 count; input count | 2.70684e-05 ± 7.76e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 2.70684e-05 ± 7.76e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 2.70684e-05 ± 7.76e-07 |
| SiLIF | 64 | 3 ± 0 | hidden0 count; hidden1 count; input count | 1.3467e-05 ± 2.48e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 1.3467e-05 ± 2.48e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 1.3467e-05 ± 2.48e-07 |
| CSiLIF | 512 | 4 ± 0 | hidden0 count; hidden1 memory; input count | 0.000526168 ± 2.05e-05 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.000523576 ± 2.04e-05 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.000523576 ± 2.04e-05 |
| CSiLIF | 256 | 3 ± 0 | hidden0 count; hidden1 memory; input count | 0.000158587 ± 3.51e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.000158587 ± 3.51e-06 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 0.000158587 ± 3.51e-06 |
| CSiLIF | 128 | 3 ± 0 | hidden0 count; hidden1 count; input count | 5.27388e-05 ± 6.45e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 5.27388e-05 ± 6.45e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 5.27388e-05 ± 6.45e-07 |
| CSiLIF | 64 | 3 ± 0 | hidden0 count; hidden1 count; input count | 1.97614e-05 ± 4.24e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 1.97614e-05 ± 4.24e-07 | 3 ± 0 | hidden0 memory; hidden1 memory; input count | 1.97614e-05 ± 4.24e-07 |

## Cost-model provenance

Every split JSON records `memory_mode`, `memory_bits`, `split_calibration`, and the P3 file/line provenance. Example:

```json
{
  "count_cap": {
    "source": "SPEC-SWEEP",
    "value": 1024
  },
  "energy_access_neuron": {
    "file": "./icons/export_snn.py",
    "line": 87,
    "value": "51.2e-12"
  },
  "energy_access_per_bit": {
    "derivation": "stock_access / neuron_bits",
    "file": "./tests/unit/test_memory_aware_core.cpp",
    "line": 400,
    "value": 5.278350515463918e-13
  },
  "energy_east_hop": {
    "file": "./icons/export_snn.py",
    "line": 57,
    "value": "3.0e-12"
  },
  "energy_message_in": {
    "file": "./icons/export_snn.py",
    "line": 72,
    "value": "0.0e-12"
  },
  "energy_message_out": {
    "file": "./icons/export_snn.py",
    "line": 127,
    "value": "111.0e-12"
  },
  "energy_north_hop": {
    "file": "./icons/export_snn.py",
    "line": 55,
    "value": "4.2e-12"
  },
  "energy_process_spike": {
    "file": "./icons/export_snn.py",
    "line": 115,
    "value": "35.5e-12"
  },
  "energy_south_hop": {
    "file": "./icons/export_snn.py",
    "line": 59,
    "value": "4.2e-12"
  },
  "energy_spike_out": {
    "file": "./icons/export_snn.py",
    "line": 91,
    "value": "69.3e-12"
  },
  "energy_update_neuron": {
    "file": "./icons/export_snn.py",
    "line": 89,
    "value": "21.6e-12"
  },
  "energy_update_per_op": {
    "file": "./tests/unit/test_memory_aware_core.cpp",
    "line": 401,
    "value": 2.16e-11
  },
  "energy_west_hop": {
    "file": "./icons/export_snn.py",
    "line": 61,
    "value": "3.0e-12"
  },
  "latency_access_neuron": {
    "file": "./icons/export_snn.py",
    "line": 88,
    "value": "6.0e-9"
  },
  "latency_east_hop": {
    "file": "./icons/export_snn.py",
    "line": 58,
    "value": "4.1e-9"
  },
  "latency_message_in": {
    "file": "./icons/export_snn.py",
    "line": 73,
    "value": "16.0e-9"
  },
  "latency_message_out": {
    "file": "./icons/export_snn.py",
    "line": 128,
    "value": "5.1e-9"
  },
  "latency_north_hop": {
    "file": "./icons/export_snn.py",
    "line": 56,
    "value": "6.5e-9"
  },
  "latency_process_spike": {
    "file": "./icons/export_snn.py",
    "line": 116,
    "value": "3.8e-9"
  },
  "latency_south_hop": {
    "file": "./icons/export_snn.py",
    "line": 60,
    "value": "6.5e-9"
  },
  "latency_spike_out": {
    "file": "./icons/export_snn.py",
    "line": 92,
    "value": "30.0e-9"
  },
  "latency_sync": {
    "file": "./icons/export_snn.py",
    "line": 51,
    "value": "{{1: 0.6e-6, 2: 1.0e-6, 4: 1.4e-6, 29: 1.8e-6}}"
  },
  "latency_update_neuron": {
    "file": "./icons/export_snn.py",
    "line": 90,
    "value": "3.7e-9"
  },
  "latency_west_hop": {
    "file": "./icons/export_snn.py",
    "line": 62,
    "value": "4.1e-9"
  },
  "memory_bits": {
    "calibration_line": 203,
    "derivation": "64 * 1024",
    "file": "./tests/unit/test_memory_aware_core.cpp",
    "line": 216,
    "value": 65536
  },
  "memory_mode": {
    "calibration_line": 203,
    "derivation": "64 * 1024",
    "file": "./tests/unit/test_memory_aware_core.cpp",
    "line": 216,
    "value": "split"
  },
  "n_update_ops": {
    "file": "./tests/unit/test_memory_aware_core.cpp",
    "line": 409,
    "value": 1
  },
  "neuron_bits": {
    "file": "./tests/unit/test_memory_aware_core.cpp",
    "line": 173,
    "value": 97
  },
  "weight_bits": {
    "file": "./tests/unit/test_memory_aware_core.cpp",
    "line": 218,
    "note": "mapped_capacity call immediately following budget",
    "value": 8
  }
}
```

## Verification and reproduction

The report contains 96 split result JSONs and counted 0 failed JSON(s); failures are never dropped.

Observed final gates: `9 passed in 4.63s` for `test_sweep.py`; `170/170` CTests passed with zero failures.

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /usr/bin/python3 icons/sweep/run_sweep.py --results icons/sweep/results-split64 \
  --memory-mode split --split-calibration 64 run --jobs 8
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /usr/bin/python3 icons/sweep/run_sweep.py --results icons/sweep/results-split49 \
  --memory-mode split --split-calibration 49 run --jobs 8
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \
  PYTHONPATH=.:build /usr/bin/python3 -m pytest -q icons/sweep/test_sweep.py
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \
  ctest --test-dir build --output-on-failure -j 8
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  /usr/bin/python3 icons/sweep/summarize.py --results icons/sweep/results-split64 \
  --output icons/sweep/RESULTS-SPLIT.md
```

Mutation check: replacing the parsed `split_multiplier` with a hard-coded `1024` made `test_split_arch_budget_is_read_from_mutable_p3_source` fail (`50176 != 49 * 2048`) when its temporary P3 source doubled the multiplier. The focused pytest command exited 1; the mutation was then reverted.
