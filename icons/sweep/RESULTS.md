# ICONS memory-aware SANA-FE sweep

## Sample-size decision and timing

Sample set `shd-test-stratified-5-per-class-seed-20261024` contains 100 test samples (5 per class). The measured full-headline estimate was 37.92 h, above the 8.0 h budget, so the fixed stratified subset was used for all headline and bit-sweep rows. Seed-9 N512 and N64 full-test validation was run for every type.

| Type | N512 timing run | SANA-FE s/sample | Total preflight wall (s) |
|---|---|---|---|
| CSiLIF | CSiLIF-N512-s9 | 1.806932 | 3.550640 |
| LIF | LIF-N512-s9-lr0.01-d0.25 | 0.660129 | 13.900231 |
| SiLIF | SiLIF-N512-s9 | 0.600178 | 13.453552 |
| adLIF | adLIF-N512-s9 | 1.957867 | 6.547201 |

## 1. Headline by type and width

Means and sample standard deviations use non-collapsed successful seeds only.
Collapsed and failed counts are shown separately.

| Type | Width | n | Failed | Collapsed | Cores | Energy/inference (J) | Spikes/inference | Latency (s) | SANA-FE accuracy | Float64 argmax agreement |
|---|---|---|---|---|---|---|---|---|---|---|
| LIF | 512 | 3 | 0 | 0 | 4 ± 0 | 0.000144441 ± 3.25e-06 | 4581.77 ± 270 | 0.00976727 ± 0.000175 | 0.876667 ± 0.0153 | 1 ± 0 |
| LIF | 256 | 3 | 0 | 0 | 3 ± 0 | 6.77814e-05 ± 1.77e-06 | 3659.01 ± 350 | 0.00510664 ± 0.000144 | 0.863333 ± 0.0231 | 1 ± 0 |
| LIF | 128 | 3 | 0 | 0 | 3 ± 0 | 3.20656e-05 ± 7.52e-07 | 2829.16 ± 196 | 0.00258566 ± 5.57e-05 | 0.853333 ± 0.0115 | 1 ± 0 |
| LIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.53622e-05 ± 2.74e-07 | 2170.66 ± 179 | 0.00137079 ± 2.36e-05 | 0.85 ± 0.03 | 1 ± 0 |
| adLIF | 512 | 2 | 0 | 1 | 4 ± 0 | 0.000656559 ± 7.54e-06 | 35958.3 ± 866 | 0.0442299 ± 0.000576 | 0.93 ± 0.0141 | 0.995 ± 0.00707 |
| adLIF | 256 | 2 | 0 | 1 | 3 ± 0 | 0.00014827 ± 3.09e-06 | 13314.1 ± 52.6 | 0.0111146 ± 0.000312 | 0.925 ± 0.0212 | 0.99 ± 0 |
| adLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 5.69705e-05 ± 4.08e-06 | 8644.94 ± 210 | 0.00420082 ± 0.00033 | 0.91 ± 0.0346 | 0.983333 ± 0.0208 |
| adLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.73955e-05 ± 3.53e-07 | 2932 ± 49.1 | 0.00146617 ± 1.16e-05 | 0.913333 ± 0.0208 | 0.99 ± 0.01 |
| SiLIF | 512 | 3 | 0 | 0 | 4 ± 0 | 0.000120062 ± 2.48e-06 | 3144.16 ± 175 | 0.00867522 ± 1.06e-05 | 0.896667 ± 0.0252 | 1 ± 0 |
| SiLIF | 256 | 3 | 0 | 0 | 3 ± 0 | 5.56226e-05 ± 9.16e-07 | 1995.84 ± 182 | 0.00445758 ± 3.31e-05 | 0.883333 ± 0.0115 | 1 ± 0 |
| SiLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 2.70684e-05 ± 7.76e-07 | 1598.3 ± 235 | 0.00233714 ± 1.75e-05 | 0.91 ± 0.0265 | 1 ± 0 |
| SiLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.3467e-05 ± 2.48e-07 | 1233.16 ± 165 | 0.00127247 ± 4.77e-06 | 0.916667 ± 0.0115 | 1 ± 0 |
| CSiLIF | 512 | 3 | 0 | 0 | 4 ± 0 | 0.000526168 ± 2.05e-05 | 50298.8 ± 1.49e+03 | 0.0340547 ± 0.0016 | 0.91 ± 0.01 | 1 ± 0 |
| CSiLIF | 256 | 3 | 0 | 0 | 3 ± 0 | 0.000158587 ± 3.51e-06 | 24789.1 ± 541 | 0.0120154 ± 0.000371 | 0.933333 ± 0.00577 | 1 ± 0 |
| CSiLIF | 128 | 3 | 0 | 0 | 3 ± 0 | 5.27388e-05 ± 6.45e-07 | 12735.5 ± 365 | 0.00362771 ± 7.11e-05 | 0.93 ± 0.0173 | 1 ± 0 |
| CSiLIF | 64 | 3 | 0 | 0 | 3 ± 0 | 1.97614e-05 ± 4.24e-07 | 6455.33 ± 149 | 0.001548 ± 2.28e-05 | 0.913333 ± 0.0289 | 1 ± 0 |

## 2. Bit sweep

| Type | Width | State | Params | n | Collapsed | Unrepresentable | Failed | SANA-FE accuracy |
|---|---|---|---|---|---|---|---|---|
| LIF | 512 | 12 | 8 | 1 | 0 | 0 | 0 | 0.4 ± 0 |
| LIF | 512 | 12 | 24 | 1 | 0 | 0 | 0 | 0.23 ± 0 |
| LIF | 512 | 16 | 8 | 1 | 0 | 0 | 0 | 0.85 ± 0 |
| LIF | 512 | 16 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| LIF | 512 | 24 | 8 | 1 | 0 | 0 | 0 | 0.87 ± 0 |
| LIF | 512 | 24 | 24 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| LIF | 512 | 32 | 8 | 1 | 0 | 0 | 0 | 0.87 ± 0 |
| LIF | 512 | 32 | 24 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| LIF | 256 | 12 | 8 | 1 | 0 | 0 | 0 | 0.19 ± 0 |
| LIF | 256 | 12 | 24 | 1 | 0 | 0 | 0 | 0.23 ± 0 |
| LIF | 256 | 16 | 8 | 1 | 0 | 0 | 0 | 0.87 ± 0 |
| LIF | 256 | 16 | 24 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| LIF | 256 | 24 | 8 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| LIF | 256 | 24 | 24 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| LIF | 256 | 32 | 8 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| LIF | 256 | 32 | 24 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| LIF | 128 | 12 | 8 | 1 | 0 | 0 | 0 | 0.6 ± 0 |
| LIF | 128 | 12 | 24 | 1 | 0 | 0 | 0 | 0.38 ± 0 |
| LIF | 128 | 16 | 8 | 1 | 0 | 0 | 0 | 0.84 ± 0 |
| LIF | 128 | 16 | 24 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| LIF | 128 | 24 | 8 | 1 | 0 | 0 | 0 | 0.84 ± 0 |
| LIF | 128 | 24 | 24 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| LIF | 128 | 32 | 8 | 1 | 0 | 0 | 0 | 0.84 ± 0 |
| LIF | 128 | 32 | 24 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| LIF | 64 | 12 | 8 | 1 | 0 | 0 | 0 | 0.32 ± 0 |
| LIF | 64 | 12 | 24 | 1 | 0 | 0 | 0 | 0.61 ± 0 |
| LIF | 64 | 16 | 8 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| LIF | 64 | 16 | 24 | 1 | 0 | 0 | 0 | 0.84 ± 0 |
| LIF | 64 | 24 | 8 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| LIF | 64 | 24 | 24 | 1 | 0 | 0 | 0 | 0.85 ± 0 |
| LIF | 64 | 32 | 8 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| LIF | 64 | 32 | 24 | 1 | 0 | 0 | 0 | 0.85 ± 0 |
| adLIF | 512 | 12 | 8 | 1 | 1 | 0 | 0 | 0.1 ± 0 |
| adLIF | 512 | 12 | 24 | 1 | 1 | 0 | 0 | 0.06 ± 0 |
| adLIF | 512 | 16 | 8 | 1 | 1 | 0 | 0 | 0.09 ± 0 |
| adLIF | 512 | 16 | 24 | 1 | 1 | 0 | 0 | 0.03 ± 0 |
| adLIF | 512 | 24 | 8 | 1 | 1 | 0 | 0 | 0.74 ± 0 |
| adLIF | 512 | 24 | 24 | 1 | 1 | 0 | 0 | 0.79 ± 0 |
| adLIF | 512 | 32 | 8 | 1 | 1 | 0 | 0 | 0.82 ± 0 |
| adLIF | 512 | 32 | 24 | 1 | 1 | 0 | 0 | 0.85 ± 0 |
| adLIF | 256 | 12 | 8 | 1 | 0 | 0 | 0 | 0.13 ± 0 |
| adLIF | 256 | 12 | 24 | 1 | 0 | 0 | 0 | 0.16 ± 0 |
| adLIF | 256 | 16 | 8 | 1 | 0 | 0 | 0 | 0.11 ± 0 |
| adLIF | 256 | 16 | 24 | 1 | 0 | 0 | 0 | 0.15 ± 0 |
| adLIF | 256 | 24 | 8 | 1 | 0 | 0 | 0 | 0.48 ± 0 |
| adLIF | 256 | 24 | 24 | 1 | 0 | 0 | 0 | 0.54 ± 0 |
| adLIF | 256 | 32 | 8 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| adLIF | 256 | 32 | 24 | 1 | 0 | 0 | 0 | 0.91 ± 0 |
| adLIF | 128 | 12 | 8 | 1 | 0 | 0 | 0 | 0.11 ± 0 |
| adLIF | 128 | 12 | 24 | 1 | 0 | 0 | 0 | 0.06 ± 0 |
| adLIF | 128 | 16 | 8 | 1 | 0 | 0 | 0 | 0.12 ± 0 |
| adLIF | 128 | 16 | 24 | 1 | 0 | 0 | 0 | 0.08 ± 0 |
| adLIF | 128 | 24 | 8 | 1 | 0 | 0 | 0 | 0.79 ± 0 |
| adLIF | 128 | 24 | 24 | 1 | 0 | 0 | 0 | 0.81 ± 0 |
| adLIF | 128 | 32 | 8 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| adLIF | 128 | 32 | 24 | 1 | 0 | 0 | 0 | 0.87 ± 0 |
| adLIF | 64 | 12 | 8 | 1 | 0 | 0 | 0 | 0.02 ± 0 |
| adLIF | 64 | 12 | 24 | 1 | 0 | 0 | 0 | 0.03 ± 0 |
| adLIF | 64 | 16 | 8 | 1 | 0 | 0 | 0 | 0.06 ± 0 |
| adLIF | 64 | 16 | 24 | 1 | 0 | 0 | 0 | 0.03 ± 0 |
| adLIF | 64 | 24 | 8 | 1 | 0 | 0 | 0 | 0.8 ± 0 |
| adLIF | 64 | 24 | 24 | 1 | 0 | 0 | 0 | 0.91 ± 0 |
| adLIF | 64 | 32 | 8 | 1 | 0 | 0 | 0 | 0.79 ± 0 |
| adLIF | 64 | 32 | 24 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| SiLIF | 512 | 12 | 8 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| SiLIF | 512 | 12 | 24 | 1 | 0 | 0 | 0 | 0.67 ± 0 |
| SiLIF | 512 | 16 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| SiLIF | 512 | 16 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| SiLIF | 512 | 24 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| SiLIF | 512 | 24 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| SiLIF | 512 | 32 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| SiLIF | 512 | 32 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| SiLIF | 256 | 12 | 8 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| SiLIF | 256 | 12 | 24 | 1 | 0 | 0 | 0 | 0.91 ± 0 |
| SiLIF | 256 | 16 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| SiLIF | 256 | 16 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| SiLIF | 256 | 24 | 8 | 1 | 0 | 0 | 0 | 0.87 ± 0 |
| SiLIF | 256 | 24 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| SiLIF | 256 | 32 | 8 | 1 | 0 | 0 | 0 | 0.87 ± 0 |
| SiLIF | 256 | 32 | 24 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| SiLIF | 128 | 12 | 8 | 1 | 0 | 0 | 0 | 0.84 ± 0 |
| SiLIF | 128 | 12 | 24 | 1 | 0 | 0 | 0 | 0.91 ± 0 |
| SiLIF | 128 | 16 | 8 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| SiLIF | 128 | 16 | 24 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| SiLIF | 128 | 24 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| SiLIF | 128 | 24 | 24 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| SiLIF | 128 | 32 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| SiLIF | 128 | 32 | 24 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| SiLIF | 64 | 12 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| SiLIF | 64 | 12 | 24 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| SiLIF | 64 | 16 | 8 | 1 | 0 | 0 | 0 | 0.86 ± 0 |
| SiLIF | 64 | 16 | 24 | 1 | 0 | 0 | 0 | 0.92 ± 0 |
| SiLIF | 64 | 24 | 8 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| SiLIF | 64 | 24 | 24 | 1 | 0 | 0 | 0 | 0.93 ± 0 |
| SiLIF | 64 | 32 | 8 | 1 | 0 | 0 | 0 | 0.89 ± 0 |
| SiLIF | 64 | 32 | 24 | 1 | 0 | 0 | 0 | 0.93 ± 0 |
| CSiLIF | 512 | 12 | 8 | 1 | 0 | 0 | 0 | 0.79 ± 0 |
| CSiLIF | 512 | 12 | 24 | 1 | 0 | 0 | 0 | 0.76 ± 0 |
| CSiLIF | 512 | 16 | 8 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| CSiLIF | 512 | 16 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| CSiLIF | 512 | 24 | 8 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| CSiLIF | 512 | 24 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| CSiLIF | 512 | 32 | 8 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| CSiLIF | 512 | 32 | 24 | 1 | 0 | 0 | 0 | 0.9 ± 0 |
| CSiLIF | 256 | 12 | 8 | 1 | 0 | 0 | 0 | 0.67 ± 0 |
| CSiLIF | 256 | 12 | 24 | 1 | 0 | 0 | 0 | 0.66 ± 0 |
| CSiLIF | 256 | 16 | 8 | 1 | 0 | 0 | 0 | 0.92 ± 0 |
| CSiLIF | 256 | 16 | 24 | 1 | 0 | 0 | 0 | 0.93 ± 0 |
| CSiLIF | 256 | 24 | 8 | 1 | 0 | 0 | 0 | 0.92 ± 0 |
| CSiLIF | 256 | 24 | 24 | 1 | 0 | 0 | 0 | 0.93 ± 0 |
| CSiLIF | 256 | 32 | 8 | 1 | 0 | 0 | 0 | 0.92 ± 0 |
| CSiLIF | 256 | 32 | 24 | 1 | 0 | 0 | 0 | 0.93 ± 0 |
| CSiLIF | 128 | 12 | 8 | 1 | 0 | 0 | 0 | 0.8 ± 0 |
| CSiLIF | 128 | 12 | 24 | 1 | 0 | 0 | 0 | 0.74 ± 0 |
| CSiLIF | 128 | 16 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| CSiLIF | 128 | 16 | 24 | 1 | 0 | 0 | 0 | 0.92 ± 0 |
| CSiLIF | 128 | 24 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| CSiLIF | 128 | 24 | 24 | 1 | 0 | 0 | 0 | 0.94 ± 0 |
| CSiLIF | 128 | 32 | 8 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| CSiLIF | 128 | 32 | 24 | 1 | 0 | 0 | 0 | 0.94 ± 0 |
| CSiLIF | 64 | 12 | 8 | 1 | 0 | 0 | 0 | 0.58 ± 0 |
| CSiLIF | 64 | 12 | 24 | 1 | 0 | 0 | 0 | 0.64 ± 0 |
| CSiLIF | 64 | 16 | 8 | 1 | 0 | 0 | 0 | 0.78 ± 0 |
| CSiLIF | 64 | 16 | 24 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| CSiLIF | 64 | 24 | 8 | 1 | 0 | 0 | 0 | 0.78 ± 0 |
| CSiLIF | 64 | 24 | 24 | 1 | 0 | 0 | 0 | 0.88 ± 0 |
| CSiLIF | 64 | 32 | 8 | 1 | 0 | 0 | 0 | 0.78 ± 0 |
| CSiLIF | 64 | 32 | 24 | 1 | 0 | 0 | 0 | 0.88 ± 0 |

## 3. Core binding limits

| Type | Width | Layer | Cores/run | Binding core counts |
|---|---|---|---|---|
| LIF | 512 | hidden0 | 1 ± 0 | count:3 |
| LIF | 512 | hidden1 | 2 ± 0 | memory:6 |
| LIF | 512 | input | 1 ± 0 | count:3 |
| LIF | 256 | hidden0 | 1 ± 0 | count:3 |
| LIF | 256 | hidden1 | 1 ± 0 | memory:3 |
| LIF | 256 | input | 1 ± 0 | count:3 |
| LIF | 128 | hidden0 | 1 ± 0 | count:3 |
| LIF | 128 | hidden1 | 1 ± 0 | count:3 |
| LIF | 128 | input | 1 ± 0 | count:3 |
| LIF | 64 | hidden0 | 1 ± 0 | count:3 |
| LIF | 64 | hidden1 | 1 ± 0 | count:3 |
| LIF | 64 | input | 1 ± 0 | count:3 |
| adLIF | 512 | hidden0 | 1 ± 0 | count:2 |
| adLIF | 512 | hidden1 | 2 ± 0 | memory:4 |
| adLIF | 512 | input | 1 ± 0 | count:2 |
| adLIF | 256 | hidden0 | 1 ± 0 | count:2 |
| adLIF | 256 | hidden1 | 1 ± 0 | memory:2 |
| adLIF | 256 | input | 1 ± 0 | count:2 |
| adLIF | 128 | hidden0 | 1 ± 0 | count:3 |
| adLIF | 128 | hidden1 | 1 ± 0 | count:3 |
| adLIF | 128 | input | 1 ± 0 | count:3 |
| adLIF | 64 | hidden0 | 1 ± 0 | count:3 |
| adLIF | 64 | hidden1 | 1 ± 0 | count:3 |
| adLIF | 64 | input | 1 ± 0 | count:3 |
| SiLIF | 512 | hidden0 | 1 ± 0 | count:3 |
| SiLIF | 512 | hidden1 | 2 ± 0 | memory:6 |
| SiLIF | 512 | input | 1 ± 0 | count:3 |
| SiLIF | 256 | hidden0 | 1 ± 0 | count:3 |
| SiLIF | 256 | hidden1 | 1 ± 0 | memory:3 |
| SiLIF | 256 | input | 1 ± 0 | count:3 |
| SiLIF | 128 | hidden0 | 1 ± 0 | count:3 |
| SiLIF | 128 | hidden1 | 1 ± 0 | count:3 |
| SiLIF | 128 | input | 1 ± 0 | count:3 |
| SiLIF | 64 | hidden0 | 1 ± 0 | count:3 |
| SiLIF | 64 | hidden1 | 1 ± 0 | count:3 |
| SiLIF | 64 | input | 1 ± 0 | count:3 |
| CSiLIF | 512 | hidden0 | 1 ± 0 | count:3 |
| CSiLIF | 512 | hidden1 | 2 ± 0 | memory:6 |
| CSiLIF | 512 | input | 1 ± 0 | count:3 |
| CSiLIF | 256 | hidden0 | 1 ± 0 | count:3 |
| CSiLIF | 256 | hidden1 | 1 ± 0 | memory:3 |
| CSiLIF | 256 | input | 1 ± 0 | count:3 |
| CSiLIF | 128 | hidden0 | 1 ± 0 | count:3 |
| CSiLIF | 128 | hidden1 | 1 ± 0 | count:3 |
| CSiLIF | 128 | input | 1 ± 0 | count:3 |
| CSiLIF | 64 | hidden0 | 1 ± 0 | count:3 |
| CSiLIF | 64 | hidden1 | 1 ± 0 | count:3 |
| CSiLIF | 64 | input | 1 ± 0 | count:3 |

## Subset check against full SHD test

| Run | Status | Subset n | Full n | Subset accuracy | Full accuracy | Subset − full (pp) |
|---|---|---|---|---|---|---|
| CSiLIF-N512-s9 | ok | 100 | 2264 | 0.900000 | 0.939488 | -3.9488 |
| CSiLIF-N64-s9 | ok | 100 | 2264 | 0.880000 | 0.944788 | -6.4788 |
| LIF-N512-s9-lr0.01-d0.25 | ok | 100 | 2264 | 0.890000 | 0.894876 | -0.4876 |
| LIF-N64-s9-lr0.01-d0.25 | ok | 100 | 2264 | 0.850000 | 0.877208 | -2.7208 |
| SiLIF-N512-s9 | ok | 100 | 2264 | 0.900000 | 0.919170 | -1.9170 |
| SiLIF-N64-s9 | ok | 100 | 2264 | 0.930000 | 0.917403 | 1.2597 |
| adLIF-N512-s9 | ok | 100 | 2264 | 0.850000 | 0.841431 | 0.8569 |
| adLIF-N64-s9 | ok | 100 | 2264 | 0.890000 | 0.920495 | -3.0495 |

## Cost-model provenance

Every result JSON contains the complete value/file/line mapping. Example:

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
    "file": "./tests/unit/test_memory_aware_core.cpp",
    "line": 217,
    "value": 1572864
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

The summarizer counted 0 failed JSON(s); failures remain visible and are never dropped.

```bash
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \
  python icons/sweep/run_sweep.py discover
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 /usr/bin/python3 icons/sweep/run_sweep.py timing --budget-hours 8
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 /usr/bin/python3 icons/sweep/run_sweep.py run --jobs 8
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 /usr/bin/python3 icons/sweep/run_sweep.py run --seed9-only --bit-sweep --jobs 8
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=.:build /usr/bin/python3 icons/sweep/run_sweep.py --results icons/sweep/full_validation run \
  --sample-ids icons/sweep/sample_ids_full.json --jobs 8 \
  --name CSiLIF-N512-s9 --name CSiLIF-N64-s9 --name SiLIF-N512-s9 --name SiLIF-N64-s9 \
  --name adLIF-N512-s9 --name adLIF-N64-s9 \
  --name LIF-N512-s9-lr0.01-d0.25 --name LIF-N64-s9-lr0.01-d0.25
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \
  /usr/bin/python3 icons/sweep/summarize.py
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \
  PYTHONPATH=.:build /usr/bin/python3 -m pytest -q icons/sweep/test_sweep.py
env CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 \
  ctest --test-dir build --output-on-failure -j 8
```

Mutation checks (each applied alone and reverted immediately): (1) replacing the generated YAML's dynamic `neuron_bits` lookup with literal `49` made `test_arch_neuron_bits_are_read_from_mutable_p3_source` fail because a source mutation to 50 no longer reached the YAML; (2) changing the headline usable set to include collapsed rows made `test_summarize_excludes_collapsed_from_mean_but_reports_count` fail with `assert 3 == 2`. Both focused pytest commands exited 1.
