# P4 Gradient Lab (Coldhum): report

Every number comes from a saved run in `p04_gradlab/outputs/`. Rebuild this file with `./vl -m p04_gradlab report`.

## 1. Gradients

- Autograd matches PyTorch on 20 random graphs. Largest gradient gap: 9e-16.
- The scalar network first gets all 60 two-moons points right at step 86. It still slips now and then until step 143.
- The worst gradient check error is 2e-10. The limit is 1e-6.

![Two moons](p04_gradlab/outputs/moons.png)

## 2. Guessing the SNR of a recording

Seven numbers per clip, fitted on 80 clips from P3's dev talks, tested on 200 clips from other talks.

- Mean error: **3.18 dB**. Always guessing the average: 6.25 dB.
- Gradient descent and the direct solution differ by at most 3e-13.

| Fraction of the largest stable rate | Loss at start | Loss at end | Steps run |
|---|---|---|---|
| 0.01 | 131.2 | 24.7 | 400 |
| 0.1 | 131.2 | 11.6 | 400 |
| 0.9 | 131.2 | 4.1 | 400 |
| 1.05 | 131.2 | 1.08e+12 | 131 |

One step size past the limit and the loss explodes. The limit is 2 divided by the steepest curvature.

| Inputs | Steepest curvature | Flattest | Condition number | Loss after 400 steps |
|---|---|---|---|---|
| standardized | 8.04 | 0.0187 | 429 | 5.46 |
| raw | 8.39e+03 | 0.000453 | 1.85e+07 | 21.58 |

Best possible loss: 3.70. Raw inputs have one very steep direction. It forces tiny steps, so the flat directions barely move.

![SNR](p04_gradlab/outputs/snr.png)

## 3. Spoken digits

78 numbers per clip from P2. 2,400 clips train, 300 validate, 300 test.

| Model | Official split | george | jackson | lucas | nicolas | theo | yweweler | Mean of new speakers |
|---|---|---|---|---|---|---|---|---|
| Nearest average (P2) | 83.7% | 54.2% | 72.4% | 58.8% | 46.4% | 79.2% | 55.8% | 61.1% |
| softmax | 96.7% | 64.8% | 73.4% | 67.2% | 54.8% | 82.6% | 71.6% | 69.1% |
| mlp | 98.0% | 61.0% | 72.2% | 63.6% | 55.0% | 81.0% | 73.2% | 67.7% |

The official split shares speakers between training and test. With a new speaker, both models lose 28 to 30 points. They learned six voices as much as ten digits. The network wins on known speakers and loses slightly on new ones: more freedom means it fits the training voices more closely.

The nearest-average row is recomputed here and scores one clip less than P2's own printout (84.0%).

![Digits](p04_gradlab/outputs/digits_official.png)
![Speakers](p04_gradlab/outputs/digits_speakers.png)

## 4. Calibration

| Tested on | Model | T | Right | Says | Says with T | ECE | ECE with T |
|---|---|---|---|---|---|---|---|
| same speakers | softmax | 0.58 | 96.7% | 90.7% | 96.0% | 0.065 | 0.017 |
| same speakers | mlp | 0.63 | 98.0% | 94.8% | 97.7% | 0.037 | 0.008 |
| new speakers | softmax | 0.48 | 69.1% | 78.4% | 89.3% | 0.093 | 0.203 |
| new speakers | mlp | 0.56 | 67.7% | 81.3% | 88.9% | 0.136 | 0.213 |

On known speakers the models are too modest, so T is below 1 and sharpens them. ECE falls. On new speakers the same T makes ECE worse: the model is now too sure, and T sharpens it further. A temperature is only as good as the data it was fitted on.

- Entropy of the network's answers: 0.23 bits when right, 1.32 bits when wrong.
- Cross-entropy = entropy + KL holds on every test clip, to 2e-16.

![Calibration](p04_gradlab/outputs/calibration_digits.png)

## 5. Healthy or failing: the customer task

**There is no compressor audio here.** These are factory fans and pumps from MIMII (Hitachi, CC BY-SA 4.0). It is the weakest customer match in the portfolio, and the usual fix in the trade is temperature and pressure sensors.

How it is tested:

- Four machines of each type. 350 scored clips each: 250 healthy, 100 failing.
- The first 50 healthy clips of each machine are its reference. They are never scored.
- Settings are chosen on the training machines only.
- AUC is the chance that a failing clip scores above a healthy one. 0.5 is guessing.
- "ECE with T" uses a temperature fitted on training machines the model had not met.

The headline is the unseen machine, softmax, all 78 numbers. On fans: AUC 0.55, 48.6% right, ECE 0.41. A loudness meter on the same clips: AUC 0.78.

### Fans (looked at before the settings were fixed)

Always saying "healthy" is right 71.4% of the time.

| Tested on | Features | Model | Right | Balanced | AUC | ECE | ECE with T | AUC per machine |
|---|---|---|---|---|---|---|---|---|
| 1. unseen machine | all 78 numbers | softmax | 48.6% | 53.3% | 0.546 | 0.409 | 0.267 | 0.54 / 0.74 / 0.78 / 0.13 |
| 1. unseen machine | all 78 numbers | mlp | 48.6% | 53.5% | 0.546 | 0.401 | 0.269 | 0.54 / 0.74 / 0.78 / 0.12 |
| 1. unseen machine | loudness only | softmax | 76.9% | 66.2% | 0.779 | 0.235 | 0.246 | 0.65 / 0.70 / 0.76 / 1.00 |
| 1. unseen machine | loudness only | mlp | 75.3% | 65.1% | 0.778 | 0.242 | 0.233 | 0.65 / 0.70 / 0.76 / 1.00 |
| 1. unseen machine | level removed (77) | softmax | 50.9% | 55.5% | 0.541 | 0.400 | 0.266 | 0.53 / 0.73 / 0.80 / 0.11 |
| 1. unseen machine | level removed (77) | mlp | 51.0% | 55.6% | 0.541 | 0.384 | 0.273 | 0.53 / 0.73 / 0.80 / 0.10 |
| 1. unseen machine | loudness + level removed | softmax | 54.5% | 59.5% | 0.668 | 0.377 | 0.298 | 0.57 / 0.74 / 0.85 / 0.51 |
| 1. unseen machine | loudness + level removed | mlp | 55.1% | 60.8% | 0.683 | 0.367 | 0.298 | 0.58 / 0.74 / 0.86 / 0.54 |
| 2. unseen, with a healthy reference | all 78 numbers | softmax | 76.4% | 61.0% | 0.615 | 0.159 | 0.229 | 0.54 / 0.83 / 0.84 / 0.24 |
| 2. unseen, with a healthy reference | all 78 numbers | mlp | 75.4% | 59.5% | 0.615 | 0.159 | 0.196 | 0.54 / 0.82 / 0.85 / 0.24 |
| 2. unseen, with a healthy reference | loudness only | softmax | 81.4% | 69.5% | 0.898 | 0.154 | 0.160 | 0.85 / 0.95 / 0.79 / 1.00 |
| 2. unseen, with a healthy reference | loudness only | mlp | 75.8% | 68.1% | 0.886 | 0.232 | 0.226 | 0.79 / 0.97 / 0.79 / 1.00 |
| 2. unseen, with a healthy reference | level removed (77) | softmax | 77.2% | 62.4% | 0.617 | 0.155 | 0.232 | 0.53 / 0.84 / 0.84 / 0.25 |
| 2. unseen, with a healthy reference | level removed (77) | mlp | 77.2% | 62.3% | 0.618 | 0.153 | 0.215 | 0.54 / 0.84 / 0.85 / 0.24 |
| 2. unseen, with a healthy reference | loudness + level removed | softmax | 78.6% | 65.8% | 0.792 | 0.116 | 0.165 | 0.64 / 0.87 / 0.90 / 0.76 |
| 2. unseen, with a healthy reference | loudness + level removed | mlp | 80.4% | 67.8% | 0.795 | 0.112 | 0.165 | 0.61 / 0.88 / 0.91 / 0.79 |
| 3. known machine, new blocks | all 78 numbers | softmax | 89.4% | 84.2% | 0.929 | 0.063 | 0.065 | 0.81 / 0.96 / 0.98 / 0.97 |
| 3. known machine, new blocks | all 78 numbers | mlp | 92.1% | 88.2% | 0.955 | 0.048 | 0.047 | 0.88 / 0.97 / 0.99 / 0.98 |
| 3. known machine, new blocks | loudness only | softmax | 90.1% | 83.1% | 0.884 | 0.079 | 0.077 | 0.87 / 0.87 / 0.80 / 1.00 |
| 3. known machine, new blocks | loudness only | mlp | 90.4% | 83.8% | 0.879 | 0.069 | 0.069 | 0.87 / 0.84 / 0.81 / 1.00 |
| 3. known machine, new blocks | level removed (77) | softmax | 87.6% | 81.6% | 0.913 | 0.061 | 0.065 | 0.80 / 0.96 / 0.95 / 0.95 |
| 3. known machine, new blocks | level removed (77) | mlp | 90.6% | 86.1% | 0.939 | 0.046 | 0.058 | 0.85 / 0.97 / 0.97 / 0.97 |
| 3. known machine, new blocks | loudness + level removed | softmax | 93.6% | 90.5% | 0.973 | 0.048 | 0.047 | 0.92 / 0.99 / 0.99 / 1.00 |
| 3. known machine, new blocks | loudness + level removed | mlp | 94.3% | 91.5% | 0.977 | 0.039 | 0.038 | 0.92 / 0.99 / 0.99 / 1.00 |

![fans](p04_gradlab/outputs/machine_fan.png)

### Does it learn anything beyond loudness?

This compares "loudness + level removed" with "loudness only" on the same clips. The interval resamples whole blocks.

**Fans**

| Tested on | Model | Change in AUC | 95% interval |
|---|---|---|---|
| 1. unseen machine | softmax | -0.111 | -0.180 to -0.041 |
| 1. unseen machine | mlp | -0.096 | -0.164 to -0.025 |
| 2. unseen, with a healthy reference | softmax | -0.106 | -0.164 to -0.041 |
| 2. unseen, with a healthy reference | mlp | -0.090 | -0.159 to -0.015 |
| 3. known machine, new blocks | softmax | +0.089 | +0.036 to +0.145 |
| 3. known machine, new blocks | mlp | +0.097 | +0.037 to +0.163 |

Softmax, in words:

- Fans, 1. unseen machine: adding the shape of the sound to loudness **hurts** (-0.11 AUC).
- Fans, 2. unseen, with a healthy reference: adding the shape of the sound to loudness **hurts** (-0.11 AUC).
- Fans, 3. known machine, new blocks: adding the shape of the sound to loudness **helps** (+0.09 AUC).

## 6. Planted mistakes

| Fault | Measured | Right | Broken | Why |
|---|---|---|---|---|
| `lr-too-high` | SNR loss after 200 steps | 8.17 | 1.1e+12 | past 2 / curvature every step overshoots |
| `no-standardize` | SNR loss after 200 steps | 8.17 | 25.6 | one steep direction forces tiny steps everywhere |
| `no-max-subtract` | log-probability of a sure answer | -4.54e-05 | -inf | exp(1000) overflows, then inf / inf |
| `no-zero-grad` | digit accuracy, validation | 0.943 | 0.61 | old gradients pile up, so the steps grow without limit |
| `wrong-tanh-grad` | gradient check error, first layer | 1.73e-10 | 0.403 | training still runs; only the check sees it |
| `probs-as-logits` | digit training loss after 10 epochs | 0.166 | 0.636 | softmax applied twice flattens the gradient |
| `random-split` | fan AUC, known machines, level removed | 0.913 | 0.918 | neighbouring clips leak across the split |
| `gain` | fan accuracy, loudness only, microphone +12 dB | 0.814 | 0.286 | a loudness meter calls every clip failing |
| `shuffled-labels` | fan AUC, known machines | 0.929 | 0.412 | nothing to learn, so the score must be near 0.5 |
