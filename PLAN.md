# PLAN: P4 Gradient Lab (Coldhum)

Status: waiting for approval. No build code exists yet. Numbers marked "checked" come from throwaway scikit-learn runs on 22 Dec 2026. They show what is feasible and are not results. All other numbers are estimates.

## a. Scope

**From the spec**

- A scalar autograd engine (`Value`) with neurons, layers and an MLP. Matches PyTorch on 20 random graphs. Learns the two-moons toy set.
- A gradient checker (central differences) for any NumPy function.
- A linear-regression SNR estimator on P3's benchmark: closed form and gradient descent, four learning rates, conditioning before and after standardizing.
- Softmax regression and an MLP with hand-written backprop, on P2's spoken-digit features. Official split and leave-one-speaker-out.
- A PyTorch port with the same loss and the same gradients.
- Calibration: temperature scaling, ECE, reliability diagram, entropy, KL, and CE = H + KL.
- `REPORT.md`.

**From the customer brief (wins over the spec)**

- The same NumPy softmax and MLP, trained on healthy versus failing machines (MIMII).
- Accuracy and ECE on machines held out of training.
- A demo with a probability for each clip beside a reliability diagram.

**What the checks already say about the customer part**

| Question | Checked result (AUC, 0.5 is guessing) |
|---|---|
| Fan seen in training, new blocks, MLP, level number removed | 0.93, 0.99, 0.97, 1.00 for the four fans |
| Fan never seen, softmax, all 78 numbers | 0.52, 0.78, 0.78, 0.13 |
| Fan never seen, only "how far is the loudness from this fan's healthy loudness" | 0.94, 0.98, 0.87, 1.00 |

So the classifier probably fails on a new fan, is reversed on fan 06, and loses to a level meter. I expect the honest headline to be a negative result. The useful lesson is what calibration does and does not fix when the machine changes.

**Out of scope:** the stretch goals (echo canceller, learned VAD, CNN, Adam), and any claim about compressors.

## b. Files and modules

All under `p04_gradlab/`. The `learn/` paths follow the spec.

| File | Role |
|---|---|
| `__init__.py`, `__main__.py` | Constants and paths; the argparse CLI |
| `learn/autograd.py`, `learn/nn.py` | `Value` engine; Neuron, Layer, MLP |
| `learn/gradcheck.py` | Central differences and relative error, for functions and parameter dicts |
| `learn/linreg.py` | `lstsq`, batch gradient descent, standardizing, eigenvalues of XᵀX |
| `learn/softmax.py` | Log-sum-exp, cross-entropy, hand-derived gradient, L2, mini-batch SGD |
| `learn/mlp.py` | One or two hidden layers, tanh or ReLU, manual backprop |
| `learn/train.py` | The shared SGD loop: seeds, early stopping, history |
| `learn/torch_port.py` | The same models in PyTorch, weights copied across |
| `learn/calibrate.py` | Temperature, ECE, reliability bins, entropy, cross-entropy, KL in bits and nats |
| `data_digits.py`, `data_snr.py` | P2 store and P3 manifest to arrays and splits |
| `machine/data.py` | Fan and pump arrays, feature sets, splits by block and by machine |
| `machine/evaluate.py` | The three test protocols, baselines, block bootstrap |
| `faults.py` | Fault injections |
| `plots.py`, `report.py`, `demo.py`, `deck_data.py` | Figures, `REPORT.md` from saved JSON, demo, deck data |
| `tests/`, `outputs/` | Tests; captured stdout, JSON and plots |

Imported: `load_store`, `clip_features` (P2), `load_manifest` (P3), `io`, `player`, `console` and plot style (P1). P2 and P3 stay on their build branches and are never edited.

## c. CLI

Run as `./vl -m p04_gradlab <subcommand>`. Every command that uses randomness takes `--seed`.

| Subcommand | Does | Main flags |
|---|---|---|
| `demo` | The guided demo | `--no-pause --no-play` |
| `autograd` | One small graph step by step, then 20 random graphs against PyTorch | `--graphs --depth` |
| `moons` | Trains the scalar MLP | `--points --hidden --steps --lr` |
| `gradcheck` | Checks every gradient | `--eps --model linear\|softmax\|mlp\|all --inject` |
| `snr` | SNR estimator | `--lr --steps --no-standardize --sweep` |
| `digits` | Softmax and MLP on digits | `--model --split official\|speaker-out --hidden --layers --activation --lr --l2 --batch --epochs --inject` |
| `parity` | NumPy against PyTorch | `--model --inject` |
| `calibrate` | Temperature, ECE, entropy, KL, CE = H + KL | `--task digits\|machine --bins --temperature` |
| `machine` | Healthy versus failing | `--type fan\|pump --protocol unseen\|unseen-ref\|known --features --model --prior --workers --inject` |
| `score` | Probability for one WAV | `--input --reference DIR` |
| `report`, `deck-data`, `all` | Rebuild outputs | `--only --workers` |

**Fault injections (`--inject`):**

| Fault | What it shows |
|---|---|
| `lr-too-high` | Loss explodes past the limit set by the largest eigenvalue |
| `no-standardize` | Descent crawls on badly scaled features |
| `no-max-subtract` | Softmax overflows to NaN |
| `no-zero-grad` | Gradients pile up between steps |
| `wrong-tanh-grad` | Training still "works", gradcheck catches it |
| `probs-as-logits` | The PyTorch cross-entropy trap |
| `random-split` | Neighbouring clips on both sides make fan scores look better |
| `gain` | A microphone 12 dB louder at test time |
| `shuffled-labels` | Accuracy must fall to chance |

## d. Data and downloads

| Set | Use | Licence |
|---|---|---|
| FSDD features from P2, 3,000 clips x 78 (checked) | Digits | CC BY-SA 4.0 |
| P3 benchmark, `noise` subset, 80 dev and 200 test clips (checked) | SNR estimator | CC BY-SA 4.0 and CC BY 4.0 parts |
| MIMII fans from P2, 4 fans, 300 healthy and 100 faulty each (checked) | Machine task | CC BY-SA 4.0 |
| MIMII pumps, 4 pumps, same slice | Machine task, second type | CC BY-SA 4.0 |

**Pumps: I recommend fetching them.** Four held-out machines is very thin, and the brief names pumps. A dry run of P2's tool worked: 2.94 GB to transfer, about 0.5 GB kept, and every pump has at least 100 faulty clips. The fan fetch took about 20 minutes, mostly waiting on the network. Rules: fan results are finished and saved first, the settings are then frozen, and pumps are run once as a fresh test. If the fetch fails or takes over 45 minutes, I ship with fans only and say so.

**Splits**

- Digits: official test split. Validation is takes 5 to 9 of the training clips. Leave-one-speaker-out has six folds.
- SNR: fit on dev talks, test on test talks. The four versions of one talk never straddle a split.
- Machines: neighbouring clips stay in one block, and a block stays on one side.

No audio, features or model files are committed. Plots and logs are, and `NOTICE.md` lists their sources.

## e. Packages

**Nothing to install.** numpy, scipy, matplotlib, scikit-learn, torch (CPU) and pytest are already there. scikit-learn is used for checks and `make_moons` only.

## f. The machine test, fixed before the build

**Three protocols**

1. **Unseen machine.** Train on three, test on the fourth. This is the brief's number.
2. **Unseen machine with its own healthy reference.** The same, but features are measured relative to healthy clips of the test machine. It mimics a technician recording a good unit at the first visit. No faulty clip of that machine is used.
3. **Known machine.** All machines are in training, whole blocks are held out.

**Four feature sets**

1. **Loudness only.** Level, and distance from healthy level. A plain level is not enough, because faulty clips can be louder or quieter.
2. **All 78 numbers** from P2.
3. **Level removed.** Drops the one number that a volume change moves.
4. **Loudness plus level removed.** Shows whether the sound's shape adds anything.

**Does it learn anything beyond loudness?** I answer from set 4 against set 1, per machine, with intervals that resample whole blocks. Two more checks:

- Can level be predicted from the level-removed features? Checked: partly, R² 0.29, because a louder fan stands out more from the factory noise.
- Faulty clips whose level lies inside the healthy range. Checked: only 25, 15, 26 and 0 clips on the four fans, so this is a weak check and will be labelled so.

**Reported for each run:** accuracy, balanced accuracy, AUC, ECE and log loss, next to "always say healthy". That baseline scores 75% on the full slice, so plain accuracy alone misleads.

**Calibration.** Temperature is fitted without the test machine, in two ways: on held-out blocks of the training machines, and on training machines that were themselves left out. I expect the second to be more honest. One temperature cannot repair a reversed ranking, and the deck will show that on fan 06.

**Base rate.** One clip in four is faulty here because we chose the slice that way. In the field it would be far lower. `--prior` shows how the probability changes.

Settings (hidden size, L2, steps) are chosen on training machines only. I have already looked at these fans in the checks above, and the report will say so.

## g. Tests

| Criterion | Test | Risk |
|---|---|---|
| [V] Autograd matches PyTorch within 1e-6, 20 graphs | `test_autograd.py` | Low |
| [S] Moons MLP reaches 100% train accuracy | `test_autograd.py`, saved run plus a short live one | Low |
| [V] Gradcheck under 1e-6 for linear, softmax, MLP | `test_gradcheck.py`, every parameter tensor | Low; ReLU inputs are kept away from the kink |
| [V] GD within 1e-3 of `lstsq` | `test_linreg.py` | Low when standardized |
| [V] SNR error beats predict-the-mean | `test_linreg.py`. Checked: 3.25 dB against 6.25 dB | Low |
| [E] Softmax and MLP beat nearest average | `test_digits.py`. Checked: 96.0% and 96.7% against P2's 84.0% | Low |
| Leave-one-speaker-out reported and explained | `test_digits.py`, table complete. Checked: 55% to 82% by speaker | Low |
| [E] MLP at least as good as softmax | `test_digits.py` | **May xfail**, the gap is small |
| [V] PyTorch loss and gradients within 1e-5 | `test_parity.py` | Low |
| [E] ECE drops after temperature scaling | `test_calibrate.py` | **May xfail** on digits, where ECE may already be small |
| [V] CE = H + KL within 1e-9 | `test_calibrate.py` | Low |
| Brief: accuracy and ECE on held-out machines | `test_machine.py`: no leakage across blocks or machines, table complete | Low; no pass mark is set |

Also: ECE on a hand-worked example, softmax against scikit-learn, every fault has its symptom, and the level-removed features do not move under a gain change.

## h. The demo, step by step

About 4 minutes with sound.

| Time | The user sees | The user hears |
|---|---|---|
| 0:00 | The customer's problem, and "these are fans, not compressors" | |
| 0:20 | A tiny graph: forward numbers, then gradients flowing back | |
| 1:00 | One softmax step by hand: p − y, and the loss falls | |
| 1:30 | A healthy and a failing clip, each with a probability | Two fan clips |
| 2:15 | Eight clips from a fan the model never heard, each with a probability, beside a text reliability diagram | One clip it gets wrong |
| 3:00 | Before and after temperature scaling: what "90%" really meant | |
| 3:30 | The verdict table: unseen, with reference, known; against loudness only | |

## i. Deck outline

`tours/p04.html`, about 22 slides on `deck.css` and `deck.js`.

| # | Slide | Widget |
|---|---|---|
| 1 | Title: "When it says 90%, is it right 9 times in 10?" | |
| 2 | Watch it run | |
| 3 | Where it fits, and why this is the weakest customer pick | |
| 4 | Slope by nudging | Drag the point and the nudge size |
| 5 | The chain rule on a graph | Step the backward pass |
| 6 | Two moons | Decision boundary over training |
| 7 | Check every gradient | Nudge size against error |
| 8 | A line through noise: the SNR estimator | Predicted against true SNR |
| 9 | Learning rate | Slider, with one that diverges |
| 10 | Why standardize | Bowl shape before and after |
| 11 | Softmax and p − y | Drag the scores |
| 12 | Cross-entropy, entropy and KL | Drag two distributions |
| 13 | Digits: results and confusion | Pick a digit |
| 14 | A new voice | Speaker table |
| 15 | Backprop by hand, shapes first | Step through the layers |
| 16 | Same numbers in PyTorch | |
| 17 | Calibration and temperature | Temperature slider, reliability diagram |
| 18 | The fan test: three protocols | Pick protocol and features |
| 19 | Is it only loudness? | Level scatter by fan |
| 20 | Break it | |
| 21 | Files to read, and defend it aloud | Reveal questions |
| 22 | Quick check | Seven questions |

Slide 3 says it plainly: there is no compressor audio, the research note's own fix uses temperature and pressure sensors, and the problem statement is unsourced. The $500 to $1,500 figure is not used. Fan audio in the deck is credited to Hitachi under CC BY-SA 4.0.

## j. Compute

| Command | Estimated time |
|---|---|
| `autograd`, `gradcheck`, `parity`, `calibrate` | Seconds each |
| `moons` (scalar Python) | About 1 min |
| `snr` (features cached after the first run, about 17 s checked) | Under 30 s |
| `digits`, both splits, both models | About 1 min |
| `machine`, all protocols and feature sets | 1 to 2 min on 4 processes |
| Pump features | About 20 s after the fetch |
| Full test suite | About 1 min |

Nothing needs a GPU. Multi-core steps follow the quiet-window rules, use at most 4 single-thread processes, and take `--workers`. Nothing here is a timing benchmark, so I expect to claim no window.

## k. Risks, questions and build order

**Risks**

1. The machine classifier may be worse than guessing on an unseen fan. It is reported as measured.
2. Four machines per type is a tiny sample. Every per-machine number is shown, never only the mean.
3. Faults may be tied to recording sessions. Blocks reduce this but cannot rule it out.
4. The SNR labels take only four values, so the estimator is tested on a coarse scale.
5. ECE on a few hundred clips is noisy. Bin counts and intervals are shown.

**Questions**

1. **Pumps.** OK to fetch 2.94 GB with P2's tool, run from its folder without editing it, after the fan results are saved?
2. **Headline.** Default: protocol 1 (unseen machine, no reference) is the headline because the brief asks for held-out machines. Protocol 2 sits beside it as the practical setup. OK?
3. **Fan audio in the deck.** Default: two or three short clips, credited, in `assets/p04/` only and never in the repo. OK?

**Build order**

1. Autograd, `nn`, moons, gradcheck.
2. SNR estimator.
3. Softmax and MLP on digits, both splits.
4. PyTorch port and parity.
5. Calibration tools.
6. Fans: data, protocols, baselines, results. Freeze the settings.
7. Pumps, run once.
8. Demo, report, README, `NOTICE.md`.
9. Deck. Then push, open the PR and send the finish report.
