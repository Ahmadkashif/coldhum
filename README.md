# Coldhum

Hears a refrigeration compressor going bad between service visits.

P4 of a 20-build voice AI portfolio: **Gradient Lab**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Commercial refrigeration service companies.

**The problem, in their words** (paraphrased from research notes): "The tech listens to the compressor twice a year; the leak starts between visits."

**Status:** Built. This is a lesson in honest probabilities, not a product. Read "What this does not show" first.

## What it does

It builds machine learning from single multiplications: automatic gradients, regression, softmax and a small neural network, all in NumPy and checked against PyTorch. Then it asks two questions of every model. Is it right? And when it says 90%, is it right 9 times in 10?

It answers them on spoken digits, and on healthy and failing factory fans and pumps.

## Results: healthy or failing

Always saying "healthy" is right 71% of the time. AUC is the chance that a failing clip scores above a healthy one; 0.5 is guessing. ECE is the average gap between the stated chance and the truth.

| Tested on | Features | Fans: right | AUC | ECE | Pumps: right | AUC | ECE |
|---|---|---|---|---|---|---|---|
| **New machine** (headline) | all 78 numbers | 49% | 0.55 | 0.41 | 78% | 0.86 | 0.15 |
| **New machine** (headline) | loudness only | 77% | 0.78 | 0.23 | 82% | 0.77 | 0.10 |
| New machine, with 50 healthy clips of it | all 78 numbers | 76% | 0.61 | 0.16 | 77% | 0.79 | 0.15 |
| New machine, with 50 healthy clips of it | loudness only | 81% | 0.90 | 0.15 | 82% | 0.80 | 0.13 |
| Known machine, new recordings | all 78 numbers | 89% | 0.93 | 0.06 | 92% | 0.95 | 0.05 |
| Known machine, new recordings | loudness only | 90% | 0.88 | 0.08 | 83% | 0.80 | 0.12 |

- The pumps are the clean test. The settings were frozen before that data was downloaded, and it was run once.
- On a new fan the model fails, and it is sure of itself. When it was most sure, it said 97% and was right 23% of the time. A loudness meter does better.
- On a new pump the model ranks clips better than a loudness meter (AUC 0.86 against 0.77). But the meter is right more often at the 50% bar, and its probabilities are closer to the truth.
- One temperature can't repair the fans. On fan 06 the order is reversed (AUC 0.13), and temperature never changes the order.

## Results: spoken digits

| Tested on | Nearest average | Softmax | Network |
|---|---|---|---|
| Speakers heard in training | 83.7% | 96.7% | 98.0% |
| New speakers | 61.1% | 69.1% | 67.7% |

On known speakers a temperature cuts the network's ECE from 0.037 to 0.008. On new speakers the same method makes it worse.

All tables: `REPORT.md`.

## What this does not show

- **There is no compressor audio.** We found no public set of failing compressors. Fans and pumps stand in.
- The usual fix in the trade is temperature and pressure sensors. This build was not compared with one.
- There are four machines of each type. That is a small sample.
- In the scored clips, 100 of every 350 are failing because we chose them that way. The real failure rate is unknown. `--prior` shows how much it matters.
- Not built: the echo canceller, the learned voice detector and the small CNN from the stretch goals.

## Run it

From this folder:

```
./vl -m p04_gradlab demo                        # the guided tour; add --no-play for no sound
./vl -m p04_gradlab gradcheck --inject wrong-tanh-grad
./vl -m p04_gradlab digits --split speaker-out
./vl -m p04_gradlab machine --type pump --protocol unseen --features level
./vl -m p04_gradlab score --input clip.wav --reference healthy_clips/ --prior 0.02
./vl -m p04_gradlab faults                      # nine planted mistakes
./vl -m p04_gradlab report                      # rebuild REPORT.md
./vl -m pytest p04_gradlab -q
```

It reads P2's feature store and P3's noise benchmark. To build the machine data, run `./vl -m p02_features fetch-machine --type pump`, then `./vl -m p02_features store build --set machine --type pump`. The same works for `fan`.

The slowest command is `machine --type fan`: 6 min 8 s in one process. With `--workers 4` it took 2 min 5 s and saved the same results. Both were timed once on a shared, busy machine.

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, matplotlib, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `REPORT.md`: every table and plot.
- `PLAN.md`: the plan this build followed.
- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p04.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
