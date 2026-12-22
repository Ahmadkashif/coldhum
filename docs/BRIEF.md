# Customer brief: P4 Gradient Lab (Coldhum)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Small add-on

**Customer:** Commercial refrigeration service companies

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "The tech listens to the compressor twice a year; the leak starts between visits."

**Evidence:** Unsourced (model-written) · fit inferred. Research vault entry `niches/hvac-contractors/refrigeration-specialists/build.md`.

## What changes in the build

- The autograd, regression and FSDD MLP stay as specced.
- Add a two-class healthy-versus-failing machine task, trained with the same NumPy softmax and MLP on the machine-sound set picked in P2 (its pumps and fans are the nearest public stand-in for a compressor).
- The calibration tools become the point: a technician acts on the probability, so it has to mean what it says.

## The demo you show

Show a probability for each clip next to a reliability diagram.

## The number that answers the pain

Accuracy and expected calibration error (ECE) on held-out machines.

## Interview line

> A failure alarm that says 90% has to be right about 9 times in 10, so I measured calibration, not just accuracy.

## Limits and guardrails

- This is the weakest pick. There is no compressor audio, and the vault's own fix uses temperature and pressure sensors, not sound.
- The $500-1,500 emergency call against $200-400 scheduled is unsourced.
