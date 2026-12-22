# Customer brief: P4 Gradient Lab (Coldhum)

From `learning/research_notes/project-customer-briefs.md`, written 22 Dec 2026 around the user's pick. Page: https://claude.ai/artifact/QxpTtjo35z6ZncwyL9KsLu

**Scope:** Small add-on

**Customer:** Commercial refrigeration service companies

**Their pain:** "The tech listens to the compressor twice a year; the leak starts between visits."

**Evidence:** Unsourced (model-written) · fit inferred. Vault entry `niches/hvac-contractors/refrigeration-specialists/build.md` in `~/Desktop/code/problem-discovery-index/problem-index/`.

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

## Before saying it in public

- This is the weakest pick. There is no compressor audio, and the vault's own fix uses temperature and pressure sensors, not sound.
- The $500-1,500 emergency call against $200-400 scheduled is unsourced.
