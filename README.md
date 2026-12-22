# Coldhum

Hears a refrigeration compressor going bad between service visits.

P4 of the voice AI study track: **Gradient Lab**. Private repo.

**Customer:** Commercial refrigeration service companies.

**Their pain:** "The tech listens to the compressor twice a year; the leak starts between visits."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p04_gradlab demo
./vl -m pytest p04_gradlab -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p04.html`
- `CLAUDE.md`: the rules the building agent follows.
