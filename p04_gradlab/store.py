"""Save and load results, so tables, plots, the report and the deck share one source.

What it is: small JSON files in outputs/. The machine results keep each clip's
probability, so any number in the deck can be recomputed from them.
Why it exists in a voice agent: a number nobody can trace back to a run is a
number nobody should trust.
"""
from __future__ import annotations

import json
from pathlib import Path

from p04_gradlab import OUTPUT_DIR

CLIP_COLUMNS = ("clip_id", "machine", "faulty", "block", "level_db")
PROBABILITY_COLUMNS = ("p", "p_blocks", "p_machines")


def save(name: str, data) -> Path:
    path = OUTPUT_DIR / f"{name}.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    return path


def load(name: str):
    path = OUTPUT_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing; run: ./vl -m p04_gradlab all")
    return json.loads(path.read_text())


def save_machine(name: str, results: list[dict]) -> Path:
    """Clip details are the same in every result, so they are stored once."""
    clips = {k: results[0][k] for k in CLIP_COLUMNS}
    clips["level_db"] = [round(v, 3) for v in clips["level_db"]]
    slim = [{k: [round(v, 5) for v in r[k]] if k in PROBABILITY_COLUMNS else r[k] for k in r if k not in CLIP_COLUMNS}
            for r in results]
    return save(name, {"clips": clips, "results": slim})


def load_machine(name: str) -> list[dict]:
    saved = load(name)
    return [r | saved["clips"] for r in saved["results"]]


def pick(results: list[dict], **wanted) -> dict:
    """The one result that matches, for example pick(results, protocol='unseen', model='mlp')."""
    wanted = {"inject": "none"} | wanted
    return next(r for r in results if all(r[k] == v for k, v in wanted.items()))
