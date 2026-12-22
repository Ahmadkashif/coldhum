"""Command line for P4 Gradient Lab (Coldhum).

    ./vl -m p04_gradlab demo                     the guided demo
    ./vl -m p04_gradlab machine --type fan       healthy or failing, every protocol
    ./vl -m p04_gradlab <subcommand> -h

Every knob is a flag here.
"""
from __future__ import annotations

import argparse
import contextlib
import re
import sys
from pathlib import Path

from p04_gradlab import DEFAULT_SEED, MAX_WORKERS, OUTPUT_DIR, PACKAGE_DIR, commands as c
from p04_gradlab.faults import FAULTS
from p04_gradlab.learn.calibrate import DEFAULT_BINS
from p04_gradlab.learn.gradcheck import DEFAULT_NUDGE
from p04_gradlab.learn.mlp import ACTIVATIONS
from p04_gradlab.machine.data import FEATURE_SETS, PROTOCOLS, REFERENCE_BLOCKS
from p04_gradlab.machine.evaluate import MODELS
from p04_gradlab.snr import MATCH_STEPS

KINDS = ("fan", "pump")

LOCAL_DATA = re.compile(re.escape(str(PACKAGE_DIR.parent.parent)) + r"/[^/]+/data/")

# Everything the deck shows. `all` runs these and saves each printout to outputs/<name>.txt.
ALL_RUNS = [
    ("autograd", ["autograd"]), ("moons", ["moons"]), ("gradcheck", ["gradcheck"]),
    ("gradcheck_bug", ["gradcheck", "--model", "mlp", "--inject", "wrong-tanh-grad"]), ("snr", ["snr"]),
    ("digits_official", ["digits"]), ("digits_speaker_out", ["digits", "--split", "speaker-out"]),
    ("parity_softmax", ["parity", "--model", "softmax"]), ("parity_mlp", ["parity"]),
    ("parity_trap", ["parity", "--inject", "probs-as-logits"]),
    ("machine_fan", ["machine"]), ("machine_pump", ["machine", "--type", "pump"]),
    ("calibrate", ["calibrate"]), ("faults", ["faults"]), ("demo", ["demo", "--no-pause", "--no-play"]), ("report", ["report"]),
]


class Tee:
    """Print to the screen and to a file, without this computer's folder names."""

    def __init__(self, *streams) -> None:
        self.streams = streams

    def write(self, text: str) -> None:
        for s in self.streams:
            s.write(LOCAL_DATA.sub("data/", text))

    def flush(self) -> None:
        for s in self.streams:
            s.flush()

    def isatty(self) -> bool:
        return False


def run_all(args) -> None:
    for name, argv in ALL_RUNS:
        if args.only and name not in args.only:
            continue
        with open(OUTPUT_DIR / f"{name}.txt", "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
            print("$ ./vl -m p04_gradlab " + " ".join(argv))
            main(argv)


def add_learning_commands(sub) -> None:
    p = sub.add_parser("autograd", help="one neuron step by step, then random graphs against PyTorch")
    p.add_argument("--graphs", type=int, default=20)
    p.add_argument("--depth", type=int, default=12, help="operations per graph")
    p.set_defaults(run=c.run_autograd)
    p = sub.add_parser("moons", help="train a network made of single numbers")
    p.add_argument("--points", type=int, default=60)
    p.add_argument("--noise", type=float, default=0.08)
    p.add_argument("--hidden", type=int, default=6)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=1.0)
    p.set_defaults(run=c.run_moons)
    p = sub.add_parser("gradcheck", help="check every gradient against a nudge")
    p.add_argument("--eps", type=float, default=DEFAULT_NUDGE, help="size of the nudge")
    p.add_argument("--model", choices=("linear", "softmax", "mlp", "all"), default="all")
    p.add_argument("--inject", choices=("none", "wrong-tanh-grad"), default="none")
    p.set_defaults(run=c.run_gradcheck)
    p = sub.add_parser("snr", help="guess a recording's SNR with linear regression")
    p.add_argument("--lr", type=float, help="default: 0.9 of the largest stable rate")
    p.add_argument("--steps", type=int, default=MATCH_STEPS)
    p.set_defaults(run=c.run_snr)


def add_digit_commands(sub) -> None:
    p = sub.add_parser("digits", help="softmax and network on spoken digits")
    p.add_argument("--model", choices=(*MODELS, "both"), default="both")
    p.add_argument("--split", choices=c.SPLITS, default="official")
    p.add_argument("--hidden", type=int, default=64, help="neurons per hidden layer")
    p.add_argument("--layers", type=int, choices=(1, 2), default=1)
    p.add_argument("--activation", choices=ACTIVATIONS, default="tanh")
    for flag, kind in (("--lr", float), ("--l2", float), ("--batch", int), ("--epochs", int)):
        p.add_argument(flag, type=kind)
    p.add_argument("--inject", choices=("none", "no-zero-grad", "wrong-tanh-grad"), default="none")
    p.set_defaults(run=c.run_digits, seed=None)
    p = sub.add_parser("parity", help="NumPy against PyTorch")
    p.add_argument("--model", choices=MODELS, default="mlp")
    p.add_argument("--inject", choices=("none", "probs-as-logits"), default="none")
    p.set_defaults(run=c.run_parity)
    p = sub.add_parser("calibrate", help="temperature, ECE, entropy and KL, from saved results")
    p.add_argument("--task", choices=("digits", "machine", "all"), default="all")
    p.add_argument("--kind", choices=KINDS, default="fan")
    p.add_argument("--bins", type=int, default=DEFAULT_BINS)
    p.add_argument("--temperature", type=float, help="force one temperature on the digits")
    p.set_defaults(run=c.run_calibrate)


def add_machine_commands(sub) -> None:
    p = sub.add_parser("machine", help="healthy or failing, on machines the model has not met")
    p.add_argument("--type", choices=KINDS, default="fan")
    p.add_argument("--protocol", choices=PROTOCOLS, nargs="*")
    p.add_argument("--features", choices=FEATURE_SETS, nargs="*")
    p.add_argument("--model", choices=MODELS, nargs="*")
    p.add_argument("--reference-blocks", type=int, default=REFERENCE_BLOCKS, help="healthy blocks of 25 clips per machine")
    p.add_argument("--inject", choices=("none", "random-split", "gain", "shuffled-labels"), default="none")
    p.add_argument("--workers", type=int, default=1, help=f"processes, at most {MAX_WORKERS}")
    p.set_defaults(run=c.run_machine)
    p = sub.add_parser("score", help="chance that one recording is a failing machine")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="folder with healthy recordings of the same machine")
    p.add_argument("--features", choices=FEATURE_SETS, default="level+shape")
    p.add_argument("--model", choices=MODELS, default="softmax")
    p.add_argument("--prior", type=float, default=0.02, help="share of machines really failing in the field (a guess)")
    p.set_defaults(run=c.run_score)
    p = sub.add_parser("faults", help="nine planted mistakes and their symptoms")
    p.add_argument("--only", choices=list(FAULTS), nargs="*")
    p.set_defaults(run=c.run_faults)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="./vl -m p04_gradlab", description="Learn from errors, and know how sure to be.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="the guided customer demo")
    p.add_argument("--no-pause", action="store_true")
    p.add_argument("--no-play", action="store_true")
    p.add_argument("--prior", type=float, default=0.02, help="share of machines really failing in the field (a guess)")
    p.set_defaults(run=c.run_demo)
    add_learning_commands(sub)
    add_digit_commands(sub)
    add_machine_commands(sub)
    sub.add_parser("report", help="rebuild REPORT.md from saved results").set_defaults(run=c.run_report)
    p = sub.add_parser("deck-data", help="write the data behind the deck's widgets")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=c.run_deck_data)
    p = sub.add_parser("all", help="run everything the deck shows and save the printouts")
    p.add_argument("--only", nargs="*")
    p.set_defaults(run=run_all)
    for name in ("autograd", "moons", "digits", "parity", "machine"):
        sub.choices[name].add_argument("--seed", type=int, default=None if name == "digits" else DEFAULT_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        return args.run(args) or 0
    except FileNotFoundError as error:
        print(f"missing: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
