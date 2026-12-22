"""What each subcommand prints.

What it is: one handler per subcommand. Each runs an experiment, prints a table
and saves the result for the report and the deck.
Why it exists in a voice agent: you change behaviour through flags and read
the answer in plain numbers.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from p01_phoneline.console import heading, kv, print_table, short_path
from p04_gradlab import DEFAULT_SEED, digits as dg, faults, plots, snr as snr_lab, store
from p04_gradlab.data_digits import N_DIGITS, official
from p04_gradlab.learn import calibrate as cal
from p04_gradlab.learn.autograd import Value
from p04_gradlab.learn.gradcheck import PASS_BELOW, check_parameters, numeric_gradient, relative_error
from p04_gradlab.learn.linreg import Scaler, loss_and_gradient
from p04_gradlab.learn.mlp import Net
from p04_gradlab.learn.train import TrainConfig
from p04_gradlab.machine import data as md
from p04_gradlab.machine.evaluate import MODELS, Job, gain_over, run_jobs, with_interval

SPLITS = ("official", "speaker-out")


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


# --- gradients -------------------------------------------------------------
def tiny_graph() -> dict[str, Value]:
    """One neuron and its error, small enough to check on paper."""
    x, w, b, y = Value(2.0), Value(-0.5), Value(0.25), Value(1.0)
    product = w * x
    total = product + b
    out = total.tanh()
    gap = out - y
    loss = gap ** 2
    loss.backward()
    return {"x": x, "w": w, "b": b, "w * x": product, "w * x + b": total, "tanh": out, "loss": loss}


def run_autograd(args) -> None:
    from p04_gradlab.learn.graphs import compare_with_torch, random_graph
    heading("One neuron: loss = (tanh(w * x + b) - 1) squared")
    print_table(["number", "value", "gradient"], [(k, f"{v.data:.4f}", f"{v.grad:.4f}") for k, v in tiny_graph().items()])
    gaps = [compare_with_torch(random_graph(args.seed + i, args.depth)) for i in range(args.graphs)]
    heading(f"{args.graphs} random graphs of {args.depth} steps, against PyTorch")
    kv("largest gap in a value", f"{max(g[0] for g in gaps):.1e}")
    kv("largest gap in a gradient", f"{max(g[1] for g in gaps):.1e}", "(must be below 1e-6)")
    store.save("autograd", {"graphs": args.graphs, "value_gap": max(g[0] for g in gaps), "grad_gap": max(g[1] for g in gaps)})


def run_moons(args) -> None:
    from p04_gradlab.learn.nn import make_moons, train_moons
    points, labels = make_moons(args.points, args.noise, args.seed)
    model, history, snapshots = train_moons(points, labels, args.hidden, args.steps, args.lr, args.seed,
                                            snapshot_every=5, stop_at_perfect=False)
    heading(f"Two moons: {args.points} points, 2-{args.hidden}-{args.hidden}-1 network, {len(model.parameters())} weights")
    print_table(["step", "loss", "right %"], [(h["step"], f"{h['loss']:.3f}", pct(h["accuracy"]))
                                              for h in history if h["step"] % 15 == 0 or h is history[-1]])
    first = next((h["step"] for h in history if h["accuracy"] == 1.0), None)
    kv("first step with every point right", first)
    store.save("moons", {"points": points.tolist(), "labels": labels.tolist(), "hidden": args.hidden, "history": history,
                         "snapshots": snapshots, "first_perfect": first})
    plots.moons(store.load("moons"))


def gradcheck_table(model: str, nudge: float, inject: str) -> list[tuple]:
    rng, rows = np.random.default_rng(DEFAULT_SEED), []
    x, y = rng.normal(size=(30, 8)), rng.integers(0, 4, 30)
    if model in ("linear", "all"):
        target, w = x.sum(axis=1), rng.normal(size=8)
        rows.append(("linear", "w", relative_error(numeric_gradient(lambda: loss_and_gradient(w, x, target)[0], w, nudge),
                                                   loss_and_gradient(w, x, target)[1])))
    for name, hidden, activation in (("softmax", (), "tanh"), ("mlp", (6,), "tanh"), ("mlp", (6, 5), "relu")):
        if model in (name, "all"):
            net = Net(8, 4, hidden, activation, DEFAULT_SEED, inject == "wrong-tanh-grad")
            errors = check_parameters(lambda: net.loss(x, y, 0.01), net.params, net.gradients(x, y, 0.01), nudge)
            label = name if not hidden else f"{name} {'-'.join(map(str, hidden))} {activation}"
            rows += [(label, k, e) for k, e in errors.items()]
    return rows


def run_gradcheck(args) -> None:
    rows = gradcheck_table(args.model, args.eps, args.inject)
    heading(f"Hand-written gradient against a nudge of {args.eps:g}")
    print_table(["model", "weights", "relative error", "verdict"],
                [(m, k, f"{e:.1e}", "ok" if e < PASS_BELOW else "WRONG") for m, k, e in rows])
    if args.inject == "none" and args.model == "all":
        nudges = [10.0 ** -k for k in range(1, 13)]
        sweep = [max(e for _, _, e in gradcheck_table("mlp", n, "none")) for n in nudges]
        heading("Worst error for each nudge size (network)")
        print_table(["nudge", "worst error"], [(f"{n:.0e}", f"{e:.1e}") for n, e in zip(nudges, sweep)])
        store.save("gradcheck", {"rows": rows, "nudges": nudges, "sweep": sweep})


# --- regression ------------------------------------------------------------
def run_snr(args) -> None:
    r = snr_lab.run(args.lr, args.steps)
    heading("Guess the SNR of a recording from 7 numbers")
    names = [*snr_lab.data_snr.FEATURE_NAMES, "bias"]
    print_table(["input (standardized)", "solved at once", "walked downhill"],
                [(n, f"{a:.4f}", f"{b:.4f}") for n, a, b in zip(names, r["exact"], r["walked"])])
    kv("largest gap between the two", f"{r['largest_gap']:.1e}", f"after {r['steps']} steps (must be below 1e-3)")
    kv("mean error on 200 new recordings", r["mae"], "dB")
    kv("mean error of always guessing the average", r["mae_mean"], "dB")
    print_table(["true SNR (dB)", "mean error (dB)"], [(k, f"{v:.2f}") for k, v in r["mae_by_snr"].items()])
    heading(f"Learning rate (the largest stable one is {r['limit']:.3f})")
    print_table(["fraction of the limit", "loss at start", "loss at end", "steps run"],
                [(k, f"{v[0]:.1f}", f"{v[-1]:.4g}", len(v)) for k, v in r["sweep"].items()])
    heading("Why standardize: the shape of the bowl")
    print_table(["inputs", "steepest", "flattest", "condition number", "loss after 400 steps", "best possible"],
                [("standardized" if b["standardized"] else "raw", f"{b['eigenvalues'][0]:.3g}", f"{b['eigenvalues'][-1]:.3g}",
                  f"{b['condition']:.3g}", f"{b['losses'][-1]:.2f}", f"{b['best_loss']:.2f}") for b in r["bowls"]])
    store.save("snr", r)
    plots.snr(r)


# --- digits ----------------------------------------------------------------
def run_digits(args) -> None:
    models = list(dg.CONFIGS) if args.model == "both" else [args.model]
    common = {k: v for k, v in (("lr", args.lr), ("l2", args.l2), ("batch", args.batch), ("epochs", args.epochs),
                                ("seed", args.seed)) if v is not None}
    if args.inject == "no-zero-grad":
        common["zero_grad"] = False
    hidden = tuple([args.hidden] * args.layers)
    r = dg.run(models, args.split, {"softmax": common, "mlp": common | {"hidden": hidden, "activation": args.activation,
                                                                       "wrong_slope": args.inject == "wrong-tanh-grad"}})
    heading("Digits, official split" if args.split == "official" else "Digits, one speaker left out at a time")
    names = list(r["baseline"])
    rows = [["nearest average (P2)", *(pct(v) for v in r["baseline"].values()), pct(np.mean(list(r["baseline"].values())))]]
    rows += [[m, *(pct(s["accuracy"]) for s in res), pct(np.mean([s["accuracy"] for s in res]))] for m, res in r["models"].items()]
    print_table(["right %", *names, "mean"], rows)
    for m, res in r["models"].items():
        kv(f"{m}: right on its own training clips", pct(np.mean([s["train_accuracy"] for s in res])), "%")
    if args.split == "official":
        for m, res in r["models"].items():
            table = np.array(res[0]["confusion"])
            mistakes = [(table[i, j], i, j) for i in range(N_DIGITS) for j in range(N_DIGITS) if i != j and table[i, j]]
            print(f"{m} mistakes: " + ", ".join(f"{i} heard as {j} ({n}x)" for n, i, j in sorted(mistakes, reverse=True)[:5]))
    if not common and args.inject == "none" and args.model == "both" and hidden == (64,):
        store.save(f"digits_{args.split.replace('-', '_')}", r)
        plots.digits(args.split, r)


def run_parity(args) -> None:
    from p04_gradlab.learn.torch_port import compare, train_side_by_side
    s = official()
    x = Scaler.fit(s.x)(s.x)
    hidden = () if args.model == "softmax" else (64,)
    heading(f"{args.model}: NumPy against PyTorch on one batch of 64 digits")
    gaps = compare(Net(x.shape[1], N_DIGITS, hidden, seed=args.seed), x[:64], s.y[:64], 1e-3, args.inject)
    print_table(["quantity", "largest gap"], [(k, f"{v:.1e}") for k, v in gaps.items()])
    config = TrainConfig(hidden=hidden, epochs=10, seed=args.seed)
    ours, theirs = train_side_by_side(Net(x.shape[1], N_DIGITS, hidden, seed=args.seed), x, s.y, config, args.inject)
    heading("Then 10 epochs of training from the same start")
    print_table(["epoch", "NumPy loss", "PyTorch loss"], [(i + 1, f"{a:.6f}", f"{b:.6f}") for i, (a, b) in enumerate(zip(ours, theirs))])
    if args.inject == "none":
        store.save(f"parity_{args.model}", {"gaps": gaps, "ours": ours, "theirs": theirs})


# --- calibration -----------------------------------------------------------
def digit_scores(which: str, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scores of all test clips, the truth, and each clip's fitted temperature."""
    res = store.load(f"digits_{which}")["models"][model]
    return (np.vstack([r["scores"] for r in res]), np.concatenate([r["truth"] for r in res]),
            np.concatenate([np.full(len(r["truth"]), r["temperature"]) for r in res]))


def information(scores: np.ndarray, y: np.ndarray) -> dict:
    """Entropy of right and wrong answers, KL between two temperatures, and the CE identity."""
    p, soft = cal.softmax(scores), cal.softmax(scores / 2.0)
    right, bits = p.argmax(axis=1) == y, cal.entropy(p, "bits")
    gap = np.abs(cal.cross_entropy(p, soft) - cal.entropy(p) - cal.kl(p, soft)).max()
    return {"entropy_right": float(bits[right].mean()), "entropy_wrong": float(bits[~right].mean()),
            "kl_t1_t2": float(cal.kl(p, soft, "bits").mean()), "cross_entropy": float(cal.cross_entropy(p, soft, "bits").mean()),
            "entropy": float(bits.mean()), "identity_gap": float(gap)}


def run_calibrate(args) -> None:
    out = {}
    if args.task in ("digits", "all"):
        heading("Digits: temperature fitted on validation clips of the training speakers")
        rows = []
        for which in ("official", "speaker_out"):
            for model in dg.CONFIGS:
                scores, y, t = digit_scores(which, model)
                t = np.full(len(y), args.temperature) if args.temperature else t
                before, after = cal.top_label(scores, y), cal.top_label(scores / t[:, None], y)
                row = {"nll": cal.nll(scores, y), "nll_t": cal.nll(scores / t[:, None], y), "ece": cal.ece(*before, args.bins),
                       "ece_t": cal.ece(*after, args.bins), "accuracy": float(before[1].mean()),
                       "confidence": float(before[0].mean()), "confidence_t": float(after[0].mean()), "t": float(t.mean())}
                out[f"{which}_{model}"] = row | {"bins": [b.__dict__ for b in cal.reliability(*before, args.bins)],
                                                 "bins_t": [b.__dict__ for b in cal.reliability(*after, args.bins)]}
                rows.append(("same speakers" if which == "official" else "new speakers", model, f"{row['t']:.2f}", pct(row["accuracy"]),
                             pct(row["confidence"]), pct(row["confidence_t"]), f"{row['ece']:.3f}", f"{row['ece_t']:.3f}"))
        print_table(["tested on", "model", "T", "right %", "says %", "says % with T", "ECE", "ECE with T"], rows)
        info = out["information"] = information(*digit_scores("official", "mlp")[:2])
        heading("Entropy and KL, network, official test clips")
        kv("entropy when right", info["entropy_right"], "bits")
        kv("entropy when wrong", info["entropy_wrong"], "bits")
        kv("cross-entropy of T=2 under T=1", f"{info['cross_entropy']:.4f}", "bits")
        kv("  = entropy + KL", f"{info['entropy']:.4f} + {info['kl_t1_t2']:.4f}", "bits")
        kv("  largest gap on any clip", f"{info['identity_gap']:.1e}", "nats (must be below 1e-9)")
    if args.task in ("machine", "all"):
        out["machine"] = calibrate_machine(args.kind)
    if args.temperature is None and args.bins == cal.DEFAULT_BINS and args.task == "all":
        store.save("calibration", out)
        plots.calibration(out)


def calibrate_machine(kind: str) -> list[dict]:
    heading(f"Machines ({kind}): softmax, all 78 numbers, ECE before and after temperature")
    rows, out = [], []
    for protocol in md.PROTOCOLS:
        r = store.pick(store.load_machine(f"machine_{kind}"), protocol=protocol, features="all", model="softmax")
        m, ts = r["mean"], r["settings"]
        row = {"protocol": protocol, "t_blocks": float(np.mean([s["t_blocks"] for s in ts])), "ece": m["ece"],
               "t_machines": float(np.median([s["t_machines"] for s in ts])), "ece_t_blocks": m["ece_t_blocks"], "ece_t": m["ece_t"]}
        out.append(row)
        rows.append((md.PROTOCOL_LABELS[protocol], *(f"{row[k]:.3f}" for k in ("ece", "ece_t_blocks", "ece_t")),
                     f"{row['t_blocks']:.2f}", f"{row['t_machines']:.2f}"))
    print_table(["tested on", "ECE", "ECE, T from blocks", "ECE, T from left-out", "T blocks", "T left-out (median)"], rows)
    return out


# --- machines --------------------------------------------------------------
def machine_rows(results: list[dict], intervals: bool = True) -> list[list[str]]:
    rows = []
    for r in results:
        low, high = with_interval(r, "auc") if intervals else (np.nan, np.nan)
        m = r["mean"]
        rows.append([md.PROTOCOL_LABELS[r["protocol"]], md.FEATURE_LABELS[r["features"]], r["model"], pct(m["accuracy"]),
                     pct(m["balanced"]), f"{m['auc']:.3f}", f"{low:.2f} to {high:.2f}", f"{m['ece']:.3f}", f"{m['ece_t']:.3f}",
                     *(f"{v['auc']:.2f}" for v in r["machines"].values())])
    return rows


def print_machine(results: list[dict]) -> None:
    ids = list(results[0]["machines"])
    print_table(["tested on", "features", "model", "right %", "balanced %", "AUC", "95% interval", "ECE", "ECE with T",
                 *(f"AUC {i}" for i in ids)], machine_rows(results))
    kv("always saying healthy: right", pct(results[0]["mean"]["always_healthy"]), "%")


def beyond_loudness(results: list[dict]) -> list[dict]:
    rows = []
    for protocol in md.PROTOCOLS:
        for model in MODELS:
            both, level = (store.pick(results, protocol=protocol, features=f, model=model) for f in ("level+shape", "level"))
            rows.append({"protocol": protocol, "model": model, **gain_over(both, level)})
    return rows


def print_beyond(rows: list[dict]) -> None:
    heading("Does the sound's shape add anything to a loudness meter? (AUC with both, minus loudness only)")
    print_table(["tested on", "model", "change in AUC", "95% interval", "verdict"],
                [(md.PROTOCOL_LABELS[r["protocol"]], r["model"], f"{r['difference']:+.3f}", f"{r['low']:+.3f} to {r['high']:+.3f}",
                  "helps" if r["low"] > 0 else "hurts" if r["high"] < 0 else "cannot tell") for r in rows])


def run_machine(args) -> None:
    protocols, features, models = args.protocol or md.PROTOCOLS, args.features or md.FEATURE_SETS, args.model or MODELS
    base = Job(kind=args.type, inject=args.inject, seed=args.seed, reference_blocks=args.reference_blocks)
    jobs = [replace(base, protocol=p, features=f, model=m) for p in protocols for m in models for f in features]
    results = run_jobs(jobs, args.workers)
    heading(f"Healthy or failing: 4 {args.type}s, {len(results[0]['p'])} scored clips, planted fault: {args.inject}")
    print_machine(results)
    whole = args.inject == "none" and len(jobs) == len(md.PROTOCOLS) * len(md.FEATURE_SETS) * len(MODELS)
    if whole:
        beyond = beyond_loudness(results)
        print_beyond(beyond)
    if whole and args.seed == DEFAULT_SEED and args.reference_blocks == md.REFERENCE_BLOCKS:
        store.save_machine(f"machine_{args.type}", results)
        store.save(f"beyond_{args.type}", beyond)
        plots.machine(args.type, results)


def run_faults(args) -> None:
    names = args.only or list(faults.FAULTS)
    found = [faults.FAULTS[n]() for n in names]
    heading("Nine planted mistakes and how each one shows")
    print_table(["fault", "measured", "right", "broken", "why"],
                [(s.fault, s.measured, f"{s.right:.3g}", f"{s.broken:.3g}", s.lesson) for s in found])
    if "wrong-tanh-grad" in names:
        good, bad = faults.wrong_tanh_accuracy()
        print(f"\nwith the wrong tanh slope, digits still score {pct(bad)}% (correct code: {pct(good)}%)")
    if not args.only:
        store.save("faults", [s.__dict__ for s in found] + [{"fault": "wrong-tanh-accuracy", "right": good, "broken": bad}])


def run_score(args) -> None:
    from p04_gradlab.machine.score import run_score as score
    score(args)


def run_demo(args) -> None:
    from p04_gradlab.demo import run_demo as demo
    demo(args)


def run_report(args) -> None:
    from p04_gradlab.report import write_report
    kv("report", short_path(write_report()))


def run_deck_data(args) -> None:
    from p04_gradlab.deck_data import write_deck_data
    write_deck_data(args.out)
