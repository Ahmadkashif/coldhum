"""Splits, digits, SNR, the machine protocols and the planted faults."""
from __future__ import annotations

import numpy as np
import pytest

from p04_gradlab import data_digits, digits, faults, snr, store
from p04_gradlab.learn.calibrate import ece
from p04_gradlab.machine import data as md
from p04_gradlab.machine.evaluate import Job, run_job
from p04_gradlab.machine.metrics import auc, block_draws, summarise


# --- SNR -------------------------------------------------------------------
@pytest.fixture(scope="module")
def snr_run():
    return snr.run()


def test_descent_matches_lstsq(snr_run):                       # [V] within 1e-3
    assert snr_run["largest_gap"] < 1e-3


def test_snr_beats_the_average(snr_run):                       # [V]
    assert snr_run["mae"] < 0.6 * snr_run["mae_mean"]


def test_one_learning_rate_diverges(snr_run):
    ends = {k: v[-1] / v[0] for k, v in snr_run["sweep"].items()}
    assert ends["1.05"] > 1e6 and all(v < 1 for k, v in ends.items() if k != "1.05")


def test_standardizing_shrinks_the_condition_number(snr_run):
    good, raw = snr_run["bowls"]
    assert good["condition"] < raw["condition"] / 1000


# --- digits ----------------------------------------------------------------
@pytest.fixture(scope="module")
def official_run():
    return digits.run(["softmax", "mlp"], "official", {})


def test_digit_splits_do_not_overlap():
    s = data_digits.official()
    assert (len(s.y), len(s.y_val), len(s.y_test)) == (2400, 300, 300)
    folds = data_digits.speaker_out()
    assert len(folds) == 6 and sum(len(f.y_test) for f in folds) == 3000


def test_models_beat_the_nearest_average(official_run):        # [E]
    baseline = official_run["baseline"]["official"]
    assert all(r[0]["accuracy"] > baseline + 0.05 for r in official_run["models"].values())


def test_network_at_least_matches_softmax(official_run):       # [E]
    m = official_run["models"]
    assert m["mlp"][0]["accuracy"] >= m["softmax"][0]["accuracy"]


def test_temperature_lowers_ece_on_known_speakers(official_run):   # [E]
    assert all(r[0]["ece_t"] < r[0]["ece"] for r in official_run["models"].values())


def test_speaker_out_is_complete_and_harder():
    saved, official = store.load("digits_speaker_out"), store.load("digits_official")
    for model, folds in saved["models"].items():
        assert len(folds) == 6
        assert np.mean([f["accuracy"] for f in folds]) < official["models"][model][0]["accuracy"]


# --- machines --------------------------------------------------------------
@pytest.fixture(scope="module")
def fans():
    return md.load("fan")


def test_reference_clips_are_healthy_and_never_scored(fans):
    assert fans.faulty[fans.reference].sum() == 0
    assert fans.reference.sum() == 4 * 50
    r = run_job(Job(features="level"))
    assert not set(r["clip_id"]) & set(fans.clip_id[fans.reference])
    assert len(r["p"]) == 1400 and np.isfinite(r["p"]).all()


def test_blocks_stay_whole_unless_the_mistake_is_planted(fans):
    def split_blocks(by_clip):
        folds = md.block_folds(fans, 0, by_clip=by_clip)
        return sum(len(set(folds[fans.block == b])) > 1 for b in np.unique(fans.block))
    assert split_blocks(False) == 0 and split_blocks(True) > 50


def test_unseen_features_ignore_the_test_machine(fans):
    """Change the test machine's healthy clips: protocol 1 must not notice, protocol 2 must."""
    others, target = [m for m in fans.ids if m != "06"], fans.machine == "06"
    changed = md.turn_up(fans, target & fans.reference)
    scored = target & ~fans.reference
    for protocol, same in (("unseen", True), ("unseen-ref", False)):
        a, b = (md.feature_matrix(d, "all", protocol, others)[scored] for d in (fans, changed))
        assert np.allclose(a, b) == same


def test_level_removed_features_ignore_a_volume_change(fans):
    louder = md.turn_up(fans, np.ones(len(fans.faulty), dtype=bool))
    a, b = (md.feature_matrix(d, "shape", "unseen", fans.ids) for d in (fans, louder))
    assert a.shape[1] == 77 and np.allclose(a, b)
    assert not np.allclose(md.feature_matrix(fans, "level", "known", []) + 1, 0)


def test_auc_and_summary_by_hand():
    faulty = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.5, 0.9])
    assert auc(p, faulty) == 0.75
    m = summarise(p, p, faulty)
    assert m["accuracy"] == 0.5 and m["balanced"] == 0.5
    assert m["ece"] == pytest.approx(ece(p, faulty))


def test_block_draws_keep_blocks_whole(fans):
    rows = block_draws(fans.block, 0, n=1)[0]
    name = fans.block[rows[0]]
    assert (fans.block[rows] == name).sum() % (fans.block == name).sum() == 0


@pytest.mark.parametrize("kind", ["fan", "pump"])
def test_machine_table_is_complete(kind):                      # brief: accuracy and ECE on held-out machines
    results = store.load_machine(f"machine_{kind}")
    assert len(results) == 3 * 4 * 2
    for r in results:
        assert len(r["machines"]) == 4 and all(np.isfinite(v["ece"]) for v in r["machines"].values())


def test_saved_fan_result_is_reproducible():
    saved = store.pick(store.load_machine("machine_fan"), protocol="unseen", features="all", model="softmax")
    fresh = run_job(Job())
    assert fresh["mean"]["auc"] == pytest.approx(saved["mean"]["auc"], abs=1e-3)
    assert fresh["mean"]["ece"] == pytest.approx(saved["mean"]["ece"], abs=1e-3)


# --- faults ----------------------------------------------------------------
@pytest.mark.parametrize("name,shows", [
    ("lr-too-high", lambda s: s.broken > 1e6 * s.right),
    ("no-standardize", lambda s: s.broken > 2 * s.right),
    ("no-max-subtract", lambda s: np.isfinite(s.right) and not np.isfinite(s.broken)),
    ("no-zero-grad", lambda s: s.broken < s.right - 0.1),
    ("wrong-tanh-grad", lambda s: s.right < 1e-6 < s.broken),
    ("probs-as-logits", lambda s: s.broken > 2 * s.right),
    ("gain", lambda s: s.broken < s.right - 0.3),
    ("shuffled-labels", lambda s: s.right > 0.8 and s.broken < 0.65),
])
def test_every_fault_has_its_symptom(name, shows):
    symptom = faults.FAULTS[name]()
    assert shows(symptom), symptom
