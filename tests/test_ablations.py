"""Tests for the causal decoder, causal filtering and feature-set selection."""

from __future__ import annotations

import numpy as np

from semg_fatigue import data as data_module
from semg_fatigue.ablations import (
    baseline_relative,
    causal_butter_bandpass,
    causal_filtering,
    causal_monotonic_decode,
    design_matrix,
    exclude_trials,
    paired_test,
)
from semg_fatigue.fast_features import monotonic_fatigue_decode


class TestCausalDecoder:
    def test_label_never_depends_on_later_windows(self):
        rng = np.random.default_rng(0)
        proba = rng.dirichlet([1.0, 1.0, 1.0], size=60)
        full = causal_monotonic_decode(proba)
        for n in range(1, 61):
            np.testing.assert_array_equal(causal_monotonic_decode(proba[:n]), full[:n])

    def test_output_is_non_decreasing(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            proba = rng.dirichlet([0.5, 0.5, 0.5], size=40)
            assert np.all(np.diff(causal_monotonic_decode(proba)) >= 0)

    def test_first_emission_of_each_step_matches_offline_on_the_prefix(self):
        rng = np.random.default_rng(2)
        proba = rng.dirichlet([1.0, 1.0, 1.0], size=30)
        causal = causal_monotonic_decode(proba)
        running = 0
        for n in range(1, 31):
            running = max(running, int(monotonic_fatigue_decode(proba[:n])[-1]))
            assert causal[n - 1] == running

    def test_clear_sequence(self):
        proba = np.array([[0.9, 0.05, 0.05]] * 5 + [[0.05, 0.9, 0.05]] * 5 + [[0.05, 0.05, 0.9]] * 5)
        np.testing.assert_array_equal(causal_monotonic_decode(proba), np.repeat([0, 1, 2], 5))


class TestCausalFiltering:
    def test_output_ignores_future_samples(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(4000, 4)).astype(np.float32)
        changed = x.copy()
        changed[2000:] += 10.0
        a = causal_butter_bandpass(x, 1259.0, 20.0, 450.0)
        b = causal_butter_bandpass(changed, 1259.0, 20.0, 450.0)
        np.testing.assert_allclose(a[:2000], b[:2000])

    def test_patch_is_reverted(self):
        original = data_module.butter_bandpass
        with causal_filtering():
            assert data_module.butter_bandpass is causal_butter_bandpass
        assert data_module.butter_bandpass is original


def _table(n: int = 6):
    names = ["a", "b", "trial_progress", "trial_progress_sq", "trial_progress_cube"]
    p = np.linspace(0.0, 1.0, n, dtype=np.float32)
    x = np.stack([np.arange(n), -np.arange(n), p, p ** 2, p ** 3], axis=1).astype(np.float32)
    return {"x": x, "names": np.asarray(names, dtype=object), "elapsed": p.astype(np.float64) * 100.0}


class TestDesignMatrix:
    def test_column_selection(self):
        table = _table()
        assert design_matrix(table, "full").shape == (6, 5)
        np.testing.assert_array_equal(design_matrix(table, "emg"), table["x"][:, :2])
        np.testing.assert_array_equal(design_matrix(table, "progress"), table["x"][:, 2:])

    def test_elapsed_replaces_progress(self):
        out = design_matrix(_table(), "emg+elapsed")
        assert out.shape == (6, 5)
        np.testing.assert_allclose(out[:, 2], np.linspace(0.0, 100.0, 6), rtol=1e-6)
        np.testing.assert_allclose(out[:, 3], out[:, 2] ** 2, rtol=1e-6)
        np.testing.assert_array_equal(design_matrix(_table(), "elapsed"), out[:, 2:])


class TestBaselineRelative:
    def test_change_from_the_first_windows(self):
        values = np.asarray([[1.0], [3.0], [2.0], [6.0], [8.0]])
        out = baseline_relative(values, np.asarray(["a"] * 5, dtype=object), n_windows=2)
        sd = np.std([1.0, 3.0], ddof=1)
        expected = [0.0, 0.0, (2.5 - 2.0) / sd, (4.0 - 2.0) / sd, (7.0 - 2.0) / sd]
        np.testing.assert_allclose(out[:, 0], expected, rtol=1e-6)

    def test_uses_past_windows_of_the_same_trial_only(self):
        rng = np.random.default_rng(4)
        values = rng.normal(size=(60, 3))
        groups = np.asarray(["a"] * 30 + ["b"] * 30, dtype=object)
        out = baseline_relative(values, groups, n_windows=5)
        changed = values.copy()
        changed[20:30] += 5.0  # later windows of trial a
        changed_out = baseline_relative(changed, groups, n_windows=5)
        np.testing.assert_allclose(changed_out[:20], out[:20])
        np.testing.assert_allclose(changed_out[30:], out[30:])
        np.testing.assert_allclose(baseline_relative(values[30:], groups[30:], n_windows=5), out[30:])

    def test_constant_baseline_and_short_trials_give_zero(self):
        values = np.asarray([[1.0], [1.0], [5.0], [2.0], [3.0]])
        groups = np.asarray(["a", "a", "a", "b", "b"], dtype=object)
        np.testing.assert_array_equal(baseline_relative(values, groups, n_windows=2), np.zeros((5, 1)))


class TestExcludeTrials:
    def test_drops_named_trials_and_keeps_order(self):
        table = _table()
        table["trials"] = np.asarray(["trial_1", "trial_11", "trial_2", "trial_12", "trial_10", "trial_1"], dtype=object)
        out = exclude_trials(table, [11, 12])
        assert out["trials"].tolist() == ["trial_1", "trial_2", "trial_10", "trial_1"]
        np.testing.assert_array_equal(out["x"][:, 0], [0, 2, 4, 5])
        assert out["names"] is table["names"]

    def test_empty_list_is_a_no_op_and_unknown_trial_is_an_error(self):
        table = _table()
        table["trials"] = np.asarray(["trial_1"] * 6, dtype=object)
        assert exclude_trials(table, []) is table
        with np.testing.assert_raises(ValueError):
            exclude_trials(table, [11])


class TestPairedTest:
    def test_direction_and_correction(self):
        a = np.arange(13, dtype=float)
        result = paired_test(a, a + 1.0 + a / 100.0, n_comparisons=3)
        assert result["mean_diff"] > 0 and result["rank_biserial_r"] == 1.0
        assert result["n_better"] == 13
        assert np.isclose(result["p_bonferroni"], min(1.0, 3 * result["p_raw"]))

    def test_tied_folds_do_not_inflate_rank_biserial(self):
        # non-zero differences 3, 1, -2 have ranks 3, 1, 2: r = (4 - 2) / 6
        a = np.zeros(4)
        result = paired_test(a, np.asarray([3.0, 1.0, 0.0, -2.0]))
        assert np.isclose(result["rank_biserial_r"], 1.0 / 3.0)
        assert (result["n_better"], result["n_worse"], result["n_tied"]) == (2, 1, 1)

    def test_identical_inputs(self):
        a = np.ones(13)
        assert paired_test(a, a)["p_raw"] == 1.0
