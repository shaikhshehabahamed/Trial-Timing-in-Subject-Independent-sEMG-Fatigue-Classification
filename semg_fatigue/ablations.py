"""Ablations of the progress information, a causal decoder, and label statistics.

The training, validation and decoding steps mirror ``run_feature_loso`` so that the
``full`` feature set reproduces the main results.  The other settings change only
what is stated:

* ``emg``       classifier sees the 125 signal features only
* ``progress``  classifier sees the 3 trial-progress terms only
* prior only    the sigmoid prior is decoded with no classifier (lambda = 1)
* causal        elapsed seconds replace normalized progress, filtering is
                forward-only, and the decoder never looks at later windows;
                the classifier sees EMG and elapsed time, EMG only, or time only
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import butter, iirnotch, lfilter, lfilter_zi
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from . import data as data_module
from .data import load_label_file, resolve_label_csv, subject_sort_key
from .fast_features import (
    FeatureBuildConfig,
    _fit_model,
    _metric_payload,
    _predict_proba,
    blend_probabilities,
    build_feature_cache,
    decode_by_trial,
    fit_progress_thresholds,
    load_feature_table,
    make_group_ids,
    make_model,
    monotonic_fatigue_decode,
    progress_prior_proba,
    split_subjects_for_fold,
)

NUM_CLASSES = 3
PROGRESS_FEATURES = ("trial_progress", "trial_progress_sq", "trial_progress_cube")
TEMPERATURES = (0.02, 0.035, 0.05, 0.075, 0.10, 0.15)
BASELINE_WINDOWS = 23  # the first 12 s of a trial: 1 s windows with a 0.5 s stride
WEIGHTS = (0.0, 0.20, 0.40, 0.60, 0.80, 1.0)


# ---------------------------------------------------------------------------
# Causal pieces
# ---------------------------------------------------------------------------

def _forward_filter(b: np.ndarray, a: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """One forward pass, initialised at the first sample to avoid a start transient."""
    zi = lfilter_zi(b, a)[:, None] * signal[:1]
    out, _ = lfilter(b, a, signal, axis=0, zi=zi)
    return out


def causal_butter_bandpass(signal: np.ndarray, fs: float, lowcut: float, highcut: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return _forward_filter(b, a, signal)


def causal_notch_filter(signal: np.ndarray, fs: float, notch_hz: float = 50.0, quality_factor: float = 30.0) -> np.ndarray:
    b, a = iirnotch(notch_hz / (0.5 * fs), quality_factor)
    return _forward_filter(b, a, signal)


@contextmanager
def causal_filtering():
    """Make ``preprocess_signal`` use forward-only filters inside the block."""
    saved = data_module.butter_bandpass, data_module.notch_filter
    data_module.butter_bandpass = causal_butter_bandpass
    data_module.notch_filter = causal_notch_filter
    try:
        yield
    finally:
        data_module.butter_bandpass, data_module.notch_filter = saved


def build_causal_cache(config: FeatureBuildConfig) -> pd.DataFrame:
    with causal_filtering():
        return build_feature_cache(config)


def causal_monotonic_decode(proba: np.ndarray) -> np.ndarray:
    """
    Forward-only counterpart of ``monotonic_fatigue_decode``.

    At window i the label is the end state of the best non-decreasing path through
    windows 1..i, and an emitted label is never taken back.
    """
    n = len(proba)
    out = np.empty(n, dtype=np.int64)
    if n == 0:
        return out
    logp = np.log(np.clip(proba, 1e-8, 1.0))
    score = logp[0].copy()
    current = int(np.argmax(score))
    out[0] = current
    for i in range(1, n):
        score = logp[i] + np.maximum.accumulate(score)
        current = max(current, int(np.argmax(score)))
        out[i] = current
    return out


def causal_decode_by_trial(proba: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    decoded = np.empty((len(proba),), dtype=np.int64)
    for group_id in sorted(set(group_ids.tolist())):
        mask = group_ids == group_id
        decoded[mask] = causal_monotonic_decode(proba[mask])
    return decoded


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_table(cache_dir: str) -> Dict[str, np.ndarray]:
    """Feature table plus progress, elapsed seconds and trial duration per window."""
    x, y, subjects, trials, names = load_feature_table(cache_dir)
    progress = x[:, names.index("trial_progress")]  # float32, as the main run uses it

    elapsed_parts: List[np.ndarray] = []
    duration_parts: List[np.ndarray] = []
    start_parts: List[np.ndarray] = []
    offset = 0
    for path in sorted(Path(cache_dir).glob("*_features.npz")):
        with np.load(path) as blob:
            centers = blob["center_times"].astype(np.float64)
        p = progress[offset : offset + len(centers)].astype(np.float64)
        if len(centers) < 2:
            raise ValueError(f"Trial with fewer than two windows: {path}")
        # progress = (center - start) / duration, so both ends recover the duration
        duration = (centers[-1] - centers[0]) / (p[-1] - p[0])
        elapsed_parts.append(p * duration)
        duration_parts.append(np.full(len(centers), duration))
        start_parts.append(np.full(len(centers), centers[0] - p[0] * duration))
        offset += len(centers)
    if offset != len(y):
        raise ValueError("Cached window counts do not match the feature table.")

    return {
        "x": x,
        "y": y,
        "subjects": subjects,
        "trials": trials,
        "names": np.asarray(names, dtype=object),
        "progress": progress,
        "elapsed": np.concatenate(elapsed_parts),
        "duration": np.concatenate(duration_parts),
        "start": np.concatenate(start_parts),
        "groups": make_group_ids(subjects, trials),
    }


def trial_number(trial_id: str) -> int:
    return int(str(trial_id).split("_")[-1])


def exclude_trials(table: Dict[str, np.ndarray], numbers: Sequence[int]) -> Dict[str, np.ndarray]:
    """Drop the windows of the given trial numbers for every subject, keeping the row order."""
    if not numbers:
        return table
    drop = set(int(n) for n in numbers)
    keep = np.array([trial_number(t) not in drop for t in table["trials"]], dtype=bool)
    if keep.all():
        raise ValueError(f"None of the trials {sorted(drop)} are in the feature table.")
    return {key: value if key == "names" else value[keep] for key, value in table.items()}


def baseline_relative(
    values: np.ndarray, groups: np.ndarray, n_windows: int = BASELINE_WINDOWS, clip: float = 10.0
) -> np.ndarray:
    """
    Change of each feature since the start of its trial, using past windows only.

    For every window after the first ``n_windows``, the mean of the last ``n_windows`` windows minus the mean of
    the first ``n_windows``, in units of the standard deviation over those first windows.  Windows inside this
    baseline period are zero.  The rows of one trial must be in time order.
    """
    out = np.zeros(values.shape, dtype=np.float32)
    for group in pd.unique(groups):
        idx = np.flatnonzero(groups == group)
        v = values[idx].astype(np.float64)
        if len(v) <= n_windows:
            continue
        mean = v[:n_windows].mean(axis=0)
        sd = v[:n_windows].std(axis=0, ddof=1)
        total = np.vstack([np.zeros(v.shape[1]), np.cumsum(v, axis=0)])
        recent = (total[n_windows + 1 :] - total[1 : len(v) - n_windows + 1]) / n_windows
        change = np.divide(recent - mean, sd, out=np.zeros_like(recent), where=sd > 1e-12)
        out[idx[n_windows:]] = np.clip(change, -clip, clip)
    return out


def design_matrix(table: Dict[str, np.ndarray], feature_set: str, n_baseline: int = BASELINE_WINDOWS) -> np.ndarray:
    """
    Classifier inputs.  ``full`` is the cached table; otherwise ``feature_set`` joins any of these blocks with "+":
    ``emg`` (125 signal features), ``rel`` (their change from the start of the trial), ``progress`` (normalized
    trial progress terms) and ``elapsed`` (elapsed-time terms).
    """
    x = table["x"]
    if feature_set == "full":
        return x
    names = table["names"].tolist()
    progress_idx = [names.index(n) for n in PROGRESS_FEATURES]
    signal_idx = [i for i in range(len(names)) if i not in progress_idx]
    blocks: List[np.ndarray] = []
    for part in feature_set.split("+"):
        if part == "emg":
            blocks.append(x[:, signal_idx])
        elif part == "rel":
            blocks.append(baseline_relative(x[:, signal_idx], table["groups"], n_baseline))
        elif part == "progress":
            blocks.append(x[:, progress_idx])
        elif part == "elapsed":
            t = table["elapsed"]
            blocks.append(np.stack([t, t ** 2, t ** 3], axis=1).astype(np.float32))
        else:
            raise ValueError(f"Unknown feature set: {feature_set}")
    return blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1)


# ---------------------------------------------------------------------------
# LOSO
# ---------------------------------------------------------------------------

def tune_blend(
    val_proba: np.ndarray,
    val_z: np.ndarray,
    val_y: np.ndarray,
    val_groups: np.ndarray,
    thresholds: Tuple[float, float],
    temperatures: Sequence[float],
    weights: Sequence[float],
    decode: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> Tuple[float, float]:
    """Grid search on the validation subjects, same order and tie rule as the main run."""
    best_weight, best_temp, best_score = float(weights[0]), float(temperatures[0]), -np.inf
    for temp in temperatures:
        prior = progress_prior_proba(val_z, thresholds, temperature=temp, num_classes=NUM_CLASSES)
        for weight in weights:
            pred = decode(blend_probabilities(val_proba, prior, prior_weight=weight), val_groups)
            score = float(f1_score(val_y, pred, average="macro", zero_division=0))
            if score > best_score:
                best_weight, best_temp, best_score = float(weight), float(temp), score
    return best_weight, best_temp


def _trial_thresholds(z: np.ndarray, y: np.ndarray, groups: np.ndarray) -> Tuple[float, float]:
    has_two_changes = any(
        np.count_nonzero(np.diff(y[groups == g])) >= 2 for g in set(groups.tolist())
    )
    if not has_two_changes:
        raise ValueError("No training trial has two label changes; thresholds are undefined.")
    return fit_progress_thresholds(z, y, groups)


def _temperature_grid(table: Dict[str, np.ndarray], train_mask: np.ndarray, causal: bool) -> Tuple[float, ...]:
    """Progress units offline; the same grid scaled by the median training duration in seconds."""
    if not causal:
        return TEMPERATURES
    _, first = np.unique(table["groups"][train_mask], return_index=True)
    median_duration = float(np.median(table["duration"][train_mask][first]))
    return tuple(t * median_duration for t in TEMPERATURES)


def run_fold(
    table: Dict[str, np.ndarray],
    x: Optional[np.ndarray],
    model_name: Optional[str],
    fold_index: int,
    test_subject: str,
    causal: bool,
    seed: int = 42,
    inner_single_thread: bool = False,
) -> Dict[str, object]:
    """
    Fit one fold and decode it.  ``model_name=None`` evaluates the prior alone.
    """
    y, subjects, groups = table["y"], table["subjects"], table["groups"]
    z = table["elapsed"] if causal else table["progress"]
    unique_subjects = sorted(set(subjects.tolist()), key=subject_sort_key)
    train_subjects, val_subjects, _ = split_subjects_for_fold(unique_subjects, test_subject, fold_index, seed=seed)
    train_mask = np.isin(subjects, train_subjects)
    val_mask = np.isin(subjects, val_subjects)
    test_mask = subjects == test_subject
    decode = causal_decode_by_trial if causal else decode_by_trial
    thresholds = _trial_thresholds(z[train_mask], y[train_mask], groups[train_mask])
    temperatures = _temperature_grid(table, train_mask, causal)
    started = time.time()

    predictions: Dict[str, np.ndarray] = {}
    test_proba: Optional[np.ndarray] = None
    if model_name is None:
        val_proba = np.full((int(val_mask.sum()), NUM_CLASSES), 1.0 / NUM_CLASSES)
        weight, temp = tune_blend(
            val_proba, z[val_mask], y[val_mask], groups[val_mask], thresholds, temperatures, (1.0,), decode
        )
        prior = progress_prior_proba(z[test_mask], thresholds, temperature=temp, num_classes=NUM_CLASSES)
        predictions["prior"] = decode(prior, groups[test_mask])
    else:
        model = make_model(model_name, seed + fold_index, num_classes=NUM_CLASSES)
        if inner_single_thread and model_name == "svm_rbf":
            model.set_params(calibratedclassifiercv__n_jobs=1)
        train_y = y[train_mask]
        counts = np.bincount(train_y, minlength=NUM_CLASSES).astype(np.float64)
        counts[counts == 0] = 1.0
        sample_weights = (len(train_y) / (NUM_CLASSES * counts))[train_y]
        limit = 1 if inner_single_thread else None
        with threadpool_limits(limits=limit):
            _fit_model(model, x[train_mask], train_y, sample_weights)
            val_proba = _predict_proba(model, x[val_mask], num_classes=NUM_CLASSES)
            test_proba = _predict_proba(model, x[test_mask], num_classes=NUM_CLASSES)
        weight, temp = tune_blend(
            val_proba, z[val_mask], y[val_mask], groups[val_mask], thresholds, temperatures, WEIGHTS, decode
        )
        prior = progress_prior_proba(z[test_mask], thresholds, temperature=temp, num_classes=NUM_CLASSES)
        predictions["raw"] = np.argmax(test_proba, axis=1).astype(np.int64)
        predictions["mono"] = decode(test_proba, groups[test_mask])
        predictions["progress"] = decode(blend_probabilities(test_proba, prior, prior_weight=weight), groups[test_mask])

    metrics = {name: _metric_payload(y[test_mask], pred, NUM_CLASSES) for name, pred in predictions.items()}
    return {
        "fold_index": fold_index,
        "test_subject": test_subject,
        "val_subjects": ",".join(val_subjects),
        "prior_weight": weight,
        "prior_temperature": temp,
        "threshold_01": thresholds[0],
        "threshold_12": thresholds[1],
        "metrics": metrics,
        "predictions": predictions,
        "test_proba": test_proba,
        "test_index": np.flatnonzero(test_mask),
        "elapsed_sec": round(time.time() - started, 1),
    }


def run_setting(
    table: Dict[str, np.ndarray],
    feature_set: Optional[str],
    model_name: Optional[str],
    out_dir: Path,
    tag: str,
    causal: bool = False,
    n_jobs: int = 1,
    seed: int = 42,
) -> pd.DataFrame:
    """Run all folds of one setting and write its per-fold metrics and predictions."""
    x = None if feature_set is None else design_matrix(table, feature_set)
    unique_subjects = sorted(set(table["subjects"].tolist()), key=subject_sort_key)
    jobs = list(enumerate(unique_subjects))
    single = n_jobs != 1
    folds = Parallel(n_jobs=n_jobs)(
        delayed(run_fold)(table, x, model_name, i, s, causal, seed, single) for i, s in jobs
    )

    rows: List[Dict[str, object]] = []
    arrays: Dict[str, np.ndarray] = {}
    for fold in folds:
        for variant, m in fold["metrics"].items():
            row = {k: fold[k] for k in ("fold_index", "test_subject", "val_subjects", "prior_weight",
                                        "prior_temperature", "threshold_01", "threshold_12", "elapsed_sec")}
            row.update(
                variant=variant,
                accuracy=m["accuracy"],
                macro_f1=m["macro_f1"],
                cohen_kappa=m["cohen_kappa"],
                mcc=m["mcc"],
                confusion_matrix=json.dumps(m["confusion_matrix"]),
            )
            for c in range(NUM_CLASSES):
                row[f"recall_c{c}"] = m["per_class_recall"][c]
                row[f"precision_c{c}"] = m["per_class_precision"][c]
            rows.append(row)
        prefix = fold["test_subject"]
        arrays[f"{prefix}__index"] = fold["test_index"]
        for variant, pred in fold["predictions"].items():
            arrays[f"{prefix}__{variant}"] = pred.astype(np.int8)
        if fold["test_proba"] is not None:
            arrays[f"{prefix}__proba"] = fold["test_proba"].astype(np.float32)

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{tag}_fold_metrics.csv", index=False)
    np.savez_compressed(out_dir / f"{tag}_predictions.npz", **arrays)
    return df


# ---------------------------------------------------------------------------
# Summaries and tests
# ---------------------------------------------------------------------------

def summarise(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for variant, group in df.groupby("variant"):
        entry: Dict[str, float] = {}
        for metric in ("accuracy", "macro_f1", "cohen_kappa", "mcc"):
            entry[f"mean_{metric}"] = float(group[metric].mean())
            entry[f"std_{metric}"] = float(group[metric].std(ddof=1))
        out[str(variant)] = entry
    return out


def paired_test(a: np.ndarray, b: np.ndarray, n_comparisons: int = 1) -> Dict[str, float]:
    """
    Two-sided Wilcoxon signed-rank test of b against a, Bonferroni-adjusted.

    The rank-biserial correlation is (W+ - W-) / (W+ + W-) over the non-zero
    differences, so tied folds do not inflate it.  It is positive when b is higher.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = b - a
    nonzero = diff[diff != 0.0]
    if nonzero.size == 0:
        stat, p, r = 0.0, 1.0, 0.0
    else:
        stat, p = wilcoxon(a, b, alternative="two-sided")
        ranks = rankdata(np.abs(nonzero))
        r = (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()
    return {
        "mean_diff": float(diff.mean()),
        "statistic": float(stat),
        "p_raw": float(p),
        "p_bonferroni": float(min(1.0, p * n_comparisons)),
        "rank_biserial_r": float(r),
        "n_better": int(np.sum(diff > 0.0)),
        "n_worse": int(np.sum(diff < 0.0)),
        "n_tied": int(np.sum(diff == 0.0)),
    }


# ---------------------------------------------------------------------------
# Label statistics
# ---------------------------------------------------------------------------

def _sequence_stats(labels: np.ndarray) -> Dict[str, int]:
    steps = np.diff(labels.astype(np.int64))
    return {
        "n_transitions": int(np.count_nonzero(steps)),
        "n_increases": int(np.sum(steps > 0)),
        "n_decreases": int(np.sum(steps < 0)),
        "start_level": int(labels[0]),
        "end_level": int(labels[-1]),
        "max_level": int(labels.max()),
    }


def label_statistics(table: Dict[str, np.ndarray], data_root: str) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Per-trial transition counts and monotonicity of the windowed reference labels
    (and of the raw 50 Hz self-report over the same time span), plus the score of
    the closest non-decreasing sequence to the labels.
    """
    y, subjects, trials, groups = table["y"], table["subjects"], table["trials"], table["groups"]
    closest = np.empty_like(y)
    rows: List[Dict[str, object]] = []
    for group in pd.unique(groups):
        mask = groups == group
        labels = y[mask]
        one_hot = np.eye(NUM_CLASSES)[labels]
        closest[mask] = monotonic_fatigue_decode(one_hot)
        subject_id, trial_id = str(subjects[mask][0]), str(trials[mask][0])
        duration = float(table["duration"][mask][0])

        label_csv = resolve_label_csv(Path(data_root) / "self_perceived_fatigue_index" / subject_id, trial_id)
        label_times, raw = load_label_file(label_csv)
        start = float(table["start"][mask][0])
        raw = raw[(label_times >= start) & (label_times <= start + duration)]

        row: Dict[str, object] = {"subject_id": subject_id, "trial_id": trial_id,
                                  "n_windows": int(mask.sum()), "duration_sec": duration,
                                  "n_window_mismatches": int(np.sum(closest[mask] != labels))}
        row.update(_sequence_stats(labels))
        row.update({f"raw_{k}": v for k, v in _sequence_stats(raw).items()})
        rows.append(row)

    df = pd.DataFrame(rows)
    per_subject = [
        _metric_payload(y[subjects == s], closest[subjects == s], NUM_CLASSES)
        for s in sorted(set(subjects.tolist()), key=subject_sort_key)
    ]
    summary: Dict[str, object] = {
        "n_trials": int(len(df)),
        "trials_per_subject": {str(k): int(v) for k, v in df.groupby("subject_id").size().items()},
        "transitions_per_trial": {str(k): int(v) for k, v in df["n_transitions"].value_counts().sort_index().items()},
        "raw_transitions_per_trial": {str(k): int(v) for k, v in df["raw_n_transitions"].value_counts().sort_index().items()},
        "n_non_monotonic_trials": int((df["n_decreases"] > 0).sum()),
        "n_non_monotonic_raw_trials": int((df["raw_n_decreases"] > 0).sum()),
        "n_trials_not_starting_at_0": int((df["start_level"] != 0).sum()),
        "n_trials_not_reaching_2": int((df["max_level"] < 2).sum()),
        "duration_sec_min_median_max": [float(df["duration_sec"].min()), float(df["duration_sec"].median()),
                                        float(df["duration_sec"].max())],
        "closest_monotone_accuracy": float(np.mean([m["accuracy"] for m in per_subject])),
        "closest_monotone_macro_f1": float(np.mean([m["macro_f1"] for m in per_subject])),
        "n_window_mismatches": int(df["n_window_mismatches"].sum()),
    }
    return df, summary


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2))
