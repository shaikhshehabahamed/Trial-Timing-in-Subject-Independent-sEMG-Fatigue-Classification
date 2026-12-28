#!/usr/bin/env python3
"""
Progress-information ablations, causal decoding and label statistics.

    python run_ablations.py --data-root ./data --models all

The feature caches are built on the first run.  Add --exclude-trials 11,12 to evaluate the first ten
trials of each subject.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from semg_fatigue.ablations import (
    build_causal_cache,
    exclude_trials,
    label_statistics,
    load_table,
    run_setting,
    summarise,
    write_json,
)
from semg_fatigue.fast_features import AVAILABLE_MODELS, FeatureBuildConfig, build_feature_cache

# setting name -> (feature set, causal)
SETTINGS = {
    "full": ("full", False),
    "emg": ("emg", False),
    "progress": ("progress", False),
    "causal": ("emg+elapsed", True),
    "causal_emg": ("emg", True),
    "causal_time": ("elapsed", True),
    # "rel": change of each sEMG feature since the first 12 s of its trial (past windows only)
    "rel": ("rel", False),
    "emg_rel": ("emg+rel", False),
    "causal_rel": ("rel", True),
    "causal_emg_rel": ("emg+rel", True),
    "causal_emg_rel_time": ("emg+rel+elapsed", True),
}
# models that run one fold per core; the others are already multi-threaded
FOLD_PARALLEL = {"logistic_regression", "svm_rbf"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--cache-dir", default="./semg_feature_cache")
    parser.add_argument("--causal-cache-dir", default="./semg_feature_cache_causal")
    parser.add_argument("--run-dir", default="./runs/ablations")
    parser.add_argument("--models", default="xgb_fast", help="Comma-separated model names, or 'all'.")
    parser.add_argument("--settings", default=",".join(SETTINGS), help="Any of: " + ", ".join(SETTINGS))
    parser.add_argument("--fold-jobs", type=int, default=4, help="Parallel folds for LR and SVM.")
    parser.add_argument("--exclude-trials", default="", help="Comma-separated trial numbers to leave out, e.g. 11,12.")
    args = parser.parse_args()

    models = list(AVAILABLE_MODELS) if args.models == "all" else args.models.split(",")
    settings = args.settings.split(",")
    excluded = [int(n) for n in args.exclude_trials.split(",") if n]
    out_dir = Path(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    build_feature_cache(FeatureBuildConfig(data_root=args.data_root, cache_dir=args.cache_dir))
    table = exclude_trials(load_table(args.cache_dir), excluded)

    trial_df, label_summary = label_statistics(table, args.data_root)
    trial_df.to_csv(out_dir / "label_statistics_by_trial.csv", index=False)
    write_json(out_dir / "label_statistics.json", label_summary)
    print(label_summary)

    causal_table = None
    if any(SETTINGS[s][1] for s in settings):
        build_causal_cache(FeatureBuildConfig(data_root=args.data_root, cache_dir=args.causal_cache_dir))
        causal_table = exclude_trials(load_table(args.causal_cache_dir), excluded)
        if not (causal_table["y"] == table["y"]).all():
            raise RuntimeError("Causal and zero-phase caches disagree on the labels.")

    # The prior alone needs no classifier.
    for tag, causal, source in (("prior_offline", False, table), ("prior_causal", True, causal_table)):
        if source is not None:
            df = run_setting(source, None, None, out_dir, tag, causal=causal)
            print(tag, summarise(df)["prior"])

    for model_name in models:
        for setting in settings:
            feature_set, causal = SETTINGS[setting]
            tag = f"{model_name}_{setting}"
            started = time.time()
            df = run_setting(
                causal_table if causal else table,
                feature_set,
                model_name,
                out_dir,
                tag,
                causal=causal,
                n_jobs=args.fold_jobs if model_name in FOLD_PARALLEL else 1,
            )
            scores = {v: round(s["mean_macro_f1"], 4) for v, s in summarise(df).items()}
            print(f"[{tag}] macro-F1 {scores} ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
