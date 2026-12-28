# Physiologically Constrained Decoding of Surface Electromyography for Subject-Independent Upper Limb Fatigue State Classification

Surface electromyography is the primary non-invasive tool for monitoring muscle fatigue. Standard classifiers label each signal window independently and ignore a basic physiological fact: within a single bout of exertion, fatigue accumulates monotonically and does not spontaneously reverse. This study introduces a decoding pipeline that enforces this constraint. A monotonic Viterbi decoder finds the globally optimal non-decreasing label sequence over a trial in linear time, and a progress-aware sigmoid prior, estimated from training data, encodes the expected pacing of fatigue and is blended with classifier posteriors before decoding. The pipeline was evaluated with strict leave-one-subject-out cross-validation on a public dataset of 13 healthy adults performing 12 dynamic upper-limb movements under a three-level fatigue scale, using a 128-dimensional feature set from four-channel surface electromyography. XGBoost achieved a macro-averaged F1 of 0.719, compared with 0.703 for raw argmax decoding; the gain was consistent across all five classifiers and statistically significant after Bonferroni correction. The three trial-progress features ranked above all 125 signal-derived features. Exploiting the irreversibility of fatigue progression thus improves subject-independent classification at negligible computational cost.

## Ablations and causal decoding

`run_ablations.py` separates what comes from the sEMG signal and what comes from trial timing, and evaluates a causal (forward-only) variant of the pipeline.

| Setting | Classifier inputs |
|---|---|
| `full` | sEMG features and trial-progress terms |
| `emg` | sEMG features only |
| `progress` | trial-progress terms only |
| `causal` | sEMG features and elapsed time, causal |
| `causal_emg` | sEMG features only, causal |
| `causal_time` | elapsed time only, causal |
| `rel`, `causal_rel` | change of each sEMG feature since the first 12 s of its trial (offline, causal) |
| `emg_rel`, `causal_emg_rel` | sEMG features and their change since the first 12 s |
| `causal_emg_rel_time` | the same with elapsed time, causal |

The change features use past windows only: the mean of the last 23 windows minus the mean of the first 23, in units of the standard deviation over the first 23, and zero during the first 12 s.

In the causal settings, filtering runs forward only, elapsed seconds replace normalized progress, and the decoder never changes an earlier output. The script also decodes the sigmoid prior without a classifier and writes label-transition and monotonicity statistics to `label_statistics.json`.

```bash
python run_ablations.py --data-root ./data --models all --exclude-trials 11,12
```

`--exclude-trials 11,12` keeps the first ten trials of each subject, which is what the saved results in `fast_features/` use. Tests run with `python -m pytest`.
