# Subject-independent upper-limb fatigue state classification from surface electromyography

Code for classifying three self-reported fatigue levels from four-channel surface electromyography (biceps brachii and anterior, medius, and posterior deltoid). It uses the public dataset of Cerqueira et al. ([doi:10.5281/zenodo.14182446](https://doi.org/10.5281/zenodo.14182446), CC BY 4.0), which is not included here.

The pipeline band-pass filters (20 to 450 Hz) and notch filters (50 Hz) the signals, normalizes them by each participant's MVC recordings, cuts each trial into 1 s windows with a 0.5 s stride, and computes per-channel, cross-channel, and global features. By default it adds three trial-progress terms: the window's normalized position in its trial, its square, and its cube. LDA, logistic regression, SVM-RBF, random forest, and XGBoost are evaluated with leave-one-subject-out cross-validation, using two of the remaining subjects for validation. Each classifier's output is decoded three ways: the most probable class per window, the best non-decreasing sequence per trial (monotonic Viterbi), and the same after blending with a sigmoid prior on trial progress.

## Running

Unpack `sEMG_data.zip` and `self_perceived_fatigue_index.zip` from the dataset record into `./data`, then unpack the per-subject archives inside them, so that each participant has the folders `data/sEMG_data/subject_N/` (trials and `MVC/`) and `data/self_perceived_fatigue_index/subject_N/` (ratings).

```bash
python train_fast.py --data-root ./data --models all
```

The script uses every `trial_*.csv` file it finds. The saved results in `fast_features/` come from the first ten trials of each subject. `--no-progress-features` leaves out the trial-progress terms, which also turns off the decoder that uses the prior.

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
