# Baseline model (Phase 2)

## Reproducing

```bash
python scripts/download_data.py   # if not already done
python scripts/train_model.py     # add --force to retrain an existing version
```

Training takes about 30 seconds on 4 CPUs. Outputs (all git-ignored):

| Output | Path |
|---|---|
| Reference dataset v1 (training partition) | `data/reference/credit_default_reference_v1.csv` |
| Split record (seed, fractions, checksums) | `data/reference/credit_default_reference_v1.metadata.json` |
| Test partition | `data/processed/splits/test_v1.csv` |
| Production holdout | `data/processed/splits/production_holdout_v1.csv` |
| Model artifacts | `models/versions/credit_default_<algorithm>-1.0.0/` |
| Training report | `models/training_report_1.0.0.json` |

## Decisions

| Decision | Choice | Where |
|---|---|---|
| Split | Stratified on target, 60 / 20 / 20, seed 42 | `config.SPLIT_FRACTIONS`, `config.RANDOM_SEED` |
| Reference dataset | Training partition, saved as v1 and never modified | `scripts/train_model.py` |
| Protected attribute | `sex` excluded from model inputs. It is still in the reference data, so it can be monitored | `config.MODEL_EXCLUDED_FEATURES` |
| Undocumented codes | `education` 0, 5, 6 → 4 ("others"); `marriage` 0 → 3 ("others"). Repayment codes −2 and 0 unchanged | `config.CATEGORY_MERGES` |
| Numerical encoding | `StandardScaler` | `modeling/preprocessing.py` |
| Categorical and ordinal encoding | One-hot, unseen codes encoded as all zeros | `modeling/preprocessing.py` |
| Decision threshold | 0.5 (not tuned, see limitations) | `config.DECISION_THRESHOLD` |
| Hyperparameters | Fixed defaults, no search | `modeling/train.py` |

The repayment-status features are ordinal, but they are one-hot encoded.
Their default rates are not monotonic across codes −2, −1 and 0 (13.2 %,
16.8 % and 12.8 % for `pay_1`), so a single linear coefficient would
misrepresent them.

### Single preprocessing path

The saved artifact is one scikit-learn `Pipeline`: merge category codes, then
select and encode features, then the classifier. It takes rows in canonical
raw form, with all 25 schema columns. `id`, `sex` and the target are dropped
inside the pipeline, and the tests check that changing them does not change
the output. Partitions are therefore stored raw, the reference data is
directly comparable with raw production batches, and no code outside the
artifact repeats a preprocessing step.

### Leakage controls

- Scaler and encoder statistics are fitted on the training partition only,
  because they live inside the pipeline. During cross-validation they are
  refitted within each fold.
- The test partition is scored once, after model choices were fixed. No
  decision in this phase was tuned on it.
- The production holdout is not scored in this phase. It is reserved for the
  Phase 4 drift experiments.
- The integration tests check that partition IDs are disjoint and cover all
  30,000 rows.

### Integrity

- Every partition and model file has a SHA-256 checksum in its metadata.
- Loading a model verifies its checksum before unpickling. joblib files can
  run code when loaded, so only load artifacts this project produced.
- Rerunning the script refuses to change an existing reference dataset; a
  change needs a new reference version.
- Rerunning also refuses to overwrite an existing model version without
  `--force`.

## Results

Measured on 2026-12-03 with scikit-learn 1.9.1 on Python 3.12.13. The split
has 18,000 train, 6,000 test and 6,000 holdout rows, each with a default rate
of 22.12 %. Precision, recall and F1 are for the default class at threshold
0.5.

### 5-fold cross-validation on the training partition (mean ± sd)

| Metric | Logistic regression | Random forest |
|---|---|---|
| ROC-AUC | 0.7668 ± 0.0101 | 0.7804 ± 0.0083 |
| Precision | 0.6899 ± 0.0251 | 0.6888 ± 0.0221 |
| Recall | 0.3649 ± 0.0169 | 0.3631 ± 0.0124 |
| F1 | 0.4769 ± 0.0114 | 0.4753 ± 0.0083 |
| Log loss | 0.4359 ± 0.0034 | 0.4282 ± 0.0041 |

### Test partition (scored once)

| Metric | Logistic regression | Random forest |
|---|---|---|
| Accuracy | 0.8122 | 0.8132 |
| Precision | 0.6502 | 0.6599 |
| Recall | 0.3263 | 0.3203 |
| F1 | 0.4345 | 0.4313 |
| ROC-AUC | 0.7538 | 0.7731 |
| Log loss | 0.4475 | 0.4362 |
| Confusion matrix (TN / FP / FN / TP) | 4440 / 233 / 894 / 433 | 4454 / 219 / 902 / 425 |

The accuracy-only baseline of always predicting "no default" would score
0.7788, so accuracy alone says little about these models.

### Model roles

Logistic regression is the **baseline (monitored) model**, as the spec
specifies. Random forest ranks risk somewhat better: ROC-AUC is about 0.014
higher in CV, more than one standard deviation of either model. But at the
0.5 threshold the two are practically identical on precision, recall and F1.
For a monitoring platform, the linear model is the easier one to reason
about when drift appears, because its coefficients show how a shifted
feature moves the score. The random forest stays as the comparison artifact.

## Limitations

1. **Recall for defaults is low: about 33 % at threshold 0.5.** About two in
   three defaulters are missed. Recall matters in this domain, so the threshold
   should be chosen deliberately, from out-of-fold predictions on the training
   partition and an explicit cost of a missed default versus a false alarm.
   This was not done, so as not to make a business trade-off without input.
2. No hyperparameter search. The models are reasonable baselines, not
   optimised ones.
3. Probability calibration has not been checked. Prediction-drift monitoring
   will compare probability distributions, so calibration on the reference
   data should be measured before probabilities are interpreted as risk.
4. Random-forest probabilities can differ at around 1e-16 between runs,
   because trees are averaged across threads. Metrics are unaffected; the tests
   allow differences up to 1e-12.
5. Payment and bill amounts are heavily skewed and only standardised. A log
   transform may help the linear model. Not tried.
6. All data comes from one six-month period, so this split cannot show
   temporal drift. It has to be simulated (Phase 4).
