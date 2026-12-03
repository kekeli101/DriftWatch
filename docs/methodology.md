# Detection methodology (Phase 3)

The code is in `src/driftwatch/detection/`, `monitoring/` and `alerts/`. All
thresholds are in `MonitoringConfig` (`src/driftwatch/config.py`). The
defaults below are starting points. Their measured behaviour is in
[evaluation.md](evaluation.md).

## Pipeline of one monitoring run

1. **Validate** the batch (schema and data quality). A rejected batch stops
   here: drift, prediction, performance and concept results are reported as
   unavailable, never computed on broken data.
2. **Feature drift.** Each of the 23 model-domain features (including `sex`,
   which is monitored but not a model input) gets a significance test and a
   PSI.
3. **Multiple-testing correction** across features (Benjamini–Hochberg).
4. **Prediction drift** on the model's probabilities for the batch.
5. **Performance** and **concept-drift indicators**, only for rows with
   ground-truth labels.
6. **Decision engine.** Each dimension gets its own status, then alerts are
   generated.

## Methods

| Feature kind | Significance test | Magnitude |
|---|---|---|
| Numerical (14) | Two-sample KS (SciPy `ks_2samp`) | KS distance D; PSI on 10 reference-quantile bins |
| Categorical (3) and ordinal (6) | Chi-square homogeneity, 2 × K table (SciPy `chi2_contingency`, no Yates correction) | Cramér's V; categorical PSI |

**KS.** D = sup |F_ref − F_cur|. Assumes independent observations and
continuous data. Many features here are discrete; with ties the asymptotic
p-value is conservative, so it misses drift rather than inventing it. Below
`min_samples` (50) per side, the result is `insufficient_data`.

**PSI.** Implemented from scratch (`psi_detector.py`). Bin edges are the
reference deciles, deduplicated for discrete features. The outer bins are
open, so values beyond the reference range still count. Empty-bin
proportions are floored at ε = 1e-4 and renormalised. With that floor, a
reference decile that empties completely contributes about 0.69. Categorical
PSI uses one bin per reference category plus an "unseen" bin. The
0.10 / 0.25 thresholds are industry conventions, not significance levels.

**Chi-square.** Cochran's rule is enforced: every expected count ≥ 1, and
≥ 80 % of them ≥ 5. If the table fails, the rarest categories are merged
into `__other__`, one at a time. If fewer than two columns remain, the
result is `not_applicable` rather than an invalid p-value. New and vanished
categories are reported explicitly.

**Benjamini–Hochberg.** Testing 23 features at α = 0.05 without correction
gives about a 69 % chance of at least one false alarm per batch under no
drift. BH controls the false discovery rate at α. It is valid under
independence or positive dependence, and approximate otherwise. The six
monthly bill amounts are strongly correlated (spec §19, limitation 7). A
feature drifts when its adjusted p-value ≤ α.

**Prediction drift.** The model's probabilities on the reference data are
the baseline. The checks are KS and PSI on the probabilities, and a 2 × 2
chi-square test on the positive-prediction rate; the two p-values are
BH-adjusted together. A shift raises an alert only if it is both significant
and material. Testing showed that a 10 % credit-limit increase makes the
probability distribution significantly different at n = 1,000 while moving
PSI by only 0.015, too small to act on. Such a shift is still recorded in the
report (`detected: true`, `material: false`). The reference probabilities are in-sample, on the
training data. For a regularised logistic regression on 18,000 rows the
optimism is small, but it is not zero.

**Performance.** The same metric code as training evaluation
(`modeling/evaluation.py`), compared with the model's recorded test metrics.
It is not computed below 200 labels or below 20 labels of either class, and
is reported as unavailable with a reason.

**Concept-drift indicators.** These need labels. For segments (`pay_1`
codes, `education` codes, and `limit_bal` and `age` reference quartiles) the
method compares the **calibration gap**: observed default rate minus mean
predicted probability.

- Covariate shift changes who is in a segment, but the model's predictions
  follow X, so the gap stays roughly stable.
- A change in P(Y | X) moves the gap.
- Each segment gets z = Δgap / √(v_cur + v_ref), with v = Σp(1−p)/n², and
  the p-values are BH-adjusted. A segment is flagged when q ≤ α and
  |Δgap| ≥ 0.05.

These are indicators to investigate. Model error that differs within a
segment can also move the gap.

## Decision engine

Each dimension gets its own status: data quality, data drift, prediction
drift, performance and concept drift. The overall status is the worst
**assessed** status. `unknown` (not assessable) is never counted as healthy,
and it does not mask other dimensions.

| Dimension | Warning | Critical | Unknown |
|---|---|---|---|
| Data quality | Batch WARNING (any issue) | Batch REJECTED | – |
| Data drift | ≥ 1 feature with q ≤ α | Any drifted feature with PSI ≥ 0.25, or ≥ 3 drifted features | Batch rejected or nothing testable |
| Prediction drift | BH-adjusted p ≤ α **and** material change (PSI ≥ 0.10 or Δ positive rate ≥ 5 points) | PSI ≥ 0.25 or Δ positive rate ≥ 10 points | No model or too few rows |
| Performance | Drop ≥ warning limit (AUC 0.03, F1 0.05, recall 0.05) | Drop ≥ critical limit (AUC 0.07, F1 0.10, recall 0.10) | Too few labels |
| Concept drift | ≥ 1 flagged segment | ≥ 3 flagged segments | Too few labels |

The engine creates one alert per non-healthy dimension, not one per feature,
to avoid alert floods. Each alert carries:

- the affected features;
- statistical evidence;
- a suggested **investigation** action;
- the model's name and version, and the monitoring-run ID;
- a status, starting as `open`.

Nothing triggers retraining.

## Batch validation

| Check | Warning | Rejected |
|---|---|---|
| Required feature column missing | – | always |
| Unexpected column | always (ignored) | – |
| Empty batch | – | < 1 row |
| Missing values (per feature) | > 0 % | > 20 % |
| Wrong type or out of range (per column) | any | > 5 % |
| Unknown category, REJECT-policy column (`sex`, target) | – | any |
| Unknown category, WARN-policy column | any | > 5 % |
| Duplicate feature rows | > 1 % | – |
| Duplicate identifiers | any | – |

Identifier and target columns are optional, because production batches
usually arrive before outcomes are known. Rows with missing feature values
are not scored by the model; their count is reported as `n_unscored_rows`.
