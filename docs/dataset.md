# Dataset: UCI Default of Credit Card Clients

## Provenance

| Item | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset 350 |
| Landing page | https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients |
| Download | `https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip` |
| Archive SHA-256 | `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602` |
| Archive contents | `default of credit card clients.xls` (5,539,328 bytes, dated 2023-05-22) |
| Licence | CC BY 4.0 (stated on the UCI landing page; checked 2026-12-03) |
| Introductory paper | Yeh, I. & Lien, C. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications. doi:10.1016/j.eswa.2007.12.020 |
| Population | Credit card clients of a bank in Taiwan, April–September 2005 |

CC BY 4.0 permits reuse with attribution. The data is still **not committed**
to this repository: `scripts/download_data.py` fetches it, verifies the
checksum above, and writes the processed file and a provenance record
(`data/processed/credit_default.metadata.json`). If UCI ever serves a
different file, the checksum check fails instead of silently changing the
baseline.

The records are anonymised (no names or account numbers), but they describe
real people. Public demos should keep using this anonymised data or synthetic
data derived from it (spec section 18).

## Reproducing

```bash
python scripts/download_data.py
```

The script is idempotent: a valid existing archive is reused, and a corrupt
one is reported rather than overwritten.

## Schema

Defined in code at `src/driftwatch/ingestion/schema.py`
(`CREDIT_DEFAULT_SCHEMA`, version 1.0). Source columns are renamed to
snake_case. The source names the first repayment-status column `PAY_0` but
the first bill and payment columns `BILL_AMT1` / `PAY_AMT1`. Canonical names
index all three monthly series from 1 (September 2005) to 6 (April 2005).

| Canonical name | Source | Role | Kind | Valid values |
|---|---|---|---|---|
| `id` | `ID` | identifier | – | ≥ 1, unique |
| `limit_bal` | `LIMIT_BAL` | feature | numerical | ≥ 0 (NT$) |
| `sex` | `SEX` | feature | categorical | 1 male, 2 female |
| `education` | `EDUCATION` | feature | categorical | 1–4 documented; 0, 5, 6 observed |
| `marriage` | `MARRIAGE` | feature | categorical | 1–3 documented; 0 observed |
| `age` | `AGE` | feature | numerical | 18–100 |
| `pay_1`…`pay_6` | `PAY_0`, `PAY_2`…`PAY_6` | feature | ordinal | −2…9 |
| `bill_amt_1`…`bill_amt_6` | `BILL_AMT1`…`BILL_AMT6` | feature | numerical | any integer (negative = credit balance) |
| `pay_amt_1`…`pay_amt_6` | `PAY_AMT1`…`PAY_AMT6` | feature | numerical | ≥ 0 |
| `default_next_month` | `default payment next month` | target | binary | 0, 1 |

That is 23 features: 14 numerical, 3 categorical and 6 ordinal.

The age bounds and the non-negative minimums are plausibility limits chosen
for validation, not values from the documentation.

### Mapping from the specification's illustrative features

Spec section 4.3 listed example features and said the final list must follow
the real dataset. Several of them **do not exist** in this dataset:

| Spec example | In this dataset |
|---|---|
| Annual income | Not available |
| Loan amount | Not available (`limit_bal` is a credit limit, not a loan) |
| Credit limit | `limit_bal` |
| Age | `age` |
| Existing debt | Nearest proxy: `bill_amt_*` (monthly statement balances) |
| Repayment history | `pay_1`…`pay_6`, `pay_amt_1`…`pay_amt_6` |
| Employment status | Not available |
| Education level | `education` |
| Marital status | `marriage` |
| Default outcome | `default_next_month` |

No derived features (for example loan-to-income) are defined, because their
source fields are missing. Drift-simulation scenarios written in terms of
"income" or "self-employed applicants" have to be restated using the
features that exist (for example a shift in `limit_bal`, or in the
`education` mix).

## Observed characteristics

All figures below are measured on the file with the checksum above.

- 30,000 rows and 25 columns, all integers, **no missing values**, `id` unique.
- Positive class (default) rate: **22.12 %** (6,636 / 30,000). The classes are
  imbalanced, so accuracy alone is a poor performance metric.
- `limit_bal` ranges from 10,000 to 1,000,000 (median 140,000) and takes only
  81 distinct values. It is effectively discrete, which affects KS-test
  interpretation (ties) and PSI binning.
- `age` ranges from 21 to 79.
- 1,930 rows have at least one negative `bill_amt_*`.
- 17.5 % of `pay_amt_1` values are exactly zero. Payment amounts are
  zero-inflated and heavily right-skewed.

### Undocumented category codes

| Column | Code | Rows | Default rate |
|---|---|---|---|
| `education` | 0 | 14 | 0.0 % |
| `education` | 5 | 280 | 6.4 % |
| `education` | 6 | 51 | 15.7 % |
| `marriage` | 0 | 54 | – |
| `pay_*` | −2, 0 | most common codes (e.g. `pay_1`: 2,759 and 14,737 rows) | 13.2 %, 12.8 % (`pay_1`) |

The documentation defines repayment status as −1 = paid duly and 1–9 = months
of delay. It does not define −2 or 0, but these are the most frequent codes.
They are commonly read as "no consumption" and "revolving credit / minimum
paid", but that reading is not confirmed by the source. The schema accepts
these codes (policy `warn`) because they are part of the reference
distribution. Whether to merge them (for example education 0/5/6 into 4,
"others") is a Phase 2 preprocessing decision, and it must then be applied
identically to production data.

### Duplicates and label conflicts

- 35 rows duplicate another row on every column except `id`.
- 56 rows duplicate another row on all features (excluding `id` and the target).
  So some identical feature vectors carry **different** labels: irreducible
  label noise in this data.

These rows are kept in the reference data. The data-quality checker will
measure duplicate rates in production batches against this baseline, rather
than treating any duplicate as an error.

### Signal worth knowing about

The default rate rises sharply with the most recent repayment delay
(`pay_1`): 16.8 % for code −1, but 69.1 % for code 2 (two months' delay).
The repayment-status features are likely to dominate the model. Concept-drift
scenarios that change the `pay_1` → default relationship will therefore be
the most visible in performance metrics.

## Fairness note

`sex` is a protected attribute (observed default rates: 24.2 % male,
20.8 % female). Using it as a model input is a Phase 2 decision. Excluding it
from the model does not mean it should stop being monitored: tracking its
distribution and the model's per-group performance is useful drift and
fairness monitoring either way.
