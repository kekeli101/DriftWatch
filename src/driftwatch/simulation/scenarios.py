"""Catalogue of named drift scenarios for the credit-default dataset.

The specification's examples talk about income and self-employment, which
this dataset does not contain. They are restated with real features:

* "income / loan amount rises"   → ``limit_bal`` (credit limit) scaled up;
* "bill sizes change"            → ``bill_amt_1`` scaled;
* "self-employed share rises"    → share of ``education`` = 1 (graduate school)
  raised by selection;
* "riskier applicants"           → over-sampling by model-predicted risk;
* "economic downturn"            → concept shift: more defaults among
  applicants with no current delay, features unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from driftwatch.simulation.drift_generator import DriftGenerator, SimulatedBatch

Builder = Callable[[DriftGenerator, int, int, float], SimulatedBatch]


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    description: str
    category: str  # data_drift | prediction_drift | concept_drift | quality | none
    magnitude_label: str
    magnitudes: tuple[float, ...]  # weak → strong, used by the evaluation
    build: Builder


SCENARIOS: dict[str, Scenario] = {
    s.scenario_id: s
    for s in [
        Scenario("no_drift", "Unmodified sample of the production holdout", "none",
                 "-", (0.0,), lambda g, n, seed, m: g.no_drift(n, seed)),
        Scenario("limit_bal_increase", "Credit limits scaled up by the magnitude", "data_drift",
                 "relative increase", (0.02, 0.05, 0.10, 0.20),
                 lambda g, n, seed, m: g.numerical_shift(n, seed, ["limit_bal"], m)),
        Scenario("bill_amt_variance", "Spread of September bill amounts widened", "data_drift",
                 "relative spread increase", (0.05, 0.10, 0.25, 0.50),
                 lambda g, n, seed, m: g.numerical_shift(n, seed, ["bill_amt_1"], m, mode="variance")),
        Scenario("age_increase", "Applicant ages scaled up", "data_drift",
                 "relative increase", (0.01, 0.03, 0.05, 0.10),
                 lambda g, n, seed, m: g.numerical_shift(n, seed, ["age"], m)),
        Scenario("education_graduate_share", "Share of graduate-school applicants raised", "data_drift",
                 "target share of education=1 (source ≈ 0.35)", (0.38, 0.42, 0.50, 0.60),
                 lambda g, n, seed, m: g.categorical_shift(n, seed, "education", 1, m)),
        Scenario("riskier_applicants", "Over-sample applicants the model rates as risky", "prediction_drift",
                 "selection strength", (0.1, 0.25, 0.5, 1.0),
                 lambda g, n, seed, m: g.prediction_shift(n, seed, m)),
        Scenario("downturn_concept", "More defaults among applicants with no current delay; features unchanged",
                 "concept_drift", "flip probability for non-defaulters in segment", (0.02, 0.05, 0.10, 0.20),
                 lambda g, n, seed, m: g.concept_shift(n, seed, m)),
    ]
}

QUALITY_FAILURES = (
    ("missing", "age", 0.05),
    ("missing", "age", 0.30),
    ("duplicates", "age", 0.05),
    ("invalid_type", "limit_bal", 0.02),
    ("invalid_type", "limit_bal", 0.10),
    ("out_of_range", "age", 0.01),
    ("out_of_range", "age", 0.10),
    ("unexpected_category", "education", 0.02),
    ("unexpected_category", "sex", 0.01),
    ("missing_column", "pay_3", 1.0),
)
