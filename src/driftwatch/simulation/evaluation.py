"""Quantitative evaluation of the monitoring engine on simulated batches.

Measures (spec section 15.3):

* false-positive rate under no drift, per monitoring dimension;
* detection recall per scenario, magnitude and batch size;
* false discoveries for transformation scenarios, where exactly the injected
  feature changed: the mean per-batch false discovery proportion (the
  quantity Benjamini–Hochberg controls) and the share of batches with any
  false flag;
* detection delay for sudden and gradual drift sequences;
* data-quality failure detection;
* execution latency and peak memory.

Proportions come with Wilson 95 % intervals, so a small number of trials is
not mistaken for a precise estimate.
"""

from __future__ import annotations

import time
import tracemalloc
import zlib
from collections.abc import Callable
from typing import Any

import numpy as np

from driftwatch.monitoring.monitor import Monitor
from driftwatch.simulation.drift_generator import DriftGenerator, SimulatedBatch
from driftwatch.simulation.scenarios import QUALITY_FAILURES, SCENARIOS

DIMENSION_OF = {
    "data_drift": "data_drift",
    "prediction_drift": "prediction_drift",
    "concept_drift": "concept_drift",
}

QUALITY_CODES = {
    "missing": {"missing_values"},
    "duplicates": {"duplicate_rows"},
    "invalid_type": {"invalid_type"},
    "out_of_range": {"out_of_range"},
    "unexpected_category": {"unknown_category"},
    "missing_column": {"missing_column"},
}


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials == 0:
        return (float("nan"), float("nan"))
    p = successes / trials
    denom = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denom
    half = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def proportion(successes: int, trials: int) -> dict[str, Any]:
    lo, hi = wilson_interval(successes, trials)
    return {"rate": successes / trials if trials else None, "successes": successes, "trials": trials, "ci95": [lo, hi]}


def flagged(report: dict, dimension: str) -> bool:
    return report["statuses"].get(dimension) in ("warning", "critical")


def _seed(*parts: int) -> int:
    return int(np.random.SeedSequence(list(parts)).generate_state(1)[0])


class Evaluator:
    def __init__(self, monitor: Monitor, generator: DriftGenerator, progress: Callable[[str], None] | None = None) -> None:
        self.monitor = monitor
        self.gen = generator
        self.progress = progress or (lambda msg: None)
        self.latencies: list[float] = []

    def _run(self, batch: SimulatedBatch) -> dict:
        report = self.monitor.run(batch.data)
        self.latencies.append(report["execution_seconds"])
        return report

    # -- no drift --------------------------------------------------------------

    def false_positives(self, sizes: list[int], trials: int) -> dict[str, Any]:
        out = {}
        for n in sizes:
            self.progress(f"no-drift n={n}")
            counts = {d: 0 for d in ("data_drift", "prediction_drift", "performance", "concept_drift", "data_quality", "overall")}
            feature_flags: dict[str, int] = {}
            for t in range(trials):
                r = self._run(self.gen.no_drift(n, _seed(1, n, t)))
                for d in counts:
                    counts[d] += flagged(r, d)
                for f in r["data_drift"]["drifted_features"]:
                    feature_flags[f] = feature_flags.get(f, 0) + 1
            n_features = len(self.monitor.features)
            out[str(n)] = {
                "batch_level": {d: proportion(c, trials) for d, c in counts.items()},
                "per_feature_test_fpr": proportion(sum(feature_flags.values()), trials * n_features),
                "features_flagged": feature_flags,
            }
        return out

    # -- drift scenarios -------------------------------------------------------

    def recall(self, sizes: list[int], trials: int, scenario_ids: list[str] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sid in scenario_ids or [s for s in SCENARIOS if s != "no_drift"]:
            sc = SCENARIOS[sid]
            out[sid] = {"description": sc.description, "category": sc.category, "magnitude_label": sc.magnitude_label, "results": []}
            for n in sizes:
                for m in sc.magnitudes:
                    self.progress(f"{sid} n={n} m={m}")
                    hits = target_feature_hits = other_dims = 0
                    fdp: list[float] = []  # per-batch false discovery proportion
                    batches_with_false_flag = 0
                    for t in range(trials):
                        b = sc.build(self.gen, n, _seed(2, zlib.crc32(sid.encode()), n, int(round(m * 1000)), t), m)
                        r = self._run(b)
                        dim = sc.category
                        hit = flagged(r, dim)
                        drifted = r["data_drift"]["drifted_features"]
                        if dim == "data_drift":
                            affected = [f for f in b.metadata["affected_features"] if f in drifted]
                            hit = hit and bool(affected)
                            target_feature_hits += bool(affected)
                            false_flags = len(drifted) - len(affected)
                            batches_with_false_flag += false_flags > 0
                            # FDP = V / max(R, 1): a batch with no flags counts as 0, as in BH.
                            fdp.append(false_flags / max(len(drifted), 1))
                        if dim == "concept_drift":
                            other_dims += flagged(r, "data_drift")
                        hits += hit
                    row = {"n": n, "magnitude": m, "recall": proportion(hits, trials)}
                    if sc.category == "data_drift" and sc.scenario_id != "education_graduate_share":
                        # Only the injected feature changed, so any other flag is false.
                        row["false_discovery_rate"] = float(np.mean(fdp)) if fdp else None
                        row["batches_with_false_flag"] = proportion(batches_with_false_flag, trials)
                    if sc.category == "concept_drift":
                        row["data_drift_false_flag_rate"] = proportion(other_dims, trials)
                    out[sid]["results"].append(row)
        return out

    # -- sequences -------------------------------------------------------------

    def delays(self, repetitions: int, n: int = 1000, windows: int = 10, change_at: int = 5,
               magnitude: float = 0.10) -> dict[str, Any]:
        self.progress("sudden / gradual sequences")
        sudden_delays, early_alarms, missed = [], 0, 0
        gradual_first: list[float] = []
        for rep in range(repetitions):
            seq = self.gen.sudden(windows, change_at, n, _seed(3, rep),
                                  lambda nn, s: self.gen.numerical_shift(nn, s, ["limit_bal"], magnitude))
            first = None
            for b in seq:
                r = self._run(b)
                if "limit_bal" in r["data_drift"]["drifted_features"]:
                    if b.metadata["window"] < change_at:
                        early_alarms += 1
                    elif first is None:
                        first = b.metadata["window"]
            if first is None:
                missed += 1
            else:
                sudden_delays.append(first - change_at)

            seq = self.gen.gradual(windows, n, _seed(4, rep), magnitude * 2,
                                   lambda nn, s, m: self.gen.numerical_shift(nn, s, ["limit_bal"], m))
            for b in seq:
                r = self._run(b)
                if "limit_bal" in r["data_drift"]["drifted_features"] and b.metadata["window_magnitude"] > 0:
                    gradual_first.append(b.metadata["window_magnitude"])
                    break
        return {
            "setup": {"feature": "limit_bal", "n_per_window": n, "windows": windows, "change_at": change_at,
                      "sudden_magnitude": magnitude, "gradual_max_magnitude": magnitude * 2, "repetitions": repetitions},
            "sudden": {
                "mean_delay_windows": float(np.mean(sudden_delays)) if sudden_delays else None,
                "max_delay_windows": int(max(sudden_delays)) if sudden_delays else None,
                "detected_in_first_window": proportion(sum(d == 0 for d in sudden_delays), repetitions),
                "missed_sequences": missed,
                "pre_change_false_alarms": proportion(early_alarms, repetitions * change_at),
            },
            "gradual": {
                "detected_sequences": proportion(len(gradual_first), repetitions),
                "median_magnitude_at_detection": float(np.median(gradual_first)) if gradual_first else None,
                "min_magnitude_at_detection": float(np.min(gradual_first)) if gradual_first else None,
            },
        }

    # -- quality ----------------------------------------------------------------

    def quality(self, trials: int, n: int = 1000) -> list[dict[str, Any]]:
        self.progress("quality failures")
        out = []
        for kind, column, rate in QUALITY_FAILURES:
            detected = rejected = 0
            for t in range(trials):
                b = self.gen.quality_failure(n, _seed(5, len(out), t), kind, rate, column)
                r = self._run(b)
                codes = {i["code"] for i in r["data_quality"]["issues"]}
                detected += bool(codes & QUALITY_CODES[kind])
                rejected += r["data_quality"]["status"] == "rejected"
            out.append({"kind": kind, "column": column, "rate": rate,
                        "detected": proportion(detected, trials), "rejected": proportion(rejected, trials)})
        return out

    # -- resources ---------------------------------------------------------------

    def resources(self, n: int = 2000) -> dict[str, Any]:
        batch = self.gen.no_drift(n, 999)
        tracemalloc.start()
        t0 = time.perf_counter()
        self.monitor.run(batch.data)
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        lat = np.array(self.latencies) if self.latencies else np.array([elapsed])
        return {
            "single_run_n": n,
            "single_run_seconds": elapsed,
            "peak_python_memory_mb": peak / 2**20,
            "all_runs": {"count": int(lat.size), "mean_seconds": float(lat.mean()),
                         "p95_seconds": float(np.percentile(lat, 95))},
        }
