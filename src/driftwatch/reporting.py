"""Render a monitoring report as a self-contained Markdown document.

Formatting only: every number comes from the stored report.
"""

from __future__ import annotations

from typing import Any

STATUS_ICON = {"healthy": "✅", "warning": "⚠️", "critical": "⛔", "unknown": "❔"}


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}g}" if abs(v) < 1e-3 and v != 0 else f"{v:.{digits}f}"
    return str(v)


def report_to_markdown(run: dict[str, Any]) -> str:
    rep = run.get("report") or {}
    lines = [
        f"# DriftWatch monitoring report {run['id']}",
        "",
        f"- Model: {rep.get('model', {}).get('name')} {rep.get('model', {}).get('version')} (id {run['model_id']})",
        f"- Reference dataset: {run['reference_dataset_id']}; production dataset: {run['production_dataset_id']}"
        + (" **(simulated data)**" if rep.get("simulated") else ""),
        f"- Window: {run.get('monitoring_window') or '–'}; started {run['started_at']}",
        f"- Execution: {run['execution_status']}",
        "",
    ]
    if run["execution_status"] != "completed":
        lines += [f"Run did not complete: {run.get('error')}", ""]
        return "\n".join(lines)

    lines += ["## Status", "", "| Dimension | Status |", "|---|---|"]
    for dim, status in rep["statuses"].items():
        lines.append(f"| {dim} | {STATUS_ICON.get(status, '')} {status} |")

    q = rep["data_quality"]
    lines += ["", "## Data quality", "", f"Outcome: **{q['status']}** ({q['n_rows']} rows)", ""]
    if q["issues"]:
        lines += ["| Severity | Code | Column | Detail |", "|---|---|---|---|"]
        for i in q["issues"]:
            lines.append(f"| {i['severity']} | {i['code']} | {i.get('column') or '–'} | {i['message']} |")
    else:
        lines.append("No issues.")

    lines += ["", "## Feature drift", ""]
    drift = rep.get("data_drift")
    if not drift:
        lines.append("Not assessed (batch rejected).")
    else:
        lines += [f"{drift['n_tested']} features tested, Benjamini–Hochberg at α = {drift['alpha']}; "
                  f"drift in: {', '.join(drift['drifted_features']) or 'none'}.", "",
                  "| Feature | Kind | Method | Statistic | p | p (BH) | PSI | PSI level | Drift |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for f in sorted(drift["features"], key=lambda f: (not f["drift_detected"], -(f["psi"] or 0))):
            lines.append(
                f"| {f['feature']} | {f['kind']} | {f['method']} | {_fmt(f['statistic'])} | {_fmt(f['p_value'])} | "
                f"{_fmt(f['p_value_adjusted'])} | {_fmt(f['psi'])} | {f['psi_level'] or '–'} | {'yes' if f['drift_detected'] else 'no'} |")

    pdrift = rep.get("prediction_drift") or {}
    lines += ["", "## Prediction drift", ""]
    if pdrift.get("status") == "ok":
        lines += [
            f"- Positive-prediction rate: {pdrift['reference_positive_rate']:.3f} → {pdrift['current_positive_rate']:.3f} "
            f"(p = {_fmt(pdrift['positive_rate_p_value'])})",
            f"- Mean probability: {pdrift['reference_mean_probability']:.3f} → {pdrift['current_mean_probability']:.3f}",
            f"- KS p = {_fmt((pdrift.get('ks') or {}).get('p_value'))}; PSI = {_fmt((pdrift.get('psi') or {}).get('drift_score'))}",
        ]
    else:
        lines.append(f"Not assessed: {pdrift.get('reason', pdrift.get('status'))}")

    perf = rep.get("performance") or {}
    lines += ["", "## Performance", ""]
    if perf.get("available"):
        lines += [f"{perf['n_labels']} labelled predictions ({perf['n_positive']} positive).", "",
                  "| Metric | Baseline | Current | Change |", "|---|---|---|---|"]
        for m in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
            lines.append(f"| {m} | {_fmt(perf['baseline'].get(m))} | {_fmt(perf['metrics'].get(m))} | {_fmt(perf['changes'].get(m))} |")
    else:
        lines.append(f"Not available: {perf.get('reason')}")

    cd = rep.get("concept_drift") or {}
    lines += ["", "## Concept-drift indicators", ""]
    if cd.get("available"):
        lines.append(f"Flagged segments: {', '.join(cd['flagged']) or 'none'}.")
    else:
        lines.append(f"Not available: {cd.get('reason')}")

    lines += ["", "## Alerts", ""]
    if not rep["alerts"]:
        lines.append("None.")
    for a in rep["alerts"]:
        lines += [f"### {STATUS_ICON.get(a['severity'], '')} {a['severity'].upper()}: {a['category']}", "",
                  a["description"], "", f"*Suggested investigation:* {a['suggested_action']}", ""]
    lines += ["", "---", "Drift indicates a change worth investigating, not proof that the model is wrong. "
              "Retraining is a separate engineering decision.", ""]
    return "\n".join(lines)
