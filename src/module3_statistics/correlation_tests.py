"""Pearson correlation reporting (thesis Ch. III, p. 32-33).

evaluate.py already computes Pearson r/p between complexity (params, size_mb)
and performance (latency_ms, accuracy) across the evaluated models -- see
`complexity_correlations()` in evaluate.py -- and stores it under the
"correlations" key of performance_metrics.json. This module doesn't recompute
that (same formula, same inputs -- recomputing would just be duplicated
logic); it reformats it for the Module 3 report.

Caveat carried over from evaluate.py: n = number of models (3 here), so
p-values are not meaningful -- treat r as descriptive only.
"""


def format_correlations(payload_correlations):
    """Takes the "correlations" section of performance_metrics.json and
    returns a list of {"pair", "x", "y", "r", "p_value"} rows for reporting.
    """
    n = payload_correlations.get("n")
    rows = []
    for pair_key, values in payload_correlations.get("pairs", {}).items():
        x_key, y_key = pair_key.split("_vs_")
        rows.append({
            "pair": pair_key,
            "x": x_key,
            "y": y_key,
            "r": values["r"],
            "p_value": values["p_value"],
            "n": n,
        })
    return rows
