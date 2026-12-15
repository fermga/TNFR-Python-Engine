"""Utility functions for TNFR SDK.

This module provides helper functions for common operations,
analysis, and visualization support.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .._coherence_validation import validate_structural_coherence
from .._exact_time import bounded_represented_real, finite_represented_real
from ..metrics.common import finite_mean, finite_population_std
from ..utils.io import _reject_duplicate_json_keys as _reject_duplicate_keys
from ..utils.io import json_dumps, json_loads, safe_write

__all__ = [
    "compare_networks",
    "compute_network_statistics",
    "export_to_json",
    "import_from_json",
]


def compare_networks(
    networks: dict[str, Any],
    metrics: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compare metrics across multiple networks.

    Selected scalar observations are re-admitted before use. An invalid
    coherence sample cannot enter the comparison as a measured value.

    Parameters
    ----------
    networks : dict[str, NetworkResults]
        Dictionary mapping network names to their results.
    metrics : list[str], optional
        list of metrics to compare. If None, compares all available.
        Options: 'coherence', 'avg_si', 'avg_delta_nfr', 'node_count'

    Returns
    -------
    dict[str, dict[str, float]]
        Comparison table with metrics for each network.

    Examples
    --------
    >>> from tnfr.sdk import TNFRExperimentBuilder
    >>> comparison = TNFRExperimentBuilder.compare_topologies(30, 5)
    >>> from tnfr.sdk.utils import compare_networks
    >>> stats = compare_networks(comparison)
    """
    if metrics is None:
        metrics = ["coherence", "avg_si", "avg_delta_nfr", "node_count"]

    comparison: dict[str, dict[str, float]] = {}
    for name, results in networks.items():
        comparison[name] = {}

        if "coherence" in metrics:
            comparison[name]["coherence"] = validate_structural_coherence(
                results.coherence
            )

        if "avg_si" in metrics:
            si_values = list(results.sense_indices.values())
            comparison[name]["avg_si"] = finite_mean(si_values, name="Si")

        if "avg_delta_nfr" in metrics:
            dnfr_values = list(results.delta_nfr.values())
            comparison[name]["avg_delta_nfr"] = finite_mean(
                dnfr_values, name="DeltaNFR"
            )

        if "node_count" in metrics:
            comparison[name]["node_count"] = len(results.sense_indices)

    return comparison


def compute_network_statistics(results: Any) -> dict[str, float]:
    """Compute extended statistics for a network.

    Present scalar observations use shared represented-real admission.
    Coherence is in [0, 1] and average capacity is nonnegative; missing optional
    averages remain omitted. Statistics consume the admitted representation,
    including extrema, without changing the supplied result.

    Parameters
    ----------
    results : NetworkResults
        Results from network measurement.

    Returns
    -------
    dict[str, float]
        Dictionary of computed statistics.

    Examples
    --------
    >>> from tnfr.sdk import TNFRNetwork
    >>> network = TNFRNetwork().add_nodes(10).connect_nodes(0.3)
    >>> results = network.apply_sequence("basic_activation").measure()
    >>> from tnfr.sdk.utils import compute_network_statistics
    >>> stats = compute_network_statistics(results)
    """
    si_values = [
        finite_represented_real(value, "Si")[0]
        for value in results.sense_indices.values()
    ]
    dnfr_values = [
        finite_represented_real(value, "DeltaNFR")[0]
        for value in results.delta_nfr.values()
    ]

    stats = {
        "coherence": validate_structural_coherence(results.coherence),
        "node_count": len(si_values),
    }

    if si_values:
        stats["avg_si"] = finite_mean(si_values, name="Si")
        stats["min_si"] = min(si_values)
        stats["max_si"] = max(si_values)

        stats["std_si"] = finite_population_std(si_values, name="Si")

    if dnfr_values:
        stats["avg_delta_nfr"] = finite_mean(dnfr_values, name="DeltaNFR")
        stats["min_delta_nfr"] = min(dnfr_values)
        stats["max_delta_nfr"] = max(dnfr_values)

        stats["std_delta_nfr"] = finite_population_std(dnfr_values, name="DeltaNFR")

    if results.avg_vf is not None:
        stats["avg_vf"] = bounded_represented_real(results.avg_vf, "avg_vf", minimum=0)[
            0
        ]

    if results.avg_phase is not None:
        stats["avg_phase"] = finite_represented_real(results.avg_phase, "avg_phase")[0]

    return stats


def export_to_json(
    network_data: Any,
    filepath: Path | str,
    indent: int = 2,
) -> None:
    """Export network data without overwriting reports on serialization errors.

    Non-string keys retain the standard JSON encoder's conversions, but two
    distinct keys that become the same JSON object name are rejected, including
    inside nested objects. Existing Python-dictionary key loss cannot be undone.

    Parameters
    ----------
    network_data : TNFRNetwork or NetworkResults or dict
        Network data to export. If TNFRNetwork, calls export_to_dict().
        If NetworkResults, calls to_dict(). Otherwise uses dict directly.
    filepath : Path or str
        Path where JSON file should be saved.
    indent : int, default=2
        JSON indentation level for readability.

    Examples
    --------
    >>> from tnfr.sdk import TNFRNetwork
    >>> from tnfr.sdk.utils import export_to_json
    >>> network = TNFRNetwork().add_nodes(10).connect_nodes(0.3)
    >>> export_to_json(network, "network.json")
    """
    payload = _encode_export_json(network_data, indent=indent, ensure_ascii=False)
    safe_write(Path(filepath), lambda stream: stream.write(payload))


def _encode_export_json(network_data: Any, *, indent: int, ensure_ascii: bool) -> str:
    """Serialize and admit the exact destination payload before any write."""
    # Convert to dict if needed
    if hasattr(network_data, "export_to_dict"):
        data = network_data.export_to_dict()
    elif hasattr(network_data, "to_dict"):
        data = network_data.to_dict()
    else:
        data = network_data

    # Serialize before opening a destination, then reuse the shared atomic
    # writer. Failed serialization cannot truncate an existing report.
    separators = (",", ":")
    if not ensure_ascii:
        separators = (",", ": ") if indent is not None else (", ", ": ")
    payload = json_dumps(
        data,
        indent=indent,
        ensure_ascii=ensure_ascii,
        allow_nan=False,
        separators=separators,
    )

    # Check actual encoded names recursively instead of duplicating the
    # encoder's int/float/bool/None conversion rules. The hook need not retain
    # a second decoded object tree, and validation precedes any file writes.
    json.loads(payload, object_pairs_hook=_reject_duplicate_keys)
    return payload


def import_from_json(filepath: Path | str) -> Any:
    """Import JSON data without reconstructing a live network.

    Duplicate object names and nonfinite numbers are rejected at every depth.
    Nonzero fractional literals that underflow to binary64 zero are rejected;
    representable fractional numbers retain standard JSON float rounding.
    Integer literals retain Python's integer representation. Decoding does not
    authenticate report provenance or validate a study recipe's model fields.

    Parameters
    ----------
    filepath : Path or str
        Path to JSON file to load.

    Returns
    -------
    Any
        Decoded JSON data; object, array and scalar roots are supported.

    Examples
    --------
    >>> from tnfr.sdk.utils import import_from_json
    >>> data = import_from_json("network.json")
    >>> print(data['metadata']['nodes'])
    """
    return json_loads(Path(filepath).read_text(encoding="utf-8"))


def format_comparison_table(
    comparison: dict[str, dict[str, float]],
    metrics: list[str] | None = None,
) -> str:
    """Format a comparison without replacing unavailable measurements by zero.

    Parameters
    ----------
    comparison : dict[str, dict[str, float]]
        Comparison data from compare_networks().
    metrics : list[str], optional
        Metrics to include in table. If None, uses all available.

    Returns
    -------
    str
        Formatted table string.

    Examples
    --------
    >>> from tnfr.sdk import TNFRExperimentBuilder
    >>> from tnfr.sdk.utils import compare_networks, format_comparison_table
    >>> results = TNFRExperimentBuilder.compare_topologies(20, 3)
    >>> comp = compare_networks(results)
    >>> print(format_comparison_table(comp))
    """
    if not comparison:
        return "No networks to compare"

    # Get all available metrics if not specified
    if metrics is None:
        metrics = list(dict.fromkeys(key for row in comparison.values() for key in row))

    # Build table
    lines = []

    # Header
    header = f"{'Network':<20} " + " ".join(f"{m:>12}" for m in metrics)
    lines.append(header)
    lines.append("-" * len(header))

    # Data rows
    for network_name, data in sorted(comparison.items()):
        formatted = []
        for metric in metrics:
            try:
                value = finite_represented_real(data.get(metric), metric)[0]
            except (TypeError, ValueError):
                formatted.append(f"{'unavailable':>12}")
            else:
                formatted.append(f"{value:>12.3f}")
        values = " ".join(formatted)
        lines.append(f"{network_name:<20} {values}")

    return "\n".join(lines)


def suggest_sequence_for_goal(goal: str) -> tuple[str, str]:
    """Suggest operator sequence for a specific goal.

    Parameters
    ----------
    goal : str
        Description of the goal. Options:
        - "activation", "start", "initialize"
        - "stabilize", "consolidate"
        - "explore", "diverge"
        - "synchronize", "align", "coordinate"
        - "mutate", "innovate", "create"

    Returns
    -------
    tuple[str, str]
        (sequence_name, description) tuple.

    Examples
    --------
    >>> from tnfr.sdk.utils import suggest_sequence_for_goal
    >>> seq, desc = suggest_sequence_for_goal("stabilize")
    >>> print(f"Use: {seq}")
    >>> print(f"Description: {desc}")
    """
    goal_lower = goal.lower()

    suggestions = {
        "activation": (
            "basic_activation",
            "Initiates network with emission, reception, coherence, and resonance",
        ),
        "start": (
            "basic_activation",
            "Initiates network with emission, reception, coherence, and resonance",
        ),
        "initialize": (
            "basic_activation",
            "Initiates network with emission, reception, coherence, and resonance",
        ),
        "stabilize": (
            "stabilization",
            "Establishes and maintains coherent structure with recursivity",
        ),
        "consolidate": (
            "consolidation",
            "Consolidates structure with recursive coherence and silence",
        ),
        "explore": (
            "exploration",
            "Explores phase space with dissonance and transition",
        ),
        "diverge": (
            "exploration",
            "Explores phase space with dissonance and transition",
        ),
        "synchronize": (
            "network_sync",
            "Synchronizes nodes through coupling and resonance",
        ),
        "align": ("network_sync", "Synchronizes nodes through coupling and resonance"),
        "coordinate": (
            "network_sync",
            "Synchronizes nodes through coupling and resonance",
        ),
        "mutate": (
            "creative_mutation",
            "Generates variation through dissonance and mutation",
        ),
        "innovate": (
            "creative_mutation",
            "Generates variation through dissonance and mutation",
        ),
        "create": (
            "creative_mutation",
            "Generates variation through dissonance and mutation",
        ),
    }

    return suggestions.get(
        goal_lower, ("basic_activation", "Default: basic activation sequence")
    )
