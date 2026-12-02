"""Builder patterns for common TNFR experiment workflows.

This module provides builder pattern implementations for standard TNFR
experiments. Builders offer more control than templates while still
simplifying common research patterns.

Seeded initialization is reproducible. Random phases can nevertheless make a
requested Coupling/Resonance step inadmissible under U3; such a run raises at
the live phase gate and may retain an already executed prefix. These helpers
do not promise that every sampled initial state can execute every full word.

Examples
--------
Run a small-world network study:

>>> from tnfr.sdk import TNFRExperimentBuilder
>>> results = TNFRExperimentBuilder.small_world_study(
...     nodes=50, rewiring_prob=0.099, steps=10
... )

Compare different network topologies:

>>> comparison = TNFRExperimentBuilder.compare_topologies(
...     node_count=40, steps=10
... )
>>> for topology, results in comparison.items():
...     print(f"{topology}: coherence={results.coherence:.3f}")
"""

from __future__ import annotations

from dataclasses import replace
from secrets import randbits

from ..constants.operational import NODAL_OPT_COUPLING_CANONICAL
from ..mathematics.unified_numerical import np

# SDK network-builder parameters (operational defaults for example/demo
# networks; not TNFR structural physics).
from ._defaults import (
    SDK_CONNECTIVITY_DEFAULT,
    SDK_COUPLING_STRENGTH_MODERATE,
    SDK_COUPLING_STRENGTH_WEAK,
    SDK_REWIRING_PROB_DEFAULT,
    SDK_VF_RANGE_LOW_MAX,
    SDK_VF_RANGE_LOW_MIN,
    SDK_VF_RANGE_MODERATE_MAX,
    SDK_VF_RANGE_MODERATE_MIN,
)
from ._topology import nonnegative_integer, probability
from .fluent import NetworkConfig, NetworkResults, TNFRNetwork

__all__ = ["TNFRExperimentBuilder"]


def _measure_arm(network: TNFRNetwork, sequence: str, repeat: int) -> NetworkResults:
    """Apply the word of one comparison arm and measure it.

    Live admission can refuse a word on a prepared arm: Coupling or Resonance,
    for example, at a node with no neighbour inside the U3 phase limit. That
    refusal is an outcome of the comparison, not a failure of the study, so
    the arm reports it in ``word_refusal`` and the other arms still run. Its
    measurements describe the state at the refusal: the stages completed
    before it remain applied. Any other error propagates.
    """
    from ..operators.preconditions import OperatorPreconditionError

    refusal: dict[str, object] | None = None
    try:
        network.apply_sequence(sequence, repeat=repeat)
    except OperatorPreconditionError as error:
        refusal = {
            "sequence": sequence,
            "repeat": repeat,
            "operator": error.operator,
            "reason": error.reason,
        }
    results = network.measure()
    return results if refusal is None else replace(results, word_refusal=refusal)


class TNFRExperimentBuilder:
    """Builder pattern for standard TNFR experiments.

    This class provides static methods that implement common experimental
    patterns in TNFR research. Each method configures and runs a complete
    experiment, returning structured results for analysis.

    Builders are more flexible than templates, allowing researchers to
    control specific parameters while handling boilerplate setup.
    """

    @staticmethod
    def small_world_study(
        nodes: int = 50,
        rewiring_prob: float = SDK_REWIRING_PROB_DEFAULT,  # 0.16 (operational default)
        steps: int = 10,
        random_seed: int | None = None,
    ) -> NetworkResults:
        """Study small-world network properties with TNFR dynamics.

        Creates a Watts-Strogatz small-world network and evolves it through
        TNFR operator sequences to study how small-world topology affects
        coherence and synchronization.

        Parameters
        ----------
        nodes : int, default=50
            Number of nodes in the network.
        rewiring_prob : float, default=0.1
            Rewiring probability for small-world construction.
        steps : int, default=10
            Number of activation steps to apply.
        random_seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        NetworkResults
            Complete results including coherence and sense indices.

        Examples
        --------
        >>> results = TNFRExperimentBuilder.small_world_study(
        ...     nodes=100, rewiring_prob=0.184
        ... )
        >>> print(f"Network coherence: {results.coherence:.3f}")
        """
        network = TNFRNetwork(
            "small_world_study", config=NetworkConfig(random_seed=random_seed)
        )

        return (
            network.add_nodes(nodes)
            .connect_nodes(rewiring_prob, "small_world")
            .apply_sequence("basic_activation", repeat=steps)
            .measure()
        )

    @staticmethod
    def synchronization_study(
        nodes: int = 30,
        coupling_strength: float = SDK_COUPLING_STRENGTH_MODERATE,  # moderate coupling
        steps: int = 20,
        random_seed: int | None = None,
    ) -> NetworkResults:
        """Study synchronization in densely coupled TNFR networks.

        Creates a network with similar structural frequencies (within TNFR
        bounds) and dense coupling, then applies synchronization sequences
        to study phase locking and coherence emergence.

        Parameters
        ----------
        nodes : int, default=30
            Number of nodes in the network.
        coupling_strength : float, default=0.5
            Connection probability (controls coupling density).
        steps : int, default=20
            Number of synchronization steps.
        random_seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        NetworkResults
            Results showing synchronization metrics.

        Examples
        --------
        >>> results = TNFRExperimentBuilder.synchronization_study(
        ...     nodes=50, coupling_strength=0.618
        ... )
        >>> avg_si = sum(results.sense_indices.values()) / len(results.sense_indices)
        >>> print(f"Synchronization (avg Si): {avg_si:.3f}")
        """
        network = TNFRNetwork(
            "sync_study", config=NetworkConfig(random_seed=random_seed)
        )

        # Similar frequencies promote synchronization (within bounds: 0.6-0.9)
        network.add_nodes(
            nodes, vf_range=(SDK_VF_RANGE_MODERATE_MIN, SDK_VF_RANGE_MODERATE_MAX)
        )  # Canonical moderate range
        network.connect_nodes(coupling_strength, "random")

        # Multi-phase synchronization protocol. Phase boundaries scale with
        # the requested step budget (activation : synchronization :
        # consolidation ~ 1 : 2 : 1) so no absolute step counts are baked in.
        activation_end = steps // 4
        synchronization_end = 3 * steps // 4
        for step in range(steps):
            if step < activation_end:
                # Initial activation
                network.apply_sequence("basic_activation")
            elif step < synchronization_end:
                # Synchronization phase
                network.apply_sequence("network_sync")
            else:
                # Consolidation
                network.apply_sequence("consolidation")

        return network.measure()

    @staticmethod
    def creativity_emergence(
        nodes: int = 20,
        mutation_intensity: float = 0.13937,  # controlled mutation
        steps: int = 15,
        random_seed: int | None = None,
    ) -> NetworkResults:
        """Study creative emergence through evidence-gated transformation.

        Models creative processes by starting with diverse frequencies
        and requesting controlled Mutation. A fresh builder run has no
        observed EPI rate, so it truthfully abstains into the canonical
        exploration word; the result exposes that decision in
        ``mutation_workflows``. ZHIR is never inferred from initialization.

        Parameters
        ----------
        nodes : int, default=20
            Number of nodes (ideas/concepts).
        mutation_intensity : float, default=gamma/(pi+1)
            ZHIR phase-transform magnitude (canonical ZHIR_theta_shift_factor)
            governing how strongly the mutation operator reorganizes phase.
        steps : int, default=15
            Number of creative mutation cycles.
        random_seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        NetworkResults
            Results showing creative coherence emergence.

        Examples
        --------
        >>> results = TNFRExperimentBuilder.creativity_emergence(nodes=25)
        >>> print(f"Creative coherence: {results.coherence:.3f}")
        """
        from ..operators.factor_contracts import validate_glyph_factor

        mutation_factor = validate_glyph_factor(
            "ZHIR_theta_shift_factor", mutation_intensity
        )
        network = TNFRNetwork(
            "creativity_study", config=NetworkConfig(random_seed=random_seed)
        )

        network.add_nodes(
            nodes, vf_range=(SDK_VF_RANGE_LOW_MIN, SDK_VF_RANGE_LOW_MAX)
        )  # High diversity (canonical low-vf range)
        network.connect_nodes(SDK_CONNECTIVITY_DEFAULT, "ring")
        # Controlled mutation: drive the ZHIR phase-transform magnitude from
        # the requested intensity (canonical ZHIR_theta_shift_factor config)
        # so the mutation operator actually honours mutation_intensity.
        factors = dict(network._graph.graph.get("GLYPH_FACTORS", {}))
        factors["ZHIR_theta_shift_factor"] = mutation_factor
        network._graph.graph["GLYPH_FACTORS"] = factors
        return network.apply_evidence_gated_mutation(repeat=steps).measure()

    @staticmethod
    def compare_topologies(
        node_count: int = 40,
        steps: int = 10,
        topologies: list[str] | None = None,
        random_seed: int | None = None,
    ) -> dict[str, NetworkResults]:
        """Compare TNFR dynamics across different network topologies.

        Creates multiple networks with identical node properties but
        different topological structures, then compares their evolution
        under the same operator sequences.

        Parameters
        ----------
        node_count : int, default=40
            Number of nodes in each network.
        steps : int, default=10
            Number of activation steps to apply.
        topologies : list[str], optional
            list of topologies to compare. If None, uses
            ["random", "ring", "small_world"].
        random_seed : int, optional
            Common preparation seed. When omitted, one seed is drawn and
            recorded as preparation_seed on each result graph.

        Returns
        -------
        dict[str, NetworkResults]
            Dictionary mapping topology names to their results.

        Examples
        --------
        >>> comparison = TNFRExperimentBuilder.compare_topologies(
        ...     node_count=50, steps=15
        ... )
        >>> for topo, res in comparison.items():
        ...     print(f"{topo}: C(t)={res.coherence:.3f}")
        """
        if topologies is None:
            topologies = ["random", "ring", "small_world"]

        results = {}

        preparation_seed = random_seed
        for topology in topologies:
            if preparation_seed is None:
                preparation_seed = randbits(32)
            network = TNFRNetwork(
                f"topology_study_{topology}",
                config=NetworkConfig(random_seed=preparation_seed),
            )

            network.add_nodes(node_count)
            network.connect_nodes(SDK_COUPLING_STRENGTH_WEAK, topology)
            results[topology] = _measure_arm(network, "basic_activation", steps)

        return results

    @staticmethod
    def phase_transition_study(
        nodes: int = 50,
        initial_coupling: float = NODAL_OPT_COUPLING_CANONICAL,  # ≈ 0.099
        final_coupling: float = 1 - 0.5,  # harmonic maximum canonical
        steps_per_level: int = 5,
        coupling_levels: int = 5,
        random_seed: int | None = None,
    ) -> dict[float, NetworkResults]:
        """Compare random graph supports at different edge probabilities.

        Each arm starts from the same nodal preparation. The legacy coupling
        keywords control the probability of an edge. Present edges have unit
        default weight.

        Parameters
        ----------
        nodes : int, default=50
            Number of nodes in the network.
        initial_coupling : float, default=0.1
            Starting edge probability.
        final_coupling : float, default=0.5
            Final edge probability.
        steps_per_level : int, default=5
            Number of evolution steps at each coupling level.
        coupling_levels : int, default=5
            Number of coupling levels to test.
        random_seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        dict[float, NetworkResults]
            Mapping from edge probability to network results.

        Examples
        --------
        >>> transition = TNFRExperimentBuilder.phase_transition_study(nodes=60)
        >>> for coupling, res in sorted(transition.items()):
        ...     print(f"Edge probability {coupling:.2f}: C(t)={res.coherence:.3f}")
        """

        initial_coupling = probability(initial_coupling)
        final_coupling = probability(final_coupling)
        coupling_levels = nonnegative_integer(coupling_levels, "coupling_levels")
        steps_per_level = nonnegative_integer(steps_per_level, "steps_per_level")
        edge_probabilities = np.linspace(
            initial_coupling, final_coupling, coupling_levels
        )
        results = {}

        preparation_seed = random_seed
        for edge_probability in map(float, edge_probabilities):
            if preparation_seed is None:
                preparation_seed = randbits(32)
            network = TNFRNetwork(
                f"phase_study_{edge_probability:.2f}",
                config=NetworkConfig(random_seed=preparation_seed),
            )

            network.add_nodes(nodes)
            network.connect_nodes(edge_probability, "random")
            network.graph.graph["edge_probability"] = edge_probability
            results[edge_probability] = _measure_arm(
                network, "network_sync", steps_per_level
            )

        return results

    @staticmethod
    def resilience_study(
        nodes: int = 40,
        initial_steps: int = 10,
        perturbation_steps: int = 5,
        recovery_steps: int = 10,
        random_seed: int | None = None,
    ) -> dict[str, NetworkResults]:
        """Study network resilience to perturbations.

        Establishes a stable network, applies dissonance perturbations,
        then measures recovery through stabilization sequences. Reveals
        network resilience properties.

        Parameters
        ----------
        nodes : int, default=40
            Number of nodes in the network.
        initial_steps : int, default=10
            Steps to establish initial stable state.
        perturbation_steps : int, default=5
            Steps of dissonance perturbation.
        recovery_steps : int, default=10
            Steps to observe recovery.
        random_seed : int, optional
            Random seed for reproducibility.

        Returns
        -------
        dict[str, NetworkResults]
            Results at 'initial', 'perturbed', and 'recovered' states.

        Examples
        --------
        >>> resilience = TNFRExperimentBuilder.resilience_study(nodes=50)
        >>> initial_c = resilience['initial'].coherence
        >>> recovered_c = resilience['recovered'].coherence
        >>> print(f"Recovery: {recovered_c / initial_c:.1%}")
        """
        network = TNFRNetwork(
            "resilience_study", config=NetworkConfig(random_seed=random_seed)
        )

        results = {}

        # Phase 1: Establish stable network
        network.add_nodes(nodes)
        network.connect_nodes(
            SDK_COUPLING_STRENGTH_WEAK, "small_world"
        )  # Canonical weak coupling
        network.apply_sequence("stabilization", repeat=initial_steps)
        results["initial"] = network.measure()

        # Phase 2: request Mutation; without observed rate evidence, the
        # high-level protocol records abstention and applies exploration.
        network.apply_evidence_gated_mutation(repeat=perturbation_steps)
        results["perturbed"] = network.measure()

        # Phase 3: Recovery
        network.apply_sequence("stabilization", repeat=recovery_steps)
        results["recovered"] = network.measure()

        return results
