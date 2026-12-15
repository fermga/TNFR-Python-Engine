"""Read both ordinary singleton UM proposals on a detached A-C-B path."""

from dataclasses import asdict

from tests.operators.test_emission_triple_mutation import A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI, ALIAS_THETA
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import Coupling, _validated_execution_window
from tnfr.operators._argument_validation import require_list_sink
from tnfr.operators._coupling_stage_kernel import _link_weight, propose_coupling_stage
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.grammar_application import enforce_canonical_grammar
from tnfr.operators.grammar_debt import require_grammar_state
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.rng import resolve_graph_seed, validate_graph_seed
from tnfr.utils import angle_diff
from tnfr.utils.cache import ensure_node_offset_map


def observe_candidate_pair(detached_graph):
    """Refresh Si once, then evaluate the two singleton stages independently."""
    graph = detached_graph
    assert graph.graph["GRAMMAR_CANON"]["enabled"] is True
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    assert graph.graph["VALIDATE_OPERATOR_PRECONDITIONS"] is True
    compute_Si(graph, inplace=True, n_jobs=1)
    senses = {n: get_attr(graph.nodes[n], ALIAS_SI, strict=True) for n in graph}
    phases = {n: get_attr(graph.nodes[n], ALIAS_THETA, strict=True) for n in graph}
    operator = Coupling()
    factors = resolve_runtime_operator_factors(
        graph.graph.get("GLYPH_FACTORS"), operator.glyph, graph.graph
    )
    require_list_sink(
        graph.graph, "recognized_coherence_patterns", operator=operator.name
    )
    validate_graph_seed(graph)
    seed = resolve_graph_seed(graph)
    offsets = dict(ensure_node_offset_map(graph))
    window = _validated_execution_window(graph, None)

    directions = {}
    for source, target in ((A, B), (B, A)):
        require_grammar_state(graph.nodes[source])
        rejection = None
        try:
            operator._validate_requested_hard_invariants(graph, source)
            operator._validate_application_preconditions(
                graph, source, window=window, validate_preconditions=True
            )
        except OperatorPreconditionError as exc:
            rejection = str(exc)
        grammar = []
        try:
            enforce_canonical_grammar(
                graph, source, operator.glyph, _decision_trace=grammar
            )
        except StructuralGrammarError:
            assert len(grammar) == 1 and grammar[0].outcome == "rejected"
        (decision,) = grammar
        stage = propose_coupling_stage(
            graph, (source,), factors, resolved_seed=seed, node_offsets=offsets
        )
        (proposal,) = stage.target_proposals
        (candidate,) = proposal.link_candidates
        assert (candidate.source, candidate.target) == (source, target)
        assert proposal.compatible_neighbors == (C,)
        proposed_phases = phases.copy()
        for update in stage.node_updates:
            if update.theta_after is not None:
                proposed_phases[update.node] = update.theta_after
        # An excluded edge has no stored weight. Score its actual candidate
        # with the same kernel and merged phases that determine admission.
        score = _link_weight(candidate, proposed_phases)
        separation = abs(angle_diff(proposed_phases[source], proposed_phases[target]))
        edge_proposed = bool(stage.edges)
        if edge_proposed:
            (edge,) = stage.edges
            assert {edge.left, edge.right} == {source, target} and edge.weight == score
        assert edge_proposed == (
            separation <= proposal.effective_phase_limit
            and score >= proposal.compatibility_threshold
        )
        grammar_allowed = decision.allowed and decision.selected == "UM"
        directions[source] = dict(
            source=source,
            target=target,
            source_form=candidate.epi_source,
            target_form=candidate.epi_target,
            score=score,
            threshold=proposal.compatibility_threshold,
            proposed_phases=proposed_phases,
            separation=separation,
            phase_limit=proposal.effective_phase_limit,
            grammar=asdict(decision),
            grammar_allowed=grammar_allowed,
            precondition_rejection=rejection,
            preconditions_allowed=rejection is None,
            edge_proposed=edge_proposed,
            admitted=grammar_allowed and rejection is None and edge_proposed,
        )
    return dict(senses=senses, directions=directions)
