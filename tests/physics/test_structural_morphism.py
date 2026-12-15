r"""Tests for structural morphisms — nodal-flow transports between networks.

Every TNFR morphism is an intertwiner ``M L_src = L_tgt M``, which is exactly the
condition that ``M`` carries the nodal-equation flow ``dEPI/dt = -L EPI`` from the
source network to the target one. Six kinds emerge from the nodal equation; the
folding endomorphism does not.
"""

from __future__ import annotations

from dataclasses import asdict, replace

import networkx as nx
import numpy as np
import pytest

from tnfr.physics import structural_morphism as sm
from tnfr.physics.directed_diffusion import directed_rw_laplacian
from tnfr.physics.structural_morphism import (
    StructuralMorphismCertificate,
    StructuralMorphismKind,
    audit_structural_morphisms,
    certify_epi_coarse_graining,
    certify_morphism,
    classify_morphism,
    finite_time_intertwining_bound,
    intertwining_residual,
    is_idempotent,
    is_partition_average,
    is_permutation_matrix,
    nodal_flow_preservation_residual,
)
from tnfr.physics.symmetry_sectors import permutation_matrix, reynolds_projector


def _lap(g):
    return directed_rw_laplacian(nx.to_numpy_array(g))


def _antipodal_quotient():
    """C6 -> C3: fiber-average projection, lift and both generators."""
    lift = np.tile(np.eye(3), (2, 1))  # node i joins class i mod 3
    return lift.T / 2.0, lift, _lap(nx.cycle_graph(6)), _lap(nx.cycle_graph(3))


# --------------------------------------------------------------------------- #
# The emergence theorem: intertwining <=> nodal-flow preservation
# --------------------------------------------------------------------------- #
def test_intertwiner_preserves_nodal_flow():
    # the antipodal quotient of a cycle is an exact intertwiner
    r, _, l_hi, l_lo = _antipodal_quotient()
    assert intertwining_residual(r, l_hi, l_lo) < 1e-9
    assert nodal_flow_preservation_residual(r, l_hi, l_lo) < 1e-9


def test_quotient_matches_the_reversible_partition_geometry():
    # independent owner: the module's own partition quotient of pure EPI flow
    ring = nx.cycle_graph(6)
    for node in ring:
        ring.nodes[node].update(EPI=float(node), nu_f=1.0)
    certificate = certify_epi_coarse_graining(ring, [(0, 3), (1, 4), (2, 5)])
    r, lift, l_hi, l_lo = _antipodal_quotient()
    assert np.array_equal(certificate.projection, r)
    assert np.array_equal(certificate.lift, lift)
    assert np.allclose(certificate.micro_generator, l_hi, rtol=0.0, atol=1e-15)
    assert np.allclose(certificate.macro_generator, l_lo, rtol=0.0, atol=1e-15)
    assert certificate.nodal_closure_within_tolerance


def test_non_intertwiner_does_not_preserve_nodal_flow():
    # the folding power map x -> x^2 mod 7 fails both, in lockstep
    p = 7
    fold = np.zeros((p, p))
    for x in range(p):
        fold[(x * x) % p, x] = 1.0
    lap = _lap(nx.cycle_graph(7))
    assert intertwining_residual(fold, lap, lap) > 1e-3
    assert nodal_flow_preservation_residual(fold, lap, lap) > 1e-3


def test_flow_residual_tracks_intertwining_defect():
    # a small non-commuting perturbation lifts both residuals together
    lap = _lap(nx.cycle_graph(5))
    perturb = np.eye(5)
    perturb[0, 1] = 0.4  # breaks commutation with L
    assert intertwining_residual(perturb, lap, lap) > 1e-6
    assert nodal_flow_preservation_residual(perturb, lap, lap) > 1e-6


def test_finite_time_duhamel_bound_handles_exact_and_perturbed_transport():
    lap = _lap(nx.cycle_graph(5))
    state = np.array([1.0, -1.0, 0.5, -0.5, 0.25])
    exact, exact_bound = finite_time_intertwining_bound(
        np.eye(5), lap, lap, state, structural_time=0.7
    )
    assert exact < 1e-12
    assert exact_bound < 1e-12

    perturb = np.eye(5)
    perturb[0, 1] = 0.4
    defect, bound = finite_time_intertwining_bound(
        perturb, lap, lap, state, structural_time=0.7
    )
    assert defect > 0.0
    assert defect <= bound + 1e-12


# --------------------------------------------------------------------------- #
# Classification of each canonical kind
# --------------------------------------------------------------------------- #
def test_automorphism_vs_relabeling_split_on_generator():
    lc = _lap(nx.cycle_graph(6))
    rot = permutation_matrix({i: (i + 1) % 6 for i in range(6)}, list(range(6)))
    assert classify_morphism(rot, lc, lc) is StructuralMorphismKind.AUTOMORPHISM
    lp = _lap(nx.path_graph(4))
    q = permutation_matrix({0: 2, 1: 0, 2: 3, 3: 1}, list(range(4)))
    assert classify_morphism(q, lp, q @ lp @ q.T) is StructuralMorphismKind.RELABELING


def test_noncommuting_permutation_is_not_an_automorphism():
    lap = _lap(nx.path_graph(3))
    swaps_centre_and_endpoint = permutation_matrix({0: 1, 1: 0, 2: 2}, list(range(3)))

    certificate = certify_morphism(swaps_centre_and_endpoint, lap, lap)

    assert certificate.kind is StructuralMorphismKind.RELABELING
    assert not certificate.intertwines_within_tolerance


def test_full_rank_intertwiner_classification_is_scale_invariant():
    lap = _lap(nx.path_graph(2))

    certificates = [
        certify_morphism(scale * np.eye(2), lap, lap) for scale in (1e-20, 1e20)
    ]

    assert all(
        certificate.kind is StructuralMorphismKind.INTERTWINER
        for certificate in certificates
    )
    assert all(certificate.rank == 2 for certificate in certificates)
    assert all(certificate.is_bijection for certificate in certificates)
    assert all(certificate.intertwines_within_tolerance for certificate in certificates)
    assert all(
        classify_morphism(scale * np.eye(2), lap, lap)
        is StructuralMorphismKind.INTERTWINER
        for scale in (1e-20, 1e20)
    )


def test_quotient_maps_are_coarse_graining_and_lift():
    r, lift, l_hi, l_lo = _antipodal_quotient()
    assert classify_morphism(r, l_hi, l_lo) is StructuralMorphismKind.COARSE_GRAINING
    assert classify_morphism(lift, l_lo, l_hi) is StructuralMorphismKind.LIFT


def test_reynolds_projector_is_projection_not_endomorphism():
    # regression: the idempotent sector projector Q_Gamma emerges (intertwines)
    # and must NOT be swallowed by ENDOMORPHISM
    star = nx.star_graph(4)
    lap = _lap(star)
    q = reynolds_projector(star, nodes=list(range(5)))
    assert is_idempotent(q)
    assert intertwining_residual(q, lap, lap) < 1e-9
    assert classify_morphism(q, lap, lap) is StructuralMorphismKind.PROJECTION


def test_folding_power_map_is_endomorphism():
    p = 7
    fold = np.zeros((p, p))
    for x in range(p):
        fold[(x * x) % p, x] = 1.0
    lap = _lap(nx.cycle_graph(7))
    assert classify_morphism(fold, lap, lap) is StructuralMorphismKind.ENDOMORPHISM


def test_nonpermutation_conjugation_is_intertwiner():
    ls = _lap(nx.cycle_graph(4))
    shear = np.array(
        [[1, 0.3, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.2], [0, 0, 0, 1]], dtype=float
    )
    lt = shear @ ls @ np.linalg.inv(shear)
    assert classify_morphism(shear, ls, lt) is StructuralMorphismKind.INTERTWINER


# --------------------------------------------------------------------------- #
# Predicates
# --------------------------------------------------------------------------- #
def test_predicates():
    perm = permutation_matrix({0: 1, 1: 0}, [0, 1])
    assert is_permutation_matrix(perm)
    assert not is_permutation_matrix(np.array([[0.5, 0.5], [0.5, 0.5]]))
    r, _, _, _ = _antipodal_quotient()
    assert is_partition_average(r)  # fiber quotient
    assert not is_partition_average(np.eye(3))  # not dimension-dropping
    assert is_idempotent(np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert not is_idempotent(np.array([[0.0, 1.0], [1.0, 0.0]]))


@pytest.mark.parametrize("boolean", [True, False, np.bool_(True), np.bool_(False)])
def test_public_morphism_numeric_controls_reject_booleans(boolean):
    identity = np.eye(2)
    state = np.array([1.0, -1.0])
    calls = (
        lambda: is_permutation_matrix(identity, tol=boolean),
        lambda: is_partition_average(identity[:1], tol=boolean),
        lambda: is_idempotent(identity, tol=boolean),
        lambda: finite_time_intertwining_bound(
            identity, identity, identity, state, structural_time=boolean
        ),
        lambda: nodal_flow_preservation_residual(
            identity, identity, identity, s_max=boolean
        ),
        lambda: nodal_flow_preservation_residual(
            identity, identity, identity, samples=boolean
        ),
        lambda: classify_morphism(identity, identity, identity, tol=boolean),
        lambda: certify_morphism(identity, identity, identity, tol=boolean),
    )

    for call in calls:
        with pytest.raises(ValueError, match="not boolean"):
            call()


# --------------------------------------------------------------------------- #
# Certificate + audit
# --------------------------------------------------------------------------- #
def test_certificate_marks_morphism_not_operator():
    lc = _lap(nx.cycle_graph(6))
    rot = permutation_matrix({i: (i + 1) % 6 for i in range(6)}, list(range(6)))
    cert = certify_morphism(rot, lc, lc)
    assert cert.is_operator is False  # not one of the 13 operators
    assert cert.emerges_from_nodal_equation  # but it is a nodal-flow transport
    assert cert.is_intertwiner


def test_morphism_certificate_preserves_stored_dataclass_api():
    certificate = StructuralMorphismCertificate(
        kind=StructuralMorphismKind.AUTOMORPHISM,
        domain_dim=2,
        codomain_dim=2,
        rank=2,
        is_injective=True,
        is_surjective=True,
        is_bijection=True,
        intertwining_residual=0.0,
        is_intertwiner=True,
        nodal_flow_residual=0.0,
        emerges_from_nodal_equation=True,
        is_operator=False,
        tolerance=1e-9,
        claim_status="measured",
    )

    payload = asdict(certificate)
    assert payload["is_intertwiner"] is True
    assert payload["emerges_from_nodal_equation"] is True
    assert "intertwines_within_tolerance" not in payload
    assert "nodal_flow_transport_within_tolerance" not in payload
    assert certificate.intertwines_within_tolerance is True
    assert certificate.nodal_flow_transport_within_tolerance is True

    replaced = replace(
        certificate,
        is_intertwiner=False,
        emerges_from_nodal_equation=False,
    )
    assert replaced.intertwines_within_tolerance is False
    assert replaced.nodal_flow_transport_within_tolerance is False


def test_constant_probe_cannot_certify_nonintertwining_map():
    """A consensus probe can hide a generator-level transport defect."""
    source = np.array([[1.0, -1.0], [-1.0, 1.0]])
    target = 0.5 * source
    cert = certify_morphism(np.eye(2), source, target, flow_probe=np.ones(2))
    assert cert.nodal_flow_residual < 1e-9
    assert cert.intertwining_residual > 1e-3
    assert not cert.is_intertwiner
    assert not cert.emerges_from_nodal_equation


def test_one_sampled_trajectory_can_hide_a_nonintertwining_direction():
    probe = np.array([1.0, -2.0, 3.0])
    orthogonal_projector = np.eye(3) - np.outer(probe, probe) / (probe @ probe)

    sampled = nodal_flow_preservation_residual(
        np.eye(3), np.zeros((3, 3)), orthogonal_projector, probe
    )
    global_defect = intertwining_residual(
        np.eye(3), np.zeros((3, 3)), orthogonal_projector
    )

    assert sampled < 1e-12
    assert global_defect == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"s_max": 0.0}, "s_max"),
        ({"s_max": float("inf")}, "s_max"),
        ({"samples": 1}, "samples"),
        ({"samples": 2.5}, "samples"),
    ],
)
def test_sampled_flow_residual_rejects_vacuous_sampling(kwargs, message):
    with pytest.raises(ValueError, match=message):
        nodal_flow_preservation_residual(np.eye(2), np.eye(2), np.eye(2), **kwargs)


@pytest.mark.parametrize(
    "morphism,source,target",
    [
        (np.eye(2), np.eye(3), np.eye(2)),
        (np.eye(2), np.array([[1.0, np.nan], [0.0, 1.0]]), np.eye(2)),
        (np.eye(2, dtype=complex) * (1.0 + 1.0j), np.eye(2), np.eye(2)),
    ],
)
def test_morphism_certificate_rejects_incompatible_or_nonfinite_systems(
    morphism, source, target
):
    with pytest.raises(ValueError):
        certify_morphism(morphism, source, target)


def test_audit_six_emerge_one_boundary():
    results = audit_structural_morphisms()
    assert len(results) == 7
    emerging = [c for _, c in results if c.emerges_from_nodal_equation]
    boundary = [c for _, c in results if not c.emerges_from_nodal_equation]
    assert len(emerging) == 6  # the intertwiners
    assert len(boundary) == 1  # the folding endomorphism
    assert boundary[0].kind is StructuralMorphismKind.ENDOMORPHISM
    assert all(not c.is_operator for _, c in results)


def test_kinds_are_relabel_invariant():
    # consistently relabelling source and target leaves the kind unchanged
    lc = _lap(nx.cycle_graph(6))
    rot = permutation_matrix({i: (i + 1) % 6 for i in range(6)}, list(range(6)))
    sigma = permutation_matrix({i: (i + 2) % 6 for i in range(6)}, list(range(6)))
    relabelled = sigma @ rot @ sigma.T
    lc2 = sigma @ lc @ sigma.T
    assert classify_morphism(relabelled, lc2, lc2) is classify_morphism(rot, lc, lc)


def test_module_exports_complete():
    expected = {
        "StructuralMorphismKind",
        "is_permutation_matrix",
        "is_partition_average",
        "is_idempotent",
        "intertwining_residual",
        "finite_time_intertwining_bound",
        "nodal_flow_preservation_residual",
        "classify_morphism",
        "StructuralMorphismCertificate",
        "certify_morphism",
        "audit_structural_morphisms",
    }
    assert expected <= set(sm.__all__)
