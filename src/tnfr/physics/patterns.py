"""Supplied phase and pressure profiles for static diagnostic examples.

These constructors assign node phase, pressure and coherence attributes.
Phases are wrapped to [0, 2*pi); static coherence uses the shared kernel
with dEPI=0. They do not evolve a complete law, acquire an organized source,
certify winding or stability, or establish propagation and confinement.

Historical particle-named functions remain importable for compatibility.
Their names and prescribed geometry do not identify physical particles or
same-law emergent families. Use winding_certificates for an admitted cycle
observation and the physical-emergence atlas for identification obligations.
"""

from __future__ import annotations

import math

import networkx as nx

from ..constants.canonical import DELTA_PHI_MAX
from ..mathematics.unified_numerical import np
from ..metrics.common import structural_coherence

_TWO_PI = 2.0 * math.pi


def _wrap_2pi(x: float) -> float:
    # map real to [0, 2π)
    y = x % _TWO_PI
    if y < 0.0:
        y += _TWO_PI
    return float(y)


def _set_baseline(G: nx.Graph, base_dnfr: float = 0.05) -> None:
    for n in G.nodes():
        G.nodes[n]["theta"] = 0.0
        G.nodes[n]["phase"] = 0.0
        G.nodes[n]["delta_nfr"] = float(base_dnfr)
        G.nodes[n]["dnfr"] = float(base_dnfr)
        G.nodes[n]["coherence"] = float(structural_coherence(base_dnfr))


def reset_baseline(G: nx.Graph, base_dnfr: float = 0.05) -> nx.Graph:
    """Set phase to zero and pressure/coherence to the supplied baseline.

    Other node attributes are retained. Return the graph for chaining.
    """
    _set_baseline(G, base_dnfr=base_dnfr)
    return G


def apply_plane_wave(G: nx.Graph, kx: float = 0.25, ky: float = 0.0) -> None:
    """Assign a linear phase ramp on supplied grid coordinates.

    This is a static phase profile, not a propagating wave or photon state.
    Non-grid labels use the existing index-based fallback.
    """
    for n in G.nodes():
        if isinstance(n, tuple) and len(n) == 2:
            i, j = n
        else:
            # fallback: use index order if not grid-like
            i = j = int(n) if isinstance(n, (int, np.integer)) else 0
        phi = _wrap_2pi(kx * i + ky * j)
        G.nodes[n]["theta"] = float(phi)
        G.nodes[n]["phase"] = float(phi)


def apply_vortex(
    G: nx.Graph,
    center: tuple[int, int] | None = None,
    dnfr_core: float = 0.2,
    decay: float = 4.0,
) -> tuple[int, int]:
    """Assign an atan2 phase profile and a decaying pressure bump.

    Return the selected center. Winding depends on an explicitly admitted
    oriented cycle and its phase branches; this initializer certifies neither
    an integer winding nor a physical electron.
    """
    # infer center for grid graphs
    if center is None:
        try:
            xs = [n[0] for n in G.nodes()]
            ys = [n[1] for n in G.nodes()]
            cx = int(np.median(xs))
            cy = int(np.median(ys))
            center = (cx, cy)
        except Exception:
            center = (0, 0)
    cx, cy = center
    for n in G.nodes():
        if isinstance(n, tuple) and len(n) == 2:
            i, j = n
        else:
            i = j = int(n) if isinstance(n, (int, np.integer)) else 0
        ang = math.atan2((j - cy), (i - cx))  # (-π, π]
        phi = _wrap_2pi(ang)
        r = math.hypot(i - cx, j - cy)
        dnfr = dnfr_core * math.exp(-r / max(1e-9, decay)) + 0.05
        G.nodes[n]["theta"] = float(phi)
        G.nodes[n]["phase"] = float(phi)
        G.nodes[n]["delta_nfr"] = float(dnfr)
        G.nodes[n]["dnfr"] = float(dnfr)
        G.nodes[n]["coherence"] = float(structural_coherence(dnfr))
    return (cx, cy)


def apply_helical_packet(
    G: nx.Graph,
    center: tuple[int, int] | None = None,
    kx: float = 0.2,
    ky: float = 0.0,
    twist: float = 0.3,
    sigma: float = 8.0,
) -> tuple[int, int]:
    """Assign a phase ramp with a localized angular offset and pressure bump.

    The Gaussian envelope is supplied spatial data. No packet motion, mass,
    gauge-field dynamics or sustained confinement is established.
    """
    if center is None:
        try:
            xs = [n[0] for n in G.nodes()]
            ys = [n[1] for n in G.nodes()]
            cx = int(np.median(xs))
            cy = int(np.median(ys))
            center = (cx, cy)
        except Exception:
            center = (0, 0)
    cx, cy = center
    for n in G.nodes():
        if isinstance(n, tuple) and len(n) == 2:
            i, j = n
        else:
            i = j = int(n) if isinstance(n, (int, np.integer)) else 0
        ang = math.atan2((j - cy), (i - cx))
        r2 = (i - cx) ** 2 + (j - cy) ** 2
        env = math.exp(-r2 / (2.0 * sigma * sigma))
        base = kx * i + ky * j
        phi = _wrap_2pi(base + twist * ang * env)
        dnfr = 0.1 * env + 0.05
        G.nodes[n]["theta"] = float(phi)
        G.nodes[n]["phase"] = float(phi)
        G.nodes[n]["delta_nfr"] = float(dnfr)
        G.nodes[n]["dnfr"] = float(dnfr)
        G.nodes[n]["coherence"] = float(structural_coherence(dnfr))
    return (cx, cy)


def apply_global_curvature(G: nx.Graph, a: float = 1e-3) -> None:
    """Assign a quadratic phase profile on the supplied coordinates.

    The coefficient sets the profile; it does not certify a curvature or
    coherence-length bound, or identify a gravitational excitation.
    """
    for n in G.nodes():
        if isinstance(n, tuple) and len(n) == 2:
            i, j = n
        else:
            i = j = int(n) if isinstance(n, (int, np.integer)) else 0
        phi = _wrap_2pi(a * (i * i + j * j))
        G.nodes[n]["theta"] = float(phi)
        G.nodes[n]["phase"] = float(phi)


def apply_scalar_bump(
    G: nx.Graph,
    center: tuple[int, int] | None = None,
    amp: float = 0.25,
    sigma: float = 6.0,
) -> tuple[int, int]:
    """Assign a Gaussian pressure bump and a small proportional phase offset.

    The supplied profile is not a Higgs field or a derived mass mechanism.
    """
    if center is None:
        try:
            xs = [n[0] for n in G.nodes()]
            ys = [n[1] for n in G.nodes()]
            cx = int(np.median(xs))
            cy = int(np.median(ys))
            center = (cx, cy)
        except Exception:
            center = (0, 0)
    cx, cy = center
    for n in G.nodes():
        if isinstance(n, tuple) and len(n) == 2:
            i, j = n
        else:
            i = j = int(n) if isinstance(n, (int, np.integer)) else 0
        r2 = (i - cx) ** 2 + (j - cy) ** 2
        bump = amp * math.exp(-r2 / (2.0 * sigma * sigma))
        # phase stays near-constant; we add a tiny offset to avoid degeneracy
        phi = _wrap_2pi(0.01 * bump)
        dnfr = 0.05 + abs(bump)
        G.nodes[n]["theta"] = float(phi)
        G.nodes[n]["phase"] = float(phi)
        G.nodes[n]["delta_nfr"] = float(dnfr)
        G.nodes[n]["dnfr"] = float(dnfr)
        G.nodes[n]["coherence"] = float(structural_coherence(dnfr))
    return (cx, cy)


def apply_quark_triplet_cluster(
    G: nx.Graph,
    centers: list[tuple[int, int]] | None = None,
    dnfr_core: float = 0.18,
    decay: float = 3.5,
) -> list[tuple[int, int]]:
    """Apply the legacy sequential vortex initializer at the supplied centers.

    Each call to apply_vortex overwrites the whole graph's phase, pressure
    and coherence attributes. For nonempty centers, the last call supplies
    the final profile; the function does not superpose three vortices.
    The returned centers record the requests, not a stable three-body state.
    """
    if centers is None:
        # pick an equilateral-ish triangle around center
        try:
            xs = [n[0] for n in G.nodes()]
            ys = [n[1] for n in G.nodes()]
            cx = int(np.median(xs))
            cy = int(np.median(ys))
        except Exception:
            cx, cy = 0, 0
        d = 6
        centers = [(cx - d, cy), (cx + d, cy), (cx, cy + d)]
    for c in centers:
        apply_vortex(G, center=c, dnfr_core=dnfr_core, decay=decay)
    return centers


def apply_neutrino_like(G: nx.Graph, eps: float = 0.03) -> None:
    """Assign the legacy small linear phase ramp on supplied coordinates.

    No weak interaction, particle identity or diagnostic bound is inferred.
    """
    for n in G.nodes():
        if isinstance(n, tuple) and len(n) == 2:
            i, j = n
        else:
            i = j = int(n) if isinstance(n, (int, np.integer)) else 0
        phi = _wrap_2pi(eps * (i + j))
        G.nodes[n]["theta"] = float(phi)
        G.nodes[n]["phase"] = float(phi)


def apply_color_domain_lattice(
    G: nx.Graph,
    period: int = 6,
    dphi: float = DELTA_PHI_MAX,
    wall_dnfr: float = 0.15,
) -> None:
    """Assign checkerboard phase offsets and elevated pressure at cell walls.

    These are prescribed domains. The historical color label establishes
    neither gauge color nor a gluon interaction.
    """
    for n in G.nodes():
        if isinstance(n, tuple) and len(n) == 2:
            i, j = n
        else:
            i = j = int(n) if isinstance(n, (int, np.integer)) else 0
        block_i = (i // max(1, period)) % 2
        block_j = (j // max(1, period)) % 2
        offset = (block_i ^ block_j) * dphi
        phi = _wrap_2pi(offset)
        # domain walls approx when crossing boundaries of blocks
        on_boundary = (i % period == 0) or (j % period == 0)
        dnfr = 0.05 + (wall_dnfr if on_boundary else 0.0)
        G.nodes[n]["theta"] = float(phi)
        G.nodes[n]["phase"] = float(phi)
        G.nodes[n]["delta_nfr"] = float(dnfr)
        G.nodes[n]["dnfr"] = float(dnfr)
        G.nodes[n]["coherence"] = float(structural_coherence(dnfr))


__all__ = [
    "reset_baseline",
    "apply_plane_wave",
    "apply_vortex",
    "apply_helical_packet",
    "apply_global_curvature",
    "apply_scalar_bump",
    "apply_quark_triplet_cluster",
    "apply_neutrino_like",
    "apply_color_domain_lattice",
]

# --- Element-like radial pattern (centralization) ---------------------------


def build_element_radial_pattern(Z: int, *, seed: int = 42) -> nx.Graph:
    """Build a supplied radial graph with seeded phase and pressure attributes.

    The legacy parameter Z controls heuristic ring sizes; it is not an
    inferred atomic number. The stored nucleus/shell role labels describe
    construction only, without a chemical, electronic or physical law.

    One central node connects to an inner cycle. For Z >= 3, a second cycle
    and selected spokes are added. Values below one use Z=1. Seeded phase
    lies in [0, 2*pi), and pressure lies in [0.2, 0.8). No dynamics, source
    acquisition, stability or element classification is evaluated.
    """
    if Z < 1:
        Z = 1

    G: nx.Graph[int] = nx.Graph()
    nucleus = 0
    G.add_node(nucleus, role="nucleus")

    # Size inner shell proportional to Z (bounded below)
    n1 = max(8, 10 + 2 * Z)
    shell1 = list(range(1, 1 + n1))
    G.add_nodes_from(shell1)
    # inner cycle
    for i in range(n1):
        a = shell1[i]
        b = shell1[(i + 1) % n1]
        G.add_edge(a, b)
    # nucleus spokes
    for r in shell1:
        G.add_edge(nucleus, r)

    shell2: list[int] = []
    if Z >= 3:
        # add a second shell with mild growth
        n2 = max(10, 12 + 2 * (Z - 2))
        shell2 = list(range(1 + n1, 1 + n1 + n2))
        G.add_nodes_from(shell2)
        # outer cycle
        for i in range(n2):
            a = shell2[i]
            b = shell2[(i + 1) % n2]
            G.add_edge(a, b)
        # spokes inner↔outer every s nodes
        s = max(2, n1 // 6)
        for i in range(0, n1, s):
            inner = shell1[i]
            outer = shell2[(i * n2) // n1]
            G.add_edge(inner, outer)

    # Seeded attributes
    import random as _random

    rng = _random.Random(seed)
    for i in G.nodes():
        G.nodes[i]["phase"] = float(2.0 * math.pi * rng.random())
        G.nodes[i]["delta_nfr"] = float(0.2 + 0.6 * rng.random())
    for r in shell1:
        G.nodes[r]["role"] = "shell1"
    for r in shell2:
        G.nodes[r]["role"] = "shell2"

    return G


__all__.append("build_element_radial_pattern")
