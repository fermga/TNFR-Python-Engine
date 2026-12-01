"""Reconstruct the *inputs* to detached singleton UM from the retained batch cut."""

import json
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import networkx as nx

import tnfr
from tests.operators.test_acquired_triangle_evidence import CUTS, EVIDENCE, PINNED, ROOT
from tests.operators.test_acquired_triangle_robustness import _coordinates, _support
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.alias import set_attr
from tnfr.constants.aliases import (
    ALIAS_DNFR,
    ALIAS_EPI,
    ALIAS_SI,
    ALIAS_THETA,
    ALIAS_VF,
)
from tnfr.operators.grammar_debt import (
    OPERATOR_STEP_KEY,
    PRIOR_COHERENCE_KEY,
    U2_DEBT_KEY,
)
from tnfr.research.frozen_source import working_source_drift
from tnfr.utils.cache import GRAPH_RUNTIME_CACHE_KEYS


def _authenticated_evidence():
    frozen = {}
    for name, digest in PINNED.items():
        data = (EVIDENCE / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Historical triangle evidence digest mismatch: {name}")
        frozen[name] = data
    return frozen


def load_triangle_records():
    """Fail closed on missing or altered evidence or an incomplete acquisition.

    The records are authenticated by their own digests. They do not require the
    working tree to equal the archived source; ``triangle_source_drift`` reports
    that association and each continuation owns its behavioral controls.
    """
    frozen = _authenticated_evidence()
    with ZipFile(BytesIO(frozen["source.zip"])) as archive:
        if archive.read("protocol.json") != frozen["protocol.json"]:
            raise ValueError("The archived and external triangle protocols differ")
    if Path(tnfr.__file__).resolve() != ROOT / "src/tnfr/__init__.py":
        raise ValueError("The imported TNFR engine is outside the selected checkout")
    (case,) = ElementTree.fromstring(frozen["result.xml"]).findall(".//testcase")
    if case.get("name") != "test_acquired_triangle_single_edge_losses" or any(
        case.find(tag) is not None for tag in ("failure", "error", "skipped")
    ):
        raise ValueError("The acquired-triangle record is incomplete")
    items = case.findall("./properties/property")
    records = {p.attrib["name"]: json.loads(p.attrib["value"]) for p in items}
    if len(items) != len(records) or records.keys() != {
        "preparation",
        "comparison",
        *CUTS,
    }:
        raise ValueError("Missing or repeated triangle record")
    return records


def triangle_source_drift():
    """Name archived engine and test sources the working tree no longer matches.

    The comparison is modulo CRLF/LF only, so it gives the same answer on every
    checkout. Reformatting or editing a source is drift. Drift leaves the
    retained records valid; it means the current engine must reproduce the
    archived singleton stages before a continuation relies on it.
    """
    frozen = _authenticated_evidence()
    with ZipFile(BytesIO(frozen["source.zip"])) as archive:
        manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))["files"]
        members = {
            name: archive.read(name)
            for name in manifest
            if name.startswith(("src/tnfr/", "tests/"))
            and name.endswith((".py", ".pyi"))
        }
    return working_source_drift(ROOT, members)


def reconstruct_endpoint(arm):
    """Materialize a fresh proposal-sufficient state before the law's Si refresh.

    The pure historical factory supplies static configuration and default aliases.
    The cut supplies all dynamic UM coordinates and bookkeeping. This is scoped
    to the frozen RA/IL batch at fixed time, with no physical sample on entry.
    """
    cuts = arm["native_cuts"]
    dispatch_order = [(c["cut"], c["node"]) for c in cuts]
    if dispatch_order != [
        (side, n) for n in NODES for side in ("dispatch", "post_dispatch")
    ]:
        raise ValueError("Incomplete ordered native cut")
    cut = cuts[-1]
    state, support = cut["state"], cut["support"]
    if support != arm["entry_support"] or support["nodes"] != list(NODES):
        raise ValueError("Unexpected post-native support")
    entry = arm["entry"]
    decisions = arm["decisions"]
    if (
        [d["node"] for d in decisions] != list(NODES)
        or any(
            d["status"] != "applied"
            or d["applied_glyph"] not in ("RA", "IL")
            or d["physical_history_invalidated"] is not False
            for d in decisions
        )
        or any(c["state"]["clock"] != entry["nodal"]["clock"] for c in cuts)
        or entry["physical_history"] != {n: [False, []] for n in NODES}
    ):
        raise ValueError(
            "This cut does not establish the historical physical-history premise"
        )

    factory = _prepare_offer(17 / 32)
    graph = nx.Graph()
    graph.graph.update(
        (k, v) for k, v in factory.graph.items() if k not in GRAPH_RUNTIME_CACHE_KEYS
    )
    graph.add_nodes_from(factory.nodes(data=True))
    graph.graph["history"] = deepcopy(state["waits"])
    graph.graph["_t"] = state["clock"]
    graph.graph["_edge_version"] = support["version"]
    # The two initial edges were B-C, A-C. The first UM inserted A-B last.
    # NetworkX edge iteration alone cannot recover C's adjacency insertion order.
    weights = {frozenset((u, v)): w for u, v, w in support["edges"]}
    for u, v in ((B, C), (A, C), (A, B)):
        if (key := frozenset((u, v))) in weights:
            graph.add_edge(u, v, weight=weights[key])
    for n in NODES:
        row = state["state"][n]
        data = graph.nodes[n]
        for alias, field in (
            (ALIAS_EPI, "epi"),
            (ALIAS_VF, "capacity"),
            (ALIAS_DNFR, "pressure"),
            (ALIAS_THETA, "phase"),
        ):
            set_attr(data, alias, row[field])
        set_attr(data, ALIAS_SI, cut["stored_si"][n])
        data.update(
            epi_kind=row["kind"],
            glyph_history=list(row["history"]),
        )
        data[U2_DEBT_KEY] = row["debt"]
        data[PRIOR_COHERENCE_KEY] = row["prior_coherence"]
        data[OPERATOR_STEP_KEY] = row["step"]
        if row["inbox"]:
            data["_oz_propagation"] = deepcopy(row["inbox"])
    # These are the original observers. The new graph and all nested inputs
    # are disposable. No post-UM nodal values or proposed outcomes are read.
    expected = dict(
        nodal=state, senses=cut["stored_si"], physical_history=entry["physical_history"]
    )
    if json.loads(json.dumps(_coordinates(graph))) != expected:
        raise ValueError("Reconstructed coordinates differ from the archived cut")
    if json.loads(json.dumps(_support(graph))) != support:
        raise ValueError(
            "Reconstructed edge weights or adjacency order differ from the cut"
        )
    return graph
