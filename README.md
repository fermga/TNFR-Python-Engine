# TNFR: Resonant Fractal Nature Theory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17602860.svg)](https://doi.org/10.5281/zenodo.17602860)
[![PyPI version](https://badge.fury.io/py/tnfr.svg)](https://pypi.org/project/tnfr/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Python Engine 0.0.5** — organized mathematical objects, structural operators
and reproducible computational research.

## Summary

<a id="the-question-tnfr-asks"></a>

How can interacting parts form a recognizable pattern, keep its identity while
changing, and influence other patterns? TNFR studies this question by defining
what would make a pattern the same object over time. It specifies the state
of the parts and their connections, the rules for change and an observable
response. Proofs and runs of the Python engine then test which patterns can
form, recover after a disturbance or act collectively under those rules.

TNFR takes **structural operators** and their **grammar** as the mechanisms of
change. The engine registers thirteen operators. The research asks which
changes those operators can generate, what makes them occur and when a
collective can inherit them. A continuous or collective law needs a derived
connection to the operators to count as canonical. [Constitutive premise](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/FUNDAMENTAL_THEORY.md#operator-grammar-constitutive-premise)
and [scope of the thirteen operators](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/OPERATOR_EXPRESSIVITY.md)

| Status | Scope |
| --- | --- |
| Established | Conditional theorems and finite engine studies cover coordination, memory, interaction and change of scale. [Worked results](#what-the-research-establishes) |
| Foundations | Four pillars (operator causality, structure and observation, persistent organization and activity, and justified model and research selection) have [reviewed resolutions](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/research_prerequisites.json) for a [prepared native organization](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md#native-foundation-scope-decision): two five-node rings joined by one supplied bridge, with evolving capacity, local recovery and transmitted response |
| Under study | A candidate set with local rules, executed by research laws: a unit emits when its pressure falls to a floor, and the conductance of a relation follows the resonance of its two units. Units get a rhythm, related units emit together, and unequal rates form domains, each a band of rates. It becomes the reference dynamics only after a sequence of checks. [Set](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/FLOOR_EMISSION_ORGANIZATION.md), [floor on pressure](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/FLOOR_PRESSURE.md), [relations](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/FLOOR_RESONANT_RELATIONS.md) and [stages](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#floor-rule-promotion) |
| Open | Which local decisions can sustain and repair a collective identity under one law, whether a fundamental law is uniquely selected, and how to identify an observable with measured physics |

The four resolutions cover the continuous mechanisms of that prepared
organization and predate the operator premise, so operator causality stays open for every operator-driven or collective claim.
[Recorded scope](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#recorded-resolution-scope).
A recorded review is an internal consistency check made before execution,
usually by a separate agent. It is not external peer review.
[What a recorded review establishes](https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/guides/RESEARCH_EVIDENCE.md#recorded-review-scope)

A physical comparison starts when the [research program](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#physical-mapping-prerequisite) selects it, under its own admission stages; none is active. For the four resolutions, the
[acceptance criteria](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#foundational-pillars)
govern any extension. The long-term
[matter-emergence hypothesis](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMERGENT_ONTOLOGY.md#matter-emergence-hypothesis)
asks whether persistent organizations under one complete dynamics could
account for matter and its observed properties. It orients the work and is
not under evaluation: the repository keeps the structure and dynamics of the
paradigm, and physical correspondences, arithmetic studies and applications
wait in Git history until that base is developed
([recovery records](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/research/archive/README.md#recovery-records)).

<a id="what-a-tnfr-network-contains"></a>
### From nodal state to an organized object

An **NFR**, or fractal-resonant node, is a [modeled unit at a chosen scale](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMERGENT_ONTOLOGY.md#nfr-definition).
A collective NFR retains the constituent and boundary information needed for
its declared dynamics; its constituents can remain distinct and internally
active, and equal group averages need not imply equal future responses. The
network represents constituent relations and supports execution; graph
construction alone does not establish an object's identity.

The scalar engine represents the underlying nodal state through:

- **Form (`EPI`):** a signed real structural coordinate.
- **Capacity (`nu_f`):** a nonnegative factor scaling the form response.
- **Phase (`phi` or `theta`):** a circular coordinate.
- **Support and consumed history:** the connections, constituent relationships
  and temporal evidence required by the selected model.

The unforced nodal equation relates form to independently specified
**structural pressure (`DeltaNFR`)**:

$$
\frac{\partial \mathrm{EPI}}{\partial t}=\nu_f\,\Delta\mathrm{NFR}.
$$

Either zero pressure or zero capacity gives zero instantaneous form rate in
this equation. A separately admitted Reception can still change the node's
form by reading a neighbor. To predict
the whole evolution, specify pressure, phase, capacity, support, clock, inputs
and event laws, including which quantities stay fixed. The
[parameter foundations](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NODAL_PARAMETER_FOUNDATIONS.md)
own their domains, units and unresolved choices.

## Installation

Requires Python 3.10 or later. Install the published release with:

```bash
python -m pip install tnfr
```

The examples on this page target the current checkout, which can be ahead of
the release. To work on it, create an isolated environment from the repository
root, activate it (`.venv\Scripts\Activate.ps1` in PowerShell or
`source .venv/bin/activate` in a POSIX shell) and install the checkout:

```bash
python -m venv .venv
python -m pip install -e .
python -m tnfr --version
```

NumPy, SciPy and NetworkX are core dependencies. Optional groups in the
[package metadata](https://github.com/fermga/TNFR-Python-Engine/blob/main/pyproject.toml) add tools and backends:

```bash
python -m pip install -e ".[test,docs]"     # tests and documentation
python -m pip install -e ".[compute-jax]"   # optional JAX backend
python -m pip install -e ".[compute-torch]" # optional Torch numerical backend
```

Record the source revision and effective backend for a study; backend
availability does not imply acceleration on every execution path. Each
[GitHub release](https://github.com/fermga/TNFR-Python-Engine/releases) also
ships a lightweight development bundle with onboarding and verified retrieval
of omitted evidence.

## Quick start

Start with a small organized object: five nodes whose phases make one complete
turn around a ring, with a small signed form contrast. Specify the native
relational law, assess recovery, advance form and phase, then assess the new
state.

```python
from fractions import Fraction as Q

import networkx as nx

from tnfr.sdk import Network, RelationalExchangeModel

graph = nx.cycle_graph(5)
cycle = tuple(range(5))
for node, contrast in enumerate((1, -1, 0, 0, 0)):
    graph.nodes[node].update(EPI=Q(contrast, 1024), theta=Q(5 * node, 4), nu_f=1)
nx.set_edge_attributes(graph, 1, "weight")
graph.graph["GAMMA"] = {"type": "none"}
network = Network(graph)
model = RelationalExchangeModel(
    storage_scale=1, epi_weight=0.5, phase_weight=0.5, phase_domain="acute"
)

before = network.relational_cycle_capture(model, cycle=cycle)
step = network.step_relational(model, dt=Q(1, 1024), t=0)
after = network.relational_cycle_capture(model, cycle=cycle)
print(f"Winding: {before.cycle_winding} -> {after.cycle_winding}")
print(f"Recovery: {before.status} -> {after.status}")
print(f"Form changed: {step.before.epi != step.after.epi}")
print(f"Phase changed: {step.before.phase != step.after.phase}")
print(f"Euler storage-balance defect: {float(step.energy_step_defect):.6g}")
```

Output in the checked environment:

```text
Winding: 1 -> 1
Recovery: admitted -> admitted
Form changed: True
Phase changed: True
Euler storage-balance defect: 3.18216e-11
```

Winding counts the net phase turns around the ordered cycle; here it labels
the object's recovery class, while the full state and law describe its
identity and evolution. Each certificate admits recovery under ideal
continuous evolution from its own snapshot, with held support, positive held
capacities and no forcing. The finite Euler step reports its storage-balance
defect separately: two admitted endpoints do not bound the intervening
numerical path. This example executes a conditional relational law, not
structural operators or grammar; formation and the comparison of different
laws are separate questions. Time is structural time, not laboratory seconds
or an operator count.

The [complete hello world](https://github.com/fermga/TNFR-Python-Engine/blob/main/examples/01_foundations/01_hello_world.py)
retains the network and all reports. Continue with the
[example learning route](https://github.com/fermga/TNFR-Python-Engine/blob/main/examples/README.md)
and the [capture and memory guide](https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/guides/relational/RELATIONAL_CAPTURE_AND_MEMORY.md).

<a id="what-counts-as-a-coherent-pattern"></a>
<a id="what-the-research-establishes"></a>
## Mathematical objects and their status

**Coordination and recovery.** Two prepared NFRs with different growth rates
used the same timing rule and their own observations to recover a common
stored form (EPI). When the experiment supplied each member with its local
pressure-difference reading from Coherence (IL), both chose the duration
for a fifth return. Resonance (RA) restored EPI to 5/16 at both
members. Withholding that reading stopped the same pair after four returns.
[Fifth return and control](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NUL_SYNTHESIS.md#fifth-coherence-readout)

**Change of scale.** Consider a ring with two NFRs at each of five positions.
The two at one position have the same neighbors. When phase and grammar agree
and the forms share a sign and kind, the two successive Resonance actions
can have exactly the effect of one Resonance on the aggregate with the same
coefficients. Their individual forms and capacities can differ.
[Derivation and assumptions](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NATIVE_AGGREGATE_OPERATORS.md#native-resonance-inheritance-domain)

**Interaction through a contact.** The same form input at either member of
a recovered pair raised its mean EPI by 1/128 during scheduled Resonance.
The pressure a neighbor then received from Dissonance (OZ) depended on
which member it touched. [Incoming form](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMISSION_EPISODES.md#recovered-pair-external-contact)
and [outgoing pressure](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMISSION_EPISODES.md#recovered-pair-outgoing-contact)

**Repair of an acquired triangle.** Three trials started from the same
three connected NFRs. Each trial removed a different link as a disturbance. Local
requests led Coupling (UM) to re-create two of the missing links, each at a
new weight. In the third trial both endpoints requested Coupling and a
single-request rule left the link absent. When one ordinary Coupling stage
served both requests, it re-created that link as well, with the phases,
capacities, pressures and weight predicted from the two separate proposals.
In three nodes the missing pair is each endpoint's only non-neighbor, so
this does not yet separate recovering a lost relation from linking every
compatible pair.
[Observed repairs](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/COUPLING_COMPOSITION.md#acquired-triangle-single-loss),
[joint repair](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/COUPLING_COMPOSITION.md#acquired-triangle-joint-repair)
and [what a ring would discriminate](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/COUPLING_COMPOSITION.md#joint-coupling-ring-window)

| Capability | Established scope | Mathematical owner |
| --- | --- | --- |
| Native winding-pattern recovery | A prepared five-node unit ring (C5) and its ideal continuation under admitted capacity, phase and storage premises | [Native recovery](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/nodal/RELATIONAL_EFFECTIVE_CONNECTIONS.md) |
| Native organization with evolving capacity | Prepared joined C5 rings retain their identity, recover locally and transmit a perturbation under one complete law | [Joint foundation account](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md#native-foundation-scope-decision) |
| Acquired native organizations and response | Formation/selection evidence and conditional regional response under a two-bridge dynamic-capacity law; quantitative entry of the actual sources into the response domains remains open | [Acquired native response](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/nodal/NATIVE_ACQUIRED_RESPONSE.md) |
| Acquisition through passive contact | Small preparations without an initial bridge acquire a stable common-form/common-phase organization with a predictive relation value, under postulated auxiliary contact laws rather than operator-driven formation | [Passive contact acquisition](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/nodal/RELATION_FOUNDATIONS.md#passive-contact-acquired-response) |
| Collective state, interaction and memory | Exact reductions or bounded descriptions that retain required constituent and boundary information | [Emergent ontology](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMERGENT_ONTOLOGY.md) |
| Controlled EPI simplification | Finite error bounds for omitted memory under fixed reversible dynamics; a held-input extension preserves the maintained profile and mean drift | [Memory omission and profile preservation](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/DERIVED_EPI_MEMORY.md#profile-anchored-memory-omission) |
| Operator actions on organized states | Admitted words and state-dependent decisions at supplied opportunities, including Resonance and Contraction maintenance, Coupling between organizations, Emission episodes, Mutation and Recursivity | [Structural operators](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/STRUCTURAL_OPERATORS.md) |

Combine results only when their state, law, support, capacity, clock and
preparation agree. Proofs establish consequences of premises, tests check
implementation, and numerical experiments describe their cases and error
controls. Empirical validation requires independent measurements;
mathematical storage is not identified with measured energy by its name.

## Choose an execution path

Choose the interface for the intended model and action:

| Task | Interface or owner | Contract |
| --- | --- | --- |
| Evolve native relational form and phase | `RelationalExchangeModel`, `Network.step_relational` | Resultant-direction pressure and a joint phase law; supplied support, held capacity and admitted phase domain |
| Run operator words | `TNFR`, `StudySpec`, `run_study`, `tnfr network` | Registered transformations, grammar, live preconditions and declared hybrid events |
| Offer one native operator visit | `tnfr.dynamics.apply_native_operator_batch` | Ordered decisions using stored state, waiting counts and grammar at the current clock |
| Read stored network state | `diagnose_network` | Detached diagnostics with explicit availability; stored pressure is not refreshed |
| Study regions, contacts and retained responses | [Regional workflows](https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/guides/REGIONAL_AND_RELATIONAL.md) | Declared regions, hypothetical support changes, preparation-specific bounds and evidence |

A hypothetical attachment report adds no live edge.
Continuous theorems, numerical steps and validated enclosures provide
different guarantees. The [API contracts](https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/API_CONTRACTS.md)
define admission, mutation scope, provenance and reporting.

### Operators, grammar and evolution

The thirteen registered operators transform NFR state and relations:
Emission (AL), Reception (EN), Coherence (IL), Dissonance (OZ), Coupling (UM),
Resonance (RA), Silence (SHA), Expansion (VAL), Contraction (NUL),
Self-organization (THOL), Mutation (ZHIR), Transition (NAV) and
Recursivity (REMESH). A requested word supplies the action order. In a native
visit, a waiting count or configured selector can request an action for a
particular NFR. The chosen execution path checks its applicable grammar
and state conditions. The returned action and its effects show what occurred.
The
[collective readiness criterion](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMERGENT_ONTOLOGY.md)
states what an organization must retain to support collective actions.

For requested words, the CLI and SDK share the operator-study runner:

```bash
tnfr network --nodes 6 --topology ring --seed 42 --steps 1 --export-spec study.json --output report.json
python -m tnfr network --spec study.json --output replay-report.json
tnfr sequences basic_activation
tnfr operators emission
```

Use `StudySpec`, `run_study` and `diagnose_network` from `tnfr.sdk` for the
Python workflow. Cycles count complete words, not seconds. The runner sets
topology and execution seeds; `TNFR.create(..., seed=...)` sets only the
topology seed. Recipes and reports are not complete checkpoints. The
[CLI/SDK guide](https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/CLI_AND_SDK.md)
owns usage and directs collective studies to their scoped instruments.

<a id="observe-the-network"></a>
## Observe state and response

The **structural tetrad** describes pressure and phase patterns on a graph.

| Tetrad field | What it measures | Interpretation |
| --- | --- | --- |
| `Phi_s` | Nonlocal aggregation of structural pressure | Pressure contributions weighted by inverse squared path distance |
| `abs(grad phi)` | Local phase separation | Mean absolute wrapped difference from neighboring phases; bounded by `pi` |
| `K_phi` | Circular phase curvature | Displacement relative to a neighbor phase resultant; bounded by `pi` where defined |
| `xi_C` | Decay of products of pressure-based coherence with distance | A fitted value has path-length units. The spectral fallback, when available, is a dimensionless graph scale. |

Two prepared networks can agree on every channel and every initial EPI rate.
In a six-node path, applying Dissonance to just one resting member revealed
which member had the larger capacity. A second control used Self-organization
to change a node's pressure. A neighbor's potential registered that change
while its own EPI followed the same trajectory as in the control. Over a
known interval with held pressure and capacity and no forcing or clipping,
the target's EPI response and the neighbor's potential change identified
the target's capacity. [Addressed pressure experiments](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/THOL_PRESSURE_FEEDBACK.md#potential-calibrated-capacity)

Field distances use edge `length`, then `weight`, then unit length. Diffusion
uses `weight` as conductance. The SDK reports the primitive nodal state and
optional spatial profiles, phase-resultant evidence and oriented cycle winding.
[Field definitions and availability](https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/STRUCTURAL_FIELDS_TETRAD.md)
and [what an observation can predict](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/CONCEPTUAL_CORE.md#observing-probing-and-organizing)

## Read the research

The [TNFR research program](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#research-objective)
sets the objective and identifies the one question to resume. Each linked
chapter gives the premises, evidence and limits for its result. Browse the
[compiled research pages](https://fermga.github.io/TNFR-Python-Engine/theory/RESEARCH_PROGRAM/)
or run `python scripts/research_book.py list` in a checkout. The
[chapter workflow](https://github.com/fermga/TNFR-Python-Engine/blob/main/CONTRIBUTING.md#documentation)
explains focused extraction and editing.

| Need | Maintained owner |
| --- | --- |
| Start with the foundations | [Conceptual core, dependencies and worked examples](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/CONCEPTUAL_CORE.md) |
| Find a definition, proof or model | [Research reading route](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#reading-the-research-as-one-program) and [chapter index](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/README.md) |
| Locate its implementation and tests | [Theory-to-execution map](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/THEORY_TO_EXECUTION.md) |
| Distinguish premises, results, diagnostics and hypotheses | [Glossary](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/GLOSSARY.md) |
| Assess possible physical emergence | [Hypothesis and scope](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMERGENT_ONTOLOGY.md#matter-emergence-hypothesis) and the [admission of a physical comparison](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#physical-mapping-prerequisite) |
| Understand priorities and select a question | [Selection criteria](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#research-selection) |
| Resume the active task | [Current task and documentation prerequisites](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#research-current-question) |

The repository keeps what serves active research. Retired lines (comparison
laws, physical correspondences, arithmetic studies and applications) and
superseded records left the tree with their evidence; the
[recovery index](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/research/archive/README.md)
names the commit that restores each of them.
The [selected raw evidence](https://github.com/fermga/TNFR-Python-Engine/blob/main/artifacts/github-consolidation-20261030/PUBLIC_EVIDENCE_README.md)
lists the published source archives, reviews and retained outcomes.
User-supplied reference books stay in the local, Git-ignored `bibliografia/`
directory; they are not needed for installation or the routine checks.

<a id="how-pulse-resonance-and-fractality-fit-together"></a>
<a id="the-research-direction"></a>
<a id="how-this-could-connect-to-physical-reality"></a>
<a id="research-direction-and-physical-scope"></a>
### Research scope

Fractality in TNFR asks when a group can act under the same rule as one NFR.
A useful boundary case arises when only one member amplifies its capacity.
The resulting mean can lie between the two outcomes available to one aggregate
Resonance. [Limit of aggregation](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NATIVE_AGGREGATE_OPERATORS.md#native-aggregate-resonance-obstruction)

Comparisons with independent physical observations require a measurement
model linking EPI to a reading, a clock, uncertainty estimates, separate
calibration and evaluation data, and competing explanations.

### What resonance means here

A resonance study asks which driving frequency produces a peak in a specified
response. An internal pulse asks whether form and phase repeat under the
system's own evolution. Deriving one from structural operators requires
explaining which actions occur, their timing and how their effects sustain the
motion. Resonance (RA) has its own contract for changing a node through
compatible neighbors: on a paired domain, two constituent actions equal one
action on the aggregate. See the
[aggregate result](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NATIVE_AGGREGATE_OPERATORS.md#native-resonance-inheritance-domain)
and the [operator requirements](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/nodal/OPERATOR_PULSE_CLOSURE.md#operator-pulse-causal-closure).

## Repository map

| Location | Responsibility |
| --- | --- |
| `src/tnfr/` | Shared dynamics, operators, observations, numerical tools, CLI and SDK; boundaries in [Architecture](https://github.com/fermga/TNFR-Python-Engine/blob/main/ARCHITECTURE.md) |
| `theory/` | The [research program](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md) with the sole current question, canonical chapters and generated navigation; `research_prerequisites.json` holds the scoped foundation resolutions checked by `scripts/check_research_prerequisites.py` |
| `docs/` | Usage and execution contracts, organized by the [documentation map](https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/README.md) |
| `tests/` | Contract checks and explicitly selected research tests; selection in [Testing](https://github.com/fermga/TNFR-Python-Engine/blob/main/TESTING.md) |
| `examples/`, `benchmarks/` | [Runnable illustrations](https://github.com/fermga/TNFR-Python-Engine/blob/main/examples/README.md) and [scoped instruments](https://github.com/fermga/TNFR-Python-Engine/blob/main/benchmarks/README.md) |
| `docs/assets/`, `artifacts/` | Evidence that retained claims consume: protocols, source archives and responses; missing local evidence remains unavailable |
| `bibliografia/` (local only) | User-supplied reference books, ignored by Git |

## Contribute and verify

[AGENTS.md](https://github.com/fermga/TNFR-Python-Engine/blob/main/AGENTS.md) defines contributor and agent rules;
[Contributing](https://github.com/fermga/TNFR-Python-Engine/blob/main/CONTRIBUTING.md) and [Testing](https://github.com/fermga/TNFR-Python-Engine/blob/main/TESTING.md)
own the development workflow, dependencies and test selection. Preserve
unrelated changes, reuse shared implementations, and update a changed claim
with its responsible contract and checks.

With the test and documentation extras installed, the routine local gate is:

```bash
python scripts/check_research_prerequisites.py
python -m pytest
python scripts/check_documentation.py
python scripts/verify_internal_references.py --ci
```

The default tests cover the routine engine and public interfaces; select a
research owner explicitly when changing its model or claim. The documentation
workflow runs the strict site build (`python scripts/prepare_docs.py`, then
`python -m mkdocs build --strict`) on every Markdown change; run it locally
when navigation, catalogs, staging or rendering change. Edit maintained
documents, not generated `build/docs-source/` or `site/` files.
[Local maintenance](https://github.com/fermga/TNFR-Python-Engine/blob/main/CONTRIBUTING.md#local-disk-maintenance)
uses `python scripts/clean_repository.py --report` to show what occupies a
checkout and `--caches` to remove regenerable caches.

The prerequisite check verifies the foundation record and its evidence
associations; it gates no task. Published archives and consumed
protocols are evidence, not instructions to rerun their producers.

## Citation and license

Cite the exact source snapshot used. [CITATION.cff](https://github.com/fermga/TNFR-Python-Engine/blob/main/CITATION.cff)
owns software citation metadata. The concept DOI
[10.5281/zenodo.17602860](https://doi.org/10.5281/zenodo.17602860) resolves to
the latest version; each release's notes give its version DOI.
MIT licensed; see [LICENSE.md](https://github.com/fermga/TNFR-Python-Engine/blob/main/LICENSE.md).
