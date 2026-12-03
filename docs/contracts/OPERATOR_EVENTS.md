# Operator events and finite execution evidence

This chapter owns hybrid timelines, event/REMESH execution, transaction boundaries
and the inputs and outputs of their scoped evidence APIs. The linked source
modules own execution; mathematical derivations remain with their theory owners.
See the [common contract hub](../API_CONTRACTS.md) for shared scalar/solver
admission and the [CLI and SDK guide](../CLI_AND_SDK.md) for usage.

## Dispatch boundaries for the thirteen canonical operators

The local glyph acts on its target. The native selector can request that glyph
and keeps its completed prefix on interruption. A public class applies grammar,
optional policy, lifecycle and monitors. A network stage owns a transaction and
proposes updates from its declared pre-state. The following boundaries apply
to the operator actually chosen by grammar. A fallback records its own glyph.

| Glyph | Structural action and admission | Boundary to check |
| --- | --- | --- |
| AL | Adds the active boost to signed EPI under the clipping policy | A saturated node can retain its form. Public activation also records its lineage. |
| EN | Reads admitted incoming forms and mixes them with the target | The shared stage freezes its sources. A public callback can change a live source before capture. |
| IL | Scales signed pressure | An invalid first pressure alias rejects before adapter conversion. |
| OZ | Amplifies pressure or selects its configured noise branch | A disabled branch supplies no admission requirement for its unused gain. |
| UM | Couples phase-compatible neighbors and can use an explicitly admitted potential partner | Candidate admission controls creation of a new edge. Frozen stage proposals govern shared writes. |
| RA | Transmits form over the compatible neighbors selected by U3 | Incompatible phases cannot supply the read set. |
| SHA | Attenuates capacity under the declared factor | Public latency metadata follows the executed glyph. |
| VAL | Scales capacity up under the active scale contract; the default edge-aware branch also scales and projects EPI | A finite gain can still produce an unrepresentable proposal. |
| NUL | Scales capacity down and stored pressure by the reciprocal densification factor; the default edge-aware branch also contracts and projects EPI | Explicit reciprocal factors must agree. |
| THOL | Updates pressure from the three-sample EPI acceleration | An admitted parent can additionally produce a child in the public or staged workflow. Direct native pressure dispatch has its own scope. |
| ZHIR | Shifts phase when the growth gate and grammar context allow it | The gate requires active capacity and a signed two-sample EPI secant above its threshold. U4b separately requires prior Coherence and a recent Dissonance, Expansion or Mutation. |
| NAV | Rebalances signed pressure against nonnegative capacity | Every executing route checks the first raw aliases before jitter or a NAV history entry. A failed native batch can still have selector bookkeeping. |
| REMESH | The node-level operation records an advisory | Delayed network mixing has its own lag, support, clipping and transaction requirements. |

The [execution matrix](../../tests/operators/test_engine_operator_dispatch_matrix.py)
exercises a real primitive, public class, native dispatch and network stage for
each registry member. Its native request is supplied to isolate execution. The
[Transition controls](../../tests/operators/test_transition_precondition_admission.py)
also exercise selection by the ordinary native policy.
[Child birth](../../tests/operators/test_thol_birth_state_image.py),
[potential partner admission](../../tests/operators/test_coupling_potential_relation.py)
and [delayed mixing](../../tests/operators/test_delayed_remesh_contract.py)
cover those additional, distinct actions.

### REMESH samples and topology replay

Ordinary pre-jump history stores the represented scalar EPI at sampling time.
Changing the live BEPI array or mapping afterwards cannot change that row or
its receipt. Each row keeps its original ordered set of nodes. Delayed mixing
requires exact support on the rows it consumes. After a change of population
the new samples must first reach the required lags.

Topological REMESH draws from candidates in graph node order, uses that order
to resolve nearest-neighbor ties and inserts edges in order of endpoint positions.
Community detection also operates on those positions. Replaying an older
rewired topology can require the original revision and Python hash seed because
the previous candidate lists depended on set iteration. The scalar MST uses
sorted adjacent coordinates when every cut has a unique binary64 minimum.
Duplicate coordinates and rounded distance ties use graph-order Kruskal.

## Operator-event timeline

### Schedules and transaction boundaries

[`build_operator_event_schedule`](../../src/tnfr/operators/event_timing.py)
accepts canonical lowercase execution tokens. It represents operators as
zero-duration jumps and requires exactly one more declared flow interval than
events. Exact rationalized binary64 durations and offsets define the declared
flow clock; absolute float timestamps are display-only, and coincident events
use their explicit index order. The historical `physical_time` label separates
this clock from operator counts; it supplies no calibration to laboratory
seconds. The schedule validates structure without executing an operator or
writing EPI history.

[`diagnose_continuous_relaxation_duration`](../../src/tnfr/physics/event_duration.py) maps one declared interval to the existing fixed symmetric pure-EPI diffusion
certificate. Its target decision uses the exact rate and rational
transcendental enclosures; eigensolver and libm values remain estimates. This
diagnostic does not alter U2 or U4 policy.

[`execute_operator_event_schedule`](../../src/tnfr/operators/event_runtime.py)
executes a valid schedule with the graph's configured nodal integrator and the
shared canonical all-target stage dispatcher. It freezes the initial target
tuple, requires exact agreement with the live binary64 clock at each boundary,
and rejects collapsed or nonadditive positive intervals before writes. A ZHIR
pre-flow is also rejected when subtracting its displayed endpoints would differ
from its authoritative declared duration. One outer graph transaction covers
flows, jumps, histories, runtime caches and the hybrid event log. Completed
pressure-refresh callbacks are counted; effects already emitted outside the
graph cannot be rolled back. Flow boundaries feed timestamped EPI evidence,
while same-time jumps restart that evidence and remain zero-duration events.
During schedule execution the executor exclusively owns `epi_time_history`: any
integrator write is rejected and rolls back the graph transaction, and only
declared flow boundaries, including explicit physical-segment boundaries, are
appended.

The detached Mutation certificate checks the supplied final EPI value and
positive timestamp interval; it has no independent live-clock or execution
provenance input. The schedule's boundary ownership above provides those
associations for its own execution path. A value-equal endpoint alone does
not authenticate its time or identify another complete law. Shared Mutation
admission rejects nonzero scalars lost during binary64 conversion and nonzero
nodal products lost to zero. A lost nonzero secant yields unavailable growth
evidence with `underflowed_observed_rate`, preserving authoritative history
precedence and the signed strict threshold.

The shared [structural-acceleration reader](../../src/tnfr/operators/nodal_equation.py)
likewise admits signed scalar EPI before materialization, including uniform-real
BEPI, and rejects complex/nonuniform magnitude projections. Nonzero samples,
times, secants or acceleration lost to zero raise `TNFRValueError` before
telemetry writes; invalid timestamped evidence remains authoritative. Missing
or short histories still produce explicit unavailability, with the numerical
wrapper's existing zero compatibility value. The optional held-step comparator
uses the same scalar boundary and rejects underflowed predicted/observed rates;
its declared Euler endpoint rounding convention remains unchanged.

The optional [parent/child U5 assessment](../../src/tnfr/physics/multiscale_coherence.py)
requires an explicit hierarchy, nonnegative alpha and finite stored pressure
and `dEPI` for every selected node. Absent inputs raise `ValueError`; explicit
zero is valid. Authoritative malformed aliases cannot fall back to a secondary
alias, and unrepresentable required-coherence arithmetic rejects. This is a
stored-input diagnostic, not authentication of a temporal observation or a
derived child law. THOL birth does not initialize an observed child rate.
Consumers must supply the required rate evidence or handle rejection. When
requested THOL U5 metrics encounter missing evidence, rejection propagates through the enclosing graph
transaction; unrequested diagnostics add no such execution requirement.

For each positive call, the integrator write footprint is limited to EPI,
`dEPI_dt`, `d2EPI_dt2` and the runtime clock. A custom integrator or subclass
must additionally realize the held-input nodal equation exactly in the
rationalized represented binary64 values:

```text
EPI_right[i] - EPI_left[i]
    = dt * nu_f_left[i] * DeltaNFR_left[i]
```

Failure to capture either endpoint or any nonzero exact residual rejects the
schedule and restores the graph. Passing this residual establishes the declared
finite nodal identity only; it does not establish solver accuracy or order.

The outer `GraphTransactionSnapshot` retains its originating graph and rejects
use with any other graph, including a value-equal copy. It restores NetworkX
structural mapping identities and their alias topology, graph-reachable mutable
state, and capturable namespace, slot and closure state owned by configured
callbacks. A Python callback can also store mutable data in its `__doc__` or
`__module__` binding. Rollback restores that data in place. A binding to a
Python module preserves the module reference and leaves its external namespace
under its owner's control. A stage matches node and adjacency keys as
NetworkX does, by equality: an edge added through another object that
equals a node key names that node. Snapshot preflight rejects mutable node, edge and
attribute keys whose equality or hash is not object-identity based, custom `__deepcopy__`
hooks, and unmodelled opaque interpreter/C state. Common immutable atoms,
including supported date/time, `Fraction`, `Decimal`, regular-expression and
`ZoneInfo` values, are safe atomic metadata. The rollback boundary covers state capturable from the graph;
already emitted I/O and warnings, external resources, and references reachable
only through external aliases are outside it.

Captured NumPy arrays retain their original shape, dtype, strides, values and
writeability when these can be restored in place, including arrays in nested
metadata. Restoring the original layout before values preserves graph-owned
views sharing a buffer. Temporarily unlocked ndarray bases regain their
writeability flags; unchanged immutable buffers need no write. Custom ndarray
layout properties reject during capture, before execution.
NumPy deprecates assigning `dtype`, `shape` and `strides` in place. Rollback
undoes exactly such an assignment and suppresses that deprecation locally, so
the caller's warning filters do not decide between repair and fallback.
If repair is refused, graph-visible aliases are rebound to detached captured
values. This fallback does not preserve shared buffers, repair aliases held
only outside the graph or undo operations that invalidate their allocation.
On a NumPy release without in-place layout assignment, a dtype or strides
mismatch takes this fallback.

### Captured flow and executor provenance

[`capture_nodal_flow_state`](../../src/tnfr/physics/runtime_flow_stability.py)
captures a detached ordered endpoint containing only scalar EPI, `nu_f`,
`DeltaNFR` and effective conductance.
[`certify_observed_nodal_flow_interval`](../../src/tnfr/physics/runtime_flow_stability.py)
compares two such endpoints over one materialized binary64 duration. Its exact
rational nodal residual, exact pure-EPI pressure identity, one-step Euler replay,
sequential held-pressure replay and exact rational quotient-gain theorem are
independent claims. Caller-supplied endpoint metadata does not prove which
runtime produced the observations.

Setting `include_flow_certificates=True` on
`execute_operator_event_schedule` binds capture to both sides of each actual
positive flow call. Each `ExecutedNodalFlowInterval` records its interval and
actual integrator provenance together with the detached certificate or an
explicit state-capture abstention; failed conditions remain visible in the
nested certificate. The broader
`runtime_bound_binary64_held_pressure_interval_identified` property requires the
exact built-in `DefaultIntegrator`, Euler with at least one substep, live Gamma
type `none`, inactive clipping, disabled extended dynamics, stable node support,
unchanged capacity and pressure, equality between the exact sum of represented
substep durations and the declared interval, and a matching sequential replay.
A custom integrator or subclass, RK4, any other Gamma type, active clipping,
extended dynamics or a duration-sum mismatch prevents that identification.

The one-step binary64 property and exact rational pure-EPI affine
promotion remain restricted to one Euler substep. The latter additionally
requires at least two
nodes, fixed symmetric nonnegative conductance with positive row strengths,
positive capacity, the exact stored pressure `-L_rw EPI` and the exact rational
nodal identity. Changed support, conductance, capacity or pressure blocks the
corresponding promotion. Stale pressure exposes the levels directly: the
held-pressure nodal identity and trusted binary64 sequential replay can pass
while the pure-EPI affine map and quotient theorem abstain. Internal substeps
hold pressure fixed; they are not a pressure-reevaluated physical partition and
do not carry a diffusion modal decision.

### Pressure-refreshed physical partitions

[`build_physical_flow_partition`](../../src/tnfr/operators/event_timing.py)
materializes at least two strictly positive physical segments over one positive
scheduled interval. Exact represented durations must cover the parent interval,
and every binary64 segment must advance, land by direct addition and subtract
back to its declared duration. These segments are execution boundaries, unlike
an integrator's internal substeps.

Passing the partitions through `physical_flow_partitions=` makes
`execute_operator_event_schedule` refresh stored pressure before every segment
and once more at the terminal boundary. Physical execution therefore performs
`segment_count + 1` pressure callbacks and forces interval capture independently
of the general flow-certificate option. Each sealed
`PressureRefreshBoundaryObservation` binds the callback identity and before/after
state. The callback may write pressure aliases and known derived pressure/cache
outputs only. It must preserve EPI, capacity, phase, derivatives, histories,
node and edge support, every edge attribute, effective conductance, the clock,
persistent graph configuration, capturable state owned by a callable hook and
any existing non-`None` cached `_dnfr_weights`. Only the canonical default hook
may initialize missing or `None` cached weights. The same restriction applies
to stage pressure callbacks invoked through this event-schedule executor.
The executor freezes hook presence and identity
for the complete schedule and checks them before invocation. A failed
preservation check, callback or later segment restores the complete graph
transaction; effects emitted outside the graph remain outside rollback.

A direct `execute_network_operator_stage` callback is an opaque hook at the
stage boundary. The stage provides its own transaction/failure behavior,
but does not install this executor's pressure-only preservation guard or
sealed refresh evidence. A caller studying a different complete law must
declare the callback and independently check its write scope. This schedule
also uses its own target and flow rules; it is not interchangeable with a
selected-target, two-row sine-law study merely because both refresh pressure.

`ExecutedPressureRefreshedFlowPartition` stores all boundary observations,
segment `ExecutedNodalFlowInterval` records and one segment-start
`PhysicalEulerModalObservation` per segment. For a fixed pure-EPI generator
`A = diag(nu_f)L_rw`, the exact-real held-pressure outer model is `I - T A`,
even when one integrator call uses several internal substeps. Its exact-real
physical counterpart is `product_k(I - h_k A)`. Actual endpoints remain
binary64 observations: a modal diagnostic alone does not identify them with
either exact-real map. The comparison checks trusted held-pressure Euler replays,
node order, capacity and conductance directly; equal decay-rate spectra do not
establish a common eigenbasis. Its ordinary binary64 evaluations of the model
mode factors are respectively `1 - T*mu` and
`product_k(1 - h_k*mu)`, which need not have the same stability decision. Exact
endpoint identification and segment gain composition additionally require
intact exact-affine certificates and one exact normalized metric ray. The modal
records certify no solver order, mesh convergence, adaptive grammar, or future
execution. The result reports physical and stage pressure callback counts
separately, and their sum must equal the total.

`flow_certification_requested` distinguishes the disabled path.
`flow_interval_evidence` stores unpartitioned positive-parent records;
`physical_flow_partition_evidence` stores each physical parent and nests its
segment records in `segment_flow_evidence`. Runtime wrappers are value-sealed,
so direct construction or later replacement cannot assert executor provenance.
The tri-state `all_positive_flow_intervals_binary64_identified`,
`all_positive_flow_intervals_binary64_held_pressure_identified`,
`all_positive_flow_intervals_exact_affine` and
`all_positive_flow_intervals_contracting` aggregates return `None` when capture
is disabled and otherwise summarize all executed positive parents through the
corresponding unpartitioned record or all-segment physical property. They do not
turn endpoint agreement into solver-accuracy, refinement, glyph-gain or
repeated-schedule evidence.

### Mutation trigger and refinement observations

[`observe_event_local_zhir_prejump`](../../src/tnfr/physics/event_refinement.py)
requires a sealed, nonempty `ExecutedNodalFlowInterval` with trusted sequential
held-pressure provenance. It pairs that record offline with a canonical
scheduled ZHIR event whose exact and represented coordinate is the flow end and
whose timestamp subtraction equals the declared duration. It reproduces the
runtime gate in its actual binary64 order—EPI subtraction, timestamp
subtraction, then division—and retains the exact rational endpoint secant as a
separate quantity. `xi` must be finite and nonnegative. A rejected threshold is
a valid observation; the object certifies neither a common originating schedule
nor operator admission or U4b readiness.

[`compare_event_local_zhir_held_pressure_subdivision`](../../src/tnfr/physics/event_refinement.py)
requires two intact observations with equal event coordinate, interval index,
node order, initial EPI, capacity, pressure, conductance, duration and threshold,
and different positive substep counts. For node `i`, let `r_i` be the exact
representation of the actual binary64 observed rate and `xi` the exact
representation of its threshold. The local sufficient test is
`|r_i(candidate)-r_i(baseline)| < |r_i(baseline)-xi|`, together with observed
decision agreement. It is strict: touching the threshold margin abstains. The
sealed aggregate covers only that offline held-pressure gate comparison and
keeps all physical-refinement, modal, solver, adaptive-policy, U4 and future
claims false.

[`observe_event_local_zhir_physical_prejump`](../../src/tnfr/physics/event_refinement.py)
requires one intact pressure-refreshed partition and a coordinate-paired
scheduled ZHIR event. Mutation's authoritative observed rate is the secant over
the terminal physical segment because those are the last two live history
samples. The object also records an offline secant over the complete parent
interval; that longer secant never substitutes for the live gate.

[`observe_executed_event_local_zhir_physical_prejump`](../../src/tnfr/physics/event_refinement.py)
accepts an intact `OperatorEventExecutionResult` with stage certification and a
committed ZHIR `event_index`. It identifies the unique scheduled and executed
event, preceding physical parent, glyph stage, ordered target decisions and
trigger certificates, and requires the stage's pre-flow evidence to be the
terminal segment of that same parent. The resulting
`ExecutedEventLocalZHIRPhysicalPrejumpObservation` revalidates those objects by
identity and certifies common provenance for this one executor-owned finite
window. The coordinate-paired observer above remains the reusable offline
component and does not by itself certify that the partition and jump came from
one execution.

[`compare_event_local_zhir_physical_refinement`](../../src/tnfr/physics/event_refinement.py)
pairs this observation with an intact held-pressure baseline sharing the initial
binary64 state, capacity, pressure, conductance, duration, event coordinate and
threshold. It reports physical-minus-baseline endpoint and rate differences,
both gate decisions, the held outer modal factors and the composite physical
factors. Decision agreement is an observation rather than a prerequisite: a
physical refresh may legitimately move the ZHIR gate or change modal stability.
Common spectra and modal configuration are required before modal comparison;
otherwise it abstains. The sealed record establishes neither equivalence,
solver accuracy/order, convergence, U4 readiness, adaptive policy nor future
behavior.

### Atomic stage observations and finite composition

Direct glyphs, public classes and atomic stages share the active-factor and
[branch-control admission](../../theory/STRUCTURAL_OPERATORS.md#152-base-operator-workflow).
Supported false strings for UM options and `OZ_NOISE_MODE` disable their
branch; NAV options retain strict Boolean admission. Invalid controls reject
before proposals or writes. These admission rules do not make a standalone
public operator call transactional; the stage supplies that separate boundary.
Closed factor bounds and active UM compatibility thresholds check the original
scalar, so an out-of-domain exact value cannot enter by rounding to a bound.
Strict and no-op boundaries of the represented execution still apply.
SHA rejects a positive capacity product lost to represented zero before
commit; intentional zero capacity or a zero factor remains admitted. The
[pointwise admission controls](../../tests/operators/test_pointwise_state_admission.py)
exercise the direct glyph, public class and atomic stage boundaries.

Enabled strict AL/SHA preconditions admit consumed state and policy thresholds
before numeric comparison. Boolean, nonfinite and nonzero-underflow values
reject; authoritative aliases cannot fall through. AL admits signed scalar
EPI (including uniform-real BEPI), requires it strictly below `EPI_LATENT_MAX`
and nonnegative capacity at least `VF_BASAL_THRESHOLD`. SHA uses the inclusive
`SHA_MIN_VF` floor. Finite signed policy thresholds retain their comparison
meaning; they do not redefine the nonnegative capacity domain. AL's
`MIN_NETWORK_DEGREE_COUPLING` is a nonnegative, non-Boolean integer controlling
an advisory. The exported legacy `validate_emission` retains its distinct
`AL_MAX_EPI_FOR_EMISSION` ceiling; public/staged AL does not use that policy.

The retired [collective NAV assessment](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_COLLECTIVE_TRANSITION.md) used the pointwise proposal and one supplied stage instant. Its
SHA successor retains the latent flag and preserved form; equal physical
coordinates without that context can select different NAV outputs. The
elapsed wall-clock latency is telemetry and does not advance structural
flow time. For accepted draws, immediate pressure-only sine refresh can
erase raw-jitter differences while preserving phase/capacity changes and
distinct RNG/transition records. Its sector and finite-U6 claims retain
their separate source and configuration premises.

Every accepted two-phase ZHIR `NetworkStageResult` also contains one ordered,
sealed `MutationStageDecisionObservation` per target, independent of the EPI
certificate option. It freezes the complete trigger certificate, capacity gate,
phase/regime decision, acceleration and bifurcation result, and U4 context before
live metadata can change. Direct construction and coherent `dataclasses.replace`
records remain unsealed. Event execution carries these observations into the
corresponding opt-in `ExecutedGlyphStage`.

Every accepted two-phase EN `NetworkStageResult` contains one ordered, sealed
`ReceptionStageObservation` per target. A single owner-bound pre-EN snapshot
drives the target/neighbor EPI calculation, semantic-kind selection, optional
source detection and EN metrics. The observation records pre/post EPI and kind,
the materialized neighbour read and the tracked source record. Final EPI, kind
and tracked sources are checked after monitors, metrics, any requested pressure
refresh and schedule recording, before final warning publication; divergence
rejects the transaction without leaking that warning. With source tracking
disabled,
legacy metadata is left opaque: the stage observation reports only whether its
key is present, while separately collected Reception metrics also report whether
the stored value has the canonical list-of-triples form. Standalone
`reception_metrics` calls set `source_tracking_enabled=None` because old metadata
does not identify the call that produced it. `auxiliary_stability_certified` is
always false because this record describes one accepted finite stage rather
than a trajectory invariant.

Strict EN preconditions admit stored signed scalar EPI, stored signed pressure
and both configured Reception ceilings before numeric comparison. Boolean,
nonfinite and unrepresentable values reject; valid negative ceilings retain
their signed upper-bound meaning. The retired [weighted collective Reception contract](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_COLLECTIVE_RECEPTION.md) used this same stage and the complete live word. Its event work includes
target-to-target cross terms. No passivity claim follows merely from convex
mixing, and its unchanged fresh sine pressure is specific to that declared law.
The retired [organized-source word contract](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/ORGANIZED_SOURCE_PORT.md#organized-source-word-reuse)
uses this same stage on a complete law with a diffusive form term and declared
reciprocal phase row. Its initialized Reception → Coherence → Silence word
has conditional ideal passivity and joint form/mean retention on an acute
domain. The theorem retains constituent coordinates, positive held capacities,
phase lifts and discrete grammar/policy context. Neither convex mixing nor a
stored endpoint alone supplies those premises. Each stage is independently
atomic; a later rejection does not roll back completed stages of the word.

The retired [represented handoff](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/ORGANIZED_SOURCE_PORT.md#organized-source-coherence-handoff)
and [Silence suffix](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/ORGANIZED_SOURCE_PORT.md#organized-source-silence-handoff)
retain separate execution evidence. Endpoint readers admit raw form, actual
capacities and declared phase lifts; stored event pressure is captured before
constitutive refresh. The retired [open word domain](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/ORGANIZED_SOURCE_PORT.md#organized-source-robust-word)
requires checked form/reset defects, policy/factor association and the
pressure-only callback contract for represented transfer. These checks neither
identify a rounded endpoint with an exact symmetry sector nor establish a
uniform platform trigonometry bound. An activity-policy rejection differs from
geometric inadmissibility or grammar rejection.

Silence preserves form and phase at its jump while attenuating capacity;
that event map does not select the subsequent phase law or imply future form
preservation. Its lifecycle timestamp is not a structural clock. The
finite-reuse capacity bound is conditional on its configured factor and floor,
not a receipt for repeated network executions or a universal lifetime. Core
contextual Silence-to-Reception admission neither restores capacity nor erases
latency metadata, and every later stage still needs live admission.

<a id="coherence-activity-policy"></a>
Strict Coherence uses one shared target-state and policy admission owner for
direct validation, advisory collection, readiness and public/atomic preflight.
`G.graph["IL_PRECONDITIONS"]["activity_policy"]` defaults to
`"signed_threshold"`: signed EPI must exceed `min_epi` and capacity must
exceed nonnegative `min_vf` (both default zero). The explicit alternative
`"event_domain"` admits finite signed EPI including zero and nonnegative
capacity; `min_epi`/`min_vf` keys then reject as conflicting configuration.
The [domain derivation and source audit](../../theory/STRUCTURAL_OPERATORS.md#coherence-activity-admission)
justify this boundary without equating event-domain validity with autonomous
activity. The pressure and phase maps themselves are unchanged.

Both policies retain finite signed pressure, admitted phase, authoritative
attribute precedence and signed uniform-real BEPI admission. All consumed
thresholds and warning controls are normalized before comparison/publication;
invalid physical scalars cannot pass through NaN comparisons or truthiness.
Existing missing-attribute defaults do not permit fallback from an invalid
authoritative value. Public execution admits common control flags before its
strict branch and still applies grammar, proposal, neighbor and lifecycle
checks. Direct strict validation does not certify those later checks.

`diagnose_coherence_readiness` retains its existing checks and reports the
selected policy. `epi_active`/`vf_active` describe policy admission only;
`ready` is neither an existence test nor a full execution certificate. Warning
configuration changes advisories, not grammar or event selection. Selecting
`event_domain` requires removing threshold keys; keep that configuration with
the experiment. Evidence acquired under the default policy
retains that policy association. Zero form does not
waive initialization, and zero capacity permits this event without implying
unforced continuous motion.

On directed support, an arc `source -> receiver` is an incoming EN input: the
snapshot reads predecessors and source detection follows paths in that same
direction. Detection is optional telemetry and neither selects nor gates the
direct-neighbour numeric blend; its finite search can include more distant
ancestors. The represented affine Reception certificate remains restricted to
undirected support and therefore abstains on a directed stage.

Direct EN execution publishes its empty-source advisory during the pre-write
read, so treating warnings as errors aborts before the direct mutation. The
transactional two-phase stage defers that advisory until its result has been
validated; a warning promoted to an error then rolls the entire stage back.

`ExecutedGlyphStage` also seals its complete event, endpoint, certificate,
adjacent-flow, Mutation-decision and Reception-observation payload.
`OperatorEventExecutionResult` requires one intact stage for every committed
event, preserves event order, and binds both ZHIR and EN observation order to
`target_nodes`. A nested flow abstention remains recordable but cannot be
promoted into a flow or composition certificate.

Setting `include_stage_certificates=True` is also opt-in and implies flow
capture. `glyph_stage_evidence` then contains one `ExecutedGlyphStage` for every
accepted scheduled event. Pointwise AL/SHA/VAL/NUL/ZHIR/NAV stages reuse their
executor-owned frozen-proposal certificate; EN/RA reuse their executor-owned
all-target neighbour certificate. IL/OZ/UM/THOL/REMESH and any domain-rejected
certificate expose a specific abstention reason. Each successful stage record
binds the represented certificate to detached EPI snapshots captured around the
actual jump, derives normalized exact pre/post metric rays, and checks its
immediately adjacent positive-flow endpoints and metrics. A stage pressure
callback that changes EPI or any other non-pressure state rejects the schedule
and rolls back graph-owned state before stage evidence can be published.

`represented_epi_schedule_composition` returns an
`ObservedRepresentedEPIScheduleComposition` whenever stage capture was
requested. Its `operations` tuple contains one
`RepresentedEPIScheduleOperation` for every positive flow and every glyph in
chronological order, including explicit ineligibility reasons. Exact factors,
the common metric and their product are published only if the operation count
is complete, every operation has intact represented affine evidence, all node
orders match, consecutive observed EPI endpoints are exactly continuous, and
one normalized positive rational metric applies throughout. On success,
`represented_affine_composition_gain_certified` certifies that product and
`represented_map_global_disagreement_contraction_certified` reports whether it
is strictly below one. `runtime_schedule_global_gain_certified` is always
false. These properties do not identify a global executable binary64 map or
certify solver accuracy, refinement, full multichannel stability, future
schedules or repeated execution. The underlying flow certificate and the
operation/composition records seal their proof fields; wrapper and aggregate
properties revalidate those seals and fail closed if a factor or claim flag is
replaced.

<a id="operator-epi-growth-observation"></a>
### Signed growth from a completed operator schedule

`tnfr.operators.observe_operator_epi_growth(result)` reads an intact
`OperatorEventExecutionResult` produced with `include_stage_certificates=True`.
It re-admits the complete result and its operation endpoints, then returns a
typed observation of each retained node's EPI change. It executes no operator
and changes neither graph state nor Mutation history or occurrence policy.

The window is the schedule's positive-duration `(start_time,end_time]`, with
the initial EPI taken after every initial-time event and the final EPI after
every terminal-time event. All events at the initial time are excluded;
all terminal events are included in their actual execution order. The first
included operation supplies the right-side initial state. Excluded-event
captures may be absent; an available final excluded endpoint must match the
first included one. Available adjacent endpoints must agree, and every
included operation must retain the same ordered node population.
Changing edges alone need not invalidate this EPI balance.

The observation retains exact rational changes of the represented EPI values:
separate flow and glyph contributions, their signed sum, its growth rate over
the whole window, and the sum of absolute glyph changes. A cancelling
pair can have zero net growth and positive jump variation. Zero total flow
change does not establish that every flow contribution was zero. No jump is
assigned a duration. The denominator is the declared `exact_total_flow_duration`,
not subtraction of rounded binary64 absolute timestamps. Flow changes describe
the executed numerical intervals;
they are not certified continuous-law integrals or solver-error bounds.

Missing stage capture, missing included endpoints, population mismatch or
disconnected EPI boundaries yield explicit unavailability, never zero-filled
growth. A zero-duration schedule has no growth rate. An altered or malformed
execution record rejects before an observation can be accepted. Affine-energy
gain or common-metric certification is not required for this separate balance.

This is a passive source of type `operator_schedule_net_growth`. It supplies
no live graph-owner binding, grammar approval, threshold decision or event
consumption. Repeated reads remain observations. The separate atomic consumer
below produces its own live source; it cannot activate from this report.
Distinct window identifiers alone do not prevent reusing the same jump.
The [source comparison](../../theory/NATIVE_OPERATOR_DYNAMICS.md#operator-hybrid-growth-observation)
owns the mathematical scope and the distinction from continuous growth evidence.

<a id="operator-growth-mutation"></a>
### Mutation from a live operator-growth window

`execute_operator_growth_mutation(graph, schedule, targets, ...)` is an explicit
alternative to ordinary history-based Mutation. It runs the supplied complete
schedule with endpoint capture on its full initial population, then executes
the canonical atomic ZHIR stage on the requested nonempty unique tuple of nodes.
The returned `OperatorGrowthMutationDispatch` contains `source_result`, `growth`,
`targets` and `stage_result`. It is a past report, not reusable authorization.
No old result or observer report can be passed in place of source execution.

Each selected node must have an available exact signed net growth strictly above
the represented nonnegative `ZHIR_THRESHOLD_XI`, active capacity, its own prior
IL and recent destabilizer, and all remaining live grammar/preconditions. The
whole schedule `(start,end]` is the observation window; xi has EPI per runtime-
clock units. Exact rational rates decide crossing. In the distinct
`OperatorGrowthTriggerCertificate`, ordinary float rate fields are projections
and can round equal to xi even when the exact comparison passes. The source is
`operator_schedule_net_growth` and time basis `operator_schedule_time`;
`physical_time_resolved` identifies the declared runtime clock, not laboratory
validation. Continuous histories and the default Mutation trigger are unchanged.

Private admission exists only during this call and binds the actual live graph,
source, node and stage snapshot. Each target's exact
`_operator_growth_mutation_end` must be absent or a valid Fraction. Its next
start must be at least that end. After successful source and ZHIR execution the
watermark advances to the new exact end. This prevents reuse within this variant
with intact retained memory, including differently named overlapping windows.
It intentionally rejects all overlap; unrelated APIs and manually rewritten
ledgers remain outside the policy. A shared boundary is admitted.

Any source or Mutation failure restores the entire graph-owned transaction,
including source changes, runtime clock, grammar and watermarks. Callback effects
outside the graph are not rolled back. Post-source support, non-target state and
target non-phase coordinates are protected through the ZHIR stage. `context`,
`method`, `n_jobs` and `physical_flow_partitions` retain their event-executor
meaning; `mutation_kwargs` accepts only ordinary retained Mutation execution
options, not supplied evidence or fallback. Retained-member Mutation remains
history-based. The [theory](../../theory/NATIVE_OPERATOR_DYNAMICS.md#operator-hybrid-mutation-consumer)
owns the nonreuse proof, control predictions and remaining autonomous/collective
dependencies.

<a id="eligible-operator-growth-mutation"></a>
### Conditional Mutation at an explicit source opportunity

`execute_eligible_operator_growth_mutation(graph, schedule, candidates=None, ...)`
executes the supplied source once, then selects an ordered ZHIR target subset.
`None` uses the initial source population; an explicit candidate tuple must be
nonempty, unique and belong to that graph. The source still acts on its full
initial population. Keyword options have the same meaning as the strict consumer.

Each `OperatorGrowthMutationCandidate` retains its node, exact rate and threshold,
capacity and minimum, previous consumed end, grammar violation codes and reasons.
Its `selected` property means all declared eligibility predicates passed. The
`EligibleOperatorGrowthMutationDispatch` retains `source_result`, `growth`,
`candidates`, ordered `decisions`, `selected_targets` and optional `stage_result`.
`executed` reports a real committed ZHIR stage. These values are reports, not
reusable activating permissions or autonomous-selection certificates.

Valid noncrossing growth, inactive/below-floor capacity, inadmissible grammar
or overlap with an intact consumed window exclude that candidate. They cause
no fallback glyph. Malformed consumed inputs, unavailable source evidence and
corrupt receipts raise and restore the whole call. Shared definitive factor,
phase and stage checks still apply to every selected target; a selected action's
failure is not silently converted into abstention. Inactive action-specific
parameters are not certified by an empty selection.

If no target is selected, the completed source is preserved and no ZHIR stage
is invoked: no additional phase write, history increment, schedule bookkeeping
or watermark. With selected targets, source and atomic Mutation commit together;
every other node retains its entire post-source state. The strict
`execute_operator_growth_mutation` keeps its original all-requested-targets
contract. Both preserve ordinary history-based Mutation and native policies.
The [selection argument](../../theory/NATIVE_OPERATOR_DYNAMICS.md#operator-growth-conditional-selection)
defines this explicit policy and its remaining source-word/clock dependencies.

<a id="local-il-crossing-policy"></a>
### Retaining a local Coherence crossing until a joint Resonance

On a prepared, strictly admitted, phase-aligned unit pair,
`install_pressure_crossing_policy(graph, targets, request_below=cut)`
in [pressure_crossing](../../src/tnfr/operators/pressure_crossing.py)
enrolls the edge once. Installation starts with empty local records.
An exact pointwise Coherence (IL) stage records the target's source step
when its signed pressure crosses from at least the cut to positive pressure
below it. A low-to-low IL can carry that source. The consumer checks the
intervening local grammar history within its retained window. This path
assumes exclusive access, state-preserving observers and no external
pressure writes or refresh.

A normal exact two-target Resonance (RA) checks the pending sources at
completion. A form below the configured Dissonance (OZ) floor defers
dispatch. At an eligible completion, at least one pending member can
request the joint strict OZ. Both members participate. Only requesting
members spend a source step. The returned network-stage result describes
the RA. Inspect the local `pending_pressure_crossing` and
`last_consumed_pressure_crossing` records and the actual OZ history to
identify the sibling action. Failure of the OZ transaction restores the
sources and its graph writes while retaining the completed RA. Use one
dispatcher on the enrolled edge. The explicit level-vote entry points
reject mixing the two policies before committing another stage.
The [prepared comparison](../../theory/EMISSION_EPISODES.md#retained-il-pressure-crossing)
documents the initial pressures, opportunity and stopping boundary.

<a id="dissonance-arrival-decision"></a>
### A receiver decision on a committed Dissonance arrival

`execute_dissonance_arrival_decision(graph, source, receiver, *, propagate_to_network=True)`
offers the source one default-selector reading from freshly measured Sense
Index. An OZ proposal runs a strict, frequency-weighted singleton stage.
A contribution from that successful stage to the named receiver opens one
receiver selection. When the Transition validator and live grammar admit
the proposed NAV, the direct Transition glyph executes. Other proposals are recorded and end the
respective offer. The caller supplies the initial opportunity and owns
the graph throughout the call.

The returned record distinguishes source proposal, committed source
stage, matching arrival, receiver proposal and applied receiver action.
The singleton stage uses `require_exact_operator=True` and
`capture_contributions=True`. Its result then exposes the frozen
`dissonance_contributions` from that commit. Capture defaults to off.
Reading the result again has no execution effect. Older identical
arrivals at the same structural time cannot open a receiver decision.
Each selector measures a detached population snapshot. Both decisions
leave population waiting counts and structural time unchanged. This
entry point requires strict operator preconditions and enabled grammar
in raise mode. A receiver rejection or dispatch failure preserves the
source commit and rolls back any graph-owned receiver dispatch effects. See the
[matched-pressure comparison](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#fresh-dissonance-receiver-opportunity)
for how to distinguish a receiver action from a potential selector answer.

<a id="batch-arrival-recipient-action"></a>
### One recipient decision at the end of a native batch

`execute_batch_arrival_decision(graph, *, propagate_to_network=True, decision_trace=None)`
in `tnfr.operators` measures population Si and starts one native batch.
Supply a graph with its own native history, the built-in default selector,
strict operator preconditions and enabled grammar in raise mode. Native
waits and live admission govern its ordered dispatches.
Each selected and admitted OZ uses an exact strict singleton
stage with contribution capture and frequency-weighted transport. Setting
`propagate_to_network=False` keeps its local action. The optional native
decision trace covers this batch. Use the returned record for the closing
decision. The graph is exclusively owned for the duration of the call.

Only fresh contributions from this successfully completed batch can open
the decision. One distinct recipient gets one default-selector reading
on a fresh detached snapshot of the population. Multiple contributions
to the same recipient still give it one opportunity. Zero or multiple
distinct recipients end the call without a local reading. The receiver
can execute the directly registered NAV or RA after its own precondition
and live grammar checks. Another proposal is recorded as an abstention.
The closing action updates local operator history and leaves the batch
waiting counts and model time at their post-batch values.

The regular batch retains its sequential commit boundaries. If it fails,
its committed prefix survives and the closure is unavailable. A closing
dispatch failure propagates after restoring its transaction to the
post-batch cut. Reading the returned contributions or an existing inbox
has no execution effect. This law gives the caller one initial opportunity
and consumes its fresh delivery evidence inside that call. See the
[matched fresh and stored receipts](../../theory/EMISSION_EPISODES.md#batch-arrival-recipient-action).

<a id="emission-dissonance-floor"></a>
### A source decision on the first upward form-floor crossing

`execute_emission_to_dissonance_floor(graph, source, receiver, *, horizon)`
in `tnfr.operators` runs one held Emission (AL) on the two named nodes.
Both must have positive form rates. Other nodes must have stationary
form rows. The source must begin strictly below the configured signed
Dissonance (OZ) floor. The caller supplies the graph, the roles, a
positive duration limit and exclusive access throughout the invocation.

The call stops at the earlier of the source's first hit and the horizon.
It compares a rational horizon exactly before converting the selected
duration to binary64. Rounding a short horizon up to a hit would create
a source decision outside the requested interval.
An exact hit at the horizon opens the [arrival decision](#dissonance-arrival-decision).
A horizon reached below the floor ends the episode without a selector
visit. The executor checks the represented elapsed time, absolute clock
and source form against the held affine row. The attained endpoint and
the real AL episode must agree before any decision can run. This entry
point requires hard clipping. Each moving row's calculated form must
stay within the chart maximum and strictly below the AL latent ceiling.
With soft clipping, agreement at two endpoints alone cannot establish
an unprojected affine path between them.

The result retains the episode, the represented floor, the calculated
first-hit delay and the optional decision. A delay beyond the horizon
is a prediction conditional on continued holding. An AL admission or
verification failure restores entry. A later OZ refusal retains the
completed AL. A NAV refusal also retains the source's committed OZ.
The [two-arm comparison](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#emission-dissonance-floor-crossing)
specifies the observable words and times.

<a id="competing-emission-dissonance-floor"></a>
### First decision among two emitting nodes

`execute_competing_emission_to_dissonance_floor(graph, node_a, node_b, *, horizon)`
in `tnfr.operators` gives both named nodes the [same signed floor](#emission-dissonance-floor).
Each must start strictly below it with a positive held rate. The call
compares both crossing delays as exact rationals. Equal delays raise
before any writes, even when the tie lies beyond the horizon. A unique
first hit at or before the horizon gives that node one source offer.
The other emitter can receive a decision only through a fresh OZ delivery.
If the first hit lies beyond the horizon, AL completes with no source offer.

The result associates its two delays with the episode's targets in
argument order. `source` identifies the node that actually reached the
floor first within the interval. On a horizon-only return both
`source` and `decision` are `None`. Both observed endpoints must agree
with their held rows before either selector runs. The verified AL, the
source OZ and the receiver NAV retain separate commit boundaries.
The [comparison](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#competing-emission-floor-crossing)
shows how to distinguish a winning node's proposal from its executed word.

<a id="competing-emission-resonance"></a>
### Resonance selected by the first emitter

`execute_competing_emission_with_resonance(graph, node_a, node_b, *, horizon, resume_on_reset=False, reset_reception_policy=None)`
in `tnfr.operators` extends the [first-crossing rule](#competing-emission-dissonance-floor).
The caller supplies the two AL targets and owns the graph throughout the call.
If the winner's measured proposal is Resonance (RA), the executor applies
one strict neighbor stage to that node at the crossing clock. The stage
checks grammar and live preconditions on the completed AL state. U3 selects
the phase-compatible neighbors whose forms enter the RA update. A refused
or failed RA leaves the verified AL and its clock in place.

The result's `crossing` holds the original decision. Its `resonance` field
holds the completed RA stage, or `None` for any other outcome, including a
horizon-only stop and an OZ delivery. Reading either field is passive.
The stage result records the glyph, schedule and processed-node count.
The [phase-swap comparison](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#selected-resonance-floor-return)
reads the accepted neighbor from the actual proposal and checks its form
against the committed RA metrics.

With `resume_on_reset=True`, a completed RA that moves its emitter
from the signed floor to strictly below it can initiate one further
held AL. The executor reuses the completed AL's targets and the
unspent part of the original horizon. It admits the episode on the
live post-RA state. Its `continuation` field holds this completed AL.
The field is `None` when the switch is off, time is exhausted or the
reset did not occur. A rejected continuation preserves the completed
crossing and RA. The switch requires a boolean. An interior passage
during the continuation produces no further visit or decision.
[Triangle experiment](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#triangle-resonance-emission-renewal)

Alternatively, supply a `ReceptionCompatibilityPolicy` in
`reset_reception_policy`. Immediately after a fresh RA reset, the
executor evaluates each distinct outgoing neighbour's incoming EN source
selection. Exactly one neighbour must accept the winner, and that
neighbour must select it alone. Only then does the executor offer one
strict Reception there at the same clock, including a hit at the horizon.
The result's `reception` holds the completed dispatch or `None` in
the absence of delivery. A refused EN preserves the crossing and RA.
The policy and `resume_on_reset=True` are mutually exclusive. The
returned report is passive. [Addressed Reception study](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#triangle-addressed-reception)

<a id="emission-floor-visit"></a>
### A later floor crossing can open one native visit

`tnfr.operators.execute_emission_to_floor_visit(graph, *, horizon)`
starts a supplied two-target held Emission (AL) on a closed unit pair.
Both nodes start strictly below the signed floor with positive held
rates on the hard form chart. Use the builtin default selector, separate
graph-owned AL and EN wait dictionaries, strict preconditions, enabled
grammar in raise mode and exclusive graph access. The exact affine
delays are returned in graph order.

The horizon limits how long the episode can run. A unique first hit
ends AL and opens one native visit at that clock, including when the
hit equals the horizon. An earlier cutoff ends AL alone. Both the
elapsed time and absolute endpoint clock must be exactly representable.
The winning row must attain the floor exactly at a hit. A row still
below the floor may round only while its actual Euler endpoint remains
strictly below it. Ties and ambiguous rounded endpoints reject before
AL. The [original paired crossing](#competing-emission-dissonance-floor)
continues to require exact endpoints for both competing rows.

The result holds `episode`, `exact_floor`, `exact_crossing_delays`,
`source` and the ordered tuple of native `decisions`. At an early cutoff
`source` is `None` and the tuple is empty. At a hit the ordinary batch
increments the waits and selects from the live memory and stored Sense
Indices. The member reaching the floor can differ from the member due
for AL. A native rejection preserves the verified episode and any earlier
native returns in graph order. Reading the result offers no further visit.
[Comparison from acquired waits](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#positive-time-floor-visit)

<a id="resonance-local-opportunity"></a>
### A local Emission wait from a completed Resonance

`tnfr.operators.execute_resonance_local_opportunity(graph, *, horizon)`
offers the two members of a closed unit pair a [first-crossing Emission
episode](#competing-emission-resonance) under exclusive graph access. A
unique first hit may select and complete Resonance (RA) at either member.
On that return the call increments the winner's Emission (AL) wait once
if the new value is at most `AL_MAX_LAG`. It leaves the other member's
AL wait, both Reception (EN) waits and the structural clock at the
post-crossing values. The [research comparison](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#resonance-local-opportunity)
owns this proposed counting law and its scope.

Supply the builtin default selector, strict grammar in raise mode and
separate graph-owned AL and EN counter dictionaries. A missing member
entry in either dictionary denotes zero. The result reports the
underlying crossing and the credited `owner`. A cutoff before a hit
or a different selected glyph yields `owner=None`. Equal delays reject
before the initial episode. If the winner's next count exceeds its limit,
the completed AL and RA remain committed and the local increment is
refused. Reading the result is passive. A separate call to the native
batch supplies each subsequent joint visit.

<a id="resonance-waiting-emission"></a>
### One native waiting visit after a committed Resonance

`tnfr.operators.execute_resonance_waiting_emission(graph, *, horizon)`
uses the stored node order of a simple undirected unit pair. The caller
supplies the initial held Emission (AL) and exclusive access. The horizon
bounds the [first crossing](#competing-emission-resonance). If its last
member wins and executes Resonance (RA), the call offers the pair one
[native waiting visit](#a-native-waiting-emission-on-the-last-member-of-a-pair)
at that clock. An intact builtin default selector and the waiting entry's
grammar and memory conditions apply to the visit. The first member's RA,
other glyphs and a stop before a hit return without a visit.

The executor measures both sense indices on the post-RA state and
publishes the two readings together before native selection. The first
member acts at the visit clock. A waiting request on the last member
must pass grammar and held-AL admission on the resulting state. The
configured gain and live rate determine how long a completed AL lasts,
which can take the final clock beyond the initial horizon. An error
during the diagnostic refresh retains the committed crossing and RA.
A terminal refusal retains the peer action and the incremented visit
counts at the same clock.

On success, `crossing` records the initial crossing and its optional
RA, and `emission` holds the completed waiting episode. A return that
opens no visit has `emission=None`. Reading the result is passive. The
[paired comparison](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#resonance-waiting-emission)
shows how to distinguish a requested episode from a completed one.

### Native Resonance and entry into Reception compatibility

`execute_native_emission_with_reception_crossing(graph, policy, duration=...)`
in `tnfr.operators` runs the held AL window on a simple two-node undirected
unit edge. Supply a `ReceptionCompatibilityPolicy` and configure the native
episode-interior selector and strict admission as for the corresponding
Emission window. The call identifies the receiver through the actual
local RA and sole edge. A newly compatible source can open one strict EN
after the native RA/IL batch. An already compatible source, a different
peer action, or a supplementary Mutation cannot open that response.

The returned `window` describes the completed ordinary window and its
Mutation decision. `reason` and the optional `reception` describe the
separate peer response. A rejected EN retains the completed window.
Successful staged EN updates the peer's own glyph history; a changed EPI
invalidates its old physical samples. Native waiting counters reflect the
native batch alone. The [derivation and controls](../../theory/EMISSION_EPISODES.md#native-reception-crossing)
specify the timing, evidence and limits of this opt-in rule.

`execute_native_reception_return(graph, policy, initial_duration=...)` in
`tnfr.operators` offers the same pair one initial window. If the native
batch opens an EN that lowers the receiver's EPI, this opt-in rule uses
the EN stage's own pre-jump reading as the return level. A positive
held rate determines the delay. The binary64 clock must represent both
the delay and the absolute endpoint exactly, and AL must be admissible
for both members. The call refreshes Si before each attempted window.
With the default `recovery_action="native"` the ordinary native machinery
handles the endpoint.

The result exposes `first`, optional `continuation` and `reason`.
On success `duration` is measured from the end of the first window.
The return level is local to this invocation. The public entry point
accepts neither a previous dispatch nor a second duration. Missing or
non-downward EN and unrepresentable timing leave one completed window.
A strict second-window refusal propagates and restores the state just
after the first. The [timing derivation](../../theory/EMISSION_EPISODES.md#reception-return-timing)
specifies which clock and endpoint the rule uses.

With `receive_changed_resonance=True`, the recovery window can also open
one EN at the original receiver while its unit edge stays eligible. The
original donor must actually return a locally selected RA that changes
its represented signed scalar EPI. The call keeps the change only until
completion of the native RA/IL batch, verifies the donor and lets the
receiver read its current form on the edge under the ordinary strict EN
contract. A successful delivery sets `continuation.reason` to
`"changed_resonance"`. The top-level reason is still `"returned"`.
An eligible form-preserving RA yields `"already_compatible"`. The default
is `False`. The first window always uses the crossing rule. The option
adds no later window, waiting count or elapsed time. A failure during
delivery uses the second window's existing rollback boundary.
[Derivation and matched controls](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#changed-form-on-compatible-edge).

With `recovery_action="observe"`, the authenticated return AL ends before
either member's second native decision. With `recovery_action="receive"`,
the same endpoint opens one strict EN on the receiver identified by the
first EN. Its original donor must still be the unique compatible source.
These modes return `reason="returned"` and the actual `recovery_episode`
on success, with `continuation=None`. Only the receiving mode also returns
a committed `recovery_reception`. A change of form invalidates the receiver's
old physical samples. Neither mode rearms the rule. Combining either with
`receive_changed_resonance=True` raises before the first window. Second-stage
failures restore the completed first window.
[Recovery comparison](../../theory/nodal/OPERATOR_PULSE_CLOSURE.md#direct-reception-at-recovery)

### A native waiting Emission on the last member of a pair

`tnfr.operators.execute_native_waiting_emission(graph, *, method=None, n_jobs=1)`
offers one visit to a simple undirected unit pair, in the graph's node order
(B, A). It returns an `EmissionEpisodeResult`. The entry requires exclusive
access, a builtin native selector, enabled canonical grammar in `raise` mode
and separate builtin dictionaries for the two waiting counters.

B executes its ordinary turn at the entry clock. A must then have a native
waiting request for Emission (AL) and pass live grammar admission. After B,
A's configured gain divided by its positive held rate gives the duration.
Both the duration and the absolute endpoint must be exactly representable.
B's form row must be stationary and the whole interval must fit the
strict, unprojected AL chart. The caller supplies no duration or target.

Success advances the clock, appends one AL to A's word, counts one activation
in its lineage and consumes the native wait. If the last turn refuses, B's
returned action and the advanced visit counts remain at the entry clock.
An earlier failure in B follows ordinary native execution. Another call
offers a new visit and reads the current counters. The
[paired controls](../../theory/EMISSION_EPISODES.md#native-waiting-emission)
compare both boundaries with the ordinary point-action batch.

<a id="scale-stage-configuration"></a>
### Scale-stage configuration and strict policies

VAL/NUL direct and all-target stages reuse the
[same scale proposal](../../src/tnfr/operators/_scale_operator_kernel.py).
`EDGE_AWARE_ENABLED` must be a Boolean; truthy strings and numeric flags
reject. With form scaling active, the shared clip-policy resolver admits
finite ordered EPI bounds, a supported `CLIP_MODE` and positive finite
`CLIP_SOFT_K` (also required by that policy in hard mode). Invalid modes
do not fall back to hard projection. Direct, atomic and pointwise-certificate
paths consume the configured soft steepness through the same proposal.

The disabled numerical form branch does not validate or use inactive clipping
inputs.
This does not broaden public execution: its existing scalar EPI preflight
still applies. Other operators' clipping adapters have their own contracts.
An atomic scale rejection restores graph-owned state; a public single-node
call does not gain a general transaction promise from these validations.

When strict VAL/NUL preconditions are enabled, consumed policy thresholds
must be finite, non-Boolean real scalars. Invalid authoritative state does
not fall through to another alias. `VAL_CHECK_NETWORK_CAPACITY` is a Boolean;
its active `VAL_MAX_NETWORK_SIZE` is a nonnegative, non-Boolean integer.
NUL's density proxy is also checked for representable finite output. These
are supplied admission policies, not universal safety, storage-reduction or
identity theorems. The retired [complete action analysis](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_FORM_CAPACITY_ACTION.md) addressed the separate refreshed-law and collective maintenance questions.

### Capacity rails at the write boundary

`VF_MIN` and `VF_MAX` are a policy of the configured clock. The nodal
equation bounds capacity from below alone, and scaling every capacity by one
factor is a change of clock, so neither rail is a derived constant
([foundations](../../theory/NODAL_PARAMETER_FOUNDATIONS.md)). One
[owner](../../src/tnfr/operators/_capacity_rails.py) applies that policy
where an operator writes capacity. From a capacity inside the rails,
Resonance, Expansion, Contraction, Silence, Transition and the birth of a
Self-organization child propose a capacity inside the rails: a proposal
beyond a rail is the rail. The direct glyph, the public operator and the
atomic stage share each proposal, so they agree. The clamp of the general
runtime after a step then changes nothing that an operator wrote, and the
capacity invariant reports nothing.

The applied capacity ratio can therefore be smaller than the configured
factor. Contraction divides the stored pressure by the ratio it applied,
which keeps its stored-pressure product. Expansion scales form by its own
edge-aware policy, whatever the capacity rail did.

A capacity outside the rails is outside the admitted interval. An operator
then keeps its arithmetic, the runtime clamp projects the value and the
capacity invariant reports it. A present invalid rail rejects the
operation. An infinite `VF_MAX` declares that there is no ceiling. The
registered ceiling is a number in the configured time unit: a model on
another clock declares its own rails. The
[tests](../../tests/operators/test_capacity_rails.py) hold these statements
on both paths.

### Retained primitive context reconstruction

The research-only retired [recorded-state reader/writer](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/src/tnfr/research/retained_graph_state.py) rebuilt a fresh preparation from recorded inputs, with typed node identifiers, bounded histories and explicit cache omissions. It was neither an authenticated execution history nor a general checkpoint API, and no reader of the tree applies its admission rules.

Subsequent words still use the shared sequence context, live grammar and
physical preconditions. A reconstructed source's outstanding U2 debt is not
erased. Canonical U6 consumes separately acquired before/after potential
snapshots, not the sequence validator's return value. The
retired [directional study](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_DIRECTIONAL_MAINTENANCE.md) illustrated these distinct obligations under one selected complete law.

### One event and REMESH cycle

[`execute_event_remesh_cycle`](../../src/tnfr/operators/event_remesh_runtime.py)
composes one such schedule with exactly one canonical pre-REMESH `_epi_hist`
sample and one separately invoked delayed map. The outer transaction rejects
ordered node-support changes or schedule-owned delayed-history writes. It also
binds the immutable schedule result to the live event log and freezes the
endpoint clock, phase, pressure-hook identity and deterministic REMESH controls.
Edges may change during the schedule; the EPI-only delayed map and its ON_REMESH
observers are read-only over all graph-owned state, including the resulting
topology, metadata, histories and stored non-EPI aliases. Capturable state
reachable through a graph-owned observer is therefore restored on failure.

The supplied metric is materialized once, exposed even for the uniform default,
and reused for cycle-level weighted EPI observations and optional REMESH
evidence. Legacy REMESH metadata retains unweighted summaries. Exact means,
drifts and disagreements remain authoritative; an unrepresentable binary64
display is `None`. Capacity vectors, pressure vectors, schedule refreshes and
the optional post-REMESH pressure callback remain distinct. The latter runs
only when REMESH applies and is counted only after returning. Delay `tau` reads
`_epi_hist[-(tau + 1)]`, with no post-jump delayed-history duplicate. A committed
jump separately records its same-time `epi_time_history` endpoint for Mutation.
The cycle forwards `include_flow_certificates` and
`include_stage_certificates`, preserving the resulting interval, glyph and
represented finite-schedule records inside `event_execution`. The delayed
REMESH operation remains separate and its one-step evidence is never a factor
in `represented_epi_schedule_composition`. The cycle does not certify a global
binary64 runtime gain or repeated stability with evolving history. Capturable
graph-reachable callback and integrator state is covered by the transaction;
their emitted I/O or warnings and external-only resources or aliases are not.
The optional `physical_flow_partitions` iterable is materialized once inside
the cycle's outer graph transaction and that exact tuple is forwarded unchanged
to `execute_operator_event_schedule`. Iterator failure aborts and restores the
graph, and a stateful iterable cannot define a second partition plan; its own
external-only state is not graph rollback state.

Each successful cycle also returns a sealed
[`RemeshHistoryTransitionObservation`](../../src/tnfr/operators/event_remesh_runtime.py).
Writing `M=history_maxlen`, `H_in` for the exact represented incoming rows and
`x_pre` for the exact pre-REMESH EPI vector, its decisive identity is
`H_out = tail_M(tail_M(H_in) || (x_pre,))`. It records container rebuild and
truncation, append eviction, and the vectors at
`H_out[-(tau_local + 1)]` and `H_out[-(tau_global + 1)]` independently. Either
lag can therefore be unavailable while the other is present. Its proof seal,
and the enclosing `EventRemeshCycleResult` seal, fail closed after replacement
or nested evidence mutation.

### Recorded and causal cycle sequences

[`compose_event_remesh_cycle_observations`](../../src/tnfr/operators/event_remesh_sequence.py)
is a pure observer over at least two sealed cycle results supplied in caller
order. It returns an `ObservedEventRemeshCycleSequence` containing one sealed
`EventRemeshCycleBoundaryObservation` per adjacent supplied pair. A passing
boundary requires intact individually atomic cycles, ordered node support, exact
schedule end/start time, post-REMESH/pre-schedule EPI, complete outgoing/incoming
REMESH history, capacity, post-refresh/pre-schedule pressure and phase equality.
When an applied left REMESH changed EPI, the observer additionally requires one
completed explicitly requested post-REMESH pressure callback. Callback
completion is operational evidence; it does not certify the constitutive
identity `DeltaNFR = -L_rw EPI`.

`cycle_indices` are zero-based local ordinals assigned by the composer, not
runtime call identifiers. Reusing the identical result object at two positions
is rejected as a self-pairing guard. Distinct value-equal copies remain
admissible, so neither that guard nor exact boundary equality proves causal
ordering, consecutive calls or shared-graph execution provenance.

The sequence records each exact raw metric vector and its normalized positive
rational ray. `raw_metric_weights_equal` requires the original vectors to be
identical; `exact_common_normalized_metric_ray` also admits exact proportional
vectors, which share disagreement geometry while using different raw energy
scales. `nested_schedule_metric_alignment` is tri-state per cycle and compares
an available nested `ObservedRepresentedEPIScheduleComposition` metric with
that cycle's ray; absence of a nested metric remains `None`. This alignment is
not silently substituted for recorded boundary continuity.
`exact_recorded_boundary_continuity_certified` checks the sealed adjacent-state
conditions without requiring a common metric. The stronger
`exact_common_metric_cycle_sequence_certified` additionally requires one exact
normalized ray and `True` alignment for every nested schedule; exact equality
of raw metric vectors is not a condition. A `None` or `False` alignment blocks
only this stronger result, not exact recorded-boundary continuity.
`schedule_compositions` and `remesh_results` preserve both evidence families
without combining their gain claims.

No sequence field multiplies schedule and REMESH gains or certifies
evolving-history REMESH gain or repetition, a runtime-global gain,
whole-sequence atomicity across separate calls, full graph-state or
grammar-history continuity, solver accuracy, shared graph provenance, or a
future-cycle theorem. A concrete obstruction uses lag one and `alpha=1`:
starting from EPI `(2, 0)` with delayed row `(0, 2)`, two empty-schedule cycles
produce `(0, 2)` and then `(2, 0)`. Both one-step REMESH records have zero
current-state coefficient, so multiplying those fixed-history factors would
contradict the observed alternating history.

[`execute_event_remesh_cycle_sequence`](../../src/tnfr/operators/event_remesh_causal_runtime.py)
is the graph-mutating finite causal wrapper. Each
`EventRemeshCycleExecutionSpec` declares one cycle invocation. The executor
runs the specs in order on one graph under one outer graph transaction and
returns an `ExecutedEventRemeshCycleSequence`. Every sealed
`CausalEventRemeshCycleReceipt` binds a zero-based execution ordinal, the exact
spec object and the resulting `EventRemeshCycleResult`; in particular, the
cycle's executed schedule is the schedule carried by that spec. The enclosing
result always retains the ordinary `ObservedEventRemeshCycleSequence`. The
default `require_runtime_telescope=True` additionally requires and retains its
compatible `RuntimeRemeshScheduleSequenceObservation`. With
`require_runtime_telescope=False`, `runtime_telescope` is always exactly `None`;
this lets a word without one common affine schedule metric still produce sealed
causal evidence, and `exact_finite_energy_telescope_certified` is false. The flag and the
optional object are both proof-bound.

The new positive claim is restricted to same-invocation causal order, common
graph identity and finite graph-owned atomicity. Failure anywhere in the
declared block restores the outer graph transaction. This does not compose a
global executable schedule/REMESH gain, certify solver accuracy/order or mesh
convergence, or establish repeated or future stability. Emitted I/O, warnings,
external resources and aliases reachable only outside the graph remain outside
rollback. Caller-ordered results passed directly to either underlying observer
still have no causal provenance.

### Finite causal block margins

[`observe_executed_event_remesh_block_margin`](../../src/tnfr/physics/runtime_remesh_schedule_block_margin.py)
accepts only an intact `ExecutedEventRemeshCycleSequence` with the compatible
runtime telescope present. Optional
`start_boundary` and `boundary_count` select one nonempty contiguous block of
its identity-bound runtime telescope. The sealed
`RuntimeRemeshScheduleBlockMarginObservation` retains those exact boundary
objects and verifies

```text
D_block = V_before - V_after = K_block + S_block,
S_block >= 0.
```

Here `K_block` is the sum of the gain-based energy-drop lower bounds and
`S_block` is the sum of represented-schedule slacks. For `V_before > 0`, the
stored normalized diagnostics are
`kappa = K_block / V_before`, the observed fraction `D_block / V_before`, and
the endpoint gain upper bound `1 - kappa`. They are `None` at zero initial
energy. `positive_normalized_block_margin_certified` means only that this
recorded block has `K_block > 0`; it is not uniform class coercivity.

No positive absolute lower bound can be uniform across equilibrium and
amplitude-scaled copies because the quadratic energy and drop scale to zero.
The remaining runtime-promotion target is a uniform positive normalized block
margin on a declared forward-invariant executor class plus a finite runtime
intrablock prefix bound. Neither target, repeated/future runtime stability, a
runtime-global gain, solver accuracy/order, mesh convergence nor full TNFR
stability is certified by this finite observer. The separate exact-model
analogue below proves both bounds conditionally from a common schedule gain.

### Refinement and reversible diffusion references

[`observe_event_remesh_three_mesh_refinement`](../../src/tnfr/physics/event_remesh_refinement.py)
is a pure observer over three already committed `EventRemeshCycleResult`
objects. Every positive interval must have physical partition evidence, and
the intermediate boundary sets must strictly contain the coarse sets while the
fine sets strictly contain the intermediate sets. The observer rejects an
incompatible schedule, ordered full support, initial EPI/capacity/phase/pressure,
captured effective conductance, normalized cycle metric, executor/integrator or
pressure-callback metadata, incoming REMESH history, or REMESH configuration.
The observer and its six record types are re-exported by the curated
`tnfr.physics` facade and remain available from their defining
`tnfr.physics.event_remesh_refinement` submodule.

The returned `EventRemeshThreeMeshRefinementObservation` retains the three cycle
and schedule-composition objects and their separate delayed REMESH results. Its
checkpoint records cover pre-schedule EPI, every physical boundary,
pre-REMESH EPI and post-REMESH EPI. Pairwise
`EventRemeshPersistentEPIError` records report exact represented component
errors and the exact `L_inf` error on persistent node identifiers at every
coarser checkpoint. ZHIR comparison is available whenever intact
`ExecutedEventLocalZHIRPhysicalPrejumpObservation` records exist for all three
runs. Optional `zhir_xi` validates that their executed thresholds match the
supplied value; omitting it does not request an abstention.
Per-parent modal factors are available only where all runs expose one identical
ordered support, capacity/conductance generator and modal spectrum.

`three_mesh_observation_certified` means that the finite inputs, strict nesting,
compatibility checks and proof seals are intact. The separate
`intermediate_fine_error_decreases_at_coarse_checkpoints` property reports a
finite non-increase with at least one strict decrease; neither property proves
solver accuracy or order, mesh convergence, Lyapunov decrease, runtime-global
gain, a combined schedule/REMESH gain, whole-three-mesh atomicity or future
behavior. `complete_reference_problem_certified` and
`epi_differences_attributable_only_to_mesh_certified` are always false: detached
cycle artifacts do not retain the complete pre-schedule graph namespace,
callback closure or RNG state, node metadata, or sub-EPI state.

[`certify_reversible_single_eigenmode_euler_reference`](../../src/tnfr/physics/reversible_eigenmode_reference.py)
is the pure exact-rational reference API for one mode of a general reversible
pure-EPI generator. It accepts ordered `Fraction` sequences only. The
conductance must be square, symmetric, nonnegative and zero-diagonal, with at
least two nodes and connected positive support; every capacity must be
positive. From `d_i=sum_j W_ij` it derives
`A=diag(nu_f)(I-D^-1 W)`, `H=diag(d_i/nu_i)`, the `H`-weighted mean, and the
centered initial field. That field must be nonzero and satisfy the exact
rational identity `A*v=mu*v` for one `mu>0`; mixed modes are rejected rather
than projected.

Every supplied partition must be positive, have the same exact duration `T`
and satisfy `0 < mu*h < 1`. Successive partitions, when present, must form a
strict proper-subdivision chain. The sealed
`ReversibleSingleEigenmodeEulerReferenceCertificate` retains the exact
generator and metric, modal residual, rational enclosure of `exp(-mu*T)`,
Euler products and endpoints, and factor, `L_inf` and `H`-error-energy bounds.
One partition certifies the theorem but has no observed pairwise subdivision;
with at least two partitions the separate strict-improvement property verifies
every declared refinement. For fixed data and an admissible family with
`h_max -> 0`, the certificate exposes the conditional exact-real convergence
theorem. Its binary64-asymptotic, mixed-mode, directed/nonreversible,
changing-generator, glyph/REMESH, solver-order and full-TNFR scope properties
remain false. Direct mutation and inconsistent private resealing fail closed.

The rational exponential implementation requires `mu*T <= 4096` solely to
cap the integer-power exponent used by the enclosure. It places no bound on the
total bit size of arbitrary `Fraction` inputs or derived rational values. The
function and result class are re-exported from `tnfr.physics`, and the complete
typed surface is declared by
[`reversible_eigenmode_reference.pyi`](../../src/tnfr/physics/reversible_eigenmode_reference.pyi).
The theorem and proof are centralized in
[`TNFR_DIFFUSION_STABILITY_THEOREM.md`](../../theory/TNFR_DIFFUSION_STABILITY_THEOREM.md#exact-reversible-single-eigenmode-euler-reference-theorem).
The public nonregular-`P3` construction is
[`167_reversible_eigenmode_reference.py`](../../examples/02_physics_regimes/167_reversible_eigenmode_reference.py).

[`observe_executed_reversible_single_eigenmode_euler_reference`](../../src/tnfr/physics/runtime_eigenmode_reference.py)
is the finite executor-binding API for that exact theorem. It accepts a
nonempty ordered iterable of intact
`ExecutedPressureRefreshedFlowPartition` records. Every record must expose the
same ordered support, rationalized conductance, positive capacity, exact initial
EPI and total duration; every physical boundary must carry canonical binary64
pure-EPI pressure, and every segment must identify the trusted held-pressure
Euler replay. Every segment must satisfy `0 < mu*h < 1`, and multiple inputs
must form a strict proper-subdivision chain. The adapter derives the exact
reference certificate from those runtime inputs. It does not accept an
independently supplied reference.

For each segment, the sealed
`ExecutedReversibleSingleEigenmodeEulerPartitionObservation` stores

```text
rho_j     = p64_j - (-L_rw z_j),
eta_j     = z_(j+1) - z_j - h_j diag(nu_f) p64_j,
epsilon_j = h_j diag(nu_f) rho_j + eta_j.
```

All displayed binary64 values are interpreted as exact `Fraction` values in
these identities. The adapter verifies
`z_(j+1)=(I-h_j A)z_j+epsilon_j` and propagates endpoint defects with the full
matrix recurrence
`r_(j+1)=(I-h_j A)r_j+epsilon_j`. This full propagation is required because
`rho_j`, `eta_j` and `epsilon_j` need not remain in the reference eigenmode.
The row also retains rational signed coordinate enclosures for the
runtime-minus-continuous endpoint and exact `L_inf` and `H`-error-energy lower
and upper bounds. Exact-affine-map identification is reported independently;
it is not required when the measured represented residuals are nonzero.

The enclosing
`ExecutedReversibleSingleEigenmodeEulerReferenceObservation` binds the rows to
one internally derived exact reference and revalidates their nested execution
evidence. Its certification means only a finite offline binding of individually
executor-certified partitions. Binary64 asymptotic convergence, runtime mesh
convergence, solver accuracy/order, common causal provenance among the supplied
executions, glyph/REMESH dynamics, repeated behavior and future/full TNFR
stability remain false. Both record classes and the observer are re-exported
from `tnfr.physics`; the typed surface is declared by
[`runtime_eigenmode_reference.pyi`](../../src/tnfr/physics/runtime_eigenmode_reference.pyi).
Example
[`168_runtime_reversible_eigenmode_reference.py`](../../examples/02_physics_regimes/168_runtime_reversible_eigenmode_reference.py)
exercises the public API on three independently executed nonregular-`P3`
partitions.

[`observe_p2_event_remesh_reference_family`](../../src/tnfr/physics/event_remesh_reference.py)
promotes exactly one compatible finite family beyond that generic observation.
It accepts three intact coarse, intermediate and fine cycle results and binds
the generic refinement record to an executor-linked runtime REMESH bridge for
each mesh. It extracts the three physical partitions, invokes the common
runtime eigenmode observer once, and requires each returned row to identify an
exact affine map with zero `rho`, `eta`, `epsilon` and endpoint defect before
applying its stronger P2/REMESH claims. The accepted domain is an event-free
effective two-node path with a
nonuniform initial mode, homogeneous positive capacity, fixed positive
conductance, pure-EPI pressure refreshed at every boundary, and exact
represented Euler segments satisfying `0 < lambda*h < 1`. Both refinements
must be proper positive subdivisions. REMESH must use unit local/global delays,
the exact initial field as its delayed row, and hard clipping on one common
nonempty scalar interval. The exact rational exponential enclosure is limited
to `lambda*T <= 4096` to cap its integer-power exponent. This cutoff does not
bound the bit size of arbitrary `Fraction` inputs.

Each `P2EventRemeshMeshReferenceObservation` retains the exact Euler factor,
the rational continuous-factor interval, both finite-mesh error bounds, the
ideal `beta=(1-alpha)^2` REMESH error scaling, the signed runtime residual and
the resulting `L_inf` runtime error bound. The enclosing
`P2EventRemeshReferenceFamilyObservation` verifies the two strict subdivision
improvements and binds all three rows to one reference problem. Its explicit
false-scope properties withhold solver order, generic mesh convergence,
binary64 asymptotic convergence, arbitrary glyph or mixed-mode dynamics, soft
clipping, changing support or metric, repeated runtime stability and future
behavior. The observer and both result classes are re-exported from
`tnfr.physics`; its complete typed surface is declared by
[`event_remesh_reference.pyi`](../../src/tnfr/physics/event_remesh_reference.pyi).
Its continuous/Euler proof is the two-node homogeneous-capacity specialization
of the
[`general reversible eigenmode theorem`](../../theory/TNFR_DIFFUSION_STABILITY_THEOREM.md#exact-reversible-single-eigenmode-euler-reference-theorem).
The additional REMESH equations and runtime boundary are centralized in
[`REMESH_INFINITY_DERIVATION.md`](../../theory/REMESH_INFINITY_DERIVATION.md#28-effective-p2-three-mesh-reference-family).
The public `2/4/8`-segment construction is
[`166_event_remesh_reference_family.py`](../../examples/02_physics_regimes/166_event_remesh_reference_family.py).

<a id="structural-identity-observation"></a>
### Structural identity snapshot admission

[`StructuralIdentity`](../../src/tnfr/operators/remesh.py) is a configured
snapshot matcher, distinct from a maintained NFR identity, delayed REMESH
history and the causal memory obtained by eliminating dynamical state. Its
signature consumes signed scalar EPI, a finite ordered nonnegative capacity
range, an optional circular phase target and a finite nonnegative tolerance.
The constructor validates those premises; matching re-admits mutable fields
and any tolerance override. Uniform-real BEPI uses shared signed-scalar
admission, including serialized form. Rich form is not projected to magnitude.

`matches` returns false for a missing required observation or a valid mismatch.
Invalid present data and invalid signature settings raise `TNFRValueError`;
they cannot become zero, pass a comparison involving NaN, or fall through to a
later alias. Phase is consumed only when the signature declares a target.
`capture_from_node` requires EPI and capacity, preserves absent optional phase
as `None`, and rejects invalid present phase. Both readers leave their source
mapping unchanged. Exact comparisons of represented form/capacity values avoid
overflow in differences and tolerance-expanded bounds. Phase uses the shared
circular difference directly, preserving small differences near zero and
rejecting phase subtraction that cannot be represented finitely.

The historical `frozen_by_sha`/`is_sha_frozen` flag is supplied metadata parsed
with the shared Boolean policy. It allows the configured low-capacity matching
branch; it neither authenticates an executed SHA nor certifies that the nodal
product vanishes. Lineage is likewise supplied provenance, not a derivation of
autonomous action. Callers previously relying on missing EPI/capacity becoming
zero, absent phase becoming angle zero, or malformed values receiving a match
must now supply observations or handle rejection. The
[admission controls](../../tests/operators/test_structural_identity_admission.py)
exercise these boundaries independently of any REMESH trajectory.

### Exact REMESH memory and schedule certificates

[`certify_uniform_remesh_history_stability`](../../src/tnfr/physics/remesh_history_stability.py)
constructs a sealed exact-rational certificate for the distinct finite
companion recurrence

```text
x[k+1] = (1-alpha)^2*x[k]
       + alpha*(1-alpha)*x[k-tau_local]
       + alpha*x[k-tau_global].
```

Its public `UniformRemeshHistoryStabilityCertificate` exposes the combined
delay coefficients, row-stochastic companion matrix and invariant stationary
temporal distribution. For any fixed positive diagonal spatial metric,
[`observe_uniform_remesh_history_transition`](../../src/tnfr/physics/remesh_history_stability.py)
checks one exact transition and the identity

```text
V_before - V_after
  = pi[0]/2 * sum_(a<b) c[a]*c[b]
      * ||Q_H*x[k-a] - Q_H*x[k-b]||_H^2 >= 0.
```

For `0 < alpha < 1`, the companion is primitive and each spatial coordinate
converges to the preserved stationary history barycenter. `alpha=0` is the
identity. At `alpha=1`, the companion is a pure-delay permutation of order
`tau_global+1`; its augmented energy is conserved and a particular orbit may
have any period dividing that order. These are theorem-level properties of the
uniform exact recurrence. They do not identify `apply_network_remesh` with its
binary64 evaluation and clipping, certify spatial consensus or zero pressure,
admit changing parameters/support/metric, or multiply a represented schedule
gain by a REMESH gain. Both functions and result classes are re-exported from
`tnfr.physics`; the full derivation lives in
[`REMESH_INFINITY_DERIVATION.md`](../../theory/REMESH_INFINITY_DERIVATION.md#24-exact-finite-companion-history-stability).

[`certify_uniform_remesh_schedule_policy_stability`](../../src/tnfr/physics/remesh_schedule_policy_stability.py)
accepts one intact companion certificate and an exact-rationalized common
schedule disagreement-energy gain bound `q` in `[0,1]`. It describes a
conditional family whose histories are sampled after each schedule: REMESH
first forms the next input from the stored heads, and the next schedule then
acts on that mixture. The componentwise energy envelope is therefore

```text
B_q = diag(q, 1, ..., 1) P.
```

The sealed `UniformRemeshSchedulePolicyStabilityCertificate` stores the exact
one-step envelopes and the three decisive block powers at
`L=active_max_delay+1`, verifies `B_q^L <= q*P^L` entrywise and exposes

```text
prefix gain <= 1,
L-cycle block gain <= q,
normalized block-margin lower bound >= 1-q,
V[k+n] <= q^floor(n/L) V[k].
```

`L` is a sufficient universal companion-path horizon and need not be minimal
for a particular interior coefficient choice. Strict `q<1` proves geometric
decay of spatial disagreement in every history row. It does not control their
spatially uniform temporal means. `q=1` proves nonincrease with zero certified
margin and makes no convergence decision. The caller must separately prove the
common schedule gain and consensus preservation for every member of the
intended exact family. No schedule map or runtime execution is an input, so the
certificate does not establish binary64 invariance, rounding/clipping control,
solver accuracy/order, adaptive grammar or full TNFR stability. The class and
builder are re-exported from `tnfr.physics`; example 171 exercises the strict
mixed-delay, strict pure-delay and `q=1` boundary cases.

[`certify_uniform_remesh_schedule_relative_defect_stability`](../../src/tnfr/physics/remesh_schedule_relative_defect_stability.py)
accepts an intact common-`q` policy certificate and a finite nonnegative
relative signed-defect bound `eta`. For the ideal head `y`, runtime-bounded head
`z`, and Jensen input envelope

```text
J = sum_d c_d E_H(history[d]),
delta = E_H(z) - E_H(y) <= eta*J,
q_eff = q*(1+eta),
```

Jensen's inequality and the declared schedule gain imply
`E_H(schedule(z)) <= q_eff*J`. The builder delegates its matrices and block
powers to the common-gain theorem, preserving `q` as the schedule-only bound.
It rejects `q_eff>1`; `q_eff=1` gives nonincrease and zero margin, while
`q_eff<1` gives normalized block margin `1-q_eff` and the repeated exact-model
bound `q_eff^floor(n/L)`. A zero schedule gain absorbs every finite `eta`.
The defect is the signed difference between two centered energies, not the
energy of the state residual. The certificate declares rather than verifies
the per-transition hypothesis and therefore makes no runtime or future claim.

### Relative-defect runtime observations

[`observe_executed_event_remesh_relative_defect_block`](../../src/tnfr/physics/runtime_remesh_schedule_relative_defect.py)
accepts one intact `ExecutedEventRemeshCycleSequence` with its compatible
runtime telescope present, one intact relative-defect certificate, and an
optional nonempty contiguous boundary range. It
reuses the causal block binding and, for each selected boundary, verifies the
REMESH configuration, represented schedule gain `q_j <= q`, exact signed
defect `delta_j <= eta*J_j`, and the componentwise history-energy envelope
under `diag(q_eff,1,...,1)P`. It records exact defect ratios only when
`J_j>0`; at `J_j=0`, it checks the inequality without division. The endpoint
bound is `q_eff^floor(N/L)` for `N` selected boundaries, so an incomplete first
block retains factor one. The result certifies only that recorded finite
causal block. It does not prove that the bounds are forward invariant, recur
on later executions, establish solver accuracy/order, or stabilize the full
TNFR state.

### Binary64 REMESH class certificates

[`observe_binary64_remesh_pair_relative_defect`](../../src/tnfr/physics/binary64_remesh_relative_defect.py)
accepts three strict two-coordinate binary64 pairs plus the represented REMESH
factor and clipping interval. It invokes the same nested scalar evaluator used
by the planner and returns a sealed
`Binary64RemeshPairRelativeDefectObservation` containing

```text
D_c = beta*d_current^2 + gamma*d_local^2 + delta*d_global^2,
rounding defect = raw separation^2 - ideal separation^2,
clipping defect = bounded separation^2 - raw separation^2,
eta_pair = max(0, total defect / D_c) when D_c > 0.
```

At `D_c=0` the observer closes the deterministic equality branch without
division. The value is the exact minimum nonnegative bound for that pair; it
does not maximize over a state class. The retained normal-valued `alpha=1/2`
witness has `eta_pair=2**210-1/4`, giving the strict threshold
`q<4/(2**212+3)`. Hard clipping is pairwise nonexpansive, but that fact cannot
control the preceding rounding amplification.

[`certify_alpha_one_hard_clip_remesh_class`](../../src/tnfr/physics/binary64_remesh_relative_defect.py)
accepts one nonempty ordered support, an optional positive diagonal metric,
positive local/global delays and one finite interval. It fixes `alpha=1`, hard
clipping and the runtime history capacity, then reuses the exact REMESH
companion certificate. Every represented chronological history with length
between `max(tau_local,tau_global)+1` and `history_maxlen`, exact row width,
finite binary64 entries and values inside the interval belongs to the class.
REMESH copies the global delayed row numerically, has uniform `eta=0`, and
preserves the class. Equality does not promise preservation of the signed-zero
bit. Schedule, repeated event execution, future-runtime, solver and full-TNFR
properties are explicitly false.

[`certify_half_alpha_antisymmetric_hard_clip_remesh_class`](../../src/tnfr/physics/binary64_remesh_relative_defect.py)
accepts exactly two ordered nodes, an optional positive diagonal metric,
positive local/global delays and a positive represented radius
`epi_bound>=4*2**-1074`. It fixes `alpha=0.5` and the symmetric hard interval
`[-epi_bound,epi_bound]`. A represented history belongs only when its length is
between `max(tau_local,tau_global)+1` and `history_maxlen` and every row is a
finite in-interval binary64 pair `(a,-a)`. The production nested recurrence and
symmetric clamp preserve numeric antisymmetry and the interval.

The certificate stores the sharp bound `eta*=135/124`. Its executable proof
splits at `x=sqrt(D)=11*s`, where `s=2**-1074` and
`D=c**2+l**2+2*g**2`. For the large-norm tail, it stores the exact constants
`A=3*u/2+u**2/2` and `C=9/4+9*u/4+u**2/2`, with `u=2**-53`, in
`|r-y|<=A*x+C*s`; the resulting tail ratio is strictly below `eta*`. For
`x<11*s`, it exactly enumerates 6,615 bounded integer triples, retains the
3,890 with `0<D/s**2<121`, and finds the maximum at `(-3,-2,-3)` and, among triples with equal local and global entries, at `(-2,-3,-3)`. The stored subnormal witness is the second when the two delays coincide, where both delayed states are one history row, and the first otherwise; either has ideal amplitude `-11*s/4`, runtime amplitude `-4*s`, and relative defect `135/124`.

`certify_schedule_relative_defect_stability(q)` composes that `eta*` through
the existing robust theorem. Its strict threshold is `q<124/259`; `q=4/9`
produces `q_eff=259/279` and normalized block margin `20/279`, equality at
`q=124/259` produces nonincrease with zero margin, and `q=9/16` is rejected.
This method certifies the conditional exact schedule theorem, not a verified
runtime schedule family. The class is REMESH-forward-invariant only. It does
not include arbitrary positive-metric-centered histories or unrestricted fixed
lattices, and it leaves graph/event binding, repeated complete-runtime
execution, solver and full-TNFR properties false.

### P2 Reception and REMESH binding

[`certify_p2_half_reception_remesh_stability`](../../src/tnfr/physics/binary64_p2_reception_stability.py)
requires an intact two-node `alpha=1` class certificate. It fixes mutual
singleton neighbor indices, the exact binary64 configured factor `0.5`, a
common hard clamp and an immutable all-target EPI snapshot. For every finite
represented pair in the interval, the two shared Reception-kernel evaluations
are numerically equal; hence their centered energy is zero in the supplied
metric and the global numeric EPI-kernel gain is `q=0`. The builder reuses the
common-`q` and relative-defect certificates with `eta=q_eff=0`. Its exact cycle
bound is one before the sufficient horizon and zero from
`tau_global+1` onward. `evaluate_binary64_schedule_pair` replays one strict
pair and checks numeric consensus and interval membership. The certificate is
global over its numeric EPI-kernel class and supports arbitrary finite kernel
repetition; it does not bind a real graph, the complete EN stage, grammar,
events, callbacks, transactions or a solver.

[`certify_executed_p2_half_reception_stage`](../../src/tnfr/physics/runtime_p2_reception_stage.py)
accepts one intact P2 half-Reception kernel certificate and one intact
`OperatorEventExecutionResult`. Unless `event_index` selects it explicitly,
the execution must contain exactly one Reception event. The adapter requires
the selected event and its executor-owned `ExecutedGlyphStage` to retain
same-invocation identity, zero duration, two-phase scheduling, two exact
captured endpoints and a revalidated one-step neighbor-stage certificate. It
then verifies ordered P2 targets, mutual singleton runtime neighbors, exact
binary64 mix `0.5`, the source hard interval, unchanged capacity and effective
conductance, the source diffusion-metric ray, accepted output identity and a
bit-exact replay through the shared production mean/blend/clipping kernel.
Binding re-admits stored local EPI through the shared signed-scalar contract
before comparing it with the consumed stage coordinates. Raw source seals and
bitwise checks on admitted observations remain separate requirements.

The sealed `ExecutedP2HalfReceptionStageCertificate` therefore binds the
global `q=0` conclusion to one executed EPI stage with finite grammar admission
and whole-schedule graph atomicity. Raw mean/blend proposals can have opposite
zero signs; current clipping admission canonicalizes both endpoints to positive
zero. Numeric consensus does not promise preservation of raw proposal bits.
The certificate does not bind the source REMESH
history or configuration to the graph, audit all auxiliary Reception state or
raw topology, retain current live-graph identity, or certify future/repeated
runtime stability, solver accuracy or full TNFR stability.

[`certify_executed_p2_half_reception_remesh_sequence`](../../src/tnfr/physics/runtime_p2_reception_remesh_sequence.py)
accepts one intact P2 half-Reception kernel certificate and one intact
`ExecutedEventRemeshCycleSequence`. It selects one Reception event per cycle,
automatically only when the event is unique, and constructs both an
`ExecutedP2HalfReceptionStageCertificate` and a
`RuntimeRemeshHistoryBridgeObservation` for that same cycle. Each selected EN
stage must span the complete schedule EPI endpoints and retain the exact P2
support, half mix, hard interval and metric ray, so the observed schedule EPI
transition has `q=0`. Each applied REMESH must use exact binary64 `alpha=1`, the
same delays, bounds, history capacity and alpha-source provenance, and must be
an exact numeric copy of its selected global-delay row with zero represented
defect.

For `N >= L = tau_global+1`, the adapter checks the active suffix of exactly
`L` chronological rows rather than every retained history row. That suffix lies
inside the source interval, while stale older rows are outside the recurrence
and outside the certificate. The result records exact zero spatial disagreement
for the observed post-horizon REMESH fields and the final committed endpoint,
and inherits same-invocation cycle order and graph-owned atomicity from the
source execution. This is a finite observed certificate. Future or unobserved
repetition, auxiliary Reception state, current live-graph binding, solver
accuracy and full TNFR stability remain explicitly false.

[`execute_p2_half_reception_remesh_policy_invocation`](../../src/tnfr/physics/runtime_p2_reception_remesh_policy.py)
is the reusable execution boundary for that restricted finite protocol. A fresh
outer `GraphTransactionSnapshot` is taken before caller-owned specifications or
metric weights are materialized. Static preflight requires an intact P2
kernel certificate; the same ordered undirected two-node mutual-singleton
support and positive diffusion metric ray; positive capacity and symmetric
conductance; exact binary64
`EN_mix=0.5`; matching hard-clipped `alpha=1` REMESH controls, delays, bounds and
history capacity; an in-interval live EPI pair that is not identically zero,
an in-interval active incoming history; and
at least `tau_global+1` distinct one-cycle zero-flow
`Reception -> Coherence -> Recursivity` specifications chained to the live
clock. Physical flow partitions are excluded from this initial policy.
The incoming history may use any supported indexed container; the canonical
append rebuilds it as a bounded deque. Enough rows must exist for the first
append to satisfy `max(tau_local,tau_global)+1`, but only the last `tau_global`
incoming rows are active and therefore required to lie inside the interval.

The function passes a read-only live context to
`execute_event_remesh_cycle_sequence`; schedule materialization therefore
rederives U1a admission from the current EPI pair at every cycle start. If a
REMESH result makes that pair identically zero, the next cycle is rejected and
the whole invocation rolls back. The policy requests no affine telescope and
constructs the existing
`ExecutedP2HalfReceptionRemeshSequenceCertificate` before the outer transaction
can commit. Any preflight, execution, callback, observation or
post-certification failure restores graph-owned state. Each successful call
certifies only its own finite trace. A later call is revalidated independently;
future and unobserved repetition, auxiliary Reception-state stability, solver
properties and full TNFR stability remain false.

### Exact and runtime history balances

[`observe_runtime_remesh_history_bridge`](../../src/tnfr/physics/runtime_remesh_history_stability.py)
accepts one intact, applied `EventRemeshCycleResult` and binds it to that exact
companion model. The returned `RuntimeRemeshHistoryBridgeObservation` retains
the exact represented ideal, raw and bounded heads and the signed identity

```text
bounded = ideal_companion + rounding_residual + clipping_residual.
```

It replays the nested affine expression and canonical `structural_clip` call
bit for bit. Its exact lifted augmented-energy balances separate Jensen
dissipation from the signed rounding and clipping defects. The accompanying
absolute perturbation bounds are a posteriori sufficient conditions for this
one step; the signed balances remain available when those bounds are too
conservative. Hard clipping on one common interval is nonexpansive in the
declared positive diagonal disagreement metric. Soft clipping can increase
disagreement and therefore receives no such promotion.

The word `lifted` is part of the contract: the runtime appends the pre-REMESH
head and does not immediately append the bounded result. The bridge does not
certify live history advance, repeated runtime stability, transfer of the
companion convergence theorem, schedule/REMESH composition or future behavior.
Its result class and observer are re-exported from `tnfr.physics`.

[`observe_remesh_schedule_history_transition`](../../src/tnfr/physics/remesh_schedule_stability.py)
is the pure exact layer for one REMESH-head/schedule-head transition. Given an
intact companion transition, represented raw and bounded heads, a scheduled
head and a declared nonnegative bound `q` that it verifies against those
supplied heads, it retains separate raw, clipping and schedule
disagreement-energy defects. The returned
`RemeshScheduleHistoryStabilityObservation` checks

```text
exact_drop = Jensen_dissipation - raw_defect - clip_defect - schedule_defect
exact_drop = gain_based_lower_bound + pi[0] * schedule_gain_slack.
```

The lower bound is a sufficient one-step nonincrease condition. The exact
signed balance remains authoritative when that sufficient bound is negative.
The observation also records the stationary-history barycenter drift caused by
replacing the ideal head with the scheduled head. This layer has no executable
provenance and certifies neither repetition nor future stability. Its class and
observer are re-exported from `tnfr.physics`.

[`observe_runtime_remesh_schedule_sequence`](../../src/tnfr/physics/runtime_remesh_schedule_stability.py)
accepts an intact `ObservedEventRemeshCycleSequence` only when its exact
recorded boundaries are continuous, every nested schedule exposes one common
normalized positive metric and the REMESH configuration is fixed. For each
adjacent pair, `RuntimeRemeshScheduleBoundaryObservation` binds the left
cycle's applied runtime bridge to the right cycle's represented schedule. The
schedule must start at the bounded REMESH head, finish at the right pre-REMESH
head and satisfy its sealed represented-map gain.

The boundary also reconstructs the next cycle's newest-first history window
and requires it to equal the scheduled head followed by the preceding
companion tail. Its exact energy record therefore applies to the runtime
values retained by those two cycle artifacts. The enclosing
`RuntimeRemeshScheduleSequenceObservation` checks cancellation of every
intermediate augmented energy and publishes the finite identity

```text
total_drop = initial_augmented_energy - final_augmented_energy
total_drop = sum(gain_based_lower_bounds)
             + sum(schedule_augmented_energy_gain_slacks).
```

Each augmented slack is `pi[0] * schedule_energy_gain_slack` in the fixed
companion metric.

This is an additive finite telescope, without multiplication of fixed-history
REMESH gains. The source sequence remains a caller-supplied ordering of
individually atomic cycles, so the result does not certify shared graph
provenance, causal succession, cross-call atomicity, a global executable gain,
repetition or future behavior. Both result classes and the observer are
re-exported from `tnfr.physics`.
