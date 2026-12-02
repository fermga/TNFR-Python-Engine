<a id="tnfr-structural-field-tetrad"></a>
# TNFR Structural Observations and Field Tetrad

**Status:** Shared read-only observations. This guide defines the fields,
current API behavior, and numerical safety policies. The distinction between
kinematic bounds, selected thresholds, and open reconstruction claims is
centralized in
[Mathematical Scope of Structural Diagnostics and Grammar](../theory/DIAGNOSTIC_AND_GRAMMAR_SCOPE.md).

The canonical four-channel view contains structural potential Φ_s, phase-gradient magnitude
|∇φ|, circular curvature K_φ, and coherence length ξ_C. They complement the
structural triad and global C(t)/Si measurements. They do not by themselves
reconstruct every graph state or determine its evolution. Three channels are
nodewise fields and the fourth is a global estimate; four channel names do not
specify four independent scalar state coordinates. Their
[dependency and reconstruction scope](../theory/MINIMAL_STRUCTURAL_DEGREES.md)
retains that distinction. The
retired [same-tetrad future witness](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/TNFR_VARIATIONAL_PRINCIPLE.md#cotangent-tetrad-future-witness)
fixes one conditional joint law and exhibits identical snapshot fields with
different field derivatives and later relative form. It tests state loss,
not just uncertainty about the chosen law; temporal observability is a
separate question.

The broader interface selects observations for a stated task. Primitive EPI,
signed pressure and nonnegative capacity already belong to the nodal model;
retaining them is not the introduction of new fundamental fields. Profiles,
phase resultants and oriented winding expose specific information lost by the
four-channel view. The [observation requirements](../theory/MINIMAL_STRUCTURAL_DEGREES.md)
give constructive reconstruction conditions and counterexamples. No universal
minimal channel count follows from this interface.

`diagnose_network(network, include_coherence_profile=True,
include_phase_evidence=True, winding_cycles=(ordered_cycle,))` adds an optional
`observations` block to its existing report. The default report stays compatible.
One detached graph supplies the primitive projection, tetrad and requested
observations; the shared phase evidence and coherence fit are reused. Each
requested channel retains its own availability, error and interpretation.
An unavailable fitted length does not make a measured profile unavailable.
Phase-resultant evidence preserves exact rational sums of represented
trigonometric components; its scope remains distinct from exact trigonometry.
Winding cycles are supplied ordered node sequences, with explicit branch
status and orientation. Winding availability does not certify runtime U3
admission. Opaque node labels become snapshot indices in the JSON report.

For finite pair comparisons, `observation_signature(..., include_form=True)`
adds signed scalar EPI to the existing optional pressure/capacity/history
channels and binds ξ_C to its estimator provenance. Requested primitives must
be present and admitted; missing capacity is not measured zero capacity.
`minimal_distinguishing_channels` requires matching representations, selected
channels and estimator policies. It compares exact represented values, skips
an unavailable tetrad and rejects stale/unattributed coherence values. An empty
result proves no complete-state equivalence. Categorical glyph history supplies
no timestamped growth or event-admission certificate. Use the SDK report when
independent partial availability is needed.

`metrics.collect_tetrad_snapshot` reuses the unified field-summary owner for
finite means and population spreads. An invalid node value makes that whole
field summary unavailable; it is not silently removed from the sample.
Potential, phase and correlation failures retain independent availability.
Gradient and curvature reuse one phase observation: undefined curvature does
not discard an available gradient. The curvature payload preserves ordered
`node_values` and `node_status` with its observation scope, so partial evidence
is retained without fabricating a complete curvature mean. Optional
percentiles and histograms retain their existing numerical algorithms, and
unrepresentable results carry `None` with `unavailable_statistics`. Coherence
length retains the shared estimator's fit/fallback provenance through
`xi_c_available`, `xi_c_provenance` and `xi_c_error`. The readout does not evolve
nodal state, although field owners may maintain graph caches.

`observe_graph_tetrad` distinguishes per-node fields from field-statistics
summaries in its aggregation metadata. It records each canonical field's
availability, overall `complete` and `unavailable` (no available canonical
field). A partial observation is useful evidence, not a complete tetrad.
The strict numeric `Network.tetrad()` API still rejects undefined curvature.

`compute_unified_telemetry` retains independent `optional_sector_status` records
for the graph-wave pulse and nodal resonance
readout. Each records availability, its source and scope, and the exact owner
error when unavailable. The legacy empty payload remains for compatibility;
it must not be interpreted as a measured zero. Successful optional readout is
not evidence that the engine trajectory follows the auxiliary model. Required
canonical and derived-field failures still propagate.

Exact closure of a coarse nodal evolution does not automatically preserve
these field formulas on the coarse graph. In particular, aggregating fine
potential can retain sources inside each coarse node that the self-excluded
macro formula removes. Preserve the observation map and metric separately
from the dynamical quotient; the
[prism inheritance test](../theory/nodal/INHERITED_FORM_DYNAMICS.md#13-faithful-macro-state-and-tetrad-inheritance-on-the-retained-prism)
gives an exact counterexample and the correct inherited kernel.

A separate [restricted prism identity](../theory/nodal/PRIMITIVE_PHASE_CLOSURE.md#183-the-same-oriented-area-is-readable-through-the-tetrad)
recovers relative phase/form oriented area from projected potential and
curvature, using known channel coefficients and fresh pressure. It requires
the repeated unit-distance support and retains a pressure-defect correction;
it neither reconstructs absolute common phase/EPI nor introduces a feedback
rule or a fifth canonical field.

## 1. Physics basis

The nodal equation relates structural change to capacity and pressure:

    ∂EPI/∂t = ν_f ΔNFR.

Its finite-interval integral gives accumulated form change. Infinite-horizon
boundedness, convergence, and absolute integrability require distinct
hypotheses. Grammar U2 prescribes stabilizers and debt accounting; it does not
by itself prove convergence of every admissible trajectory.

These field functions read graph attributes and do not mutate EPI. Operator
applications remain subject to their contracts and
[U1–U6](../theory/UNIFIED_GRAMMAR_RULES.md). Frequency is measured in Hz_str.

### Readout ownership and checkpoints

Readouts require the graph's topology, attributes and configuration to remain
fixed for the duration of the call. Capture telemetry between completed
operator applications. Composite field suites read each required base field
once, detach its map and reuse that local collection; later graph evolution
does not rewrite the returned maps.

Public potential, phase, current and pressure-flux dictionaries are detached
from internal cache entries. Editing a returned map does not alter a later
direct read or another composite suite. Cache reuse remains internal; public
dictionary identity is not an API guarantee.

The words "capture" and "snapshot" describe the returned data, not an atomic
transaction with concurrent writers. If multiple threads share a graph, its
owner must serialize both evolution and the complete readout with the same
lock, or supply an independently owned graph copied while writers are stopped.
An internal reader-only lock cannot protect direct NetworkX attribute writes.
The engine does not install such a lock or silently copy the graph per metric.
These rules apply to the unified and variational suites and to conservation
and Lagrangian snapshots as well as individual field functions.

The array facades return an explicit `nodes` order matching graph iteration;
mixed node-label types do not require sorting. Unified telemetry derives its
composite maps from the same base-field
collection. A tensor snapshot has no measured temporal conservation quality:
its compatibility key `conservation_quality` is `None`, accompanied by
`conservation_sample_available=False` and a scope string. Use the existing
timestamped conservation observer for an actual balance measurement. The
[derived-property audit](../theory/EXTENDED_FIELDS_AND_DERIVED_QUANTITIES.md#61-emergent-property-audit-and-useful-derived-margins)
owns the distinction between these read-outs and dynamical emergence.

`summary_statistics` uses shared stable means and population deviations. It
omits a wholly malformed field instead of silently filtering its samples. If
only the range exceeds binary64, that entry is `None`; representable mean,
deviation and extrema remain available. SDK summaries describe each field on
its own support. Their overall safety advisory requires matching nonempty
potential/gradient/curvature support and an available coherence length, in
addition to the configured checks. Missing observations cannot certify safety.
The SDK requires a finite strictly positive ξ_C for its availability advisory;
zero is not an accepted estimate. This check alone establishes neither a
spatial extent nor a stability result. Global observability summaries reuse
the same stable mean reduction, including finite fields whose unscaled sum
would overflow; empty samples remain unavailable.

## 2. Canonical field definitions

Public imports are available from
[tnfr.physics.fields](../src/tnfr/physics/fields.py); the implementations are in
[canonical.py](../src/tnfr/physics/canonical.py). Initialize the canonical
phase and ΔNFR attributes; the shared alias resolver supports the engine's
alternate names.

The first present alias is authoritative. Field readers validate its raw
phase/pressure value as a finite binary64 real before consulting their caches;
booleans, numeric strings and nonfinite values are not silently coerced into
valid data. A nonzero source that cannot survive binary64 representation also
raises. Missing channels retain the existing zero convention, and a valid
primary alias is not overridden by a malformed secondary one. These are
source-admission rules, not a guarantee that every derived sum is representable.
Independent phase readouts do not require a valid pressure channel.

### 2.1 Structural potential Φ_s

For reachable nodes at positive distance,

    Φ_s(i) = Σ_(j ≠ i) ΔNFR_j / d(i,j)^α,    α = 2 by default.

The default evaluates exact shortest-path distances at every graph size.
“Exact” means the graph distance computation with floating-point sums.
Distances follow outgoing arcs for a directed graph. The explicit `length`
edge attribute defines geometry when present. For backward compatibility, an
edge without `length` uses its `weight`; an edge with neither defaults to 1.
The `weight` attribute remains the diffusion conductance, so experiments in
which conductance and distance differ must set both attributes. Unreachable and
zero-distance pairs contribute zero under the current compatibility behavior.
Parallel edges use minimum effective path lengths.

For weighted searches from a sequence of multiple sources, the potential and
coherence-profile readers reuse each reached adjacency's admitted length within
that traversal. This requires space proportional to the reached edges. A fresh
read observes metric changes. Single-source queries and unsized source iterators
stream directly. Graphs without edge lengths or weights use breadth-first search.

Both explicit lengths and legacy weight-as-length values must be finite,
nonnegative real scalars; Boolean and textual values are rejected before
cache access. Reachable path sums that exceed the represented range are errors,
not disconnected pairs. Dense and streamed evaluation share the same source
reduction. Inverse-square exceptional rows combine represented distances and
sources before final rounding, preserving finite results when squaring distance
alone would overflow or underflow. This does not remove shortest-path rounding
or make the diagnostic a new constitutive law.
Other finite exponents retain their ordinary numerical path; exceptional
distance-power arithmetic rejects rather than manufacturing a finite field.

For a fixed distance kernel in exact arithmetic, Φ_s = B_G ΔNFR is linear in
pressure. Therefore

    ||Φ_s||∞ ≤ ||B_G||∞ ||ΔNFR||∞.

The implemented floating-point path sums, powers and source accumulation retain
rounding; this identity does not assert exact linearity of runtime arithmetic.

A change in graph topology or edge length changes B_G as well as any pressure
response. Uniform pressure scaling generally produces nonzero potential drift;
it must not be treated as a cache-invariance property.

The per-node π/4 and U6 drift π/2 values are selected safety policies.
They are not consequences of phase wrapping: on K₄, unit pressure and zero
phase give Φ_s = 3 at every vertex. Establishing a stricter bound requires
additional assumptions on pressure, geometry, normalization, and evolution.

The inverse-square exponent is the canonical choice. Chain summability does
not uniquely derive α = 2; all α > 1 give finite absolute chain sums. Preserve
the canonical exponent unless a study explicitly specifies an alternate
kernel and its interpretation.

### 2.2 Phase-gradient magnitude |∇φ|

    |∇φ|(i) = mean_(j in N(i)) |wrap(φ_j − φ_i)|.

This is the mean magnitude of wrapped neighbor phase differences. Its exact
kinematic bound is **|∇φ| ≤ π**. The canonical warning level **π/16 ≈ 0.19635**
is a selected threshold, not a universal synchronization transition.
Experimental onsets depend on the frequency spread, graph, and protocol.

The magnitude discards signs and local ordering. It can identify the location
of phase stress that a single global C(t) does not report, but it is not a
complete reconstruction of the phase field.

Signed phase differences and currents share the circular-difference kernel.
Gradient/curvature retain their declared half-open branch convention, while
small representable separations are not erased by adding pi before reduction.
Unrepresentable direct phase subtraction rejects instead of emitting NaN.
The signed kernel evaluates represented trigonometric arguments, rather than
remainder by the represented number `2*pi`. Exact periodic invariance of
rounded or very large coordinates is not certified. Only the half-open
telemetry adapter maps an exactly returned `+pi` to `-pi`; antisymmetry at
that cut is not a curvature invariant.

<a id="phase-curvature"></a>
### 2.3 Circular phase curvature K_φ

    K_φ(i) = wrap(φ_i − Arg(Σ_(j in N(i)) exp(i φ_j))).

For a defined circular neighbor direction this is its wrapped deviation.
The shared read-out materializes binary64 trigonometric components and sums
those components exactly. A nonzero represented resultant uses its numerical
direction without the old `1e-9` arithmetic-angle fallback. The exact wrapped
bound on defined values is **|K_φ| ≤ π**; the warning **0.9π ≈ 2.82743** is an
operational margin, not a conditioning certificate.

`observe_phase_curvature(G)`, exported through `tnfr.physics.fields`, returns
detached `PhaseCurvatureObservation` evidence with per-node neighbors,
gradient, optional curvature, status and represented resultant. At exact joint
zero of the materialized components, curvature is `None` with status
`undefined_represented_resultant`. Numeric `compute_phase_curvature` and
full-field telemetry instead raise `UndefinedPhaseCurvatureError`; they do
not silently report zero or a valid safety decision. `compute_phase_gradient`
still works on that domain. Isolates explicitly use
`isolated_zero_convention`, distinct from cancellation of a nonempty neighborhood.

Exact reduction does not certify exact sine/cosine values or a uniform angle
error. A zero represented sum can differ from the exact-real trigonometric
sum at those input angles. The evidence records requested precision separately
from the binary64 component and approximate-angle semantics. No supplied
precision label turns ill-conditioned data into a certified direction.
Curvature compares the center's represented phasor direction with the neighbor
direction, avoiding loss of that direction when the stored angle is very large.
Malformed authoritative phase aliases fail before a cached result is reused;
missing phase retains its established zero default. This is a diagnostic
correction, with no replacement of the pressure or phase-evolution kernels.
The immutable observation may be reused from cache. All public numeric field
maps are detached; full structural telemetry returns a fresh container and
copies every nested field map, so caller edits cannot overwrite cached evidence.

`TelemetryEmitter(safe=True)` collects the tetrad fields independently even
when a requested composite suite fails. It retains the available fields,
omits an unavailable value, and records
`metrics["field_errors"][field]={"type": ..., "message": ...}`. Undefined
curvature therefore does not hide valid potential, gradient or correlation
readouts. Strict mode propagates the error. `include_extended=False` skips
the composite suites and collects only the core metrics and individual tetrad.
Successful unified collection reuses its extended block instead of calculating
that suite twice. If it fails, safe mode can still collect the extended fields
independently.
The core `sense_index` is the arithmetic mean of freshly computed configured
Si through `compute_Si(..., inplace=False)`, without overwriting stored node
Si or nodal state. An empty-network mean remains unavailable. Safe core-metric
failures use the same `field_errors` metadata; they do not hide other
available observations.
JSON emission supports NumPy arrays/scalars through the shared JSON writer;
unsupported objects still raise, and serialization completes before opening
the output file. Safe field collection does not silently discard export errors.
The optional human mirror displays unavailable core metrics explicitly and is
formatted before either output file is opened. This prevents formatting errors
from leaving an appended JSON batch queued for retry; it is not an atomic
transaction across the two files or a guarantee against filesystem failures.

For small phase spread on a consistent branch, and matching neighbor-weight
conventions, the circular mean approaches the arithmetic mean and K_φ
approaches L_rw φ. This is a linearization; it is not an exact identity for
arbitrary wrapped configurations.

The multiscale utilities fit curvature-variance decay under a specified
coarse-graining protocol. A fitted exponent or the utility's default exponent
is not a topology-independent law. `alpha_hint=None` omits the reference-exponent
comparison without changing the fitted exponent. `k_phi_multiscale_safety`
reports `fit_acceptable` separately: a good fit never overrides a violated
configured variance bound, and missing or invalid variance cannot be safe.

<a id="coherence-length"></a>
### 2.4 Coherence length ξ_C

The current estimator forms pressure-derived local coherence

    c_i = 1/(1+|ΔNFR_i|),

then fits distance-binned products to an exponential profile:

    mean_(d(i,j)=r) c_i c_j ≈ A exp(−r/ξ_C).

This is the canonical coherence kernel evaluated with dEPI = 0 and an
**uncentered static product fit**, not connected covariance or the full runtime
coherence. The scalar and vector paths share
[_coherence_fit.py](../src/tnfr/physics/_coherence_fit.py): shortest-path distances
use explicit edge `length`, else compatibility `weight`, else one; parallel
lengths combine by minimum. Undirected pairs are counted once and directed
pairs follow outgoing reachable paths. Distinct-node zero distances are
omitted, so zero-length edges describe a pseudometric rather than a separating
undirected metric. Directed distances can be asymmetric.

The fit requires at least ten positive-distance pairs in the sample and at
least three eligible bins. Each eligible bin must contain at least two pairs
at the same represented distance and have mean product above `1e-9`.
A negative log-linear slope admits a fit when its decay length is a representable
positive number. Goodness of fit is assessed separately. Below 1000 nodes every pair is
used. Larger graphs use the same deterministic insertion-order source sample
in both backends. Node/source order is part of the fit cache key; the outer
telemetry cache also binds neighbor order and the numerical path. Pressure,
both edge channels and precision mode participate in cache invalidation.

`observe_coherence_profile(G)` returns an optional immutable report on exactly
that pair sample. It retains node/source order, pressure-derived coherence,
global mean/variance, every positive-distance bin and its pair count, omitted
zero-distance/unreachable counts, endpoint moments, globally centered products,
endpoint-role covariance and semivariogram. Directed roles distinguish source
and target; undirected endpoints are symmetrized. Bin `fit_included` records
local count/floor eligibility; the separate global `fit.status` may still
reject the fit. The fit report includes slope, intercept, log residuals, R²
and numerical rank. The slope uses centered cross-moments of the represented
distances and log-product contrasts. This distinguishes decay, growth and
zero trend even when the radii are adjacent floating-point values. The rank
and singular values describe the design after subtracting `distance_offset`
and normalizing its columns. A decay length can be representable even when
the slope exceeds binary64 range. In that case `fit.available` is true and
`fit.slope` is `None`. The spatial resolution of the input remains a
separate property of the observation.

For use, import from the shared field facade:

```python
from tnfr.physics.fields import observe_coherence_profile

profile = observe_coherence_profile(G)
fit = profile.fit
if fit.available:
    print(fit.value, fit.r_squared, fit.log_residuals)
```

These moments describe a finite prepared field. Pair counts are not independent
replicate counts, and residuals do not establish a stochastic model. On an
irregular graph, subtracting the global mean squared from a bin product need
not give its globally centered product; retain bin endpoint means. A perfect
radial exponential can be prepared without dynamics, whereas an oscillatory
profile with R² = 1/5 still passes the historical slope policy. Small metric
perturbations can split every exact-distance bin and remove an otherwise
exponential fit. The [coherence observation foundations](../theory/COHERENCE_OBSERVATION_FOUNDATIONS.md)
derive these witnesses and the dependencies among proposed extra observations.
This report is recomputed from live admitted inputs and changes no state or law.

`observe_coherence_resolution(G, radii=..., bandwidth=...)` adds a separate
spatial observation at an explicit resolution. It uses triangular pair weights
`max(0, 1-abs(distance-radius)/bandwidth)` and retains the original live profile,
weighted mass, contributing-pair count and endpoint moments. Radii are finite
nonnegative distances; bandwidth is finite and strictly positive in the same
unit. Singleton and below-fit-floor bins still contribute. Empty kernel support
has unavailable normalized moments, with zero mass. Scale the radii and width
with the metric when changing units. These are supplied observation settings,
not additional fundamental TNFR parameters or a replacement ξ_C estimator.
The [resolution theorem](../theory/COHERENCE_OBSERVATION_FOUNDATIONS.md#82-equivariance-perturbation-and-availability)
states exact-real perturbation conditions on a fixed pair population; the
floating report is descriptive and claims no certified robustness threshold.

Negative or nonfinite effective edge lengths and overflowing reachable path
distances now raise `ValueError`; invalid geometry is not a failed fit and
does not trigger spectral fallback. The vector helper's optional distance
matrix must satisfy its shape, numeric-domain, diagonal and undirected-symmetry
contract. Such a matrix remains caller-declared data, not authenticated shortest
paths. Positive infinity marks omitted pairs, while NaN and negative sentinels
are rejected intentionally.

When valid inputs supply no usable fit, the separate fallback is
`1/sqrt(lambda_positive)` from the normalized graph-Laplacian eigenvalues.
The implementation selects the smallest eigenvalue above `1e-9`, a numerical
mode-selection policy. On an admitted connected symmetric graph with a
resolved positive gap this corresponds to λ₂. Disconnected graphs do not
thereby acquire cross-component correlation. The fallback requires symmetric
effective conductance; a directed graph with reciprocal equal conductances
can satisfy that condition, whereas asymmetric adjacency cannot. Unavailable
estimates remain NaN. A fitted ξ_C has
the declared path-length units; the normalized-generator fallback is
dimensionless and does not scale with an independent explicit length.
The shared spectral reader admits each raw conductance before aggregation or
cache reuse. Boolean, textual, nonfinite and unrepresentable nonzero sources
cannot supply a valid fallback. Its existing signed parallel-edge convention
requires the effective sum to be nonnegative; this is separate from the
nonnegative per-edge metric-length contract. An explicitly declared metric
fit does not consume an otherwise unused conductance channel.

Grammar telemetry compares a fitted length only with a mean reachable distance
computed using that same geometry and units. A spectral fallback is explicitly
`not_comparable` to that path-length baseline; missing or nonfinite estimates
remain unavailable rather than passing a safety cut.

The aggregate validation report uses the same structural paths for its diameter
and mean eccentricity policies. Its compatibility key `mean_node_distance`
means mean node eccentricity, not mean pair distance; `geometry_provenance`
identifies both statistics. A spectral fallback remains available evidence but
cannot pass either length comparison or supply a complete low-risk verdict.
Uniformly changing the metric's length unit rescales the fitted length and
both references together.

The legacy element-signature classifier likewise retains `xi_c_provenance`
and availability. Its selected 0.3/1.2 length categories compare an actual fit
with the maximum positive reachable distance in the same geometry. Spectral
scales have category `not_comparable`; missing estimates have `unavailable`.
An incomplete whole-tetrad classification cannot be called stable or receive
the historical Au-like label merely from node count. A measured probe-drift
violation remains a violation even when another observation is unavailable.
These labels are policies for supplied observations, not chemical identities
or future-stability theorems.

Temporal and multichannel window series retain the canonical estimator record
for each raw ξ_C value. Trend and discrimination comparisons require aligned
values and provenance with one estimator and compatible distance/fit/mode
policies over the selected windows. Missing windows are counted; mixed methods
and legacy series without provenance make the ξ_C comparison unavailable.
Prospective evaluation also retains the calibration's estimator policies.
Unavailable ξ_C cannot win channel selection. Historical numeric placeholders
remain identifiable as unavailable, rather than evidence of chance performance;
raw series and frozen responses are preserved.

Use `estimate_coherence_length_with_provenance(G)` to retain the method,
distance/units, source selection, fit policy and graph regime.
`estimate_coherence_length(G)` retains its scalar return for compatibility;
neither function accepts a `coherence_key` argument. Every composite reader
returns the method beside the value: `Network.tetrad()` in
`TetradSnapshot.xi_c_provenance` (also in `Network.fields()` and the tetrad
block of `Network.results()`), the unified telemetry and the telemetry emitter
under `xi_c_provenance`, the unified backend under
`coherence_length_provenance` and the structural cache entry as `xi_c_method`.
A large estimate, flat
profile or failed fit alone proves no critical transition. The weighted-star
controls in [the distance-contract tests](../tests/physics/test_coherence_distance_contract.py)
check a known exponential product and its distance scaling without a trajectory
or a physical correlation claim.

### Observation completeness across scale

Preserving averaged EPI and potential does not necessarily preserve this
nonlinear coherence estimator. The exact P5 reflection example has identical
three-coordinate EPI/potential observations but distinct successful product
fits. The [scale bridge](../theory/TNFR_SCALE_GEOMETRY_AND_BRIDGE.md)
owns the pressure-factorization criterion, numerical field provenance and
counterexamples; [P5 reflection invariants](../theory/DERIVED_EPI_MEMORY.md)
retain the hidden shape up to a specified reflection without reducing its
generic continuous dimension. These are observation results for held fine
models. Primitive phase, capacity, support and lengths remain declared inputs,
and the four diagnostic names do not certify full-state reconstruction.

## 3. Contracts, units, and edge cases

- Telemetry does not mutate EPI or replace the operator execution path.
- ν_f remains in Hz_str; phase comparisons use wrapped angular differences.
- Coupling and Resonance require actual phase verification under U3.
- Sequence and scale obligations remain those of U1–U5.
- Isolated vertices return zero local gradient and curvature. Only reachable
  positive-distance sources contribute to potential.
- A nonempty neighborhood with exact represented phasor cancellation has
  unavailable curvature; it does not satisfy a curvature safety check by default.
- Initialize required attributes explicitly for reproducible studies instead
  of relying on missing-value fallbacks.

The fields have different topology conventions. Potential uses effective
shortest-path lengths (`length`, then the legacy `weight` fallback), while local
phase readouts average graph neighbors and diffusion uses `weight` as
conductance. A study comparing geometric and spectral quantities must declare
both edge channels when their physical meanings differ.

The companion phase-current and pressure-flux readouts follow the unique
outgoing support convention, including zero-conductance edges. Their stable
arithmetic, stored-state and cache boundaries are owned by the
[extended-field definitions](../theory/EXTENDED_FIELDS_AND_DERIVED_QUANTITIES.md#1-extended-transport-diagnostics).
The compatibility `measure_phase_symmetry` statistic is axial concentration
about a circular mean, not phase synchronization or graph symmetry. Opposing
phases can give a high score. A vanishing mean direction is unavailable and
raises; an empty phase sample retains its explicit legacy zero convention.

## 4. API summary

| Public call | Purpose |
|-------------|---------|
| compute_structural_potential(G, alpha=2.0, ...) | Full-source numerical potential by default; optional landmark approximation |
| compute_phase_gradient(G) | Per-node wrapped mismatch magnitude |
| compute_phase_curvature(G) | Per-node circular curvature; raises on undefined represented direction |
| observe_phase_curvature(G) | Immutable per-node resultant evidence, availability and independent gradient |
| estimate_coherence_length_with_provenance(G) | Estimate with its method, units and availability |
| estimate_coherence_length(G) | Scalar fitted length or dimensionless spectral scale; NaN when neither is available |
| compute_k_phi_multiscale_variance(G, scales) | Research utility for scale-dependent curvature variance |
| fit_k_phi_asymptotic_alpha(var_by_scale) | Fit a variance-decay exponent |
| k_phi_multiscale_safety(G, ...) | Configured multiscale diagnostic |
| fit_correlation_length_exponent(Is, xi_vals, I_c, ...) | Fit a critical exponent under a supplied critical-point model |
| measure_phase_symmetry(G) | Phase-symmetry readout |
| path_integrated_gradient(G, source, target) | Gradient along a graph path |
| compute_phase_winding(G, cycle_nodes) | Winding on a supplied cycle |

Use function docstrings for complete signatures and backend details. Extended
phase and pressure currents remain separate readouts available from the same
public module.

For structural potential, landmark_ratio explicitly opts into approximation.
With signed pressure, landmark path lengths do not bound relative potential
error. The validate option compares against the full-source numerical field,
refines the approximation and falls back to that evaluation when required.
Here “exact” distinguishes full-source evaluation from landmark sampling; it
does not remove path-sum, inverse-power or accumulation rounding. Use the
full-source default for U6 decisions, with its numerical scope retained.

## 5. Validation and safety thresholds

The potential, gradient and curvature values are declared in
[constants/canonical.py](../src/tnfr/constants/canonical.py). The length
comparisons take their ratios as call arguments of the telemetry and signature
readers, each with its documented default.

| Quantity | Value | Interpretation |
|----------|-------|----------------|
| Per-node potential warning | π/4 | Selected potential policy |
| U6 potential drift limit | π/2 | Selected before/after policy |
| Phase-gradient maximum | π | Exact wrapped-angle bound |
| Phase-gradient warning | π/16 | Selected early-warning level |
| Curvature maximum | π | Exact wrapped-angle bound |
| Curvature warning | 0.9π | Selected margin below π |
| Correlation-length comparisons | Diameter and configured mean-distance ratios | Diagnostic policy, not a proof of criticality |

Record the baseline, node aggregation, pressure scale, graph geometry, and
operator sequence for potential drift. Crossing a threshold flags a policy
condition; it does not independently prove fragmentation. U1–U5 word
acceptance does not guarantee that every later field reading will pass U6.

Operator verification follows the specific
[API contracts](API_CONTRACTS.md), including their local/event scope and
state-dependent preconditions. Field verification should test definitions and
edge cases, including pressure scaling and wrapped phases. Reproducibility
requires declared inputs, execution order and backend as well as a seed; no
universal monotonicity or post-Silence freezing follows from an operator name.

Grammar telemetry admits finite positive gradient/curvature thresholds and
ordered positive length multipliers before reading fields. Consumed fit policies
require a positive reference decay exponent (or `None`) and an R² cut in `[0, 1]`.
Unrepresentable inputs or derived path thresholds reject the request. Empty
phase observations and missing field dependencies return `safe=False` with
`available=False`; an unavailable observation is not a measured instability.
The nonblocking grammar aggregator reports invalid requests as telemetry errors.

## 6. Minimal read-only example

~~~python
import networkx as nx
from tnfr.physics.fields import (
    compute_structural_potential,
    compute_phase_gradient,
    compute_phase_curvature,
    estimate_coherence_length,
)

G = nx.watts_strogatz_graph(60, k=4, p=0.2, seed=42)
for node in G:
    G.nodes[node]["theta"] = 0.1 * node / 59.0
    G.nodes[node]["delta_nfr"] = 0.1

potential = compute_structural_potential(G)
gradient = compute_phase_gradient(G)
curvature = compute_phase_curvature(G)
coherence_length = estimate_coherence_length(G)
~~~

This initializes a deterministic field fixture; it is not an operator
trajectory or a claim that the resulting state passes every safety threshold.

## 7. Interpretation and research tools

Canonical C(t) is a global scalar and is amplitude sensitive: at dEPI = 0,
uniform |ΔNFR| = 1 gives C = 1/2 and doubling it gives C = 1/3. The separate
normalized dispersion statistic is invariant under positive pressure scaling
when its denominator is nonzero. Neither scalar identifies local phase-stress
locations.

Operator responses depend on initial graph state, gains, and context. An
operator-tetrad fingerprint measured in one experiment is a property of that
protocol, not an injective identification of every operator on every state.
Retain the initial state and full operator trace when comparing responses.

Use [shared study execution and detached diagnostics](CLI_AND_SDK.md)
for engine responses. Related demonstrations include
[operator-tetrad experiments](../examples/02_physics_regimes/37_operator_tetrad_synergy.py),
and [nodal-channel decomposition](../examples/02_physics_regimes/39_nodal_equation_decomposition.py).
Numerical findings must be interpreted with their recorded seeds, topology,
parameters, and measurement definitions.

## Appendix: Topological winding

On a supplied closed cycle,

    Q = round((1/(2π)) Σ wrap(φ_(i+1) − φ_i)).

This complementary telemetry can distinguish phase winding under the
implementation's cycle and branch conventions. It does not belong to the
selected tetrad, and its usefulness illustrates why a canonical four-channel
readout should not be mistaken for a theorem excluding every additional
observable.

## References

- [AGENTS.md](../AGENTS.md): invariants and canonical synthesis.
- [Unified grammar](../theory/UNIFIED_GRAMMAR_RULES.md).
- [Tetrad reconstruction scope](../theory/MINIMAL_STRUCTURAL_DEGREES.md).
- [Mathematical hypotheses and witnesses](../theory/DIAGNOSTIC_AND_GRAMMAR_SCOPE.md).
- [Field implementation](../src/tnfr/physics/fields.py).
