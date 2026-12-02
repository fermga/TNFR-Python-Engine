# Shared observations, information and finite-sample bounds

Regional and source-relative observations, exact linear information and finite-sample evidence.

Part of [Relational dynamics contract index](../RELATIONAL_DYNAMICS.md). Section links remain stable; hypotheses and model changes remain local to each result.

`Network.regional_form` and `Network.source_relative_form` are detached readers of stored state. Their usage is in the [observation guide](../../guides/relational/OBSERVATION_AND_INFORMATION.md); their admission and their exact-versus-estimated fields follow the [form observation contract](../../../theory/nodal/DERIVED_FORM_PHASE.md#collective-interaction-closure-and-relational-state). The sections below state the linear-information and finite-sample contracts.

### Exact linear observations of a supplied generator

`tnfr.mathematics.linear_observation.derive_linear_observation(J, O, *,
max_rank_calls=4096)` returns an immutable minimal row-space realization for
`z'=Jz`, `y=Oz`. It admits square finite exact/represented real `J` and ordered
nonempty output rows, including dependent and zero rows. Rational values
remain exact; floating values define their represented rational model.
Its `observation`, `right_inverse`, `reduced_generator` and `output_map`
verify `CT=I`, `CJ=GC`, `O=DC`, with explicit rank progression and a strict
rank-call budget. A zero output has no state; budget exhaustion returns no
partial certificate. This is not graph, stability, nonlinear-law or exact
transcendental admission. The old affine diffusion API retains its independent
model checks and negative generator sign; see the
[composition scope](../../../theory/nodal/RELATIONAL_PATTERN_COMPOSITION.md).

`derive_coordinate_memory(generator, visible_indices)` in the same module
derives the exact coordinate split `y_dot=A*y+B*h`, `h_dot=C*y+D*h` for a
supplied fixed generator with sign `z_dot=J*z`. Visible indices must be an
ordered, nonempty proper subset of distinct nonboolean integers; hidden
indices retain the original complementary order. Scalar admission and
detached immutable tuples follow the same exact/represented-real boundary.
The report retains `generator`, both index tuples, `visible_generator`,
`hidden_to_visible`, `visible_to_hidden`, `hidden_generator` and
`kernel_at_zero=B*C`. The corresponding memory is `B*exp(D*t)*C`, with the
separate initial-state source `B*exp(D*t)*h(0)`. No exponential sampler,
stability/positivity assertion, graph authentication or nonlinear closure is
provided. Zero `kernel_at_zero` does not imply zero memory at later lags.
See the [joint mediator derivation](../../../theory/nodal/RELATIONAL_MEDIATOR_DYNAMICS.md#mediated-pattern-interaction)
for an admitted use with the relational tangent; it does not replace full
`Network.step_relational` evolution with a fitted memory law.

<a id="epi-memory-omission-budget"></a>
### Reversible EPI memory-omission budget

`tnfr.physics.epi_memory.bound_epi_memory_omission(reference, blocks, *,
horizon, hidden_decay_lower, epi=None)` returns an immutable
`EpiMemoryOmissionBound`. The existing `ForcedSupportBalance` and exact
partition owners rebuild the primitive model and state; cached metrics,
profiles and verdicts are not premises. This calculation additionally
requires **zero forcing**, positive held capacities, connected positive
conductance and a positive EPI coefficient. No primitive phase row is
consumed or added.

`horizon` is nonnegative and `hidden_decay_lower` is strictly positive in
the same declared clock as the generator. Exact/represented-real admission
rejects booleans and nonfinite scalars before arithmetic. The supplied
decay bound must satisfy `V.T*(H*A-lambda*H)*V >= 0`, where the columns of
`V` span the **coupled hidden subspace**: the smallest subspace invariant
under `T=QAQ` that contains `range(C)`, built exactly by the shared Krylov
owner. Exact semidefinite admission checks this without an eigenvalue search.
The report gives `coupled_hidden_dimension`, `coupled_decay_slack` and
`coupled_decay_certified`. The stronger whole-hidden statement
`Q.T*(H*A-lambda*H)*Q >= 0` is reported as `hidden_decay_slack` and
`hidden_decay_certified`; the bound does not require it, because hidden
modes outside the coupled subspace never reach the observation. With no
coupling (`C=0`) the dimension is zero and every positive rate is admitted.

The [proof](../../../theory/DERIVED_EPI_MEMORY.md#reversible-memory-omission-budget)
bounds the **squared Hbar norm** of `Rx(t)-y_M(t)` uniformly on
`[0,horizon]`, where `y_M'=-RAP*y_M` starts at `Rx(0)` and omits both
memory and hidden initialization. The report keeps the rebuilt `closure`,
gap slack, coupling bound, initial norm squares, time factors and separate
`initial_source_error_squared_upper` and `feedback_error_squared_upper`.
`error_squared_upper` combines those bounds; it is not a measured error,
an equilibrium decision, or an identity/coherence score.

A gap that fails on the coupled subspace returns `status="unavailable"` with
reason `hidden_decay_lower_not_certified` and all three error fields `None`.
Malformed state/law/parameters raise through the existing admission owners.
There is no fallback gap, zero-error substitute, trajectory integration or
matrix exponential. Rational squared bounds preserve tiny nonzero scales.
The captured EPI is the initial-state premise; this reader does not
authenticate its acquisition or infer an uncertainty family.

No native relational, normalized-sine, hybrid-event, time-dependent forcing
or changed-support conclusion follows from this restricted certificate.

<a id="profile-anchored-epi-memory"></a>
### Held-profile affine memory approximation

`tnfr.physics.epi_memory.bound_anchored_epi_memory_omission(reference, blocks,
*, horizon, hidden_decay_lower, epi=None)` extends the same budget to an
independently specified **constant** forcing, using the current forced
profile rather than applying an unforced formula to raw EPI.

For `x'=-Ax+b`, rebuild `A*z=b-vbar*1` in the zero-H-mean gauge.
The explicit comparison is
`y_M'=-RAP*y_M+macro_forcing`, `y_M(0)=Rx0`, with
`macro_forcing=R*b-RAQ*z` and `forcing_correction=RAQ*z`.
The report sets `comparison_kind="profile_anchored_affine"`.
The original `bound_epi_memory_omission` still rejects nonzero forcing,
sets `comparison_kind="unforced"` and returns zero source/correction vectors.

Both routes share exact gap admission, geometry and rational squared error
arithmetic. On the affine route, the initial norm squares refer to
`u0=x0-mean_H(x0)*1-z` and `Q*u0`; the hidden part of raw `x0` is not
silently treated as zero. The bound preserves the held model's relative
profile and actual mean drift, but does not claim exact transient closure.
The [derivation](../../../theory/DERIVED_EPI_MEMORY.md#profile-anchored-memory-omission)
supplies the required correction and a nonclosed counterexample to using
`R*b` alone.

Gap failure leaves the three error fields unavailable, while the exact
coarse source remains a mathematical observation of the rebuilt model.
Cached profiles/means never override primitive input checks. No new
equilibrium search, exponential or trajectory is run. Earlier identity
reference profiles remain separate observations; updating this current-law
prediction is not evidence that an earlier organization was maintained.

<a id="form-loss-observation-bound"></a>

### Conservative observation versus form-only loss

`tnfr.mathematics.linear_observation.bound_form_loss_observation_error(J, O, *,
damping, exchange, horizon)` returns an immutable `FormLossObservationBound`.
It admits an even-dimensional exact/represented real skew generator, ordered
by equally sized form and phase blocks, commuting with `R_n=((0,-I),(I,0))`.
Exactly two ordered orthonormal output rows must satisfy `O R_n=R_1 O`.
The preparation is fixed to `O^T`; a different or correlated hidden lift is
not supplied implicitly. Invalid hypotheses raise rather than producing a
zero or passing bound.

The nonnegative `damping=gamma`, positive `exchange=omega` and nonnegative
`horizon=T` declare the target `G=((-gamma,-omega),(omega,0))` in the same
clock and energy chart as `J`. The report retains all primitive matrices and
coefficients, `preparation`, `target_generator`, `witness_time` and
`uniform_error_lower_bound`. The latter bounds the supremum Euclidean response
error over the unit visible ball and the **whole interval** `[0,T]`, with
zero hidden preparation, or any independent hidden family containing that
subset. The witness time can be earlier than `T`. Zero damping/horizon gives
zero, which does not certify equality or an accurate approximation.

The retired [proof and exact bound](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/RESONANCE_FOUNDATIONS.md#effective-loss-covariance-bound)
use rational arithmetic without an exponential evaluation. Exclusion requires
the bound to exceed the independently declared tolerance strictly. This
detached reader authenticates the supplied matrix identities, not a TNFR
graph, clock conversion, ideal irrational energy chart, effective coefficient,
nonlinear approximation or physical identification. It installs no loss law.
The scalar and matrix admission uses the existing exact/represented owner;
booleans, nonfinite values and nonzero values lost during materialization
reject before the calculation.

`bound_orthogonal_form_loss_observation_error(J, O, *, damping, exchange,
horizon)` shares the same scalar, skew-generator, orthonormal-output and
transpose-preparation admission, but **does not require channel covariance**.
Its `method="orthogonal_initial_response"` retains the exact row-sum bound
`generator_norm_upper_bound=N`. With `M=gamma+omega`, it evaluates
`gamma*s-(N^2+M^2)*s^2/2` at `s=min(T,gamma/(N^2+M^2))`. This follows from
the skew initial observed derivative and contractive Taylor remainders;
see the retired [geometry-independent obstruction](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/RESONANCE_FOUNDATIONS.md#structural-channel-distinction).
The original reader keeps `method="quadrature_covariance"` and its stronger
symmetry-specific bound, with no required generator norm. Both methods
retain their full-response, zero-hidden-subset and conditional scopes.
Failure of the original symmetry admission is not evidence of effective loss.

<a id="relational-coefficient-jet"></a>

### Coefficient bounds from a declared initial response jet

`bound_relational_coefficient_from_jet(*, form_bounds, rate_bounds,
acceleration_bounds)` in the [observation owner](../../../src/tnfr/physics/relational_observations.py)
encloses `chi=m1^2/[pi^2*(m1^2-m0*m2)]`. Its
[preparation theorem](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#prepared-coefficient-identification)
requires the specified unforced two-channel law, held common positive capacity,
a nonzero observed spatial mode and initial phase consensus. The function does
not inspect or authenticate these conditions, estimate derivatives from samples,
read a graph or change state. It does not take a supplied beta as its answer.

Each argument is an ordered pair of finite real interval endpoints, lower then
upper. Shared admission preserves exact rational values and otherwise retains
represented real values; Booleans, text, nonfinite values, reversed endpoints,
unordered containers and wrong lengths reject. One-shot iterables are accepted.
The existing 128-bit outward dyadic interval owner encloses all arithmetic and
mathematical pi. Very small exact intervals can widen across zero on this grid;
that loss of resolution produces unavailability, not a zero-signal certificate.

The frozen `RelationalCoefficientJetBounds` retains:

- `form_bounds`, `rate_bounds`, `acceleration_bounds`: admitted, outward-rounded
  jet intervals in one observation's value/time units;
- `squared_rate_bounds` and `restoring_gap_bounds`: the intervals for
  `m1^2` and `m1^2-m0*m2`, with squared rate units;
- `coefficient_bounds`: an enclosing endpoint pair, or `None`;
- `unavailable_reasons`, `arithmetic_method` and explicit conditional `scope`.

No coefficient is returned if the form interval contains zero, the form/rate
product is strictly positive (incompatible with the prepared `e>=0` decay), or
the restoring gap is not proved positive. Reasons distinguish
`initial_form_not_separated_from_zero`, `incompatible_initial_decay`,
`nonpositive_restoring_gap` and `unresolved_restoring_gap`. Multiple reasons can
coexist. A zero-rate interval with negative restoring acceleration can identify
chi zero; critical repeated poles do not make this jet formula singular.

An available interval is not an automatic precision pass or proof that the
model fits the data. The caller must supply uncertainty that actually encloses
the initial derivatives, baseline/gain and clock errors, and declare a useful
width threshold separately. The
[three-sample bounds](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-jet-uncertainty)
require an independent third-derivative bound on the whole sampling interval;
neither three observations nor a solver work residual establishes it.
Misprepared phase or unresolved modal mixtures can yield a plausible but
inapplicable coefficient even when arithmetic succeeds.

For example, exact declared intervals `(1,1)`, `(-3,-3)`, `(7,7)` give restoring
gap 2 and enclose `9/(2*pi^2)`. These numbers illustrate the arithmetic, not a
physical acquisition. `relational_report_to_dict` exports the report's bounds
as exact fraction records and preserves `None` and all reasons. The usual
atomic SDK writer can save that projection; it authenticates no preparation
or calibration. [Routine controls](../../../tests/test_relational_coefficient_identification.py)
exercise input rejection, resolution boundaries, gain/clock covariance and export.

<a id="relational-coefficient-samples"></a>

### Coefficient bounds from three uniformly timed samples

`bound_relational_coefficient_from_samples(samples, *, sample_step,
sample_error_bound, third_derivative_bound)` in the same observation owner
implements the [three-sample theorem](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-jet-uncertainty).
Supply exactly three ordered finite real values at relative times `0,h,2h`,
positive h, nonnegative uniform sample error epsilon and an independently
justified whole-window noiseless C3 bound M3. Shared exact/represented-real
admission rejects Booleans, text, nonfinite values, unordered containers,
wrong sample counts and invalid bound signs before estimation.

The immutable `RelationalCoefficientSampleBounds` retains `samples`,
`sample_step`, `sample_error_bound`, `third_derivative_bound`, exact rational
`rate_estimate` and `acceleration_estimate`, and their `rate_error_bound`
and `acceleration_error_bound`. It delegates the enclosing initial-value and
derivative intervals to `bound_relational_coefficient_from_jet` and retains
the full result as `jet`. Mathematical-pi and final outward-rounding provenance
remain in that nested report; exact rational stencils add no hidden float step.
The shared exporter supports this report, including nested unavailability.

This helper infers neither timing accuracy nor C3 regularity/noise from three
samples. It does not read a graph, fit beta, authenticate preparation or choose
a precision threshold. Known-source computational use is demonstrated by the
[P2 acquisition](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-temporal-acquisition),
whose independent nonlinear and numerical bounds are not general guarantees
for arbitrary samples, graphs or physical measurements. The API changes no
evolution law and adds no `Network` method for this graph-independent arithmetic.

### Normalized contrast between two declared rate intervals

<a id="relational-rate-contrast"></a>

`bound_relational_rate_contrast(*, before_bounds, after_bounds)` in the
[observation owner](../../../src/tnfr/physics/relational_observations.py) bounds
the rate change and `Q=after/before-1`. It consumes two declared intervals,
not a graph or a pair of live states. It installs no law or intervention.
The [K3 protocol](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#normalized-capacity-discriminator)
uses it for a relative-phase rate, but the arithmetic does not authenticate
that preparation or identify which candidate law generated the rates.

Both inputs use the coefficient observer's shared admission: exactly two
ordered finite real endpoints, preserving exact or represented values,
rejecting Booleans, text, unordered containers and reversed endpoints.
The same outward dyadic interval owner supplies arithmetic. The immutable
`RelationalRateContrastBounds` retains `before_bounds`, `after_bounds`,
`change_bounds`, `normalized_change_bounds`, `unavailable_reasons`,
`arithmetic_method` and explicit `scope`. The change retains rate units;
the normalized change is dimensionless. Positive or negative resolved
baselines are allowed. A baseline interval containing zero returns `None`
for the normalized change and `baseline_rate_not_separated_from_zero`;
the undivided change remains available. Lost grid resolution has the same
abstention behavior, not an exact-zero interpretation.

The quotient uses `after/before-1`, avoiding the unnecessary dependency loss
in `(after-before)/before`. Identical nondegenerate intervals nevertheless
do not prove identical rates. The result preserves uncertainty rather than
assuming correlated errors. A common nonzero gain and positive constant
clock conversion cancel in the ideal quotient; different gains/clocks or
additive rate offsets do not. Error and arithmetic budgets remain caller
obligations; extreme scales can widen the fixed-grid enclosure materially.

`relational_report_to_dict` and the shared atomic SDK writer retain exact
fraction endpoints and explicit abstention. There is no automatic precision
verdict or model classification, no derivative estimator in this helper,
and no `Network` wrapper for graph-independent arithmetic. The
[routine controls](../../../tests/test_relational_rate_contrast.py) check
admission, corner containment, signs/scales, dependency and export.

### Rate bounds from three samples, independently of coefficient identification

<a id="relational-rate-samples"></a>

`bound_relational_rate_from_samples(samples, *, sample_step,
sample_error_bound, third_derivative_bound)` supplies the shared three-sample
admission and forward initial-rate stencil. It requires exactly three ordered
finite samples at `0,h,2h`, `h>0`, a nonnegative uniform sample error epsilon,
and an independently justified whole-window bound `|y'''|<=M3`. The initial
rate estimate is `(-3*y0+4*y1-y2)/(2*h)` with error
`4*epsilon/h+M3*h^2/3`. Admission preserves exact or represented real values
and rejects the same invalid domains as the coefficient-sample helper.

The immutable `RelationalRateSampleBounds` retains `samples`, `sample_step`,
`sample_error_bound`, `third_derivative_bound`, `rate_estimate`,
`rate_error_bound`, exact rational `rate_bounds` and conditional `scope`.
Unlike coefficient identification, this stencil requires no phase-consensus
or pure-form-mode preparation. For a phase readout, the caller must supply
a consistent real lift: three wrapped values across a branch cut are not a
smooth signal. The helper authenticates neither this lift nor the clock,
errors, smoothness or preparation. A sample error includes every uncertainty
between the supplied value and the declared ideal observation, including
initialization and numerical error when applicable.

The rate and coefficient sample helpers delegate to the joint sample-jet
owner below, retaining their existing schemas and exact numerical values.
To compare two preparations, pass each sample-rate report's `rate_bounds` to
`bound_relational_rate_contrast`; its own denominator and precision duties
remain applicable. The shared SDK exporter retains exact sample-rate reports.
No coefficient law, graph execution or model classifier is introduced.

### Joint value, rate and acceleration from finite samples

`bound_relational_sample_jet_budget(*, sample_step, sample_error_bounds,
third_derivative_bound, timestamp_error_bounds=(0,0,0),
first_derivative_bound=None, observation_time=0)` in
[the shared observation owner](../../../src/tnfr/physics/relational_observations.py)
prepares a `RelationalSampleJetBudget` without consuming sample values.
The error arguments contain three ordered nonnegative exact/represented
reals; booleans and nonfinite inputs reject. Sample spacing is positive.
The nominal times are `observation_time+(0,h,2h)`. The enlarged evidence
window encloses every possible acquisition time and must be nonnegative.
Both derivatives refer to the first nominal time.

Nonzero timestamp uncertainty requires an independently supplied speed
bound on that entire enlarged window. A C3 bound alone cannot control
timing error. The C3 bound covers at least the nominal stencil window.
These are clock-jitter bounds in one declared clock, not an unknown
clock-scale calibration. The report retains the sample/timing contributions
and differentiation remainder separately, their totals and the uncertainty
of the initial value. Missing speed is valid only for exact timestamps.

`bound_relational_jet_from_samples(samples, **budget_arguments)` admits
three ordered values and returns `RelationalJetSampleBounds` with the
budget, both exact rational estimates, and `value_bounds`, `rate_bounds`
and `acceleration_bounds`. It reuses one set of stencil arithmetic for
both legacy adapters. The shared SDK exporter supports both new reports
through `relational_report_to_dict` and the existing atomic JSON writer.
See the retired [joint error proof](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_ENVIRONMENTAL_MEMORY.md#sine-finite-sample-admission)
for the unequal-error coefficients and error/spacing tradeoff.

Angular values must describe one supplied continuous real lift. No
automatic unwrapping or smoothness estimate is inferred from the samples.
The resulting boxes are conservative, correlated observations; compatibility
with them does not establish a trajectory fitting the entire raw record.

### Static K3 phase-sampling certificate

<a id="relational-capacity-sampling"></a>

`certify_relational_capacity_sampling()` in
[`tnfr.research.relational_capacity_discriminator`](../../../src/tnfr/research/relational_capacity_discriminator.py)
recomputes the fixed [K3 temporal admission](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#capacity-discriminator-temporal-admission).
It has no response inputs. Its immutable report retains the exact prior,
mathematical-pi preparation enclosures, six-coordinate box, chart/metric
bounds, four candidate/arm derivative and first-exit results, and declared
sample/rate error budgets. Unresolved fixed admissions raise rather than
returning an unsupported certificate. `to_dict()` reuses the exact dataclass
projection; the usual atomic writer can save it without adding this research
certificate to the engine's SDK report registry.

The private candidate-field expressions are interval verification algebra
for this fixed K3 reference. They install no countermodel into native
execution and do not evolve a graph. The certificate proves a common
whole-window derivative bound, not that any instrument or numerical sample
source meets the supplied absolute-error ceiling. Exact preparation, affine
timing and supplied coefficients retain the theorem's stated scope.

### Bounded K3 phase-sampling response

<a id="relational-capacity-response"></a>

`prepare_relational_capacity_response()` in the same research owner returns
a fixed immutable protocol. It recomputes prior-domain and seventh-derivative
remainder bounds without evaluating sampled endpoints. The declaration fixes
source beta one, polynomial order six, the two laws and two capacity arms,
three sample times, prediction intervals and all precision gates.
`evaluate_relational_capacity_response(protocol)` rejects a changed protocol
before explicitly evaluating the bounded software source. These Python calls
do not authenticate a prior file freeze; the
[producer](../../../benchmarks/relational_capacity_sampling_response.py) supplies
separate `--prepare` and evaluation invocations with checked source/runtime
and archive hashes, exclusive output and no refinement or retry.

The exact response retains each case's six-coordinate initial coefficients,
whole-box seventh coefficients, polynomial/remainder/state sample enclosures,
phase-contrast midpoints/radii and shared sample-rate report. Per-law analysis
retains normalized contrast, positive baseline, exact corner hull, arithmetic
inflation and individual acceptance verdicts. Partial cases and reasons
remain available on failure. `completed` means all cases produced admitted
samples; `passed` additionally requires all frozen discrimination checks.
Exact `to_dict()` projection preserves the evidence and its separate scope.

The [mathematical owner](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#capacity-discriminator-sampled-response)
proves the enclosure and defines the decision. This verification instrument
does not change native network evolution or infer a physical law. Its known
source labels are used for software acceptance, not supplied to the neutral
sample-rate or contrast observers as fitted answers.

<a id="relational-acquisition-audit"></a>

### Read-only retained coefficient-acquisition audit

`audit_relational_coefficient_record(record, *, protocol)` in
[`tnfr.research.relational_acquisition`](../../../src/tnfr/research/relational_acquisition.py)
checks the retained known-source P2 v1 record against an independently supplied
frozen protocol. It verifies the supported preparation/model/observation and
clock declarations, whole-window bounds, each saved state/rate contrast and
numerical defect, accumulated error, sample report and original decisions.
Malformed or contradictory mappings raise; a partial acquisition or failed
analysis retains no coefficient. It neither constructs a graph nor imports a
producer or evolves state.

`audit_relational_coefficient_acquisition(response_path)` additionally reads
the sibling `.protocol.json` and `.source.zip`. It uses the shared strict JSON
reader, binds the embedded protocol to the original, verifies its digest and
the source archive's inventory/member digests, and delegates reconstruction
to the same owner. The archive is read without extraction; encrypted/unsupported
compression rejects. Work budgets allow at most 4096 steps, 32 MiB per stored
file and 128 MiB of expanded source content. These are audit policies, not
physical constants. Current installed source/runtime is not required to match
the historical archive; no replay compatibility verdict is inferred.

The frozen `RelationalAcquisitionAudit` exposes `status`, `consistent`,
`completed_steps`, `acquisition_complete`, `recorded_passed`,
`reconstructed_passed`, optional `sample_bounds`, `unavailable_reasons` and
`scope`. `status="consistent"` reports internal agreement, not experiment
success: an original negative decision remains false. Missing files return
`"unavailable"` and invalid records return `"inconsistent"`, with unavailable
conclusions as `None`. A complete frame window can still have failed or
unavailable coefficient analysis. `to_dict()` projects nested sample evidence
through the existing exact exporter for the usual atomic writer.

The [proof and original evidence](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-temporal-acquisition)
retain their own scope. Consistent bytes/arithmetic do not authenticate an
executed history, trusted chronology, dependency binaries, parameter-blind
uncertainty or physical admission. The audit never overwrites artifacts or
changes the original prediction/precision rule. See
[usage](../../guides/relational/OBSERVATION_AND_INFORMATION.md#audit-saved-acquisition-evidence-without-replay)
and [routine negative controls](../../../tests/test_relational_acquisition_audit.py).
