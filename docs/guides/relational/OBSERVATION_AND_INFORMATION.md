# Shared observations, information and finite-sample bounds

Regional and source-relative observations, exact linear information and finite-sample evidence.

Part of [Regional and relational SDK workflow index](../REGIONAL_AND_RELATIONAL.md). Section links remain stable; hypotheses and model changes remain local to each result.

## Observe regional form and its nodal response

Supply an ordered partition into three-node regions. The order fixes their
reporting frames. This example evaluates configured pressure explicitly;
newly created nodes need not carry stored pressure:

```python
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.sdk import TNFR

network = TNFR.create(6, seed=42).ring()
default_compute_delta_nfr(network.G)
regional = network.regional_form(((0, 1, 2), (3, 4, 5)))
print(regional.regions[0].intensity, regional.regions[0].phase_estimate)
```

The detached report retains means, Cartesian contrasts, cross-region Gram data
and instantaneous rates from `nu_f * stored_DeltaNFR`. It does not refresh
pressure, read primitive phase or measure an elapsed interval. Zero contrast
has no form angle; exact Cartesian/Gram data remain available. Scalar EPI
admission and exact-versus-estimated fields follow the
[form observation contract](../../../theory/nodal/DERIVED_FORM_PHASE.md#collective-interaction-closure-and-relational-state).

To test an independently supplied affine law, use
`tnfr.physics.derive_regional_affine_closure(nodes, regions, generator=G, source=b)`.
Here `b` is a **form rate**, not a pressure or a rate reconstructed from the
response. Inspect `all_state_closed`; projected coefficients alone do not
establish autonomous reduced dynamics. See the
[affine-source theorem](../../../theory/nodal/DERIVED_FORM_PHASE.md#held-affine-source-closure).
These exact Python reports contain `Fraction` values and are not `StudyResult`
JSON or resumable checkpoints.

### Retain orientation relative to a held source

Continue the six-node preparation with an independently declared held source:

```python
# Continue the six-node preparation above; b is a declared model input.
b = (1, -1, 0, 0, 0, 0)
relative = network.source_relative_form(((0, 1, 2), (3, 4, 5)), held_source_rate=b)
print(relative.relative_real, relative.contrast_reconstructible)
```

The report embeds `form` and retains orientation relative to the supplied source
contrasts. A source constant inside every region provides no contrast reference;
`contrast_reconstructible=False` preserves that limitation. A changing source
requires a different rate calculation. The
[source-relative owner](../../../theory/nodal/DERIVED_FORM_PHASE.md#source-relative-engine-integration)
defines exact scaling and reconstruction scope; this flag does not identify
primitive phase/capacity or justify the source physically.

## Bound a prepared coefficient response

These graph-independent functions apply the
[prepared-mode identification theorem](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#prepared-coefficient-identification).
They do not infer phase preparation, modal isolation, baseline/gain or an affine
clock from a plausible scalar waveform. They identify a coefficient combination
conditionally, not the correct nonlinear law or a physical constant.

For independently declared initial value/rate/acceleration intervals:

```python
from tnfr.physics.relational_observations import bound_relational_coefficient_from_jet

jet = bound_relational_coefficient_from_jet(
    form_bounds=(1, 1), rate_bounds=(-3, -3), acceleration_bounds=(7, 7)
)
if jet.coefficient_bounds is None:
    print(jet.unavailable_reasons)
else:
    print(jet.coefficient_bounds)  # Exact outward endpoints; not a precision verdict.
```

For samples at `0,h,2h`, supply independent sample-error and whole-window C3
bounds. This next example is an **exact synthetic quadratic**
`y(t)=1-3*t+7*t*t/2`, not an acquired TNFR trajectory. Zero error and zero third
derivative are justified by that supplied polynomial, not inferred from three
samples:

```python
from fractions import Fraction
from tnfr.physics.relational_observations import bound_relational_coefficient_from_samples
from tnfr.sdk import export_to_json, relational_report_to_dict

samples = bound_relational_coefficient_from_samples(
    (1, Fraction(423, 512), Fraction(87, 128)),
    sample_step=Fraction(1, 16),
    sample_error_bound=0,
    third_derivative_bound=0,
)
assert samples.rate_estimate == -3
assert samples.acceleration_estimate == 7
if samples.jet.coefficient_bounds is None:
    print(samples.jet.unavailable_reasons)
else:
    print(samples.jet.coefficient_bounds)
export_to_json(relational_report_to_dict(samples), "coefficient-samples.json")
```

Inspect the nested `jet`, and keep an independently frozen useful-width policy
separate from availability. Actual numerical/acquired samples require their own
error, timing and regularity evidence. The
[jet](../../contracts/relational/OBSERVATION_AND_INFORMATION.md#relational-coefficient-jet) and
[sample contracts](../../contracts/relational/OBSERVATION_AND_INFORMATION.md#relational-coefficient-samples)
own admission and report fields; the
[known-source P2 control](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-temporal-acquisition)
supplies one specific nonlinear/numerical budget, not a general measurement
model. There is no corresponding `tnfr network` execution mode.

### Compare two independently bounded rates

For the [matched capacity test](../../../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#normalized-capacity-discriminator),
normalize the changed rate by its own initial baseline. Supply independently
justified intervals in a common gain and clock. These illustrative bounds
are declared arithmetic inputs, not acquired TNFR data:

```python
from fractions import Fraction
from tnfr.physics.relational_observations import bound_relational_rate_contrast

contrast = bound_relational_rate_contrast(
    before_bounds=(Fraction(99, 100), Fraction(101, 100)),
    after_bounds=(Fraction(91, 100), Fraction(93, 100)),
)
if contrast.normalized_change_bounds is None:
    print(contrast.unavailable_reasons)
else:
    print(contrast.normalized_change_bounds)
```

The [rate-contrast contract](../../contracts/relational/OBSERVATION_AND_INFORMATION.md#relational-rate-contrast)
owns admission, units and resolution limits. The usual
`relational_report_to_dict(contrast)` projection preserves exact endpoints
and availability. Neither this ratio nor a native field snapshot authenticates
the preparation, the rate-error budget or a physical observation.

For temporal observations, first obtain each rate with
`bound_relational_rate_from_samples`. This synthetic cubic demonstrates the
stencil without assuming the coefficient-identification preparation:

```python
from fractions import Fraction
from tnfr.physics.relational_observations import bound_relational_rate_from_samples

h = Fraction(1, 64)
rate = bound_relational_rate_from_samples(
    tuple(1 + 2*t + t**3 for t in (0, h, 2*h)),
    sample_step=h, sample_error_bound=0, third_derivative_bound=6,
)
assert rate.rate_bounds[0] <= 2 <= rate.rate_bounds[1]
```

The cubic supplies its exact C3 bound. Actual phase samples need a consistent
lift and independent bounds for the entire window. Compute one report per
matched preparation, then pass their `rate_bounds` as `before_bounds` and
`after_bounds` to the contrast observer. The
[sample-rate contract](../../contracts/relational/OBSERVATION_AND_INFORMATION.md#relational-rate-samples)
defines these obligations; the coefficient estimator is not a substitute for
a general phase-rate observation.

The fixed K3 derivative/domain budget can be recomputed without acquiring
samples or evolving a graph:

```python
from tnfr.research.relational_capacity_discriminator import (
    certify_relational_capacity_sampling,
)

admission = certify_relational_capacity_sampling()
assert admission.rate_error_bound < admission.rate_error_limit
```

Its [contract](../../contracts/relational/OBSERVATION_AND_INFORMATION.md#relational-capacity-sampling)
distinguishes the four static candidate/arm checks from a response acquisition.
An available admission does not prove that actual samples satisfy its error
ceiling.

### Audit saved acquisition evidence without replay

```python
from tnfr.research.relational_acquisition import audit_relational_coefficient_acquisition

audit = audit_relational_coefficient_acquisition(
    "artifacts/research/relational_coefficient_acquisition/result.json"
)
if audit.consistent:
    print(audit.completed_steps, audit.recorded_passed, audit.reconstructed_passed)
else:
    print(audit.status, audit.unavailable_reasons)
```

The response, sibling protocol and source archive must be retained together.
Missing local files return `unavailable`; conflicting evidence returns
`inconsistent`. A consistent failed acquisition remains failed. The audit reads
saved fields and reconstructs their error chain without invoking the producer,
evolving a graph or rewriting the files. It does not authenticate acquisition
chronology or admit a physical model. The
[audit contract](../../contracts/relational/OBSERVATION_AND_INFORMATION.md#relational-acquisition-audit)
and [instrument guide](../../../benchmarks/README.md#read-only-temporal-acquisition-audit)
own the supported record and command boundary.
