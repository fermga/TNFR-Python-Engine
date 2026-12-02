# Read-only source-entry method inventory

This inventory reads existing implementation and test contracts. It performs
no interval arithmetic, trajectory, derivative evaluation, source-width
calculation, test or historical producer replay. The source state is bound by
`baseline.json`; method feasibility and scientific admission remain pending.

## Existing owners and their actual capabilities

| Owner | Reusable capability | Boundary for this task |
| --- | --- | --- |
| `src/tnfr/mathematics/_rational_interval.py:63` | Immutable exact-Fraction endpoints, rounded outward on a fixed 128-bit dyadic grid; exact rational `width`, `radius` and `midpoint` properties. | The grid is fixed. A non-dyadic rational point can have positive enclosure width. Neither a midpoint nor a rounded display replaces a retained interval. |
| `src/tnfr/mathematics/_interval_taylor.py:25` | Shared interval solution jets, elementary derivatives and order limit 16. | A field must return all coordinates at matching jet order and retain its elementary-function branch/domain premises. |
| `src/tnfr/mathematics/_validated_taylor.py:174` | Strict whole-time Picard admission, center Taylor polynomial, whole-tube next derivative and signed-diagonal/absolute-off-diagonal comparison propagation of initial radii. | State dimension is 1..24 through the comparison owner. It returns a certificate or retained failed tube/reason; it does not select a total horizon, retry policy or convergent target. Absolute off-diagonal comparison is not automatically a contraction certificate. |
| `src/tnfr/mathematics/_validated_taylor.py:250` | Direct source-box Taylor coefficients for every initial point, without interval-Jacobian comparison; correlated increments omit the common order-zero coordinate before arithmetic. | Dimension 1..64. This can accommodate thirty coordinates numerically, but no full native field/domain adapter or sufficiently narrow result follows from that capacity. It is not inherently a shrinking-error method. |
| `src/tnfr/mathematics/_validated_metric.py:317` | A retained SPD-metric ball with propagated radius and local Taylor/arithmetic error, preserving a negative proved growth rate when available. A caller may supply its proved rate or request whole-tube interval-Jacobian/PSD certification within a fixed bracket. | Dimension remains 1..24; `abs(gamma*h)<=1`, exact metric admission and whole-tube growth hypotheses apply. No bracket expansion or proof of contraction is supplied automatically. Coordinate projections do not replace the retained ball or shrink its radius. |
| `src/tnfr/research/native_capacity_selection.py:69` | Complete six-coordinate copied/reflected model `(q,r,a,b,s,t)` on the two-C5/two-bridge support, with `e=w=1/2`, `beta=kappa=1`. Dynamic capacity rows are retained; held capacity is a separately selected law. | This is an invariant-slice proof adapter, not the thirty-coordinate dynamic-capacity executor. It cannot transport an open full-state source family or off-slice uncertainty without a separate complete-state argument. |
| `src/tnfr/research/native_capacity_selection.py:97` | Whole-box regularity, protected-rectangle and storage capture; consensus sector zero is valid. `step` delegates once to shared Taylor and preserves unsuccessful evidence. | Protected capture is not AR15 entry. Positivity includes reconstructed `u=5-2s-2t`, all consumed resultants and the strict sinc-jet domain. The exact reconstruction retains the mean-one constraint rather than repairing it by projection. |
| `src/tnfr/physics/relational_transit.py:213` | Historical four-coordinate reflected unit-capacity transit and retained whole-time certificates. | Its public certificate has held unit capacities. The DA nominal source may use the invariant uniform-capacity branch only with its law/symmetry association retained; this does not turn its certificate into full-state source-family transport. |
| `src/tnfr/research/artifact_io.py:47` | Exact tagged numerator/denominator admission, duplicate-safe JSON reader integration, immutable outputs, SHA receipts and archive verification. | Generic tree encoding also permits metadata scalars; an interval consumer must explicitly admit exact endpoint records and its own schema/domain. Hash matching establishes byte association, not mathematical validity. |

The shared Picard search has a fixed sixteen-inflation work policy and an
outward buffer. A failure is method/domain unavailability, not a singularity
or non-entry theorem. None of these kernels implements a task-wide resource
budget or licenses replay of a historical producer.

## Retained interval representation and source distinctions

- The DA record at
  `docs/assets/relational_capture_response/continuous-transit.audit.json`
  stores `certificate.report.endpoint` as four `lo`/`hi` records, each with
  exact integer `numerator` and positive `denominator`. Its protocol and
  archived source are separate required associations.
- The W record at
  `artifacts/native-selection-witness-20261028/paired-result.json` stores
  per-model endpoint boxes in the same endpoint format. The requested native
  comparison consumes its **dynamic** branch; a held-branch result is a
  distinct complete-law result. No widths or target distances were computed
  in this inventory.
- Retain original bytes and tags before admission. Read with `json_loads`,
  admit each endpoint with `exact_record`, check ordering, then use `I(lo,hi)`.
  Existing dyadic endpoints should reproduce their admitted bounds exactly;
  no conversion to float or decimal, midpoint replacement, undocumented
  interval tightening or source reset is justified.
- Width is derived from the retained endpoints as the exact rational
  `hi-lo`; any saved width is a derived value to compare, not a substitute for
  the original endpoints. Keep coordinate order, phase lifts, support, time,
  capacities and the source/field associations alongside the interval.
- A retained numerical enclosure of one exact historical trajectory is not
  automatically an open full-state source family. Reduced-coordinate boxes
  may cover only reflected states. DA's nominal uniform capacity and W's
  dynamic nonuniform capacity must not be merged or reset to a common target.

## Reuse without recomputing historical trajectories

`reconstruct_box_taylor_arithmetic` and `reconstruct_box_taylor_partial`
(`_validated_taylor.py:323,387`) can rebuild arithmetic from an already
admitted direct-source-box certificate without calling its field. They do
not certify derivative enclosures, Picard margins or source provenance. Their
required series/remainder schema is not automatically supplied by a historical
`ValidatedTaylorStep`, which retains different evidence. A mathematical
reduction or data conversion must preserve the actual proof premises.

`relational_formation_robustness.py` illustrates a source-bound historical
reader and exact endpoint decoding. Its public audit also evaluates interval
derivative bounds for a different changed-law question; importing and calling
that audit is not required for this inventory and was not done.

The metric owner is the relevant existing alternative if componentwise
wrapping prevents a useful continuation: it can retain correlations through
a proved metric radius. It still needs a declared metric, a supported state
dimension and a contraction/growth proof on the actual source tube. This is
a candidate method capability, not evidence that the stored sources can
reach AR15 with useful budgets. A reduced reference continuation and full-state
source-family entry must be evaluated as distinct scopes.

Existing tests were read only: `test_native_capacity_selection.py` checks
native full-row comparisons, mixed capacity jets, the omitted central
resultant and failed-step delegation; `test_validated_box_taylor.py` and
`test_validated_taylor_arithmetic.py` distinguish whole-source uncertainty,
correlated increments and arithmetic reconstruction; the metric tests declare
manufactured analytic fields rather than replaying the research sources.
