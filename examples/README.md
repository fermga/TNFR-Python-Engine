# TNFR examples

Examples exercise organized mathematical objects, their evolution, interaction
and observation under explicit laws. Choose a capability and its assumptions
before running an instrument. File numbers are stable identifiers. The
[theory index](../theory/README.md) locates the chapters that define each
model. The [research program](../theory/RESEARCH_PROGRAM.md#research-current-question)
selects the active question.

## Begin with the reference law

Install the repository and run the reference law of the canon on two units:

```bash
python -m pip install -e .
python examples/01_foundations/pulse_two_units.py
```

[The example](01_foundations/pulse_two_units.py) prepares two equal units
that can relate, a tenth of a turn apart and with no relation. The unit
ahead emits first, its emission writes a relation and raises the other by
one step of the exchange, and from the next emission on the two emit as one.
The script prints the emissions of each unit, the parts of the medium, the
coherence that it holds on its relations and the word of each unit. No
selector and no supplied word takes part: each operator occurs at an event of
the law. It then runs the same law in closed form, on the exact kernel, and
says how far the two executions stand from each other. The [pulse foundations](../theory/PULSE_FOUNDATIONS.md) state the
base, and the law is a selected one that is compared with no data.

## Begin with an organized mathematical object

The examples below belong to the earlier formalization. Run its introductory
example:

```bash
python -m pip install -e .
python examples/01_foundations/01_hello_world.py
```

[Example 01](01_foundations/01_hello_world.py) prepares a five-node cyclic
organization with nonuniform signed form, circular phase and held capacity.
Under its explicitly selected native relational law, the SDK certifies a
winding-one recovery class, executes one shared finite step and assesses the
resulting state again. The report retains the full state and law: winding
identifies a geometric class, not everything needed to predict the object's
response.

The initial organization is supplied. Each capture certificate supports ideal
continuous recovery from its own snapshot; the computed finite-step response
and numerical defect are separate evidence. This provides a small working
object whose geometry, dynamics and recovery conditions can be inspected.
Continue with the [recovery-report guide](../docs/guides/relational/RELATIONAL_CAPTURE_AND_MEMORY.md#read-an-organized-objects-recovery-report)
and [native execution guide](../docs/guides/relational/RELATIONAL_EXECUTION.md#execute-the-conditional-relational-model).

Choose the continuation that answers your question:

| Capability | Entry point | Evidence and scope |
| --- | --- | --- |
| Evolve a prepared organization and account for regional exchange | [Example 180](08_emergent_geometry/180_relational_exchange.py) | Four joint native-law steps, unequal and zero capacities, storage increments and Euler defects; detached two-ring snapshots compare capture hypotheses |
| Give units a rhythm with one local rule | [Floor emission](01_foundations/floor_emission_rhythm.py) | Three joined units, each on a held sink, executed by the registered Emission and, on request, Reception. An option of the reference law that the set as it stands does not hold: the [first set](../theory/FLOOR_EMISSION_ORGANIZATION.md#threshold-rule-decision), with a floor on the form of a unit; the support, sink, floor and boost are supplied. |
| Apply a supplied operator word | [Reproducible study](01_foundations/reproducible_study.py) and [CLI/SDK guide](../docs/CLI_AND_SDK.md) | A retained study declaration and finite execution report; grammar, target state and event admission are separate from continuous recovery |

The first route extends the native introductory object. The other routes
select different execution contracts; a theorem or certificate transfers only
when its complete premises match. A study export is not a resumable checkpoint.

## Start with the intended task

| Directory | Use and authority | Interpretation |
| --- | --- | --- |
| `01_foundations` | Organized-object introduction, SDK and [grammar scope](../theory/DIAGNOSTIC_AND_GRAMMAR_SCOPE.md) | Prepared objects with conditional recovery, supplied words and state ensembles |
| `02_physics_regimes` | [Diffusion certificates](../theory/TNFR_DIFFUSION_STABILITY_THEOREM.md), operator events and diagnostics | Read each model's hypotheses; a diagnostic decrease is not general stability |
| `08_emergent_geometry` | [Scale/geometry bridge](../theory/TNFR_SCALE_GEOMETRY_AND_BRIDGE.md), structural diffusion and native relational exchange | Separate prescribed geometry, observed structure and autonomous generation |

Use `rg --files examples -g "*.py"` for the current file inventory. A finite
fixture may recur as a controlled comparison without constituting a second
implementation of its governing law.

Optional dependencies vary by script. Plotting examples require `viz-basic`.
Read module
docstrings and available `--help` before an explicit run; the directory is not an
instruction to execute every file. Importing a demonstration does not start its
command-line workflow. Some demonstrations configure imports or plotting
defaults at module scope, so this is not a promise of side-effect-free imports.
Package ownership belongs to [Architecture](../ARCHITECTURE.md), and verification
requirements to [Testing](../TESTING.md).

## Retained controls and shared owners

[Example 04](01_foundations/04_operator_sequences.py) is a supplementary
grammar control: it compares flat word admission with an independent,
illustrative pressure proxy. It executes no operators on an evolving object.
When adding operator events, use the [event contracts](../docs/contracts/OPERATOR_EVENTS.md)
and their live-state prerequisites as well as grammar admission.

[Example 10](01_foundations/10_simplified_sdk_showcase.py) surveys supplied
topology builders, templates and configured SDK operations. Use it as a
construction reference.

Use the domain and execution contracts for
[signed-form admission](../tests/test_nodal_solver_epi_scope.py),
[circular U3 admission](../tests/operators/test_u3_hard_invariant.py),
[field availability](../tests/sdk/test_nfr_observation_scope.py) and
[grammar observations](../tests/operators/test_grammar_observations.py).

For declared diffusion use [99](08_emergent_geometry/99_structural_diffusion.py) and, for the Dirichlet dissipation of that channel, [135](08_emergent_geometry/135_arrow_of_time_h_theorem.py).
Prescribed phase/form response belongs to [179](08_emergent_geometry/179_phase_form_driven_response.py).
Source recovery for retired examples belongs to the
[recovery index](../theory/research/archive/README.md#recovery-records);
interface changes belong to the [API migrations](../docs/API_CONTRACTS.md#removed-unsupported-helpers).

## Diffusion and runtime evidence

These supplementary controls reuse the
[diffusion stability owner](../theory/TNFR_DIFFUSION_STABILITY_THEOREM.md).
The table distinguishes an exact declared model from finite engine evidence.
Detailed bounds and assumptions remain in that owner instead of being duplicated
as a second theorem ledger here.

| Entries in `02_physics_regimes/` | What they demonstrate | Boundary |
| --- | --- | --- |
| [161](02_physics_regimes/161_core_research_trajectory.py), [162](02_physics_regimes/162_hybrid_epi_stability.py) | Restricted S16 and affine-reset controls | Declared pure-EPI/hybrid models |
| [163](02_physics_regimes/163_reception_runtime_bridge.py), [164](02_physics_regimes/164_resonance_runtime_bridge.py), [165](02_physics_regimes/165_operator_event_relaxation.py) | Local operator and event-time binding | Captured runtime maps, not arbitrary operators |
| [166](02_physics_regimes/166_event_remesh_reference_family.py), [167](02_physics_regimes/167_reversible_eigenmode_reference.py), [168](02_physics_regimes/168_runtime_reversible_eigenmode_reference.py) | Modal reference, Euler refinement and finite binary64 defects | Conditional exact-real refinement differs from runtime convergence |
| [169](02_physics_regimes/169_event_remesh_causal_runtime.py), [170](02_physics_regimes/170_runtime_remesh_block_margin.py) | Causal cycle receipts and finite block margins | One invocation/block does not certify future stability |
| [171](02_physics_regimes/171_remesh_schedule_policy_stability.py), [172](02_physics_regimes/172_runtime_remesh_relative_defect.py), [173](02_physics_regimes/173_binary64_remesh_relative_defect.py) | Conditional history envelopes and represented-number defects | Required gain/defect hypotheses are separate from their finite measurements |
| [174](02_physics_regimes/174_binary64_p2_reception_remesh_stability.py), [175](02_physics_regimes/175_runtime_p2_reception_stage.py), [176](02_physics_regimes/176_runtime_p2_reception_remesh_sequence.py), [177](02_physics_regimes/177_runtime_p2_reception_remesh_policy.py) | Restricted P2 half-Reception and alpha-one REMESH composition | Numeric kernels, one stage, finite sequence and revalidated policy have distinct scopes |
| [178](02_physics_regimes/178_half_alpha_antisymmetric_remesh_class.py) | Restricted antisymmetric binary64 REMESH class | REMESH invariance alone is not complete-runtime invariance |
| [17](02_physics_regimes/17_conservation_law_demo.py), [29](02_physics_regimes/29_lyapunov_stability_demo.py), [33](02_physics_regimes/33_complex_field_unification.py), [34](02_physics_regimes/34_conservation_protocol_suite.py), [36](02_physics_regimes/36_grammar_violation_detector.py), [37](02_physics_regimes/37_operator_tetrad_synergy.py), [38](02_physics_regimes/38_grammar_energy_landscape.py), [39](02_physics_regimes/39_nodal_equation_decomposition.py) | Finite diagnostics: structural balance, the Lyapunov policy, the complex phase field, operator and tetrad responses and the decomposition of the nodal row | Diagnostics of declared trajectories; none is a conservation law, a stability theorem or a selection rule |

## Geometry and phase/form response

Run the native evolution continuation with:

```bash
python examples/08_emergent_geometry/180_relational_exchange.py
```

Its detached certificate comparison distinguishes exact-reflection, full-state
local and sector hypotheses. An unavailable narrower certificate can coexist
with an admitted broader one. Read the [execution guide](../docs/guides/relational/RELATIONAL_EXECUTION.md#execute-the-conditional-relational-model)
for law and storage premises.

The [scale bridge](../theory/TNFR_SCALE_GEOMETRY_AND_BRIDGE.md) owns effective
geometry and observation closure. The tetrad is a required diagnostic interface,
not a proven complete state; reflection equivalence and loss of hidden state are
separate questions.

[The unified-field showcase](08_emergent_geometry/unified_fields_showcase.py)
compares seeded supplied states on a path, cycle and barbell using the shared
snapshot readout. It executes no operators or evolution. Its optional plot
reports descriptive field statistics and explicitly leaves temporal conservation
unavailable.

[Example 179](08_emergent_geometry/179_phase_form_driven_response.py) checks a
prescribed rotating phase contrast and its derived EPI response on the six-node
prism. It evaluates detached analytic snapshots rather than a native trajectory.
The [phase/form owner](../theory/nodal/PHASE_FORM_EXCHANGE.md#16-phase-and-form-directed-exchange-frames-and-the-moving-mean)
states the exact assumptions, moving mean and same-input contraction scope.
The imposed phase clock is not a derived autonomous maintenance mechanism.

```bash
python examples/08_emergent_geometry/179_phase_form_driven_response.py --output-dir output/phase_form_driven_response
```

Optional plots require the `viz-basic` extra. Retained outputs are the
[figure](../docs/assets/phase_form_driven_response/phase_form_driven_response.png),
[JSON](../docs/assets/phase_form_driven_response/phase_form_driven_response.json)
and [CSV](../docs/assets/phase_form_driven_response/phase_form_driven_response.csv).
Their recorded residuals and refinements are finite evidence, not autonomous
formation or a physical identification.
