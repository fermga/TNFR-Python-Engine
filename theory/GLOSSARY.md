# TNFR concept glossary

Use these concept cards to distinguish what a model assumes, what follows
from it, what the engine implements and what remains open. Definitions and
proofs belong to the linked technical chapters of the
[research program](RESEARCH_PROGRAM.md#research-objective); its
[decision procedure](RESEARCH_PROGRAM.md#research-selection) owns priorities.
This glossary is an index of those meanings, not a second plan or proof.
For a first reading, use the [conceptual core](CONCEPTUAL_CORE.md): it connects
state, identity and complete laws, then traces claim dependencies and works
through progressively richer examples. Return here for the maintained concept
classification and to the linked technical owner for its definition or proof.

**Canonical** has two scoped uses. Said of a file, registry or contract, it means the single maintained owner, with its stated scope. Said of a structural or dynamical claim, it means that the claim holds for the reference law of the canon, the [pulse law](#pulse-law), or for a description shown to be that law, a restriction of it or a limit of it, under the [constitutive premise](FUNDAMENTAL_THEORY.md#operator-grammar-constitutive-premise): a maintained law such as the native relational flow is not canonical in that second sense. The suffix `_CANONICAL` on a constant names a configured default. None of these uses means uniquely derived or physically established.
**Fundamental** refers to a primitive or an identity of a declared model;
its premises remain revisable. **Emergence** needs a dynamical result, not
only a computed quantity, configured event, nested graph or assigned label.

Each card separates **basis**, **emergence** and **status**. A maintained
conditional theorem and a maintained diagnostic are different kinds of
knowledge. A candidate retains an unresolved proposal. Mathematical proof,
represented arithmetic, finite observation and empirical identification
remain distinct evidence; the linked premises determine what transfers.

Dependencies concern definitions or justifications, not dynamical edges.
Their acyclic declaration does not exclude coupled form/phase feedback.
Edit these cards in `theory/GLOSSARY.md` and regenerate their index with
`python scripts/check_documentation.py --write-generated`. Preserve concept
IDs and update the definition/proof owner before changing its summary.

<!-- BEGIN GENERATED CONCEPT INDEX -->

| Concept | Basis | Emergence | Status |
| --- | --- | --- | --- |
| [Pulse law](#pulse-law) | constitutive | not-claimed | maintained |
| [Unit, medium and relation](#unit) | primitive | not-claimed | maintained |
| [Event and emission](#emission) | constitutive | not-claimed | maintained |
| [Nodal balance](#nodal-balance) | identity | not-claimed | maintained |
| [Structural frequency](#structural-frequency) | derived | conditional | maintained |
| [Stage](#stage) | derived | not-claimed | maintained |
| [Coherence of a medium](#relational-coherence) | derived | conditional | maintained |
| [Form (EPI)](#epi) | primitive | not-claimed | maintained |
| [Reorganization capacity (nu_f)](#capacity) | primitive | not-claimed | maintained |
| [Primitive phase (phi, theta)](#phase) | primitive | not-claimed | maintained |
| [Support, conductance and distance](#support) | primitive | not-claimed | maintained |
| [Structural clock](#clock) | primitive | not-claimed | maintained |
| [Fractal-Resonant Node (NFR)](#nfr) | primitive | not-claimed | maintained |
| [Structural pressure (DeltaNFR)](#pressure) | constitutive | not-claimed | maintained |
| [Nodal equation and complete closure](#nodal-equation) | identity | not-claimed | maintained |
| [Conditional relational exchange law](#relational-law) | constitutive | not-claimed | maintained |
| [Relative resultant, phase metric and mobility](#phase-metric) | derived | not-claimed | maintained |
| [Joint storage and signed exchange work](#storage-work) | derived | not-claimed | maintained |
| [Pure-EPI diffusion and relaxation](#diffusion) | derived | conditional | maintained |
| [Conditional pattern formation and recovery](#pattern-recovery) | derived | conditional | maintained |
| [Derived form geometry](#form-geometry) | derived | not-claimed | maintained |
| [Derived hidden-state memory](#hidden-memory) | derived | not-claimed | maintained |
| [Retained relational phase offset](#retained-phase-offset) | derived | conditional | maintained |
| [Supplied bridge interfaces](#attachment) | derived | not-claimed | maintained |
| [Cycle winding](#winding) | derived | not-claimed | maintained |
| [Coherence read-out (C)](#coherence) | diagnostic | not-claimed | maintained |
| [Pressure/rate equilibrium test](#equilibrium) | diagnostic | not-claimed | maintained |
| [Sense Index (Si)](#sense-index) | diagnostic | not-claimed | maintained |
| [Structural-field tetrad](#tetrad) | diagnostic | not-claimed | maintained |
| [Structural potential (Phi_s)](#potential) | diagnostic | not-claimed | maintained |
| [Phase gradient magnitude](#phase-gradient) | diagnostic | not-claimed | maintained |
| [Circular phase curvature (K_phi)](#phase-curvature) | diagnostic | not-claimed | maintained |
| [Coherence length (xi_C)](#coherence-length) | diagnostic | not-claimed | maintained |
| [Structural currents and balance diagnostic](#balance-diagnostic) | diagnostic | not-claimed | maintained |
| [Named structural operators](#operators) | constitutive | not-claimed | maintained |
| [Grammar and automatic selection](#grammar) | policy | not-claimed | maintained |
| [Thresholds, gains and numerical tolerances](#thresholds) | policy | not-claimed | maintained |
| [Physical constituents from TNFR](#physical-emergence) | hypothesis | not-claimed | candidate |

<!-- END GENERATED CONCEPT INDEX -->

<!-- BEGIN CONCEPT CARDS -->

## The reference law of the canon

<a id="pulse-law"></a>

### Pulse law

- **Status:** maintained
- **Basis:** constitutive
- **Emergence:** not-claimed
- **Definition:** The reference law of the canon since 2026-12-09: between events the forms of a medium follow the nodal row with the form term of its pressure alone; a unit emits at a floor on its pressure; it keeps a memory of its emissions, with a gate of a quarter turn; a relation is written from the resonance of its two units; and an exchange moves capacity along the pairs. It is the floor rule set as it stands.
- **Domain:** A medium of units with positive rates and forms above their sinks, the pairs that can relate and the numbers that the set supplies.
- **Premises:** The sink ratio that identifies the capacity of a unit alone with the rate of its events, the exchange of capacity and the registered values of the quarter turn and of the rise. The law is selected and is not derived as the only one that fits the base.
- **Dependencies:** unit, emission, nodal-equation, clock
- **Owner:** [Pulse foundations](PULSE_FOUNDATIONS.md#pulse-law); [the set as it stands](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-set-as-it-stands).
- **Evidence:** [Evidence and limits](PULSE_FOUNDATIONS.md#pulse-evidence).
- **Implementation:** [Canonical entry](../src/tnfr/pulse/law.py); [exact kernel](../src/tnfr/pulse/kernel.py).
- **Tests:** [The entry against the exact model of the set](../tests/pulse/test_pulse_law.py); [the two executions against each other](../tests/pulse/test_pulse_kernel.py).
- **Limits:** Nothing in it is compared with measurements. What a medium does beyond the hold of one domain depends on its start and on the supplied numbers. A part of a medium is a unit of the law on an even cut only.

<a id="unit"></a>

### Unit, medium and relation

- **Status:** maintained
- **Basis:** primitive
- **Emergence:** not-claimed
- **Definition:** A unit holds a form, an inverse rate and the memory of its own events, and a conductance joins it to a held sink. A medium is a set of units with the pairs of them that can relate. A pair holds a full conductance and a relation, its present conductance, and a pair at zero is no relation.
- **Domain:** Positive inverse rates and sink conductances; relations from zero to the full conductance of their pair.
- **Premises:** Which pairs can relate, the rates and the forms of a start are supplied.
- **Dependencies:** epi, support
- **Owner:** [What is primary](PULSE_FOUNDATIONS.md#pulse-units).
- **Evidence:** [Terms of the line](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-terms).
- **Implementation:** [Preparation of a medium](../src/tnfr/pulse/law.py).
- **Tests:** [Admission of a medium](../tests/pulse/test_pulse_law.py).
- **Limits:** The inverse rate is the state that adds when units that move as one are taken as one unit. The capacity of the engine is its chart and does not add. In the engine a unit is a node of positive capacity joined to a held node of zero capacity.

<a id="emission"></a>

### Event and emission

- **Status:** maintained
- **Basis:** constitutive
- **Emergence:** not-claimed
- **Definition:** The event of the reference law is the emission of a unit. It occurs when the outflow of the unit, to its sink and along its relations, falls to the outflow that a unit alone has at its floor, and it raises the form of the unit by the boost. An instant holds emissions that happen at one time, each unit once.
- **Domain:** A unit of a medium; the registered Emission (AL) executes at every event.
- **Premises:** The condition reads the unit and its relations and nothing else. The symmetries of the law and the sink ratio fix the floor, the boost and the sink.
- **Dependencies:** unit, pressure
- **Owner:** [The law](PULSE_FOUNDATIONS.md#pulse-law).
- **Evidence:** [A floor on the pressure](FLOOR_PRESSURE.md#floor-rule-pressure-floor).
- **Implementation:** [Flow and emission](../src/tnfr/pulse/emission.py).
- **Tests:** [The boost of every emission in a record](../tests/pulse/test_pulse_readers.py).
- **Limits:** The other occurrences of the law are rules at its instants: the gate, the write of relations, the exchange and the remesh. No selector and no supplied word opens an event.

<a id="nodal-balance"></a>

### Nodal balance

- **Status:** maintained
- **Basis:** identity
- **Emergence:** not-claimed
- **Definition:** The nodal equation of the canon: over any stretch the change of the form of a unit is the number of its emissions times the boost, minus the integral of its outflow over its inverse rate. Structural change is the rate of events times the change of one event, plus what flows between events.
- **Domain:** A run of the reference law and a stretch of it.
- **Premises:** A form changes by the flow between two instants and, at an instant, at the emission of its own unit alone.
- **Dependencies:** nodal-equation, emission
- **Owner:** [The nodal balance](PULSE_FOUNDATIONS.md#pulse-nodal-balance).
- **Evidence:** [The two readings of the founding equation](PULSE_FOUNDATIONS.md#pulse-nodal-equation).
- **Implementation:** [Reader of the balance](../src/tnfr/pulse/readers.py).
- **Tests:** [The balance of a run](../tests/pulse/test_pulse_readers.py).
- **Limits:** The identity is an accounting, and its content lies in what each term is. The nodal row alone answers no frequency more than a constant push.

<a id="structural-frequency"></a>

### Structural frequency

- **Status:** maintained
- **Basis:** derived
- **Emergence:** conditional
- **Definition:** The rate of the events of a unit over a stretch. A unit alone at the adopted sink ratio emits at its capacity, and a unit in a medium at the rhythm that it holds.
- **Domain:** A unit with two emissions or more in the stretch read; a count per unit of the declared clock.
- **Premises:** The sink ratio `1 - 1/e`, which is a premise of the paradigm and no consequence of the nodal row.
- **Dependencies:** emission, capacity, clock
- **Owner:** [What is read](PULSE_FOUNDATIONS.md#pulse-read).
- **Evidence:** [The level of a unit alone](FLOOR_PRESSURE.md#floor-rule-level), [the nodal balance](PULSE_FOUNDATIONS.md#pulse-nodal-balance).
- **Implementation:** [Reader of the rate of events](../src/tnfr/pulse/readers.py).
- **Tests:** [A unit alone at its rate](../tests/pulse/test_pulse_law.py), [units that keep a rhythm](../tests/pulse/test_pulse_readers.py).
- **Limits:** The capacity of a unit with relations counts its relations and is not its rhythm. A rhythm is read with a width, and where the rates of a medium come from is open.

<a id="stage"></a>

### Stage

- **Status:** maintained
- **Basis:** derived
- **Emergence:** not-claimed
- **Definition:** The place of a unit in its own cycle: the time since its last emission over the period that it holds, as a share of a turn. It is the phase of the reference law.
- **Domain:** A unit that has emitted; a share of a turn, not wrapped by its reader.
- **Premises:** The memory of emissions and its gate of a quarter turn.
- **Dependencies:** emission, clock
- **Owner:** [What is read](PULSE_FOUNDATIONS.md#pulse-read).
- **Evidence:** [The memory of a unit](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-stage).
- **Implementation:** [Reader of stages](../src/tnfr/pulse/readers.py).
- **Tests:** [Stages of units that emit as one](../tests/pulse/test_pulse_readers.py).
- **Limits:** No rule moves a stage. The stored phase of the engine is written from it, in radians, before a stage of an operator that reads it. Before its second emission a unit holds the period that it has alone.

<a id="relational-coherence"></a>

### Coherence of a medium

- **Status:** maintained
- **Basis:** derived
- **Emergence:** conditional
- **Definition:** The share of its full relations that a medium holds: the sum of the relations of its pairs over the sum of their full conductances. It is read on the whole medium, on the pairs of one unit, inside a part and between parts.
- **Domain:** A medium with a pair or more; a number from zero to one that no symmetry of the law moves.
- **Premises:** A relation is what the write remembers of the resonance of its two units.
- **Dependencies:** unit, emission
- **Owner:** [Coherence](PULSE_FOUNDATIONS.md#pulse-coherence).
- **Evidence:** [Proposition P4](PULSE_FOUNDATIONS.md#pulse-coherence); [the declared reading of media at rest](PULSE_REST.md#pulse-rest-outcome).
- **Implementation:** [Reader of the share](../src/tnfr/pulse/readers.py).
- **Tests:** [Sums by hand and the medium of a remesh](../tests/pulse/test_pulse_coherence.py); [the instrument of the declared reading](../tests/pulse/test_pulse_rest_reading.py).
- **Limits:** It reads what the law has written, and a medium that is not written keeps what its start gave it. At rest the pairs that hold their full conductance give the parts of a medium, and a pair between two parts holds the weight of their lag, which can be nearly all of its full conductance: one declared reading, at its media and numbers. In a medium that moves the relations do not give the parts. It is not the read-out `C` of the engine.

## Supplied state and complete models

<a id="epi"></a>

### Form (EPI)

- **Status:** maintained
- **Basis:** primitive
- **Emergence:** not-claimed
- **Definition:** Structural configuration x in a declared form space; the graph scalar chart is signed real.
- **Domain:** Declared form units X; finite real values or uniform-real BEPI for scalar-only consumers.
- **Premises:** Choose the state space and chart before specifying evolution.
- **Dependencies:** none
- **Owner:** [Form foundations](FUNDAMENTAL_THEORY.md#foundational-state-admission).
- **Evidence:** [Types and implementation](FUNDAMENTAL_THEORY.md#24-physical-concepts-mathematical-types-and-implementation).
- **Implementation:** [Scalar admission](../src/tnfr/types.py).
- **Tests:** [EPI domain](../tests/operators/test_epi_domain_consistency.py).
- **Limits:** Magnitude discards sign and richer form structure. The model determines whether EPI is primitive or derived and what other coordinates predict its evolution. Comparing EPI with a physical reading requires an independent measurement model, which this tree does not yet contain.

<a id="capacity"></a>

### Reorganization capacity (nu_f)

- **Status:** maintained
- **Basis:** primitive
- **Emergence:** not-claimed
- **Definition:** Nonnegative multiplier of pressure in the nodal form rate, relative to the declared clock.
- **Domain:** Finite nonnegative rates in inverse structural-clock units; zero suppresses the unforced form row.
- **Premises:** Supply capacity or independently admit its evolution. Interpreting it as an angular frequency or calibrating it against laboratory time requires an additional law or measurement. In the reference law the capacity is no primitive: it is the chart of the flow, the total conductance of a unit over its inverse rate, and it equals the [structural frequency](#structural-frequency) of a unit alone.
- **Dependencies:** clock
- **Owner:** [Capacity foundations](NODAL_PARAMETER_FOUNDATIONS.md#31-capacity-clock-and-positivity-require-compatible-laws).
- **Evidence:** [Capacity-law admission](CAPACITY_LOCALIZATION_BALANCE.md#capacity-law-admission), [capacity identified by a calibrated pressure change](NODAL_PARAMETER_FOUNDATIONS.md#capacity-identification-by-pressure-intervention).
- **Implementation:** [Nodal arithmetic](../src/tnfr/dynamics/canonical.py).
- **Tests:** [Nodal contracts](../tests/core_physics/test_canonical_nodal_equation.py).
- **Limits:** One unforced form rate identifies only the product of capacity and pressure. A matched, held pressure intervention can separate the factors when its increment is known and capacity is positive. At zero capacity EPI alone leaves the initial pressure undetermined.

<a id="phase"></a>

### Primitive phase (phi, theta)

- **Status:** maintained
- **Basis:** primitive
- **Emergence:** not-claimed
- **Definition:** Circular synchronization coordinate in S¹, using a declared real lift where required.
- **Domain:** Finite represented angles in radians; wrapped differences require a branch convention.
- **Premises:** Phase evolution requires an independent supplied or derived row.
- **Dependencies:** none
- **Owner:** [Parameter ledger](NODAL_PARAMETER_FOUNDATIONS.md#2-parameter-and-dependency-ledger).
- **Evidence:** [Primitive phase closure](nodal/PRIMITIVE_PHASE_CLOSURE.md#17-primitive-phase-origin-symmetry-retained-state-and-the-missing-row).
- **Implementation:** [Circular admission](../src/tnfr/operators/_phase_gate.py).
- **Tests:** [Circular semantics](../tests/operators/test_circular_phase_semantics.py).
- **Limits:** Phase is not itself a monotone clock or an angle derived from EPI contrasts. In the reference law phase is no primitive: it is the [stage](#stage) of a unit, and the stored coordinate is written from it.

<a id="support"></a>

### Support, conductance and distance

- **Status:** maintained
- **Basis:** primitive
- **Emergence:** not-claimed
- **Definition:** Support names neighbors; conductance weights form transport; path distance supplies a separate observation geometry.
- **Domain:** The graph model declares direction, multiplicity, isolates and admissible weights.
- **Premises:** Initial support and any support evolution or intervention must be stated.
- **Dependencies:** none
- **Owner:** [Relation foundations](nodal/RELATION_FOUNDATIONS.md).
- **Evidence:** [Zero-relation boundary](nodal/RELATION_FOUNDATIONS.md#zero-relation-boundary); [pressure contract](NODAL_PARAMETER_FOUNDATIONS.md#21-the-implemented-pressure-is-a-specified-relational-map).
- **Implementation:** [Support transport](../src/tnfr/physics/support_transport.py).
- **Tests:** [Regional cut](../tests/test_regional_support_cut.py).
- **Limits:** A zero-conductance edge can remain a phase neighbor. Normalized transport weight is not an absolute interaction rate; distance is separate. No autonomous relation-birth law is derived.

<a id="clock"></a>

### Structural clock

- **Status:** maintained
- **Basis:** primitive
- **Emergence:** not-claimed
- **Definition:** Declared parameter t relative to which continuous rates and timestamps are interpreted.
- **Domain:** Declared time units T and finite admitted intervals; Boolean durations and lost nonzero values are invalid.
- **Premises:** Clock changes transform the complete law, including capacity evolution.
- **Dependencies:** none
- **Owner:** [Clock covariance](NODAL_PARAMETER_FOUNDATIONS.md#pressure-clock-full-state-closure).
- **Evidence:** [Joint unit changes](NODAL_PARAMETER_FOUNDATIONS.md#3-joint-changes-of-form-and-time-units).
- **Implementation:** [Time admission](../src/tnfr/_exact_time.py).
- **Tests:** [Parameter covariance](../tests/physics/test_nodal_parameter_covariance.py).
- **Limits:** Operator-word counts are not elapsed seconds; synchronization alone supplies no physical clock.

<a id="nfr"></a>

### Fractal-Resonant Node (NFR)

- **Status:** maintained
- **Basis:** primitive
- **Emergence:** not-claimed
- **Definition:** A modeled unit at a stated scale. A collective NFR has constituent NFRs and a criterion for recognizing the same organization as those constituents change. In the reference law it is a [unit](#unit), or a part of a medium taken with the relations among its units.
- **Domain:** A node or specified region; collective representations retain constituents unless a justified reduction removes information.
- **Premises:** Specify membership, identity, boundary interactions and the state and history needed for the proposed collective response. Distinguish preparing the organization from its acquisition under the model.
- **Dependencies:** epi, capacity, phase, support
- **Owner:** [NFR definition](EMERGENT_ONTOLOGY.md#nfr-definition); [substrate and scale](FUNDAMENTAL_THEORY.md#29-assumed-substrate-and-emergence-between-scales).
- **Evidence:** [Formation and identity obligations](EMERGENT_ONTOLOGY.md#11-nfr-formation-definition-birth-and-collective-dynamics).
- **Implementation:** [SDK observation](../src/tnfr/sdk/simple.py).
- **Tests:** [Observation scope](../tests/sdk/test_nfr_observation_scope.py).
- **Limits:** Graph membership records a grouping. Treating the group as one actor requires showing which actions it admits and what it retains to predict their effects. Exact periodicity and maximal coherence are optional, identity-specific criteria.

<a id="pressure"></a>

### Structural pressure (DeltaNFR)

- **Status:** maintained
- **Basis:** constitutive
- **Emergence:** not-claimed
- **Definition:** Response p driving form change; its realization is selected independently of the written nodal product.
- **Domain:** Tangent response in the chosen form chart, with units [x]/([nu_f][t]).
- **Premises:** Supply the pressure law and its consumed state. The native form/phase/capacity/topology mixture is one specified realization. The reference law takes its form term alone, and its [emission](#emission) is a floor on that pressure.
- **Dependencies:** epi, capacity, phase, support, clock
- **Owner:** [Pressure scope](nodal/PRESSURE_CONSTITUTIVE_SCOPE.md).
- **Evidence:** [Specified relational map](NODAL_PARAMETER_FOUNDATIONS.md#21-the-implemented-pressure-is-a-specified-relational-map).
- **Implementation:** [Native pressure](../src/tnfr/dynamics/dnfr.py).
- **Tests:** [Pressure orientation](../tests/physics/test_dnfr_canonical_orientation.py).
- **Limits:** Stored and refreshed pressure differ. The full mixture is not generally a fixed-metric gradient; retrospective derivative reconstruction is not prediction.

<a id="nodal-equation"></a>

### Nodal equation and complete closure

- **Status:** maintained
- **Basis:** identity
- **Emergence:** not-claimed
- **Definition:** The unforced continuous form row is dx/dt = nu_f * p. In the canon it is the flow of a unit between two of its events, and the [nodal balance](#nodal-balance) adds the events.
- **Domain:** An admitted form chart, pressure, capacity and clock.
- **Premises:** This model identity requires additional laws for all consumed state and events to determine a full evolution.
- **Dependencies:** epi, capacity, pressure, clock
- **Owner:** [Nodal equation](FUNDAMENTAL_THEORY.md#21-nodal-equation).
- **Evidence:** [Integrated form](FUNDAMENTAL_THEORY.md#23-integrated-form-and-stability-criterion).
- **Implementation:** [Canonical derivative](../src/tnfr/dynamics/canonical.py), [integrators](../src/tnfr/dynamics/integrators.py).
- **Tests:** [Nodal equation](../tests/core_physics/test_canonical_nodal_equation.py), [forcing scope](../tests/test_nodal_forcing_scope.py).
- **Limits:** Declared Gamma adds an independent rate and can move form at zero capacity. Hybrid jumps are separate; the identity does not select their occurrence.

<a id="relational-law"></a>

### Conditional relational exchange law

- **Status:** maintained
- **Basis:** constitutive
- **Emergence:** not-claimed
- **Definition:** Joint rows xdot = nu_f*(-e*q/d + w*g) and thetadot = (w/beta)*nu_f*q/H, where q_i=sum_neighbors(x_i-x_j) and d_i is the degree.
- **Domain:** Fixed connected simple reciprocal unit support with at least two nodes, held nonnegative capacities, e≥0, w,beta>0 and admitted phase chamber.
- **Premises:** Native pressure and joint storage plus the owner's capacity/locality premises and common-phase-clock convention.
- **Dependencies:** nodal-equation, phase-metric
- **Owner:** [Capacity-separable law](nodal/RELATIONAL_EXCHANGE_ADMISSION.md#capacity-separable-exchange).
- **Evidence:** [Conditional phase-row classification](nodal/RELATIONAL_EXCHANGE_ADMISSION.md#primitive-locality-phase-clock); [storage/locality classification](nodal/RELATIONAL_EXCHANGE_ADMISSION.md#joint-storage-locality-classification).
- **Implementation:** [Relational engine](../src/tnfr/dynamics/relational.py).
- **Tests:** [Exchange execution](../tests/test_relational_exchange_execution.py).
- **Limits:** This opt-in law differs from operator execution. The nodal identity does not select its coefficients or locality premises; compatible passive countermodels can change response while sharing equilibria.

## Derived structure and scoped dynamical results

<a id="phase-metric"></a>

### Relative resultant, phase metric and mobility

- **Status:** maintained
- **Basis:** derived
- **Emergence:** not-claimed
- **Definition:** z_i = sum_j exp(i*(theta_j-theta_i)); g_i = Arg(z_i)/pi; H_i = pi*abs(z_i)*sinc(Arg(z_i)); phase mobility is nu_i/H_i.
- **Domain:** Reciprocal unit support without isolates, nonzero z_i and Arg(z_i) in (-pi,pi); H_i is positive on this regular chart. Acute edges suffice.
- **Premises:** Use the unweighted neighbor resultant and sinc(a)=sin(a)/a, continuously extended to 1 at zero.
- **Dependencies:** phase, support, capacity
- **Owner:** [Relational geometry](nodal/RELATIONAL_EXCHANGE_ADMISSION.md#1-state-inherited-geometry-and-the-independent-premise).
- **Evidence:** [Phase-row derivation](nodal/RELATIONAL_EXCHANGE_ADMISSION.md#2-forced-phase-row-and-its-domain); [regular-domain admission](nodal/RELATIONAL_DOMAIN_AND_CAPTURE.md#relational-full-regular-execution).
- **Implementation:** [Captured relational field](../src/tnfr/dynamics/relational.py).
- **Tests:** [Regular execution](../tests/test_relational_regular_execution.py).
- **Limits:** Zero-resultant and branch boundaries are not successful zero values. A certified chart is not a trajectory/rate enclosure; unresolved represented states can reject.

<a id="storage-work"></a>

### Joint storage and signed exchange work

- **Status:** maintained
- **Basis:** derived
- **Emergence:** not-claimed
- **Definition:** For S = E_D + beta*V, with E_D = sum_edges (x_i-x_j)^2/2 and V = sum_edges [1-cos(theta_j-theta_i)], the ideal balances are Sdot=-sum D_i and E_D_dot=-sum D_i+sum J_i. Count unordered edges once.
- **Domain:** The native law on held unit support. With q=B*x and B=D-A, D_i=e*nu_i*q_i^2/d_i and the exchange is J_i=w*nu_i*q_i*g_i. The retired smooth-sine comparison had its own exchange term.
- **Premises:** Use one complete unforced continuous law with held support; boundary inputs and support-event jumps require their separate balance terms.
- **Dependencies:** relational-law, nodal-equation, phase, capacity, support
- **Owner:** [Joint balances](nodal/RELATIONAL_EXCHANGE_ADMISSION.md#3-complete-source-storage-and-mean-balances).
- **Evidence:** [Native work identity](nodal/RELATIONAL_RECOVERY_AND_INTERACTION.md#relational-work-integration).
- **Implementation:** [Native field work](../src/tnfr/dynamics/relational.py).
- **Tests:** [Native work](../tests/test_relational_work_observation.py).
- **Limits:** Storage is not physical or tetrad energy. Equal storage/loss need not give equal trajectories. Instantaneous power, accumulated work and endpoint storage differ; retain boundary work, signed remainders and numerical/event defects.

<a id="diffusion"></a>

### Pure-EPI diffusion and relaxation

- **Status:** maintained
- **Basis:** derived
- **Emergence:** conditional
- **Definition:** Isolated form pressure is -L_rw*x; fixed positive capacities and reciprocal nonnegative conductance give consensus when the positive-conductance graph is connected.
- **Domain:** Source-free form channel, fixed conductance/support and held positive capacities; disconnected components and isolates have separate conclusions.
- **Premises:** Only EPI pressure, no forcing/events. The generator conserves the conductance-strength/capacity-weighted form total.
- **Dependencies:** nodal-equation, support
- **Owner:** [Diffusion stability](TNFR_DIFFUSION_STABILITY_THEOREM.md).
- **Evidence:** [Ideal theorem](TNFR_DIFFUSION_STABILITY_THEOREM.md#ideal-real-arithmetic-theorem).
- **Implementation:** [Structural diffusion](../src/tnfr/physics/structural_diffusion.py).
- **Tests:** [Diffusion controls](../tests/physics/test_structural_diffusion.py).
- **Limits:** Other channels, directed support or changing capacities need separate proofs. Relaxation toward consensus does not establish NFR formation.

<a id="pattern-recovery"></a>

### Conditional pattern formation and recovery

- **Status:** maintained
- **Basis:** derived
- **Emergence:** conditional
- **Definition:** Recovery restores a declared identity near it; formation reaches that identity from a preparation lacking it. Retention is an additional time-domain claim.
- **Domain:** Each native recovery or capture theorem retains its own support, loss, capacity and initial/target domains.
- **Premises:** Match the complete law, environment, clock and uncertainty throughout entry and any retained interval.
- **Dependencies:** relational-law, nodal-equation, phase, capacity, support, storage-work, winding, nfr
- **Owner:** [Native recovery](nodal/RELATIONAL_RECOVERY_AND_INTERACTION.md#relational-local-recovery).
- **Evidence:** [Native validated transit](nodal/RELATIONAL_FORMATION_CONTROLS.md#relational-validated-transit).
- **Implementation:** [Native transit](../src/tnfr/physics/relational_transit.py).
- **Tests:** [Native transit](../tests/physics/test_relational_transit_proof.py).
- **Limits:** Sufficient storage is not entry. An existential source ball or a mapped-source prefix does not automatically supply an independent numerical preparation ball. Physical identity and source selection remain open.

<a id="form-geometry"></a>

### Derived form geometry

- **Status:** maintained
- **Basis:** derived
- **Emergence:** not-claimed
- **Definition:** Regional EPI contrasts determine Cartesian/Gram observations and, away from zero contrast, an orientation angle.
- **Domain:** Supplied ordered regions, declared form chart and any independent held source used as an orientation reference.
- **Premises:** Project and differentiate the admitted fine law; retain source-relative information when a source distinguishes orientations.
- **Dependencies:** epi, nodal-equation
- **Owner:** [Derived form phase](nodal/DERIVED_FORM_PHASE.md).
- **Evidence:** [Inherited observations](nodal/DERIVED_FORM_PHASE.md#regional-form-engine-integration), [source-relative response](nodal/DERIVED_FORM_PHASE.md#source-relative-future-response).
- **Implementation:** [Form geometry](../src/tnfr/physics/form_geometry.py), [source-relative form](../src/tnfr/physics/source_relative_form.py).
- **Tests:** [Form geometry](../tests/physics/test_form_geometry.py).
- **Limits:** The derived angle is unavailable at zero contrast and is not automatically the primitive phase consumed by pressure.

<a id="hidden-memory"></a>

### Derived hidden-state memory

- **Status:** maintained
- **Basis:** derived
- **Emergence:** not-claimed
- **Definition:** Eliminating unobserved coordinates retains their propagated initialization and history-dependent influence in the visible equation.
- **Domain:** A complete fine law and fixed observation; diffusion and nonlinear relational results have different hypotheses.
- **Premises:** Retain hidden initialization and forcing; admit approximation error separately.
- **Dependencies:** nodal-equation, relational-law
- **Owner:** [EPI memory](DERIVED_EPI_MEMORY.md), [relational memory](nodal/RELATIONAL_PATTERN_MEMORY.md).
- **Evidence:** [Exact elimination](DERIVED_EPI_MEMORY.md#3-exact-elimination-including-the-initial-hidden-state); [reversible omission budget](DERIVED_EPI_MEMORY.md#reversible-memory-omission-budget); [held-profile extension](DERIVED_EPI_MEMORY.md#profile-anchored-memory-omission); [nonlinear forecast scope](nodal/RELATIONAL_PATTERN_MEMORY.md#derived-cubic-memory-forecast).
- **Implementation:** [EPI memory](../src/tnfr/physics/epi_memory.py), [coordinate elimination](../src/tnfr/mathematics/linear_observation.py).
- **Tests:** [Linear memory](../tests/physics/test_epi_memory.py), [omission and held-profile controls](../tests/physics/test_epi_memory_omission.py), [nonlinear controls](../tests/physics/test_relational_pattern_memory.py).
- **Limits:** Memory selects no microscopic law. A signed remainder is not a sufficient hidden state; exact elimination alone does not justify omitting history. The reversible omission budget retains source, decay, metric and horizon; preserving a held affine profile is weaker than all-state closure or autonomous maintenance.

<a id="retained-phase-offset"></a>

### Retained relational phase offset

- **Status:** maintained
- **Basis:** derived
- **Emergence:** conditional
- **Definition:** Recovery of the same internal twist can leave a preparation-dependent common phase relative to a retained reference.
- **Domain:** The ideal native isolated unit C5 law near an acute winding-one twist, with centered perturbations and a common phase frame.
- **Premises:** Positive homogeneous capacity/coefficient conditions, a declared reference/readout and the selected contact or isolation protocol.
- **Dependencies:** phase, relational-law, pattern-recovery
- **Owner:** [Retained collective phase](nodal/RELATIONAL_PHASE_MEMORY.md#relational-retained-phase-memory).
- **Evidence:** [Skew-pairing derivation](nodal/RELATIONAL_PHASE_MEMORY.md#the-first-nonzero-retained-offset); [finite contact and retained record](nodal/RELATIONAL_PHASE_MEMORY.md#relational-retained-receiver-record).
- **Implementation:** [Cycle memory](../src/tnfr/physics/relational_cycle_memory.py), [contact/retention](../src/tnfr/physics/relational_memory_contact.py).
- **Tests:** [Independent mechanism](../tests/physics/test_relational_cycle_memory_mechanism.py), [finite error budgets](../tests/physics/test_relational_finite_memory_proof.py).
- **Limits:** Common phase is not an intrinsic isolated-ring label. A port signal alone is not a lasting receiver record; later interventions, nondestructive readout and physical identity need separate admission. These readers execute no contact.

<a id="attachment"></a>

### Supplied bridge interfaces

- **Status:** maintained
- **Basis:** derived
- **Emergence:** not-claimed
- **Definition:** A supplied bridge changes degree, form contrasts and phase resultants; both endpoint fields and the signed support-event cost are retained.
- **Domain:** Admitted simple unit native graphs before/after attachment or relocation, with unchanged nodal state and the owner's component/phase-domain conditions.
- **Premises:** Supply the candidate; retain internal state/relative frames and the same law. Passivity and recovery require additional premises.
- **Dependencies:** relational-law, phase-metric, storage-work
- **Owner:** [Support-event interfaces](nodal/RELATIONAL_SUPPORT_EVENTS.md).
- **Evidence:** [Bridge identity](nodal/RELATIONAL_SUPPORT_EVENTS.md#one-bridge-interface-admission); [event nonselection](nodal/RELATIONAL_SUPPORT_EVENTS.md#support-event-premise-admission).
- **Implementation:** [Shared attachment and relocation observers](../src/tnfr/physics/relational_observations.py).
- **Tests:** [Static attachment, relocation and budget controls](../tests/test_relational_attachment.py).
- **Limits:** A detached report neither changes support nor selects occurrence/time. Represented costs are not trigonometric enclosures; admission alone authenticates neither work nor subsequent recovery.

<a id="winding"></a>

### Cycle winding

- **Status:** maintained
- **Basis:** derived
- **Emergence:** not-claimed
- **Definition:** Integer cycle count from consistently wrapped oriented phase gaps divided by 2*pi.
- **Domain:** A supplied oriented cycle and declared branch/availability conditions.
- **Premises:** Constancy along a path requires exclusion of relevant branch crossings and accounting for support changes.
- **Dependencies:** phase, support
- **Owner:** [Native cycle boundary](nodal/RELATIONAL_DOMAIN_AND_CAPTURE.md#relational-cycle-resultant-obstruction).
- **Evidence:** [Native phase-domain invariant](nodal/RELATIONAL_DOMAIN_AND_CAPTURE.md#relational-cycle-resultant-obstruction).
- **Implementation:** [Winding certificates](../src/tnfr/physics/winding_certificates.py).
- **Tests:** [Winding admission](../tests/physics/test_phase_winding_certificates.py).
- **Limits:** Winding, acute geometry and maintained identity differ. A principal-branch crossing need not be singular for the smooth sine law; an integer snapshot proves neither formation nor physical charge/spin.

## Diagnostics and their availability

<a id="coherence"></a>

### Coherence read-out (C)

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** Configured map C=1/(1+mean(abs(p))+mean(abs(xdot))) in declared pressure/rate scales.
- **Domain:** Admitted finite stored arguments; local and aggregate reductions have different scopes.
- **Premises:** The reciprocal observation is selected, not uniquely derived from the nodal equation.
- **Dependencies:** pressure, nodal-equation
- **Owner:** [Telemetry scope](NODAL_PARAMETER_FOUNDATIONS.md#6-telemetry-time-and-energy-are-not-interchangeable).
- **Evidence:** [Core metric definitions](FUNDAMENTAL_THEORY.md#5-core-structural-metrics).
- **Implementation:** [Shared kernel](../src/tnfr/metrics/common.py).
- **Tests:** [Coherence reduction](../tests/sdk/test_coherence_reduction_semantics.py).
- **Limits:** High C proves neither complete equilibrium nor stability, identity or formation. Stored rates need not be fresh nodal predictions. It moves with the unit of form, and it is not the [coherence of a medium](#relational-coherence) of the reference law, which is read on relations.

<a id="equilibrium"></a>

### Pressure/rate equilibrium test

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** A tolerance predicate on pressure and form-rate magnitudes, exposed by is_structural_equilibrium.
- **Domain:** Declared finite arguments and nonnegative tolerances.
- **Premises:** Supplied quantities and tolerances determine the diagnostic verdict.
- **Dependencies:** pressure, nodal-equation
- **Owner:** [Diagnostic scope](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md).
- **Evidence:** [Equilibrium boundary](NODAL_PARAMETER_FOUNDATIONS.md#6-telemetry-time-and-energy-are-not-interchangeable).
- **Implementation:** [Shared predicate](../src/tnfr/metrics/common.py).
- **Tests:** [Equilibrium scope](../tests/sdk/test_coherence_reduction_semantics.py).
- **Limits:** A tolerated zero form rate is not a full phase/capacity/support fixed point, particularly at zero capacity or with forcing.

<a id="sense-index"></a>

### Sense Index (Si)

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** Configured score in [0, 1] combining relative capacity, alignment with neighboring phases and the complement of relative pressure magnitude.
- **Domain:** Capacity and absolute pressure are normalized against maxima over the graph. Weights and phase dispersion follow the diagnostic policy.
- **Premises:** A decision using stored Si needs the origin and time of that value. A fresh calculation uses the current inputs. The native operator batch reads the stored value.
- **Dependencies:** capacity, phase, pressure
- **Owner:** [Si definition and consumers](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#sense-index-definition-information-loss-and-consumers).
- **Evidence:** [Diagnostic closure limits](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#7-derived-observables-and-dynamical-closure).
- **Implementation:** [Sense Index](../src/tnfr/metrics/sense_index.py).
- **Tests:** [Stored and computed Si at a native decision](../tests/operators/test_waiting_emission_peer_pressure.py), [study diagnostics](../tests/sdk/test_study.py).
- **Limits:** Si loses pressure sign and absolute capacity scale. Equal scores can accompany opposite rates of form change. Using Si to select an operator requires a declared decision policy.

<a id="tetrad"></a>

### Structural-field tetrad

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** A selected four-channel view (Phi_s, abs(grad phi), K_phi, xi_C) within task-dependent structural observations: three nodal fields and one global estimate.
- **Domain:** Each constituent retains its independent data and availability conditions.
- **Premises:** Specify the task, admitted state, complete law and equivalences before claiming sufficiency or minimality; channel count is not state dimension.
- **Dependencies:** potential, phase-gradient, phase-curvature, coherence-length
- **Owner:** [Diagnostic degrees and reconstruction](MINIMAL_STRUCTURAL_DEGREES.md).
- **Evidence:** [Dynamical non-reconstruction](MINIMAL_STRUCTURAL_DEGREES.md#33-dynamical-non-reconstruction).
- **Implementation:** [Shared fields](../src/tnfr/physics/fields.py), [optional SDK observations](../src/tnfr/sdk/study.py).
- **Tests:** [Read-out consistency](../tests/physics/test_field_readout_consistency.py), [observation requirements](../tests/physics/test_structural_observation_requirements.py).
- **Limits:** The tetrad does not reconstruct general form, capacity, support, history or future evolution; unavailable fields cannot certify a complete safety verdict.

<a id="potential"></a>

### Structural potential (Phi_s)

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** Nonlocal aggregation Phi_s(i)=sum_j p_j/d(i,j)^2 over other nodes under the declared distance convention.
- **Domain:** Other reachable nodes at positive finite distance, using outgoing paths on a directed graph.
- **Premises:** The inverse-square aggregation is a selected observation kernel.
- **Dependencies:** pressure, support
- **Owner:** [Structural fields](../docs/STRUCTURAL_FIELDS_TETRAD.md).
- **Evidence:** [Topology-dependent bounds](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#4-structural-potential-and-topology-dependent-bounds).
- **Implementation:** [Potential field](../src/tnfr/physics/fields.py).
- **Tests:** [Field observations](../tests/physics/test_field_readout_consistency.py).
- **Limits:** A peer's pressure can change this field while the observer's EPI follows its control trajectory. Feedback requires a rule that consumes the change. The [historical matrix potential](FUNDAMENTAL_THEORY.md#historical-matrix-potential) measures reciprocity within one node.

<a id="phase-gradient"></a>

### Phase gradient magnitude

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** Mean absolute wrapped separation from the node's declared neighbors.
- **Domain:** Finite phases and supported neighbor conventions; circular bound pi.
- **Premises:** Mean separation is the selected local diagnostic.
- **Dependencies:** phase, support
- **Owner:** [Structural fields](../docs/STRUCTURAL_FIELDS_TETRAD.md).
- **Evidence:** [Gradient scope](MINIMAL_STRUCTURAL_DEGREES.md#42-phase-gradient).
- **Implementation:** [Phase gradient](../src/tnfr/physics/fields.py).
- **Tests:** [Field observations](../tests/physics/test_field_readout_consistency.py).
- **Limits:** The mean angular mismatch is not a spatial derivative per unit length. A warning cut is not a derived instability threshold or a future-transition proof.

<a id="phase-curvature"></a>

### Circular phase curvature (K_phi)

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** Wrapped displacement from the neighbor-resultant direction.
- **Domain:** Defined nonempty-neighborhood direction, with an explicit isolate convention; magnitude bounded by pi.
- **Premises:** Exactly joint-zero represented resultants are unavailable, not assigned an invented direction.
- **Dependencies:** phase, support
- **Owner:** [Curvature contract](../docs/STRUCTURAL_FIELDS_TETRAD.md).
- **Evidence:** [Circular curvature scope](MINIMAL_STRUCTURAL_DEGREES.md#43-circular-curvature).
- **Implementation:** [Curvature observation](../src/tnfr/physics/fields.py).
- **Tests:** [Resultant availability](../tests/physics/test_phase_curvature_resultant.py).
- **Limits:** Curvature alone proves neither confinement nor Mutation admission; Laplacian comparisons require additional small-spread hypotheses.

<a id="coherence-length"></a>

### Coherence length (xi_C)

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** Decay length of uncentered, distance-binned products of pressure-derived coherence. When a valid input has no admissible fit, the estimator attempts a graph spectral scale.
- **Domain:** A negative fitted log slope and a representable positive length give path-distance units. The tagged spectral fallback is dimensionless. Both methods can be unavailable.
- **Premises:** Pressure-derived products and fallback rules specify the observation.
- **Dependencies:** pressure, support
- **Owner:** [Coherence length contract](../docs/STRUCTURAL_FIELDS_TETRAD.md#coherence-length).
- **Evidence:** [Shared fit across implementations](NODAL_PARAMETER_FOUNDATIONS.md#52-one-coherence-fit-definition-across-implementations); [fit scope](MINIMAL_STRUCTURAL_DEGREES.md#44-correlation-length); [finite profile identities and observation limits](COHERENCE_OBSERVATION_FOUNDATIONS.md).
- **Implementation:** [Estimator](../src/tnfr/physics/fields.py).
- **Tests:** [Estimator provenance](../tests/sdk/test_nfr_observation_scope.py), [profile contract](../tests/physics/test_coherence_profile.py), [observation witnesses](../tests/physics/test_coherence_observation_scope.py).
- **Limits:** Fit acceptance tests the slope sign and sampling policy. Assess the exponential shape separately using the profile and residuals. Static products alone cannot establish correlated fluctuations or predict evolution.

<a id="balance-diagnostic"></a>

### Structural currents and balance diagnostic

- **Status:** maintained
- **Basis:** diagnostic
- **Emergence:** not-claimed
- **Definition:** Declared phase/pressure currents and density rho=Phi_s+K_phi supply a trajectory balance with measured residual.
- **Domain:** Matching captured support, positive finite intervals and the stated divergence convention.
- **Premises:** Temporal changes and both sector divergences come from actual captured evidence.
- **Dependencies:** potential, phase-curvature, clock
- **Owner:** [Conservation diagnostics](STRUCTURAL_CONSERVATION_THEOREM.md).
- **Evidence:** [Measured balance](STRUCTURAL_CONSERVATION_THEOREM.md#45-measured-conservation-residual-and-conditional-bounds).
- **Implementation:** [Conservation observations](../src/tnfr/physics/conservation.py).
- **Tests:** [Observation admission](../tests/physics/test_conservation_observation_admission.py).
- **Limits:** Single snapshots cannot establish temporal conservation. The field sum-of-squares energy is a Lyapunov candidate, distinct from relational storage.

## Declared events, policies and open bridges

<a id="operators"></a>

### Named structural operators

- **Status:** maintained
- **Basis:** constitutive
- **Emergence:** not-claimed
- **Definition:** An operator names a function that an occurrence of the reference law carries. The engine represents thirteen operators and gives each execution path a contract for its targets, inputs and effects.
- **Domain:** Direct glyph, public operator, atomic stage, requested word or explicitly admitted finite-duration realization.
- **Premises:** Identify the actual target, primary and secondary writes, consumed state/history and selection origin. Resolve names and tokens through the shared registry. A canonical continuous or collective dynamics has to be shown to be the reference law, a restriction of it or a limit of it, under the [constitutive premise](FUNDAMENTAL_THEORY.md#operator-grammar-constitutive-premise). The reference law executes four registered stages and carries other functions by rules of its own ([as executed](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-operators-as-executed)).
- **Dependencies:** nodal-equation, phase, support
- **Owner:** [Structural operators](STRUCTURAL_OPERATORS.md).
- **Evidence:** [Separating operator actions](OPERATOR_EXPRESSIVITY.md#separating-the-actions), [collective action and ordered-language descent](OPERATOR_MECHANISMS.md#collective-grammar-descent).
- **Implementation:** [Operator registry](../src/tnfr/operators/operator_contracts.py).
- **Tests:** [Operator contracts](../tests/operators/test_operator_contracts.py).
- **Limits:** A finite-duration realization needs a rate, elapsed interval and admitted flow, as in [held Emission](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/theory/EMISSION_EPISODES.md#native-waiting-emission). Network Recursivity (REMESH) mixing has a separate contract from the node advisory. Registration establishes an inventory. Occurrence, acquisition of collective identity and inheritance of an action each require [causal evidence](OPERATOR_MECHANISMS.md#operator-causal-role).

<a id="grammar"></a>

### Grammar and automatic selection

- **Status:** maintained
- **Basis:** policy
- **Emergence:** not-claimed
- **Definition:** In the canon the grammar is the language of the reference law: the words that its events write for a unit. The engine formalizes U1–U5 through word and live-state contracts, which are read on those words and admit supplied ones. U6 monitors potential drift relative to a reference. At an offered native visit of the earlier formalization, a configured selector or waiting rule proposes an action.
- **Domain:** Declared history, node state, grammar profile and execution path.
- **Premises:** Retain registered roles, configured choices, history and actual execution context; a supplied flag is not verified evidence. Collective execution must retain or descend every consumed part of this context.
- **Dependencies:** operators
- **Owner:** [Unified grammar](UNIFIED_GRAMMAR_RULES.md).
- **Evidence:** [Premises and trajectories](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#8-grammar-derivation-premises-language-and-trajectories).
- **Implementation:** [Grammar bases](../src/tnfr/operators/grammar_canon.py), [selectors](../src/tnfr/dynamics/selectors.py).
- **Tests:** [Grammar bases](../tests/operators/test_grammar_canon.py).
- **Limits:** The grammar selects no occurrence of the reference law and is no gate on it; on the set as it stands it exercises one rule ([Proposition P3](PULSE_FOUNDATIONS.md#pulse-language)). A grammar decision establishes admission on its declared path. Identifying occurrence requires the actual dispatch and identifying autonomy also requires the origin of the opportunity. Applying a word to a collective needs its own grammar and occurrence argument. U6 requires evidence beyond the word.

<a id="thresholds"></a>

### Thresholds, gains and numerical tolerances

- **Status:** maintained
- **Basis:** policy
- **Emergence:** not-claimed
- **Definition:** Settings used by named consumers to admit actions, label telemetry or control computation.
- **Domain:** Each value retains its units, normalization, consumer and overrides.
- **Premises:** Distinguish exact geometric bounds from policy cuts and arithmetic tolerances.
- **Dependencies:** clock, grammar
- **Owner:** [Threshold ledger](NODAL_PARAMETER_FOUNDATIONS.md#11-thresholds-constants-and-numerical-settings-have-different-duties).
- **Evidence:** [Assumption-explicit thresholds](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#3-assumption-explicit-model-thresholds).
- **Implementation:** [Defaults](../src/tnfr/config/defaults_core.py), [compatibility constants](../src/tnfr/constants/canonical.py).
- **Tests:** [Threshold resolution](../tests/operators/test_thol_threshold_configuration.py).
- **Limits:** A CANONICAL name or pi-based formula does not prove universality. The exact radian wrap bound is a different claim. The reference law has five numbers without dimension, and [pi is no constant of it](PULSE_FOUNDATIONS.md#pulse-constants).

<a id="physical-emergence"></a>

### Physical constituents from TNFR

- **Status:** candidate
- **Basis:** hypothesis
- **Emergence:** not-claimed
- **Definition:** Hypothesis that justified nodal structure and dynamics generate patterns explaining physical constituents and collective properties.
- **Domain:** A future identified model with independent observable predictions and terrestrial evidence.
- **Premises:** Admit complete state, constitutive laws, support/capacity evolution and the physical measurement bridge.
- **Dependencies:** nfr, nodal-equation, epi, capacity, phase, clock, pressure
- **Owner:** [Matter-emergence hypothesis](EMERGENT_ONTOLOGY.md#matter-emergence-hypothesis) and its [generative chain](EMERGENT_ONTOLOGY.md#generative-chain).
- **Evidence:** [Foundation origin ledger](FUNDAMENTAL_THEORY.md#foundational-state-admission).
- **Implementation:** none: the engine implements scoped models, not an established physical ontology.
- **Tests:** none: model tests cannot replace independent physical validation.
- **Limits:** Conditional formation, winding, symmetry and memory results do not themselves derive matter, spin, quantum mechanics or substrate creation from nothing.

<!-- END CONCEPT CARDS -->

## Card template and admission checks

Revise a card and its responsible owner together, retaining a stable lowercase
ID. Use the exact field order below and replace instructional values with scoped
statements or references. Dependencies contains existing comma-separated card IDs
or `none`; it is a declared prerequisite graph, not a mathematical proof.

```markdown
<a id="new-concept"></a>

### Concept title

- **Status:** maintained or candidate
- **Basis:** primitive, identity, constitutive, derived, diagnostic, policy, auxiliary or hypothesis
- **Emergence:** not-claimed or conditional
- **Definition:** State what the concept means.
- **Domain:** State where it is defined and executable.
- **Premises:** Name supplied assumptions and choices.
- **Dependencies:** existing-id, another-id
- **Owner:** Link the maintained theory/docs definition owner.
- **Evidence:** Link the evidence; a derived concept needs a theory derivation anchor.
- **Implementation:** Link its src owner, or write none: followed by a reason.
- **Tests:** Link relevant test files, or write none: followed by a reason.
- **Limits:** State what does not follow from the declaration.
```

The [glossary checker](../scripts/check_glossary.py) validates card structure,
labels, local references, declared dependencies and index freshness. A maintained
implemented concept needs linked tests; derived claims need a derivation section
and declared dependencies; hypotheses retain candidate status. These checks
cannot verify a proof, test adequacy or physical truth, and never promote a
concept automatically.

Reproducibility also requires fixed source, configuration, inputs, ordering,
precision and execution path; a seed alone is insufficient. Use
[TESTING.md](../TESTING.md) for validation and the
[research program](RESEARCH_PROGRAM.md#research-current-question)
for the next research task.
