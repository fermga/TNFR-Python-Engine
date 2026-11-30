# Physical phenomena atlas and regime correspondences

**Status**: Technical reference
**Version source**: [pyproject.toml](../pyproject.toml)

---

## 1. Scope

This document records implemented graph-transport and auxiliary-wave results,
and separately declared classical adapters. Each comparison retains its
assumptions and evidence. The nodal equation
$\partial\mathrm{EPI}/\partial t = \nu_f\,\Delta\mathrm{NFR}(t)$ directly gives a
first-order structural drift law. It does not, by itself, derive Newtonian,
quantum or thermodynamic dynamics. Those labels apply only to the adapters or
auxiliary models named below. Retired supplied-target demonstrations and
unimplemented thermal proxies are not research routes or validation evidence.

This is also the single owner of the physical-emergence atlas: correspondence
cards, reuse and evidence boundaries. The
[research program](RESEARCH_PROGRAM.md#research-current-question)
alone selects work and its order. The atlas does not replace the generative
objective or establish that physical entities emerge from TNFR.

**Research prerequisite:** this atlas is contextual while the
[four foundational pillars](RESEARCH_PROGRAM.md#foundational-pillars) remain
unresolved. Do not start or extend a physical mapping, particle analogy,
field/force identification or experimental fit from any route below until
`python scripts/check_research_prerequisites.py --require-physical-mapping`
passes with the required evidence and independent readiness review. Existing
results and open targets are preserved; their presence does not authorize
new physical work. Foundation questions are selected only by the program.

<a id="vacuum-and-substrate-scope"></a>
### Vacuum, ether and a relational substrate

An underlying structure is a broad hypothesis; the historical luminiferous
ether was a more specific proposed medium for light. Einstein's
[1905 formulation](https://sites.pitt.edu/~jdnorton/teaching/HPS_0410/chapters/origins_pathway/On-the_electrodynamics/index.html)
explicitly dispenses with that medium and an absolutely stationary space.
This is not a mathematical exclusion of every possible relational ontology,
nor evidence in favor of a TNFR substrate. Calling the latter "ether" would
not supply light propagation, a physical clock, a preferred-frame prediction
or compatibility with observed electrodynamics.

TNFR currently identifies neither its fine nodes nor zero structural pressure
with a physical vacuum. Its [substrate admission](FUNDAMENTAL_THEORY.md#environment-substrate-and-pressure)
distinguishes an empty domain, a quiescent but responsive background, channel
cancellation and an unobserved environment. The
[native pressure-state counterexample](nodal/JOINT_PARAMETER_RESPONSE.md#pressure-state-closure)
tests informational sufficiency within one supplied nodal law, not vacuum
physics. A proposed physical identification must first specify the background
state, inherited observables, clock and response; any comparison then follows
the same independent terrestrial P1-P5 protocol. No new empirical campaign
or imported vacuum dynamics is admitted by this terminology.

### Verification Status

| Comparison | Implementation | External reference | Test coverage | Status |
|------------|----------------|-------------------|---------------|--------|
| Classical adapter | `classical_mechanics.py` | Harmonic and circular-orbit closure | `test_classical_mechanics.py` | Finite regression |
| Kinematic adapter | `classical_mechanics.py` | Two-train analytical | Embedded in example | Demonstrated |
| Finite graph spectra and auxiliary waves | `structural_diffusion.py` | Declared graph generator and wave equation | `test_structural_diffusion.py` | Conditional algebra and finite numerical controls |
| Sampled ring modes and winding | `winding_certificates.py`, `structural_diffusion.py` | Declared cycle and phase field | `test_emergent_wave_particle_scope.py` | Aliasing, branch and spectral controls; no particle identification |

### Physical emergence atlas

The useful question is which known mechanisms admit a justified reduction,
controlled approximation or falsifiable comparison with a specified nodal law.
Writing a known vector field as `nu_f*DeltaNFR` by assignment establishes a
representation, not an independently derived mechanism. Replace intuitive
ratings such as "very high correspondence" with the evidence states below.
No entry currently has complete physical admission under the P2 protocol.

<a id="observed-pattern-admission"></a>
#### Starting from observed organizations

An experimentally established pattern can anchor the identity and response
question before choosing a tractable TNFR family. Its existence is independent
evidence of the phenomenon, not of a TNFR realization. Establish the measured
property, source, boundary conditions, clock and uncertainty first; then admit
the complete candidate dynamics and observation map. A picture, fitted spectrum
or reconstructed pressure does not establish the underlying nodal state.

Distinguish spontaneous pattern selection from absence of energy supply,
prepared geometry, feedback or perturbations. For example, experimentally
measured [chemical wave organizations](https://arxiv.org/html/1406.5964v2#S2)
offer spatial organization and continued propagation, while
[laboratory atomic spectra](https://www.nist.gov/pml/atomic-spectra-database)
offer reproducible transition observations. These are different claims and
measurement problems: a chemical pattern does not derive elementary matter,
and an atomic line list does not reveal a complete internal trajectory or
demonstrate atomic formation. In spectroscopy, retain the distinction between
[observed and Ritz wavelengths](https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html),
laboratory and astronomical sources, and measured versus calculated strengths.

Use the [existing oscillator-source inventory](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/PHASE_AMPLITUDE_MEASUREMENT_PROTOCOL.md#primitive-phase-information-boundary)
before reopening a data search. Choose a candidate for independently observable
formation, persistence or response and discriminating predictions, not visual
similarity. Published results are known constraints; reserve independent whole
acquisitions before evaluating predictions and compare equally informed
alternatives. The [research program](RESEARCH_PROGRAM.md#research-current-question)
owns the bounded selection task; this criterion admits no physical fit or new
universal law by itself.

<a id="observed-pattern-admission-result"></a>
#### Bounded methods comparison: no physical prediction admitted

The 2026-10-16 comparison inspected the existing quartz lead, one chemical
wave study and one terrestrial hydrogen-spectrum source route. None supplies
the complete state, law, measurement and independent-acquisition bridge needed
to evaluate a TNFR prediction. This is an explicit admission insufficiency,
not a negative test of TNFR against measured responses. Existing TCLab results
and excluded oscillator bridges remain unchanged.

| Reviewed case | Independently reported property | Bounded decision |
| --- | --- | --- |
| [Quartz resonators in one accelerometer](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/PHASE_AMPLITUDE_MEASUREMENT_PROTOCOL.md#quartz-observed-organization-admission) | Relative phase/frequency locking and perturbation response | Observational lead only; park until the same apparatus's sustaining/control law, joint readout and independent acquisitions are available. |
| [Photosensitive BZ scroll ring](https://arxiv.org/html/1406.5964v2#S2) | Maintained chemical wave source near a boundary after controlled initialization | Physical data admission remains open. The published reaction-diffusion model provides a concrete conditional state-sufficiency question. |
| [Terrestrial hydrogen Balmer emission](https://www.nist.gov/publications/critical-compilation-experimental-data-spectral-lines-and-energy-levels-hydrogen) | Laboratory spectral-line positions | Retain as a future fundamental-property benchmark; no TNFR emission/detector bridge or reserved acquisition is admitted. |

**Chemical preparation and observation.** Azhand, Totz and Engel's
[2014 primary study, Sections 2-3](https://arxiv.org/html/1406.5964v2)
uses continuous chemical feed, controlled illumination and a confining
boundary. A patterned illumination and partial-annihilation pulse initialize
the scroll ring. Its subsequent maintenance is distinct from unprepared
spontaneous formation. Transmitted light records the catalyst-related channel;
the published comparator retains three chemical fields and diffusion.
The reviewed article did not establish accessible raw acquisitions, independent
repeat identities, calibrated optical uncertainty or camera timing. This does
not prove that such records do not exist. Its breathing pacemaker is a numerical
result, explicitly not an experimentally observed counterpart in that study.

**Atomic provenance.** The candidate is hydrogen Balmer emission from a
terrestrial discharge, not an undifferentiated ASD line list. The
[NIST output documentation](https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html)
separates observed wavelengths, level-derived Ritz values, uncertainties and
source-dependent intensities. Even an observed entry marked `:` may substitute
a rounded Ritz value. [Kramida's compilation, Section 10.1](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=842564)
identifies Curtis's 1914 laboratory discharge measurements
([original DOI](https://doi.org/10.1098/rspa.1914.0093)); other sections contain
solar-derived products and model-dependent unresolved-line centers. Original
full acquisition records were not accessible here. Every eventual benchmark
must retain original-source and processing provenance. A TNFR organization
still needs justified excitation, emission, detector and laboratory-clock
maps; tuning graph eigenvalues to known lines would not supply them.

**Foundational consequence.** The [chemical observation result](research/CHEMICAL_OBSERVATION_ADMISSION.md#chemical-observation-result)
uses the supplied three-field model to prove regular reconstruction from the
ideal catalyst field and its first two derivatives, and a `3n` lower bound
for smooth exact realizations on open source-state families. Its singular
cases, conditioning and independent illumination input prevent interpreting
that inverse as automatic prediction from camera images. This excludes the
same-site-count, held-capacity `2n` form/phase realization in that scope;
it neither excludes all TNFR models nor admits a larger one by counting
coordinates. Optical observation, structural-to-laboratory clock, independent
acquisitions and constitutive identification remain open. The
[research program](RESEARCH_PROGRAM.md#research-current-question)
owns further work; no physical fit follows from the conditional theorem.
The source's spatial operator and model clock are supplied premises. Its
state-recovery result does not derive their origin; the
[relational geometry boundary](nodal/RELATION_FOUNDATIONS.md#operational-relational-geometry)
separates response identification from physical spacetime emergence.

No raw experimental acquisition or video was downloaded or evaluated; no ASD
line-table query or spectral fit was performed. Published methods, qualitative
results and incidental numerical excerpts are known prior information, not
reserved predictions. No new simulation, fitting campaign, apparatus purchase
or identification with fundamental matter follows.

#### Six fields for each correspondence card

1. **Phenomenon:** precise regime and evidence status, rather than a whole
   physical theory claimed from one resemblance.
2. **Reference equation:** source, full state, constitutive assumptions, units,
   boundaries and scale/size limit. External equations are comparisons, not
   undeclared TNFR laws.
3. **Observables:** instruments or simulated observations, preparation, clock,
   uncertainty and accessible inputs. Identify hidden state explicitly.
4. **TNFR dictionary:** use the [parameter ledger](NODAL_PARAMETER_FOUNDATIONS.md#2-parameter-and-dependency-ledger)
   to give each quantity's definition, identification method and evolution law,
   and mark it primitive, derived, supplied or diagnostic.
5. **Reduction:** state/observation map and matching of the full vector field
   on the stated domain, or a controlled approximation with an error bound.
   In one declared clock, a closed observation `H` requires
   `DH(z) F(z)=F_ref(H(z))`; matching one trajectory or one sine term is weaker.
6. **Prediction and decision:** predeclared response, fair comparator, reserved
   evidence and rejection/abstention criterion. If the models are equivalent
   in scope, record "no discriminating prediction in this regime"; identify
   an additional justified premise before claiming predictive novelty.

Proofs and raw evidence stay in their existing owners. The table is an index
of cards and prerequisites, not independently active campaigns.

#### Current evidence map

| Phenomenon | Present TNFR evidence and reusable owner | Missing bridge or limiting condition |
| --- | --- | --- |
| Diffusion / relaxation | **Exact conditional reduction:** isolated EPI transport and its [stability theorem](TNFR_DIFFUSION_STABILITY_THEOREM.md); separate [TCLab exploratory response](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/TCLAB_EXPLORATORY_PROTOCOL.md) | Measurement/clock and constitutive admission remain open; driven thermal input is not unforced diffusion. |
| Synchronization / Kuramoto-type dynamics | **Exact conditional observed-phase reduction and mode selection** in [derived form phase](nodal/DERIVED_FORM_PHASE.md#unequal-capacity-mode-selection-and-a-finite-phase-only-discriminator); supplied primitive-phase models are separate | Physical observation/clock map remains open; the admitted passive capacity family locks generically while fading, with no positive-capacity-ratio threshold. |
| Josephson / superconductivity | **Constitutive comparison candidate:** sine interaction and phase-current readers are reusable algebra | Electrical current/voltage, gauge-invariant junction phase, storage/dissipation and a superconducting bridge are absent. |
| Dynamical phase transitions | **Open model-specific test:** existing [restoration/response-slope criteria](CAPACITY_LOCALIZATION_BALANCE.md#8-a-local-form-capacity-relation-dissipation-and-restoration-criteria) | Select a complete law, control parameter and order parameter; distinguish bifurcation, finite crossover and thermodynamic transition. |
| Kibble–Zurek | **Prerequisites missing:** phase, memory and winding readers may support a future admitted model | Establish critical relaxation/correlation scaling, quench protocol, order-parameter manifold and defects first. |
| Turing / reaction–diffusion | **Conditional mechanisms and obstructions reusable:** pure diffusion versus the same [multichannel capacity closure](CAPACITY_LOCALIZATION_BALANCE.md#8-a-local-form-capacity-relation-dissipation-and-restoration-criteria) | A justified local reaction/feedback law and a spatial-mode instability test; nonuniform appearance alone is insufficient. |
| Critical phenomena | **No identified physical critical observable:** [field scope](../docs/STRUCTURAL_FIELDS_TETRAD.md#coherence-length) and spectral relaxation remain useful controls | Physical connected correlations, ensemble/dynamics, finite-size protocol and uncertainties; no critical exponent follows from the name `xi_C`. |
| Vortices / topological defects | **Conditional discrete winding evidence:** [retention and branch loss](COUPLING_WINDING_PERSISTENCE.md#6-canonical-loss-branch-crossings-and-observation-limits) | Spatial/cell realization, interpolation, physical order parameter and defect core; graph winding alone is not a physical vortex. |
| Solitons / localized coherent structures | **Conditional prepared transport and source obstruction:** a [finite full-state tube](nodal/LOCALIZED_IDENTITY_TRANSPORT.md) under positive-loss normalized-sine dynamics, with a [phase-uniform source exclusion](nodal/LOCALIZED_TRANSPORT_SOURCES.md#phase-flat-source-obstruction) for that directional identity | Prepared localization and direction remain premises; other mobile properties and bilateral organization remain open. Formation, collision, permanent motion and physical soliton/particle identification need separate evidence; the [research program](RESEARCH_PROGRAM.md#research-current-question) owns interaction admission. |
| BEC / superfluidity | **Deferred physical bridge:** classical phase observations are available | Quantum state/statistics, observables and constitutive bridge; classical phase order does not establish condensation or superfluidity. |
| Renormalization / universality | **Exact restricted coarse reductions and memory:** [scale bridge](TNFR_SCALE_GEOMETRY_AND_BRIDGE.md), [elimination](DERIVED_EPI_MEMORY.md) | Declared scale/time/field transformations and effective-model flow/fixed points; REMESH and nesting are not automatically RG. |
| Emergent geometry | **Conditional inherited geometry:** the same scale and observation owners; [operational identification boundary](nodal/RELATION_FOUNDATIONS.md#operational-relational-geometry) | Distinguish supplied support/length, state-space metrics and identifiable response geometry. Physical distance, clock, dimension and causal propagation require their own bridge; a tetrad readout supplies none by itself. |
| Time-dependent directional response | **Exact tangent representation and controlled finite kicks:** [moving-pulse oscillator/reversal identities](nodal/SINE_REPLICA_PULSE.md#sine-moving-pulse-parametric-representation), [physical comparisons](#moving-pattern-physical-synergies) | Transient, steady-state, work and power responses differ. Physical preparation, observation, clock and uncertainty remain unadmitted. |
| Fundamental particle properties / quantum theory | **Collective-property admission:** compare the [mechanisms and missing observations below](#collective-properties-and-fundamental-phenomena) | No particle or quantum identification; a bounded symmetry/interaction comparison is distinct from deriving a complete physical theory. Gravity, cosmology and substrate-origin campaigns remain deferred. |

<a id="collective-properties-and-fundamental-phenomena"></a>
#### Collective properties and fundamental phenomena

The target is a generative explanation, not a primitive-variable dictionary:
`joint nodal dynamics -> organized pattern -> interaction signature -> physical observation`.
A combination of form, phase, capacity, support and internal motion can have
properties absent from any individual coordinate. Whether those properties
explain charge, spin or another observed phenomenon is a further question.
The [ontology contract](EMERGENT_ONTOLOGY.md#research-target-physical-properties-of-collective-patterns)
and the [physical research prerequisites](RESEARCH_PROGRAM.md#physical-mapping-prerequisite)
govern that distinction. The following are reusable mechanisms and tests,
not established correspondences or independent research queues.

The [oscillator preparation/readout admission](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/PHASE_AMPLITUDE_MEASUREMENT_PROTOCOL.md#rossler-phase-information-admission)
illustrates this requirement: documented support and repeated scalar recordings
still need a justified state reduction, complete law and measurement model
before they can discriminate the TNFR candidates.

| Physical question | Actual TNFR mechanism available for reuse | Discriminating obligation |
| --- | --- | --- |
| Can one substrate generate distinct material families? | [Collective organization and scale hypotheses](EMERGENT_ONTOLOGY.md#research-target-physical-properties-of-collective-patterns), with conditional pattern and reduction results | Derive distinguishable dynamics, composition and measured responses. A shared substrate or scale change alone does not identify elements or derive the substrate's origin. |
| Can an organized excitation carry a conserved, transferable property? | [Weighted-form balance and boundary currents](nodal/SINE_PAIR_INTERACTION.md#sine-autonomous-regional-transfer), under fixed support, positive held capacities and the specified unforced sine law | Apply the [charge and magnetic-response boundary](#charge-and-magnetic-response-boundary): conservation, sign and additivity do not establish electric charge or electromagnetic coupling. |
| Can topology distinguish persistent identities and their responses? | Conditional winding sectors, [formation and retention](nodal/SINE_CONSERVATIVE_PREPARATION.md#sine-conservative-formation-retention), and [interface reflection controls](nodal/RELATIONAL_MEDIATOR_DYNAMICS.md#mediator-orientation-scope) | A cycle integer is not generally conserved across phase slips. Determine whether a retained probe distinguishes the proposed identity, rather than merely reading a supplied oriented cycle. |
| Can internal motion produce spin-like observable behavior? | [Global unordered pair state](nodal/SINE_PAIR_STATE.md#sine-global-pair-state), exact internal phase action and retained constituent motion | Derive physical spatial rotation, its observable action and outcome statistics. Circular phase symmetry and exchanging constituent labels do not supply these. |
| Can pulse, storage and response account for energy or inertia? | Same-law joint storage, regional work and the [nonlinear storage representation](nodal/SINE_PATTERN_DYNAMICS.md); conditional maintained internal pulses | Derive the observation of motion and force, clock and energy units. A storage invariant, oscillation frequency or graph kinetic metric alone supplies neither mass nor an energy-frequency quantum relation. |
| Can collective interaction produce measurable nonadditive work or energy? | [Distinct-neighbor response](nodal/SINE_CLASS_NEIGHBOR_NONADDITIVITY.md#sine-class-neighbor-nonadditivity) and [full-minus-tangent storage/loss excess](nodal/SINE_CLASS_STORAGE_EXCESS.md#sine-storage-exact-balance) under the same supplied law | Compare an independently observed interaction residual with matched lower-order alternatives; the [classical measurement below](#nonadditive-interaction-measurement) illustrates an observable, not an admitted TNFR correspondence or selected research target. |
| Can mediated interactions acquire an effective field description? | [Causal hidden-state elimination](nodal/RELATIONAL_MEDIATOR_DYNAMICS.md#mediated-pattern-interaction) retaining memory, initial state and forcing | Establish the effective field's dynamics and response, including its [observation geometry](#physical-geometry-comparison). Directional response and gauge diagnostics retain the [magnetic-identification boundary](#charge-and-magnetic-response-boundary). |
| Can collective patterns exhibit quantum properties? | Phase, internal motion, interference and memory are possible ingredients under their declared laws | Meet the [quantum-emergence obligations](#quantum-emergence-obligations), including transformations and detector statistics. These ingredients do not by themselves derive quantum mechanics. |

<a id="nonadditive-interaction-measurement"></a>

**Nonadditivity has a measurable classical counterpart.**
[Brunner et al.](https://doi.org/10.1103/PhysRevLett.92.078301)
measured a three-body contribution among optically trapped charged colloids,
subtracting separately measured pair potentials from the total interaction.
This motivates a physical test of inherited collective interaction. The
present TNFR excess is a transient storage/loss contrast against its complete
tangent model; it is not the experiment's equilibrium effective potential or
an identified potential of mean force. A comparison needs an independent
observation map, physical units, environmental and thermal dynamics,
preparation, input and clock models, and propagated errors. Calibration must
be separate from reserved predictions and equally informed alternatives.
The storage-observer admission prepares that mathematical observable; it
does not establish experimental attainability, quantum behavior or a new
fundamental force. The generative objective remains explaining formation,
identity and interaction from justified nodal dynamics, not reproducing this
apparatus. This illustrative comparison remains governed by the sole execution
plan and activates no experimental campaign.

<a id="physical-geometry-comparison"></a>

**Geometry can guide this comparison.** In fundamental physics the relevant
geometry often concerns states and their transformations, not a spatial
polyhedron. TNFR already represents circular phase and its common-rotation
symmetry. Superconducting phase differences and closed-loop constraints are
a useful physical comparator, but their electromagnetic coupling, units and
quantum state are additional obligations; see
[Feynman's superconductivity discussion](https://www.feynmanlectures.caltech.edu/III_21.html).
The geometry of spin-one-half transformations instead concerns two complex
amplitudes and their response to spatial rotations; see
[Feynman's spin derivation](https://www.feynmanlectures.caltech.edu/III_06.html).
The current TNFR phase action does not supply that rotation/measurement model.

The [balanced-neighborhood admission](nodal/SINE_CONSTITUTIVE_INFORMATION.md#balanced-neighborhood-information-admission)
makes the internal issue concrete: a zero sum of phase vectors does not by
itself determine every admissible phase current. Requiring cancellation for
all such geometries adds the information restriction that selects sine within
the stated kernel class. A geometric resemblance is therefore a way to pose
a discriminating question, not a substitute for its complete dynamics.

Three exact boundaries already sharpen this comparison:

1. The conserved weighted form changes under a common form-origin shift,
   while the declared relative dynamics do not. If the physical observation
   discards that origin, the uncentered total cannot alone define its intrinsic
   charge. The [common-origin owner](nodal/SINE_CONSTITUTIVE_INFORMATION.md#form-balance-common-origin)
   supplies the distinction; it does not exclude all future charge mechanisms.
2. In the global pair coordinates, common internal phase rotation acts as
   `(X,Z,P,U,W) -> (X,exp(i alpha)Z,exp(2i alpha)P,U,exp(i alpha)W)`.
   Every coordinate returns at `alpha=2*pi`. This is not an action of physical
   spatial rotations; the integer weights are not spin quantum numbers.
   Square-root branch exchange reconstructs the same unordered pair, not an
   antisymmetric quantum amplitude. The auxiliary U(2) construction has its
   own premises and does not repair that missing derivation.
3. Reflection can reverse a donor's winding while fixing its sole contact
   and the entire environment. Equivariance and uniqueness then give identical
   external responses for the matched preparations. A second labeled contact
   can break this indistinguishability, but its geometry is an explicit input.
   The [finite two-contact sine response](nodal/SINE_PAIR_INTERACTION.md#sine-two-contact-orientation-response)
   makes that distinction constructive: opposite acute C5 twists with equal
   storage give separated ordered probe responses while retaining their
   winding through the specified readout. The contacts and backreaction are
   retained. This is an orientation-sensitive interaction, not intrinsic charge.

<a id="charge-and-magnetic-response-boundary"></a>

**Charge and magnetic response remain physical identifications to establish.**
The [relative-inventory construction](nodal/SINE_PAIR_INTERACTION.md#relative-inventory-and-a-physical-property-boundary)
removes the common-form-origin dependence above and inherits the same boundary
current under its fixed-support, positive-held-capacity, unforced sine law.
It remains a continuous excess relative to a fixed whole support. Its zero
total follows from centering; it is not evidence of physical neutrality or
charge quantization. Equal inventory also need not give equal subsequent
interaction. The balance is a reusable mechanism, not an electromagnetic law.

The [finite normalized-interface comparison](nodal/ORGANIZED_INTERFACE_FACTORIZATION.md#finite-interface-factorization-result)
further excludes a purely multiplicative scalar source/probe description
for its acquired sine-law families, even after all allowed reading-error
corrections. The changing contacts consume different retained phase
correlations. This is a TNFR factorization obstruction, not a test of an
independently measured electric charge or electromagnetic interaction.
Any physical comparison must declare its reference regime and its spatial,
preparation and observation maps before using response rank as a criterion.

The [charge-observation admission](nodal/ORGANIZED_CHARGE_OBSERVATION.md)
now makes one such comparison explicit. Under the uniform-quarter sine law,
every conserved identical-site additive circular observation on the full
domain is affine in total form. A retained reference permits a nonzero
inventory, but its entire fixed-shape spatial density does not close under
the declared unforced Ohmic electroquasistatic reference: equal densities
can have different TNFR derivatives. A homogeneous local edge redistribution
also fails smooth density closure near the actual acute C9 twist. These are
map/domain restrictions, not an exclusion of electric charge, polarization
or a model retaining independent internal material state. The reference's
ordinary extended-charge response already permits rank two.

The [complete-state electrical comparison](nodal/ORGANIZED_ELECTRICAL_REALIZATION.md)
retains phase and an independently supplied ideal Josephson reference. The
direct fine-island map fails the required capacitance signs on C9 and the
same-slot 54-node contact. In contrast, the exact six-child helical carrier
has an explicit passive lumped-circuit realization: aggregate charge and
circular registration phase obey the full reference law, with the variable
storage and total loss matched. Its dense capacitor/resistor wiring is part
of the construction. The [source-inclusive comparison](nodal/ORGANIZED_ELECTRICAL_SOURCE.md#source-electrical-admission-result)
admits actual off-carrier preparation errors on the unchanged finite contact
horizon, with explicit hidden current, storage and work bounds. It remains
conditional on actual initial collective coordinates, not their recovery
from existing form readings. Sensor calibration, physical preparation and
support switching have not been admitted. The Josephson relations and their constants remain
supplied physics, and the result does not derive quantum behavior.

The [operational comparison](nodal/ORGANIZED_ELECTRICAL_IDENTIFICATION.md)
now characterizes the component-shape and scale-independent relation remaining
after separate capacitance/conductance calibration. It is a conditional
restriction of the fixed complete law, not a universal TNFR constant; an
equally configured conventional circuit remains indistinguishable. The
reference also excludes finite-work instantaneous relative-phase jumps,
so the existing mathematical observation word is not already a laboratory
preparation. No physical data or apparatus has passed this admission.

The [one-pulse construction](nodal/ORGANIZED_ELECTRICAL_ACTUATION.md#finite-actuation-result)
provides a finite external input without observing hidden phases, with
actual-source identity and full work bounds. Its necessary continuous costs
are substantial in structural units; no laboratory energy scale or efficient
actuator follows. The changed elapsed time and residual form prohibit reusing
the original instantaneous observation inverse without a new protocol proof.

The [finite-input protocol](nodal/ORGANIZED_FINITE_OBSERVATION.md#finite-observation-result)
provides that separate proof: diffusion-corrected form readings recover the
initial collective winding on one continuous history with supplied finite
inputs. The complete source and work costs remain explicit. Interpreting
those readings and inputs as a calibrated electrical experiment still
requires a physical observation, preparation, clock and error model; no
laboratory response was evaluated.
The [fixed C5 specification](nodal/ORGANIZED_ELECTRICAL_PROTOCOL.md)
now derives this voltage dictionary, carries the actual fine deviations
through all finite inputs and separates source error from sensor uncertainty.
An unnormalized current statistic avoids requiring observed initial phases;
its conditional amplitude restriction still needs independently admitted
physical calibration, preparation, timing and tracking.
The [reserved mathematical comparison](nodal/ORGANIZED_ROBUST_CURRENT.md#robust-current-result)
now separates the fixed and doubled amplitudes under a declared joint
uncertainty box, with each model's complete history bounded independently.
The result concerns disjoint prospective record sets. Independent physical
support for the preparation and measurement premises remains unestablished.
The [independent feasibility review](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/ORGANIZED_ELECTRICAL_FEASIBILITY.md)
finds no admitted apparatus in the reviewed sources: the endpoint-voltage
method has a clock-independent precision/aperture demand, positive ring
capacitance violates its exact matrix shape, and complete preparation is
missing. This limits the specified experimental bridge, without rejecting
either conditional law or establishing a universal physical obstruction.

The [two-contact response](nodal/SINE_PAIR_INTERACTION.md#sine-two-contact-orientation-response)
already establishes orientation-sensitive interaction in a specified finite
experiment with evolving source and probes. The
[moving-pulse work response](nodal/SINE_REPLICA_PULSE.md#sine-moving-pulse-finite-work-response)
supplies a different finite-delay contrast about an internally moving pattern.
Neither overrides the [equilibrium same-type reciprocity result](nodal/RESONANCE_FOUNDATIONS.md#same-type-port-reciprocity).
Their preparations, probes and observables differ; an ordered transient or
finite-delay work contrast is not a winding-odd Hall susceptibility. The
[magnetic-texture admission](#skyrmion-directional-response-admission) records
the missing spatial-motion, drive and measurement bridge.

The auxiliary [gauge readout](GAUGE_SYMMETRY_AND_UNIFICATION.md#23-cycle-closure-residual)
is a vertex-derived connection with identity U(1) cycle holonomy on its
admitted domain. Individual wrapped differences may sum to a multiple of
`2*pi`; this does not supply independent magnetic flux or curvature. Likewise,
the [chirality contraction](EXTENDED_FIELDS_AND_DERIVED_QUANTITIES.md#31-chirality-chi)
is a diagnostic, not a derived magnetic moment. Names assigned to diagnostic
charges do not establish physical sources or conserved electric charge.

A proposed electromagnetic realization must connect a pattern's property,
its transport and its interaction under compatible complete laws, with
independently justified spatial orientation/motion, observation, clock and
units. It must predict the force or field behavior of the claimed regime;
see the [electromagnetic force and field relations](https://www.feynmanlectures.caltech.edu/II_01.html).
Supplying those physical laws as extra equations is a constitutive model,
not their emergence from TNFR. These obligations refine the common research
target; the research program alone selects a charge or magnetism comparison.

<a id="quantum-emergence-obligations"></a>

**Quantum emergence remains a hypothesis.** A common relational substrate
could be proposed as an explanation of quantum properties, but no such
derivation is established here. Phase, interference, persistent patterns or
hidden memory alone do not supply quantum detector statistics. A claimed
realization must derive the relevant preparation, interaction with a detector
and outcome probabilities, including the Born rule where claimed; see
[Feynman's comparison of wave and quantum interference](https://www.feynmanlectures.caltech.edu/III_01.html).
Spin requires the rotation and measurement obligations above. Correlations
between separated measurements must also respect the restrictions exposed by
[Bell experiments](https://arxiv.org/abs/1508.05949): a locally causal hidden-state
model with measurement-setting independence obeys Bell bounds. A shared
history or rhythm does not evade those premises. Graph adjacency is not an
established physical causal structure. A proposed TNFR realization must state
which assumptions it satisfies; adding a desired quantum probability rule
does not derive it. These are future acceptance obligations, not a quantum
implementation or an additional research queue.

**Independent physical comparisons.** These primary sources identify concrete
phenomena and measurement obligations; they do not validate TNFR:

- [Saminadayar et al., fractional quasiparticle charge](https://arxiv.org/abs/cond-mat/9706307)
  measure charge through tunneling noise in a fractional quantum Hall system.
  This demonstrates a measurable collective excitation property in an already
  material, quantum system. It motivates testing transport and measurement
  together, without deriving electrons or quantum dynamics from TNFR.
- [Jiang et al., skyrmion Hall response](https://arxiv.org/abs/1603.07393)
  observe transverse motion of magnetic textures under applied current.
  This provides an example of geometric organization connected to a measured
  response. Its magnetic substrate and driving remain physical inputs; a
  graph winding or persistent TNFR region alone does not reproduce that law.
- [Fan et al., single-electron magnetic moment](https://arxiv.org/abs/2209.13084)
  supplies a stringent, dimensionless response benchmark. A proposed electron
  would need mutually compatible charge, spin and magnetic-response predictions,
  not a tuned value in one channel. The [spin-one-half rotation reference](https://www.feynmanlectures.caltech.edu/III_06.html)
  explains why a relative spinor phase in an interference/measurement model is
  different from a classical coordinate branch or an unobservable global sign.

The useful near-term comparison is **pattern identity plus interaction
response**. The first two examples concern collective excitations of existing
matter, whereas the third concerns an elementary particle; this difference in
explanatory depth must survive any future successful comparison. Published
results are known constraints, not unseen validation data. No raw response
archive from these studies has been admitted here, no electron constants have
been fitted, and no additional force or quantum measurement rule is installed.

<a id="skyrmion-directional-response-admission"></a>
#### Selected comparison: directional motion of a magnetic texture

**Admission result:** `physical_bridge=not_admitted`, `evaluation=not_tested`.
The [Jiang experiment and methods](https://arxiv.org/pdf/1603.07393)
provide an ordinary-laboratory comparison of collective identity and response:
optical MOKE imaging measures planar texture motion under electrical pulses.
Its topological sign belongs to a two-dimensional magnetization texture, an
S2-valued field. Its current-driven motion and magnetic preparation are
independent experimental inputs. Pinning and boundary effects limit a simple
rigid-texture description. These observations are published prior knowledge.

For a declared interval and nonzero longitudinal displacement, a candidate
dimensionless observation is `R=Delta_y/Delta_x`. A matched, approximately
linear drift regime motivates three distinct controls:

| Operation | Comparison obligation |
| --- | --- |
| Reverse texture polarity at fixed drive and axes | Test the change of transverse response relative to longitudinal response |
| Reverse drive at fixed texture and axes | Test whether both displacement components reverse, preserving their ratio in the claimed regime |
| Reverse a reporting axis only | Track the conventional sign change without claiming a different physical state |

This is an admission design, not an assumption that arbitrary experimental
regimes satisfy those parities. The [publisher's supplementary listing](https://www.nature.com/articles/nphys3883)
contains methods and movies, but the published movie descriptions concern
different drive regimes. They are not a verified matched reversal holdout.
No independently indexed raw trajectory archive or calibration/evaluation
split was located in this bounded review; movies and response arrays were
not opened. No claim of exhaustive dataset absence is made.

**The missing TNFR bridge is specific.** The present two-contact result
observes `x_A-x_B` on supplied fixed support. It has no admitted observation
of a translating spatial center, magnetization texture or physical drive.
S1 cycle winding does not identify the S2 texture degree. Joint TNFR variables
could in principle support a more complete collective observation, but that
map must follow their dynamics and preparation rather than fitting the
already published Hall angle. Importing a magnetic/Thiele equation would
supply the missing dynamics instead of deriving it.

There is also an exact dynamical screen, before any data fitting. The
[same-type port reciprocity result](nodal/RESONANCE_FOUNDATIONS.md#same-type-port-reciprocity)
shows that equilibrium linear form-input/work-output response is symmetric
and unchanged by reversing a critical twist. The signed two-contact
transient therefore cannot be reinterpreted as a winding-odd linear Hall
susceptibility. An antisymmetric mixed form/phase response is insufficient
as well: an ordinary canonical oscillator already supplies it.

**Retained internal motion** supplies a scoped mathematical distinction. The
[moving doubled-C5 pulse](nodal/SINE_REPLICA_PULSE.md#sine-moving-pulse-work-response)
has a certified nonzero finite-delay response contrast between two distributed
form probes with matched work outputs. Its varying symmetric stiffnesses
need not commute over time. Static reciprocity, winding and motion reversal,
and member/port relabeling remain separate controls. That result concerns
infinitesimal probes about a moving preparation.
The [finite-kick continuation](nodal/SINE_REPLICA_PULSE.md#sine-moving-pulse-finite-work-response)
provides a sufficient positive probe radius, but does not resolve that physical
admission. It is not identified magnetism. The
[research program](RESEARCH_PROGRAM.md#research-current-question)
determines whether this comparison is reopened after its information,
complete-law and measurement dependencies are admitted. No large data
download or magnetic-law fit is justified by the present comparison.

<a id="moving-pattern-physical-synergies"></a>
#### Moving-pattern response: precise physical synergies

The closest admitted mathematical comparison is with **time-dependent
oscillator response**, a mechanism used in physics of wave transport.
This does not identify a particle; it makes the collective response amenable
to established symmetry, energy and observation tests. The
[exact representation and reversal proof](nodal/SINE_REPLICA_PULSE.md#sine-moving-pulse-parametric-representation)
own the TNFR derivation. Here "moving" denotes an evolving internal pattern
and its response coefficients, not a localized identity propagating across
support. That claim uses the separate
[transport contract](EMERGENT_ONTOLOGY.md#localized-identity-transport).
The following cards identify reusable results and their missing premises.

**Time-varying oscillator card.**

1. **Phenomenon.** Source/receiver interchange can change vibration response
   in a modulated system. [Wu and Yousefzadeh, Eqs. (1)-(7)](https://arxiv.org/html/2410.08533v1)
   study two oscillators with prescribed stiffness modulation, damping and
   harmonic forcing. Their response comparison includes phase; unequal
   transmitted signals need not mean unequal time-averaged output norms.
2. **Reference equation.** Their model has the form
   `r''+2*zeta*r'+K(t)*r=f(t)`, with symmetric K and phase-shifted modulation
   of its diagonal entries. It is a driven model, not a proposed TNFR law.
3. **Observables.** Their exchanged source/receiver responses are steady
   quasiperiodic displacements, including sidebands, phases and norms. TNFR's
   present observation is instead a finite-delay centered work difference
   after initial form kicks. These are distinct experiments.
4. **TNFR dictionary.** The collective tangent coordinates satisfy
   `y''+S(tau)*y=0`, with `y=D^(-1/2)q` and symmetric
   `S=D^(1/2)*C(tau)*D^(1/2)`. Its variation is inherited from the autonomous
   internal pulse. No primitive variable is identified with a sensor or mass.
5. **Reduction.** This is an exact invertible transformation of the admitted
   tangent block. The actual work kernel is
   `H=20*D^(1/2)*G'(tau)*D^(1/2)`, where `G(0)=0,G'(0)=I`.
   It therefore compares initial-velocity to velocity, not force to
   displacement or a steady scattering matrix. Finite kicks retain the full
   fine nonlinear law and have a separate error theorem.
6. **Prediction and decision.** The fixed pulse produces a finite centered
   contrast with a positive bound; the frozen-stiffness linear control does
   not. This is a mathematical compatibility result, with **no physical
   discriminating prediction established**. A physical comparison must admit
   the collective preparation, matched readout, clock and noise, and retain
   the source of modulation energy. Do not import the external pump and then
   describe the resulting dynamics as autonomous TNFR emergence.

**Reversibility card.** A forward-window directional contrast is compatible
with a reversible complete law. [Brandner, Saito and Seifert, Eq. (42)](https://arxiv.org/pdf/1505.07771)
relate thermodynamic response coefficients after reversing the driving
protocol and magnetic field; their stochastic, cycle-averaged setting permits
unequal off-diagonal coefficients for a fixed asymmetric protocol. Its
Onsager-Casimir coefficients are not the deterministic TNFR work kernel.
Similarly, [Wapenaar, sections 7, 10 and 11](https://pure.tudelft.nl/ws/portalfiles/portal/236831004/wapenaar-2025-green-s-functions-propagation-invariants-reciprocity-theorems-wave-field-representations-and-propagator.pdf)
derives endpoint-swapped reciprocity and propagator relations for
time-dependent wave equations. Their transferable method is to compare the
complete two-time propagator and its bilinear invariant, retaining endpoint
and field parities. TNFR supplies its own exact `M_R=R*M^-1*R` identity;
the reversed history starts at the reversed original endpoint. There is no
thermal ensemble, temperature or measured magnetic field identified here.
The empirical obligation is a declared reversal operation and measured
response under both preparations; an asymmetric matrix entry cannot itself
be scored as microscopic time-reversal violation.

**Effective geometric-force card, conditional and deferred.**
[Berry and Robbins](https://michaelberryphysics.wordpress.com/wp-content/uploads/2013/07/berry242.pdf)
derive geometric reaction forces from an explicitly supplied classical
slow-fast Hamiltonian, including a magnetic-like antisymmetric contribution.
Their example contains a classical spin rather than deriving one. TNFR's
retained hidden-state/memory results suggest examining such reduction methods
only when a justified time-scale separation and collective observation demand
them. A candidate must specify slow and fast state, preparation, clock,
controlled elimination error and the resulting measured force response.
Neither that reduction nor a Berry curvature is supplied by the present
finite-delay commutator. In fact the existing stiffness depends on one
regular coordinate delta and retraces its path over a libration; its
[adiabatic stiffness-mode holonomy](nodal/SINE_REPLICA_PULSE.md#sine-moving-pulse-parametric-representation)
is trivial. Other retained-state or nonadiabatic constructions have separate
obligations. The term "geometric magnetism" therefore labels
the external comparison, not a TNFR discovery of magnetic charge or spin.

The immediate empirical limitation is quantitative as well as conceptual:
the sufficient finite kick has a raw four-reading lower margin of about
`1.15e-15` in the declared structural units. There is no admitted conversion
to a laboratory signal or noise floor. A positive mathematical margin does
not select a practical experimental regime. Published responses above are
known constraints; no raw dataset, holdout prediction or physical fit has
been admitted in this comparison.

<a id="metabeam-physical-admission"></a>
#### Mechanical temporal-interface candidate: data exist, direct bridge excluded

**Decision:** `physical_bridge=not_admitted`, `evaluation=not_tested`.
[Wang et al., temporal refraction and reflection in elastic beams](https://www.nature.com/articles/s41467-025-64530-8)
provide the strongest mechanical candidate inspected in this bounded intake.
Their Eq. (1) uses prescribed scalar bending stiffness D(t) and fixed mass
density. Thirty controlled piezoelectric patches modulate the medium; a
separate actuator launches three-cycle bursts, and laser Doppler vibrometry
measures transverse velocity. The mechanical subsystem exchanges energy
with the shunting circuit. Its externally controlled preparation is not the
autonomous pulse plus matched initial kicks of the current TNFR protocol.

**Data status.** The [public record](https://pmc.ncbi.nlm.nih.gov/articles/PMC12568997/)
lists a 23.8 MB Source Data workbook. The successfully inspected
[article XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12568997/fullTextXML)
identifies `41467_2025_64530_MOESM3_ESM.xlsx`. Retrieval did not complete;
no workbook sheets or response cells were read, no local archive/hash was
created, and no calibration/evaluation split was admitted. This is verified
published availability, not absence of public data.

**The model obstruction precedes fitting.** Under the ideal fixed-mass,
fixed two-mode reduction of uniform bending stiffness, `K(t)=D(t)*K_0`.
The [clock/basis-independent discriminator](nodal/SINE_REPLICA_PULSE.md#sine-pulse-stiffness-discriminator)
excludes its equality with the current varying TNFR pulse stiffness: the
determinant-versus-trace quadratic coefficient is at most one quarter for
any symmetric affine one-control family, whereas the selected TNFR geometry
requires `(1160+480*sqrt(5))/1089`. Changing the time scale or fitting an
arbitrary temporal D cannot remove that distinction. This is an exact
restriction on the declared families, not a fitted discrepancy in the data.

The source also describes frequency-dependent effective stiffness and
coupled electromechanical numerical equations; its cited supplementary
approximations were not inspected. Therefore the obstruction is **not** a
claim about every circuit-coupled beam model, projection or additional mode.
Prescribed stiffness switching and the published input/output roles also
do not supply the current TNFR preparation or work kernel. The unverified
noise/readout bridge remains open independently of the structural exclusion.

A related [microwave time-interface experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC11310315/)
announces data and code at [PURR](https://doi.org/10.4231/W2W3-8H49). Its
optically switched circuit is another externally controlled comparison;
no repository files or response arrays were inspected, and it was not
selected as a fallback physical fit.

#### Composed mechanisms and the constituent hypothesis

The negative direct comparison does not exclude properties emerging from
a combination of TNFR mechanisms. A scoped composition can retain geometric
identity, internal motion, storage/boundary work and interface response under
one complete law. The present stiffness discriminator specifies a property
of that combined motion which is absent from a simpler scalar control.
It does not add a primitive variable or identify a matter constituent.

For a proposed physical property, declare the joint state and interactions,
derive its symmetry and composition rules, and test an independently
observable response. A conserved quantity, a winding integer and a directional
response cannot be combined into electric charge or spin by naming them so;
the physical transformation and measurement laws must agree as well.
Retained circuit or material degrees of freedom may supply relevant
comparisons, but their external laws remain comparators until a justified
TNFR reduction has been established. The plan determines whether a specific
comparison is needed by an admitted information/law claim; this paragraph
does not start multiple constituent campaigns.

#### Interaction and musical analogies: questions, not identifications

Particle collisions motivate an **input-pattern to output-pattern** question:
which identities survive, transform, split or appear, with what measured
response and balances? Collider experiments actually reconstruct particle
products, momenta and energies through detectors; see the
[CMS detector description](https://cms.cern/detector).
TNFR currently has no physical collision energy, particle species, cross
sections or quantum outcome rule identified by its contact study. Its
[prepared contact and formation boundary](COHERENT_PATTERN_CONTACT.md)
can inform the mathematical interaction question without being called a
particle-collision explanation. This analogy opens no collider-data campaign
and does not change the workstation/ordinary-laboratory empirical scope.

Music suggests complementary observations: frequency relationships, beating,
phase locking, rhythm and the response to a perturbation. Acoustic structure
and perceived consonance require separate explanations. Experimental work
distinguishes harmonicity from beating in
[consonance perception](https://mcdermottlab.mit.edu/papers/Cousineau_McDermott_Peretz_2012_amusia_consonance.pdf),
while [cross-cultural measurements](https://mcdermottlab.mit.edu/papers/McDermott_etal_2016_consonance.pdf)
show that consonance preferences are not uniform across populations.
An appealing frequency ratio or musical pattern therefore does not establish
one universal structural preference or a shared particle-generating law.

For TNFR, reuse the existing modal, derived-phase and synchronization owners
before making an acoustic correspondence. A mode of a supplied Laplacian,
a damped form oscillation and a maintained audible tone have different
dynamics and measurement requirements. A future comparison needs a declared
output signal, clock and prediction; sonifying telemetry does not validate
the dynamics. These are supporting prompts for the sole research queue,
not two new experimental programmes or a reason to select pleasing results.

<a id="physical-binding-and-interaction"></a>
#### Binding: a stable relation is not the origin of interaction

Three laboratory examples distinguish formation of a bound configuration from
creation of a previously nonexistent fundamental interaction. They supply
mechanism comparisons, not admitted TNFR reductions or additional task queues.

| Observed phenomenon | Mechanism and supplied conditions | Useful TNFR question |
| --- | --- | --- |
| [Single NaCs molecule assembled from two trapped atoms](https://arxiv.org/abs/1804.04752) | Two separately trapped atoms are brought together; optical excitation produces an excited molecular state. Atomic structure, electromagnetic interaction and laser preparation are inputs. | Can the declared dynamics form a joint state, and what interaction and preparation make that transition possible? Phase agreement alone is not a molecular binding law. |
| [Optical binding of dielectric microspheres](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.63.1233) | An applied optical field induces separation-dependent forces with alternating sign and experimentally observed bound configurations. The illuminating field and particles already exist. | Can a retained mediator produce a restoring relative geometry, including configurations that do not bind? A stable relative configuration need not be a newly created primitive edge. |
| [Orbiting pairs of walking droplets](https://journals.aps.org/prfluids/abstract/10.1103/PhysRevFluids.2.053601) | A vertically driven liquid bath mediates wave interactions. Spatial wave damping and adaptation of impact phase affect orbital stability. The bath, droplets and driving are supplied. | Can phase, internal deformation and retained history predict capture or loss of a collective state, with the driving and dissipation accounted for? |

The droplet mechanism is particularly close to the question about rhythm and
geometry: [controlled changes of impact phase](https://journals.aps.org/prfluids/abstract/10.1103/8z1k-c144)
also rearrange bound droplet lattices. This is evidence for the reported fluid
system, not for a primitive TNFR phase or the emergence of matter. Its external
vibration must not be silently identified with an internally derived pulse.

For these comparisons, keep four obligations separate: the channel that lets
components influence each other; an admitted joint state; a dynamical route
into it; and its response to perturbations or separation. A favorable final
state alone supplies neither a capture trajectory nor its timing. Quantum
molecular binding, driven optical organization and dissipative fluid orbits
also need not share the same energy function or constitute one mechanism.

TNFR's positive form/phase storage is not an identified chemical binding
energy. Adding a negative edge reward to make attraction occur would be a new
constitutive premise, not a derivation from these experiments. The
[connection-mechanism audit](nodal/RELATIONAL_EFFECTIVE_CONNECTIONS.md#connection-mechanisms-and-mediators)
instead reuses native memory, support work and joint reset accounting to
separate effective interaction, reinforcement and primitive support birth.
Explaining known binding as a later consequence of a more primitive theory is
a legitimate research objective; these analogies do not establish that such
a theory exists or that its microscopic mechanisms must be identical.

<a id="magnetic-binding-comparison"></a>
#### Magnetic binding: orientation is a test, not an identification

Magnetic interactions can organize matter before permanent contact. In
[field-induced colloidal assembly](https://www.nist.gov/publications/field-induced-formation-linear-mesoscopic-polymer-chains-ferromagnetic-nanoparticles),
dipolar attraction organizes coated cobalt particles into chains; a separate
process fixes those chains permanently. Experiments on
[magnetic Janus rods](https://www.nature.com/articles/ncomms2520) also show how
particle shape and permanent dipoles affect the assembled geometry. These
results concern existing matter and magnetic interactions, not their origin.

A magnetic dipole comparison requires an orientation-sensitive observable and
response. The [dipole energy and torque](https://ocw.mit.edu/courses/8-07-electromagnetism-ii-fall-2012/4c8c6cd312d191f598cde03893a5f614_MIT8_07F12_ln11.pdf)
depend on the dipole moment and the local magnetic field; a scalar attractive
response or phase agreement alone does not identify that mechanism. A physical
bridge must independently specify the spatial orientation, field/response,
units and applicable regime. Magnetic assembly is also not a general account
of chemical bonding. No magnetic force or dipole law is imported into TNFR
by this comparison.

The [charge and magnetic-response boundary](#charge-and-magnetic-response-boundary)
centralizes the available TNFR mechanisms and their limits. Two-contact
orientation responses and moving-pulse work contrasts are established under their
respective hypotheses; the single-contact reflection obstruction retains its
own scope. The remaining physical question is whether an independently admitted
preparation and observation connect a derived interaction to a specified
magnetic regime. Neither these responses nor the assembly examples establish
magnetic binding or a pre-material origin from TNFR.

<a id="vibrational-organization-and-binding"></a>
#### Vibrational organization and effective binding

A dynamically maintained relation can be an effective bond; it need not be
a permanent material connector. The relevant distinction is between response
to a shared drive and interaction mediated by the driven environment.

In ordinary Chladni experiments, grains reveal a vibrating plate's or
membrane's mode geometry by accumulating near vibration nodes. A
[measured space-dependent diffusion model](https://doi.org/10.1103/PhysRevResearch.7.L032001)
explains accumulation through lower grain mobility in those regions. This
is a tested mechanism in the reported regime, not a universal law for all
particle sizes, media and excitation amplitudes. The resulting pattern alone
does not establish mutual binding between grains.

There are also actual wave-mediated bonds. In
[acoustically levitated lock-and-key grains](https://doi.org/10.1103/PhysRevResearch.5.013116),
secondary sound scattering creates shape-dependent attractive interactions
and selective assembly. A separate experiment
[measures interparticle scattering forces and collective deformation](https://arxiv.org/abs/2406.18710).
Thus common vibrational organization and binding can coexist in one physical
system, while requiring distinct causal evidence. These experiments supply
matter, an acoustic medium and external driving; they do not derive them.

For TNFR, reuse the modal scope below and the
[derived mediator memory](nodal/RELATIONAL_MEDIATOR_DYNAMICS.md#mediated-pattern-interaction).
The useful control holds the external preparation fixed and perturbs one
region: does the other's response depend on that perturbation through the
mediator, and is a declared relative configuration restored? Shared motion
alone does not establish that dependence; dependence alone does not prove
capture or binding. Current supplied-support mediation establishes an
interaction channel, not spatial acoustic forces or spontaneous support.
This comparison informs the existing work package without importing a sound
wave equation or reopening a separate empirical campaign.

<a id="collective-flocking-comparison"></a>
#### Flocking: maintained organization with changing neighbours

Starling flocks provide a comparison for collective coherence maintained by
active responses. A
[three-dimensional field study](https://doi.org/10.1073/pnas.0711437105)
inferred an interaction neighbourhood of roughly six to seven nearest birds,
across the observed flock densities. This is a domain-specific empirical
finding, not a universal neighbour count or a TNFR support law. Measurements
of [collective turns](https://doi.org/10.1038/nphys3035) found propagating
direction changes with little attenuation and motivated a model including
behavioural inertia, rather than purely diffusive information transport.

The reusable question is how local interaction, response time and changing
neighbourhoods maintain a collective organization through deformation.
Coherence need not require a rigid outline or permanently identical edges.
The birds supply propulsion and sensory responses; a shared pattern does not
identify magnetic or acoustic binding, nor does it equate flight heading or
wingbeat with the primitive TNFR phase. A TNFR reduction would have to justify
its state, support updates and propagation law and then predict a reserved
collective response. The structural analogy is a supporting comparison, not
evidence that these systems share one microscopic law.

#### First card: derived and supplied phase dynamics

The reference comparison is a declared Kuramoto-type law
`theta_dot_i=omega_i+sum_j K_ij*sin(theta_j-theta_i)`. Coupling normalization,
frequency distribution, support and finite/continuum limit are part of that
model. Transition type is not universal: the cited
[frequency-dependent Kuramoto study](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.106.044310)
derives and numerically studies different transitions for specified choices.
It is not experimental validation of TNFR.

The existing coupled directed triangles supply a stronger starting point than
assigning a sine law. With equally oriented unit triangles, reciprocal unit
links between corresponding vertices, common fixed capacity `nu>0` and pure
EPI diffusion, the [exact reduction](nodal/DERIVED_FORM_PHASE.md#212-a-coupled-amplitude-and-phase-law-derived-from-fine-diffusion)
gives, for positive contrast amplitudes,

\[
\dot\psi_a=-\frac{\sqrt3\nu}{4}
 +\frac\nu2\frac{r_b}{r_a}\sin(\psi_b-\psi_a).
\]

Equal amplitudes form a restricted invariant family with
`delta_dot=-nu*sin(delta)`. This is a Kuramoto-type two-phase reduction in a
rotating frame, with coefficients inherited from the supplied fine graph.
General angular prediction needs the amplitude ratio; absolute form needs
amplitudes and means, and zero contrast needs Cartesian continuation. Total
contrast strictly decays. This provides an emergent observed interaction,
not sustained oscillators, a many-body threshold or primitive-phase identity.

| Mechanism | Actual role and reusable owner | Correspondence verdict |
| --- | --- | --- |
| Derived form phase | Regional contrasts observed from the fine diffusion generator; [existing controls](../tests/physics/test_coupled_directed_form_phase.py) | Exact conditional amplitude/phase reduction; the two observed phases close without amplitude information only on restricted invariant preparations. |
| Supplied sine evolution | [`propose_u3_gated_phase_step`](../src/tnfr/dynamics/phase_evolution.py); [P2 locking](nodal/FORCED_PHASE_LOCKING.md#26-conditional-phase-locking-and-form-restoration-on-fixed-p2), [K3 reduction](TNFR_SCALE_GEOMETRY_AND_BRIDGE.md#joint-evolving-phaseform-reduction-on-fixed-k3) | Capacity-as-angular-rate, gain, admitted-neighbor averaging and U3 gate are supplied premises; not unrestricted Kuramoto. |
| Native phase coordination | [Per-call circular-mean relaxation](nodal/FORCED_WINDING_AND_WRITERS.md#34-native-runtime-admission-uses-relaxation-not-the-supplied-sine-clock) | Different execution law; it has no supplied physical `dt` or free angular advance. |
| Conditional joint form/phase exchange | [Native pulse scope](nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#relational-pulse-scope) and [precontact locking](nodal/RELATIONAL_SUPPORT_EVENTS.md#precontact-rhythm-and-locking) | Geometry-dependent damped modes and a reversible periodic boundary are properties of the stated law. Matching rhythms does not derive an edge, and a modal graph-wave spectrum is not an observed nodal pulse. |
| Phase contribution to EPI pressure | Arg of a neighbor resultant, through [configured pressure](NODAL_PARAMETER_FOUNDATIONS.md#21-the-implemented-pressure-is-a-specified-relational-map) | Not the sine phase row or an electrical current. The [existing Arg/current discriminator](nodal/PRESSURE_CONSTITUTIVE_SCOPE.md) must not be repeated as a new discovery. |
| Named UM/RA events and cycle readouts | [Operator contracts](STRUCTURAL_OPERATORS.md) and [winding certificates](../src/tnfr/physics/winding_certificates.py) | U3 compatibility is admission; RA primarily blends EPI. A name or gate does not select an oscillator law. |

The observed quantities are phase separation, amplitude ratio and full contrast
budget, not automatically `C` or the tetrad. Physical instrument mapping is
open. The existing phase-only, radial-response and branch-loss witnesses are
negative controls; the [source-matching owner](nodal/PHASE_FORM_EXCHANGE.md)
defines the full-state obligation before feeding observed phase into pressure.
Exact agreement on the restricted reduction is an equivalence result, not
an exclusive physical prediction. Further contrasts require a stated new
premise and prospective response; this card does not authorize a large sweep.

The [completed unequal-capacity extension](nodal/DERIVED_FORM_PHASE.md#unequal-capacity-mode-selection-and-a-finite-phase-only-discriminator)
now provides that bounded contrast. For fixed positive capacity within each
triangle, generic contrast directions approach a predicted capacity-dependent
lag bounded by `atan(sqrt(3)/5)`; an exceptional fast eigenline is retained.
All amplitudes still decay. Starting with equal amplitudes does not justify
holding them equal: at relative phase `pi/2`, the full relative-phase
acceleration is `-5*(nu_0-nu_1)^2/8`, while the frozen-ratio approximation
predicts zero despite matching the initial relative angular velocity. The retained
finite control separates these predictions without fitting a phase gain.
This closes the first mathematical card. The
[conditional measurement contract](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/PHASE_AMPLITUDE_MEASUREMENT_PROTOCOL.md)
now specifies the spatial observation and uncertainty test, but admits none
of the existing public sources for this directed law. The subsequent
[six-study review](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/archive/measurement/TRANSPORT_SOURCE_REVIEWS.md#directed-source-decision-2026-09-26)
also admits none; the exact-model physical test is parked. MOSTR is a deferred
three-tank transport lead, not evidence of this phase mechanism. The primary
[collective-emergence objective](EMERGENT_ONTOLOGY.md#research-target-physical-properties-of-collective-patterns)
does not require one-to-one sensor mappings for primitive EPI. Reciprocal scalar
RC/thermal dynamics cannot be identified with its complex contrast spectrum.
The independent physical bridge remains open. A synchronization threshold
or KZ interpretation would be unsupported for this particular family.

#### Corrections that govern later cards

**Josephson:** periodicity and exchange antisymmetry allow more than one
harmonic; they do not single out sine. The [cited junction review](https://journals.aps.org/rmp/abstract/10.1103/RevModPhys.76.411)
specifically discusses departures from sinusoidal current–phase behavior;
a [primary calculation](https://arxiv.org/abs/cond-mat/0504682) retains first and
second harmonics. A physical card must address voltage–phase evolution as well
as current–phase behavior and independent electrical units. Even the measured
[Josephson voltage/frequency relation](https://www.ptb.de/cms/en/ptb/fachabteilungen/abt2/abt2-josephson.html)
is additional physics, not implied by a graph sine term. Josephson is a
separate comparison, not a prerequisite for Kibble–Zurek.

**Correlation and relaxation:** current `xi_C` is an uncentered static
coherence-product fit with a separately tagged spectral fallback. Neither
branch is automatically a connected physical correlation length. Keep that
diagnostic's definition unchanged; a critical observable needs its own admitted
observation map. Likewise configured `C` is not automatically an order parameter.
Even common-capacity diffusion has modal relaxation times
`tau_k=1/(nu_f*lambda_k)` for positive modes, not simply `1/nu_f`.
The relevant full generator/Jacobian and observation determine relaxation in
other models. A finite plot or fitted power law does not establish universality;
the [critical-phenomena reference](https://journals.aps.org/rmp/abstract/10.1103/RevModPhys.71.S358)
provides physical context, not a TNFR bridge.

**Coupled form-phase relaxation and underdamping:** The
[relational spectral owner](nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#5-a-prospective-spectral-discriminator)
already derives the consensus tangent of the opt-in two-channel law. For common
positive capacity its mode block is
`nu_f*lambda_k*[[-e,-w/pi],[w/(beta*pi),0]]`; P2 has `lambda_k=2`.
For `e>0`, its nonzero-mode poles are negative real, repeated, or a damped
complex pair according to the sign of `e^2-4*w^2/(beta*pi^2)`. At `e=0` the
nonzero poles are purely imaginary, not damped. These statements concern the
local derivative of the conditional phase law, not the full operator runtime.

The [coefficient audit](nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-synergy-audit)
connects this classification to units, capacity composition and
`chi=beta*(e/w)^2`. The numeric consensus boundary `4/pi^2` uses the chosen
phase-source normalization; it is not a universal physical constant. A uniform
cycle twist instead has boundary `chi*cos(kappa)=4/pi^2`. General phase
geometries require their actual metric and Hessian. The same default
coefficients give real poles at consensus and complex poles on winding-one C5.

Pole class is not a monotonicity test on a measured signal. Even the overdamped
P2 tangent can overshoot, and mixtures of pure-diffusion modes can be
nonmonotone at one node. A reversible scalar-diffusion model does have only
real poles, but a physical comparison needs the actual observation and an
equally informed alternative. Damped modes alone neither select TNFR nor
establish a physical phase transition.

**Realizability and calibration (P1-P3).** No independent physical bridge for
this candidate is admitted here. Similarity to a two-dimensional oscillator
does not establish the same nonlinear law, spatial structure or instrument
dictionary; not every amplitude-phase system has this spectrum. Conversely,
no absence theorem for physical realizations or quantitative tests has been
proved. The atlas permits either exact reduction or a controlled approximation
with a declared error budget.

The auxiliary [digital-PLL admission](research/DPLL_PHYSICAL_ADMISSION.md#dpll-physical-admission)
examines one published terrestrial realization with explicit filtering and
delay. It is not admitted to the fixed sine inference: the current-state
history obstruction has a stated preparation/mapping scope, and a different
observation or controlled reduction still needs its own error evidence.
This comparison neither excludes all oscillator realizations nor makes a
direct circuit realization a prerequisite for generative pattern research.

The [same-mode pole identity](nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-memory-identification)
can identify chi when both rates are observable and excited; a single decay or
unresolved modal mixture need not suffice. The
[coefficient-identification analysis](nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-audit-selection-covariance-and-identifiable-response)
permits fitting identifiable combinations on separate data. Freeze that model,
observation, clock and uncertainties before evaluating reserved responses.
Estimating a coefficient is neither deriving its universal value nor evidence
against the possibility of later quantitative testing. The missing bridge
remains an admission obligation, not a declaration that the paradigm is exhausted.

**Discrete winding:** on a declared cycle, the wrapped edge sum divided by
`2*pi` is invariant along continuous trajectories that avoid antipodal edges.
A branch crossing can change it with fixed support and well-defined node
phases. The [existing C8 counterexample](COUPLING_WINDING_PERSISTENCE.md#6-canonical-loss-branch-crossings-and-observation-limits)
already demonstrates this. Physical vortex charge needs an admitted spatial
order parameter and interpolation; net winding is not a count of all defects.
Retained winding, autonomous defect formation and NFR identity are separate.

**Turing:** in pure EPI diffusion `xdot=-diag(nu(x))*L_rw*x`, positive smooth
state-dependent mobility on fixed reciprocal nonnegative support does not
destabilize uniform form. At `x=a*1`, its derivative multiplies `L_rw*x=0`,
so the Jacobian is `-diag(nu(a*1))*L_rw`. Reuse the diffusion obstruction.
The existing multichannel `nu=g(x)` model additionally places capacity in
pressure and can have a destabilizing combined slope; it is a different
constitutive class, already classified in [capacity closure](CAPACITY_LOCALIZATION_BALANCE.md#8-a-local-form-capacity-relation-dissipation-and-restoration-criteria).
A Turing claim requires a stable local homogeneous system and a nonuniform
mode destabilized by transport, not merely contrast growth or threshold
crossing. [Turing's original model](https://fab.cba.mit.edu/classes/862.22/notes/computation/Turing-1952.pdf)
supplies coupled reaction and diffusion laws. Any new TNFR closure must justify
its counterpart before searching for patterns.

**Kibble–Zurek:** first establish the model's transition, order-parameter
manifold, spatial correlation and relaxation laws. Under the conventional
algebraic scaling assumptions and a linear quench, the freeze-out argument
gives `xi_hat proportional to tau_Q^(nu_crit/(1+z*nu_crit))`; defect density
additionally depends on codimension and the measurement/coarsening protocol.
Here `nu_crit` is a critical exponent, not capacity `nu_f`. These are conditional
reference relations from the [KZ review](https://arxiv.org/abs/1310.1600), not
TNFR predictions. Size, noise/preparation, sampling time and defect definition
must be frozen; a different transition class need not obey this power law.
The [2023 Ising-domain experiment](https://www.nature.com/articles/s41567-023-02112-5)
studies binary structural domains, not automatically circular-phase vortices.
Its public raw-data suitability remains unassessed. The cited
[2026 holographic disk study](https://www.nature.com/articles/s41467-026-69940-w)
is a numerical gravitational-dual model, not laboratory observations; it is
excluded from this project's experimental shortlist.

**Scale and stronger interpretations:** an RG card needs a coarse map,
space/time/field rescaling, controlled closure and a demonstrated effective-law
flow or fixed point. Existing memory and quotient results supply tools, not
that conclusion. Soliton, BEC and superfluid cards likewise need their defining
state and dynamical observables; the [BEC reference](https://journals.aps.org/rmp/abstract/10.1103/RevModPhys.71.463)
does not make a classical phase reader a quantum condensate. Retain these as
deferred entries under the same evidence contract.

<a id="fundamental-phenomena-synergies"></a>
## Fundamental phenomena: shared emergence requirements

The [guiding hypothesis](EMERGENT_ONTOLOGY.md#matter-emergence-hypothesis)
includes electromagnetic, weak, strong and gravitational phenomena, together
with quantum matter, spectra, transformations and measurement statistics.
Its intended explanatory target is mutually compatible regimes of one
justified complete dynamics. Electromagnetism remains a highlighted route,
not the only destination. No fundamental interaction has been physically
identified with the present TNFR constructions.

Observed distributions, rates and uncertainties must be distinguished from
the theoretical structures used to explain them. The Standard Model's
electroweak SU(2) x U(1) and color SU(3) sectors are reference descriptions
with specific matter representations and couplings; they are not consequences
of naming a TNFR diagnostic. A proposed common origin must recover the claimed
effective structure or an empirically equivalent account over a declared
domain. These structures need not occur literally at the finest TNFR scale.
See the [electroweak reference](https://pdg.lbl.gov/2025/reviews/rpp2025-rev-standard-model.pdf)
and [QCD reference](https://pdg.lbl.gov/2025/reviews/rpp2025-rev-qcd.pdf).

### Representative experimental discriminators

These examples organize obligations; they are not an exhaustive inventory,
reserved validation data or newly admitted experiments. Additional phenomena,
precision limits and null results enter through the same observation and
comparison contract. A successful account must respect other relevant
constraints, not only the feature used to construct it.

| Phenomenon | Observed discriminator and primary source | Required bridge / insufficient shortcut |
| --- | --- | --- |
| Electromagnetic and atomic response | The existing [charge, spin and magnetic-response discussion](#charge-and-magnetic-response-boundary) includes the single-electron moment; [NIST spectral data](https://physics.nist.gov/PhysRefData/ASD/Html/lineshelp.html) distinguish observed and energy-level-derived wavelengths | Consistent charge, spin, sources, transitions, units and detector model. A fitted frequency or supplied circuit equation does not derive the whole sector. |
| Weak parity asymmetry | [Wu et al. (1957)](https://journals.aps.org/pr/pdf/10.1103/PhysRev.105.1413) measured the beta-electron angular asymmetry relative to polarized cobalt-60 nuclear spin | Define polarization, momentum, spatial reflection and outcome distributions. A geometric handedness diagnostic or winding sign is not the measured weak asymmetry. |
| Weak charged and neutral channels | [Hasert et al. (1973)](https://doi.org/10.1016/0370-2693(73)90499-1) compared neutrino-induced hadronic events without observed charged leptons against charged-current events, with background controls | Identify incident/final states, charge exchange and rates with selection/background models. Neither a neutral nodal sum nor generic decay establishes these channels. |
| Strong-interaction scattering | [PLUTO (1979)](https://www-library.desy.de/preparch/desy/postpr/1979/desy79-057.pdf) used event shapes and three-jet configurations in electron-positron collisions to discriminate descriptions with gluon radiation | Derive the claimed scattering states, energy-momentum and detected hadron distributions. Three graph clusters, generic binding or one successful jet observable would not establish QCD, confinement and scale dependence together. |
| Flavor transformation | [Daya Bay (2012)](https://arxiv.org/abs/1203.1669) measured reactor electron-antineutrino disappearance using near/far detector comparisons | Relate preparation, propagation distance/energy and detection probability. Ordinary coupled-oscillator beats are not an identified neutrino flavor measurement. |
| Quantum correlations and detection | The existing [quantum-obligation owner](#quantum-emergence-obligations) includes Bell correlations and detector statistics | Retain settings, causal premises and joint outcome probabilities. Shared memory, synchronization and an interference image do not supply those statistics. |
| Terrestrial gravitational response | [Schlamminger et al. (2008)](https://arxiv.org/abs/0712.0607) tested composition-dependent differential acceleration; [Lee et al. (2020)](https://link.aps.org/accepted/10.1103/PhysRevLett.124.101101) tested separation-dependent torsion-balance torques | Admit inertial/gravitational response, sources, geometry, length, time and nuisance forces. Attraction alone establishes neither equivalence nor relativistic gravity; a finite-distance test is not an all-scale result. |

The strong interaction between quarks and gluons must be distinguished from
effective residual forces between nucleons. A proposed nuclear binding model
is a narrower claim than a common origin of QCD and nuclei; the
[nuclear effective-theory framework](https://arxiv.org/abs/0811.1338) makes the
separate resolution and matching obligations explicit. Similarly, a weak
transformation analogy does not recover the coupled electromagnetic,
charged-current and neutral-current electroweak structure.

### Shared prerequisites and useful connections

The following are reasons to prioritize a question, not parallel task queues.
Reuse methods only after matching complete laws and source assumptions.

| Shared prerequisite | Reuse in TNFR and connection across phenomena |
| --- | --- |
| Organized state and predictive composition | Identity, sufficient constituent/boundary information, controlled memory and source-associated forecasts can serve several interactions. The [regional-contact result](nodal/ORGANIZED_REGIONAL_TRANSPORT.md) shows exactly what mean/magnitude observations can lose; it does not supply general object closure. |
| Effective symmetries, constraints and propagation | Derive transformations, representations, physical degrees, dispersion and source coupling on a justified collective sector. Scalar continuity, phase covariance or circulation does not alone establish Abelian or non-Abelian gauge dynamics. |
| Quantum matter and chirality | Spin, statistics, composition of states, transformations and detector probabilities must be mutually consistent where claimed. Geometric chirality and a complex phasor remain distinct from chiral weak couplings and quantum states. |
| Compatible regimes across scales | One underlying law may have different effective couplings and modes at different scales. Their variation needs justified matching or flow; independent retuning for each phenomenon does not establish a common mechanism. |
| Energy, inertia and source coupling | Reuse storage/loss, boundary work and source accounting while admitting physical momentum, mass and units separately. Conserved EPI and positive structural storage are not automatically mass or stress-energy. |
| Joint empirical discrimination | A common preparation/clock/unit/parameter contract should predict correlated observables. Keep calibration separate from reserved tests, compare equally informed alternatives, and retain failures and null constraints. |

Potential connections include electromagnetic response of strongly bound
composites, weak transitions between nuclear states, and the gravitational
response of composite internal energy. These are questions about compatibility
of a common account, not mechanisms already produced by TNFR. Known
experimental results constrain that account; no universal unification or
unique microscopic law follows from their placement in this table.

### Consequence for the current research gate

The [relative-inventory study](nodal/SINE_PAIR_INTERACTION.md#relative-inventory-and-a-physical-property-boundary)
identifies a conserved total and the boundary current transporting a regional
excess under a specified law. Identifying a physical charge requires an
independent measurement bridge. The [active foundation question](RESEARCH_PROGRAM.md#research-current-question)
asks whether an operator action can produce reciprocal influence in the
prepared organization.

The [electromagnetic audit](#electromagnetic-emergence-audit) retains its
detailed requirements; the present matrix connects them to the broader
objective. Further work should favor a prerequisite that several justified
correspondences consume or a discriminator that excludes a misleading mapping,
without discarding a phenomenon merely because current tools cannot model it.
This orientation does not activate another source, operator, simulation or
empirical campaign. Future comparisons retain the terrestrial, accessible
P1-P5 admission; published collider or large-detector results can be reference
constraints without becoming proposed new facilities or data campaigns.

<a id="electromagnetic-emergence-audit"></a>
## Electromagnetic emergence: structural prerequisites and manuscript audit

**Assessment.** Electromagnetic emergence is a substantive research target of
the [matter-emergence hypothesis](EMERGENT_ONTOLOGY.md#matter-emergence-hypothesis).
The current engine establishes conditional transport, organized interactions
and source-dependent prediction. It does not yet derive a Maxwell field
sector, quantum electromagnetic excitations or their identification with
physical light and charged matter. These are three different achievements.
The useful next question concerns the actual collective degrees of freedom
and their dynamics, before a new physical fit or another precision campaign.

This review combines current source/proof inspection, primary literature and
the obsolete manuscript requested by the author. Its preserved source and
review record is `artifacts/electromagnetic-emergence-audit-20261026/`.
No new trajectory, operator, parameter scan, physical measurement or runtime
law was evaluated or installed. Existing tests are prior evidence. The
[research program](RESEARCH_PROGRAM.md#research-current-question) alone
selects the next investigation; the requirements below are not parallel tasks.

### What can be recovered from the old manuscript

The [archived May 2025 manual](https://github.com/fermga/TNFR-Python-Engine/blob/6e1ffb8ffbadb667b11230c6af9f670d5f9d48b7/theory/TNFR.pdf)
and the local `bibliografia/TNFR.pdf` contain the same 378-page
*El pulso que nos atraviesa / Manual operativo TNFR*. Its SHA256 is
`5ba0f4a2da2d01e550e7004c3c09c6927e6620826052df84cd28babbcbd34fc3`.
Page numbers below match the PDF page order. The preserved audit records the
version selection, extraction and rendered pages. The [conceptual comparison](CONCEPTUAL_CORE.md#manuscript-to-engine)
traces the historical hypotheses to their current mathematical scope.

| Manuscript passage | Useful research clue | Required correction or missing derivation |
| --- | --- | --- |
| pp. 73-74: Maxwell interpreted through a nodal network and oscillatory coupling | Investigate whether interactions support a collective field regime | No electric/magnetic state map, complete field law, local constraint, units or controlled limit is derived there. The displayed Gauss-like equation alone does not provide them. |
| p. 98: Resonance and propagation without loss of a pattern | Distinguish phase coordination, transport of organization and propagation of a disturbance | Synchronizing phases does not establish a finite propagation speed, transverse field or conserved radiative energy. The implemented Resonance action has its own reset/work contract. |
| pp. 239-241: structural potential, kinetic action and second-order dynamics | Examine a justified reversible or weakly dissipative collective sector | The action-to-equation step needs corrected signs, the actual functional dependencies, spatial/boundary data and a bridge to the first-order nodal row. |
| pp. 247-248: weighted paths, phase sums and a squared-amplitude expression | Formulate a future propagation-and-detection question | Weights, phase assignment, measure and probability rule are introduced; their derivation from TNFR is absent. Dependence of a partition function alone is not quantum entanglement. |
| p. 71: quantum evolution compared with the nodal equation | Ask whether a justified complex effective amplitude can emerge | Declaring a Hamiltonian pressure does not derive the quantum generator, its complex factor, normalization or detector probabilities. Current signed real EPI admission remains unchanged. |

One mathematical correction is explicit. For the displayed action, write
its spatially integrated potential terms as functionals of \(x=\mathrm{EPI}\):

\[
 S[x]=\int dt\left[\tfrac12\|\dot x\|^2-\mathcal V[x]
                         +\mathcal L_{\Xi}[x]\right].
\]

With the displayed kinetic term, no hidden velocity dependence and boundary
variations that remove the integration-by-parts terms, stationary action gives

\[
 \ddot x=-\frac{\delta\mathcal V}{\delta x}
                 +\frac{\delta\mathcal L_{\Xi}}{\delta x}.
\]

The p. 241 displayed chain-rule equation reverses these two signs.
For held ν and Φ=x, a specified spatial energy
\(\mathcal V=\nu^2\int|\nabla x|^2/2\) gives \(+\nu^2\Delta x\)
on the right with the corresponding boundary convention. The manuscript
instead describes Φ through structural observables, so Φ=x is an additional
specialization, not an inherited identification. Similarly, a term
\(\mathcal L_{\Xi}=\int\epsilon\Xi[x]^2/2\) contributes
\(\epsilon(D\Xi)^*\Xi\), not generally Ξ. If Ξ is treated as a prescribed
independent source it contributes zero to the x variation. Its indicated
state/operator dependence therefore requires an actual derivative; a linear
source coupling would be a different supplied model. Finally, δS=0 establishes
stationarity, not minimization, and a second-order equation requires a second
initial datum or an independently specified pressure evolution compatible
with \(\dot x=\nu_f p\). The current
[variational owner](TNFR_VARIATIONAL_PRINCIPLE.md#1-main-result) retains these
model/diagnostic distinctions.

The p. 247 positive path weight and p. 248 complex amplitude prescription
also need an explicit relationship. In a single-path specialization, the
latter's modulus square produces \(e^{-2S/\hbar_{\rm sym}}\), whereas the former
uses \(e^{-S/\hbar_{\rm sym}}\). They may define different objects, but their
normalization and interpretation cannot be silently identified. Neither
positivity nor the presence of complex phases supplies a Born-rule derivation.
These passages motivate questions; the asserted inclusion of all known
physics as a limiting case remains unproved.

### Existing mechanisms and their actual scope

| Current owner | Established contribution | Electromagnetic obligation still open |
| --- | --- | --- |
| [Restricted diffusion](TNFR_VARIATIONAL_PRINCIPLE.md#35-exact-restricted-dirichlet-balance), `physics/structural_diffusion.py` | Symmetric held conductance and positive capacity give a local weighted continuity equation and exact Dirichlet loss | Identification of that inventory with electric charge and with a Gauss-constrained dynamical flux |
| [Maintained interacting pair](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/nodal/ORGANIZED_COMPOSITE_RELAXATION.md#mixed-pair-identity) | Actual constituent relations, source-conditioned identity, oriented ports and a controlled effective exchange | A spatial field sector, its independent physical degrees and a scalable geometry/clock bridge |
| [Gauge owner](GAUGE_SYMMETRY_AND_UNIFICATION.md#23-cycle-closure-residual), `physics/gauge.py` | Auxiliary rotations and an exact phase-derived connection; analytic identity holonomy | Nontrivial dynamical curvature and a coupling to the actual source law |
| `physics/conservation_gauge_unification.py` | Snapshot decompositions and a constant global oscillator-rotation compatibility check | Local dynamical gauge constraints; its checked flow reports that local gauge was not assessed |
| [Graph-wave and harmonic models](TNFR_VARIATIONAL_PRINCIPLE.md#34-overdamped-graph-diffusion-and-the-missing-bridge) | Useful separately specified wave/oscillator comparators | Derivation of those reversible rows and their retained state from the selected TNFR law |
| [Electrical realization](nodal/ORGANIZED_ELECTRICAL_REALIZATION.md), [feasibility review](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/ORGANIZED_ELECTRICAL_FEASIBILITY.md) | Conditional circuit realization, source-error/readout analysis and explicit apparatus limitations | Emergence of electromagnetism: Josephson/circuit laws are supplied physical references in that study |

The local pure-EPI balance is a genuine starting mechanism. With frozen
symmetric \(W\), positive \(d_i,\nu_i\) and its declared pressure channel,

\[
 J_{ij}=W_{ij}(x_i-x_j),\qquad
 \frac{d_i}{\nu_i}\dot x_i+\sum_jJ_{ij}=0.
\]

This does not automatically apply to changing capacities, support or the
complete multichannel/operator dynamics. Other reciprocal laws may have their
own local balances. The missing electromagnetic inference is the association
between such a conserved inventory, electric flux and matter response; local
continuity need not itself be absent.

The legacy gauge names require particular care. Its reconstructed link is
\(A_{ij}=\arg\Psi_j-\arg\Psi_i\) modulo \(2\pi\). Thus

\[
 \prod_{(i,j)\in C}e^{iA_{ij}}=1
\]

on every admitted closed cycle. On a regular cell description,
\(A=d_0\theta\) likewise gives \(d_1A=d_1d_0\theta=0\).
Wrapped integer winding and numerical closure residuals are different from
independent local magnetic flux. The implemented aligned matter current is
analytically zero, and its Yang-Mills-named routine evaluates snapshot
consistency, not evolution. These are already established contracts, not
new evidence to obtain by repeating their tests. They exclude this direct
mapping as a generic field realization; richer collective maps remain open.

### A restriction of the present dissipative pair

For the unchanged pair, write \(L=L_+\). Its complete rows and storage satisfy

\[
 \dot x=-\frac{Lx+\gamma\nabla U_+(\theta)}9,
 \qquad \dot\theta=\frac{\gamma Lx}9,
 \qquad \dot E_+=-\frac{\|Lx\|^2}9.
\]

On its finite connected zero-total-form leaf, a periodic complete trajectory
would return to the same storage. Integrating the last identity forces
\(Lx=0\) at all times. Connectedness and zero total then give \(x=0\), hence
\(\dot\theta=0\). There is no nonconstant periodic complete trajectory in
this autonomous model. This restricts a direct interpretation as a persistent
lossless field oscillator; it does not exclude transient or dissipative
electromagnetic apparatus, nor another justified collective regime.

At a fixed equilibrium with phase Hessian \(K_*\), eliminating the form
perturbation gives the tangent equation

\[
 \ddot y+\frac{L}{9}\dot y+
               \frac{\gamma^2}{81}LK_*y=0.
\]

For a common eigenvector of L and \(K_*\), with eigenvalues ℓ and κ, its
characteristic polynomial is
\(r^2+(\ell/9)r+\gamma^2\ell\kappa/81\). A complete reduction to such scalar
branches requires a common eigenbasis; commutation is an additional sufficient
premise here, not a property assumed for arbitrary weights.
For the specific aligned winding template of the retained pair, the
[complete local-mode theorem](nodal/ORGANIZED_REGIONAL_TRANSPORT.md#mixed-local-modes)
now treats every admitted unequal held-weight member without that
commutation assumption. A positive Hermitian quadratic-pencil argument
gives two conserved common coordinates and seventy semisimple negative
real poles, split into thirty-five fast and thirty-five slow modes.
This classifies the infinitesimal temporal response at that equilibrium;
it does not imply monotone observed signals, exclude transient transport,
or establish a continuum dispersion. The stationary cycle current has zero
first-order sensitivity there and cannot be used as a generic linear-mode
readout.

The existing independent Q/ψ model gives

\[
 \ddot\psi+2\dot\psi+4\gamma^2\sin\psi=0,
\]

with actual projected forcing \(-2\gamma^2R/9\). At ψ=0 its tangent roots
are \(-1\pm\sqrt{1-4\gamma^2}\), real negative in the admitted small-γ range.
It describes damped phase relaxation, without deriving transverse radiation.

A conditional scaling test is also informative. If a future admitted local
family has commuting long-wavelength branches
\(\ell(k)\sim a|k|^2\), \(\kappa(k)\sim b|k|^2\), \(a,b>0\), with these same
held coefficients, its rates scale as \(|k|^2\). Even the corresponding
undamped frequency scales as \(|k|^2\), rather than the linear \(|k|\) vacuum
Maxwell dispersion. Different collective sectors or stiffness scaling require
their own derivation. The current finite 36-node example supplies no physical
wavevector or continuum family, so this is a diagnostic for a declared future
family, not a computed dispersion or a TNFR-wide impossibility theorem.

### What a classical field sector would have to retain

The target must specify its regime. For a three-dimensional vacuum-like
Maxwell sector, local constraints, electric/magnetic exchange, transverse
propagation, source coupling and energy balance must belong to one effective
law. Electrostatics, a lossy medium and a finite circuit have different
restricted contracts. The conventional force/field relations are summarized
in [Feynman II-1](https://www.feynmanlectures.caltech.edu/II_01.html);
[Stern et al.](https://arxiv.org/abs/0803.2070) provides a primary discrete
field/source formulation. These are reference models, not TNFR premises.

An explicit algebraic audit template makes the distinction concrete. Let

\[
 d_0:C^0\to C^1,\quad d_1:C^1\to C^2,\quad d_2:C^2\to C^3,
 \qquad d_1d_0=0,\quad d_2d_1=0
\]

be incidence maps of a specified oriented complex. Give edges electric
variables \(e\), faces magnetic variables \(b\), and symmetric positive-definite
constitutive matrices \(M_e,M_b\). With one signed incidence convention, closed boundaries
and held matrices, the comparison system is

\[
 M_e\dot e=d_1^TM_b b-j,\qquad \dot b=-d_1e,
 \qquad d_0^TM_e e=\rho,\quad d_2b=0.
\]

Its constraints are preserved if
\(\dot\rho+d_0^Tj=0\): this follows from \(d_0^Td_1^T=0\) and \(d_2d_1=0\).
Its storage obeys

\[
 \frac{d}{dt}\left(\tfrac12 e^TM_e e+\tfrac12 b^TM_b b\right)=-e^Tj.
\]

Boundary ports add their explicit power term. The incidence identities,
constitutive metric, matter current and storage exchange have separate jobs.
Adding these variables and equations would implement a supplied Maxwell
model. To establish emergence, an actual-state map \(H\) from one TNFR law
F must instead satisfy \(DH(z)F(z)=F_{\rm eff}(H(z))\), or a controlled error
or memory relation, on an admitted source sector. The incidence, metric and
spatial interpretation must also be justified. Graph cycles alone neither
select faces nor establish a three-dimensional physical continuum.

The potential formulation is optional: gauge-invariant electric/magnetic
variables can carry the constraint structure directly. Conversely, a local
change of description must not be confused with physically rotating only one
constituent. A derivation must count physical degrees after constraints and
redundancies; in the declared vacuum continuum regime the two transverse
polarizations and their response must be recovered. A single spectral peak
or a scalar wave equation does not settle that count.

### Lessons from explicit emergence constructions

| Primary construction | Mechanism demonstrated in its model | Transferable question for TNFR |
| --- | --- | --- |
| [Hermele, Fisher and Balents (2004)](https://arxiv.org/abs/cond-mat/0305401) | A specified quantum spin model has a constrained low-energy U(1) sector, emergent charges and a linearly dispersing photon mode with a Maxwell description | Can one derive an invariant or controlled collective sector and its constraints from the actual fine law? Exact microscopic gauge symmetry need not be present for effective gauge structure to emerge. |
| [Levin and Wen (2005)](https://arxiv.org/abs/cond-mat/0404617) | Quantum string-net Hamiltonians organize topological phases; the higher-dimensional construction admits gauge and fermionic excitations | Collective organization can change excitation properties, but its quantum state space and Hamiltonian are substantive premises. Two-dimensional exactly soluble topological models are not automatically three-dimensional Maxwell radiation. |
| [Benton, Sikora and Shannon (2012)](https://arxiv.org/abs/1204.1325) | A quantum-spin-ice field theory predicts dynamical neutron-scattering structure factors and is compared with quantum Monte Carlo | A response tensor with polarization, frequency and preparation is a stronger discriminator than a visual pattern. The reported comparison is with simulation, not direct validation of TNFR or a vacuum photon experiment. |

These examples support the feasibility of *some* emergent gauge mechanisms.
They do not establish the TNFR mechanism or that their emergent fields are the
fundamental electromagnetic field. A material's effective propagation speed
and charge units need not equal vacuum c or elementary electric charge.
For TNFR, absence of a microscopic vector potential is therefore not a
universal no-go; the constructive burden is a derived effective sector with
the required dynamics and independently identified observations.

### Organized matter, double slits and the next discriminating prerequisite

The same-law family hypothesis becomes useful here: candidate matter-like
organizations should have reproducible response and transformation classes
under one complete dynamics. Their coupling to a candidate field should
account consistently for source conservation, work and force/transport
response. It must distinguish properties inherited from a prepared node or
contact from properties derived from the organization. A discrete catalogue,
electric-charge spectrum, particle identity or periodic table is not assumed.

The double slit is a related but distinct benchmark. The single-electron
build-up and one/two-aperture distributions in
[Bach et al. (2013)](https://arxiv.org/abs/1210.6243) are known experimental
constraints. The measurement model of
[Kincaid et al. (2016)](https://www.nist.gov/publications/measurement-induced-decoherence-and-information-double-slit-interference)
separately relates path-information acquisition to interference loss.
A TNFR comparison would require propagation, aperture interaction, localized
detection and normalized probabilities under one model, with independently
admitted readout. Classical electromagnetic interference, a photon
description and quantum matter-wave detection are distinct claims. The
[quantum obligations](#quantum-emergence-obligations) retain the additional
probability and correlation requirements.

The first useful new discrimination is **whether the actual interaction's
contact phases factor through one phase per region, or require additional
profile information for the declared response**. Begin with existing complete-law and constituent/interface
owners. Specify the state map, domain, path-composition rule and the response
it predicts before selecting another support or acquisition.

One concrete candidate uses the four nine-cycle regions already present in
the pair, with no third object. In a regional decomposition
\(\theta_i=\varphi_a+\eta_i\), consider the interaction coefficient

\[
 C_{ab}(\eta)=\sum_{i\in a,\ j\in b}
                   \sigma_{ij}e^{i(\eta_j-\eta_i)}.
\]

Here \(\sigma_{ij}\) must be the actual sine-potential coefficient, not the
possibly different form conductance. The corresponding cross-region sine
sum is exactly \(\operatorname{Im}[e^{i(\varphi_b-\varphi_a)}C_{ab}]\).
Symmetric coefficients give \(C_{ba}=\overline{C_{ab}}\). Changing only the
regional frame split, \(\varphi_a\mapsto\varphi_a+\chi_a\), gives
\(C_{ab}\mapsto e^{i(\chi_a-\chi_b)}C_{ab}\). This is a redundancy of the
description, not a new physical local symmetry. A prospective unit-link
product around \(D_A\to D_B\to R_B\to R_A\to D_A\) is meaningful only
where all four coefficients are nonzero. Establishing that domain, its
factorization and the source-supported response significance is the next
study, not a result claimed by this review.

On a connected coarse support, such unit links factor through vertex phases
if and only if every independent cycle product is one: choose vertex phases
along a spanning tree, then test its remaining chords. For this four-region
rectangle there is one independent cycle. A nontrivial product would certify
nonfactorizable coarse contact phases, but may still be completely determined
by hidden profiles or their retained memory. The complete microscopic law
already produces the response; the comparison concerns sufficiency of the
declared coarse data, not outperforming that microscopic law.
Retain coefficient magnitudes and their source uncertainties separately:
unit-link products do not encode coupling strengths.

If a U(1) transport representation is proposed, its reverse-edge rule,
local-frame covariance and nonvanishing domain must first be justified.
The phase of a generic complex frequency-response entry is insufficient:
reciprocal delayed or dissipative systems can acquire such phases without
unitary transport or magnetic curvature. Compare with an equally informed
scalar-gradient model retaining the same source history and memory. Admit
exact factorization, a counterexample showing needed hidden information,
or a controlled nontrivial transport channel as distinct outcomes.

A positive loop result would still need preserved local flux constraints,
transverse dynamical response, compatible storage/source coupling and a
spatial scaling limit before a Maxwell claim. A negative result delimits the
specified map and law. This ordering uses the maintained organizations and
their interfaces without importing a desired field law or repeatedly testing
the already known pure-gauge zero. It gives the next study a falsifiable
mathematical target while keeping physical calibration and quantum detection
as explicit later obligations.

## 2. Classical Adapter and Overdamped Limit

### 2.1 Regime Conditions

A high-coherence structural snapshot requires small aggregate pressure and EPI
rate:

$$
\operatorname{mean}|\Delta\mathrm{NFR}| \ll 1, \qquad
\operatorname{mean}|d\mathrm{EPI}/dt| \ll 1.
$$

Under these measured assumptions the canonical read-out
$C(t)=1/(1+\operatorname{mean}|\Delta\mathrm{NFR}|+
\operatorname{mean}|d\mathrm{EPI}/dt|)$ is close to one. Phase spread and a
constant capacity may be assumptions of a selected mechanical comparison, but
neither quantity enters the constitutive kernel directly. A small phase
gradient alone does not establish high $C(t)$.

### 2.2 Observable Mapping

| Model quantity | TNFR comparison | Scope |
|----------------|-----------------|-------|
| Position $q$ | Selected spatial component of EPI | Adapter convention |
| Velocity $\dot q$ | Selected flow component | Adapter convention |
| Mobility | $\nu_f$ | Exact coefficient in the first-order nodal law |
| Inertial mass $m$ | Explicit adapter parameter | No identity $m=1/\nu_f$ follows from TNFR |
| Force slot $F$ | Optional $\Delta\mathrm{NFR}$ bridge | Must be declared and dimensionally specified |
| Potential comparison | $\Phi_s$ | Structural source aggregation, not mechanical potential energy |
| Action comparison | Optional phase accumulation | Mapper does not construct this bridge |

### 2.3 First-order law and second-order adapter

Reading an EPI coordinate as $q$ and pressure as $F$ gives the exact algebraic
form

$$
\dot q = \nu_f F,
$$

so $\nu_f$ is a mobility. Newtonian motion instead requires an additional state
and a separately chosen law,

$$
\dot q=v,\qquad \dot v=F/m.
$$

The classical examples implement this second-order adapter. Their inertial mass
is an adapter parameter; substituting $\nu_f=1/m$ is an optional dimensional
identification, not a consequence of the nodal equation. A damped graph wave has
a restricted pure-EPI diffusion limit under its own stated hypotheses. Neither
construction derives the full inertial regime from the isotropic auxiliary
substrate.

### 2.4 Force Interpretation

| Adapter mechanism | Directly available telemetry | Optional TNFR comparison |
|-------------------|------------------------------|--------------------------|
| Externally supplied pair force | $q$, $p$, force/acceleration and classical energy | $\Delta\mathrm{NFR}$ and $\Phi_s$ only after an explicit scalar pressure bridge |
| Configured damping | Adapter state and dissipation rate | $C(t)$ only after pressure and EPI-rate channels are materialized |
| Configured restoring force | Adapter state and force | Phase-gradient and curvature only from a separately constructed graph state |

These rows specify possible comparisons. The mapper and N-body solver do not
materialize canonical pressure, $C(t)$ or the tetrad, and the tetrad does not
generate the adapter's force law.

### 2.5 Integration Scheme

The Verlet/Yoshida integrators in `src/tnfr/dynamics/symplectic.py` preserve the
symplectic structure of the declared Hamiltonian map up to numerical error. This
property does not certify all TNFR structural invariants or any arbitrary
operator schedule.

Workflow:

1. Select and record the adapter, force law, units and integrator order.
2. Export $q$, $p$, force/acceleration and adapter energy with numerical
   tolerances.
3. If a graph comparison is required, declare how adapter state maps to scalar
   EPI and $\Delta\mathrm{NFR}$, materialize $d\mathrm{EPI}/dt$, and record its
   provenance before computing $C(t)$ or the tetrad.
4. Compare the adapter trajectory against its stated reference.

### 2.6 Validation

The focused tests check one-period harmonic and circular-orbit closure under
explicitly supplied force evaluators. The Kepler demonstration
(`examples/02_physics_regimes/12_classical_mechanics_demo.py`) plots a selected
inverse-square central-force trajectory. These finite checks validate the
declared force/integration paths at their tolerances; they do not derive gravity
from the nodal equation.

## 3. Zero-pressure and Kinematic Comparisons

### 3.1 Canonical zero-pressure statement

$$
\Delta\mathrm{NFR}=0 \quad\Rightarrow\quad
\partial\mathrm{EPI}/\partial t=0.
$$

This gives zero instantaneous unforced EPI rate. A fixed EPI trajectory needs
pressure to remain zero; changing phase, capacity or support can generate later
pressure. Constant
translation does not follow unless a separate kinematic adapter stores velocity
and advances an external position coordinate.

A reproducible zero-pressure experiment should record the pressure and EPI-rate
residuals, fixed/moving coordinate convention, operator schedule and structural
telemetry. Excluding named destabilizers is insufficient: any custom pressure
law or initial state can still carry nonzero pressure.

### 3.2 Two-train adapter

`examples/02_physics_regimes/15_train_crossing_demo.py` uses prescribed constant
velocities:

| Parameter | Train A | Train B |
|-----------|---------|---------|
| Initial position | $x=0$ km | $x=600$ km |
| Velocity | $+300$ km/h | $-250$ km/h |

Its analytical crossing is

$$
t_c=\frac{600}{300+250}\approx1.0909\ \mathrm{h},\qquad
x_c=300t_c\approx327.27\ \mathrm{km}.
$$

Numerical agreement checks the kinematic adapter. It does not turn the
zero-pressure fixed EPI chart into a derivation of Newton's first law.

## 4. Finite Spectral and Wave Correspondence

### 4.1 Scope

Finite symmetric graph operators possess a discrete orthonormal eigenbasis.
The choice of graph and operator remains an input. Large wrapped phase gradients can
be useful stress diagnostics, but they do not by themselves select a quantum
model or cause quantization.

### 4.2 Observable Mapping

| Auxiliary-model quantity | TNFR comparison | Boundary |
|--------------------------|-----------------|----------|
| Complex wave field $\psi$ | Separate from $\Psi=K_\phi+iJ_\phi$ | A state map and dynamical bridge would be required |
| Modal energy/frequency | Eigenvalue-derived model value | Not identical to nodal $\nu_f$ |
| Potential $V(x)$ | Declared function compared with $\Phi_s(x)$ | Matching must be specified |
| Mode index $n$ | Eigenmode or winding label | Depends on boundary operator |
| Damping/selection | Explicit dissipative adapter | IL/SHA labels alone do not define measurement collapse |

### 4.3 Retained graph-mode calculation

For fixed reciprocal nonnegative conductance and common positive capacity,
the pure-EPI generator has modes `exp(-nu_f*lambda_k*t)`. The separately
supplied graph wave has frequencies `sqrt(lambda_k)`; this wave equation is
not the first-order nodal law. Reuse
[structural_diffusion.py](../src/tnfr/physics/structural_diffusion.py) and its
[stability scope](TNFR_DIFFUSION_STABILITY_THEOREM.md), rather than imposing an
array of desired levels. Boundary conditions, initial state, clock and damping
remain declared inputs.

On a unit cycle, the sampled phasor `exp(2*pi*i*k*j/n)` is a normalized
Laplacian eigenvector with eigenvalue `1-cos(2*pi*k/n)`. Sampling aliases k
modulo n; the winding reader separately checks the wrap branch and U3 domain.
This exact graph identity does not turn the phasor into the geometric field
`Psi`: at uniform phase the phasor is one while `Psi` is zero. The retained
[ring-mode controls](../tests/research/test_emergent_wave_particle_scope.py)
exercise this distinction without claiming particle creation or quantum duality.

### 4.4 Validation boundary

The retired example 13 adjusted an energy array toward an imposed phase
reticulum using a handwritten noisy update. It did not construct a cavity
operator or derive its spectrum; it is not retained as spectral evidence.

The supplied-target quantum mapper has also been retired: its level generator
ignored the declared length and its two state mappings were not inverses.
There is no replacement physical quantum API. Graph spectra, winding and
auxiliary wave calculations retain their own mathematical contracts; they
do not establish probability amplitudes, detector statistics or physical
energy levels.

## 5. Fourier Width and Interference Correspondence

### 5.1 Fourier-width product

An analytical Fourier-width bound requires specified normalization, integrable
signals and a compatible second-moment definition. A finite sampled window
does not automatically inherit that bound. Every reported product must name
its width estimator, Fourier convention and sampling window; no fixed TNFR
constant has been derived by this comparison.

### 5.2 Two-path interference

A two-path auxiliary wave model can compare detector intensity with wrapped
phase separation. Constructive and destructive bands change phase-order and
phase-gradient diagnostics. They change structural $C(t)$ only when the model
also specifies how phase affects $\Delta\mathrm{NFR}$ or $d\mathrm{EPI}/dt$ and
the recorded channels confirm the resulting change. Phase separation is not a
direct argument of the constitutive $C(t)$ kernel.

### 5.3 Validation boundary

The retired example 14 combined a raw-array Fourier-width calculation with a
separately forced wave-grid model. Its magnitude-weighted, truncated frequency
read-out did not validate a stated analytical uncertainty bound; its wave
intensity was not canonical structural coherence. No quantitative validation
or canonical pressure-to-phase bridge is retained for this proposed comparison.

## 6. Phase and balance boundaries

Phase dispersion, structural coherence and the field energies are distinct
read-outs. None is a physical temperature or thermodynamic entropy without
an independently justified measurement and evolution model. The former
thermal-proxy proposal had no retained validated driver and is not maintained
as a research route.

### 6.1 Pairwise U3 compatibility is not transitive

U3 checks each active pair independently. If A and B are each within
$\Delta\phi_{\max}$ of C, their mutual separation may reach
$2\Delta\phi_{\max}$ and fail the gate. Therefore a synchronized cluster needs
explicit pairwise or edgewise evidence; compatibility through a shared neighbor
is insufficient.

### 6.2 Balance boundary

Conservation of a structural current requires a stated symmetry and model. The
auxiliary symplectic substrate conserves its declared charges under its exact
flow. A general engine operator sequence, Kuramoto experiment or sum of
$J_\phi$ values has no automatic conservation law; its residual must be measured
along the actual trajectory.

### 6.3 Stochastic desynchronization boundary

Random perturbations can increase phase spread in a specified stochastic
schedule, while sufficiently strong coupling can also resynchronize the same
network without invoking IL or THOL. The direction of $C(t)$ depends on the
observed pressure and EPI-rate channels. No universal time arrow follows from
omitting named stabilizers or closure operators.

## 7. Regime Transition Summary

The comparisons can be organized by their declared pressure and phase
conditions. This table is a model index, not a phase diagram derived from TNFR:

| Comparison | $\Delta\mathrm{NFR}$ | $\lvert\nabla\phi\rvert$ | Primary telemetry | Declared model |
|--------|---------------------|----------------|-------------------|-------------------|
| Zero-pressure chart | $=0$ | Measured separately | EPI rate, $C(t)$ | Fixed EPI |
| Classical adapter | External force value; graph bridge optional | Optional low-spread regime | Adapter $q,p,F$; tetrad only through a declared bridge | Explicit $F=ma$ adapter |
| Finite spectral model | Model-dependent | Model-dependent | Eigenpairs and declared wave coordinates | Declared boundary operator |

These regimes organize several implemented TNFR read-outs and declared auxiliary
models. Only reductions with explicit hypotheses, such as fixed-graph EPI
diffusion under its pressure realization, follow from the stated nodal model.
Classical adapters and auxiliary waves supply extra laws. Their presence in
one package does not derive the corresponding physical theories.

---

## 8. Implementation Reference

| Component | Location |
|-----------|----------|
| Classical mechanics mapper | `src/tnfr/physics/classical_mechanics.py` |
| Graph transport and auxiliary waves | `src/tnfr/physics/structural_diffusion.py` |
| Declared-cycle winding | `src/tnfr/physics/winding_certificates.py` |
| Symplectic integrators | `src/tnfr/dynamics/symplectic.py` |
| Structural field computation | `src/tnfr/physics/fields.py` |
| Central-force demonstration | `examples/02_physics_regimes/12_classical_mechanics_demo.py` |
| Two-train kinematics | `examples/02_physics_regimes/15_train_crossing_demo.py` |

---

## Implementation & Examples

### TNFR ↔ Classical Mechanics Dictionary

> Originally `docs/TNFR_CLASSICAL_MAPPING.md`. Consolidated here as the canonical mapping reference.

**Scope**: This is an adapter dictionary. `dynamics/nbody.py` assumes the
Newtonian potential, while `dynamics/nbody_tnfr.py` assumes a different
regularized phase-coupled pair law. Neither model derives Newtonian mechanics
from coherence or from the nodal equation.

| TNFR Quantity | Definition (TNFR) | Classical Analog | Notes |
|---------------|-------------------|------------------|-------|
| **EPI** | Canonical coherent form | Adapter payload for $q$ and $\dot q$ | The payload convention does not redefine EPI generally |
| **νf** | Reorganization rate (Hz_str) | Mobility in the overdamped projection | High νf → faster drift for fixed pressure |
| **ΔNFR** | Scalar structural pressure in the engine | Optional force/acceleration bridge | The Newtonian solver returns acceleration but does not materialize canonical graph pressure |
| **Φ_s** | Inverse-square ΔNFR accumulation | Potential-like readout | U6 monitors drift between declared snapshots; a well analogy adds no bound |
| **\|∇φ\|** | Local desynchronization | Optional stress comparison | No mechanical stress or force identity is implied |
| **K_φ** | Phase torsion read-out | Curvature comparison | Does not generate the adapter force |
| **ξ_C** | Static product-fit length or separate spectral fallback | Correlation-range comparison only on the fit branch | Does not set either N-body pair law; estimator provenance is required |
| **Ψ = K_φ + i·J_φ** | Complex auxiliary geometric field | Phase-space comparison | No Hamilton-Jacobi identity is established |
| **Operator sequences** | Canonical engine transformations | Work/impulse comparison | No equivalence between grammar validity and mechanical admissibility is established |

**Structural Triad ↔ Phase Space comparison**:
- Form (EPI) → configuration coordinate in the overdamped projection
- Frequency (νf) → mobility; inverse inertial mass is only an assignment in a
  separately specified second-order adapter or model
- Phase (φ/θ) → oscillator phase; action-angle status requires the auxiliary
  Hamiltonian construction

**Field Tetrad ↔ Energetics**:
- Φ_s → source-aggregation diagnostic; mean $|\Delta\Phi_s| < \pi/2$ is a
  selected before/after policy, not a potential-energy bound
- |∇φ| → local phase-stress comparison
- K_φ → phase-curvature comparison; no centripetal/Coriolis force follows from it
- ξ_C → fitted correlation-range comparison, with the dimensionless spectral
  fallback reported separately; the N-body force laws do not read it

The [tetrad guide](../docs/STRUCTURAL_FIELDS_TETRAD.md#coherence-length)
owns the fit, fallback, distance and sampling conventions. A comparison table
does not override those observational dependencies or provide a force law.

### Executable Demonstrations

| Example | Concept from this document |
|---------|---------------------------|
| [11_classical_limit_comparison.py](../examples/02_physics_regimes/11_classical_limit_comparison.py) | Finite comparison of Newtonian and declared phase-coupled N-body adapters |
| [12_classical_mechanics_demo.py](../examples/02_physics_regimes/12_classical_mechanics_demo.py) | Declared inverse-square central-force trajectory |
| [15_train_crossing_demo.py](../examples/02_physics_regimes/15_train_crossing_demo.py) | Prescribed constant-velocity kinematic adapter |

### Key Source Modules

- `src/tnfr/physics/classical_mechanics.py` — Explicit classical adapter and diagnostics
- `src/tnfr/physics/structural_diffusion.py` — Declared diffusion generators, spectra and auxiliary waves
- `src/tnfr/physics/winding_certificates.py` — Cycle, branch and winding evidence

---

## 9. References

- [FUNDAMENTAL_THEORY.md](FUNDAMENTAL_THEORY.md) — the structural-field tetrad
- [UNIFIED_GRAMMAR_RULES.md](UNIFIED_GRAMMAR_RULES.md) — U1–U6 contracts and mathematical scope
- [STRUCTURAL_CONSERVATION_THEOREM.md](STRUCTURAL_CONSERVATION_THEOREM.md) — Conservation laws
- [TNFR_VARIATIONAL_PRINCIPLE.md](TNFR_VARIATIONAL_PRINCIPLE.md) — Lagrangian formulation
- [GLOSSARY.md](GLOSSARY.md) — Operational definitions

<a id="native-access-literature-result"></a>
## Native one-bridge consumer: bounded apparatus access review

**Decision, 2026-10-29:** none of the three inspected apparatus routes yet
justifies a realization/measurement bridge to the prepared one-bridge JO/FO
consumer. All three receive **insufficient or not-yet-comparable evidence**.
This is an access assessment, not an empirical test or a platform-wide
impossibility theorem. The [exact admission](nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md#native-feasibility-admission)
authorized this source inquiry only; the four prepared foundations and their
conditional results retain their original scope.

### Source ledger and limits

The closed ledger and source captures are preserved in
`artifacts/native-access-literature-20261029/source-ledger.json`.
Five documents and two locating queries were used, below the six/six ceilings.
The family order was electronic, mechanical, then electrochemical, with one
apparatus per family. The mechanical case is restricted to the reported
3630/3790 Hz pair; other pairs mentioned in its documentation are not cases.
All sources were accessed on 2026-10-29. Each selection and access-based reason
was recorded before detailed assessment. Query excerpts located publications;
they were not used to establish capabilities.

| ID | Primary document and fixed identity | Inspected locations / provenance |
| --- | --- | --- |
| D1 | [Vera-Avila et al., electronic oscillator methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC6961064/), DOI `10.1016/j.dib.2019.105012` | Specifications Table; Sections 2.1-2.3, equations (1)-(3), Table 1 and Figures 5-7. Published article retrieved as Europe PMC XML after the web view failed. |
| D2 | [Author MEMS acquisition description](https://zenodo.org/records/18336535), DOI `10.5281/zenodo.18336535`, v2, 2026-02-18 | Description and Sections 1-3; text only, without the listed archives or scripts. |
| D3 | [Ved et al., MEMS article](https://publikationen.bibliothek.kit.edu/1000191307/176812217), DOI `10.1088/2634-4386/ae45c9`, published 2026-02-25 | Sections 2-3 and 7; Appendices A-C, printed pp.12-13 (PDF pp.13-14), including visual equation/table inspection. Same apparatus as D2. |
| D4 | [Nijholt et al., electrochemical article](https://pmc.ncbi.nlm.nih.gov/articles/PMC9385626/), DOI `10.1038/s41467-022-32282-4`, version of record 2022-08-17 | Experimental Results, Figure 1, equations (1)-(5), Data availability; PMC/Europe PMC representations after publisher redirect failure. Separate supplementary notes were not inspected. |
| D5 | [Author acquisition README](https://github.com/jloespindola/Hypernetwork_data/blob/fe79902503e59f8fba1c635b5e01518d13b904dc/README.md) | Entire short README at the explicitly historical commit `fe79902503e59f8fba1c635b5e01518d13b904dc`, modified 2021-11-18; current HEAD is not asserted. |

Q1 located D3 by its title; Q2 located another public representation of D4
by DOI. Failed representations remain in the ledger; they were not replaced
by different documents. Printed appendices belong to D3, whereas separately
linked supplements, raw signals and reconstruction code were not retrieved.
The acquisition closed once these cases could be classified. No signal
archive, response array, audio or plotting script was read or executed.

### Electronic circuits: explicit coupling, incomplete state access

**Documented facts (D1).** The apparatus uses 28 three-voltage Rossler-like
circuits with configurable diffusive connections. Only the second voltage
is recorded per circuit. A digital potentiometer changes coupling globally
after an initial uncoupled settling interval. The paper supplies circuit
equations and nominal components, and reports multichannel acquisition,
30 kS/s, 16-bit conversion and a third-order 1500 Hz Butterworth filter.
Its repetition labels do not describe independently matched complete resets.

| Required access | Assessment against the fixed native consumer |
| --- | --- |
| Support, state and full law | A circuit network and its supplied local terms are documented. Neither its support nor its three voltage coordinates establishes the native two-C5, one-bridge law. |
| Preparation and observation | One recorded voltage does not certify the two hidden voltages, primitive phase or an independently prepared capacity profile. Filter initialization and matched reset errors remain unestablished. |
| Capacity policy and companion rows | Adjusting edge coupling is not a documented switch between held and diffusing native capacity with unchanged form/phase laws. Fixed circuit capacitors are not native capacity by their name. |
| Reactions, readout and clock | Active electronics and acquisition are reported, but selective-control reaction/resource accounting, channel timing and calibrated total uncertainty required here remain open. Nominal ADC specifications do not supply them. |
| Exact law or controlled reduction | The earlier [voltage-closure result](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/PHASE_AMPLITUDE_MEASUREMENT_PROTOCOL.md#rossler-phase-information-admission) retains its original model scope. No new reduction to JO/FO is derived from it here. |

**Outcome:** insufficient evidence for the complete consumer. The published
voltage record cannot be treated directly as the native initial state.
This does not exclude a different, independently justified circuit realization.

### Mechanical pair: a useful complete model, different intervention

**Documented facts (D3).** The first-mode model retains deflection, velocity,
temperature difference and a filtered signal per resonator. Its actuation
combines self-feedback, cross-feedback and bias; heating depends on squared
actuation voltage. The setup uses piezoresistive sensing and FPGA control.
Appendix C describes simultaneous electrical/laser-deflection calibration.
Section 7 discusses limitations of truncating the mechanical/thermal model.
**Acquisition facts (D2):** the paired records have a stated 125 kHz sampling
rate and channel order; control settings are documented. D3's 125 MHz ADC/DAC
specification concerns converter hardware. These different rates alone imply
neither a contradiction nor a bound on interchannel timing.

| Required access | Assessment against the fixed native consumer |
| --- | --- |
| Support, state and full law | The supplied pair has a four-state-per-resonator model. A measured pair is not the native ten-node support; no uninspected replication or state embedding is assumed. |
| Preparation and observation | Calibration is a real documented strength. It does not establish simultaneous preparation/readout of every mechanical, thermal and filter state, or a native phase/capacity initialization. |
| Capacity policy and companion rows | Feedback enters thermal actuation and changes the coupled response. Frequency tuning does not establish an independently accessible native capacity or the CA selective hold. |
| Reactions, readout and clock | The model includes heating and ambient relaxation. A complete actuator/observer balance and reset, gain, offset and timing uncertainty for JO/FO remain unestablished by this review. |
| Exact law or controlled reduction | The explicit law makes missing premises inspectable. It supplies no exact native correspondence or controlled error bound transferring the prepared consumer; the source's modal approximation retains its own limitations. |

**Outcome:** insufficient or not-yet-comparable evidence. This is the most
explicit state/control description among these three cases, not a positive
admission as a native realization. The source's reported calibration is not
erased by the unresolved bridge.

### Electrochemical ring: accessible signals with retained memory

**Documented facts (D4).** Four nickel electrodes are controlled through a
potentiostat and computer feedback. Individual potentials are rescaled and
offset corrected; nonlinear ring feedback uses stored delayed values.
Resistors/capacitors tune the uncoupled frequencies. The reported experiment
uses a 1.65 s delay; its frequency analysis applies a 45 s Savitzky-Golay
filter and fits phase-interaction coefficients. **D5** identifies time in
seconds, four potentials, four phases and coupled/uncoupled files; it does
not describe matched resets or their uncertainties.

| Required access | Assessment against the fixed native consumer |
| --- | --- |
| Support, state and full law | The physical ring and programmed feedback are explicit, including history. They do not establish the memoryless native support/law or a complete chemical/controller state reduction. |
| Preparation and observation | Potential channels and derived phases are documented. Neither supplies independent primitive-phase preparation, hidden chemical state or a native capacity profile. |
| Capacity policy and companion rows | Frequency tuning and switching coupling are distinct from switching the native capacity row. An uncoupled record is not the held-capacity reference on the same coupled support. |
| Reactions, readout and clock | Applied potentials drive a chemical process; feedback and sensing belong in its causal account. Gain/offset processing is described, but a calibrated JO/FO clock/error budget and selective actuator balance remain open. |
| Exact law or controlled reduction | Delayed feedback and filtered observations retain memory obligations. A reduced or fitted phase description is not independent evidence of the native complete law. |

**Outcome:** insufficient or not-yet-comparable evidence. Removing memory,
assigning the extracted phase to native phase, or calling frequency capacity
would change the question rather than close its access requirements.

### Consequence for the next foundation question

The shared obstruction is an **unestablished intervention and observation
bridge**, not a demonstrated shortage of instrument precision. A configurable
system can change several causal rows at once; a recorded scalar need not
certify the state that controls its future response. These are the audit's
inferences from the source facts and the existing
[CA access requirements](nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md#native-causal-access).
They do not deny other realizations or the existence of undocumented access.

The [FO budget](nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md#native-finite-observation)
`2^-166` remains sufficient in native units, not necessary physical precision.
No laboratory conversion, fit, response calculation or experimental verdict
was attempted. An engineered equation emulator would test implementation
under supplied laws, not independently establish their natural realization.

The single recommended dependency is to resolve the **native information
boundary between independently supplied preparation and a causal EPI record**.
CA supplies a sufficient access record and a concrete terminal-reading
collision, but does not settle whether a finite record can resolve that
particular phase ambiguity between its held/dynamic policies. Restrict this
question to the selective policies in equation (CA2) and the hidden-phase
family in section CA4, equations (CA5)-(CA9), still supplying the actual capacity
profile, support, clock and gains. This targets a precise missing premise
before demanding another apparatus search or optimizing the small FO bound.
It is not a claim of global observability, a new physical coordinate assignment
or authorization of a candidate bridge. The [research program](RESEARCH_PROGRAM.md#research-current-question)
owns the prospective scope and the next step; no new theorem is evaluated here.
