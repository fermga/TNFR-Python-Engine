# Refoundation of the canon: plan and record

This document holds the plan by which the canon of the repository was
refounded and marks each of its steps. Every step closed on 2026-12-10. The owner
decided the refoundation on 2026-12-09, after a study of the foundations:
"si, refunda el canon en todos los aspectos que comentas. haz un estudio y
analisis previo para decidir el plan de ataque, memorizalo y crea un documento
con el con los pasos a seguir y luego ve siguiendolos y marcando su
completitud en el documento".

It selects nothing. The
[research program](RESEARCH_PROGRAM.md#research-current-question) names the
refoundation as the one active task, and this document breaks that task into
steps. Each chapter keeps its own definitions and proofs, and the
[record of the chain](CHAIN_PROGRESS.md) keeps the results on the
obligations E1 to E10. When the last step closes, this plan leaves the tree
and Git history keeps it.

Nothing here is compared with data. A step that proves something says so, a
step that observes says on which runs, and a decision says who took it.

<a id="refoundation-why"></a>
## Why the canon is refounded

The paradigm has three layers, and they do not say the same thing.

| | The founding document | The earlier formalization | The floor rule set |
| --- | --- | --- | --- |
| Structural frequency | Coherent events of a node per unit time (pp. 211 to 213, 218). | The mobility of a relaxation row, under a ceiling set by hand. | Emissions of a unit per unit time. |
| Reorganization (DeltaNFR) | The change of the node between two consecutive states (p. 61). | A weighted mix of differences with neighbor means, with weights that are fractions of `pi`. | The boost of an emission, and the flow between emissions. |
| Phase | The stage of a node in its cycle, which decides whether two nodes couple. | A separate stored variable that a consensus rule draws to the mean of the neighbors and of the whole graph. | The stage of a unit in its own cycle, read from its memory of emissions. |
| Time | A marker of the reorganization of the node itself, not the external clock (pp. 61, 218). | The parameter of a fixed step. | Counts of emissions. |
| Resonance | A match of frequencies within a tolerance, with phase, the condition to couple (pp. 24, 220). | The name of an operator. The form row cannot resonate. | The write of a relation from the stages and the periods of its two units. |
| Inside of a node | A coherence matrix `W`, which the glyphs transform (p. 215). | One number. | The relations between units and the cut of a medium into parts. |
| When an operator occurs | Activation conditions on the state of the node. | A selector that reads maxima of the whole graph, or a supplied word. | A threshold on the pressure of the unit itself, and rules at its emissions. |

The floor rule set was built from requirements, without the founding
document, and it stands closer to that document than the earlier
formalization does. The base error is therefore in the earlier
formalization, and the canon of the repository is still written on it.
These are the points that condition what was built on top:

1. **The nodal equation was formalized as a relaxation.** With symmetric
   conductances and positive capacities the form row answers a push with a
   response that never changes sign in time, so it has no frequency at
   which it answers more. Read as events per unit time times change per
   event, the equation of the founding document balances in its units,
   where the document itself records a mismatch (p. 218).
2. **Phase is a label that a rule synchronizes.** It never advances by
   itself and is derived from no form. The default pressure gives it the
   largest weight, and U3, Coupling and Resonance read it.
3. **The stored pressure has two natures.** It is recomputed from the state
   at every step, and four operators only write it, so their effect lasts
   one step and depends on its length.
4. **The inside of a node is lost, and coherence with it.** The coherence
   read-out is one over one plus the magnitudes of pressure and rate: a
   graph that does not change reads one, organized or not. What adds when
   units are grouped is the total conductance over the capacity
   ([scale and bridge](TNFR_SCALE_GEOMETRY_AND_BRIDGE.md#1-pure-epi-coarse-graining)),
   and the canon keeps the capacity as its primitive.
5. **Operators are applied and do not occur.** A selector with thresholds
   that nothing derives, or a supplied word, decides them.
6. **The grammar filters names.** A rule on names cannot secure a property
   of a dynamics in which one name has effects of different sizes.
7. **The registered constants are chosen fractions of `pi`**, and the
   founding document gives no numerical threshold.
8. **A group is a unit of the law only in special cases**, in the earlier
   formalization and, so far, in the floor rule set as well.

Points 1 to 4 are found in the code and in the text or follow from the
equations. Points 5 and 6 carry a reading, which the
[statement of the foundations](#refoundation-steps) has to argue. The study
that found them is a local working document of the owner and is not part of
the tree.

<a id="refoundation-prestudy"></a>
## The pre-study

The pre-study measured the tree and read the two sources that could change
the order of the work. It decided the plan of attack below.

**What the canon consists of.** Three strata carry it. The normative text:
the instructions for contributors, the overview, the architecture, the
foundation chapters, the operator and grammar owners, the glossary and the
contracts, fourteen files of about 1 MB. The engine owners: the operator
registry and its stages, the grammar, the registered constants, the step of
the general runtime with its selector, its phase rule and its adaptation of
capacity, and the read-outs. The evidence: the four pillar records, which
bind one prepared model of the earlier formalization.

**The engine is knit together.** The source holds 467 modules and 8.6 MB,
and the tree collects 22,335 tests. The import closure of the five modules
of the floor laws reaches 349 of those modules, because the initializer of
a package imports the whole package. The owners of the earlier
formalization have many consumers: the selectors 7 source importers and 42
test files, the Sense Index 14 and 27, the runtime step 3 and 23, the phase
rule 2 and 8, the adaptation of capacity 2 and 7. Nothing of that size
leaves by deleting files that no one imports.

**The law already runs on the engine's owners.** The floor rule set is the
default form row with its form term alone, the shared integration kernel,
the registered stages of Emission, Expansion, Coherence and Silence under
the live grammar, and the registered phase affinity. The refoundation
therefore selects and reads again. It does not replace the kernel, the
registry or the admission of values.

**The second-order branch of the founding document.** Its section on an
advanced formalization (pp. 238 to 241) extends the nodal equation to
`d2 EPI/dt2 = nu_f^2 Lap(Phi) + Xi`. The Laplacian runs over neighbors
weighted by a measure of structural resonance, the neighborhood is
reorganized by mutual coherence, `Phi` is a potential built from the
coherence matrix of the node, and `Xi` is a structured disturbance that
Dissonance and Mutation generate. An action gives the equation once a
potential is chosen. The branch is not closed: the document gives no
relation between `Phi` and the form, so it is not a wave equation for the
form. It is presented as an extension, it keeps the events of the
operators, and it shares with the floor rule set a Laplacian over relations
that resonance writes. It does not change the base. What would tell the two
bases apart is stated: a second-order linear base has eigenfrequencies and
superposition, and a law of relaxation with events has neither. The branch
stays an open alternative that the selection of the program can take up.

**What an exchange conserves.** The exchange of capacity keeps the product
of the two rates of a pair, so a set of units keeps the sum of the
logarithms of its rates under the exchanges inside it. The flow adds
inverse rates when units that move as one are taken as one unit, and the
remesh of the set already adds them. A rule that kept the sum of inverse
rates would make the inverse rate of a set a quantity that only the exchanges
across its boundary change. The receiving side of such a rule is the
present one, so it does not by itself make a part of an uneven cut a unit.
The question has a cheap pilot, which is step R2.

**Constraints.** The modules of the declared readings are kept as they
ran, with 30 recorded digests, and 45 test files with three modules that
they share import the research paths: a module that moves leaves an
adapter at its old path. The program has a budget of 64 KiB and stood at
55 KiB, and each chapter has 256 KiB. The instructions and their mirror stay identical byte for
byte. The work since the last commit, 98 paths, is not committed: a
snapshot of it was taken before the first change of this plan, and commit,
push and release stay on the owner's request.

**The plan of attack.** Four decisions follow.

1. *State before code, code before text.* The statement of the
   foundations comes first, since it fixes the names and the status of
   every term. The canonical package follows, so that the text names final
   owners. The owners of the canon in text are changed last.
2. *Scope again, do not rewrite.* The theorems of the earlier
   formalization hold for their models. Each owner keeps them and says
   which model they belong to. One new chapter states the refounded base.
3. *Build, switch, retire.* The canonical owners are added first, the
   public entry and the instructions point to them next, and the earlier
   formalization leaves by blocks, each after its consumers are checked.
4. *A gate at every step.* A step closes with its own tests and the
   checks of what it touched, and a phase closes with the routine gate.

<a id="refoundation-target"></a>
## The target

| Principle | What the canon says after the refoundation | Owners in text | Owners in the engine |
| --- | --- | --- | --- |
| The event first | The primary fact is a coherent event of a unit. The nodal equation is a balance: structural change is the rate of events times the change of one event, plus what flows between events. The time of a unit is the count of its events. | The statement of the foundations, the form foundation, the instructions | The canonical package of the law and the reader of the balance |
| One state, no free label | A unit holds its form, its inverse rate and the memory of its own events. Phase is the stage of its cycle and frequency the rate of its events: both are read, and the stored attributes are charts that the law writes. | The parameter foundation, the glossary | The readers of stage, rhythm and inertia |
| Structure lives in the relations | An NFR is a medium: units with the relations that resonance writes between them. Coherence is read on those relations. | The ontology, the glossary | The medium of the law and the reader of coherence |
| Local occurrence | An operator names a function that an event carries. It occurs under a condition on the unit and its relations. No selector and no maximum over the graph takes part. | The operator owners, the constitutive premise | The record of occurrences of the law |
| What adds, adds | Under grouping the inverse rates and the relations add, and the law says what each exchange keeps. | The scale chapter, the statement of the foundations | The remesh, the exchange |
| Few numbers | The law names each number without dimension that it reads, with its status: derived, tied or supplied. | The parameter foundation | One owner of the numbers of the law |
| The grammar as a language | The grammar describes the words that the law produces. It is read on them and checked, and it founds no dynamics. | The grammar owner, the instructions | The reader of the words of the law |

What stays as it is: the thirteen operators with their registry, tokens and
atomic stages; the shared kernel and the pressure owner; the admission of
values and the rails of capacity; the tetrad and the read-outs of stored
state, as instruments; the theorems of the earlier formalization, each for
its model; the obligations E1 to E10 and every open point of the record.

<a id="refoundation-steps"></a>
## The steps

A step is done when its last column holds and the checks named in
[how to mark a step](#refoundation-how-to-mark) pass.

| Step | What it does | Done when | Answers to | State |
| --- | --- | --- | --- | --- |
| R0 | Pre-study, snapshot and this plan | The plan is in the tree and in the catalog, the program names the refoundation as its active task and the ledger records the decision. | All | Done, 2026-12-09 |
| R1 | The second-order branch of the founding document | The statement of the foundations says what the branch is, why the base does not change and what would tell the two apart. | Link 1 | Done, 2026-12-09: the base does not change |
| R2 | What an exchange conserves | A pilot sets the present rule beside one that keeps the sum of inverse rates. Its outcome is recorded, and the rule is adopted, kept as a premise or left as a lead with its reason. | E1, E8, E10 | Done, 2026-12-09: not adopted, the exchange stays a premise |
| R3 | The statement of the foundations | A chapter states the state, the events, the nodal balance with its proof, what is derived, what is a premise and what is open, and it maps each term of the earlier formalization. | Link 1, and the place of each of E1 to E10 | Done, 2026-12-09: [pulse foundations](PULSE_FOUNDATIONS.md) |
| R4 | The law in a canonical package | The package `tnfr.pulse` owns the law. The earlier import paths still work. A canonical entry runs the set as it stands, and tests hold it equal to the options of the law and to an exact model. | Link 1 | Done, 2026-12-09 |
| R5 | What is derived, as readers | The stage, the rhythm, the inverse rate and the nodal balance of a run are read by shared readers, each tested against an independent expectation. | E1, E3, E8 | Done, 2026-12-09 |
| R6 | Coherence read on the relations | A definition on the relations of a medium, a look at what it reads on media that rest as one, in parts, alone and without events, a reader, and the contrast with the read-out of the earlier formalization. | E2, E6 | Done, 2026-12-09 |
| R7 | The language of the law | The words of the set as it stands are recorded for every unit, their language is derived from the rules, and each rule of the grammar is marked as derived on that language, as not exercised by it or as not implied. | Link 1, E2 | Done, 2026-12-09: one rule exercised, met by a stage that the law executes for it |
| R8 | The foundation owners | The form foundation, the conceptual core, the parameter foundation and the ontology state the refounded definitions and scope the earlier formalization as a declared model. | Link 1 | Done, 2026-12-09 |
| R9 | The operator and grammar owners | The operator chapters and the grammar chapter state what occurs in the law, what is a function carried by a rule and what the registry keeps, and the constitutive premise is revised. | Link 1 | Done, 2026-12-09 |
| R10 | The glossary | The cards of the refounded terms exist, and the cards of capacity, pressure, phase, coherence, the nodal equation and the NFR say what each is now. | All | Done, 2026-12-09 |
| R11 | Instructions and overviews | The instructions with their mirror, the overview, the architecture, the documentation map, the contracts and the theory-to-execution map describe the refounded canon. | All | Done, 2026-12-09 |
| R12 | Program, record and ledger | The program, the record of the chain, the ledger and the findings say where the work stands at the close. | All | Done, 2026-12-09, for the state reached |
| R13 | The public entry | The SDK and the command line run the law, with one example and its guide. | Link 1 | Done, 2026-12-09 |
| R14 | Every engine owner classified | The architecture marks each package as canonical, instrument, earlier formalization or unconsumed, and the owners of the earlier formalization say so in their own text. | All | Done, 2026-12-09 |
| R15 | Retirement by blocks | Each block of the earlier formalization that nothing canonical consumes leaves with its tests and its recovery record, after its imports, public consumers and evidence bindings are checked. The pillar records wait for the owner's word. | All | Done, 2026-12-10: two blocks of six retired. Four stay, each consumed by a retained owner, by the published interface or by the pillar evidence |
| R16 | Closing verification | The routine gate, the suites outside it, the documentation gate and the strict site pass on the final tree, and this plan is retired. | All | Done, 2026-12-10: run again at the close |
| R17 | The place of `pi`, asked by the owner on 2026-12-09 while the plan ran | The statement of the foundations says what the constants of the law are, where `pi` enters it and the earlier formalization, and what would make it a result. | E10 | Done, 2026-12-09: no constant of the law |

<a id="refoundation-record"></a>
## Record of the steps

### R0. Pre-study, snapshot and plan (2026-12-09)

The pre-study is the [section above](#refoundation-prestudy). A snapshot of
the 98 changed or untracked paths, with their digests, was taken outside
Git before the first change. This plan was registered in the catalog, the
program names the refoundation as its active task, and the ledger records
the decision of its last stage.

### R2. What an exchange conserves (2026-12-09)

The pilot is recorded in the
[survey of rules](FLOOR_RULES.md#floor-rule-survey-conserves): 40 runs
for each rule on the five media of the reading of the numbers, from the
pilot starts 0 and 1, on the exact models, read once. Its runs and its
script are kept outside Git.

- *Derived.* The exchange of the set keeps the sum of the logarithms of
  the rates of a set of units under the exchanges inside it. The rule of
  the pilot, in which a unit that rises hands the inverse rate that it
  sheds to the emitters of its pairs, keeps the sum of the inverse rates.
  Under it, on a medium in which every pair can relate, the inverse rates
  of two units that share every emission approach each other whenever
  other units emit.
- *Seen on the pilot runs.* On complete media that rule rests in 16 runs
  of 16, in parts of equal rates, where the set rests in 12. On the ring,
  the torus and the regular medium at a full conductance of 0.1 it leaves
  all 12 runs moving, with most units alone, where the set settles all
  12. Over the 40 runs it rests in 22 and the set in 34.
- *Decided.* The rule is not adopted, and the exchange stays as it
  stands, a premise of the set. The conjecture of the study is refuted on
  the pilot: what a part of an uneven cut lacks is not a quantity that
  the exchange keeps, since under either rule the units at the edge of a
  part meet the exchange and those inside it do not.
- *Handed on.* The findings hold the lead. Obligation E8 keeps its wall
  at the even cut, and E1 gains a rule under which the rates inside a
  part come out of the law on complete media.

### R1 and R3. The second-order branch and the statement of the foundations (2026-12-09)

The [pulse foundations](PULSE_FOUNDATIONS.md) are the base of the canon.
The chapter is first in the catalog, and the documentation gate holds its
links.

- *Defined.* The unit with its form, its inverse rate and its memory; the
  medium with its pairs and relations; the event; the nodal equation as
  the balance of events and flow; the structural frequency as the rate of
  the events of a unit; the phase as its stage; the NFR as a unit or a
  part with its relations; the grammar as the language of the law.
- *Proved.* The nodal balance (Proposition P1): over any stretch the
  change of a form is the count of the emissions of its unit times the
  boost, minus the integral of its outflow over its inverse rate. Its
  corollaries: a unit that keeps a rhythm emits at the mean rate at which
  form leaves it over the boost, and a unit alone emits at its capacity
  at the adopted sink ratio. The flow row alone answers no frequency more
  than a constant push.
- *Decided.* The row of the earlier formalization stays, as the flow
  between events and with the form term of its pressure alone, and both
  readings of the founding equation keep their names. The inverse rate is
  the name of the state that adds, and "inertia" stays a word of the
  third link of the chain. The constitutive premise is revised: the
  events of the law and the rules at its instants are the mechanisms, and
  an operator names the function that an occurrence carries. The canon
  does not take the grammar as a gate, which closes the open point of the
  third stage of the ledger.
- *The second-order branch.* It is read and recorded in the statement
  and in the [readings](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-second-order-branch-of-the-founding-document).
  It is an extension that the founding document does not close in the
  form, and the base does not change.
- *Left open in the chapter.* The read-out of coherence on relations
  (R6) and the language of the set as it stands (R7).

### R4. The law in a canonical package (2026-12-09)

The package [`tnfr.pulse`](../src/tnfr/pulse/__init__.py) owns the law.

- *Moved.* The flow and the emission, the rule of resonant relations with
  the memory and the exchange, and the remesh went from `tnfr.research` to
  `tnfr.pulse` as `emission`, `resonance` and `domains`, with their text
  on their status changed and no rule changed. The three earlier names
  stay importable and are those modules themselves, so the 45 test files
  and the modules kept as they ran import them as before. The laws of two
  options that the set does not hold, the relations that Coupling creates
  and the making of a unit, stay in `tnfr.research`.
- *Added.* `tnfr.pulse.law`: the numbers that the set supplies, the
  preparation of a medium and `run_pulse`, which runs the set as it stands
  and nothing else. It works in the chart in which the sink stands at
  zero, the boost is the unit of form and the sink conductance the unit
  of conductance.
- *Proved, and used by the preparation.* The forms of a medium are bounded
  ([Proposition P2](PULSE_FOUNDATIONS.md#pulse-form-bounds)). The engine
  holds form between two configured bounds, which cut a form in that
  chart, so the preparation declares the bounds that the law itself keeps.
  The law has no level of form, and no stage now cuts one.
- *Verified.* The entry follows the exact model of the set, on a pair over
  14 instants and on three units over 30. A unit alone emits at its rate.
  The same medium in another chart gives the same events, rates and
  relations. A run continues from its memory. The 1,478 quick tests of the
  85 files of the line and of the package pass after the move, and the
  type check of the 472 source files.
- *Left as it is.* The registered Silence of the exchange marks its node
  as latent, and the engine warns when the form of a latent node moves.
  The entry does not show that warning. The latent stretch of Silence
  stays the open point that the survey of rules admitted.
- *A limit found.* The law in the engine takes about half a second for
  each event, since every stage is an atomic transaction of the graph.
  Long runs stay in the exact models, which are test modules. A kernel of
  the law that the engine owns is not part of this plan and is named here
  as the next engineering need.

### R6. Coherence read on the relations (2026-12-09)

The [statement](PULSE_FOUNDATIONS.md#pulse-coherence) defines the coherence
of a medium as the share of its full relations that it holds, and
`relational_coherence` reads it on the whole, by unit, inside the parts of
a cut and between them. `parts_of` reads the cut from the record of a run.

- *Proved (Proposition P4).* It lies between zero and one and no symmetry
  of the law moves it. It adds: the coherence between the parts of a cut
  is that of the medium of those parts. In a settled medium at a share of
  one every pair inside a part holds its full conductance, and a pair
  between two parts holds the weight of their lag.
- *Seen on one look of 40 pilot runs on the exact models.* The 13 runs
  that rest as one read one. In the 21 that rest in parts the inside of
  every part reads one and the pairs between parts hold 0.12 of their full
  conductance at the most, so the coherence of the medium is within 0.06
  of the share of its full conductance that lies inside its parts.
- *Verified.* The reader against sums made by hand, against the medium
  that the remesh returns for a cut and on two units that emit as one. The
  registered read-out of the engine on one state in two charts differs,
  and the share does not.
- *Handed on.* The findings hold the look as a lead on E2 and E6: at rest
  the cut of a medium is where its coherence falls from one to almost
  nothing.

### R7. The language of the law (2026-12-09)

`words_of` reads the word of every unit from the record of a run, and
[Proposition P3](PULSE_FOUNDATIONS.md#pulse-language) reads the grammar on
those words.

- *Derived.* The word of a unit of the set as it stands is a sequence of
  three blocks: Emission, Emission with Silence, and Expansion with
  Coherence.
- *Proved, and held on the checks of the engine.* The incremental grammar
  admits every such word. Without the Coherence after each Expansion it
  refuses the third Expansion of a unit, whatever lies between. Its rule
  of initiation refuses a first Expansion exactly at a form of zero, which
  is a fact of the chart and not of the law.
- *Marked.* Of the registered rules, one is exercised on that language,
  U2, and it is met by a stage that the law executes for it and that
  leaves nothing in its state. U1b is a rule on where a reader cuts a
  word. U3 is carried by the weight of the write. U4, U5 and U6 are not
  exercised.
- *Verified.* The word that the reader gives equals the operations that
  the engine kept for every unit of a run, and every word of up to seven
  blocks passes the incremental checks.
- *Open, and named.* The occurrences that the line names as Coherence,
  Dissonance, Mutation and Self-organization cannot be run with the
  proportions and the exchange. Their words on the set as it stands are
  the language on which the grammar would bear.

### R8 and R9. The owners of the foundations, of the operators and of the grammar (2026-12-09)

Seven chapters say what they are under the refounded base, and none was
rewritten.

- The [form foundation](FUNDAMENTAL_THEORY.md#operator-grammar-constitutive-premise)
  holds the constitutive premise as revised, at the anchor that every
  chapter links, with what was established under its earlier reading. It
  says that its nodal row is the flow between events and that its triad
  is that of the stored attributes.
- The conceptual core, the parameter foundation and the ontology open
  with the base: the route of the core is one through the continuous
  models of the earlier formalization, the ledger of the parameter
  foundation classifies the settings of that formalization, and the
  ontology takes the reference law for the choices that its nodal
  identity leaves open. The first link of the chain and the definition of
  the NFR are stated in the terms of the law.
- The operator chapters say which stages the law executes, which
  functions its rules carry and which operators do not occur in it, and
  that their audits were made on supplied words and selectors. The
  grammar chapter says that the grammar is the language of the law, what
  it exercises there, and that it stays an admission contract for supplied
  words.

### R10 and R11. The glossary, the instructions and the overviews (2026-12-09)

- *The glossary.* A claim is canonical when it holds for the reference
  law or for a description shown to be that law, a restriction of it or a
  limit of it. Seven cards are new, in a first group of their own: the
  pulse law, the unit with its medium and its relations, the event and
  the emission, the nodal balance, the structural frequency, the stage
  and the coherence of a medium. The cards of capacity, phase, pressure,
  the nodal equation, the NFR, the read-out `C`, the operators, the
  grammar and the thresholds say what each is in the reference law.
- *The instructions.* `AGENTS.md` and its mirror state the base of the
  canon, the foundations as events with the nodal balance, the reference
  law as the first execution path, and the first priority as the
  occurrence of the operators in that law, in the place of their
  integration as a premise. They say that the grammar is a language and no
  gate, what `C` reads, and that the law has five numbers and no constant
  in `pi`.
- *The overviews.* The introduction leads with the events of the units,
  its table of status holds the reference law where it held a candidate
  set, and its quick start runs the law on two units: the documentation
  gate executes that example and compares its output. The architecture
  describes the medium, the loop of the law and its owners, and says that
  the general runtime is that of the earlier formalization. The contracts
  hold the admission, the mutation scope and the results of the entry and
  of its readers, and the catalog of theory routes to the base first.

### R13. The public entry (2026-12-09)

- *Added.* [`tnfr.pulse.study`](../src/tnfr/pulse/study.py): a declared
  run of the law on a small medium and its report of plain values. The
  command `tnfr pulse` prints that report. The full conductance and the
  share of a step have no default in either, since nothing derives their
  values. An [example](../examples/01_foundations/pulse_two_units.py)
  reads one run of two units line by line, and the guide of the command
  line and the route of the examples lead with the law.
- *Verified.* The report of a study follows the exact model of the set on
  its emissions and its relation. The command prints the report of the
  study that it declares, saves it, and refuses a declaration that lacks a
  supplied number or that the law does not admit. The example prints the
  lines of the quick start of the introduction.

### R14. Every engine owner classified (2026-12-09)

- *Measured.* The modules of the law import 272 of the 472 source modules,
  and a profile of the law, over a run of the set on three units, a
  declared study, a remesh and every reader, found code executing in 73.
  No module of `tnfr.physics`, of `tnfr.sdk` or of `tnfr.engines` executes
  in it, and neither do the selector, the phase rule, the adaptation of
  capacity or the step of the general runtime.
- *Classified.* The [architecture](../ARCHITECTURE.md#canon-classification)
  holds five classes: the reference law, the engine under it, the
  instruments, the earlier formalization and the research options.
- *Said in their own text.* The selector in its two modules, the phase
  rule, the adaptation of capacity, the step of the general runtime, the
  Sense Index in its two modules, the operator studies of the SDK, the
  native relational flow and the pressure owner, for its default mix, each
  say what they are under the refounded canon, as the module of the
  registered constants does.

### R12. Program, record and ledger (2026-12-09)

The program names the refoundation as its current task, with its state,
and keeps the question on the tolerances as the one that waits. Its
objective, its table of capabilities and its section on the operators
speak from the refounded base. The record of the chain holds the
refoundation as step 38, in progress, and five open points that it named:
what an exchange keeps, whether the cut of a medium is where its coherence
falls, the words of the named occurrences on the set as it stands, whether
`pi` is a result, and a kernel of the law that the engine owns. The ledger
records the decision of its last stage and closes the open point of its
third: the canon does not take the grammar as a gate. The main chapter of
the line opens with the set as the reference law.

### R15. Retirement by blocks (2026-12-09 and 2026-12-10)

- *Checked.* Of the 401 source modules that the law does not execute,
  every one has an importer besides the initializer of its package, or a
  reference in the tests, the scripts, the examples or the documents. The
  retirements of 2026-12-04 and 2026-12-05 had already removed what
  nothing consumed. So nothing leaves by that rule, and every further
  retirement is a block with consumers.
- *The blocks, with what each would take.*

  | Block | What consumes it | What its retirement takes |
  | --- | --- | --- |
  | The adaptive services: homeostasis, learning, metabolism, feedback and adaptive sequences, with their SDK system | Names that `tnfr.dynamics` and `tnfr.sdk` serve again, a few tests, and one stage module of the law that imports the feedback | Untangle that import first. The smallest public surface of the six. |
  | `tnfr.engines` and the self-optimizing engine | The fluent and simple SDK, the field owner, seven test files | A change of the published SDK. |
  | The study mechanisms inside `tnfr.operators` and the chapter on native operator dynamics | Their tests in the routine gate and the chapters that cite them | The owner set them to wait for the promotion decision on 2026-12-05. That decision is taken. |
  | The chapters on forced support, cycles, form and phase | Links from retained chapters and their tests outside the routine gate | Recovery records and pointers for the published anchors. |
  | The general operator runtime: its step, the selector, the phase rule, the adaptation of capacity and the Sense Index, with the SDK and the commands `run`, `sequence`, `metrics` and `network` | The published interface of the package, and 42, 23, 27, 8 and 7 test files | A release that breaks that interface, after the SDK leads with the reference law. |
  | The native relational flow, with its chapters and the four pillar records | The pillar evidence, which the retention policy keeps, and 52 test files | The owner's word on the pillars. |

- *Left to the owner.* Each block is a decision with a cost, on a
  published interface or on recorded evidence, and none was retired.
- *The owner's word, 2026-12-10.* After the independent review and the
  publication of the work, as the merge
  `3c0e49ebdad586c0d615599e181f1001606a31f8`, the owner asked for the
  retirement by blocks. The order is that of the table, the smallest
  published surface first. Each block is recorded here when it closes,
  with its [recovery record](research/archive/README.md#earlier-formalization-2026-12-10).
  The retention policy names the pillar evidence among what the tree
  keeps, so the owner is asked about it before the last block.
- *Block 1, the adaptive services, retired on 2026-12-10.* Six modules and
  their five stubs left `src/tnfr/`: the feedback loop, the homeostasis,
  the learning system, the metabolism and the adaptive selector of
  sequences in `dynamics/`, and the facade that joined them in `sdk/`.
  With them left their four classes and the submodule `metabolism` in
  `tnfr.dynamics`, `TNFRAdaptiveSystem` in `tnfr.sdk`, six constants that
  only the feedback loop read, and three test files with 96 tests. One
  stage module of the law read the form threshold of the feedback loop as
  the tolerance of its latency check of Emission: it now reads the same
  value under its own name, `SILENCE_EPI_DRIFT_TOLERANCE`. A test of the
  threshold of Self-organization compared a helper of the retired
  metabolism with the shared resolver, and keeps its other two callers.
  *Checked before:* the importers of the six modules, the lazy map of the
  SDK, the stubs, and the manifests under `docs/assets` and `artifacts`
  that list the facade with a digest, which are inventories of past
  freezes whose bytes the tree no longer held. `tnfr.operators.metabolism`,
  the shared signals of Self-organization, is another module and stays.
  The count of the [constants](PULSE_FOUNDATIONS.md#pulse-constants) is now
  38 of 62 names in `pi`, in 21 values.
  *Verified.* The routine gate, run alone: 15,758 passed and 196 skipped,
  the 96 retired tests fewer. The whole tree collects 22,298 tests.
  `flake8`, the type check of the 469 modules, the documentation gate and
  its 6,186 references pass.
- *Block 2, `tnfr.engines` and the self-optimizing engine, retired on
  2026-12-10.* The block was wider than its row said. With the package
  left the four modules of `dynamics/` that only it imported (the spectral
  graph-dynamics engine, the nodal optimizer, the optimization
  orchestrator and the unified backend), the helpers of `sdk/self_opt.py`,
  two scripts with their test data and their two targets of `make`, and
  thirty-two tuning constants: sixteen source modules and about 7,600
  lines. Five owners that stay were changed. The field owner loses its
  three advisory functions and an alias that nothing read. The telemetry
  emitter loses its optional analysis. The fluent SDK loses four methods.
  The simple SDK keeps `Network.auto_optimize`, which never used the
  engine, and its reports no longer carry the feature `optimization`. The
  canonical integrator keeps its option `use_gpu`: it runs the configured
  backend, falls back to NumPy when that fails and names the one that
  produced the result, which a new test holds on its three cases.
  Sixteen test files left, and four shared ones keep the cases of what
  stays. *Checked before:* the import closure of the block, the consumers
  of each of its names in the tests, the scripts, the examples and the
  documents, and the test paths of the routine gate. The caches of
  `dynamics/` and the phase model stay: other owners import them.
  *Verified.* The routine gate, run alone: 15,361 passed and 196 skipped.
  The suites outside it: 7,972 passed and 141 skipped, the seven retired
  tests of `tests/physics` fewer. The whole tree collects 21,897 tests.
  `flake8`, the type check of the 453 modules, `black` and `isort` on the
  whole tree, the documentation gate and its 6,182 references pass.
- *What the other four blocks hang on, checked on 2026-12-10.* The import
  closure and the links of each block were read before touching it, and
  the table above lists the blocks in an order that cannot be followed.
  Block 3 holds thirteen modules of study mechanisms. The selector of
  block 5, `dynamics/selectors.py`, imports six of them, the Mutation
  gate, its stage kernel, its operator and the network stage import the
  trigger of operator growth, and the pressure crossing imports the
  selection of Dissonance: the block cannot leave before the selector.
  Block 4 holds ten chapters. The parameter foundation cites the four on
  form and phase 64 times and takes derivations from them. Other modules
  of `tnfr.physics` and one of `tnfr.research` import the forced support
  and the realization of a forcing. The chapter on capacity and
  localization cites the one on cycle support. So the order is the
  consumers first, blocks 5 and 6, and then what they consume, blocks 3
  and 4. Block 5 asks that the SDK lead with the reference law and a
  release that breaks the published interface, and block 6 touches the
  pillar evidence. The retirement stopped there for the owner's decision
  on those two.
- *The decision on the other four, 2026-12-10.* Asked about them, the
  owner wrote "procede en todos los casos como consideres mas coherente y
  oportuno", and then approved what follows.
  Block 6, the native relational flow, stays. The retention policy keeps
  the reviewed evidence of the four pillars, their resolutions are
  conditional results that hold for their model, and the canon already
  scopes that flow as a declared model.
  Block 5, the general operator runtime with the SDK and four commands,
  is not retired by this plan. It is the published interface of the
  package, and its retirement is a release that breaks that interface,
  which the instructions leave to the owner's explicit request. Its first
  condition is met: `tnfr.sdk` serves the declared run of the reference
  law first, `PulseStudy` and `run_pulse_study`, a test holds that order,
  and the guide leads with it.
  Blocks 3 and 4 stay while what consumes them stays: the selector and
  the Mutation gate for the study mechanisms, the parameter foundation
  and other modules of `tnfr.physics` for the chapters.
  The [architecture](../ARCHITECTURE.md#earlier-formalization-retained)
  holds what stays of the earlier formalization and what would release
  each part, so that this plan owns no guidance when it leaves the tree.
- *Closed.* R15 does what its row asks: every block whose consumers could
  be untangled left with its tests and its recovery record, and the rest
  is consumed.

### R16. Verification of the state reached (2026-12-10)

Run in one sequence after the last change of the steps above, with nothing
else running.

- The routine gate: 15,850 passed and 196 skipped, where 15,796 passed
  before the refoundation. The 54 new tests are those of the package and
  of the command.
- The whole tree collects: 22,390 tests, and no error.
- The slow tests of the line and of the package: 200 passed.
- The suites outside the routine gate, on mathematics, physics and
  research: 7,979 passed and 141 skipped, as before.
- The strict site builds. The documentation gate passes, with 6,181
  references and the prerequisites at 4 of 4. `flake8` on the source and
  the type check of its 475 modules pass.
- No module kept as it ran changed, the declared prefixes of three
  chapters are kept, the mirror of the instructions is identical, and the
  line endings of every file are those that it had.

The verification is run again when R15 closes and the plan is retired.

### R16 again. Closing verification (2026-12-10)

Run in one sequence on the tree that closes R15, with nothing else
running, from 11:14 to 12:10.

- The routine gate: 15,362 passed and 196 skipped.
- The whole tree collects: 21,898 tests, and no error.
- The slow tests of the tree: 200 passed.
- The suites outside the routine gate, on mathematics, physics and
  research: 7,972 passed and 141 skipped.
- The strict site builds. The documentation gate passes, with 6,186
  references and the prerequisites at 4 of 4. `flake8` on the source, the
  type check of its 453 modules, and `black` and `isort` on the whole tree
  pass.
- The mirror of the instructions is identical.

Against the verification of the state reached, the routine gate holds 488
tests fewer, the tree 492 and the suites outside the gate seven: those of
the two retired blocks, less the tests that the review, the backend of the
integrator and the lead of the SDK added.

The program, the record of the chain, the ledger and the instructions say
that the refoundation is closed in the commit that takes this plan out of
the tree, as its first lines ask.

### Independent review (2026-12-10)

The owner asked for a read that was not anchored on the author's. One
reviewer read the statement of the foundations, the entry, the readers,
the study and the command, and was asked for errors only. Each of its
eight points was reproduced before it was acted on.

- *Defects, fixed.* The statement defined an instant as the emissions of
  one time, and in the law a unit that still stands at its level after its
  rise emits again at that time, in another instant: the definition and
  its glossary card now say so, and a test holds the case. The reader of
  stages returned negative stages for a time before the last emission of a
  unit, and now refuses it. The reader of coherence raised an unreadable
  error for a mapping of full conductances that missed a pair, and now
  asks one value for every pair.
- *Proofs, tightened.* Proposition P2 states its premises and its two
  bounds apart, proves the lower one for every form and says why the
  instants of one time end. The second statement of Proposition P3 said
  "without the Coherence of the third block", which read as the third
  occurrence: it now says what holds, that with no Coherence at all the
  third Expansion of a unit is refused.
- *A test that could not fail, replaced.* The three terms of the reader of
  the balance come from one record, so their sum is an identity. The
  statement and the reader now say so, and a new test carries the forms
  after each event to the next one by an integration of the nodal row that
  owes nothing to the law.
- *Not defects, and said more plainly.* The law has four symmetries, as
  Proposition 64 states them: the scale of the conductances divides the
  rates. A settled medium has one period by its definition, which the
  proof of Proposition P4 now quotes. The count of the names in `pi` is 44
  of the 68 besides `PI` itself.
- *Not read by the reviewer.* The two large modules of the law, which
  moved unchanged and which 867 tests hold, and the test files.
- *After publication.* The workflows of the published commit failed on
  three test files of the line, none of them part of the refoundation.
  One had its imports out of order: the format check had been run on the
  changed source and not on the whole tree. Two compared floats exactly:
  the clocks of two laws that take different routes through the same
  arithmetic, and a time that is zero up to rounding. They hold to the
  last bit on the machine of the gates and differ by parts in ten to the
  sixteen on two of the four interpreters of the workflow. The three are
  corrected, with a tolerance of one part in ten to the twelve, in commit
  `1b4313a70bb326cfb2bbd8f248106f1acfb86e87`, which the owner asked to publish.
- *Verified after the fixes.* The routine gate, run alone: 15,854 passed
  and 196 skipped, four tests more than at R16. The whole tree collects
  22,394 tests. The 59 tests of the package and of the command pass with
  the slow one. `flake8`, the type check of the 475 modules, the
  documentation gate with its 6,181 references, the prerequisites and the
  strict site pass. The slow tests of the line and the suites outside the
  gate were not run again: the fixes touch nothing that they import.

### R17. The place of `pi` (2026-12-09)

The owner asked: "y lo de la constante pi (creo que es la unica constante
del paradigma) tiene sentido dentro del paradigma? antiguamente habia mas
constantes arbitrarias y ya hubo una reduccion solo a pi, pero quiza podrias
estudiar y analizar eso tambien". The answer is in the
[statement of the foundations](PULSE_FOUNDATIONS.md#pulse-constants).

- *Found in the code.* Besides `PI` itself, the earlier formalization
  writes 44 of the 68 registered names of its constants as expressions in
  `pi`, in 22 values,
  and its own module says that such a fraction is a selected policy. The
  exact models of the set hold the quarter turn as 0.25 and read `pi` in
  one number, the registered rise. The modules of the law use `pi` to
  write a stage as a stored phase in radians and to read the registered
  bound of U3 as a quarter of a turn.
- *Argued.* The flow is of first order, so its own constant is `e`, and
  the sink ratio `1 - 1/e` is the one place where a constant of the law is
  fixed. The cycle of a unit has the turn as its unit. `pi` is the measure
  of half a turn in radians, and a constant of a dynamics only where an
  angle enters a sine or a cosine: a base of second order, which the
  founding document also holds and which is not examined. The reduction
  to `pi` gave many values one symbol and left each a choice.
- *Decided for the canon.* `pi` is no constant of the law. The canon reads
  angles in turns, and its readers return stages as shares of a turn. The
  rise keeps its registered value, a supplied number.
- *What would make it a result.* A distance of two dimensions, the same in
  every direction, read on the relations that the law writes (obligation
  E4), or a base of second order.
- *A lead, held as arithmetic by a [test](../tests/pulse/test_pulse_numbers.py).*
  The two tolerances of a rate that the rise sets are equal at a rise of
  1.079605, a number built from `e` alone, and the step of the registered
  rise lies 3.4 parts in ten thousand below the step of that point. No
  derivation, and no result: it goes to the question on the tolerances.

### R5. What is derived, as readers (2026-12-09)

[`tnfr.pulse.readers`](../src/tnfr/pulse/readers.py) reads, from the record
of a run, the nodal balance of every unit, the rate of its events and its
stage, and from a graph the flow in the chart of the engine and what a set
of units adds up to as one.

- *Verified against what the readers do not compute.* In a run of the set
  as it stands on three units, every form jumps at the emissions of its
  unit alone, each time by the boost, and between two events every form
  follows the nodal row, integrated apart from the law. Two equal units that hold a full relation emit as
  one at their rate, return to their form over three periods and emit
  what flows out of them. The capacity times the pressure of the engine
  is the outflow added by hand over the inverse rate. A set of two units
  adds its inverse rates and its sink conductances and drops the relation
  inside it, which is the first statement of Proposition 19 on the state
  of the engine, and its capacity is not the sum of theirs.

<a id="refoundation-limits"></a>
## What the refoundation does not do

- It validates nothing against measurements. The
  [matter-emergence hypothesis](EMERGENT_ONTOLOGY.md#matter-emergence-hypothesis)
  stays unevaluated, and the comparison with data stays the owner's to open.
- It does not declare the floor rule set final. The set becomes the
  reference law of the canon as it stands, with its premises named: the
  exchange of capacity, the numbers that it receives and the cuts on which
  a part is a unit. The open points of the
  [record](CHAIN_PROGRESS.md#chain-board) stay open.
- It withdraws no theorem. A result of the earlier formalization holds for
  its model and says which model that is.
- It releases nothing. The owner asked for its commits and its pushes on
  2026-12-10, and a release waits for his explicit request.

<a id="refoundation-how-to-mark"></a>
## How to mark a step

1. Do the work in the owners that the step names. Add no second owner for
   a definition.
2. Run the tests of the step, then `flake8`, `mypy`, `black` and `isort` on
   the source that changed, then the documentation gate when a document
   changed. Run the routine gate alone at the close of a phase.
3. Change the state of the step in the [table](#refoundation-steps) and add
   an entry to the [record](#refoundation-record): what was done, what was
   proved, observed or decided, and what was verified.
4. A step that changes a rule of the set changes its row in
   [the set as it stands](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-set-as-it-stands),
   and a step that bears on an obligation marks it in the
   [record of the chain](CHAIN_PROGRESS.md).
