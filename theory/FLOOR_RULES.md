# The rules that the floor rule set lacks

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

The last questions of the line each closed at a wall: something that the
set does not produce and that a model has to receive. The owner asked on
2026-12-09 which rules the set could take that it lacks. This chapter is
that survey. It states each wall as a requirement, reads four sources
against it, the founding document, the engine and its chapters, the
propositions of the line and the works at hand, proves what those
propositions say when they are read together, and lists the candidate
rules with what each reads, what it adds and what would decide it. It
adopts no rule, and no rule is a candidate here because of what it would
give. It answers to obligations E4, E6 and E8 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain), with E1, E2,
E5, E7, E9 and E10. Three pilots were run as scratch and are
[reported as such](#floor-rule-survey-pilots): the survey declares no
reading. The [tests](../tests/operators/test_floor_rule_survey.py) check
the statements of the proposition on
[exact models](../tests/operators/_floor_rule_survey.py). One of them
runs a certificate of the engine, and no other engine code runs in
them.

<a id="floor-rule-survey-walls"></a>
## The walls as requirements

Each row names what a rule would have to deliver and what the
propositions of the line already exclude.

| Wall | Obligation | What a rule would have to deliver | What is already excluded |
| --- | --- | --- | --- |
| W1. The medium is supplied | E4 | Which pairs can relate, written so that the steps between two units grow as a root of their number, with a bounded number of pairs for a unit and with cycles. | A write that reads circles within a fixed reach, which bounds the steps whatever the number of units ([Propositions 58](FLOOR_NEARNESS.md#floor-rule-nearness) and [59](FLOOR_PROPORTIONS.md#floor-rule-proportions)). A unit made with one pair, with its maker, which writes trees; a copy of every pair, which closes a medium; an insertion on a pair, which lengthens it in one dimension ([Proposition 61](FLOOR_HISTORY.md#floor-rule-history)). |
| W2. A part of a medium of few pairs is no unit | E6, E8 and E2 | The law by which a part emits whose units inside keep their rates while those at its boundary step. | A part as a unit of the law on a cut that is not even: it loses the cut or misses the period in 39 declared cuts of 40, and 35 such parts of 110 do not emit as one alone ([Proposition 62](FLOOR_PARTS.md#floor-rule-parts)). |
| W3. The numbers do not rest from one level to the next | E8 and E10 | A form of the exchange that is the same at every level, or the fixed points of the map of its numbers. | A value that stays: the steps of a part are the pairs of each of its units with the part that emits, which grow with the parts where every pair can relate and fall with their size on a medium of few pairs (Proposition 62). |
| W4. The exchange is a premise | E1 and E10 | The rule of the exchange and its rise from what a unit already has. | Nothing by proof. The rise is the registered step of Expansion, and which reading a unit follows is not derived ([Proposition 49](FLOOR_RATES.md#floor-rule-rates)). |
| W5. The start decides the cut | E2 | What selects among the organizations that one medium holds, or a measure on them. | One organization from every start: from six starts a medium keeps its rhythm in 115 declared cells of 216, and the start decides into how many parts it is cut. |
| W6. No place lasts and travels | E6 | A place that winds, lasts many periods and still moves, and how two of them act on each other. | Under one rhythm no pair carries a turn that keeps going, and with several a turn stays on a face only while its counts stay together ([Propositions 54](FLOOR_WINDINGS.md#floor-rule-cycles) and [55](FLOOR_CURRENTS.md#floor-rule-currents)). |
| W7. No rule for the frequencies | E9 | The share of the instants at which a push meets each answer, from what a reader of the medium holds. | Nothing by proof. The answers are a function on the circle of the period, read on a grid ([Proposition 57](FLOOR_FREQUENCIES.md#floor-rule-instants)). |
| W8. No largest rate in the steps of a medium | E5 and E7 | A rate at which an influence passes through related units, and an answer to a push that has a delay or a weight. | A bound inside a set of related parts: the flow passes a difference at once, and a part of any size moves at one instant ([Proposition 60](FLOOR_INFLUENCE.md#floor-rule-influence)). |

<a id="floor-rule-survey"></a>
## What the walls share

**Definitions.** The exchange as it stands is the *sum reading*: at an
instant a unit that does not emit rises one step for each of its pairs
that emits, and an emitter lowers one step for each of its pairs that
does not. In the *share reading* each of those steps is divided by the
number of pairs of the unit that takes it, so a unit rises by the rise
to the share of its pairs that emit. Write `g` for the rise, `a = ln g`,
`D_i` for the number of pairs of unit `i` and `N_i(t)` for the count of
its emissions. Rates are written in the unit in which a unit alone has a
rhythm equal to its rate, and the *own time* of a unit advances at its
rate, as in [Proposition 50](FLOOR_TIME.md#floor-rule-time). A unit
*holds no relation* over a stretch when the relation of each of its
pairs is zero there. The *pair-ends* of a set of units are the sum of
the pairs of its units, so a pair inside the set counts twice. A cut is
*even in shares* when the share `p_uB / D_u` of the pairs of a unit `u`
that go to another part `B` is one number for all the units of each
part.

**Proposition 63 (what the walls share).**

1. *One free number.* Take a rule that acts at an instant on a pair of
   which one unit emits, reads of the pair only which of the two emits,
   multiplies each of the two rates by a number that reads no rate, and
   keeps the product of the two. It is the exchange on the pairs, with a
   rise or with its reciprocal, and the unit that is one emission behind
   gains on the other exactly when the rise is above one. So of who
   rises, who lowers and by how much, the rule leaves one number.
2. *No state of the rates.* Under either reading the rates of a medium
   are a function of their start and of the counts of the emissions.
   Under the sum reading, for a unit that holds no relation, the count
   of its emissions plus the own time since the last one advances at
   `r_i(0) g ** sum_j (N_j - N_i)`, summed over its pairs: its pace
   reads the whole counts and nothing else. In a settled medium of
   period `T` such a unit satisfies `r_i T sum_k g ** k f_ik = 1`, with
   `r_i` its rate after its emission and `f_ik` the share of the period
   during which `k` of its pairs have emitted since it did. To the first
   order in `a` that is `sum_j u_ij = -ln(r_i T) / a`, with `u_ij` the
   share of the period during which the other unit `j` of a pair has
   emitted since `i` did, zero when the two emit together. With `z_i`
   the place of the emission of `i` on the circle of the period, in
   turns, the left side is the Laplacian of the medium applied to `z`,
   up to a whole number for each unit. Under the share reading the same
   holds with the step divided by the pairs of the unit.
3. *Capacity and rhythm.* The own time that a unit lives in one period
   of a settled medium is the mean of its rate over the period times the
   period. It is one for every unit that holds no relation, whatever the
   emissions of its pairs. For a unit all of whose pairs lie inside its
   part it is its rate times the period, which is one only for a rate
   equal to the rhythm.
4. *The share reading.* Under the share reading the product of the
   rates, each to the power of the pairs of its unit, is constant, and
   `ln r_i(t) = ln r_i(0) + (a / D_i) sum_j (N_j(t) - N_i(t))`. On a
   connected medium the rates stay bounded exactly when the counts of
   every two units stay within a bounded difference. No unit moves its
   rate by more than one step at an instant, where under the sum reading
   it moves by up to as many as it has pairs. On an even cut in shares
   the units of a part `A` rise alike, at an emission of a part `B` that
   `A` does not share, by the share `P_AB / E_A` of a step, with `P_AB`
   the pairs between the two and `E_A` the pair-ends of `A`, and those
   of `B` lower by `P_AB / E_B`. Pair-ends and counted pairs add from
   the parts to their sets, so the steps of a medium of parts are those
   of the same reading at every level, with the pair-ends of a part,
   those of the pairs inside it included, in the place of the pairs of a
   unit. On a medium in
   which every unit has `D` pairs the share reading is the sum reading
   at the rise `g ** (1 / D)`, and a cut is even in shares exactly when
   it is even. On a medium of `n` units in which every pair can relate
   the share of a step that a part takes is the units of the part that
   emits over `n - 1`.
5. *The circles of a write.* Let a write relate two units at rest
   exactly when they stand within a reach on each of `m` circles, and
   let no unit hold more than `d` relations. Then the units within `k`
   steps of a unit along the relations are at most `(d + 1) (2 k) ** m`,
   and a piece of `n` units holds two units that stand
   `(n / (d + 1)) ** (1 / m) / 2` steps apart or more.

*Proof.* (1) The rule multiplies the rate of the emitter by a number `f`
and that of the other unit by a number `h`, the same at every instant
since they read no rate, and `f h = 1`. The unit that does not emit is
the one that this instant leaves one emission behind, and its rate rises
exactly when `h` is above one. (2) The first sentence is the second
statement of [Proposition 49](FLOOR_RATES.md#floor-rule-rates) and, for
the share reading, the fourth statement below. A unit that holds no
relation is alone in its form row, so it emits when one unit of its own
time has passed since its last emission, and its rate at each instant is
that of the first sentence. In a settled medium its rate is `r_i g ** k`
while `k` of its pairs have emitted since it did, by the fifth statement
of [Proposition 50](FLOOR_TIME.md#floor-rule-time), and the own time of
one period is one. To the first order `g ** k` is `1 + a k`, and the mean
of `k` over the period is the sum over the pairs of the share of the
period during which the other unit has emitted since `i` did. That share
is the part of `z_i - z_j` above its whole number, and the sum of the
differences over the pairs of `i` is the Laplacian. (3) The own time
advances at the rate. The first case is the proof of the second
statement, and a unit with no pair outside its part takes no step in a
settled medium, since the units of its pairs emit with it. (4) At an
instant a unit that does not emit moves the logarithm of its rate by `a`
times its pairs that emit over its pairs, and an emitter by `a` times
its pairs that do not emit over its pairs, with the other sign. Weighted
by the pairs of each unit, the two sums count each pair with one emitter
once, and they cancel. Over a history a unit takes `a / D_i` for each
emission of a unit of one of its pairs that it does not share and gives
as much for each of its own that the other does not share, and the
shared ones cancel in the difference. That sum is the Laplacian of the
medium applied to the counts, divided at each unit by its pairs, which
has the kernel of the Laplacian on a connected medium, so the third
statement of Proposition 49 holds with its proof. A share is at most
one. A unit `u` of `A` rises `p_uB / D_u` at an emission of `B`, one
number `s` on an even cut in shares, and summing `p_uB = s D_u` over the
units of `A` gives `P_AB = s E_A`. Parts of a set that have one share
with another set have the share of their sums. With `D` pairs for every
unit the share of a step is the step over `D`, and `p_uB / D` is one
number exactly when `p_uB` is. Where every pair can relate a unit has
`n - 1` pairs, of which as many go to `B` as `B` has units. (5) Two
units that are related stand within the reach on each circle, so the
units within `k` steps of a unit stand within `k` reaches of it on each
circle, in a box of `2 k` reaches a side. That box is covered by
`(2 k) ** m` boxes of one reach a side. Two units of one such box stand
within the reach on each circle, so they are related, and the box holds
at most `d + 1` units. A piece of `n` units all within `k` steps of one
of them has `n <= (d + 1) (2 k) ** m`.

In the tests the registered lowering loses the product of a pair by
`1 - 1/(16 pi ** 2)`. A unit with no relation lives one unit of own time
between two emissions within `1e-7`, under either reading, while the
rates move, and with relations it does not. On eight units every pair
of which can relate a unit moves at an instant by seven steps under the
sum reading and by one under the share reading. On a wheel, whose hub
has six pairs and whose rim three, the share reading keeps the product
of the rates to the power of their pairs within `1e-10` and counts as
the fourth statement says. On a ring it gives the instants of the sum
reading at the square root of the rise. Units that take turns solve the
first order of their law within the bound that the spread of the counts
gives, at two rises, and the differences of their places leave the
shares by whole numbers. On three hundred units drawn on one, two and
three circles no unit reaches more units in `k` steps than the fifth
statement allows, and a fixed reach gives more pairs and no more steps
as the units grow.

**What the statements say of the walls.** The five statements are
proved. What follows reads the record with them, and is marked where it
is an argument and not a proof.

*The exchange and the numbers of a part.* The first statement leaves
the exchange two premises and one number. The premises are that a pair
keeps the product of its two rates, which the registered factors of
Expansion and of Contraction do not, and the reading of the emissions of
the pairs of a unit. The number is the rise. The fourth statement gives
the second premise a form whose steps are the same at every level. The
flow and the level of a part read no exchange, so what
[Proposition 62](FLOOR_PARTS.md#floor-rule-parts) states of them stands
under either reading. Under the
sum reading a unit moves at an instant by as many steps as it has pairs,
so the rise that a unit meets is `g` to a number of the medium, and the
steps of a part grow with the parts where every pair can relate. Under
the share reading no unit and no part moves by more than one step, and
one number of a part changes from a level to the next: the share of its
pair-ends that it holds inside itself. That share is `(n_A - 1)/(n - 1)`
for a part of `n_A` units where every pair can relate, and it is near
one for a part of many units of a medium of few pairs, whose boundary is
small beside its bulk. That a large part exchanges little is then no
failure of the form of the law. It is what either reading says of a part
most of whose pairs are its own. The works at hand divide the pull of a
population by the number of its units for the same reason
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-rules-that-the-set-lacks)),
and the engine reads the capacity of a neighbourhood as a mean over the
unique neighbours of a node and not as a sum
([adaptation](../src/tnfr/dynamics/adaptation.py)).

*The bound, the answer to a push and the places that wind.* The second
statement is one fact under three results of the record. The law of
units with no relation is of the first order in their count clocks: the
pace of a clock is a function of the clocks, and the rates hold nothing
that the counts do not. Read with it, a difference that spreads as the
root of the time with no largest rate
([Proposition 60](FLOOR_INFLUENCE.md#floor-rule-influence)), a push that
is answered with no delay and no weight
([Proposition 56](FLOOR_CURRENTS.md#floor-rule-pushes)) and a rest at
which no pair carries a turn that keeps going
([Proposition 54](FLOOR_WINDINGS.md#floor-rule-cycles)) are what a law
of that order does. To the first order in the step the places of the
emissions of a settled medium whose units hold no relation solve the
equation of Poisson of the medium, with the logarithms of the supplied
rates over the step as
sources and a whole number for each unit, and the turns of the lags
around a cycle are whole numbers of that field: a place that winds rests
where the field rests. This paragraph is a reading and not a proof. A
rule that changes the size of a step keeps the order. A rate that held
a state of its own would change it, and the works at hand name three
such states, an inertia, a delay and a recovery, each of which adds a
number to the set
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-rules-that-the-set-lacks)).

*The start and the frequencies.* To the first order, and for one choice
of the whole numbers, the equation of the places has the Laplacian of
the medium as its matrix: one solution at the most, up to a common
shift. What the start decides is then the whole numbers, which are the
turns around the cycles, the whole steps of each unit and which units
emit together. The record reads that much: the declared settled runs
that share a cut and the place of their rates share their lags, in 109
groups of 109 ([reading](FLOOR_TIME.md#floor-rule-time-outcome)). This
is an argument at the first order. The exact equations are those of the
sixth statement of Proposition 50, for which nothing proves one
solution, and no source gives a measure on the whole numbers.

*The parts.* The third statement says what a part of a medium of few
pairs holds that a unit does not: units whose capacity is not their
rhythm. A unit with no pair outside its part keeps the rate of its
start, lives in each period that rate times the period, and is opened by
the wave of its part before its own time is complete or after it. The
identity of capacity and rhythm, which
[fixes the sink ratio](FLOOR_PRESSURE.md#floor-rule-level) of a unit
alone, holds in the mean of a cycle for every unit with no relation, and
for no unit inside a part whose rate differs from the rhythm. So the
numbers that a part has beyond those of a unit are the rates of its
inside, and they are those of the start.

*The medium.* By the fifth statement a write that relates two units
within a reach writes at most as many dimensions as it reads circles,
and leaves a unit a bounded number of pairs only if its reach narrows
as the circles fill. The write of the set reads one circle at one
rhythm ([Proposition 58](FLOOR_NEARNESS.md#floor-rule-nearness)), and
the reading of proportions one circle for each pair
([Proposition 59](FLOOR_PROPORTIONS.md#floor-rule-proportions)). A
settled medium also holds its units at a few places of that circle, its
parts, where a medium with a distance needs them spread. A division of
the pairs of a maker by the order of their lags would read the same one
circle and order them along one direction: by an argument that is not a
proof, it lengthens a medium as the insertion of
[Proposition 61](FLOOR_HISTORY.md#floor-rule-history) does. What a unit
of the set keeps of a pair is one number, and one number does not order
the pairs of a medium of two dimensions.

<a id="floor-rule-survey-sources"></a>
## The four sources against each wall

The propositions of the line stand in the
[first table](#floor-rule-survey-walls). The other three sources are
set here against each wall, with their locators in the
[reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-rules-that-the-set-lacks).

| Wall | The founding document | The engine and its chapters | The works at hand |
| --- | --- | --- | --- |
| W1. The medium | Distance is resonant and not spatial: two nodes are near when they can couple. Coupling reads the frequencies and the forms beside the phase. Expansion links a copy to its maker. No order of the pairs of a node, no reach that narrows, no delay. | Coupling searches all the nodes, or a supplied sample, for those that are compatible, and keeps the nearest in phase or a uniform draw: an inventory of possible contacts that the search does not create ([support events](nodal/RELATIONAL_SUPPORT_EVENTS.md)). An exchange of two edges has an exact price in storage, and its occurrence is a law that the chapter names as missing. The length of an edge is supplied, and the extended form of the engine is a storage with no law. | Every model with a distance receives a lattice, positions or a distance. Oscillators that write their weights form clusters, layers and an order on the circle of their phases, and no lattice. The division of the edges of a replaced node is data of a rule. |
| W2. The parts | The same rules of coherence at every scale, stated and not derived. | The form row closes on the means of the parts of a cut exactly when the forms that are constant on each part are kept, and where they are not the means follow a law with a memory of the inside ([below](#floor-rule-survey-held)). An event on a collective description exists exactly when it reads that description alone ([descent](OPERATOR_MECHANISMS.md#collective-operator-descent)). | A group that fires together is one unit where every pair is coupled, and is disrupted at its boundary on any other medium. A jump compresses the distance in phase of two relaxation oscillators by a factor of its own. A region of higher frequency leads a continuous medium. The elimination of an inside leaves a memory function. |
| W3. The numbers | One kind of Recursivity keeps the internal proportion of a structure at every level: a demand. | A reduction of every pressure channel has to keep the counts of the fine medium, and the flow of an operator from a scale to the next is named as open beyond the form row ([scale](TNFR_SCALE_GEOMETRY_AND_BRIDGE.md#1-pure-epi-coarse-graining)). | A pull divided by the number of units, so that a population has a limit as it grows. A law that keeps its form while a number changes by a power that dimensions do not give. |
| W4. The exchange | The frequency of a node is its coherent events over a time. Resonance transmits the frequency of a node to others. The simulation raises a frequency by the closeness of the neighbours and never lowers it. A node is stable when its frequency does not vary with its phase. | The steps of the capacity are configured: `1 + 1/(4 pi)` for Expansion and `1 - 1/(4 pi)` for Contraction and Silence, whose product is not one. After a gate of stability a node moves its capacity toward the mean of those of its unique neighbours, a policy that the engine does not call a law. | An oscillator with inertia is one whose frequency adapts to its differences of phase. The slope of a unit can be set at each firing. The numbers of the event rules of plasticity are fitted. No work treats units that pay a step of their rate to one another. |
| W5 and W7. The start and the frequencies | A weight on configurations by an action that is not defined for a law, and three outcomes at a threshold with no selector. | The selectors are declared policies. A basin is proved on small supplied supports of another law ([capture](nodal/RELATIONAL_DOMAIN_AND_CAPTURE.md)). | Far from equilibrium no function of state compares two patterns, and a potential selects where one exists. The phase of a kicked oscillator follows a map of the circle whose lockings hold tongues. |
| W6. The places | Forms that persist, stated in words. | Windings and their certificates on declared cycles, kept under hypotheses to be measured. A directed cycle of three gives a rotation that decays ([form and phase](nodal/DERIVED_FORM_PHASE.md)). | A defect lasts by a whole winding around a core where an amplitude vanishes, moves by a mismatch around it, and two of opposite sense attract. A description by phases alone breaks at such a core. |
| W8. The bound | A latent node does not reorganize and does not propagate. No delay is asked. | The chapters state that their bounds are no speed of propagation. The registered delay of Recursivity acts on the past of one node. Dissonance reaches the neighbours of a node in one step, by a policy. | Smooth coupling propagates at once. A speed comes with a recovery, an inertia or a delay. |

<a id="floor-rule-survey-held"></a>
**What the repository already held.** Between two instants the forms of
the set follow the form row of the engine on the relations of the
medium. The
[chapter on scale](TNFR_SCALE_GEOMETRY_AND_BRIDGE.md#1-pure-epi-coarse-graining)
gives the condition under which that row closes on the means of the
parts of a cut, `A P = P A_bar`: the forms that are constant on each
part are kept. For alike units on an even cut that is the flow of the
third statement of Proposition 62, which the
[chapter on the parts](FLOOR_PARTS.md#floor-rule-parts-attribution)
proved again without reading it. Where the condition fails, the
[chapter on derived memory](DERIVED_EPI_MEMORY.md#3-exact-elimination-including-the-initial-hidden-state)
gives the law of the means exactly: a memory kernel that the inside of
each part fixes and a source from the inside at the start, with a
[budget](DERIVED_EPI_MEMORY.md#reversible-memory-omission-budget) for
leaving them out and a
[least state](DERIVED_EPI_MEMORY.md#11-minimal-linear-state-retaining-a-declared-observation)
that keeps a declared observation. That is the form of the law of a
part of a cut that is not even, for its flow. Both chapters say that
they do not cover events, and Proposition 62 adds the events, the steps
of the exchange and the level of a part. In the tests the
[certificate](../src/tnfr/physics/structural_morphism.py) of the engine
closes on a ring cut into units taken two apart and on two alike parts
of a medium in which every pair can relate, within `1e-12`, and leaves
a defect above a hundredth on a ring cut into two arcs and wherever one
unit of a part has another rate.

<a id="floor-rule-survey-candidates"></a>
## The candidate rules

Each row is a rule that a source names or that the statements above
leave room for. None is adopted.

| Candidate | Wall and obligation | What it reads of a unit | What it adds | Operator and source | What the proved statements give it | What would decide it |
| --- | --- | --- | --- | --- | --- | --- |
| K1. The share reading of the exchange | W3 and W4: E8, E10, E1 | The number of its pairs. | Nothing: it divides a step. | Expansion and its reciprocal, as now. The engine reads a neighbourhood as a mean, the works at hand divide by the number of units, and the simulation of the founding document sums. | The fourth statement: the same steps at every level, one step at the most, and every proposition of the line at the rise `g ** (1 / D)` on a medium whose units have `D` pairs each. | A declared reading on media whose units have unequal pairs and on media in which every pair can relate above 16 units, where the two readings part. Cost: the counts of the declared readings are those of the sum reading. |
| K2. The pace: a unit takes as its rate the pace at which it was made to emit | W2 and W4: E1, E2, E8 | The own time since its last emission, which the gate reads. | Nothing. | No registered stage. The founding document: the frequency of a node is its coherent events over a time. The identity that the set adopted for a unit alone. A work [not at hand](FLOOR_BIBLIOGRAPHIC_METHODS.md#references-that-the-gaps-name-and-that-are-not-at-hand) on an oscillator that moves its frequency toward the one that drives it. | The third statement: it never moves a unit with no relation, and where it rests every unit lives one unit of own time in a period. | A declared reading under both readings of the exchange: whether a cut remains, and what the rhythm becomes. Cost: the product of the rates and the counting of Proposition 49 are lost. |
| K3. A rate shared through a relation | W2: E8 | The rate of the unit that it is related to, which no rule reads now. | A share of a step. | Resonance in the founding document, and the adaptation of the engine toward the mean of the neighbours. | Nothing by proof. | Not run. It would make alike the units of a part, as K2 does, with a number and a read more. |
| K4. The inside of a part kept as coordinates | W2 and W3: E8, E6 | Nothing: it is a derivation and not a rule. | Coordinates of the unit of the next level. | The closure condition and the derived memory of the engine. | The law of the means of a cut exactly, for the flow, with a budget for what is left out. | How many inside coordinates give the instants of the parts of the 40 declared cuts that are not even, within a stated error. Cost: a part is then no unit with one form. |
| K5. A rate that keeps what it took | W8 and W6: E5, E7, E6 | The signed lag of a pair at an emission. | A number, and a state: the rates are no longer a function of the counts. | No operator. The works at hand: an oscillator with inertia. | The second statement no longer holds: the order of the law changes. | Whether a difference of counts then travels at a bounded pace, and whether the lags of a settled medium survive. Cost: a number that neither the founding document nor the engine names. |
| K6. A latent stretch after an emission | W8: E5 | Its own stage. | A duration, a share of its cycle. | Silence in the founding document: a latent node does not reorganize and does not propagate. The [ledger](EMERGENCE_LEDGER.md) holds it as a difference with the set. | Nothing by proof. | Whether a difference then passes one unit at a latent stretch inside a part. Cost: a unit off its form row for a time, and a duration to derive. |
| K7. A relation that carries with a delay | W8 and W1 | A past value of the other unit. | A number for each pair. | None. | Nothing. | Set aside on 2026-12-09: no operator carries it and the founding document asks for none. |
| K8. A second circle and a reach that narrows | W1: E4 | A second number of a unit that does not follow from its stage, and the number of its relations. | A bound on the relations of a unit, and a coordinate. | Coupling in the founding document reads frequencies and forms beside the phase. The rails of the capacity are configured. | The fifth statement: as many dimensions as circles at the most. | Whether any state of the law holds its units spread over two circles. Cost: a number with no operator behind it, which the [record](CHAIN_PROGRESS.md#chain-board) declined. |
| K9. A birth that divides the pairs of its maker by their lags | W1: E4 | The signed lags of its pairs. | Nothing. | None: Expansion gives a new unit one pair. | One circle orders along one direction (argued). | A count of the steps of such a history. It is the rule of no operator. |
| K10. A measure on the whole numbers of a medium | W5 and W7: E2, E9 | Nothing of a unit. | A measure. | The weight of the founding document, with no action to evaluate. | At the first order, one solution at the most for each choice of whole numbers. | The whole numbers of the settled runs already declared, counted against their starts. None is at hand. |

<a id="floor-rule-survey-pilots"></a>
## Seen on pilots

Three pilots were run as scratch on the starts of the pilots of the
[chapter on the parts](FLOOR_PARTS.md#floor-rule-parts-seen), under the
adopted write: media of 12 and of 24 units in which every pair can
relate, a ring of 24, a torus of 36 and a medium of 20 units with three
pairs each, at a full conductance of 0.1 and of 0.3, a share of a step
of 1 and of 0.1, rates in steps of 0.3 and rates drawn with a spread of
0.15, and two starts: 80 runs for each rule. They declare nothing and
no test holds them. The first two took about six minutes each and the
third, of 160 runs, thirteen.

*The share reading, K1.* Sixty runs of 80 end emitting as one, where the
sum reading gave 25 on the same starts, and none is left moving, against
13. Twenty settle in several parts. Five of them are on the media in
which every pair can relate, on even cuts, and their parts taken as
units give their rest within `2.3e-13` of a period. Fifteen are on the
media of few pairs, where the sum reading left 36, on cuts that are not
even: nine of their media of parts come to a rest, within `7.4e-3` of
the period and `8.1e-2` of a period in the lags. The share reading
leaves the wall of the parts where it stood.

*The pace on the pairs, K2.* The rule of the pilot: at an emission
inside the band of the gate, after its first, a unit divides its rate
by the own time that it lived since its last emission. By the third
statement it never moves a unit that holds no relation. Seventy-six runs
of 80 end emitting as one, with every rate equal within `1e-7` and the
period of a unit alone equal to that of the medium: the capacity of
every unit is its rhythm. The four others, on 12 units every pair of
which can relate, settle on even cuts with one or two units apart from
the rest, alike inside each part, and their parts as units give their
rest exactly. No run of the 48 on a medium of few pairs keeps a cut. The
rule stops acting within the second of twelve windows in every run. The
geometric mean of the rates, which the exchange keeps, rises by a factor
of 1.03 to 2.18, of 1.46 in the median: where the wave of a part opens a
unit before its own time is complete, the rule raises the rate of that
unit and lowers none.

*The pace on the relations.* The same rule under the exchange read
on the relations, with the same 80 starts run also without it. Without
the rule 45 runs emit as one, 20 settle and 15 keep moving, 16 of the
80 hold two rhythms or more, and in no run are the units of a part
alike. With it six runs break off: in five a unit does not emit in the
stretch that is read, and in one no unit reaches its level. Of the
other 74, 32 emit as one and 42 hold two to four parts, each with a
rhythm of its own, the fastest 1.3 to 54 times the slowest. In 73 of
the 74 the units of every part are alike and the capacity of every
unit is its rhythm, within `1e-6`. The geometric mean of the rates
rises in every run, by a factor of 1.03 to 2.7 in 71 of them and of
4.8, 24 and `2e11` in three: nothing anchors the rhythm once the
product of the rates is not kept. Under that reading the rule gives
parts that are sets of equal units, which are units of the law by
[Proposition 19](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-levels),
with no common rhythm between them, and it is not well posed from
every start.

*What the three say together.* Each change that brings the units of a
medium nearer to alike, or makes the step of the exchange finer, leaves
fewer cuts. On a ring the share reading is the sum reading at the square
root of the rise, and it leaves a cut in 4 runs of 16 where the rise
left 13. The record holds the first case of that: two units that
exchange only with each other end as one for every start whose steps
reach the window of capture, which is every start when the window is
a step wide or more and a share of the starts otherwise
([the steps of a pair](FLOOR_RATES.md#floor-rule-rates)). So the cuts of
the record may be what a coarse step leaves of the rates of the start,
which the third statement finds inside every part. This is a lead and
not a result.

<a id="floor-rule-survey-outcome"></a>
## The outcome

The [program](RESEARCH_PROGRAM.md#research-current-question) declared
three outcomes for a wall: a candidate that reads what a unit keeps or
what the engine registers and that no proved statement excludes;
candidates that each add a number or a coordinate; or none at hand.

| Wall | Outcome | What stands |
| --- | --- | --- |
| W1. The medium | None at hand. | No source gives a local rule that writes a medium with a dimension. By the fifth statement a write of the kind of the set writes one dimension at the most, and K8 adds a coordinate and a bound that no operator carries. The wall stays the premise that the [record](CHAIN_PROGRESS.md#chain-board) names. What would reopen it: a second number that a unit keeps of a pair and that does not follow from its stage. |
| W2. The parts | A candidate that adds nothing, and a derivation. | K2 reads what the gate reads, and K4 is held by the engine. The pilots say what the wall is: under K2 and the exchange on the pairs no cut is left on a medium of few pairs, so what holds such a part is the unlikeness of rates that the start supplies. Seen on pilots, not declared. |
| W3. The numbers | A candidate that adds nothing. | K1: by the fourth statement the steps of the share reading are the same at every level, and it moves no unit by more than a step. What changes from a level to the next is then one number of a part, the share of its pair-ends that it holds inside. |
| W4. The exchange | In part derived, in part a candidate. | By the first statement the rule leaves one number once a pair keeps its product. The reading is K1. The rise stays supplied, and that a pair keeps its product stays a premise. |
| W5 and W7. The start and the frequencies | None at hand. | No source gives a measure. The record holds one frequency that needs no run, the share of the ratios of a pair that reach the window of capture, and the question selected below asks whether it reaches a medium. |
| W6 and W8, with E7. The places, the bound and the answer to a push | Candidates that add a number. | By the second statement the three are one wall, the order of the law. K5 and K6 each add a number and K7 was set aside. Opening one is a decision on the set and not a reading of it. |

**What the survey hands to the selection.** Under the
[selection rule](RESEARCH_PROGRAM.md#research-selection) the next
question is what the organizations of a medium owe to the step of the
exchange. It is the discriminator of K1, the one candidate that a proved
statement supports and that adds nothing: on a medium whose units have
as many pairs each, the share reading is the sum reading at a root of
the rise, so a reading of the declared media over a range of rises
reads both. It has a proved first case, the steps of a pair, with a
frequency that no run gives. And the three pilots point one way: if the
cuts of the record are what a coarse step leaves of the rates of the
start, the obligations E2, E6 and E8 were read on organizations that
the supplied rise and the supplied rates hold, and every later step has
to name that premise; if a class of cuts holds at every step, those are
the organizations that the law owns. The question adds no rule. It
answers to E2 and E10, with E8 and E9.

Not selected. A declared reading of K2: the rule is the one that the
identity of capacity and rhythm names, and on the pilots it leaves no
cut on a medium of few pairs and raises the rhythm, so its question
waits for what the step decides. K4: a derivation whose object the step
may remove. K5, K6 and K8: each adds a number or a coordinate. The
delegation of 2026-12-09 covers the options that add none, so opening
one of them is the owner's decision.

<a id="floor-rule-survey-decided"></a>
**Decided on 2026-12-09.** The owner handed that decision over the same
day, to be taken from the fundamentals of the paradigm. No rule that
adds a free number is opened. The set already receives four numbers
that nothing gives, and the cut of a medium moves with three of them
([reading](FLOOR_NUMBERS.md#floor-rule-numbers-outcome)): one more would
be a fifth setting by hand, where the work asks that what is measured
come out of the structure. A rule enters the set when it carries the
function of a registered operator that the set does not yet carry, and
takes its number from the structure of a unit or from one that the set
already reads. By that test K5 and K8 stay closed: no operator carries
a rate with a state of its own, or a second number of a pair. K7 stays
set aside. K6 is the one that the test admits. The founding document
gives Silence a latent node, which does not reorganize and does not
propagate, is not disconnected and comes back at a threshold of restart
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-rules-that-the-set-lacks)),
and the set executes Silence only as the lowering of a rate. A latent
stretch is opened in the form that adds no number: its length read on
the cycle of a unit, through the quarter turn that the set already
reads three times, or its end given by an event. It is a question for
the selection that follows the one on the tolerances, and nothing of it
is run or adopted here. [Step 42](PULSE_LATENT.md#pulse-latent-result)
read it on 2026-12-15: no form that adds no number is a rule of Silence
for the set, and none is adopted.

**Limits.** The survey read the sources through three readers and
checked a part of what they located: every passage of the founding
document that it cites, four sentences of the works, and the tables of
contents for the rest
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-rules-that-the-set-lacks)).
The founding document was read through its located inventories and not
again in full. The first-order form of the second statement is proved
for units that hold no relation, and what it says of the places, of the
start and of a push is a reading. The fifth statement bounds the
dimension of a write that relates every two units within its reach, and
says nothing of a write that reads something else. The pilots are 80
runs each on five media of 12 to 36 units, with two starts, and they
decide nothing. The argument on a birth that divides its pairs by their
lags is not a proof. No candidate was run in the engine.

<a id="floor-rule-survey-looks"></a>
## Looks after the survey: what the engine registers and the set replaces

The set replaces by rules of its own three things that the engine
registers. Its capacity is a supplied rate times the total conductance
of the unit, where the engine holds a capacity under two rails. Its
pressure is the form term alone, where the registered default weighs a
phase term by `pi / (pi + 1)`, a form term by `pi / (pi + 1) ** 2` and a
capacity term by `1 / (pi + 1) ** 2`. And two of its numbers, the full
conductance and the share of a step, are its own. A review of the
research laws on 2026-12-09 found that the exchange runs under the rails
of capacity
([the law in the engine](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-set-as-it-stands)),
and the owner asked the same day that what follows from it be explored.

The looks below are pilots on the five media of the
[reading of the numbers](FLOOR_NUMBERS.md#floor-rule-numbers-reading),
from the pilot starts 0 and 1, on the exact models and with no engine
code. Each was read once, with no criterion declared. They adopt
nothing and decide nothing.

<a id="floor-rule-survey-capacity"></a>
**One capacity for every unit.** Let every unit hold the capacity `V`,
with no supplied rate and no exchange. The form row is then
`dx_i/dt = (V / d_i) [c_i (s - x_i) + sum_j k_ij (x_j - x_i)]`, with `d_i`
the total conductance of the unit. Its rate is `V / d_i`, and `V` is the
unit of time. Take a set of units with equal forms and one total
conductance `d`, with full relations inside it and none outside. It
emits as one with the period `d / (V c)` of the free fall of a unit, and
that state repeats: the relations carry no flow between equal forms, so
each form falls to its sink at the rate `V c / d`, the units reach their
levels and rise together, and their stages and periods stay equal, so
the write keeps the relations full. The rhythm of such an organization
is its capacity over the total conductance of its units, with no rate
supplied.

On 20 runs, at full conductances of 0.1 and 0.3, the medium emits as
one in eight. In six of them its rhythm is `V / d` to the digits
printed: 1.904 on the complete medium of 24 units at 0.1 and 0.795 at
0.3, 4.488 on the torus. In the two others it stands above that, with a
refusal at every emission. Two runs settle in parts, both on the ring at
0.1, where the units at the ends of an arc hold one relation and lead
it: 5.708, against 5.712 for `V / (c + kappa)`. Ten runs keep moving.
Two parts of unequal total conductance keep a rhythm each, 4.80 and 3.69
for parts of 4 and of 8 units of the complete medium of 12, against
4.83 and 3.70 for `V / 1.3` and `V / 1.7`, and a unit with no relation
runs at `V`, which no related unit reaches. The set as it stands rests
in 34 runs of 40 on the same media and starts. On four media of unequal
degrees, a star, a wheel, a tree and a random medium, the law with one
capacity rests in 3 runs of 16, all three on the star with no relation
written, where the set rests in 15 of 16. With the capacity as a state
that the exchange steps from that ceiling, up to it and no further, as
the registered stages do under the rails, one run of 20 emits as one,
ten settle and nine keep moving, with 7.1 and 9.4 parts in the mean at
the two conductances.

So the capacity of the engine gives the rates as an outcome of the
relations and one exact rhythm, and it takes the supplied rates and the
rise off the list. It does not carry an organization. Units of unequal
total conductance cannot share a rhythm under it, and nothing brings
them to one, which the exchange does in the set. It bounds neither the
relations of a unit nor the steps between two units, so it writes no
distance. What would reopen it is a rule that evens the total
conductance of two parts and reads what they keep. As a rule the
ceiling gives the set nothing, and the owner decided on 2026-12-09 that
the preparation of the set declares none
([the law in the engine](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-set-as-it-stands)).

<a id="floor-rule-survey-channels"></a>
**The phase term of the registered pressure.** The registered phase
term of a unit is the wrapped difference between the mean phase of its
neighbours and its own, over half a turn. Read on the stored phase of
the set, the stage of a unit, which rises from zero after an emission,
it lowers the form of a unit that stands ahead of its neighbours and
raises that of a unit behind. The first then emits sooner and the second
later: the term pushes two related units apart. Against the form term
its registered weight is `pi + 1`. The pilot adds it to the set at that
weight, with the stages read after each instant, the sink of a unit in
phase with it, the capacity term left out and the floor read on the
outflow of form as before.

On ten runs at a full conductance of 0.1, one for each medium and kind
of rates, every unit ends emitting alone, and the relations that remain
join units that do not emit together. At a weight of 0.3 five runs of
six keep moving, the ring and the regular medium in 12 to 20 parts. At
0.03 the complete medium and the ring rest as in the set, in the same
cut in three runs of four, and the regular medium, which the set
settles, keeps moving. So the form term alone is a condition of the
organization of the set and not a detail of it: the registered pressure
couples phases so as to hold them apart, and the set holds related
units at one stage.

<a id="floor-rule-survey-ties"></a>
**The two numbers of the set.** The
[candidates](FLOOR_NUMBERS.md#floor-rule-numbers) for the source of a
number hold a tie of the full conductance to the rise: the wave of one
relation holds a unit as far as one step of the exchange at a full
conductance of `S(1/g)`, 0.0737. At the registered rise that value,
0.073710, is also the tolerance of the step itself, `1 - 1/g`, which is
0.073712: the two agree within three parts in a hundred thousand. The
curve crosses the diagonal there, since `S(1 - t)` is 0.049 at a
tolerance `t` of 0.05 and 0.103 at 0.1. A full conductance equal to the
tolerance of a step therefore gives the wave and the exchange one
tolerance, with no number added. The share of a step has a candidate tie
of its own, stated with the
[decision](FLOOR_NUMBERS.md#floor-rule-numbers-decided) to keep it: a
relation forgets between two writes what a form falls in a cycle,
`1 - 1/e`.

On 20 runs for each point, against the base point of the reading of the
numbers on the same media, kinds of rates and starts, which rests in 18
runs and holds 3.15 parts in the mean: with the full conductance tied 17
runs rest, with 5.0 parts; with the share tied 18 rest, with 3.0 parts,
and 15 runs hold the sizes of the base point; with both tied 16 rest,
with 5.25 parts. A set none of whose numbers is its own therefore still
organizes on the pilot media, and cuts them finer. Nothing in the runs
singles the tied values out: they lie on the trends that the
[reading](FLOOR_NUMBERS.md#floor-rule-numbers-outcome) found. The tie of
the full conductance is a point of the line that the
[current question](RESEARCH_PROGRAM.md#research-current-question) reads.

<a id="floor-rule-survey-conserves"></a>
**What an exchange keeps.** The exchange keeps the product of the two
rates of a pair, so a set of units keeps the sum of the logarithms of
its rates under the exchanges inside it. What adds when units that move
as one are taken as one unit is the inverse rate, by the first statement
of [Proposition 19](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-levels),
and the [remesh](FLOOR_PARTS.md#floor-rule-parts-adopted) adds it. The
study of the foundations of 2026-12-09 asked whether an exchange that
kept that sum would make a part a unit of the law where the cut is not
even. This look is step R2 of the
[refoundation of the canon](https://github.com/fermga/TNFR-Python-Engine/blob/482ac4ed1474316585e86f050dc87189a49d40df/theory/CANON_REFOUNDATION.md).
It takes the rule
that adds no number: a unit that did not emit rises as in the set, and
the inverse rate that it sheds goes in equal parts to the emitters of
its pairs. Every set of units then keeps the sum of its inverse rates
under the exchanges inside it.

Let every pair of units be a pair of the medium, and let two units
share every emission over a stretch. At an instant at which `m` other
units emit and the two do not, both multiply their inverse rates by
`g^-m`, so the difference of the two falls by that factor. At an instant
at which the two emit, every emitter has a pair with every unit that did
not emit and takes the same sum, so the difference stays. Under that
rule the inverse rates of units that share every emission therefore
approach each other while other units emit, and the parts of such a
medium at rest are sets of equal units. On a medium of few pairs the
second half fails: a unit at the edge of a part takes what a unit inside
it does not.

On 40 runs for each rule, at full conductances of 0.1 and 0.3, from the
pilot starts 0 and 1. On the two complete media the rule that keeps the
sum rests in 16 runs of 16, in two or three parts, and the rates inside
every part are equal to rounding. The set rests in 12 of those runs, and
the largest rate inside one of its parts is a third above the smallest
or more. On the ring, the torus and
the regular medium at 0.1 the rule leaves all 12 runs moving, in 14 to
36 parts, most of them one unit, where the set settles all 12 in two to
nine parts. At 0.3 it rests in 6 of those 12 runs, and the set in 10.
Over the 40 runs it rests in 22 and the set in 34. In all 80 runs the
slowest rhythm of a unit stands above the geometric and the harmonic
mean of the starting rates.

So the rule gives a complete medium parts of equal units, and it takes
the organization of a medium of few pairs apart. What a part of an
uneven cut lacks is not a quantity that the exchange keeps: under
either rule the units of a part meet the exchange unevenly, those at
its edge and not those inside it. The rule is not adopted, and the
exchange of the set stays as it stands, a premise.

**Limits of the looks.** Twenty runs for each law or point, and forty
for each rule of the exchange, two starts, read once. The law with one capacity and the phase term were built as
variants of the exact models for these looks, and no test holds them.
Their choices are stated above, and only the weight of the phase term
was varied. No engine code ran.
