# The nearness of the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

The law writes how strong a relation is, and the pairs that can hold
one are supplied with the medium: a ring, a torus, a medium of few
pairs. The readings of the [windings](FLOOR_WINDINGS.md), of the
[currents](FLOOR_CURRENTS.md) and of the
[frequencies](FLOOR_FREQUENCIES.md) all rest on a torus that the law did
not write. This chapter asks what nearness the law writes by itself, on
a medium in which every pair can relate. It derives the graph of the
relations at rest and a bound on the steps along it, and declares a
reading of complete media, with its
[outcome](#floor-rule-nearness-outcome). It answers to obligation E4 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain). The
[tests](../tests/operators/test_floor_nearness.py) use
[exact models](../tests/operators/_floor_nearness.py), and no engine
code runs in them.

<a id="floor-rule-nearness"></a>
## The relations of a medium in which every pair can relate

**Definitions.** A medium in which *every pair can relate* is complete:
the write may give a conductance to any two of its units. The *graph of
the relations* of a medium at an instant joins two units when their pair
holds a relation, a positive conductance. The *steps* between two units
are the fewest relations from one to the other along that graph, and a
*piece* is a set of units that such paths join. The *reach* `rho` of the
weight is the distance of two stages, in turns, at which the
[weight of the write](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-stage)
falls to nothing: the registered quarter turn. A medium has a *nearness
with a dimension* `d` when the units within `k` steps of a unit grow as
`k^d` over a range of `k` that grows with the size of the medium, as on
a lattice of that dimension.

**Proposition 58 (the nearness that the write gives).**

1. *What a relation reads.* The write gives a pair the full conductance
   times the weight `max(0, 1 - x / rho)` of two numbers `x`: the
   distance of the stages of its two units on one circle, and one less
   the ratio of the shorter of their periods to the longer. With a share
   of one, a pair holds a relation after a write only if both stand
   under the reach.
2. *At rest, a circle.* In a settled medium in which every pair can
   relate, two units hold a relation exactly when their lags stand less
   than the reach apart on the circle of the period. The graph of the
   relations is the graph of closeness of points on one circle, and the
   units of one part are all related.
3. *A bound on the steps.* On such a graph two units of one piece stand
   fewer than `2 / rho - 1` steps apart, and fewer than `1 / rho + 1`
   where the lags of the piece leave no stretch of the reach empty
   around the circle. At the registered quarter turn that is six steps
   at the most, and four around the circle. The number of units does
   not enter.
4. *No dimension.* More units fill the same circle. The units within one
   step of a unit grow with the size of the medium, and the count of
   steps does not. So the relations at rest of a medium in which every
   pair can relate make no distance that grows, and they have no
   dimension. A narrower reach makes a longer circle: a ring, of one
   dimension, and of `2 / rho` steps at the most.
5. *On a supplied medium, the supplied nearness.* The write gives a
   conductance to the pairs of the medium and to no other pair. So the
   steps between two units along the relations are at least their steps
   along the pairs of the medium: the law can cut a supplied nearness,
   and it cannot shorten it.
6. *Several rhythms, a line.* Two units whose periods stand further
   apart than the reach take no relation at a write. Along the
   logarithm of the periods the reach is `-ln(1 - rho)`, 0.29 at a
   quarter, and the steps between two units are at least the distance
   of the logarithms of their periods over it. That line is as long as
   the rates are apart, and where the medium comes to one rhythm it
   shrinks to a point.

*Proof.* (1) The write of
[Proposition 38](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-stage) with
the weight of the periods, and a share of one, which gives a relation
its goal.

(2) By the fourth statement of
[Proposition 50](FLOOR_TIME.md#floor-rule-time) a pair of a settled
medium rests at the full conductance times `max(0, 1 - d / rho)`, with
`d` the distance of the lags of its two units on the circle: its two
periods are equal, so the weight of the periods is one. On a complete
medium every pair is a pair of the medium. That conductance is positive
exactly for `d < rho`, and the units of one part stand at `d = 0`.

(3) Take a piece whose lags leave a stretch of `rho` or more empty.
Its lags lie on an arc of length `L` of `1 - rho` at the most, and a
path between two of its units goes along that arc. Follow, from one
unit, the path that takes at each step the farthest unit that is
related. No path reaches farther in as many steps. Two steps of it
advance by `rho` or more together: otherwise the unit reached after two
steps stood under the reach of the first, and one step was enough. So
`h` steps advance by `(h / 2) rho` or more when `h` is even, and by
more than `((h - 1) / 2) rho` when it is odd. They advance by `L` at
the most, which gives `h < 2 / rho - 1` in both cases. Where the lags
leave no such stretch empty, the same path goes the shorter way around,
which is half a turn at the most, and `h < 1 / rho + 1`.

(4) By the third statement every unit of a piece stands within the
bound of every other. The units within one step of a unit are those
whose lags stand within the reach on either side of its own.

(5) The write rewrites the pairs of the medium only. (6) By the first
statement, since `1 - s / l < rho` for a shorter period `s` and a
longer one `l` is `ln(l / s) < -ln(1 - rho)`.

**What the proposition leaves open.** A medium that does not settle.
There the stages of two units move against each other between two
writes, the third statement is not proved, and the reading counts the
steps. Which pairs can relate: the proposition says that the write
cannot supply them, and not what could. A rule that wrote a medium of
two dimensions or more would have to read more of two units than their
distance on one circle. The founding document names a second kind of
resonance, between frequencies in proportion
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-nearness-that-the-law-writes)),
which the write does not read.

**Solved on cases.** The
[tests](../tests/operators/test_floor_nearness.py) hold each.

- *The bounds.* Seven lags, four of them a quarter turn apart, stand
  six steps from end to end, and eight evenly spread lags make a ring
  of four steps: the two bounds of the third statement. Six lags 0.126
  apart stand five steps from end to end, and seven evenly spread lags
  three.
- *Drawn lags.* Of three to 200 units, at reaches of 0.25, 0.125, 0.3
  and 0.2: no draw passes a bound. At a quarter turn the draws reach
  five steps, and three around the circle.
- *More units.* With 50, 200 and 1,000 drawn lags at a quarter turn the
  units within one step of a unit are half the medium, and the most
  steps between two units stay at three.
- *A settled medium.* Twelve units of drawn rates at `kappa = 0.1`,
  under the exchange on the pairs, settle in two parts 0.385 of a
  period apart. Every pair of one part holds a relation and no pair of
  two parts does: the relations are the closeness of the lags.
- *A narrower reach.* The same medium with stepped rates at a reach of
  a sixteenth settles in five parts, each further than the reach from
  the next, and none is related to another.
- *Supplied rates.* Twelve units hold three rhythms, and every piece of
  their relations is a set of one step.
- *A medium that moves,* under the slow marker: 24 units at
  `kappa = 0.3` do not settle. The relations that they hold join them
  all within one step, and the pairs that resonate through a window
  make three pieces of three steps at the most.

<a id="floor-rule-nearness-seen"></a>
## Seen before the declared reading

Everything in this section was read before the reading below was
declared.

**The stored runs.** The relations at the end of the 555 runs that the
[reading of the times](FLOOR_TIME.md#floor-rule-time-outcome) stored,
under the exchange on the pairs.

- *Complete media.* Of the 99 settled runs of 12 units, 88 hold pieces
  of one step, five of two steps and six of four. Of the 29 moving runs
  of 12 units, 21 hold pieces of one step, two of two and six of four.
  The 131 runs of 24 units all move: 107 hold pieces of one step, 20 of
  two, two of three, one of four and one of five. None passes six.
- *Media of few pairs.* On the rings and on the regular media of degree
  three the most steps between two units of a piece are those of the
  medium or more: up to ten on the ring of 12 units and 22 on that of
  24, where the medium itself has six and twelve.

**A pilot.** 144 runs of complete media of 12, 24 and 48 units, from
the seeds 0 and 1, at reaches of a quarter, an eighth and a sixteenth.

- *Supplied rates.* All 72 runs hold several rhythms, and in each every
  piece is a set of one step, at the three reaches.
- *The exchange on the pairs.* The media of 12 units settle in 23 runs
  of 24. Those of 24 units settle at a reach of a sixteenth only, in
  eight runs of eight, and those of 48 units in none. The most steps
  found are four at a quarter turn, three at an eighth and six at a
  sixteenth, in one run of 48 units, under the bounds of six, 14 and
  30.
- *Larger media.* Three runs of 72 units and two of 96 move, with three
  steps at the most. A run of 144 units was stopped after 44 minutes:
  the model does not reach that size.

**Drawn lags.** 12,060 draws of lags of three to 1,000 units at five
reaches: none passes a bound, and at a quarter turn they reach five
steps of the six.

<a id="floor-rule-nearness-reading"></a>
## The reading, declared before any run

**The table.** Complete media from the seeds 8 and 9, which no reading
has used: 160 runs in four parts.

- *Toward rest.* Media of 12, 24 and 48 units under the exchange on the
  pairs, at the registered quarter turn: `kappa` of 0.1 and 0.3, shares
  of 1 and 0.1, and rates stepped by 0.3 or drawn within 0.15 and
  within 0.3. Each of the 72 runs takes eight windows of 100 instants
  of emission for each unit.
- *Large media.* Media of 72 and 96 units under the same law, at a
  share of one, with the stepped rates and those drawn within 0.3: 16
  runs of two windows of 50 instants for each unit.
- *Supplied rates.* Media of 12, 24 and 48 units with rates that no
  rule moves, at a share of one: 36 runs as those toward rest.
- *A narrow reach.* Media of 12, 24 and 48 units under the exchange at
  a reach of an eighth, at a share of one: 36 runs as those toward
  rest.

The runs of 12 and 24 units from the seeds 2 to 7 were read above, and
those from the seeds 0 and 1 in the pilot. The seeds 8 and 9 were not
run.

**What is read.** At the end of a run: whether it is settled, as one or
moving; the graph of the pairs that hold more than a millionth of the
full conductance, and that of the pairs that resonated at every reading
of the last window; for each, its pieces, the most steps between two
units of one piece, their mean and the share of the couples of units
within each count of steps. For a settled run, its lags and the pairs
on which a held relation and the closeness of the lags disagree.

| Regularity | Criterion |
| --- | --- |
| D1. At rest, a circle | In every run that is settled or as one, no pair disagrees: two units hold a relation exactly when their lags stand less than the reach apart. |
| D2. The bound | In every run of the table, in both graphs, no two units of a piece stand more steps apart than the bound of the reach: six at a quarter turn and 14 at an eighth. |
| D3. Supplied rates, one step | In nine runs in ten or more with supplied rates, every piece of both graphs is a set of one step. |
| D4. The large media | In every run of 72 and of 96 units, in both graphs, no two units of a piece stand more than six steps apart. |

Recorded with no criterion: for each part and size, the runs that are
settled, as one and moving, their parts, the runs with several rhythms
and with refusals, the pieces and the most steps of both graphs, the
share of the couples within one step and the mean steps, and the
settled runs whose lags go around the circle; the most steps found in
each part.

**How the reading is decided.** The
[program](RESEARCH_PROGRAM.md#research-current-question) names three
outcomes. The third statement decides for a settled medium of any
size, and D1 checks its premise on the model: if D1 holds, the second
outcome holds for a medium at rest. D2 and D4 decide for the media that
do not rest, up to 96 units: if they hold, the steps do not grow with
the size there either, and the second outcome holds for what was read.
If D4 fails, the first outcome is open for a medium that moves, and the
steps found at each size are recorded. D3 decides the first half of the
third outcome: if it holds, several rhythms make no chain, and the
nearness that the rates give is that of sets of one step.

**Stated before the runs.**

- D1 is expected to hold in every settled run.
- D2 and D4 are expected to hold in every run, with four steps at the
  most at a quarter turn.
- D3 is expected to hold in every run.
- Settled runs are expected at 12 units only, in about nine runs in
  ten there, and the large media are expected to move.
- Not known: whether a run of 24 units or more settles at a quarter
  turn; whether a share of a tenth changes the steps; whether five or
  six steps are met.

**The duration.** Measured before launching, on the pilot, with eleven
workers: a run toward rest takes 12, 30 and 156 seconds at 12, 24 and
48 units, one with supplied rates 9, 22 and 97, and a short run 37 and
88 seconds at 72 and 96 units. The table of 160 runs is estimated at 13
to 18 minutes with eleven workers.

<a id="floor-rule-nearness-outcome"></a>
## The outcome of the reading

The 160 runs were made and read once, on 2026-12-08, in 13 minutes 13
seconds with eleven workers. None broke.

| Regularity | Outcome |
| --- | --- |
| D1. At rest, a circle | 65 runs of 65 that are settled or as one. Holds. |
| D2. The bound | 160 runs of 160. Holds. |
| D3. Supplied rates, one step | 36 runs of 36. Holds. |
| D4. The large media | 16 runs of 16. Holds. |

**The second outcome holds.** On a medium in which every pair can
relate, no two units of a piece stand more than four steps apart in any
of the 160 runs, from 12 units to 96, and the third statement bounds
them at six for a medium at rest of any size. The law writes no
nearness there, and the medium that the other readings use is supplied.
With supplied rates the units hold several rhythms and every piece is a
set of one step, so the rates make no chain either: the first half of
the third outcome does not hold.

**Recorded.**

- *What the media do.* The table gives the runs of each part and size,
  with the most steps between two units of a piece in the graph of the
  relations that are held and in that of the pairs that resonate.

| Part and units | Runs | Settled in parts | As one | Moving | Most steps, held | Most steps, resonating |
| --- | --- | --- | --- | --- | --- | --- |
| Toward rest, 12 | 24 | 12 | 8 | 4 | 1 | 1 |
| Toward rest, 24 | 24 | 0 | 8 | 16 | 4 | 3 |
| Toward rest, 48 | 24 | 0 | 8 | 16 | 2 | 4 |
| Large, 72 | 8 | 0 | 0 | 8 | 2 | 3 |
| Large, 96 | 8 | 0 | 0 | 8 | 3 | 3 |
| Supplied rates, 12 | 12 | 0 | 2 | 10 | 1 | 1 |
| Supplied rates, 24 | 12 | 0 | 4 | 8 | 1 | 1 |
| Supplied rates, 48 | 12 | 0 | 4 | 8 | 1 | 1 |
| Narrow reach, 12 | 12 | 10 | 1 | 1 | 2 | 2 |
| Narrow reach, 24 | 12 | 0 | 4 | 8 | 4 | 4 |
| Narrow reach, 48 | 12 | 0 | 4 | 8 | 3 | 2 |

- *The runs at rest.* Of the 65, 43 emit as one, 18 are settled in two
  parts, one in three and three in four. In none do two parts stand
  within the reach of each other: the nearest two stand at 1.025 of
  it. So every piece of a run at rest is a part, a set of one step,
  and D1 holds with no relation between two parts to read. The
  [reading of the times](FLOOR_TIME.md#floor-rule-time-outcome) holds
  the conductance of a pair between two related parts, in 393 settled
  runs of 393, and six of its settled runs of 12 units hold pieces of
  four steps, as seen above.
- *Within a piece.* In every part of the table, 0.94 or more of the
  couples of units of one piece stand one step apart, at the mean over
  its runs, and 0.99 or more within two steps.
- *The share of a step.* At a share of a tenth the most steps are
  three, and at a share of one four.
- *The reach.* At an eighth of a turn the most steps are four, against
  a bound of 14: the media read do not fill the circle that a narrower
  reach allows.
- *Rhythms.* With supplied rates 26 runs of 36 hold several rhythms and
  ten emit as one.

**Against what was stated before the runs.**

- D1 to D4 hold in every run, as expected, with four steps at the most
  at a quarter turn.
- Settled runs were expected in nine runs in ten at 12 units. They are
  12 of 24 there, with eight more as one and four moving.
- What was not known. No run of 24 units or more settles in parts at a
  quarter turn, and eight of 24 emit as one at 24 and at 48 units. A
  share of a tenth does not raise the steps. Five and six steps are not
  met.

**What this decides.** The law writes how strong a relation is, on
pairs that it receives. Where it receives every pair, what it writes at
rest is the closeness of the lags on one circle: sets of one step in
every run at rest that was read, and six steps at the most by the third
statement, whatever the number of units. A medium with a distance that
grows, a ring of many units or a torus, is therefore a premise of every
reading that uses one, and the law does not make it. On such a medium
the law keeps the supplied nearness, by the fifth statement: its
relations are those of the pairs of the medium, or fewer.

What the law has of its own is a circle of lags, whose length in steps
the reach fixes, and a line of periods as long as the rates are apart.
Neither grows with the number of units. The founding idea that two
units are near when they can couple is what the write reads, and this
is how far it reaches.

What stays supplied. The pairs that can relate, in every medium of the
line. The reach, the registered quarter turn, which fixes the six
steps.

What the outcome hands on. To nearness (E4): the support is a premise
of the law and not an outcome, with the reason, and a rule that wrote a
medium would have to read more of two units than their distance on one
circle. To bound (E5): the distance of a medium is the supplied one, so
a largest rate at which an influence passes can be asked in the steps
of the medium. To objects (E6): the places, the currents and the pushes
are read on a supplied torus. To supplied numbers (E10): the reach
enters as the length of the one circle that the law writes.

Limits. Complete media up to 96 units: a run of 144 was beyond the
model. The bound is proved for a medium at rest and observed for one
that moves. No run at rest of this reading holds two related parts.
One reach beside the registered one.

<a id="floor-rule-nearness-engine"></a>
## Four units that can all relate, in the research law

`run_floor_resonance` executes Emission and, with the exchange, the
registered Expansion, Coherence and Silence, under the live grammar
([rates](FLOOR_RATES.md#floor-rule-rates-engine)). A
[test](../tests/operators/test_floor_rate_exchange_engine.py) prepares
four units of one rate on a medium in which every pair can relate, in
two couples half a period apart, with the exchange on the pairs at
`kappa = 0.1`. Over twelve instants of emission the research law gives
the emitters, the times, the relations after every instant, the memory
and the rates of the exact model. The two couples hold no relation at
the first three instants. One appears as they close in, from 0.05 to
0.54 of the full conductance, and the four end emitting as one with
every pair at the full conductance: one piece of one step.

Limits. Four units. The research law was not run on the media of the
reading, and the test meets no bound on the steps: it holds that the
write of the research law reads the same two numbers as the exact model
where every pair can relate.
