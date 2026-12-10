# The times of the units of the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

The law of the set runs on a parameter that orders every event, and no
rule compares the readings of two sets that do not emit as one. Under the
[exchange of capacity](FLOOR_RATES.md#floor-rule-rates) on the pairs of
the medium a medium shares one rhythm while its parts emit at different
instants. This chapter derives what the law reads of its parameter,
writes the law of a settled medium in the counts and the stages of its
units, derives what one part reads of another, and declares a reading of
the lags of the parts from several starts, with its
[outcome](#floor-rule-time-outcome). It answers to obligation E3 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain). The
[tests](../tests/operators/test_floor_unit_times.py) use
[exact models](../tests/operators/_floor_unit_times.py), and no engine
code runs in them. The research law of the engine holds
[two units that take turns](#floor-rule-time-engine) at the lag derived
here.

A second part asks how long a difference takes to
[pass between the parts](#floor-rule-passage) of a settled medium,
counted in its periods, and which solution of its equations the law
holds, with the [outcome](#floor-rule-passage-outcome) of its reading.
It answers to obligation E5, with its own
[tests](../tests/operators/test_floor_settled_passage.py) and
[module](../tests/operators/_floor_settled_passage.py).

<a id="floor-rule-time"></a>
## The law in the times of its units

**What the law reads of its parameter.** The law is that of the
[chapter on rates](FLOOR_RATES.md#floor-rule-rates), with the exchange on
the pairs of the medium. Its statements read the parameter `t` in four
places.

| Statement | What it reads of the parameter |
| --- | --- |
| The flow of the forms | The rate of a unit times an elapsed time. |
| The stage of a unit | The time since its last emission over its period. |
| The write of a relation | Two stages, and the period of one unit over that of the other. |
| The gate of Mutation | The time since the last emission of a unit times its rate. |

The level, the rise of a form and the wave read none of it, and the
exchange reads only which units emit at an instant.

**Three definitions.** The *own time* of unit `i` advances at its rate,
`d tau_i = r_i dt`. A unit alone emits once for each unit of its own
time, whatever its rate. The *count clock* of a unit is the count of its
emissions plus its stage, `c_i = N_i + theta_i`. A medium is *settled*
when its emitters repeat with a cycle in which every unit emits once, at
intervals of one period `T`, and every unit takes that period. Its parts
then emit in turn. The *cut* is the set of its parts, a *gap* is the time
between two consecutive instants of the cycle, and the *lag* of two units
is the share of the period from an emission of one to the next emission
of the other.

**Proposition 50 (the law in the times of its units).** Write `g` for
the rise, `G` for the geometric mean of the rates and `kappa` for the
full conductance.

1. *No instant and no duration.* Moving every instant by one amount
   keeps every event, form, relation and step. With the fifth statement
   of [Proposition 49](FLOOR_RATES.md#floor-rule-rates), the law reads
   its parameter only in the four ratios of the table. It fixes neither
   an origin nor a scale of it.
2. *Own times.* In its own time the form of a unit falls by its outflow
   `q_i`, `dx_i / d tau_i = -q_i`, and that row reads no rate. The own
   times of two units advance in the ratio of their rates, which on the
   pairs of the medium is the supplied ratio times the rise to a
   difference of counts of emissions. Under either reading of the
   exchange `(prod_i d tau_i) ** (1/n) = G dt`: the parameter is the
   geometric mean of the own times of the units, over `G`. With the
   exchange the rate of a unit moves at the emissions of its pairs, so
   no unit holds an own time that is uniform in the parameter. The
   stage, the ratio of two periods and the gate read durations of the
   parameter itself.
3. *Counts as the time of a settled medium.* In a settled medium the
   count clock of every unit advances by one in each period, at a
   constant pace, and the count clocks of two units differ by a whole
   number plus their lag. Every duration that the law reads is then a
   difference of count clocks. A stage is the part of a count clock
   above its whole number, two periods are equal, and the flow and the
   gate read the products `r_i T` at the rates that a unit holds through
   the cycle: its own time in one period. The parameter appears in no
   other way.
4. *What a relation reads.* In a settled medium a pair of the medium is
   written, at the emissions of both its units, toward
   `kappa max(0, 1 - 4 d)`, with `d` the distance of the lags of its two
   units on the circle, and it rests there. A relation holds the lag of
   its two units without its sign, down to a quarter of a period, and
   nothing beyond.
5. *What a rate reads.* After its emission the rate of a unit is the
   supplied one times the rise to a whole number. Until its next
   emission it rises one step for each of its pairs that emits, so it
   counts the units among its pairs that have emitted since it did, and
   it lowers by that count at its emission.
6. *The law of a settled medium.* Take the cut, the order of emission
   and the rates of the units after their emissions. For given gaps the
   relations are those of the fourth statement and the rates those of
   the fifth, and one cycle of flows and rises returns the heights of
   the forms, which fixes them. The first unit of each part stands at
   its level at its instant: one equation for each part, in as many
   gaps. By the fifth statement of Proposition 49 the equations fix the
   lags and the product `G T` from the ratios of the rates, and no
   instant enters them. A solution is a state of the law when the wave
   of each part opens that part and no other unit, no unit reaches its
   level between two instants, and every unit emits inside the band of
   the gate.
7. *Units with no relation.* Two units that take turns and hold no
   relation emit at the lag `(u g - 1) / ((g - 1) (1 + u))` from the
   first to the second, where `u` is the rate of the first after its
   emission over that of the second after its own. Their rhythm is
   `G (g + 1) sqrt(u) / (sqrt(g) (1 + u))`. On a complete medium, `m`
   units that take turns with no relation, with the rates `r_k` after
   their emissions in the order of emission, have the gaps
   `(g / r_(k+1) - 1 / r_k) / (g ** m - 1)` and the period
   `sum_k (1 / r_k) / (1 + g + ... + g ** (m - 1))`.

*Proof.* (1) The law holds an instant only as the time of a last
emission, and reads it through the time since. The fifth statement of
Proposition 49 gives the scale. (2) The form row is `dx_i / dt = -r_i q_i`.
The second statement of Proposition 49 gives the ratio of two rates, and
its first statement the product of all of them. (3) Every unit emits once
in each period, and its stage is the time since that emission over `T`.
(4) At the emission of either unit the emitter has completed its period
and the other stands at the share of the period since its own emission,
so both writes read the distance `d`, and the weight of two equal periods
is one. A relation moved twice toward one goal rests at it. (5) That is
the rule of the exchange, with the second statement of Proposition 49.
(6) On a gap the heights `h` follow `dh / dt = -R K h`, with `R` the rates
and `K` the unit matrix plus the Laplacian of the relations. Heights that
all equal one fall there at least as fast as `exp(-r t)` with `r` the
least rate, and the flow keeps the order of two sets of heights, so each
flow shrinks the largest distance between two sets of heights. The
cycle of flows and rises then has one fixed set of heights. (7) Each
unit is alone, so it emits when its own time since its last emission is
one. Its rate is `g ** j` times its rate after its emission once `j` of
its pairs have emitted. For two units that gives two linear equations
in two gaps, and on a complete medium `m` equations whose differences
give the gaps.

**What the proposition leaves open.** The equations of the sixth
statement are as many as their unknowns. Nothing proves that they have a
solution, or one only, or that the law comes to a solution that it
admits. The cases below show several admitted solutions for one cut,
order and rates.

**What stays supplied.** The parameter itself: the memory of a unit
holds instants of it, and outside a settled medium the stage, the ratio
of two periods and the gate read its durations. The medium, which
carries the exchange and the write. The rise, the quarter of the gate
and the band.

**Solved on cases.** The [tests](../tests/operators/test_floor_unit_times.py)
hold each.

- *Two units alone.* A pair of the exact model at `kappa = 0.1` and a
  share of 0.1, with the rates one and 0.93, comes from two starts to
  the lag 0.526126 and to 1.000731 times `G`, the values of the seventh
  statement at `u = 0.93 g`, within `1e-10`. The start decides nothing
  there: `0.93 g` is the one place of the lattice of the pair between
  `1/g` and `g`.
- *A ring cut in two.* On the ring of 12 units at `kappa = 0.3`, a run
  ended with an arc of nine units and an arc of three. From that cut,
  that order and the whole steps of the twelve rates, the equations
  give the gaps 0.3337 and 0.6663 of a period and 1.1110 times `G`. The
  first form of the exact model, prepared in that state, holds it for
  forty cycles within `1e-9`, with no refusal.
- *A relation that holds a lag.* On the complete medium of 12 units at
  `kappa = 0.1`, a run ended in three parts of seven, four and one
  units. The equations give the gaps 0.6061, 0.2892 and 0.1047 of a
  period. In the exact model prepared there, the unit alone holds 0.5814
  of the full conductance with each of the seven units that emit 0.1047
  of a period after it, which is `1 - 4 d`, and the 32 other pairs
  between two parts stand a quarter apart or more and hold none.
- *Another solution.* For the ring above the equations have a second
  admitted solution, with the gaps 0.2044 and 0.7956 and a relation
  between the two arcs. The exact model prepared there leaves it.

<a id="floor-rule-time-seen"></a>
## Seen before the declared runs

Two things were read before the reading below was declared.

**A pilot of 2026-12-07.** Twenty runs of ten cells of the grids, from
the seeds 0 and 1, which the declared reading does not use, on the
[second form](../tests/operators/_floor_fast_model.py) of the exact
model. Three end as one set, 15 are settled in two to seven parts, and
two are not settled.

- In the 15 settled runs every interval of a unit lies within `1e-11`
  of one period, no unit refuses, the gaps of the run solve the
  equations of the sixth statement within `1e-12` of the level, and
  every pair between two parts holds `kappa max(0, 1 - 4 d)` within
  `1e-10` of `kappa`.
- Two cells end settled with one cut from both starts, and with the same
  gaps to twelve digits. Five end settled with two cuts.
- From 17 guesses for each run the equations give 21 other admitted
  solutions over the 15 runs. The exact model, prepared at each and
  followed for 300 cycles, holds none: nine end with another count of
  parts, and 12 keep the cut and move their gaps by 0.08 to 0.58 of a
  period.
- The two runs that are not settled are those of the complete medium of
  24 units at `kappa = 0.1` with stepped rates: fourteen units and a set
  of ten whose groupings change from one instant to the next. The
  intervals of a unit run from 0.66 to 1.61 of their mean, and the
  counts of two units stay within two of each other over 1,666
  emissions.

**The parts and the rates of the reading of the rates.** That
[reading](FLOOR_RATES.md#floor-rule-rates-outcome) recorded, for every
run, its parts, the rhythm of every unit and the lowest rate of every
unit over the stretch, and no instant. On the pairs of the medium 945
runs end in several parts, and 555 of them share their cut with another
start of their cell, in 146 groups of two to six starts over 118 cells.
In 103 of those groups the starts share the lowest rates and the rhythm
to nine digits. In 30 they share the lowest rates and not the rhythm, 22
of them on the complete medium of 24 units and seven on that of 12. In
13 the lowest rates differ, and the rhythm with them.

<a id="floor-rule-time-reading"></a>
## The reading, declared before any run

**The table.** The 555 runs above: the runs of the reading of the rates,
on the pairs of the medium, whose cut of several parts another start of
the cell shares. They are the runs that can show two starts with one cut
and different lags, and no other run can. Each is made again on the
second form of the exact model, which returns the numbers of the first,
through the twelve windows of its grid and then over its stretch of 300
events for each unit, whose instants are read.

**What a run records.** Its cut over the stretch, the rhythm of every
unit, the largest spread of the intervals of a unit over their mean, and
the *slack* of its counts: the largest range, over the stretch, of the
difference between the counts of two units. A run is *settled* when its
emitters repeat with a cycle in which every unit emits once and every
interval of a unit lies within `1e-9` of one period. It *emits as one*
when it has one part, and it is *moving* otherwise. A settled run also
records the order of its parts, its gaps, the lag of every unit, the
rate of every unit after its emission and the relation of every pair.

For a settled run the equations of the sixth statement are then solved
from eight drawn guesses and from equal gaps. Every solution that is not
that of the run is recorded with whether the law admits it. The exact
model is prepared at each admitted one and followed for 300 cycles: the
solution is *held* when the model ends settled with the same cut and
gaps.

| Regularity | Criterion |
| --- | --- |
| T1. The law of a settled medium | In every settled run the gaps of the run solve the equations of the sixth statement within `1e-9` of the level, and the law admits them. |
| T2. What a relation reads | In every settled run every pair between two parts holds `kappa max(0, 1 - 4 d)` within `1e-6` of `kappa`. |
| T3. One cut, one set of lags | The settled runs of a cell that share a cut have the lags of all their units within `1e-6` of a period of each other, in at least nine groups in ten. |

Recorded with no criterion: how many runs are settled, emit as one or
are moving, by medium, `kappa`, share and kind of rates; the slack of
the counts by kind of run and the spread of the intervals in a moving
run; the largest misses of T1 and T2; the pairs between parts that hold
no relation and the shares that the others hold; the rhythm over `G`;
the cuts whose starts rest at several places of the rates, and whether
the starts that share a cut and those rates share their lags; and the
other solutions: how many, how many admitted, how many held, and where
the model goes from the others.

**How the reading is decided.** T1 and T2 check the proposition on the
declared runs. If either fails, the law of a settled medium is not the
one written here, the failing statement is named, and the third outcome
of the [program](RESEARCH_PROGRAM.md#research-current-question) holds.
If both hold and T3 holds, the first outcome holds: the lags of a
settled medium are the same from every start that cuts it the same way.
If both hold and T3 fails, the second holds: the lags stay with the
start, and the starts that share a cut and the rates say whether the
rates carry them. How many runs settle is reported apart. For a moving
run neither outcome is claimed: its counts are read through their slack
and nothing else is derived for it.

**Stated before the runs.**

- T1 and T2 are expected to hold in every settled run, as in the 15 of
  the pilot. The pilot has no settled run at a share of 0.01, where a
  relation moves by a hundredth at each write, so T2 is not known there.
- About three runs of the table in four are expected to be settled. The
  complete medium of 24 units is expected to be moving in most of its
  runs, and that of 12 units in part of them: those are the groups whose
  starts share the lowest rates and not the rhythm.
- T3 is expected to stand near its bar and to fail by a narrow margin.
  If the 30 groups whose rhythm moves are moving runs, 116 groups are
  left, and in 103 of them the starts share the rhythm: 89 in a hundred.
  So the second outcome is expected, with the lags carried by the
  rates: the starts that share a cut and the rates are expected to
  share their lags in every group.
- Other admitted solutions are expected for most settled runs, and none
  is expected to be held.
- The slack is one in a settled run, by the definition. In a moving run
  it is expected to be two or a little more.
- Not known: how many runs settle; whether a medium of few pairs has a
  moving run in the table; the largest slack; whether two starts share
  a cut and the rates with different lags, which would be two held
  solutions.

**The duration.** Measured before launching, on runs from starts outside
the table with six workers: 17 seconds for a run of 12 units, 32 to 41
for 20 and 24 units, and 85 to 90 for 40 units. The table is 18,000
seconds of such runs, estimated at 35 to 50 minutes with eleven workers.

<a id="floor-rule-time-outcome"></a>
## The outcome of the reading

The 555 runs were made once, on 2026-12-07, in 38 minutes with eleven
workers. None broke. They were read once. Of them 393 are settled and 162
are moving. None emits as one, since every run of the table has several
parts.

| Regularity | Outcome |
| --- | --- |
| T1. The law of a settled medium | 393 of the 393 settled runs. Holds. The largest miss is `4e-12` of the level. |
| T2. What a relation reads | 393 of 393. Holds. The largest miss is `7e-11` of `kappa`. |
| T3. One cut, one set of lags | 103 groups of 111, where nine in ten are 100. Holds. |

**The first outcome holds.** In a settled medium the gaps solve the law
written in counts and stages, a relation between two parts holds their
lag, and the starts that cut a medium the same way share their lags, in
103 groups of 111. The counts of a settled medium are then its time, up
to one scale. T3 clears its bar by three groups. In the eight groups
that fail it the starts rest at other places of their rates.

How many runs settle is reported apart: 393 of 555. For the 162 moving
runs neither outcome is claimed.

**Recorded.**

| Medium | Runs | Settled | Moving | Groups that share a cut | Groups with the same lags |
| --- | --- | --- | --- | --- | --- |
| Complete medium of 12 units | 128 | 99 | 29 | 23 | 23 |
| Complete medium of 24 units | 131 | 0 | 131 | 0 | 0 |
| Ring of 12 units | 88 | 88 | 0 | 25 | 22 |
| Ring of 24 units | 62 | 60 | 2 | 20 | 17 |
| Regular medium of 20 units | 113 | 113 | 0 | 30 | 28 |
| Regular medium of 40 units | 33 | 33 | 0 | 13 | 13 |

- *By parameter.* A run is settled in 282 runs of 359 at `kappa = 0.1`
  and in 111 of 196 at 0.3, in 104 of 143, 119 of 175 and 170 of 237 at
  the shares 1, 0.1 and 0.01, and in 125 of 219 with stepped rates and
  268 of 336 with drawn ones.
- *The parts of a settled run.* Two in 158 runs, three in 84, four in
  56, five to seven in 76 and eight to 13 in 19. Every interval of a
  unit lies within `5e-11` of one period.
- *The slack of the counts.* One in every settled run and in 136 moving
  runs, and two in the 26 others, all of the complete medium of 24
  units. In a moving run the intervals of a unit spread by `2e-6` to
  0.96 of their mean, 0.044 in the median.
- *The pairs between two parts.* Of 5,960 such pairs 5,252 hold no
  relation. The others hold 0.002 to 0.91 of the full conductance, 0.29
  in the median. At `kappa = 0.1` 653 pairs of 4,049 hold a relation,
  and the closest two related units stand 0.023 of a period apart. At
  `kappa = 0.3` 55 of 1,911 hold one, a fifth of the full conductance at
  most, so no two related units of two parts stand closer than 0.20 of a
  period.
- *The rhythm over `G`.* Between 1.015 and 1.176 in the settled runs,
  with a median of 1.045.
- *The places of the rates.* In nine of the 111 groups the starts rest
  at several places of their rates. The starts that share a cut and the
  rates share their lags in 109 groups of 109.
- *The other solutions.* The equations give 693 other solutions, in 338
  of the 393 settled runs, and the law admits 486 of them, in 289 runs.
  By the declared criterion the exact model holds 14 of those through
  300 cycles. From the others it ends at the gaps of the run in 122 and
  with another count of parts in 146. In 204 it keeps the count of
  parts of the run: in 200 it has not come to rest after the 300
  cycles, and in four it rests with other gaps.

**Against what was stated before the runs.**

- T1 and T2 hold in every settled run, as expected. T2 holds at a share
  of 0.01 as well, in its 170 settled runs, where it was not known.
- About three runs in four were expected to settle, and 71 in a hundred
  do. The complete medium of 24 units is moving in all its 131 runs and
  that of 12 units in 29 of 128, as expected. Two runs of the ring of 24
  units are moving, which was not known.
- T3 was expected to fail by a narrow margin, and it holds by a narrow
  one. The groups that share their lags are the 103 expected. The
  settled groups are 111 and not 116: 35 groups hold no two settled
  starts, where 30 were counted from the rhythms. The second outcome
  was expected and the first holds. What was stated of the rates holds:
  the starts that share a cut and the rates share their lags in every
  group.
- Other admitted solutions were expected for most settled runs, and 289
  of 393 have one. None was expected to be held, and 14 are by the
  declared criterion. That expectation failed as declared, and what was
  read after the runs is stated below.
- The slack of a moving run was expected to be two or a little more. It
  is one in 136 moving runs of 162 and two in the others.
- What was not known. 393 runs settle. A medium of few pairs has moving
  runs in the table, two. The largest slack is two. No two starts share
  a cut and the rates with different lags.

**Read after the runs.** None of this was declared.

- *The 14 solutions that were held.* Followed for up to 8,000 cycles,
  none stays: the exact model ends at the gaps of the run from eight of
  them and with another count of parts from six. Thirteen of the 14 are
  at a share of 0.01, where a relation moves by a hundredth at each
  write, and 300 cycles were too few to tell. So none of the 486 other
  admitted solutions is known to be held: the model had left 272 of
  them within 300 cycles and these 14 within 8,000, and from 200 it had
  not come to rest.
- *Where a left solution goes.* It depends on the last digits of the
  prepared state. Followed again from gaps solved anew, the four
  solutions that rested with other gaps end in another cut of as many
  parts in three cases and at the gaps of the run in one. A
  [test](../tests/operators/test_floor_unit_times.py) holds a solution
  that ends as one set or at the gaps of the run by that rounding.
- *The places of the rates.* Where the starts of a cut rest at several
  places, the places differ by whole steps of two to ten units, with
  the order of emission kept, and the lags differ by `6e-7` of a period
  to 0.49.
- *The moving runs.* 154 of the 162 hold refusals through the stretch:
  the 131 of the complete medium of 24 units and 23 of that of 12. A
  unit that refuses holds its own period, so those runs stand outside
  the settled medium of the proposition by its definition. Six runs of
  the complete medium of 12 units at a share of 0.01 take turns with no
  refusal and with intervals within `3e-5` of each other: they had not
  come to rest. The two runs of the ring of 24 units hold no refusal,
  and their emitters do not repeat.
- *Parts with no relation.* In 175 of the 393 settled runs no two parts
  hold a relation: 85 of 282 at `kappa = 0.1` and 90 of 111 at 0.3. The
  flow then joins no two parts, and what one part has of another are
  the steps of its rates at their emissions.

**What this decides.** A settled medium has a time of its own: the
counts of its emissions. Every unit reads it on itself, as its count
and its stage. Two units compare it through their lag, which a relation
between them holds without its sign while they stand within a quarter
of a period, and which their rates hold as an order: which of the two
has emitted since the other. The law of the settled medium relates
those lags and the own time of each unit in a period, and its parameter
appears in neither. On the declared runs the lags are those that the
cut and the place of the rates fix, from every start.

What stays supplied. The parameter outside a settled medium: 162 runs
of the table are moving, 154 of them with units that refuse the period,
and there the memory reads durations of the parameter. The scale of a
period against anything outside the medium: two media that share no
pair have no rule that compares their counts. And which solution of
its equations a medium comes to: the law admits others, the exact model
is not known to hold any of them, and nothing proves which one a medium
holds.

What the outcome hands on. To time (E3): a duration is a count on a
settled medium, and two parts compare theirs through a lag. To nearness
(E4): a relation between two parts reads the distance of two lags on
one circle, and 88 pairs between parts in a hundred hold nothing, so
the relations of a settled medium place its parts on a circle and give
no other distance. To the bound (E5): in 175 settled runs no relation joins
two parts, so the flow carries nothing between them and what passes
does so at emissions, which is the first place of the set where a
passage can take a time. To identity (E2): the cut and the place of the
rates tell one settled organization from another.

Limits. The table holds the 555 runs whose cut another start shares.
The 390 runs of several parts whose cut is that of one start were not
made again, so the share of settled runs is that of the table. Six
media of 12 to 40 units, one rise, the exchange on the pairs, no gate
of the grammar. The equations are solved from nine guesses, which need
not find every solution, and a solution is followed for 300 cycles in
the declared runs and for up to 8,000 after them.

<a id="floor-rule-passage"></a>
## The passage of a difference through a settled medium

The [record](CHAIN_PROGRESS.md#chain-board) holds the wall of the bound:
the wave opens a whole set at one instant, and the flow reaches every
related unit at once. A settled medium counts time in its periods, and
in 175 declared settled runs of 393 no relation joins two parts. This
section derives how a difference between two runs passes from one part
to another there, and how long it takes.

**Three definitions.** In a settled medium two parts are *related* when
a pair of the medium between them holds a relation, and the parts that
such pairs join make a *related set*. A *passage* from a part to another
is the time from an emission of the first to the first emission of the
second that a difference carried by it can move. A solution of the
equations of a settled medium is *held* when every small difference
dies there.

**Proposition 51 (the passage of a difference through a settled
medium).** Take a settled medium under the exchange on the pairs, and a
second run of it that is close and makes the same emissions in the same
order.

1. *The exchange carries no difference of its own.* The two runs hold
   the same rates at every event, so
   [Proposition 47](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-difference)
   passes a difference through the law with the exchange as it stands,
   with the rates of each gap. Its sixth statement changes: a set that
   holds no relation outside it no longer holds a delay of its own,
   since the emissions of the units that it has a pair with step its
   rates.
2. *Inside a related set, at once.* The flow joins the forms of the
   units of a related set and of no other. A difference of the forms of
   one part moves every form of its related set after any time, however
   short, and with it the next emission of each of its parts.
3. *Between two related sets, at an emission.* Outside its related set
   a difference moves nothing until a part that differs emits. That
   emission steps, at its instant, the rate of every unit that has a
   pair with it, and the related sets of those units differ from that
   instant on.
4. *The least time.* Two parts that share a pair and hold no relation
   emit a quarter of a period apart or more, by the fourth statement of
   Proposition 50. So in a settled medium none of whose parts is
   related to another, every passage takes a quarter of a period or
   more, and three quarters at most between two parts that share a
   pair. A difference then reaches a part that `k` pairs between parts
   separate from it no sooner than `k` quarters of a period after the
   first emission that carries it. Where two parts are related, no
   passage between them has a least time.
5. *What passes.* A unit alone that has `p` pairs with the part that
   emits, and that emits before any other of its pairs does, moves its
   emission by `1 - g ** -p` of the move of that emission. One pair
   passes 0.074 of a move.
6. *Parts alone on a complete medium.* Let the parts of a complete
   medium of `n` units hold no relation with each other. A difference
   of their gaps is multiplied by `g ** -n` in each period: by 0.858 for
   two units and by 0.399 for twelve. After a delay of one of two units
   alone, the delays of the emissions that follow are the sums of the
   powers of `-1/g`, and the two end with one delay, `g / (1 + g)` of
   the first.

*Proof.* (1) By the second statement of Proposition 49 a rate is a
function of counts of emissions, which the two runs share at every
event. A set delayed against the units that it has a pair with meets
their emissions at other stages of its own cycle, so its rates step at
other moments of it. (2) The form row of a unit holds its form and the
forms of the units related to it, so the flow of a medium is that of
its related sets, each alone. The flow of a connected set over any
positive time has no zero entry, and the level of a unit reads the
forms that its row holds. (3) Beside the flow, an emission acts through
the wave, the write and the exchange. The wave lowers the outflow of
the units related to the emitter. The write reads the stages and the
periods of the two units of a pair, which a difference of forms moves
only once one of them has emitted, and a pair that stands more than a
quarter apart is written none. The exchange steps every unit that has a
pair with the emitter, at the instant of the emission. Only the
exchange acts outside the related set of the emitter. (4) A pair of the
medium that holds no relation has its two units a quarter of a period
apart or more, so the next emission of one comes between a quarter and
three quarters of a period after an emission of the other. With no two
parts related, a part differs only from an emission of a part that
shares a pair with it, and the bound adds along a chain of such parts.
Inside a related set the second statement gives no least time. (5) A
unit alone emits when its own time since its last emission is one. An
emission that comes later by `delta` leaves the unit at its rate
`r` for that long in place of `g ** p r`, and the unit makes up the own
time that it lacks at `g ** p r`. (6) Every unit of a part of a
complete medium has as many pairs with another part as that part has
units, so an emission of another part multiplies all its rates by one
factor. That is a change of its clock, by the fifth statement of
Proposition 49, and a part at rest then emits whenever its own time
since its last emission reaches one fixed amount. Write `N_j` for the
number of units that have emitted up to the gap `j`. The own time of
the part that closes the gap `j + m - 1`, with `m` the number of parts,
is the sum of `g ** (N_(j+q) - N_j)` times the gap `j + q` over `q`
from zero to `m - 1`. With `u_j` the difference of the gap `j` times
`g ** N_j`, those sums give `u_j + ... + u_(j+m-1) = 0` for every `j`,
so `u_(j+m) = u_j`: a difference of a gap is `g ** -n` times what it
was one period before. For two units the difference of a gap is `-1/g`
times that of the gap before, and the delays add them up.

**What the proposition leaves open.** Whether a small difference dies
at the solution that a medium comes to. The sixth statement proves it
for the gaps of parts alone on a complete medium, and nothing proves it
elsewhere. What makes it grow at the other admitted solutions is not
derived either.

**The premise that a bound would need.** A least time for every passage
needs that no relation joins two parts that do not emit as one, or a
relation that carries with a delay. The law has neither: its write
relates two units up to a quarter of a period apart, and its flow acts
at once. And the least time of the fourth statement is counted from
emission to emission. The step of a rate crosses a pair at the instant
of the emission, and the supplied medium says which units have a pair.

**Solved on cases.** The [tests](../tests/operators/test_floor_settled_passage.py)
hold each, on the exact model prepared in a settled state.

- *Two units alone.* With one unit moved after its emission, the
  emission that the other makes before it stays where it was, to the
  last digit. The emissions that follow move by the sums of the powers
  of `-1/g` times the first move, within `1e-9`, and the passage of
  Proposition 47 carries the same moves within two parts in a thousand.
- *Three units alone on a complete medium,* a third of a period apart.
  A small difference shrinks by `g ** -3`, 0.795, in each period.
- *A complete medium of 12 units in two parts,* of five and of seven
  units, with no relation between them. A small difference shrinks by
  0.399 in each period. A part moved leaves the next emission of the
  other where it was, and reaches it after its own next emission, 0.585
  or 0.415 of a period on, with 0.318 or 0.415 of its own move: one
  less `g` to minus five and to minus seven.
- *A ring of 12 units in two arcs* that hold no relation. An arc moved
  reaches the other 0.334 or 0.666 of a period after its own next
  emission, and not before.
- *A relation between two parts.* On the complete medium of 12 units in
  three parts, the unit that emits alone, once moved, moves the
  emission that the seven units related to it make a tenth of a period
  later, and the four others from that emission on.
- *A solution that is held and one that is not.* On the ring, a small
  difference shrinks by 0.933 in each period at the solution of the
  run, and more than doubles in each period at the other admitted
  solution, which the medium leaves by itself after a few tens of
  cycles.

<a id="floor-rule-passage-seen"></a>
## Seen before the declared reading of the passages

A pilot of 2026-12-07: 15 settled runs of eight cells, from the seeds 0
and 1, which no declared table uses, each prepared in the state that
the reading of the lags stores. The forms of each of their 48 parts
were moved in turn, which gives 146 passages.

- No emission moves before its part can differ. The passage of
  Proposition 47 gives every move of the twins.
- In the six runs none of whose parts is related to another, every
  passage takes 0.334 to 0.666 of a period.
- Inside a related set a passage comes as soon as 0.105 of a period
  after the difference. Between two related sets four passages of 94
  take less than a quarter of a period. In 19 cases the first emission
  that could move does so by less than can be read, and five passages
  do not arrive within the cycles followed.
- A small difference dies at the solution of each of the 15 runs: it
  is multiplied by 0.40 to 0.97 in a period, 0.93 in the median. It
  grows at each of their 20 other admitted solutions, by 1.12 to 14 in
  a period, 2.3 in the median.
- A first form of the growth read a difference after the medium had
  left the solution at which it was prepared, and gave six of those
  other solutions as places where a difference dies. The growth is now
  read only while the medium stays in its state.

<a id="floor-rule-passage-reading"></a>
## The reading of the passages, declared before any run

**The table.** The 393 settled runs of the
[reading of the lags](#floor-rule-time-outcome). Each is prepared in
the state that that reading stored for it: its order, its gaps and the
rates of its units after their emissions. No run is made again through
its windows. That is 1,449 parts to move, 5,916 passages and 486 other
admitted solutions.

**What is read on a run.** Each of its parts in turn is moved: just
after the part has emitted, the forms of its units are lowered by a
thousandth of their height above the sink, and the medium and that twin
are followed over four cycles. An emission *moves* when its instant in
the twin differs by more than `1e-12` of a period. The third statement
of Proposition 51 gives, for every other part, the instant from which
it can differ. A small difference of the forms, drawn once, is then
carried by the passage of Proposition 47 over 160 cycles, and its
growth over a period is read after the first 60, while the medium stays
within `1e-7` of a period of its gaps. The same growth is read at each
other admitted solution that the reading of the lags stored for the
run, prepared in the same way.

| Regularity | Criterion |
| --- | --- |
| U1. Nothing moves before it can | In every run, and for every part moved, no emission of another part moves before the instant from which that part can differ. |
| U2. The least time | In every run none of whose parts is related to another, every passage takes a quarter of a period or more. |
| U3. A difference dies | In every run a small difference shrinks over a period at the solution of the run. |
| U4. The other solutions | At the other admitted solutions a small difference grows over a period, in at least nine in ten. |

Recorded with no criterion: the twins that emit in another order;
whether the passage gives every move of the twins; the passages that do
not arrive in four cycles and the parts that move after they can; the
passages inside a related set and between two related sets, with their
least time and those under a quarter of a period; the share of a move
that passes to a part with a pair; the factor of a small difference
over a period, at the solutions of the runs and at the others; and the
other solutions where it dies, with whether the exact model held them.

**How the reading is decided.** U1 and U2 check the first four
statements of the proposition on the declared runs. If both hold, a
passage has a least time where the parts hold no relation: the first
outcome of the [program](RESEARCH_PROGRAM.md#research-current-question)
holds if no settled run holds two related parts, and the second
otherwise, with the least time read through a relation reported. If
either fails, a difference passes in a way that the proposition does
not name, which is reported as found, and the third outcome holds if a
passage with no relation takes less than a quarter of a period. U3 and
U4 answer the second part of the question: if both hold, the solution
that a run reached is the one at which a small difference dies, on the
declared runs.

**Stated before the runs.**

- U1, U2 and U3 are expected to hold in every run. U2 follows from U1
  and from the relations that the reading of the lags found, so it is
  read as a check.
- The second outcome is expected: 218 of the 393 runs hold two related
  parts, and passages under a quarter of a period are expected among
  them.
- U4 is expected to hold in more than nine in ten, and not in all: the
  reading of the lags stored other solutions that the law admits by a
  small margin.
- The factor of a small difference is expected near 0.93 in the median,
  and at 0.399 in the runs of the complete medium of 12 units cut in two
  parts with no relation.
- Not known: the least time of a passage through a relation; how many
  twins emit in another order; whether a difference fails to die in
  some settled run; the largest factor of a run.

**The duration.** Measured before launching on the 15 runs of the
pilot: half a second to four seconds for a run. The table is estimated
at one to three minutes with eleven workers.

<a id="floor-rule-passage-outcome"></a>
## The outcome of the reading of the passages

The 393 runs were read once, on 2026-12-07, in one minute and 20
seconds with eleven workers. None broke.

| Regularity | Outcome |
| --- | --- |
| U1. Nothing moves before it can | 393 runs of 393. Holds. |
| U2. The least time | The 175 runs none of whose parts is related to another. Holds: their shortest passage takes 0.256 of a period. |
| U3. A difference dies | 393 of 393. Holds: a small difference is multiplied by 0.399 to 0.992 in a period. |
| U4. The other solutions | 485 of the 485 that were read. Holds: it is multiplied by 1.017 to 60 in a period. |

**The second outcome holds.** A passage has a least time, a quarter of
a period, only where the two parts hold no relation. That is the case
of every passage of 175 settled runs. The 218 other runs hold related
parts. Inside a related set a passage comes as soon as 0.014 of a
period after the difference, and between two related sets 93 passages
of 3,964 take less than a quarter of a period.

**The solution that a run reached is the one at which a small
difference dies.** It dies at the solution of each of the 393 runs and
grows at each of the 485 other admitted solutions that were read.

**Recorded.**

- *The twins.* Of the 1,449 twins three emit in another order, and
  their 30 passages are not read. The passage of Proposition 47 gives
  every move of the twins in 386 runs of 393.
- *Arrivals.* Of the 5,886 passages read, 108 do not arrive within the
  four cycles. In 877 cases the first emission that can move does so by
  less than `1e-12` of a period.
- *The runs none of whose parts is related to another.* 70 of the 99 of
  the complete medium of 12 units, 34 of 88 and 27 of 60 of the rings
  of 12 and of 24 units, and 42 of 113 and 2 of 33 of the regular media
  of 20 and of 40 units. Their passages take 0.256 to 2.36 periods,
  0.548 in the median.
- *Through a relation.* Inside a related set a passage takes 0.014
  periods at least and 0.786 in the median. Between two related sets
  93 passages of 3,964 take less than a quarter of a period.
- *What passes.* To a part that shares a pair with the part moved, in
  the runs with no relation between parts, the first move is
  `3e-12` to 0.569 of the move of that part, 0.078 in the median.
- *The factor of a small difference over a period.* 0.399 to 0.992 at
  the solutions of the runs, 0.921 in the median. 1.017 to 60 at the
  other admitted solutions, 1.27 in the median. One other solution was
  not read: the medium left it within three cycles. At no other
  solution does a difference die.

**Against what was stated before the runs.**

- U1, U2 and U3 hold in every run, and the second outcome holds, as
  expected. Passages under a quarter of a period are found among the
  related parts, as expected.
- U4 was expected to hold in more than nine in ten and not in all. It
  holds at all 485 solutions read, so that part failed: no other
  solution that the law admits by a small margin lets a difference die.
- The factor was expected near 0.93 in the median and is 0.92. Its
  least value is the 0.399 expected for the complete medium of 12 units
  cut in two parts with no relation.
- What was not known. The least passage through a relation takes 0.014
  of a period. Three twins emit in another order. A small difference
  dies in every settled run, and the largest factor of a run is 0.992.

**Read after the runs.** None of this was declared.

- *The factor by what the parts hold.* In the 175 runs with no relation
  between parts it is 0.399 to 0.932, 0.810 in the median. In the 218
  with related parts it is 0.727 to 0.992, 0.963 in the median, and
  0.975 at a share of 0.01. A difference falls by `e` in 1.1 to 125
  periods, 12 in the median.
- *The complete medium.* In all 70 runs of the complete medium of 12
  units whose parts hold no relation, 66 cut in two parts and four in
  three, the factor is `g ** -12` within `1e-4`, which is the sixth
  statement of Proposition 51.
- *The passages.* The runs with no relation between parts hold 672
  passages. Inside a related set 331 passages of 1,142 take less than a
  quarter of a period, and between two related sets the shortest takes
  0.032.
- *What passes.* The shares that pass to a part with a pair gather at
  0.074, 0.142, 0.318 and 0.415: one less `g` to minus one, two, five
  and seven, the fifth statement for as many pairs. In 44 passages of
  540 less than a thousandth passes.
- *The solutions held through 300 cycles.* At the 14 other solutions
  that the [reading of the lags](#floor-rule-time-outcome) found held
  through 300 cycles, a difference grows by 1.017 to 1.05 in a period.
  A difference of rounding then needs six hundred to two thousand
  periods to reach a thousandth of a period, which is why the exact
  model held them through 300 cycles and left them within 8,000.
- *Where the passage does not give the twin.* Seven runs of the regular
  media with related parts, with gaps as short as 0.003 of a period.
  Not examined.
- *The twins that emit in another order.* The three are of one cell,
  a regular medium of 40 units in 11 parts whose shortest gap is 0.0004
  of a period, less than the move of the twin.
- *A late arrival.* One passage of the 672 with no relation takes more
  than three quarters of a period: the emission that could move first
  did so by less than can be read.

<a id="floor-rule-passage-narrowed"></a>
**The fourth statement, narrowed after its declaration.** It was
declared with three quarters of a period at most for every passage of a
settled medium none of whose parts is related. What its proof gives is
that bound between two parts that share a pair, and a part that `k`
pairs separate is reached no sooner than `k` quarters, with no bound
above. The statement carries that scope since the reading of
2026-12-07, and a review of the line recorded the change here on
2026-12-09.

**What this decides.** In a settled medium a difference passes in two
ways. Inside a related set the flow passes it at once. Between two
related sets it passes at an emission, through the step of the rates,
and where no two parts are related each passage takes a quarter of a
period or more: there a difference crosses at most four parts in a
period. The quarter is the quarter turn of the gate of the write, read
as a time. A settled medium also holds its state: a small difference
dies there, in twelve periods in the median, and it grows at every
other solution of the same equations that the law admits.

What stays supplied. The medium, whose pairs say which units an
emission steps, at its instant and whatever lies between them. The
premise that a bound for every passage would need: that no relation
join two parts that do not emit as one, or that a relation carry with
a delay. And the proof that a small difference dies where the law
comes to rest, which holds for parts alone on a complete medium and is
read elsewhere.

What the outcome hands on. To the bound (E5): a least time of a quarter
of a period for a passage, where the parts hold no relation, and none
through a relation. To identity (E2): a settled organization answers a
small perturbation by coming back, and the solution that the law holds
is the one that does. To objects (E6): parts that hold no relation are
joined only by the steps of their rates, at emissions, with a share of
a move that falls at each passage. To nearness (E4): the passages
between parts give a count of parts between two parts, which the
supplied pairs fix.

Limits. The 393 settled runs of one table, on six media of 12 to 40
units, with the exchange on the pairs. A twin moves the forms of one
part by a thousandth and is followed over four cycles, so a move under
`1e-12` of a period is not read. The growth is that of one drawn
difference, read over at most 160 cycles. The map of a settled medium
has corners, so that growth is not an eigenvalue of one matrix.

<a id="floor-rule-time-engine"></a>
## Two units that take turns in the research law

`run_floor_resonance` executes the exchange with the registered
Expansion, Coherence and Silence, under the live grammar
([rates](FLOOR_RATES.md#floor-rule-rates-engine)). The
[tests](../tests/operators/test_floor_rate_exchange_engine.py) prepare
two units on the turn of the seventh statement of Proposition 50. The
first has just emitted, at a rate `u` times that of the second after its
own emission. The second stands a share `1 - lambda` of a period after
its emission, one step above its rate, with `lambda` the lag of the
statement.

For `u = 0.98` and for `u = 1` the law emits ten times, each unit alone,
at the instants that the lags 0.368 and one half give, within `1e-6`. It
writes no relation and refuses no period. Each emission executes the
stages of one step, Silence for the emitter and Expansion and Coherence
for the other unit, and the rates end where they began.

Run twice at `u = 0.98`, the second time with the first unit a share
of its turn down its fall, the law holds the fifth and sixth statements
of [Proposition 51](#floor-rule-passage). The emission that the second
unit makes before the first one emits again stays where it was, within
`1e-7`. Every later emission moves by the sums of the powers of `-1/g`
times the first move, within `1e-6`, and the second unit by 0.074 of
it.

Limits. Two units and six to ten emissions. The law is prepared on the
turn and is not shown to come to it, which the exact model does from two
starts. No settled medium of several units was run in the research law.
