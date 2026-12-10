# The frequencies of the answers of the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

A push on the rate of a unit
[comes from outside the law](FLOOR_CURRENTS.md#floor-rule-pushes), so
nothing in the medium fixes the instant of its period at which the push
falls. A reader that knows the medium and the push, and not that
instant, cannot follow the run. This chapter asks what such a reader can
tell. It prepares one medium and one push, lets the instant vary, and
reads how often each answer is found. It derives where an answer can
change and what a grid of instants tells of the frequencies, and
declares a reading of a torus, with its
[outcome](#floor-rule-instants-outcome). It answers to obligation E9 of
the [generative chain](EMERGENT_ONTOLOGY.md#generative-chain). The
[tests](../tests/operators/test_floor_push_instants.py) use
[exact models](../tests/operators/_floor_push_instants.py), and no engine
code runs in them.

<a id="floor-rule-instants"></a>
## The answers of a medium over the instants of a push

**Definitions.** A medium is prepared at rest: it emits as one, or it is
settled in parts that emit in turn
([Proposition 50](FLOOR_TIME.md#floor-rule-time)). The *instant* of a
push is the share of the period that has gone by, when the push falls,
since the last emission of a stated part: a number from 0 to 1. The *run
from an instant* is the run of the law from the state of the medium at
that instant, with the rate pushed. Its *answer* is the state in which
that run rests. For a settled medium it is read as the cut at rest and,
for every unit, the whole steps between its rate just after its own
emission at rest and that rate before the push. Within a period the
rate of a unit moves by the steps of its pairs and comes back, and just
after its own emission it is one number that no instant of reading
enters. For a medium that emits as one the answer is the whole turns
that go around the unit. A run that does not rest within the rounds
followed gives one answer of its own.

A run *meets a tie* where a reading of the law stands at its threshold:
a unit that an emission leaves exactly at its level, an interval of a
unit exactly at the edge of the gate, or a form that reaches its level
with no slope. A state of rest is *held* when a small difference from it
dies ([Proposition 51](FLOOR_TIME.md#floor-rule-passage)). The
*frequency* of an answer is the length of the instants that give it, the
period being one. That is a premise on the push: it falls in one stretch
of the period as often as in another of the same length, as a push with
no relation to the medium does.

**Proposition 57 (the answers of a medium over the instants of a push).**

1. *A circle of instants.* A medium at rest stands one period later as
   it stood, with every time moved by one period. A push at an instant
   and one a period later meet the same medium, so the answers of a
   medium to one push are a function on a circle.
2. *An answer holds over a stretch.* If the run from an instant meets no
   tie and rests in a held state, every instant close enough gives the
   same answer, unless the pushed unit emits at that instant. The
   instants of such an answer make open stretches of the circle, up to
   that one instant. An answer changes only at the instant at which the
   pushed unit emits, or at an instant whose run meets a tie, does not
   rest, or rests in a state that is not held.
3. *Bands beside an instant.* Let the runs from a stretch of instants
   beside an instant `s*` share their emitters through cycles of the
   same emitters, in which the difference between two runs grows by
   `lambda > 1` a cycle, and let a run leave those cycles when its
   difference from the run of `s*` reaches a stated size. Then the
   instants whose runs leave at one cycle make a band, and the bands
   fall in width by `1 / lambda` from each cycle to the next and gather
   at `s*`. This holds at first order in the difference.
4. *What a grid of instants tells.* If the instants at which the answer
   changes have no length, the frequency of every answer is the limit of
   its share of evenly spread instants. Where every stretch between two
   neighbours of a grid of `K` instants holds one change at the most,
   the frequency of an answer lies within `1 / (2 K)` of its share of
   the grid for each couple of neighbours that it shares with another
   answer. And if the couples of neighbours that differ grow as `K^d`
   with `d` below one, the share of the instants that lie between two
   neighbours that differ falls as `K^(d - 1)`: a grid leaves that share
   untold, and it tells the rest.

*Proof.* (1) In a settled medium the emitters repeat with the period,
every relation rests, and a rate counts the pairs that have emitted
since its unit did (Proposition 50). So the forms, the relations, the
rates and the memory of every unit come back with the period, and by
the first statement of that proposition the law fixes no origin of
time. A medium that emits as one is the case of one part.

(2) Between two instants of emission of the medium the forms at the
instant of the push depend continuously on that instant, and the push
is one map of the state. A push just before the emission of a part and
one just after it meet the same state once the part has emitted: the
exchange multiplies the rates, and the write reads the period that a
unit took. The part of the pushed unit is the exception. There the gate
compares the interval of that unit with its own period, which the push
has changed in one case and not in the other, so a push that slows the
unit enough makes it refuse a period that it would have taken. Between
two instants of emission the flow is continuous in the state and in the
time. At an
instant of emission with no tie a close state has the same emitters,
in the same order, and the same decisions of the gate. The time of the
emission moves continuously, since the first unit reaches its level
with a slope. The write is continuous in the stages and in the periods,
and the exchange moves the same whole steps, since it reads who emits.
So after any number of instants of emission the state of the run is
continuous in the instant of the push, with the same emitters. The run
rests in a held state: after finitely many emissions it stands so close
to it that a difference dies, and a run close enough then stands within
that reach too. Both end in one state, moved in time. The cut and the
steps are whole, so they are equal.

(3) Where the state at the first of those cycles has a slope in the
instant, the difference from the run of `s*` is `c (s - s*)` at first
order, and `c lambda^n (s - s*)` after `n` cycles. It reaches a size
`delta` at the cycle `n` for `|s - s*|` between
`delta / (|c| lambda^n)` and `delta / (|c| lambda^(n - 1))`, a band of
width `(lambda - 1) delta / (|c| lambda^n)`.

(4) The answer is constant near every instant at which it does not
change. So the function that is one on the instants of an answer and
nothing elsewhere is continuous outside a set with no length. It has an
integral, the frequency, which is the limit of its means over evenly
spread instants. For the bound, the share of the grid gives an answer
half of each stretch around its instants, and a change that lies
anywhere between two neighbours moves at most half a stretch from one
answer to the other. For the last, the instants that lie between two
neighbours that differ are the couples that differ times the stretch
`1 / K`.

**What the proposition leaves open.** Which instants meet a tie, and how
many. Whether the instants of change have a length. The frequencies
themselves: no statement gives one without a run. Why a medium that
emits as one gives the same answer at nearly every instant, which the
reading only observes. And which answer the runs of a band end in: the
third statement gives the widths of the bands, not what each holds.

**Solved on cases.** The
[tests](../tests/operators/test_floor_push_instants.py) hold each, on a
torus of 6 by 6 units.

- *Carried through its emissions.* A settled torus in four parts,
  carried for a period and three tenths, stands as after three tenths:
  the forms and the relations within `1e-9`, the rates equal, and four
  instants of emission more passed. This is the first statement.
- *No push.* At three instants a push of no step leaves the cut, the
  rate of every unit and the rhythm.
- *One step.* A unit of a part of sixteen is slowed by one step. At two
  instants the cut stays, the unit keeps its step, no other rate moves
  and the rhythm stays.
- *Eight steps.* The same unit is sped by eight steps, a quarter of the
  period and five eighths of it after the emission of the first part.
  The medium rests in five parts from the first instant and in six from
  the second, with periods of 0.975 and of 0.982 of the one that it had.
  The unit keeps one step of the eight in both.
- *As one.* On the torus of equal units at `kappa = 0.1` a unit at half
  the rate of the others takes two turns at two instants.
- *Beside a change of the count,* under the slow marker: at a share of a
  tenth a unit pushed to 1.28 of the rate of the others takes one turn
  when the push falls just after the emission, and none an eighth of a
  period later.
- *Bands,* under the slow marker: the third statement on a settled
  torus in two parts, of 30 and of 6 units, at `kappa = 0.1`. In the
  stretch from 0.136 to 0.142 of its period a push of eight steps up on
  its first unit rests in three parts or in six, in bands. Four bands of
  six parts begin at instants found by halving, and the stretches
  between them fall by 0.7275 and by 0.7245. Two runs from neighbouring
  bands share their emitters for 125 instants of emission, the last of
  them through cycles of five parts of 3, 4, 26, 1 and 2 units, in
  which their difference grows by 1.387 a cycle. The products are 1.009
  and 1.005.
- *A grid.* On a stated function of two answers the frequency lies
  within its bounds on four grids. Bands that fall by 0.7 are resolved
  three or four more on each grid four times as fine, so their changes
  grow with a power of the grid that falls toward nothing.

<a id="floor-rule-instants-seen"></a>
## Seen before the declared reading

Everything in this section was read before the reading below was
declared, on media that no declared table uses: the torus of equal
units at `kappa = 0.1`, and the settled runs of the torus from the
seeds 0 and 1.

**A first look.** Before anything was derived.

- *As one.* On the torus of equal units, with the exchange on the
  pairs, 13 ratios from 0.4 to 3 at shares of 1 and of 0.1 were read at
  24 instants of the period. Each of the 26 pushes carries the same
  turns at the 24 instants. Then 25 ratios from 1.2 to 1.8, between
  which the turns change three times, were read at eight instants. Of
  those 50 pushes, 49 carry the same turns at the eight instants. One
  does not: at a share of a tenth the push to 1.28 carries one turn at
  six instants and none at two, between 1.26, which carries none, and
  1.30, which carries one.
- *Settled runs.* Four settled runs, of two, three, five and ten parts,
  with pushes of one and of eight steps up and down on two units of
  each, at 48 instants: 1,536 cases. A push of one step down meets one
  answer at the 48 instants in 8 cases of 8, one step up in 7 of 8,
  eight steps down in 5 of 8, and eight steps up in none: it meets two
  to seven answers.
- *One push, finer.* On the run in two parts of the tests, a push of
  eight steps up on its first unit was read at 384 instants. It meets
  seven answers, the first of them at 243 instants. Read on the grids
  of 12, 24, 48, 96, 192 and 384 instants that this one holds, the
  couples of neighbours that differ are 7, 10, 14, 20, 24 and 34, and
  the share of the first answer is 0.583, 0.625, 0.604, 0.615, 0.625
  and 0.633. The answer is the same over stretches that hold most of
  the period, and between them it changes from one instant to the next.
- *Two stretches, finer still.* The stretches from 0.10 to 0.15 and
  from 0.136 to 0.142 of that period were read at 384 instants each. In
  them two answers, of three and of six parts at rest, alternate in
  bands that narrow toward the instant 0.141, with single instants of a
  third answer between two bands. The runs of two neighbouring bands
  share their emitters for 94 to 180 instants of emission, and for
  five more, one cycle of five parts, from one band to the next of its
  answer. The state that they pass is no solution of the law of a
  settled medium for that cut: its equations are left 0.4 to 1.3
  hundredths of the level away. So the growth of the third statement
  was read on two runs, and not solved.

**A pilot.** With the module of the reading and its table, on the torus
of equal units at `kappa = 0.1` and on the 36 settled runs from the
seeds 0 and 1: 2,736 cases.

- *As one.* Each of the 28 pushes carries the same turns at the twelve
  instants. Of the ten whose two bounds differ, six carry the least
  number at every instant and four the most.
- *One step.* 69 pushes of 72 meet one answer at the twelve instants:
  35 of 36 up, and 34 of 36 down.
- *Eight steps up.* 23 pushes of 36 meet several answers at the twelve
  instants: two in 11 cases, three to five in 11, and eight in one. The
  first answer holds half the instants or more in 31 cases of 36.
- *Eight steps down.* 8 pushes of 36 meet several answers.
- *The eight refined cases.* Two meet one answer at the 96 instants,
  and one meets a second answer at one instant. Over the eight, the
  couples of neighbours that differ are 42, 61, 105 and 177 on the grids
  of 12, 24, 48 and 96 instants: 2.9 times as many at 96 as at 24, a
  power of 0.77 of the grid. In three cases four couples in ten or more
  differ at 96 instants. The mean share of the first answer is 0.677,
  0.693, 0.685 and 0.686 on the four grids, and in each of the eight
  cases the share at 24 instants lies within a tenth of that at 96.
- *A medium that does not rest.* At some of its twelve instants a
  medium does not rest within the rounds followed in five pushes of
  eight steps up, three of eight steps down and one of each sign of one
  step. In one refined case it does not at 56 instants of 96.

<a id="floor-rule-instants-reading"></a>
## The reading, declared before any run

**The table.** Two parts, 5,184 cases, under the exchange on the pairs.

- *The torus of equal units.* At `kappa` of 0.04, 0.125, 0.175 and
  0.225, none of which was read, with shares of 1 and 0.1. The torus is
  brought to emit as one, and the rate of one unit is pushed to the 14
  ratios of the
  [reading of the pushes](FLOOR_CURRENTS.md#floor-rule-pushes-reading):
  0.94, 0.97, 1.03 and 1.06 of each of the two edges solved at that
  conductance, and 0.4, 0.5, 0.6, 2, 2.5 and 3. Each push falls at
  twelve instants, the twelfths of the period: 1,344 cases, each
  followed while its slowest unit emits 300 times.
- *The settled runs.* The 59 settled runs of the torus that the
  [reading of the moves](FLOOR_WINDINGS.md#floor-rule-moves-outcome)
  stored. In each, the rate of the first unit of its first part is
  pushed by eight steps and by one step, up and down, at the twelfths
  of the period that follows the emission of that part. In one run in
  five, the first and every fifth after it in the order of that table,
  the push of eight steps up falls at 96 evenly spread instants, which
  hold the grids of 12, 24 and 48: the twelve *refined cases*. This
  makes 3,840 cases, each followed until the medium rests, in rounds of
  200 instants of emission for each part of the run and eight rounds at
  the most.

The reading of the pushes read those 59 runs with pushes of one to
eight steps at the first of these instants only, in steps and in turns
and not in the answer defined here. No other instant was read.

**What is read.** On the torus of equal units, the emissions of the
unit against those of each of its four neighbours, which are the turns
when the four agree. On a settled run, the answer of the definitions:
the cut at rest and the whole steps of the rate of every unit after
its emission, or the note that the medium does not rest. Two instants
give the same answer when both are equal.

| Regularity | Criterion |
| --- | --- |
| I1. As one, one answer | On the torus of equal units, nine pushes in ten or more carry the same whole turns at each of the twelve instants. |
| I2. One step, one answer | Of the pushes of one step of the settled runs, up and down, nine in ten or more meet one answer at the twelve instants. |
| I3. Eight steps up, several answers | Of the pushes of eight steps up of the settled runs, half or more meet two answers or more at the twelve instants. |
| I4. The frequencies are read | In nine refined cases in ten or more, the share of the answer that is the most frequent at 96 instants lies, at 24 instants, within a tenth of its share at 96. |
| I5. The changes are more on a finer grid | Over the refined cases, the couples of neighbours that differ at 96 instants are more than 1.25 times those at 24. |

Recorded with no criterion: on the torus of equal units and for each
conductance, the pushes with one answer and, of those whose two bounds
differ, the ones that meet the least number of turns at every instant,
the most at every instant, or both by the instant; for the settled runs
and each size of push, the answers met at the twelve instants, the
couples of neighbours that differ, the share of the first answer and
the cases with an instant at which the medium does not rest; for the
refined cases, the changes, the answers and the share of the first
answer on each grid, the power of the grid with which the changes
grow, and each case by itself with the parts in which it rests.

**How the reading is decided.** The
[program](RESEARCH_PROGRAM.md#research-current-question) names three
outcomes. I1 decides for a medium that emits as one, and I2 for a push
of one step: where one holds, the second outcome holds there, and the
medium and the push fix the answer at whatever instant. I3 decides
whether a push of eight steps up is another case: if it fails, the
second outcome holds for it too. If it holds, I4 and I5 decide what a
reader of the medium and the push can tell. If I4 fails, no frequency
is read from a grid: the third outcome. If I4 holds and I5 fails, the
answer changes at a few instants and its frequencies are the shares of
the period between them: the first outcome. If both hold, a case
between the first and the third, named here before the run: the
instants of change are too many to count on the grids read, and the
frequencies are read all the same.

If I2 or I3 ends within two cases of its bar, the first unit of the
last part of every run is read as well for the pushes of that
regularity, and it is decided on both units.

**Stated before the runs.**

- I1 is expected to hold, in every push or in all but a few that lie
  beside a size at which the turns change.
- I2 is expected to hold, with about 19 pushes in 20 of one answer.
- I3 is expected to hold, with about two pushes in three of several
  answers.
- I4 and I5 are expected to hold, with two to three times as many
  changes at 96 instants as at 24: the case between the first outcome
  and the third.
- A push of eight steps down is expected to meet several answers in
  about one run in five.
- Not known: whether the changes grow as fast at `kappa = 0.3` as at
  0.1; how many of the twelve refined cases change in four couples in
  ten or more at 96 instants; whether a medium that does not rest is
  met in more than one push in ten.

**The duration.** Measured before launching, on the pilot: 12 minutes
19 seconds for 2,736 cases with eleven workers. The table of 5,184
cases is estimated at 20 to 28 minutes with eleven workers.

<a id="floor-rule-instants-outcome"></a>
## The outcome of the reading

The 5,184 cases were run and read once, on 2026-12-08, in 21 minutes 13
seconds with eleven workers. None broke, each of the 112 pushes of the
torus of equal units falls on a medium that emits as one, and every
instant at rest stands at whole steps.

| Regularity | Outcome |
| --- | --- |
| I1. As one, one answer | 110 pushes of 112. Holds. |
| I2. One step, one answer | 114 of 118: 59 of 59 down and 55 of 59 up. Holds. |
| I3. Eight steps up, several answers | 34 of 59. Holds. |
| I4. The frequencies are read | 11 refined cases of 12, where nine in ten are 11. Holds, at its bar. |
| I5. The changes are more on a finer grid | 122 at 96 instants against 53 at 24, 2.3 times as many. Holds. |

Neither I2 nor I3 ends within two cases of its bar, so no unit was
added.

**The second outcome holds for a medium that emits as one and for a
push of one step. For a push of eight steps up the case named between
the first outcome and the third holds.** A torus that emits as one gives
the same turns at every instant read in 110 pushes of 112, and a settled
torus gives one answer to a push of one step in 114 of 118: there the
medium and the push fix the answer. A push of eight steps up meets two
answers or more in 34 settled runs of 59. In the refined cases the
instants of change are more on every finer grid, and the share of the
first answer is read on the grid of 24 instants in 11 cases of 12. I4
holds with no case to spare.

**Recorded.**

- *As one.* The two pushes that differ are at `kappa = 0.175` and a
  share of a tenth. The push to 1.03 of the upper edge carries one turn
  at eleven instants and none at one, and the push to 2.5 carries three
  turns at nine instants and two at three. Of the 44 pushes whose two
  bounds differ, 26 carry the least number at every instant, 16 the
  most at every instant, and those two both.
- *The settled runs.* The table gives them by the steps of the push, 59
  pushes for each.

| Steps of the push | -8 | -1 | 1 | 8 |
| --- | --- | --- | --- | --- |
| One answer at the twelve instants | 44 | 59 | 55 | 25 |
| Two answers | 14 | 0 | 1 | 14 |
| Three to five | 0 | 0 | 2 | 10 |
| Six or more | 1 | 0 | 1 | 10 |
| The first answer holds half the instants or more | 58 | 59 | 57 | 52 |
| Couples of neighbours that differ, of 708 | 39 | 0 | 29 | 174 |
| An instant at which the medium does not rest | 4 | 1 | 1 | 7 |

- *The refined cases.* Five meet one answer at the 96 instants, one of
  them a medium that rests at none. Three change at instants that the
  grids resolve: their couples of neighbours that differ are 2, 2, 2
  and 2 on the four grids; 2, 2, 2 and 4; and 7, 7, 9 and 9, the last
  with nine answers in nine stretches. In four the changes grow with
  every grid: 5, 7, 9 and 11; 8, 13, 24 and 32; 6, 10, 16 and 29; and
  6, 12, 18 and 35. Over the twelve they are 36, 53, 80 and 122 on the
  grids of 12, 24, 48 and 96 instants, a power of 0.60 of the grid from
  24 to 96. No case changes in four couples in ten at 96 instants: the
  most is 35 of 96. The mean share of the first answer is 0.71, 0.72,
  0.72 and 0.73. The case that fails I4 is the last of the four: the
  share of its first answer is 0.33, 0.42, 0.50 and 0.57, and it rests
  as one at 89 instants of 96, with rates that differ.
- *What a reader of less sees.* With eight steps up the medium rests in
  one number of parts at the twelve instants in 30 cases of 59, and in
  two to five numbers in 29. Its periods at rest lie a hundredth of
  the first period apart, or more, in 19 cases.
- *The time.* A case is followed for 266 periods at the median and for
  3,990 at the most, and the medium does not rest at 200 instants of
  3,840.

**Against what was stated before the runs.**

- I1 holds as expected, in all but two pushes, both of two bounds that
  differ. One lies beside an edge.
- I2 holds, with 114 of 118, the 19 in 20 expected. Every push of one
  step down meets one answer.
- I3 holds, with 34 of 59, under the two in three expected.
- I4 and I5 hold, and the changes at 96 instants are 2.3 times those at
  24, inside the range expected. That I4 holds at its bar was not
  expected: one refined case of twelve is not read on the coarse grid.
- A push of eight steps down meets several answers in 15 runs of 59, one
  in four against the one in five expected, 14 of them at
  `kappa = 0.1`.
- What was not known. The changes grow with a power of 0.54 at
  `kappa = 0.1`, over eight refined cases, and of 0.77 at 0.3, where
  one case of four holds all of them. No refined case changes in four
  couples in ten at 96 instants, where three pilot cases of eight did.
  A medium that does not rest is met in 7 pushes of eight steps up of
  59, a little more than one in ten, and in 13 pushes of 236 in all.

**Corrected after the declaration.** While the table ran, and before any
run was read, the second statement of the proposition and its proof
were completed. They now name the instant at which the pushed unit
emits, where a push just before and one just after are read differently
by the gate. A [test](../tests/operators/test_floor_push_instants.py)
holds it: a unit slowed by eight steps refuses the period when the push
falls just before its emission and takes it when it falls just after,
and slowed by one step or sped by eight it takes it in both. The table,
the criteria and what was stated before the runs are as declared.

**Read after the runs.** None of this was declared, and its script was
written after the outcome was known.

- *Where several answers are met.* With eight steps up: in 13 media of
  25 in two or three parts, in 13 of 23 in four to six, and in 8 of 11
  in seven or more; for 5 units of 6 that emit alone, and for 29 of 53
  that emit in a part. With eight steps down: in one medium of 25 in
  two or three parts, and in 14 of 34 in four or more.
- *Two readers.* In the seven refined cases with several answers, a
  reader that bets on the first answer is right at 0.54 of the
  instants, on every grid. One that knows the answer of the
  neighbouring instant of the grid is right at 0.57, 0.69, 0.76 and
  0.82 of them on the grids of 12, 24, 48 and 96 instants. Over the
  twelve instants of all 59 pushes of eight steps up the first answer
  holds 0.79 of the instants at the mean, and 0.64 over the 34 with
  several answers.

**What this decides.** A reader that knows a medium and a push, and not
the instant at which the push falls, can tell the answer for certain in
two cases: a medium that emits as one, and a push of one step. For a
push of eight steps up it cannot in 34 settled runs of 59. There it
can tell frequencies: the first answer holds half the instants or more
in 52 runs of 59, and a grid of 24 instants gives its share within a
tenth in 11 refined cases of 12.

Knowing the instant helps slowly. The couples of neighbours that
differ grow with a power of 0.60 of the grid, so by the fourth
statement the share of the instants that a grid leaves untold falls
with a power of 0.40: the instant has to be known about six times finer
to halve that share. The law is the same at every instant and holds no
chance, and what a reader can tell of one push is a frequency all the
same.

The answers do not change alike everywhere. Of the seven refined cases
with several answers, three change at a few instants that the grids
resolve, which is the first outcome there, and four change more on
every finer grid. The third statement gives one way in which that
happens, bands that narrow toward an instant as a difference between
two runs grows in the cycles that they share, and the tests hold it on
one case.

What the frequencies are not. No statement gives one without a run, and
the reading finds no rule for them: the share of the first answer runs
from a quarter to one across the 59 runs. They are numbers without
dimension that the medium and the push fix, and they rest on a premise,
that a push falls in one stretch of the period as often as in another.

What stays supplied. The push and its unit, the medium, the premise on
the instant, and the rounds followed, which decide that a medium does
not rest.

What the outcome hands on. To statistics (E9): a first case of
frequencies of counted outcomes under a law with no chance in it, with
what a reader of less can tell and how slowly knowing more helps. To
the comparison with measurements: frequencies without dimension, read
and not derived. To bound and identity (E5 and E2): an answer changes
at an instant whose run does not rest in a held state, and the bands
beside such an instant narrow as a difference grows in the state that
the runs pass. To resistance (E7): which of its two bounds a push
meets is fixed by the medium and the push in 42 pushes of 44, and by
the instant in two.

Limits. One torus of 36 units. Twelve instants for every push and 96
for twelve of them, on one unit of each run. Pushes of one step and of
eight. The rounds followed bound what counts as rest. The third
statement is held on one case, and the growth in it is read on two runs
and not solved.

<a id="floor-rule-instants-engine"></a>
## Three units on a path, slowed at two instants, in the research law

`run_floor_resonance` executes the exchange with the registered
Expansion, Coherence and Silence, under the live grammar
([rates](FLOOR_RATES.md#floor-rule-rates-engine)). A
[test](../tests/operators/test_floor_rate_exchange_engine.py) prepares
three units of equal forms on a path, at 0.3 and at 0.6 of their free
fall, the middle one at 0.7 of the rate of the others, with the
exchange on the pairs at `kappa = 0.3`. As when the three
[start at the top of their fall](FLOOR_CURRENTS.md#floor-rule-pushes-engine),
the middle unit emits once less than each of its two neighbours, its
rate ends two steps up, that of each neighbour one step down, and the
three then emit as one.

Limits. Three units, two pairs and one turn: the case of a medium that
emits as one. The research law starts with no memory, so the units are
prepared at an angle of their fall and not carried there by the law. No
settled medium in several parts was run in the research law, and so no
answer that changes with the instant.
