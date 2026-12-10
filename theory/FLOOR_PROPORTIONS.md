# The proportions of the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

The write of a relation reads two units at one rhythm. Outside a quarter
of period it gives nothing, so units of two rhythms hold no relation, and
[where every pair can relate](FLOOR_NEARNESS.md#floor-rule-nearness-outcome)
the law writes one circle. The founding document names a second
resonance, between frequencies in proportion, which lets two units
cooperate without becoming one. On 2026-12-08 the owner opened the
question of a rule that reads more of two units than their distance on
that circle, and asked for the reading that emerges most from the
structure and the dynamics of the paradigm. This chapter takes the
proportion of two periods. It derives the one circle on which a pair in a
whole proportion holds a lag, the reading of the write that follows, what
a relation in proportion bears and a bound on the steps along any
relations that read circles. It declares a reading of two units, of small
sets of rhythms, of media in which every pair can relate and of the
exchange of capacity, with its [outcome](#floor-rule-proportions-outcome).
It answers to obligation E4 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain). The
[tests](../tests/operators/test_floor_proportions.py) use
[exact models](../tests/operators/_floor_proportions.py), and no engine
code runs in them. The research law
[executes the reading](#floor-rule-proportions-engine) on declared cases.

<a id="floor-rule-proportions"></a>
## The reading of a whole proportion

**Why the proportion and not a second phase.** Two readings were at hand
for a write that reads more of two units. A unit of the set keeps the
time of its last emission and a period, and nothing else of its past. A
second phase would be a coordinate that no rule of the set consumes, and
a model would have to supply it. The fourth statement below shows that it
would make no distance that grows either. The proportion of two periods
reads what the units already keep, and the
[founding document](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-second-resonance)
names it.

**Definitions.** Take two units with the periods `s <= l`. Their *whole
proportion* is the whole number `k >= 1` nearest to `l / s`, and they
stand *in* the proportion `k` when `l = k s`. The *lag* of the pair at an
emission of one of its units is the time since the last emission of the
other. On a circle of the turn `c` it is that time over `c`, up to whole
turns, counted with one sign for the two units. The *circle of the pair*
is the `k`-th part of the period of its slower unit: in the proportion
`k`, the cycle of the quicker. The *rhythm* of a unit is its mean period.

The *reading of proportions* is the
[write](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-stage) with two changes.
The stage of the slower unit is counted `k` times, which is its stage on
the circle of the pair. And the weight of the periods reads
`k |1 - k s / l|`, the turns of that circle by which `k` periods of the
quicker unit miss the period of the slower. The reach `rho` of both
weights is the registered quarter turn.

The *count on the circle of the pair* is a reading of the
[exchange of capacity](FLOOR_RATES.md#floor-rule-rates) on the pairs of
the medium. At each of its emissions the slower unit of a pair closes `k`
turns of the circle of the pair, and the quicker unit one. At an instant
the unit that closes fewer turns multiplies its rate by the rise `g` to
the difference of the two counts, and the other divides its own by the
same.

**Proposition 59 (the second resonance).**

1. *One lag.* Two units that emit with the periods `s` and `l` hold one
   lag, at every emission of both, exactly on the circles whose turn is a
   common measure of the two periods. In the proportion `k` the longest
   such circle is the cycle of the quicker unit, and on the cycle of the
   slower the pair reads `k` lags. Two periods with no common measure
   hold one lag on no circle.
2. *The reading.* At `k = 1` the reading of proportions is the write as
   it stands, for every state. It gives a pair a weight above zero only
   where `l / s` lies between `k^2 / (k + rho)` and `k^2 / (k - rho)`: at
   a quarter turn from 1 to 1.33, as the write stands, and then from 1.78
   to 2.29, from 2.77 to 3.27, from 3.76 to 4.27 and so on. It reads no
   memory that the write does not read, and it adds no number.
3. *What a relation in proportion bears.* Take a pair in the proportion
   `k` whose quicker unit ends a cycle that differs from the `k`-th part
   of the period of the slower by a share `e`. At that write the periods
   miss by `k |e|` turns, and their weight is `max(0, 1 - k |e| / rho)`.
   So a relation in the proportion `k` lasts only while the cycles of the
   quicker unit stay even within `rho / k`.
4. *The steps: the units do not enter.* Let two units be related exactly
   when they stand less than `rho` apart on each of `d` circles. Then no
   two units of a piece stand more than `2 floor(rho^-d) - 1` steps
   apart, whatever the number of units: 7 on one circle at a quarter
   turn, where [Proposition 58](FLOOR_NEARNESS.md#floor-rule-nearness)
   gives six, and 31 on two. Under the reading of proportions, in a
   medium in which every pair can relate, whose units keep one period
   each and hold `R` rhythms, with every relation at its goal, no two
   units of a piece stand more than `2 R floor(1 / rho) - 1` steps apart.
   So a write that reads more circles, a second phase among them, makes
   no distance that grows with the number of units, and under the reading
   of proportions the steps can grow only with the rhythms that are held.
5. *The exchange.* As it stands on the pairs of a connected medium, the
   exchange keeps the rates bounded only where every unit has the same
   mean rhythm, under either write: no two units keep a whole proportion
   of two or more. Counted on the circle of the pair, it keeps the
   product of the rates, and at `k = 1` it is the exchange as it stands.
   In a pair that keeps the proportion `k`, whose slower unit emits at
   instants of the quicker, each rate moves by `k - 1` steps within a
   cycle of the slower and returns at its end.

*Proof.* (1) Let one unit emit at the multiples of `s` and the other at a
shift `a` plus the multiples of `l`. At the emission `i s` of the first,
the second emitted last `(i s - a) mod l` before. At the emission
`a + j l` of the second, the first emitted last `(a + j l) mod s` before,
which counts with the other sign. On a circle whose turn is a common
measure, `s` and `l` are whole numbers of turns, so the first lag is
`-a` and the second `a` up to whole turns: one lag. Conversely, let the
periods have a greatest common measure `m`. For `s < l` the lags at the
emissions of the first unit run over `l / m` values that stand `m`
apart, so one lag on a circle needs `m` to be a whole number of its
turns, and its turn is then a common measure. For `s = l` there is one
value `b`, which one unit reads as `b` and the other as `b - l`, and the
two agree only when `l` is a whole number of turns. Two periods with no
common measure give lags that never repeat. For `l = k s` the greatest
common measure is `s`, and on the cycle of the slower unit the lags at
the emissions of the quicker take `k` values, `s` apart.

(2) At `k = 1` the stage of the slower unit is counted once and
`k |1 - k s / l|` is `1 - s / l`, the two numbers of the write. The band
is `|1 - k s / l| < rho / k`, solved for `l / s`, and the nearest whole
number to a ratio in it is `k`. The reading uses the two stages and the
two periods of the write.

(3) With `s = (l / k)(1 + e)`, `k |1 - k s / l| = k |e|`.

(4) Take a shortest path between two units of a piece. Two of its units
that stand two steps apart or more along it are unrelated, or the path
would be shorter. So the units at its even places are unrelated by
pairs: any two of them stand `rho` or more apart on some circle. Around
each, take the cube of side `rho` on the `d` circles, with its far faces
left out. Two such cubes meet only if their units stand less than `rho`
apart on every circle, so the cubes are disjoint, and together they fill
no more than the product of the circles, whose measure is one. There are
`floor(rho^-d)` of them at the most, and a path of `h` steps has
`floor(h / 2) + 1` even places, which gives the bound. For the rhythms:
two units of one rhythm that keep one period hold the weight one of
their periods, by the second statement, so their relation rests above
zero exactly when their lags stand less than `rho` apart. No more than
`floor(1 / rho)` units of one rhythm are then unrelated by pairs, and no
more than `R floor(1 / rho)` units of the medium.

(5) By the third statement of
[Proposition 49](FLOOR_RATES.md#floor-rule-rates), on the pairs of a
connected medium the rates stay bounded exactly when the counts of every
two units stay within a bounded difference. Its proof counts emissions
and reads no weight of the write. A step of the counted exchange
multiplies one rate and divides another by the same number. At `k = 1`
each unit closes one turn at an emission, so a pair with one emitter
moves one step and a pair of two emitters none. In a pair in the
proportion `k`, the quicker unit emits alone `k - 1` times in a cycle of
the slower and gives one step at each, and at the instant that they
share the slower closes `k` turns against one and gives `k - 1` back.

**What the proposition leaves open.** Whether the law holds a
proportion: the statements say what the write reads, and the reading
below asks what the units then do. A medium whose units do not keep
their periods, where the fourth statement is not proved. The rhythms
that a law with the rates as a state comes to under the counted
exchange. Two periods in a proportion that is not whole, such as three
to two: the first statement gives their circle, and the reading does not
read it. And which proportions last. By the third statement the
unevenness that a relation causes in the cycles of its quicker unit
bounds the proportions that it holds. If only the proportions up to some
`K` lasted, rhythms in whole proportions would be joined step by step
along the primes up to `K`, and the steps between two rhythms would grow
with their ratio. No reading here tests that: it is a statement about
rhythms that the rates would have to hold.

**Solved on cases.** The
[tests](../tests/operators/test_floor_proportions.py) hold each.

- *One lag.* Periods of 1 and 3, a fifth of the first apart: one lag,
  four fifths of a turn, on the cycle of the quicker and on its half,
  and three lags on the cycle of the slower. Periods of 2 and 3: one lag
  on the circles of the turn 1 and 1/2, two on the cycle of the first
  and three on that of the second. Periods of 1 and the square root of
  2: more than thirty lags over 24 emissions of each.
- *At the proportion one.* Six units with own periods from 1 to 1.4, at
  `kappa` of 0.1 and of 0.3: the two writes give the same instants,
  emitters, forms and relations over 400 instants. Three units with own
  periods of 1, 1.1 and 1.2 under the exchange: the three laws give the
  same.
- *The band.* For `k` from 1 to 4 a pair of one stage holds a weight
  above zero just inside the band of the second statement and none just
  outside. At a ratio of 2.5 the periods miss by 0.4 of a turn.
- *What a relation bears.* For `k` from 2 to 6 and cycles uneven by 0.01
  to 0.05, the periods miss by `k` times the unevenness.
- *The bound.* Drawn units on one, two and three circles, at reaches of
  0.25, 0.3 and 0.34, from three units to 200: no draw passes the
  bound. Units of two, three and five rhythms, related inside a rhythm
  by the closeness of their lags and across two rhythms by pairs drawn
  at random: none passes 15, 23 and 39.
- *Two units.* At `kappa = 0.1`, a slower unit with the own period 2.05,
  3.08 or 4.1 times that of the quicker emits at 2, 3 and 4 of its
  periods. The two hold more than half of the full conductance
  throughout, every emission of the slower falls at an instant of the
  quicker, and the cycles of the quicker are uneven by 0.013 to 0.019.
  At own periods of 1.6 and of 2.5 the two hold no relation and keep
  their rhythms. Under the write as it stands the pair at 2.05 holds no
  relation.
- *The proportion six.* A slower unit of the own period 6.1 emits at six
  periods of the quicker, and their relation goes from nothing to more
  than nine tenths of the full conductance within each of its cycles.
- *A tower.* Three units with own periods of 1, about 2.05 and about
  4.13 hold the rhythms 1, 2 and 4 within a ten-thousandth, and every
  two of them are related at some instant.
- *Joined through a third.* Three units with own periods of 2, about
  3.07 and about 6.19: the first two hold no relation, each holds one
  with the third, and the third emits at three periods of the first.
- *The exchange.* Two units with own periods of 1 and 2.1 come to one
  rhythm under the exchange as it stands, with either write. Counted on
  the circle of the pair they keep the proportion two, with more than
  0.6 of the full conductance throughout, each rate moves by one step
  within a cycle of the slower, and the product of the rates is kept to
  twelve digits over 600 instants.
- *A medium,* under the slow marker: twelve units with own periods
  around 1, 2 and 4 hold three pieces of one step under the write as it
  stands, and one piece two steps across under the reading of
  proportions. A tower of four rungs holds 1, 2, 4 and 8.

<a id="floor-rule-proportions-seen"></a>
## Seen before the declared reading

Everything in this section was read before the reading below was
declared.

**Pilots.** Two units with supplied rates at the start 3, with own
periods from 1 to 4.5 by 0.05: below 1.5 the two writes give the same
numbers, and under the reading of proportions the slower unit emits at
exactly 2, 3 or 4 periods of the quicker over a stretch of own periods
around each. Small sets from the starts 0 to 2: own periods near 1, 2
and 4, near 1, 2, 4 and 8, and near 1, 2, 4, 8 and 16 hold those
rhythms within two thousandths at `kappa = 0.1`. Two units under the
exchange from the starts
0 and 1: as it stands every run comes to one rhythm, and counted on the
circle of the pair most runs keep a whole proportion.

**A rehearsal of the whole table.** The 5,160 cases of the table below,
from the starts 3 and 4 and the draws 0 to 9, in 8 minutes 55 seconds
with eleven workers. The seven criteria below hold on it: P1 in 100
runs of 100, P2 in 40 of 40, P3 in 40 of 40, P4 in 20 of 20, P5 under
both writes, P6 in 400 of 400 and P7 in 193 of 200.

- *The staircase.* At `kappa = 0.1` and a share of one, the slower unit
  holds the proportion with a relation from the own period 1.94 to
  2.15, from 2.92 to 3.16, from 3.90 to 4.19, from 4.89 to 5.19 and
  from 5.89 to 6.19. A slower unit from 0.01 to 0.10 below a whole
  multiple holds the proportion in 88 runs of 100 there, and in 34 of
  100 at `kappa = 0.3`. At `kappa = 0.3` and a share of one the
  proportion two is held from 1.87 to 2.24, three from 2.93 to 3.02 and
  four at one own period. At a share of a tenth the five stretches are
  held at both conductances.
- *How long a relation lasts.* At `kappa = 0.1` and a share of one, of
  the runs that hold a proportion with a relation, the relation stays
  above nothing throughout in 42 of 42 at two, 49 of 49 at three, 55 of
  56 at four, 58 of 60 at five and none of 62 at six. The cycles of the
  quicker unit are uneven by 0.013 to 0.020 in the mean. At
  `kappa = 0.3`: 71 of 71 at two, 3 of 18 at three and none of two at
  four.
- *The towers.* At `kappa = 0.1`, 20 runs each: every rhythm stands
  within a hundredth of its rung in 20 runs for the rungs (1, 2, 4), 20
  for (1, 2, 4, 8) and (1, 1, 2, 2), 14 for (1, 2, 4, 8, 16), where all
  20 stand within three hundredths, 14 for (1, 3, 9), 16 for (1, 2, 6)
  and 12 for (1, 3, 6). For (2, 3, 6) the units of the rungs 2 and 3
  hold no relation and each holds one with the third in 20 runs of 20.
  At `kappa = 0.3` the three rungs (1, 2, 4) are held in 20 runs and
  the four in five.
- *The media.* Under the reading of proportions the most steps between
  two units of a piece are four at 12 units, five at 24 and four at 48,
  and the twelve runs of a size hold 22, 16 and 13 pieces of the
  relations that they end with. Under the write as it stands they are
  four, one and two, in 53, 54 and 55 pieces. The pairs that resonate
  through the last window stand in the proportion one, but for 24 pairs
  in the proportion two at 12 units.
- *The exchange of two units.* As it stands, with either write, 400
  runs of 400 end at one rhythm. Counted on the circle of the pair, 22
  runs of 200 end at one rhythm, 50 in the proportion two, 62 in three
  and 59 in four, and seven in no whole proportion. By the ratio of the
  own periods at `kappa = 0.1`: one rhythm up to 1.6, but for one run
  that ends in two at 1.5; two from 1.7 to 2.8; five to two at 2.9;
  three from 3.0 to 4.4; and four from 4.5 to 6.0. Of the 171 runs that
  end at two or more, 21 hold a relation throughout.
- *Sets under the counted exchange.* Of 20 runs each at `kappa = 0.1`:
  the rungs (1, 1, 2, 2) come to the rhythms 1, 1, 2, 2 in 13 runs and
  to one rhythm in six; (1, 2, 3) to 1, 2, 2 in 20; (1, 2, 4) to 1, 2,
  2 in ten and to no whole proportion in ten; (1, 2, 4, 8) to 1, 2, 2,
  4 in eleven.

<a id="floor-rule-proportions-reading"></a>
## The reading, declared before any run

**The table.** 5,160 cases from the starts 5 and 6, which no reading
has used, in five parts.

- *The staircase.* Two units with supplied rates, with the own periods
  1 and `x`: `x` from 1.50 to 6.50 by 0.01, `kappa` of 0.1 and 0.3, and
  shares of 1 and 0.1. Each of the 4,008 runs takes 800 instants.
- *The towers.* Ten sets of rungs with one unit for each rung and
  supplied rates: (1, 2, 4), (1, 2, 4, 8), (1, 2, 4, 8, 16), (1, 3, 9),
  (1, 2, 6), (1, 3, 6), (2, 3, 6), (1, 2, 3), (1, 2, 3, 6) and (1, 1, 2,
  2). The first unit has the own period of its rung, and each other one
  is slower than its rung by a share drawn between 0.01 and 0.05, in
  the draws 10 to 19. `kappa` of 0.1 and 0.3, and a share of one: 400
  runs of 400 instants for each unit.
- *The media.* Media of 12, 24 and 48 units in which every pair can
  relate, with supplied rates: own periods within 0.05 of the rungs 1,
  2 and 4 or of the rungs 1, 2, 3, 4 and 6, or drawn over a factor of
  eight. `kappa` of 0.1 and 0.3, a share of one, under the reading of
  proportions and under the write as it stands: 72 runs of four windows
  of 60 instants for each unit.
- *The exchange of two units.* Own periods of 1 and `x`, with `x` from
  1.1 to 6.0 by 0.1, `kappa` of 0.1 and 0.3, under three laws: the
  write and the exchange as they stand, the reading of proportions with
  the exchange as it stands, and both on the circle of the pair. 600
  runs of 1,000 instants.
- *Sets under the counted exchange.* The rungs (1, 2, 4), (1, 1, 2, 2),
  (1, 2, 3) and (1, 2, 4, 8) at `kappa = 0.1`, in the draws 10 to 19:
  80 runs of 500 instants for each unit.

The rehearsal used the starts 3 and 4 and the draws 0 to 9. The grid of
own periods of the staircase and of the exchange is the same there. The
starts 5 and 6 and the draws 10 to 19 were not run.

**What is read.** Over the last half of a run of two units: the
proportion of their mean periods, the spread of the periods of each, the
lowest and the highest share of the full conductance that they hold,
and the share of the emissions of the slower that fall at an instant of
the quicker. Two units *hold* the proportion `k` when the proportion of
their mean periods stands within a thousandth of `k` and the periods of
the slower are spread by less than a hundredth. For a set: the rhythm of
every unit over the quickest, the lowest and the highest share that each
pair holds, and the pieces and the steps of the pairs that hold a
relation at some instant and throughout. For a medium: its rhythms over
the last window, and the pieces and the steps of the relations that it
ends with and of the pairs that resonated through that window.

| Regularity | Criterion |
| --- | --- |
| P1. A proportion is held | At `kappa = 0.1` and a share of one, for `k` from 2 to 6, a slower unit whose own period lies from 0.01 to 0.10 above `k` holds the proportion `k`, in nine runs in ten or more of the 100. |
| P2. Two rhythms and one relation | In those runs at `k` of 2 and 3, the two units hold the proportion, keep more than a millionth of the full conductance throughout, and every emission of the slower falls at an instant of the quicker: nine runs in ten or more of the 40. |
| P3. A tower holds | At `kappa = 0.1`, every rhythm of the rungs (1, 2, 4) and (1, 2, 4, 8) stands within a hundredth of its rung, in nine runs in ten or more of the 40. |
| P4. Joined through a third | At `kappa = 0.1`, for the rungs (2, 3, 6), the units of the rungs 2 and 3 hold no relation at any instant of the last half and each holds one with the third at some instant, in nine runs in ten or more of the 20. |
| P5. The steps do not grow with the units | Under each write, the most steps between two units of a piece, in either graph, over the runs of 48 units pass those over the runs of 12 units by one step at the most. |
| P6. As it stands, one rhythm | Under the exchange as it stands, with either write, the two units end at one rhythm, within a thousandth, in every run of the 400. |
| P7. Counted, a whole proportion | Under the exchange counted on the circle of the pair, the proportion of the two units at the end stands within a hundredth of a whole number, in nine runs in ten or more of the 200. |

Recorded with no criterion: for each conductance, share and start, the
stretch of own periods that holds each proportion; the runs a little
below a whole multiple that hold it; the runs in which a relation lasts
throughout, by proportion, with the unevenness of the cycles of the
quicker unit; for each set of rungs, the runs that hold their rungs, the
steps and the pieces of both graphs and the runs with refusals; for
each write and size of a medium, its rhythms, pieces and steps and the
proportions of its resonant pairs; and, for each law of the exchange,
the proportions in which the runs end and the runs that keep a relation
throughout.

**How the reading is decided.** The
[program](RESEARCH_PROGRAM.md#research-current-question) names three
outcomes. P1 and P2 decide whether the law holds a whole proportion
without bringing its units to one rhythm: if P1 fails, the third outcome
holds. P3 and P4 say what a set of several rhythms holds. The fourth
statement decides the steps for a medium whose units keep their periods,
whatever their number, and P5 checks them on media that move. If P1 and
P5 hold, the second outcome holds for what was read: several rhythms in
one organization, and no distance that grows with the units. If P5 fails
under the reading of proportions, the first outcome is open, and the
steps at each size are recorded. P6 and P7 decide a second matter, which
the outcomes do not name: whether a law in which the rates are a state
keeps a proportion, as it stands and counted on the circle of the pair.

**Stated before the runs.**

- P1 to P6 are expected to hold in every run or under both writes, and
  P7 in more than nine runs in ten.
- A relation is expected to last throughout at the proportions two to
  five, and to fall to nothing within a cycle of the slower unit at
  six.
- At `kappa = 0.3` and a share of one, the proportion two is expected
  over a stretch of 0.3 or more, three over less than 0.1, and four to
  six at single own periods or none.
- The towers of five rungs are expected within three hundredths of
  their rungs, and within one hundredth in about two runs in three.
- Under the reading of proportions the media are expected in one or two
  pieces, with four or five steps at the most.
- Under the counted exchange two units are expected to end in the
  proportions one to four, most of them with no relation throughout.
- Not known: whether the new starts move the edge of a stretch; whether
  a run ends in the proportion five or six under the counted exchange;
  whether a medium of 48 units passes five steps.

**The duration.** Measured before launching, on the rehearsal, with
eleven workers: the 5,160 cases took 8 minutes 55 seconds, of which the
staircase took six. The table is estimated at 8 to 12 minutes with
eleven workers.

<a id="floor-rule-proportions-outcome"></a>
## The outcome of the reading

The 5,160 cases were made and read once, on 2026-12-08, in 9 minutes 34
seconds with eleven workers. None broke.

| Regularity | Outcome |
| --- | --- |
| P1. A proportion is held | 100 runs of 100. Holds. |
| P2. Two rhythms and one relation | 40 runs of 40. Holds. |
| P3. A tower holds | 35 runs of 40, where the criterion asks 36. **Not met.** |
| P4. Joined through a third | 20 runs of 20. Holds. |
| P5. The steps do not grow with the units | Under both writes. Holds. |
| P6. As it stands, one rhythm | 400 runs of 400. Holds. |
| P7. Counted, a whole proportion | 195 runs of 200. Holds. |

**The second outcome holds, and one criterion is not met.** With
supplied rates the law holds a whole proportion under the reading of
proportions: a slower unit a little above `k` periods of a quicker one
emits at exactly `k` of them, for `k` from 2 to 6, in every run read,
and at two and three the pair keeps a relation throughout and two
rhythms. The steps do not grow with the units: under the reading of
proportions the most steps between two units of a piece are five at
12, at 24 and at 48 units. So several rhythms stand in one
organization, and the relations that join them make no distance that
grows with the number of units. The towers are held less than
declared: three rungs in 20 runs of 20, and four in 15 of 20.

**Recorded.**

- *The staircase.* At `kappa = 0.1` and a share of one, from the two
  starts, the slower unit holds the proportion with a relation from the
  own period 1.94 to 2.15, from 2.92 to 3.14 or 3.16, from 3.90 to 4.18
  or 4.19, from 4.89 to 5.17 or 5.18 and from 5.89 to 6.19. A slower
  unit from 0.01 to 0.10 below a whole multiple holds the proportion in
  88 runs of 100 there, and in 35 of 100 at `kappa = 0.3`. At a share of
  a tenth the five stretches are held at both conductances. At
  `kappa = 0.3` and a share of one the proportion two is held from 1.88
  to 2.24, three from 2.93 to 3.02, and four and six at one own period
  each. Of the ten runs whose own period is a whole number, at
  `kappa = 0.1`, four hold a relation and six none: there the start
  decides. No run refuses a period but 123 of the 1,002 at
  `kappa = 0.3` and a share of one.
- *How long a relation lasts.* At `kappa = 0.1` and a share of one, of
  the runs that hold a proportion with a relation, the relation stays
  above nothing throughout in 43 of 43 at two, 46 of 46 at three, 57 of
  57 at four, 55 of 57 at five and none of 59 at six. The cycles of the
  quicker unit are uneven by 0.013 to 0.020 in the mean, and the third
  statement lets a relation at six bear 0.042. At `kappa = 0.3`: 72 of
  72 at two, one of 18 at three, none of two at four and none of one at
  six, with cycles uneven by 0.022 to 0.060.
- *The towers.* At `kappa = 0.1`, of 20 runs each, every rhythm stands
  within a hundredth of its rung in 20 runs for the rungs (1, 2, 4),
  (1, 2, 6) and (1, 1, 2, 2), in 18 for (1, 3, 9), in 15 for
  (1, 2, 4, 8), in 13 for (1, 2, 4, 8, 16), where all 20 stand within
  three hundredths, and in 12 for (1, 3, 6). At `kappa = 0.3`: 20 for
  (1, 2, 4), five for (1, 2, 4, 8) and five for (1, 2, 4, 8, 16).
- *Joined through a third.* For the rungs (2, 3, 6) the first two units
  hold no relation in 20 runs of 20, each holds one with the third, and
  the two stand two steps apart. The third emits at exactly three
  periods of the first in the 20. The second stands at 1.5 periods of
  the first in four runs and between 1.52 and 1.58 in the others.
- *The media.* The table gives, for each write and size, the most steps
  between two units of a piece in the relations that a run ends with
  and in the pairs that resonate through its last window, and the
  pieces and the rhythms of its twelve runs.

| Write and units | Most steps, held | Most steps, resonating | Pieces of 12 runs | Rhythms of 12 runs |
| --- | --- | --- | --- | --- |
| Proportions, 12 | 5 | 1 | 24 | 80 |
| Proportions, 24 | 5 | 1 | 18 | 148 |
| Proportions, 48 | 5 | 1 | 15 | 222 |
| As it stands, 12 | 1 | 1 | 53 | 56 |
| As it stands, 24 | 2 | 1 | 58 | 63 |
| As it stands, 48 | 2 | 1 | 56 | 66 |

- *The exchange of two units.* As it stands, with either write, the 400
  runs end at one rhythm. Counted on the circle of the pair, 26 runs of
  200 end at one rhythm, 52 in the proportion two, 72 in three and 45
  in four, and five in no whole proportion: five to two twice, and
  three runs near 3.5 and 3.9. By the ratio of the own periods at
  `kappa = 0.1`: one rhythm up to 1.6, two from 1.8 to 2.8, three from
  3.2 to 4.4 and four from 5.2 to 6.0 but for one run at 5.9. At the
  ratios in between the start decides between two neighbours. Each
  rate moves by `k - 1`
  steps within a cycle of the slower unit where the two share an
  instant, as the fifth statement gives, and by `k` where they share
  none.
- *Sets under the counted exchange.* The rungs (1, 1, 2, 2) come to the
  rhythms 1, 1, 2, 2 in 20 runs of 20. The rungs (1, 2, 4) come to 1,
  1.86 and 3.25 in the 20, and (1, 2, 3) to 1, 2.2 and 2.75 in the 20:
  no whole proportion. The rungs (1, 2, 4, 8) come to 1, 2, 4, 4 in
  three runs and to no whole proportion in most.

**Read after the outcome.** These counts were made once the declared
regularities had been read.

- *The five towers.* In the five runs of four rungs that miss, the
  first three units hold 1, 2 and 4 within three thousandths and the
  fourth stays outside: it emits at 8.42 to 8.59 periods of the first,
  slower than its own period, and holds a relation with the others at
  some instants only. Their fourth own periods
  are 8.33, 8.34 and 8.39, in the upper part of the drawn range, and
  one of them holds from the other start. The rehearsal drew none that
  missed.
- *The steps by size.* Under the reading of proportions the mean steps
  between two units of a piece are 1.39, 1.59 and 1.42 at 12, 24 and
  48 units, while a run holds 6.7, 12.3 and 18.5 rhythms in the mean.
  The largest piece holds 9.7, 21.9 and 46.0 units in the mean, and 32
  runs of 36 end in one or two pieces. As it stands a run ends in 4.4
  to 4.8 pieces in the mean, of one step but for two runs of two.
- *The relation of two units under the counted exchange.* Of the runs
  that end in a whole proportion, a relation lasts throughout in 21 of
  26 at one rhythm, 18 of 52 at two, six of 72 at three and none of 45
  at four.

**Against what was stated before the runs.**

- P1, P2 and P4 to P7 hold as expected. P3 was expected in every run
  and is not met: 35 runs of 40.
- A relation lasts throughout at two to five and falls to nothing at
  six, as expected, but for two runs of 57 at five.
- At `kappa = 0.3` and a share of one the stretches are those
  expected: 0.36 wide at two, 0.09 at three, and single own periods at
  four and six.
- The towers of five rungs stand within three hundredths in 20 runs of
  20 and within one hundredth in 13, as expected.
- The media were expected in one or two pieces: 32 runs of 36 are, and
  four hold three or four. Five steps are the most, as expected.
- Under the counted exchange the runs end in the proportions one to
  four, and 150 of the 195 that end in a whole one hold no relation
  throughout, as expected.
- What was not known. The new starts move the edge of a stretch by
  0.02 at the most. No run ends in the proportion five or six under
  the counted exchange. No medium of 48 units passes five steps.

**What this decides.** The founding document names a second resonance,
a proportion between frequencies that lets units cooperate without
becoming one. The write as it stands does not read it: two units of two
rhythms hold no relation. Read on the circle of the pair, with no
memory and no number added, the law holds it: one unit emits at every
second, third or sixth emission of another, over a stretch of its own
rate, and a set holds the rhythms 1, 2 and 4. That is an organization
of several rhythms, which no earlier reading of the line held with a
relation.

It is not a medium. The relations of the reading join the rhythms of a
medium in one or two pieces, a few steps across at every size read,
and by the fourth statement no write that reads circles within a fixed
reach does otherwise, a second phase included: more units fill the same
circles. So the pairs that can relate stay a premise of the law, now
for every reading of that kind, and a distance that grows with the
number of units needs something else: a reach that narrows as a medium
fills, or a support that the history of a medium grows. Either would
add a rule to the set.

What the exchange does. As it stands on the pairs it brings every two
units to one rhythm, so in the law that the line carries forward the
reading of proportions changes no state of one rhythm, and no
proportion lasts. Counted on the circle of the pair it keeps a whole
proportion of two units, most often with no relation that lasts, and
it does not keep three rhythms.

What stays supplied. The pairs that can relate. The rates, wherever a
proportion is held with a relation. The reach, the registered quarter
turn, which fixes the bands of the proportions and what a relation
bears.

What the outcome hands on. To nearness (E4): the support is a premise
for every write that reads circles, with the proof, and the law gains
an order between rhythms where it had a circle. To bound (E5): a bound
on an influence is asked on a supplied medium, as before. To rates
(E1): no reading of the exchange at hand keeps three rhythms in
proportion with the rates as a state. To scale (E8) and to objects
(E6): one organization can hold several rhythms, with supplied rates.
To supplied numbers (E10): the whole numbers of the proportions are
not supplied, and the stretch of rates that holds each is read and not
derived.

Limits. Supplied rates wherever a relation between two rhythms lasts.
Two units, sets of three to five and media of 12 to 48 units, at two
conductances and two shares. The fourth statement is proved for units
that keep their periods, and the media read do not. The stretch of own
rates that holds a proportion is read on a grid of a hundredth and not
derived. One reach.

<a id="floor-rule-proportions-adopted"></a>
**Adopted on 2026-12-09.** The owner asked that day that the options
most coherent with the structure and the dynamics of the paradigm be
adopted. Under that delegation the write of the set is the one read on
the circle of the pair. The founding document counts the harmonic
resonance among the degrees of resonance, and a write that gives nothing
to two units in proportion leaves it out. The reading adds no memory and
no number. The exchange stays as it stands, a premise that no step
derives. Counted on the circle of the pair it is the reading that agrees
with the adopted write, and what it does to three rhythms is open.

What the adoption leaves. The two writes are equal, bit for bit, while
the two periods of every pair stay within a ratio of 1.5. Every state of
one rhythm is then a state of both, every statement on such a state
stands, and so do the readings made on prepared settled states. The
statements on two supplied rhythms, of
[Propositions 55](FLOOR_CURRENTS.md#floor-rule-currents) and
[56](FLOOR_CURRENTS.md#floor-rule-pushes), hold between the stretches of
rates that the second statement above gives to a proportion.

What it changes: the state that a start reaches. A pilot of 2026-12-09
ran the 48 starts of the torus of 36 units from the seeds 0 and 1 under
both writes, with the exchange as it stands. Of them 31 end in one
state under both, within `1e-9` of their gaps and of their rates, seven
settle in another cut, four settle under one write only and six settle
under neither. The eight starts whose rates step down by 0.3 end alike.
The counts of the earlier readings over their starts are therefore those
of the write as it stands, and they are read again under the adopted
write when a question consumes them. The pilot was read once and is no
declared reading.

<a id="floor-rule-proportions-engine"></a>
## A pair and a tower in the research law

`run_floor_resonance` takes the reading as an option, `proportion`,
beside the memory, the gate and the weight of the periods. It executes
the registered Emission (AL) under the live grammar, and the write of a
relation is a rule of the law, as before. A
[test](../tests/operators/test_floor_proportions_engine.py) prepares
two units with own periods of 1 and 2.05 on a medium of one pair at
`kappa = 0.1`: over 14 instants of emission the research law gives the
emitters, the times, the relation after every instant and the memory of
the exact model, and the slower unit comes to emit at every second
emission of the quicker. Under the slow marker the same holds for own
periods of 1 and 3.08 over 30 instants, and for three units with own
periods of 1, 2.05 and 4.2 over 40, which come to emit together at
every fourth emission of the quickest. With the write as it stands the
first pair holds no relation at any write.

Limits. Two and three units, with supplied rates. The count of the
exchange on the circle of the pair is a rule of the exact models only:
the research law does not execute it. The option is not run with the
words of the law, so no operator other than Emission is executed in
these cases.
