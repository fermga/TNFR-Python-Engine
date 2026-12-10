# Rates as a state of the floor rule set

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

In every earlier step the units of the set receive their rates. With
supplied rates a medium holds several organizations, and a gradient of
rates is where the start decides
([starts](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts)). The
[exchange of capacity](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange)
makes the rates a state of the law. This chapter joins it to the law
with the memory, the gate of Mutation and the write of relations. It
derives what the exchange keeps and where it stops, reads a pair,
declares a reading of the two grids from six starts and gives its
[outcome](#floor-rule-rates-outcome). It answers to
obligation E1 of the [generative chain](EMERGENT_ONTOLOGY.md#generative-chain).
The [tests](../tests/operators/test_floor_rate_exchange.py) use an
[exact model](../tests/operators/_floor_rate_exchange.py), and no engine
code runs in them. A [second form](../tests/operators/_floor_fast_model.py)
of that model returns its numbers in less time. The research law of the engine
[executes the exchange](#floor-rule-rates-engine) with the registered
Expansion, Coherence and Silence, on declared cases.

<a id="floor-rule-rates"></a>
## The exchange of capacity with the memory

**The rule.** The law is that of the
[memory chapter](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts): a unit
emits at its level, keeps the time of its last emission and a period,
takes a period only inside the band of the gate of Mutation, and a
relation is written at the emissions of its two units from their stages
and their periods. The exchange adds one rule at every instant of
emission. Take a pair of the medium of which one unit emits at the
instant and the other does not. The one that does not emit multiplies
its rate by `g ** w`, and the emitter divides its own by the same. The
rise `g` is the registered step of Expansion, `1 + 1/(4 pi)`, and the
emitter lowers by its reciprocal, which the contract of Silence admits.
Units that emit at one instant exchange nothing.

The weight `w` has two readings, and the chapter runs both.

- **On the pairs of the medium**, `w = 1`. Every pair with one emitter
  exchanges one step, whatever relation it holds. This is the exchange of
  [Proposition 14](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange)
  on the medium. It reads an emission through every pair of the medium,
  as the write of a relation reads the stages of its two units.
- **On the relations**, `w` is the share of its full conductance that the
  pair held before the instant. Capacity then moves along a relation in
  proportion to it, and two units that hold no relation exchange nothing.
  This reading keeps the admission that the write gives: outside a
  quarter turn of stage or a quarter of period the weight of the write
  is zero, and the relation falls to none.

**The period of a unit alone.** A unit that holds its own period, before
its second emission or after a refusal, holds the period of a unit alone
at its present rate, so that period moves with the rate. A period that a
unit took is the time between its last two emissions, and it stays until
the next one. The model keeps a mark for the first case: comparing two
periods for equality does not tell the two apart to the last digit.

**What the rule adds as premises.** A unit changes its rate at
emissions, which a system may not do
([risk](EMERGENCE_LEDGER.md#ledger-status)). The rise is the registered
one and is not derived. Which of the two readings a unit follows is not
derived either: the first reaches a unit that holds no relation with the
emitter, and the second raises the registered step to a power between
zero and one.

**Proposition 49 (the exchange in the law with the memory).** Let
`N_i(t)` count the emissions of unit `i`, and write `a = ln g`.

1. *The product.* The product of the rates is constant under either
   reading, and so is their geometric mean `G`.
2. *Counting.* On the pairs of the medium
   `ln r_i(t) = ln r_i(0) + a sum_j (N_j(t) - N_i(t))`, summed over the
   pairs of `i`. On the relations each emission of one unit of a pair
   without the other counts by its weight.
3. *One rhythm.* On the pairs of a connected medium the rates stay
   bounded exactly when the counts of every two units stay within a
   bounded difference, and every unit then has the same mean rhythm.
4. *Where it stops.* An instant exchanges nothing exactly when every
   unit that has a pair with an emitter emits at it, on the pairs, or
   holds no relation with it, on the relations. On the pairs of a
   connected medium the exchange stops for good only where the medium
   emits as one.
5. *A change of clock.* Multiplying every rate by `lambda` keeps every
   form, relation, stage and step, and divides every instant and every
   period by `lambda`. The law reads the ratios of the rates only, so
   the rhythm that a medium reaches is `G` times a function of those
   ratios and of the start.
6. *Apart on the relations.* Two units whose periods differ by a
   quarter or more are written no relation, by the fourth statement of
   [Proposition 48](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts).
   Starting unrelated, each holding its own period, they exchange
   nothing and stay as they are. A relation that they held falls by the
   share of a step at every write, so they exchange a finite number of
   steps more.

*Proof.* (1) A step multiplies one rate by `g ** w` and another by its
reciprocal. (2) A unit rises one step for each emission of a unit of one
of its pairs that it does not share and lowers one for each of its own
that the other does not share, and the shared ones cancel in the
difference. (3) The sum of the second statement is the Laplacian of the
medium applied to the counts. On a connected graph a bounded image of
the Laplacian bounds the differences of the counts, and two units whose
counts stay within a bounded difference have one mean rhythm. (4) A step
is taken at a pair with one emitter and a positive weight. On the pairs
an instant without a step has every unit with a pair to an emitter among
the emitters, so on a connected medium every unit emits at it. (5) The
flow reads a rate only in its product with a time. The level and the
write read forms, stages and ratios of periods, the band of the gate
compares a time with the period of a unit alone, and the exchange
multiplies rates. (6) Their weight of periods is zero, and a unit that
holds its own period at an unchanged rate holds it for good.

In the tests the product is kept to twelve digits under both readings,
the steps of a unit on a ring are the emissions of its pairs less its
own, and a run with every rate multiplied by 2.5 has the events of the
first at instants divided by 2.5.

**The steps of a pair.** Two units that exchange with each other only
move the ratio of their rates by `g ** 2`, which is 1.166, at every
step. From a ratio `x_0` they reach the ratios `x_0 g ** (2 k)` and no
other, and the one nearest to one lies between `1/g`, which is 0.926,
and one. Apart, each emission of the faster unit that the slower one
does not share is a step toward one. So the pair climbs until a ratio
that it reaches lies in the window from which the two come to emit as
one, the [capture edge](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts),
and there the exchange stops. A capture edge of `1/g` or less leaves a
ratio inside for every pair of rates. A higher edge `x_C` leaves one
only for a share `|ln x_C| / a` of the ratios.

Read on a pair of the exact model, on the pairs of the medium, for
ratios of 0.97, 0.93, 0.88, 0.80, 0.70, 0.55 and 0.40 from two starts
apart:

| `kappa`, share | Capture edge | Where the fourteen runs end |
| --- | --- | --- |
| 0.1, 1 | 0.91 | As one in all, each at the ratio nearest to one that it reaches. |
| 0.1, 0.1 | 0.95 | As one in ten. From 0.93 and from 0.80 the pair reaches 0.930 and 0.923, or 0.932 and 0.920, all below the edge: the two alternate through the run, each emitting alone, at 1.0007 times the geometric mean of their rates. |
| 0.3, 1 | 0.85 | As one in all. From 0.55 the pair stops at 0.871, the first ratio inside the window, and from 0.40 at 0.860 or one step further, by the start. |
| 0.3, 0.1 | 0.90 | As one in all, each at the ratio nearest to one. |

As one, the two emit within half a percent of the faster rate, so their
rhythm stands at `G` over the square root of the ratio at which they
stopped: between 1.001 and 1.075 times `G` in those runs.

The same pair on the relations ends as one from the ratios 0.97 to
0.80, at ratios between 0.88 and 0.999 that are not those of the steps
and that differ between the two starts in most cases. From 0.70, 0.55
and 0.40 it
exchanges nothing: the two rates and the two rhythms stay as they
began, in all of those runs. That is the sixth statement.

**The least conductance.** The window in which a unit is held behind a
faster one is the hold edge. It is one step of a rate wide when
`x_H(S) = 1/g`, which the closed form of Proposition 48 gives at a sum
of relations of 0.074. At the conductances of the grids, 0.1 and 0.3,
the window holds a ratio for every pair of rates. At 0.05 and 0.03 it
does not, and at 0.05 the pair alternates from the ratios 0.93 and
0.80.

**On a medium.** On the pairs of the medium a unit that emits alone
lowers one step for each of its pairs: by 1.17 on a ring, by 1.26 on a
regular medium of degree three, and by 2.3 and 5.8 on the complete
media of 12 and 24 units. A unit is held behind a faster one over a
window of four thirds at most. So on the pairs of a complete medium one
emission alone throws the emitter out of every window.

**The band of a medium that emits as one.** Let a medium of `n` units
emit as one at a rhythm `rho` with every unit taking the period. By the
gate of Mutation every rate is then at least three quarters of `rho`.
The unit that reaches its level is opened by no wave, so by the second
statement of Proposition 48 `rho` is at most `1 + B` times its rate,
with `B` the sum of its relations. With the first statement,

`rho / G <= (1 + B) ** (1/n) * (4/3) ** ((n - 1) / n)`.

No bound from below is proved. The readings without the exchange give
two tolerances: no unit emitted below 0.95 of its own rate, in 28,512
cases of 28,512, or above 1.02 times the fastest rate that reaches it,
in 28,421. With them and with the hold edge `E` of the medium in place
of three quarters, the band read below is

`0.95 <= rho / G <= 1.02 ** (1/n) * E ** (-(n - 1) / n)`,

whose upper end is 1.20 on the rings at `kappa = 0.1` and 1.30 to 1.32
elsewhere. Where the rhythm stands inside the band depends on how the
rates at rest fill the window, which is not derived. If they fill it
evenly in their logarithms the rhythm stands at `G` over the square
root of the hold edge of one relation: 1.05 at `kappa = 0.1` and 1.15 at
0.3. That is an estimate, stated before the runs.

**What is left to the start, before any run.** On the pairs: at which
of the ratios that it reaches each rate comes to rest, which unit
leads, and whether sets remain that emit at one rhythm and at other
instants. On the relations: the ratios themselves, and which sets stand
more than a quarter apart.

<a id="floor-rule-rates-reading"></a>
## The reading, declared before any run

The 216 cells of the grids of the
[complete media](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-grammar-words)
and of the [media that are not complete](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-medium),
without the gate of the grammar, from the six starts of the
[reading without the exchange](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts),
the seeds 2 to 7, under each of the two readings of the exchange. That
makes 2,592 runs. Each is carried through the twelve windows of its
grid and then over a stretch of 300 events for each unit. Over the
stretch a run records the rhythm of every unit, the mean relation of
every pair, the range of every rate and the steps of the exchange, and
before it the steps of every window.

A run has *one rhythm* when the rhythms of its units lie within one
percent of each other. A unit *keeps one rhythm* in a cell when its
rhythms from the six starts lie within one percent of each other, as in
the reading without the exchange. The exchange *has stopped* in a run
when its stretch holds no step.

| Regularity | Criterion |
| --- | --- |
| N1. One rhythm in a run | The units of a run emit within one percent of each other, in at least nine runs in ten. |
| N2. One rhythm from every start | Every unit of a cell keeps one rhythm from the six starts, in at least nine cells in ten. |
| N3. The band | Every run in which the exchange has stopped and the medium emits as one has its rhythm over `G` inside the band. |
| N4. Where it stops | On the pairs of the medium, every run in which the exchange has stopped emits as one. This checks the fourth statement. |

Recorded with no criterion: the runs in which the exchange has stopped,
and those with no step in the last window before the stretch; the runs
whose parts emit as one and those with no refusal; the product of the
rates and the counting of the second statement; the organizations of a
cell; the rhythm over `G`; the spread of the rhythm across the six
starts of a cell; the largest rate over the smallest in a stretch; all
of it by medium, `kappa`, share and kind of rates; and each cell set
beside the same cell without the exchange.

Each reading is decided as follows. If N1 fails, the third outcome of
the program holds for it: the exchange does not give a medium one
rhythm, and the rates stay a supplied premise there. If N1 and N2
hold, the first outcome holds: a medium reaches one rhythm from every
start, inside the band of what the product of its rates fixes. If N1
holds and N2 fails, the second holds: one rhythm whose value the start
decides, and the spread across the starts is then set against the
width of the band. Whether the rates come to rest is reported apart,
by the runs in which the exchange has stopped. Anything else is named
as found.

**Stated before the runs.**

- *On the pairs of the medium.* N1 is expected to hold in nearly every
  run, as the third statement gives it wherever the rates stay bounded.
  N3 and N4 are expected to hold. N2 is expected to hold in more cells
  than the 92 of 216 of the reading without the exchange and in fewer
  than nine in ten, so the second outcome is expected. The exchange is
  expected to stop in most runs of the rings and in few or none of the
  complete media, where the rates are expected to swing by a factor of
  two to ten without end.
- *On the relations.* N1 is expected to fail: to hold on the complete
  media, where every pair is a pair of the medium, and to fail on media
  of few pairs wherever two neighboring sets stand more than a quarter
  apart. The exchange is expected to stop in nearly every run. N2 is
  expected to fail, with a rhythm that depends on the start more than
  on the pairs.
- Where a medium emits as one, its rhythm is expected near 1.05 times
  `G` at `kappa = 0.1` and 1.15 at 0.3.
- Not known: how many cells keep one rhythm under either reading,
  whether the rates stay bounded in every run of the complete medium of
  24 units, and how long the exchange takes to stop.
- Seen before the declared runs. A pilot of 2026-12-06 on the ring of
  12 units: 24 runs of four cells from the seeds 0 to 2, under an
  earlier form of each reading, all at one rhythm, 1.03 to 1.15 times
  `G`. So one of the six starts of four cells was seen in that form. A
  pilot of 2026-12-07 with the model of this chapter: 14 runs of seven
  cells from the seeds 0 and 1, which the declared reading does not
  use. All 14 have one rhythm, 1.04 to 1.23 times `G`. On the pairs the
  exchange stops in the two runs of a ring of 24 units and in none of
  the eight runs of the complete and regular media. On the complete
  media the rates swing by a factor of up to 2.4 on 12 units and up to
  11 on 24. On the relations it stops in the four runs read, with every
  unit as one.
  The two starts of a cell give rhythms within 2.3 percent of each
  other.
- The pair of the table above was read before the declared runs.

<a id="floor-rule-rates-outcome"></a>
## The outcome of the reading

The 2,592 runs were made once, on 2026-12-07, in 8 hours and 22 minutes
with eleven workers. None broke. They were read once, with the 1,296
runs of the [reading without the exchange](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts)
as the control.

| Regularity | On the pairs of the medium | On the relations |
| --- | --- | --- |
| N1. One rhythm in a run | 1,296 runs of 1,296. Holds. | 836 of 1,296. Fails. |
| N2. One rhythm from every start | 115 cells of 216, where nine in ten are 195. Fails. | 6 of 216. Fails. |
| N3. The band | 351 of the 351 runs that stopped as one. Holds. | 607 of 607. Holds. |
| N4. Where it stops | 351 of the 351 runs that stopped emit as one. Holds. | No criterion. Of the 990 runs that stopped, 607 emit as one. |

**On the pairs of the medium the second outcome holds.** Every run ends
with one rhythm, and the start decides its value in 101 cells of 216.
Across the six starts of a cell the rhythm spreads by 0.7 percent in
the median and by 13.1 percent at most. Set against the width of the
band, that is 2 percent of it in the median and 35 percent at most.
Where a cell does not keep its rhythm, the rhythm moves by 2.5 percent
in the median.

**On the relations the third outcome holds.** The exchange does not
give a medium one rhythm, and the rates stay a supplied premise there.

Whether the rates come to rest is reported apart. The exchange has
stopped in 351 runs of 1,296 on the pairs and in 990 on the relations.

**Recorded.** Each medium has 216 runs and 36 cells under each reading.

| Medium | Stopped, pairs | Cells that keep one rhythm, pairs | One rhythm, relations | Stopped, relations | Cells that keep one rhythm, relations | Cells that keep one rhythm, no exchange |
| --- | --- | --- | --- | --- | --- | --- |
| Complete medium of 12 units | 72 | 25 | 136 | 190 | 0 | 19 |
| Complete medium of 24 units | 72 | 33 | 148 | 197 | 0 | 15 |
| Ring of 12 units | 104 | 22 | 157 | 167 | 2 | 22 |
| Ring of 24 units | 63 | 15 | 154 | 152 | 2 | 18 |
| Regular medium of 20 units | 18 | 16 | 116 | 150 | 1 | 9 |
| Regular medium of 40 units | 22 | 4 | 125 | 134 | 1 | 9 |

- *On the pairs, by parameter.* A cell keeps one rhythm in 71 cells of
  108 at `kappa = 0.1` and in 44 at 0.3, in 32, 33 and 50 of 72 at the
  shares 1, 0.1 and 0.01, and in 36 of 72 with stepped rates and 79 of
  144 with drawn ones. The exchange has stopped in 108 runs of 648 at
  `kappa = 0.1` and in 243 at 0.3.
- *On the relations, by parameter.* A run has one rhythm in 460 runs of
  648 at `kappa = 0.1` and in 376 at 0.3, and in 196, 304 and 336 of 432
  at the shares 1, 0.1 and 0.01. The exchange has stopped in 391 runs
  of 648 at `kappa = 0.1` and in 599 at 0.3.
- *Each cell beside the same cell without the exchange.* On the pairs
  57 cells keep one rhythm with the exchange and without it, 58 only
  with it, 35 only without it and 66 in neither case. On the complete
  media 58 cells of 72 keep it, against 34 without the exchange, and on
  the media of few pairs 57 of 144, against 58. On the relations 6
  cells keep it in both cases, 86 only without the exchange and none
  only with it.
- *Organizations of a cell.* On the pairs one in 121 cells, two in 59,
  three in 28 and four in 8, by the count of the module, which sets
  each run against the first run of its organization. The most frequent
  one holds five starts or more in 148 cells, against 120 without the
  exchange. On the relations one in 12 cells, two in 63, three in 49,
  four in 34, five in 21 and six in 37, and the most frequent one holds
  five starts or more in 36 cells.
- *The rhythm over `G`.* In the runs with one rhythm it lies between
  1.015 and 1.418 on the pairs, with a median of 1.087, and between
  1.019 and 1.202 on the relations, with a median of 1.085. In the runs
  that stopped as one it lies between 1.04 and 1.21 on the pairs and
  between 1.02 and 1.20 on the relations.
- *The spread across the starts on the relations.* 3.0 percent in the
  median and 61 percent at most.
- *The largest rate over the smallest in a stretch.* On the pairs 1.32
  in the median, and at most 1.60 on the media of few pairs, 2.8 on the
  complete medium of 12 units and 20.6 on that of 24. On the relations
  1.30 in the median and 3.9 at most.
- *The product and the counting.* Every run keeps the product of its
  rates to nine digits under both readings, and on the pairs the
  counting of the second statement holds in every run with no step
  missing.
- *The rest.* No step in the last window before the stretch: 351 runs
  on the pairs and 983 on the relations. Every part emits as one
  through the stretch: 1,292 and 1,289. No refusal: 815 and 761.

**Against what was stated before the runs.**

- *On the pairs.* N1 holds in every run, and N3 and N4 hold, as
  expected. N2 holds in 115 cells, more than the 92 without the
  exchange and fewer than nine in ten, as expected, so the second
  outcome is the expected one. The statement on where the exchange
  stops failed on both counts. It stops in 167 of the 432 runs of the
  rings, which is not most of them, and in 144 of the 432 runs of the
  complete media, which is not few. Where it goes on, the largest rate
  over the smallest in the stretch is 2.2 to 2.8 on the complete medium
  of 12 units and 5.8 to 20.6 on that of 24, with a median of 6.2:
  beyond the factor of ten that was stated.
- *On the relations.* N1 fails, as expected, and it was expected to
  hold on the complete media, where it holds in 284 runs of 432: that
  part failed. The statement overlooked the sixth statement of
  Proposition 49, which holds on a complete medium as on any other: two
  sets a quarter apart hold no relation and exchange nothing. The
  exchange was expected to stop in nearly every run and stops in three
  of four. N2 fails, as expected, and the rhythm depends on the start
  more than on the pairs: 3.0 percent in the median against 0.7.
- *The rhythm of a medium that emits as one.* It was expected near 1.05
  times `G` at `kappa = 0.1` and 1.15 at 0.3. On the relations the
  median is 1.06 and 1.12. On the pairs it is 1.04 to 1.06 on the rings
  at `kappa = 0.1`, and at 0.3 the medians of the rings and of the
  regular media lie between 1.10 and 1.15, within a range of 1.04 to
  1.21. On the complete media it is 1.10 to 1.16 at both conductances,
  so the estimate failed there at `kappa = 0.1`: a unit with 11 or 23
  relations has the band of the gate for its hold edge at either
  conductance.
- *What was not known.* A cell keeps one rhythm in 115 cells on the
  pairs and in 6 on the relations. On the complete medium of 24 units
  every run has one rhythm and its rates stay within a factor of 20.6
  over the stretch, which does not prove them bounded. On the pairs
  the exchange stops within the first window in 327 of the 351 runs
  that stop and within the fifth in all of them. On the relations it
  stops within the first window in 661 of 990 and within the fourth in
  897.
- The six starts were not run before, except one start of four cells
  in the earlier form of the rule that the declaration names.

**Read after the runs.** None of this was declared.

- *On the pairs, a medium that does not stop takes turns.* The 945 runs
  whose exchange goes on hold 2 to 19 parts, which emit at one rhythm
  and at different instants. Every part emits as one through the
  stretch in 941 of them. The rates end the stretch where they opened
  it in 810: by the second statement a rate returns whenever a unit
  and the units that it has a pair with have emitted equally often.
  The rate that moves the most moves by one step in
  the median on the rings and by two at most, by three on the regular
  media, by 10 on the complete medium of 12 units and by 21 on that of
  24, where it reaches 36.
- *On the complete media the exchange stops where the rates fit the
  gate.* It stops in the 24 cells whose rates are drawn within 0.15 of
  one, from every start, and the rates end as they began: the medium
  emits as one at the rates supplied. In every other cell of the
  complete media it goes on from every start. On the other media the
  rates of a run that stops end nearer to each other in 205 runs of
  207: the largest over the smallest stands between 1.08 and 1.35 at
  the end, against 1.33 to 2.5 at first.
- *What the start decides on the pairs.* It decides whether a medium
  comes to emit as one and into how many parts it is cut. The six
  starts of a cell all stop in 43 cells, none does in 136 and some do
  in 37, and the rhythm is kept in 33, 78 and 4 of them. They end with
  one count of parts in 96 cells, 79 of which keep the rhythm, and with
  several counts in 120, 36 of which keep it. Where the six all stop
  the rhythm can still differ: on a ring of 12 units two starts rest at
  1.12 and at 1.21 times `G`, each as one set, which a test holds.
- *Units.* On the pairs 2,196 units of 4,752 keep one rhythm, against
  3,835 without the exchange. A run has one rhythm, so a cell that does
  not keep it moves every one of its units, by 2.5 percent in the
  median and 13.1 at most. Without the exchange the unit that moves the
  most moves by 19 percent in the median.
- *Where the rhythm stands.* On the pairs it stands in every run
  between 1.015 times `G` and 0.992 of the fastest rate supplied. In 57
  runs of the complete medium of 24 units whose exchange goes on it
  stands above the upper end of the band, which is derived for a medium
  that emits as one.
- *On the relations, the sets stand a quarter apart.* Of the 460 runs
  without one rhythm, 454 hold two units with a pair whose rhythms
  stand a quarter apart or more, and no such pair holds more than 0.006
  of its full conductance. The exchange has stopped in 370 of them. The
  six others, on the ring of 24 units, hold rhythms 1.7 to 17 percent
  apart with the exchange going on. In 89 runs the rates end further
  apart than they began, up to a factor of 3.9 where no cell begins
  beyond 2.5. A test holds one cell: eleven units of a ring as one, and
  the twelfth at its own rate a quarter below them, with no relation.

**The cost of a run.** The exact model finds the time of the next
emission by sixty halvings, each a flow of the whole medium, and on the
media of few pairs that search takes most of an instant. The
[second form](../tests/operators/_floor_fast_model.py) of the model
locates that time on the modes of the flow, decides by its side every
halving that stands clear of it and flows only the near ones. It also
writes the relations of an instant together and solves the medium once
per instant. Its [tests](../tests/operators/test_floor_fast_model.py)
require the numbers of the exact model with no tolerance, at every
instant of eight cases and over one run of the length of those above.
On four such runs it was 2.2 to 3 times as fast. The declared runs were
made on the first form.

**What this decides.** On the pairs of the medium a shared rhythm is an
outcome of the law: every declared run reaches one, whatever its start,
with the product of its rates kept. Its value is the start's within a
few percent, and the rates are not an outcome. They come to rest only
where the medium emits as one, in 27 runs in a hundred, and elsewhere
they move by steps through the whole stretch. On the relations the
rates stay a supplied premise, and the exchange leaves the start more
than it has without any exchange: 6 cells keep one rhythm, against 92.

The step rests on premises that it does not derive. A unit changes its
rate at emissions, by the registered rise. On the pairs an emission is
read through every pair of the medium, whatever relation it holds, so
the supplied medium carries the exchange as it carries the write.

What the outcome hands on. To the identity of an organization (E2): on
the pairs an organization is a medium of one rhythm cut into parts that
emit in turn, and the start decides the cut. To time (E3): a rhythm
that a whole medium shares, read across starts with a spread of 0.7
percent in the median, and by the second statement a rate that is a
function of counts of emissions. To nearness (E4): which pairs can
relate also decides where capacity moves.

Limits. One rise, the registered one. Six media of 12 to 40 units, six
starts, no lattice and no hub. The gate of the grammar was not run with
the exchange. The reading runs on the exact model, and the research law
is set against it on seven short cases.

<a id="floor-rule-rates-engine"></a>
## The exchange in the research law

`run_floor_resonance` executes the exchange with two options: `exchange`
for the rise and `exchange_on` for the reading. Once every event of an
instant has run, and before any flow, each unit that has a pair with an
emitter of the instant and did not emit executes the registered
Expansion (VAL) at the rise, with its form part off, and then the
registered Coherence (IL). Each emitter executes the registered Silence
(SHA) at the reciprocal factor. On the relations the factor of a unit
is the rise to the sum of the shares that its pairs held. The law
checks that every capacity moved by its declared factor and that no
form moved. It then gives every unit that keeps the period of a unit
alone that period at its present rate.

Every stage runs under the live grammar of the graph, with a refused
stage as an error. Coherence follows Expansion as in the
[exchange of the earlier chapters](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-capacity-exchange),
since the grammar counts Expansion as a destabilizer. No stage was
refused in the cases below.

The law learns that an instant has closed from its next event. It then
returns the graph to the close of the instant, exchanges, and flows
again at the capacities that the exchange leaves, so an instant with a
step costs one flow more.

The [tests](../tests/operators/test_floor_rate_exchange_engine.py) set
the law against the exact model on seven cases, with the gate of
Mutation and the write that reads the periods: four of a pair and three
of a ring of four units, under both readings. In each the law has the
instants of the model within `1e-7`, its relations within `5e-6`, its
memory, its refusals and its breaks, the rate of every unit within
`1e-7` and the steps of every unit. In one of them a pair alternates
without coming to emit as one, and in another it climbs three steps.

Limits. The option excludes the words of the law, so the gate of the
grammar and the reading of Coherence were not run with the exchange.
The factor of Silence is the reciprocal of the registered rise, which
is derived, and on the relations the factor of Expansion is a power of
the registered one. A run that `max_events` stops inside an instant
leaves the exchange of that instant undone. The declared reading runs
on the exact model and not on this law.

<a id="floor-rule-rates-narrowed"></a>
## Narrowed by a later reading

Noted on 2026-12-09. The section on the steps of a pair reads fourteen
runs for each of four cells, and finds every pair as one at a full
conductance of 0.1 and a share of one, where the window of capture is
more than a step wide. The window does hold a ratio that every pair
reaches. A pair can still be held apart before a wave opens it: two
units that take turns with no relation are written none while the ratio
of their rates after emission lies within about half a step of one, by
the fifth statement of
[Proposition 64](FLOOR_NUMBERS.md#floor-rule-numbers), and they then
take turns for good. Of 60 declared pairs of that cell 8 end so, and of
120 of a look 15
([reading](FLOOR_NUMBERS.md#floor-rule-numbers-outcome)).
