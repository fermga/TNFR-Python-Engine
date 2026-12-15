# One tolerance for three: the line of the numbers of the set

<a id="pulse-tolerance-status"></a>
**Status.** A chapter of the
[floor rule set](FLOOR_EMISSION_ORGANIZATION.md#floor-rule-set-as-it-stands),
the reference law of the canon ([pulse foundations](PULSE_FOUNDATIONS.md)).
It answers the question that the
[research program](RESEARCH_PROGRAM.md#research-current-question) selected
at the closing of step 36 and that the owner opened on 2026-12-12: whether
one tolerance can stand for the three that the set receives by hand. It
answers to obligation E10 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain), with E2. It
hands the later steps either a set with two numbers fewer, whose adoption
is then a decision, or the statement that the three tolerances of the set
cannot be one.

It adds no rule and adopts none. [Proposition 65](#pulse-tolerance-line)
is proved for the law as stated. The
[reading](#pulse-tolerance-declaration) runs on the
[exact kernel](../src/tnfr/pulse/kernel.py) of the engine. Its declaration
was written before the reserved starts were run, and its
[outcome](#pulse-tolerance-outcome) after. Statements are marked as
proved, as solved or observed at stated parameters, or as open. Nothing
here is compared with data.

<a id="pulse-tolerance-question"></a>
## What is asked

[Proposition 64](FLOOR_NUMBERS.md#floor-rule-numbers) found that three of
the four numbers that the set receives by hand are each a *tolerance of a
rate*: the largest share by which a rate may fall short of a rhythm while
its unit is held to that rhythm.

| Number | Where the law reads it | Its tolerance |
| --- | --- | --- |
| The rise `g` | The exchange holds two units with no relation that take turns within one step. | `1 - 1/g` |
| The full conductance `kappa` | The wave holds a unit with those that open it down to the wave edge `x_H(S)` of their rhythm, with `S` the sum of its relations with them. | `1 - x_H(kappa)` for one unit that opens another |
| The quarter turn `q` | The gate lets a unit take a period down to `1 - q` of its own. | `q` |

At the registered rise and quarter turn they are 0.074, 0.097 or 0.242 at
a full conductance of 0.1 or 0.3, and 0.25. The founding document names
one tolerance between two frequencies that couple, and gives it no value.
The question is what the set does where the three are one number: whether
the declared media still come to rest and are cut there, and what that
one number then orders.

<a id="pulse-tolerance-line"></a>
## The line of one tolerance

**Definitions.** `x_H(S) = ln(1 + 1 / (1 / (e - 1) + S))` is the wave edge
of [Proposition 48](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts), and
`S(y) = 1 / (exp(y) - 1) - 1 / (e - 1)` the sum of relations at which it
is `y`. The *line* is the set of the points `(q, g, kappa)` at which the
three tolerances are one number `tau` for one unit that opens another.
Rates are written in the unit in which a unit alone has a rhythm equal to
its rate, as in Proposition 64. A medium is *at rest* when its units
repeat one cycle in which each emits once and takes that period. The
*rate at which the gate reads a unit* is the rate that the unit holds
when it emits, before the exchange of that instant lowers it. Two units
of a pair *take turns* when each emits once between two emissions of the
other, and `u` is then the rate of the first after its emission over that
of the second after its own.

**Proposition 65 (one tolerance).**

1. *The line.* For every `tau` between zero and one exactly one point
   holds the three tolerances at `tau`:

   `q = tau`, `g = 1 / (1 - tau)`, `kappa = S(1 - tau)`.

   Along it the full conductance grows from zero without bound. It
   starts below the tolerance, at `e / (e - 1) ** 2` of it, which is
   0.921, and equals it at one tolerance, 0.073735, where the rise is
   1.079605.
2. *One edge for every number of units that open.* A unit that emits as
   one with a set stays so down to the hold edge of Proposition 48, the
   larger of `1 - q` and `x_H(kappa d)` for `d` units that open it. On
   the line that edge is `1 - tau` of the rhythm of the set for every
   `d`: the two agree for one unit that opens, and with more the wave
   would hold further and the gate binds. Off the line, at a full
   conductance below `S(1 - q)`, the edge is that of the wave while
   `kappa d` stays below `S(1 - q)`, and it reads the number `d`.
3. *The gate at rest.* At every point of the numbers, a unit that takes
   a period `P` is read by the gate at a rate of at least `1 - q` of the
   rhythm `1 / P`. So no unit of a medium at rest is read slower than
   `1 - q` of the rhythm of the medium. A unit that holds no relation
   between two of its emissions is not refused at the second, and is
   read there at the reciprocal of the time between them or above.
4. *A pair held by the exchange.* On the line two units of a pair that
   take turns with no relation keep one rhythm exactly when
   `1 - tau < u < 1 / (1 - tau)`. They are written no relation exactly
   when `u_tau < u < 1 / u_tau`, with

   `u_tau = (1 - tau + tau ** 2) / (1 - tau ** 2)`.

   That window lies inside the first, takes `1 - 2 tau` of it to the
   first order, and closes at a tolerance of a half.

*Proof.* (1) By the third statement of Proposition 64 the tolerance of
the exchange is `1 - 1/g`, that of the wave of one full relation
`1 - x_H(kappa)` and that of the gate `q`. Each grows strictly with its
own number, so each equation has one solution, and `x_H(S) = y` at
`S = S(y)` by the fourth statement of that proposition. `S` falls from
no bound at zero to zero at one and is convex, so `S(1 - tau)` grows
from zero, with the slope `e / (e - 1) ** 2` there, and is convex in
`tau`: it lies below `tau` at first and crosses it once. (2) The hold
edge is the fifth statement of Proposition 48. `x_H` falls as its sum
grows, and `x_H(kappa) = 1 - tau = 1 - q` on the line, so
`x_H(kappa d) < 1 - q` for `d` above one. The part of the gate is exact.
The part of the wave carries what the third statement of Proposition 48
leaves out, which is of the order of the relations of the unit. (3) The
gate lets a unit take the time `P` since its last emission as its period
only when `P` is at least `1 - q` of the period of the unit alone, which
is the reciprocal of the rate that it holds then, before the exchange of
the instant. The exchange lowers a rate only at an emission of its unit,
so between two of its emissions the rate of a unit only rises. A unit
with no relation flows alone and is opened by no other, so the time that
it takes from its rise to its level is at least its own period at the
last of those rates. (4) Put `q = tau` and
`g - 1 = tau / (1 - tau)` in the third and the fifth statements of
Proposition 64: `u_q = (1 + q (g - 1)) / (1 + (1 - q) (g - 1))` becomes
`(1 - tau + tau ** 2) / (1 - tau ** 2)`, which is one at `tau = 1/2`.

| `tau` | `q` | `g` | As a power of the registered rise | `kappa` | `u_tau` |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 0.05 | 1.0526 | 0.67 | 0.0487 | 0.955 |
| 0.0737 | 0.0737 | 1.0796 | 1 | 0.0737 | 0.937 |
| 0.1 | 0.1 | 1.1111 | 1.38 | 0.1031 | 0.919 |
| 0.15 | 0.15 | 1.1765 | 2.12 | 0.1645 | 0.893 |
| 0.2 | 0.2 | 1.25 | 2.91 | 0.2340 | 0.875 |
| 0.25 | 0.25 | 1.3333 | 3.76 | 0.3133 | 0.867 |
| 0.3 | 0.3 | 1.4286 | 4.66 | 0.4045 | 0.868 |
| 0.35 | 0.35 | 1.5385 | 5.63 | 0.5103 | 0.880 |
| 0.5 | 0.5 | 2 | 9.05 | 0.9595 | 1 |

Two points of the line hold a registered value. At the tolerance of the
registered step, 0.0737, the rise is the registered one, and the full
conductance is that tolerance within three parts in a hundred thousand.
At the registered quarter turn the rise is `4/3` and the full conductance
0.3133. The registered set stands on neither: its three tolerances are
0.074, 0.097 or 0.242, and 0.25.

**Solved: the edge beside one, two and three units.** A set of units of
rate one and one slower unit, all related whole and started together, on
the exact kernel. The rate of the slower unit is lowered by steps of
0.002 from the state that the run before left, and the lowest ratio is
kept at which it still shares every emission, the gate refuses nothing
and the exchange never acts.

| Point | One unit | Two units | Three units |
| --- | --- | --- | --- |
| Line, 0.1 | 0.900 | 0.900 | 0.900 |
| Line, 0.15 | 0.850 | 0.850 | 0.850 |
| Line, 0.25 | 0.746 | 0.746 | 0.746 |
| Line, 0.35 | 0.642 | 0.642 | 0.642 |
| Registered, `kappa = 0.1` | 0.902 | 0.822 | 0.754 |
| Registered, `kappa = 0.3` | 0.750 | 0.746 | 0.746 |

On the line the edge is one for the three. Over the rhythm of the set,
which the slower unit lowers a little, it is `1 - tau` within 0.002, the
step by which the rate is lowered. Off the line, at a full conductance of
0.1, the three are those that Proposition 48 solved on the exact model
with the gate left out: 0.901, 0.821 and 0.753. At 0.3 the gate binds
from two units on.

**Solved: pairs along the line.** Two units on one pair with no relation
at the start, at 29 start ratios within one step on either side of one
and a lag of 0.4, at tolerances of 0.1, 0.15 and 0.25. Of the 29 pairs
17, 17 and 13 end apart, and the others as one. Each of those that end
apart holds no relation and one rhythm, at the lag of the fifth statement
of Proposition 64 within `1e-8`, with its ratio inside the window of the
fourth statement above. At a tolerance of 0.35, in a look that no test
holds, 10 of the 29 end apart: 2 of them hold a relation, and 2 stand
outside the window.

[Tests](../tests/pulse/test_pulse_tolerance_reading.py) hold the closed
forms to those of the [reading of the numbers](FLOOR_NUMBERS.md), which
another module owns, and the two tables above on the kernel.

<a id="pulse-tolerance-seen"></a>
## Seen before the declared reading

Everything in this section was run on the pilot starts 0 and 1. It is
prior information and no part of the reading.

**A first look along the line.** Ten tolerances from 0.05 to 0.5 and the
registered point at full conductances of 0.1 and 0.3, on the five media
of the earlier readings, two kinds of rates and two shares: 480 runs of a
formation of 1,200. The mean number of parts of a run fell from 10.5 at a
tolerance of 0.05 to one at a half, and no run emitted as one below a
tolerance of 0.25.

**The length of a formation.** Five runs that moved were run for a time of
6,000. Four of them, on the two media in which every pair can relate, keep
their cut and the spread of their intervals to the end: they do not come
to rest. The fifth, a ring at a tolerance of 0.05, settles between 1,200
and 2,400. The reading takes a formation of 2,400.

**The spread over the tolerance.** The law reads the tolerance in the
logarithms of the rates and as a share of a turn, so the cut is not a
function of the spread of the rates over the tolerance alone. On 144
pilot runs of four of the media at a share of one, with rates that step
over 0.1 to 0.4 in all, at tolerances of a third to twice that spread:
where the tolerance is twice the spread 15
runs of 16 emit as one; where the two are equal a torus of 36 units is
cut in 3.5 parts at a spread of 0.1 and is one at 0.3; where the spread
is three times the tolerance it is cut in 12.5 parts at 0.1 and in 6 at
0.3.

**The instrument on the pilot starts.** The grid of the declaration below,
on the starts 0 and 1: 440 runs, made twice, with the same rows both
times. Of them 364 are at rest.

| Tolerance | At rest, of 20: share of 1, and tied | Emit as one | Mean number of parts | Mean coherence |
| --- | --- | --- | --- | --- |
| 0.05 | 18, 17 | 0, 0 | 10.25, 10.00 | 0.32, 0.34 |
| 0.0737 | 15, 17 | 0, 0 | 8.90, 7.50 | 0.44, 0.44 |
| 0.1 | 16, 16 | 0, 0 | 8.15, 6.85 | 0.46, 0.47 |
| 0.15 | 12, 12 | 0, 0 | 4.65, 4.35 | 0.58, 0.56 |
| 0.2 | 11, 10 | 0, 0 | 3.35, 3.05 | 0.76, 0.72 |
| 0.25 | 16, 16 | 6, 6 | 2.20, 2.40 | 0.87, 0.88 |
| 0.3 | 20, 20 | 14, 14 | 1.60, 1.40 | 0.96, 0.97 |
| 0.35 | 20, 20 | 17, 16 | 1.15, 1.20 | 0.99, 0.98 |
| 0.5 | 20, 20 | 20, 20 | 1.00, 1.00 | 1.00, 1.00 |
| Registered, `kappa = 0.1` | 18, 18 | 4, 4 | 3.15, 3.00 | 0.79, 0.78 |
| Registered, `kappa = 0.3` | 16, 16 | 9, 9 | 1.95, 1.80 | 0.89, 0.88 |

The three media of few pairs for a unit rest in 207 of their 216 runs of
the line. The two in which every pair can relate rest in 89 of 144, and
move in all 32 of their runs at tolerances of 0.15 and 0.2. The
registered point moves on the medium of 24 units as well, in the runs
whose rates step. In every run at rest the gate refuses nothing over the
stretch read, where it refuses in 70 of the 76 runs that move. Every
unit of a run at rest is read by the gate at `1 - q` of its rhythm or
above, by `2.8e-4` of it at the least, and the medium holds one rhythm,
between 1.004 and 1.170 times the geometric mean of its rates. The
exchange keeps the product of the rates in the 440. A run at
the tied share has the kind and the parts of the run at a share of one
from the same start in 130 pairs of runs of 220.

<a id="pulse-tolerance-declaration"></a>
## The reading, declared before the reserved starts were run

**The instrument.** The module
[`tests/pulse/_pulse_tolerance_reading.py`](../tests/pulse/_pulse_tolerance_reading.py)
owns the runs and is kept as it ran. Its SHA-256, with line endings as the
repository stores them, is
`4b617c09f8b1c4472832cc861e42ad2058be6425c4ff7bdea75c60e3c27e95cd`.
Every run is made on the exact kernel, at a point of the numbers that the
kernel takes as its arguments, and the sources that it runs are copied
with their digests when the grid is launched.

**A run.** One medium, one kind of rates, one start, one point of the
numbers and one share of a step.

- *Media.* Five: 12 and 24 units of which every pair can relate, a ring
  of 24, a torus of 6 by 6 and a random medium of 20 units with three
  pairs each.
- *Rates.* Two kinds: rates that step down by three tenths in all over
  the units, and rates drawn within fifteen hundredths of one. The slowest
  rate is 0.70 of the fastest in the first kind and 0.75 of it in the
  second. The rates of a medium are the same at every start.
- *Start.* Forms between 0.02 and 0.98 of a boost above the floor, drawn
  with the seed of the start. No pair holds a relation.
- *Points.* Nine of the line, at tolerances of 0.05, 0.0737, 0.1, 0.15,
  0.2, 0.25, 0.3, 0.35 and 0.5, and two beside it: the registered rise and
  quarter turn at full conductances of 0.1 and 0.3.
- *Shares.* One, and the share `1 - 1/e` at which a relation forgets
  between two writes what a form falls in one cycle, the candidate tie of
  the [decision on the share](FLOOR_NUMBERS.md#floor-rule-numbers-decided).
- *Length.* The run flows for a time of 2,400, its *formation*, and is
  then read over a time of 300, its *stretch*.

**What is read of a run.** The parts of the stretch and its kind, *one*,
*settled* or *moving*, as the [reading at rest](PULSE_REST.md#pulse-rest-declaration)
defines them, and a medium *rests* in the first two. The rhythm of every
unit over the stretch. The rate at which the gate read every unit at its
last emission, over that rhythm. The geometric mean of the rates at the
start and at the end. The relations at the end and their share of the
full conductances, the coherence of the medium. The refusals of the gate
over the stretch.

**The grid.** The eleven points, the two shares, the five media, the two
kinds of rates and the four starts 4, 5, 6 and 7, which no look and no
reading of the line has run: 880 runs. They are run once. A run that fails
is missing and is said so.

**The criteria.** A criterion with two shares has to hold at each.

| Criterion | What has to hold | Kind |
| --- | --- | --- |
| C1 | In every run at rest in which the gate refuses nothing over the stretch, every unit is read by the gate at `1 - q` of its rhythm or above, within `1e-9`. | A control: the third statement of Proposition 65. A failure is a defect of the instrument or of the proof, and stops the reading. |
| C2 | In every run the geometric mean of the rates at the end is that of the start within `1e-9`. | A control: the exchange keeps the product of the rates ([Proposition 49](FLOOR_RATES.md#floor-rule-rates)). |
| T1 | Along the nine tolerances of the line the mean number of parts of a run rises nowhere by more than 0.25 from one to the next and is smaller at the last than at the first, and the mean coherence falls nowhere by more than 0.02 and is larger at the last. | The tolerance orders the cut. On the pilot starts both are monotone. |
| T2 | At a tolerance of a half every run emits as one. At tolerances of 0.2 and below, which are under the spread of the rates of both kinds, none does. | One above, none below. On the pilot starts 20 of 20 and none of 100, at each share. |
| T3 | From a tolerance of 0.3 on, at least nine runs in ten are at rest. | On the pilot starts 60 of 60. |
| T4 | Every run at rest holds one rhythm, within one part in a million, at the geometric mean of its rates or above. | The regularity N5 of the reading of the numbers, which the sixth statement of Proposition 64 proves where no unit holds a relation. |
| T5 | At a tolerance of a quarter turn the runs at rest are no fewer than those of the registered point at a full conductance of 0.3, less a tenth of the runs, and the mean numbers of parts of the two differ by one at the most. | Whether the line reproduces the registered organization where it shares the registered quarter turn. On the pilot starts 16 against 16, and 2.2 against 1.95. |
| T6 | On the three media of few pairs at least nine runs in ten of the line are at rest. | On the pilot starts 207 of 216. |
| T7 | On the two media in which every pair can relate at least nine runs in ten move at tolerances of 0.15 and 0.2. | A limit of the line. On the pilot starts 32 of 32. |
| T8 | In no run at rest does the gate refuse over the stretch. | A regularity, and no consequence of a proof: the write can hold whole a pair whose periods stand in a whole proportion, with a unit that takes no period. On the pilot starts none of 364. |

**Counts, with no criterion.** For every point and share: the runs of each
kind, the mean number of parts, the mean share of the units that emit
alone, the mean coherence and the range of the rhythm over the geometric
mean of the rates. The mean number of parts by medium. How often a run at
the tied share has the kind and the parts of the run at a share of one
from the same start. The least margin of the gate over the runs at rest.

**What an outcome says.** If the controls and T1, T2, T3 and T6 hold, the
three tolerances of the set can be one: on the line the set still comes to
rest and is cut, and one number orders its cut, from many parts to one. If
T5 holds as well, the line gives at the registered quarter turn the
organization of the registered set at a full conductance of 0.3, so a set
with that one tolerance reads no number of its own among the three. T7
says where the line does not come to rest, which the registered point
shares on the medium of 24 units in the pilot runs. T8 says whether the
third statement of Proposition 65 bounds every medium at rest that is
read: where it fails, a unit rests without taking its period, and those
runs are listed. If T3 or T6 fails, the
set does not come to rest on the line, and the three tolerances cannot be
one without that loss. If T1 fails, the tolerance does not order the cut.
Whatever the outcome no number is adopted: the choice of a set on the line
is a decision that this reading only informs.

**The budget.** One run of the grid on eight processes. The 440 pilot runs
took 5 minutes and 47 seconds and 6 minutes and 15 seconds, so the 880
runs should take about twelve.

<!-- The declaration ends here. What follows was written after the runs. -->

<a id="pulse-tolerance-outcome"></a>
## The outcome of the reading

The 880 runs were made once, on 2026-12-15, in 12 minutes and 32 seconds
on eight processes, and none is missing. Together they hold 8,998,766
instants. Of their stretches 279 are at rest as one, 449 are settled and
152 move. What follows is observed on those runs, at the declared numbers
and from the declared starts, on exact arithmetic that carries no
certificate of its rounding. Nothing is compared with data.

| Criterion | Outcome | Count |
| --- | --- | --- |
| C1, the gate at rest | Holds | In the 728 runs at rest every unit is read by the gate at `1 - q` of its rhythm or above, by `2.8e-4` of it at the least. |
| C2, the product of the rates | Holds | In the 880 runs, within `7.4e-14`. |
| T1, the tolerance orders the cut | Holds | At each share the mean number of parts falls at every tolerance of the line and the mean coherence rises at every one: the table below. |
| T2, one above and none below | Holds | At a tolerance of a half 40 runs of 40 emit as one, and at 0.2 and below none of 200, at each share. |
| T3, rest from a tolerance of 0.3 | Holds | 117 runs of 120 at a share of one, and 120 of 120 at the tied share. The three that move, at 0.3, are one run of the torus and two of the random medium. |
| T4, one rhythm at the mean or above | Holds | In the 728 runs at rest, between 1.004 and 1.170 times the geometric mean of the rates. |
| T5, beside the registered point at the quarter turn | Holds | 32 runs of 40 at rest against 33, with 2.1 parts against 1.95, at a share of one; 32 against 34, with 2.425 against 1.8, at the tied share. |
| T6, the media of few pairs rest | Holds | 409 runs of 432 of the line. |
| T7, the media of every pair move in the middle | Holds | 64 runs of 64 at tolerances of 0.15 and 0.2. |
| T8, at rest the gate refuses nothing | Holds | None of the 728 runs at rest holds a refusal over its stretch. Of the 152 that move, 141 do. |

| Tolerance | At rest, of 40: share of 1, and tied | Emit as one | Mean number of parts | Mean coherence |
| --- | --- | --- | --- | --- |
| 0.05 | 36, 35 | 0, 0 | 9.4, 9.875 | 0.37, 0.34 |
| 0.0737 | 31, 34 | 0, 0 | 8.775, 7.775 | 0.42, 0.44 |
| 0.1 | 32, 32 | 0, 0 | 7.925, 6.775 | 0.49, 0.47 |
| 0.15 | 24, 24 | 0, 0 | 4.4, 4.4 | 0.56, 0.56 |
| 0.2 | 20, 20 | 0, 0 | 3.4, 3.225 | 0.73, 0.71 |
| 0.25 | 32, 32 | 12, 12 | 2.1, 2.425 | 0.89, 0.86 |
| 0.3 | 37, 40 | 27, 27 | 1.45, 1.575 | 0.97, 0.96 |
| 0.35 | 40, 40 | 35, 37 | 1.15, 1.1 | 0.99, 0.99 |
| 0.5 | 40, 40 | 40, 40 | 1, 1 | 1.00, 1.00 |
| Registered, `kappa = 0.1` | 36, 36 | 8, 8 | 3.3, 3.375 | 0.79, 0.78 |
| Registered, `kappa = 0.3` | 33, 34 | 17, 16 | 1.95, 1.8 | 0.88, 0.88 |

**The three tolerances of the set can be one.** The controls and T1, T2,
T3 and T6 hold, which is the first outcome that the declaration names. On
the line the set comes to rest in 589 runs of 720 and is cut, and the one
number orders the cut of the declared media, from 9.4 parts in the mean
at a tolerance of 0.05 to one part at a half. A set on the line reads the
tolerance and the share of a step where the set as it stands reads four
numbers. The reading adopts nothing: whether the set takes one tolerance,
and which, is a decision, which was taken
[after it](#pulse-tolerance-decided).

**The order is that of the mean over the media.** By medium, over the two
kinds of rates, the four starts and the two shares, with the number of
the 16 runs that move in brackets where any does:

| Tolerance | 12 units, every pair | 24 units, every pair | Ring of 24 | Torus of 36 | Random, 20 |
| --- | --- | --- | --- | --- | --- |
| 0.05 | 7.25 | 2.44 | 8.06 (9) | 17.94 | 12.50 |
| 0.0737 | 3.31 | 5.38 (12) | 6.81 (3) | 15.00 | 10.88 |
| 0.1 | 2.00 | 6.06 (16) | 4.38 | 13.00 | 11.31 |
| 0.15 | 2.06 (16) | 2.06 (16) | 5.81 | 5.38 | 6.69 |
| 0.2 | 2.12 (16) | 2.25 (16) | 4.56 | 3.50 (8) | 4.12 |
| 0.25 | 1.75 (8) | 1.50 (8) | 3.81 | 1.56 | 2.69 |
| 0.3 | 1.00 | 1.00 | 2.94 | 1.19 (1) | 1.44 (2) |
| 0.35 | 1.00 | 1.00 | 1.62 | 1.00 | 1.00 |
| 0.5 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Registered, `kappa = 0.1` | 1.50 | 1.62 (8) | 2.38 | 6.38 | 4.81 |
| Registered, `kappa = 0.3` | 1.50 | 1.62 (8) | 1.44 | 2.94 (5) | 1.88 |

The torus falls at every tolerance. The other four do not: the medium of
24 units in which every pair can relate rests in 2.44 parts at 0.05 and
moves in 6.06 at 0.1, and the ring holds 4.38 parts at 0.1 and 5.81 at
0.15. The tolerance orders the cut of the grid and not that of each
medium.

**Where the line does not rest.** The two media in which every pair can
relate rest in 180 of their 288 runs of the line. They move in all 64 at
tolerances of 0.15 and 0.2, in 28 of 32 on the medium of 24 units at
0.0737 and 0.1, and in 16 of 32 at a quarter turn, those whose rates
step. The registered point moves on the medium of 24 units in 16 runs of
32, those whose rates step, and at a full conductance of 0.3 on the torus
in 5 of 16. The media of few pairs move in 23 runs of 432: the ring in
12, at the two lowest tolerances, the torus in 8 at 0.2 and in one at
0.3, and the random medium in 2 at 0.3.

**At the registered quarter turn the counts agree and the media do
not.** T5 holds on the counts over the five media. Medium by medium the
two points differ. With rates that step, the medium of 12 units moves on
the line in its 8 runs and rests in parts at the registered point. The
torus with drawn rates emits as one on the line in its 8 runs and moves
in 5 at the registered point. The ring and the random medium rest in
parts in their 32 runs of the line, where 15 of them emit as one at the
registered point. The rise of the line there is `4/3`, which is 3.76
registered steps.

**Recorded with no criterion.**

- *A medium that emits as one on the line holds the rates of its start.*
  In the 230 runs of the line that emit as one the exchange left no step
  on any unit. At the registered point with a full conductance of 0.3 it
  moved the rates in 17 of the 33 that emit as one.
- *Where a medium first emits as one.* By the third statement of
  Proposition 65 a medium emits as one only where its slowest unit is
  read at `1 - tau` of its rhythm or above. In the runs that emit as one
  at the lowest tolerance at which their medium does, the slowest unit
  is read 0.224 to 0.247 below the rhythm with the drawn rates and 0.264
  to 0.292 below it with the rates that step, by the medium. The two
  media in which every pair can relate emit as one in every run at the
  first tolerance of the grid above those shares, 0.25 with drawn rates
  and 0.3 with rates that step. The media of few pairs do not. The ring
  emits as one in none of 16 runs at 0.3 and in 8 at 0.35, the random
  medium with drawn rates in none of 8 at 0.25 and in 3 at 0.3, and the
  torus with rates that step in 5 of 8 at 0.3: there the start decides.
- *The share of a step.* A run at the tied share has the kind and the
  parts of the run at a share of one from the same start in 261 pairs of
  runs of 440. Every criterion holds at each of the two shares.
- *The exchange.* In the runs at rest the steps that it leaves on a
  unit are whole within `2.1e-13`, and 20 at the most.

**Limits.** Five media of 12 to 36 units, two kinds of rates whose
slowest is 0.70 and 0.75 of the fastest, four starts and nine tolerances.
What a tolerance does to a medium is read against those rates: at a
tolerance of a half every declared medium is one, and the reading says
nothing of rates spread wider. The third statement of
Proposition 65 bounds the tolerance from which a medium can emit as one,
and nothing gives the tolerance from which it does from every start.
Nothing here gives the tolerance a value.

<a id="pulse-tolerance-record"></a>
**The record of the runs.** The runs, the copies of the sources that
made them and their digests are kept outside the repository, with the
runs of the looks and of the pilot starts. The declaration above is the
first 19,831 bytes of this chapter as the repository stores it, with the
SHA-256 `cf343bfcc57b2d52ace761b12f1687a438801b0b761e34708af7777647b21cd4`.
The file of the 880 runs has the SHA-256
`a379dae920413b5c972b1d238e77e6b71edf3560515f201636732a8eddd289e5`. They
were made at the commit `d2cda183a` of the repository with the instrument
and its tests added, on Python 3.13.6 with NumPy 2.5.3 and NetworkX
3.6.1. Reading that file with `--read` gives the counts above.

<a id="pulse-tolerance-decided"></a>
## The decision: one tolerance for the relations, and a step that is not tied

**Decided on 2026-12-15.** The owner handed the decision over that day,
to be taken from the structure and the dynamics of the paradigm: whether
the set takes one tolerance, and which. It takes one for its relations,
and it leaves the step of the exchange as it stands.

1. *The full conductance of the set is the one at which the wave of one
   relation holds as far as the gate:* `kappa = S(1 - q)`, which is 0.3133
   at the registered quarter turn. The quarter turn that the two weights
   of the write and the gate read is then also what one relation holds.
2. *The rise of the exchange is not tied to it.* It stays the registered
   step of Expansion, a supplied number.

The set reads three supplied numbers where it read four: the quarter
turn, the rise and the share of a step.

**Why the full conductance.** The write relates two units whose periods
stand in a ratio above `1 - q`, by the fourth statement of Proposition
48, and one relation holds a unit as one with another down to the hold
edge. Below `S(1 - q)` the write relates pairs that their relation cannot
hold as one: at a full conductance of 0.1, a pair between 0.75 and 0.90
of each other. Above it one relation opens a unit before its memory takes
the period. At `S(1 - q)` the two agree, and by the second statement of
Proposition 65 it is the least full conductance at which the edge of a
unit is that of its own gate for every number of units that open it. It
reads a number that the set already reads three times and the constant
of the flow, and it removes a supplied number that had no source. The tie
is a premise: nothing derives that the wave and the gate have to tolerate
alike.

**Why not the rise.** Three things, the first derived and the others
seen on solved pairs and on the runs of the reading.

- *A step is counted by pair.* The exchange moves a unit one step for
  each of its pairs with one unit that emitted. A unit with three pairs
  that emits alone divides its rate by 1.26 at the registered rise, and
  by 2.37 on the line at a quarter turn. The tolerance of the exchange is
  that of a pair, and those of the wave and of the gate are those of a
  unit, so a step as large as the tolerance of the gate carries a unit of
  several pairs past it at one emission.
- *On the line the exchange holds apart pairs that the tolerance
  admits.* Of 100 pairs with start ratios from 0.76 to one, at four lags,
  all inside the quarter of the gate: on the line at a quarter turn 62
  end as one and 38 take turns with no relation, which are every pair of
  a ratio of 0.84 or less and two of the four at 0.85. At the registered
  rise with the full conductance above all 100 end as one, as they do at
  a full conductance of 0.3.
- *A finer step leaves fewer parts.* The
  [reading of the numbers](FLOOR_NUMBERS.md#floor-rule-numbers-outcome)
  moved the rise alone: 1.45 parts in the mean at a quarter of the
  registered step and 6.65 at four times it. On the runs above, the media
  in which every pair can relate move in 108 of their 288 runs of the
  line, against 16 of 64 at the registered point.

The three tolerances of the set can be one, and the set is more coherent
with two: the tolerance of its relations is one number, and the step by
which a rate adapts stays finer than it.

**What was looked at for the decision.** Pilot starts and solved pairs,
which are prior information and no declared reading. The 100 pairs above,
on the exact kernel. And the five media with the two kinds of rates, from
the starts 0 and 1 at the two shares, at the registered rise and the full
conductance of the decision: of 40 runs 15 emit as one, 17 are settled
and 8 move, in 1.95 and 1.85 parts in the mean at the two shares, against
18, 14 and 8, in 1.95 and 1.8 parts, at a full conductance of 0.3. In 32
runs of the 40 the kind and the parts are those of the run at 0.3, and
the kinds differ in three runs of the ring. No run at rest holds a
refusal of the gate.

**What it changes and what it costs.** The declared readings of the
record were made at full conductances of 0.1 and 0.3, and name their
point. They stand as readings of that point. Those at 0.3 stand four
parts in a hundred below the adopted value, and a count at the adopted
value is owed when a question consumes one. The engine holds the value
as `tnfr.pulse.FULL_CONDUCTANCE`, the command of the law runs it unless
another is declared, and a run that declares another one runs a research
option. The quarter turn stays the configured bound of U3, and the rise
and the share stay supplied: nothing gives them. `pi` stays in the rise.

[Tests](../tests/pulse/test_pulse_tolerance_reading.py) hold the step of
a unit of three pairs, two pairs inside the tolerance that couple at the
registered step and take turns on the line, and 26 such pairs with the
slow marker. [Others](../tests/pulse/test_pulse_numbers.py) hold the
value to the closed forms of the reading of the numbers, and the
[two executions](../tests/pulse/test_pulse_kernel.py) of the law to one
record at it.
