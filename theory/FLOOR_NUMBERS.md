# The numbers that the floor rule set receives by hand

This chapter belongs to the [floor rule set](FLOOR_EMISSION_ORGANIZATION.md),
whose [ledger](EMERGENCE_LEDGER.md) tracks its stages. The set is not
canonical, and neither is any rule stated here. Each statement is marked
as proved, as solved or observed on a model at stated parameters, or as
open.

The law of the set reads numbers that nothing derives. The owner asked on
2026-12-09 that they be studied from the structure and the dynamics of
the set before anything else is built on them. This chapter states how
many numbers the law reads, gathers what the record already proves of
each as a function of it, looks in the structure of a unit and of a pair
for an identity or a tie that would give one, and declares a reading in
which each number is moved alone, with its
[outcome](#floor-rule-numbers-outcome). It adds no rule. It answers to
obligation E10 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain), with E2, E8
and E9. The [tests](../tests/operators/test_floor_supplied_numbers.py)
use [exact models](../tests/operators/_floor_supplied_numbers.py), and no
engine code runs in them.

<a id="floor-rule-numbers"></a>
## The numbers of the law

**What the set receives.** Five numbers without dimension enter its
rules, and four of them are received by hand.

| Number | Value | Where it comes from |
| --- | --- | --- |
| The sink ratio | `1 - 1/e` | Derived: the [identity of capacity and rhythm](FLOOR_PRESSURE.md#floor-rule-level) of a unit alone fixes it. |
| The rise `g` of the exchange | `1 + 1/(4 pi)`, 1.0796 | A configured value of the engine, the registered step of Expansion. The emitter lowers by its reciprocal, which is a premise ([Proposition 63](FLOOR_RULES.md#floor-rule-survey)). |
| The quarter turn `q` | 1/4 | A configured value of the engine, the registered bound of U3. The set reads it three times: as the reach of the weight in stage, as its reach in the ratio of two periods, and as the band of the [gate](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-mutation). |
| The full conductance `kappa` | 0.1 and 0.3 in the declared readings | Its own, with no source. |
| The share `epsilon` of a step | 1 and 0.1 in the declared readings, 0.01 in some | Its own, with no source. |

The [rule of resonant relations](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-relations)
also receives the linear form of its weight, from the registered phase
affinity, and the medium of the pairs that can relate. The rates and the
forms of the start are supplied with every run. The engine holds some
hundred and fifty configured names besides the two that the set takes,
which the [parameter foundation](NODAL_PARAMETER_FOUNDATIONS.md)
classifies and which this chapter does not read.

**Definitions.** Write `s` for the level of the sink, `f` for the floor
and `X` for the rise of a form, `c_i` for the sink conductance of a unit
and `r_i` for its rate, in the unit in which a unit alone has a rhythm
equal to its rate. The *step* is `a = ln g`. A *tolerance* of a rate is
the largest share by which a rate may fall short of a rhythm while its
unit is held to that rhythm. The *wave edge* `x_H(S)` and the sum `S` of
the relations of a unit with those that open it are those of
[Proposition 48](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-starts). Two
units of a pair *take turns* when each emits once between two emissions
of the other, and `u` is then the rate of the first after its emission
over that of the second after its own, as in
[Proposition 50](FLOOR_TIME.md#floor-rule-time).

**Proposition 64 (the numbers that the law reads).**

1. *How many.* The law is unchanged when one number is added to every
   form, to `s` and to `f`; when every form above the sink, `f - s` and
   `X` are multiplied by one number; when every rate is multiplied by a
   number and every time divided by it; and when every conductance, of
   a sink and full, is multiplied by a number and every rate divided by
   it. Besides the medium, the ratios of the rates and of the sink
   conductances and the form of the weight, it therefore reads five
   numbers: the sink ratio `X / (f + X - s)`, the full conductance over
   a sink conductance, the share of a step, the quarter turn and the
   rise.
2. *What rest reads.* A relation that rests under the write is its full
   conductance times its weight, whatever the share of a step. The law
   of a settled medium reads four numbers, and the share enters only
   through the settled state that a start reaches.
3. *Three tolerances of a rate.* The exchange holds two units with no
   relation that take turns at one rhythm exactly when `1/g < u < g`:
   within one step. The wave holds a unit with the units that open it
   down to the wave edge `x_H(S) = ln(1 + 1 / (1 / (e - 1) + S))` of
   their rhythm. The gate lets a unit take a period down to `1 - q` of
   its own. They are `1 - 1/g`, `1 - x_H(S)` and `q`: 0.074, 0.097 and
   0.25 at the registered values and one full relation of 0.1.
4. *Where two tolerances meet.* The wave edge is `y` at the sum
   `S(y) = 1 / (exp(y) - 1) - 1 / (e - 1)`. The wave holds as far as one
   step of the exchange at `S(1/g)`, which is 0.0737, and as far as the
   gate at `S(1 - q)`, which is 0.3133. A wave opens a unit only in the
   last `ln(1 + (e - 1) S)` of its own cycle, which is a quarter turn at
   `S = 0.1653` and the whole cycle at `S = 1`.
5. *A pair held apart.* Two units of a pair that take turns with no
   relation stand at the lag `(u g - 1) / ((g - 1) (1 + u))`, and they
   are written no relation exactly when that lag is more than `q` from a
   whole turn: when `u_q < u < 1/u_q`, with
   `u_q = (1 + q (g - 1)) / (1 + (1 - q) (g - 1))`. To the first order
   that window is `1 - 2 q` of a step wide on either side of one. The
   full conductance does not enter it.
6. *A rhythm at the mean or above.* In a settled medium none of whose
   units holds a relation, the rhythm is at least the geometric mean of
   the rates, which the exchange keeps, and at most the largest rate
   that any one unit reaches in a cycle. It equals the mean only where
   no rate moves.
7. *Where two forms stop moving together.* The forms of two equal units
   alone, a lag `d` apart, have over a cycle the covariance
   `(1 - 1/e) (exp(-d) + exp(d - 1)) / 2 - (1 - 1/e) ** 2`, in units of
   the square of their height above the sink after an emission. It is
   positive below the lag `1/2 - arccosh(2 sinh(1/2))`, which is 0.2105
   of a turn, and negative from there to half a turn. That lag follows
   from the sink ratio alone.

*Proof.* (1) The form row is
`x_i' = r_i (c_i (s - x_i) + sum_j w_ij (x_j - x_i))`, a unit emits when
its outflow `c_i (x_i - s) + sum_j w_ij (x_i - x_j)` falls to
`c_i (f - s)`, and its form then rises by `X`. Those three read the forms
only in their differences with each other, with `s` and with `f`, and
they are of the first degree in those differences and in `X`. A stage is
a time since an emission over a period, the write moves a relation by
the share of a step toward `kappa` times a weight of two stages and of
the ratio of two periods, the gate compares a time with the period of a
unit alone, `ln((f + X - s) / (f - s)) / (r_i c_i)`, and the exchange
multiplies rates: none reads a form. The change of clock is the fifth
statement of [Proposition 49](FLOOR_RATES.md#floor-rule-rates). With
every conductance times `m` and every rate over `m`, the products
`r_i c_i` and `r_i w_ij` of the form row and of the gate are unchanged,
the two sides of the condition of emission are both multiplied by `m`,
and the write moves a relation toward `m` times its goal. (2) A relation
that a write leaves unchanged satisfies
`k = (1 - epsilon) k + epsilon kappa w`, which is `k = kappa w` for
every share above zero: the first statement of
[Proposition 32](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-relations)
and the fourth of Proposition 50, whose sixth statement then holds no
share. (3) The lag of the seventh statement of Proposition 50 lies
between zero and one exactly when `u g > 1` and `u < g`. The other two
are the third and the second statements of Proposition 48. (4) Solve
`x_H(S) = y` for `S`. The window is the second statement of Proposition
48, in which a unit is opened only once `1 - ln(1 + (e - 1) S)` of its
own cycle has passed. (5) By the fourth statement of Proposition 50 the
pair is written toward `kappa max(0, 1 - d / q)` with `d` the distance
of its lags on the circle, which is zero exactly when the lag stands
`q` or more from a whole turn. The lag is `q` at
`u (g - q (g - 1)) = 1 + q (g - 1)`, and `1 - q` at the reciprocal. To
the first order the lag is `1/2 + ln u / (2 a)`. (6) By the third
statement of [Proposition 63](FLOOR_RULES.md#floor-rule-survey) the mean
of the rate of each unit over a period is the rhythm. The logarithm of a
mean is at least the mean of the logarithm, so the logarithm of the
rhythm is at least the mean over the period of `ln r_i`, for every unit.
The mean of that over the units is the logarithm of the geometric mean,
which the first statement of Proposition 49 keeps at every instant. A
mean is at most a largest value. (7) Above its sink the form of a unit
alone is its height after an emission times `exp(-t)`, with `t` its own
time since that emission, since the form falls by the factor `1/e` in
one period at the adopted sink ratio. The product of two such forms a
lag `d` apart has over a cycle the mean
`(1 - 1/e) (exp(-d) + exp(d - 1)) / 2`, and each has the mean `1 - 1/e`.
The covariance vanishes where `cosh(d - 1/2) = 2 sinh(1/2)`.

In the tests a ring of six units with every conductance times 2.5 and
every rate over 2.5 has the events of the first within `1e-9`. A medium
of eight units settled in two parts at a share of 0.1 has the same
instants when the share is set to one. The sum at which the wave holds
as far as one step is the
[least conductance](FLOOR_RATES.md#floor-rule-rates) of the chapter on
the rates. A pair that starts at a ratio of 0.9064 ends taking turns
with no relation at a lag of 0.642, that of the fifth statement, and at
half the step it ends as one from the same start. The covariance of the
seventh statement is that of a numerical mean at six lags, and the
rhythm of four units that take turns stands above the mean of their
rates at three rises.

**What the record holds of each number.** Each line is proved in the
chapter that it names, as a function of the number.

| Number | Where the law reads it | What it fixes, as a function |
| --- | --- | --- |
| The rise `g` | The exchange. | A pair moves the ratio of its rates by `g ** 2` at a step. Two units with no relation hold a lag `(u g - 1) / ((g - 1) (1 + u))` and a rhythm `G (g + 1) sqrt(u) / (sqrt(g) (1 + u))` (Proposition 50). A unit with no relation takes the share `1 - g ** -p` of a move at an emission of `p` of its pairs ([Proposition 60](FLOOR_INFLUENCE.md#floor-rule-influence)). |
| The quarter turn `q` | The weight, twice, and the gate. | A relation holds the lag of two parts within `q` of a period (Proposition 50). Two units of a piece stand fewer than `2 / q - 1` steps apart ([Proposition 58](FLOOR_NEARNESS.md#floor-rule-nearness)). A difference passes `1 / q` parts with no relation in a period at the most ([Proposition 51](FLOOR_TIME.md#floor-rule-passage)). A pair of rates `a` and `(1 - delta) a` rests only if `delta < q (1 - c ** (1 + 2 kappa))` to the first order (Proposition 32). No relation is written between periods in a ratio of `1 - q` or less (Proposition 48). |
| The full conductance `kappa` | The goal of the write, and through it the flow and the wave. | The wave edge and the hold edge of a unit beside a set, the larger of `1 - q` and `x_H(kappa d)` for `d` units that open it (Proposition 48). The threshold of a relation that follows resonance, 0.065, 0.116 and 0.168 of a rate at 0.1, 0.3 and 0.9 (Proposition 32). |
| The share `epsilon` | The write. | Nothing at rest. How long a relation outlasts a loss of resonance, and with it from how far apart two related units still come together (Proposition 32 and the [share of a step](FLOOR_RESONANT_RELATIONS.md#floor-rule-resonant-share)). |

**What the statements say of the four.** By the third statement the
rise, the full conductance and the quarter turn are each a tolerance of
a rate: how unlike a unit may be and still be held, by the exchange
where it holds no relation, by the wave where it holds one, and by its
own memory. The founding document names one such tolerance, between two
frequencies that couple, and gives it no value
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-numbers-that-the-set-receives-by-hand)).
The set has three, in the order 0.074, 0.097 to 0.24 and 0.25 at its
values. By the fourth statement the two full conductances of every
declared reading, 0.1 and 0.3, stand just inside the stretch from 0.0737
to 0.3133 on which the wave holds further than one step of the exchange
and less far than the gate. Nothing chose them for that: below it a
pair that the exchange has brought within one step can still be out of
the reach of the wave, and above it the gate, not the wave, is the edge
of a unit that one other opens.

**Candidates for the source of a number.** The identity of capacity and
rhythm gave the sink ratio. No identity of that kind was found for the
other four, and these are the relations that the structure of a unit
and of a pair offers, with the value that each would give.

| Candidate | What it would fix | Value | Standing |
| --- | --- | --- | --- |
| A share of one: a relation is what its last write read. | `epsilon` | 1 | It removes a number and a memory. The record ran it beside slower shares in every reading, and a slower share brings together units that a share of one leaves apart (Proposition 32). |
| The reach is the lag at which the forms of two units stop moving together. | `q` | 0.2105 | The seventh statement. It reads the forms where the registered weight reads the stages, so it is another write. |
| The reach is every lag from which a relation that lasts brings two equal units together. | `q` | Up to 1/2 | Observed on a pair and not derived: from 0.4 of a turn, and not from half a turn (Proposition 32). A reach of half a turn relates every two units of a medium in which every pair can relate. |
| The reach is the lag within which two phase oscillators with a sinusoidal law lock. | `q` | 1/4 | A property of another law ([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-numbers-that-the-set-receives-by-hand)). |
| One tolerance: the step of the exchange is what the gate lets pass. | `g` from `q` | `1 / (1 - q)`, 1.333 | No rule asks it. The registered rise is 1.0796. |
| One tolerance: the wave of one relation holds as far as the gate. | `kappa` from `q` | 0.3133 | It holds for one unit that opens another, and for no other number of them. |
| One tolerance: the wave of one relation holds as far as one step. | `kappa` from `g` | 0.0737 | The same limit. |

None of them is a derivation. Each trades a number for a rule or for
another number, and the three ties cannot hold together at the
registered values.

<a id="floor-rule-numbers-seen"></a>
## Seen before the declared reading

**Read after, in the kept runs of an earlier reading.** The 1,296
declared runs of the [reading of the rates](FLOOR_RATES.md#floor-rule-rates-outcome)
under the exchange on the pairs, six media at two full conductances and
three shares, were counted again by those two numbers.

| `kappa`, `epsilon` | Runs | Emit as one | Mean number of parts where several |
| --- | --- | --- | --- |
| 0.1, 1 | 216 | 36 | 4.23 |
| 0.1, 0.1 | 216 | 37 | 4.24 |
| 0.1, 0.01 | 216 | 35 | 5.60 |
| 0.3, 1 | 216 | 101 | 2.91 |
| 0.3, 0.1 | 216 | 89 | 2.83 |
| 0.3, 0.01 | 216 | 53 | 3.01 |

A medium is cut into fewer parts at the larger full conductance, and it
emits as one nearly three times as often there at a share of one. The
share moves little at 0.1 and much at 0.3.

**A first look.** On a medium of 12 units in which every pair can
relate, a ring of 24 and a regular medium of 20, from two starts and two
kinds of rates, 180 runs with one number moved at a time from the
registered rise and quarter turn, a full conductance of 0.1 and a share
of one. Twelve runs for each value.

| Moved | Values | Emit as one | Mean number of parts of a run |
| --- | --- | --- | --- |
| Nothing | | 2 | 3.0 |
| The rise, as a power of the registered one | 1/4, 1/2, 2, 4 | 9, 5, 2, 2 | 1.3, 2.0, 7.1, 9.1 |
| The full conductance | 0.03, 0.3, 1 | 0, 5, 4 | 11.2, 1.8, 1.8 |
| The quarter turn | 0.125, 0.2105, 0.375, 0.5 | 0, 0, 5, 4 | 4.4, 3.3, 2.1, 2.6 |
| The share of a step | 0.3, 0.1, 0.03 | 2, 2, 2 | 2.9, 3.4, 4.3 |

Six runs of twelve are left moving at twice the step, with several
rhythms over the stretch read, and three at a full conductance of one.

**A ratio that does not carry the two.** The look suggested that the
rise and the full conductance might enter through one number, the step
over the hold of the wave of one relation, `a / -ln x_H(kappa)`, along
which the eight values of the look nearly fall in order. A second look
of 144
runs set three values of that ratio at four full conductances each. At
one ratio the mean number of parts of a run goes from 11.7 to 1.7 as the
full conductance goes from 0.03 to 1, and from 3.8 to 2.0 at another.
The two numbers do not enter through that ratio.

**The pairs.** Two units on one pair, with no relation at the start, at
60 start ratios spread over two steps and two lags: 120 pairs for each
of four cells and four powers of the rise.

| `kappa`, `epsilon` | Share of the pairs that end as one, at the powers 1/2, 1, 2 and 4 |
| --- | --- |
| 0.1, 1 | 1, 0.875, 0.533, 0.333 |
| 0.1, 0.1 | 1, 0.650, 0.475, 0.333 |
| 0.3, 1 | 1, 1, 0.808, 0.533 |
| 0.3, 0.1 | 1, 0.917, 0.600, 0.500 |

At half the step all 480 pairs end as one. The share does not fall as
the reciprocal of the step: times the power it goes from 0.65 to 2.1.
Eight of the 15 pairs that stay apart at 0.1, a share of one and the
registered rise were looked at one by one: each holds no relation and
one rhythm, at the lag of the fifth statement, with rates after
emission between 0.22 and 0.48 of a step apart. The chapter on the rates read fourteen
runs of that cell and found them all as one, and stated that a window
of capture one step wide or more leaves every pair a ratio inside it.
It does, and a pair can still be held apart by the exchange before a
wave opens it: that statement is narrowed by the fifth one.

<a id="floor-rule-numbers-reading"></a>
## The reading, declared before any run

**The table.** Two blocks, with the
[write read on the circle of the pair](FLOOR_PROPORTIONS.md#floor-rule-proportions-adopted)
and the exchange on the pairs.

- *Media.* Five media: 12 and 24 units in which every pair can relate,
  a ring of 24, a torus of 36 and a regular medium of 20 with three
  pairs each. Two kinds of rates, in steps of 0.3 and drawn with a
  spread of 0.15, and the two starts 2 and 3, which no look used. The
  base point is the registered rise and quarter turn, a full
  conductance of 0.1 and a share of one. One number is moved at a time:
  the rise to the powers 1/4, 1/2, 2 and 4, the full conductance to
  0.03, 0.3 and 1, the quarter turn of the weight and of the gate
  together to 0.125, 0.2105, 0.375 and 0.5, and the share to 0.1 and
  0.01. Fifteen points and 280 runs with the base, each of twelve
  windows and a stretch that is read.
- *Pairs.* Two units on one pair with no relation at the start, in the
  four cells of full conductances 0.1 and 0.3 and shares 1 and 0.1, at
  the powers 1/2, 1, 2 and 4 of the rise. Thirty start ratios spread
  evenly in logarithm over two steps, at other places than those of the
  look, and the lags 0.4 and 0.8 of the slower unit: 960 pairs, of
  4,000 instants each, read over the last 600.

Each row of a medium keeps the forms, the rates, the relations and the
memory of its last instant.

**Criteria.** A *run that rests* emits as one or is settled. The *mean
number of parts* is taken over all the runs of a point.

| Criterion | Holds when |
| --- | --- |
| N1. The step orders the cut | The mean number of parts is smaller at each of the two finer rises than at the base and smaller at the base than at each of the two coarser, and more runs emit as one at each finer rise than at each coarser. |
| N2. The conductance orders the cut | The mean number of parts falls from 0.03 to 0.1 to 0.3, and the runs that emit as one do not fall along them. |
| N3. The reach orders the cut | The mean number of parts at each of the two shorter reaches is above that at each of the two longer, and no more runs emit as one at a shorter reach than at a longer. |
| N4. The share does not decide whether a medium is one | At least nine in ten of the runs at shares of 0.1 and 0.01 emit as one, or do not, as the run of the base from the same start. |
| N5. One rhythm, at the mean of the rates or above | Every run that rests has one rhythm, at the geometric mean of its rates or above within `1e-9`. |
| N6. A coarser step leaves fewer pairs as one | In each of the four cells the share of the pairs that end as one does not rise from a power to the next, and at half the step every pair ends as one. |
| N7. A pair that stays apart is held by the exchange | At the registered rise, at least nine in ten of the pairs that end apart hold no relation and one rhythm, at the lag of the fifth statement, with their ratio inside its window. |

Recorded with them, with no criterion: the runs left moving and those
with several rhythms at each point, the runs at a full conductance of
one, the largest rhythm over the mean of the rates, and the pairs held
apart at the other powers.

**Outcomes.** For each number: it leaves the list, derived or tied to
another; or it stays supplied with a stated function for what depends
on it; or the organizations of a medium depend on it with no function
that a statement gives, and every reading made at its value names that.
N1, N2 and N3 held together are the third outcome for the rise, the full
conductance and the quarter turn. N4 held with the second statement is
the second outcome for the share. N5 is what stands whatever the
numbers. N6 and N7 are the second outcome for a pair, as far as the
fifth statement reaches.

**Duration.** Measured on the looks: a run takes 15 to 50 seconds on
the three smaller media, and the pilots of the
[survey](FLOOR_RULES.md#floor-rule-survey-pilots) took 35 to 40 on the
medium of 24 and 60 to 100 on the torus; a pair takes two seconds.
Stated before launching: 22 to 30 minutes with ten workers.

<a id="floor-rule-numbers-outcome"></a>
## The outcome of the reading

The table ran once, on 2026-12-09, in 30 minutes and 30 seconds with ten
workers, half a minute beyond what was stated. All 1,240 rows came out,
none failed, and they were read once. The seven criteria hold.

| Criterion | Read | Holds |
| --- | --- | --- |
| N1. The step orders the cut | Mean number of parts 1.45 and 1.60 at the two finer rises, 2.95 at the base, 5.75 and 6.65 at the two coarser. Runs that emit as one: 12 and 9 of 20, against 4 and 4. | Yes |
| N2. The conductance orders the cut | Mean number of parts 11.6, 2.95 and 1.70 at 0.03, 0.1 and 0.3. Runs that emit as one: 1, 4 and 9 of 20. | Yes |
| N3. The reach orders the cut | Mean number of parts 5.25 and 3.55 at the two shorter reaches, 2.20 and 2.20 at the two longer. Runs that emit as one: none and none, against 9 and 9 of 20. | Yes |
| N4. The share does not decide whether a medium is one | 40 runs of 40 at shares of 0.1 and 0.01 answer as the base. | Yes |
| N5. One rhythm, at the mean of the rates or above | The 239 runs that rest have one rhythm each, between 1.011 and 1.167 times the geometric mean of their rates. | Yes |
| N6. A coarser step leaves fewer pairs as one | Of 60 pairs, at the powers 1/2, 1, 2 and 4: 60, 52, 33 and 20; 60, 39, 30 and 20; 60, 60, 45 and 30; 60, 56, 36 and 30, in the order of the cells. | Yes |
| N7. A pair that stays apart is held by the exchange | At the registered rise 33 pairs end apart, and all 33 hold no relation and one rhythm, at the lag of the fifth statement, with their ratio inside its window. | Yes |

**Recorded.** Forty-one runs of 280 are left moving, none at the two
finer rises or at the two longer reaches, and 27 of them hold several
rhythms over the stretch read. At a full conductance of one the mean
number of parts is 1.65 and nine runs emit as one, as at 0.3. The mean
number of parts grows with a slower share, 2.95, 3.50 and 5.25 at 1,
0.1 and 0.01, with the same four runs that emit as one. The product of
the rates is kept in all 280 runs. Of the pairs that end apart, 96 of 96
are held by the exchange with no relation at twice the step, and 120 of
140 at four times.

By medium, the mean number of parts of the four runs of a point:

| Medium | Base | Rise to 1/4, 1/2, 2, 4 | `kappa` of 0.03, 0.3, 1 | `q` of 0.125, 0.2105, 0.375, 0.5 | `epsilon` of 0.1, 0.01 |
| --- | --- | --- | --- | --- | --- |
| 12 units, every pair | 1.50 | 1.50, 1.75, 1.50, 1.50 | 4.50, 1.50, 1.50 | 2.25, 2.00, 1.00, 1.00 | 1.50, 1.50 |
| 24 units, every pair | 1.50 | 2.25, 1.50, 1.75, 1.75 | 2.50, 1.50, 1.50 | 2.50, 2.25, 1.00, 1.00 | 1.50, 1.50 |
| Ring of 24 | 2.00 | 1.00, 1.25, 11.50, 16.50 | 16.50, 1.25, 1.25 | 4.50, 2.25, 2.50, 3.25 | 2.00, 4.00 |
| Torus of 36 | 4.75 | 1.25, 1.75, 7.25, 4.50 | 22.00, 2.00, 2.25 | 9.50, 5.75, 3.75, 3.25 | 6.75, 11.50 |
| Regular of 20 | 5.00 | 1.25, 1.75, 6.75, 9.00 | 12.50, 2.25, 1.75 | 7.50, 5.50, 2.75, 2.50 | 5.75, 7.75 |

**Read after the outcome.** No run that rests has a rhythm above the
fastest rate of its start. The window of the fifth statement holds
0.497 to 0.500 of the start ratios at each power. In no cell are more
than 30 pairs of 60 held apart with no relation, and 30 are in five
cells: the four at four times the step, and one at twice. The 20 pairs
that end apart
otherwise, all at four times the step and a full conductance of 0.1,
hold one rhythm and a relation, at a lag inside the quarter turn. On the
two media in which every pair can relate, no run of 8 emits as one at
the reaches 0.125 and 0.2105, 4 do at a quarter and all 8 at 0.375 and
0.5. Of the 41 runs left moving 25 are on the medium of 24 units, where
all four runs settle at a quarter of the step.

**What the reading decides.**

- *The sink ratio* was derived before this chapter, and it stays the
  one number that an identity gives.
- *The share of a step.* The second outcome for the law of a settled
  medium, which does not read it, and for whether a medium is one, at a
  full conductance of 0.1. The third outcome for the cut: a slower
  share leaves more parts, by no function that a statement gives, and
  in the kept runs of the reading of the rates it moves how often a
  medium is one at a full conductance of 0.3.
- *The rise, the full conductance and the quarter turn.* The third
  outcome. Each orders the cut of a medium: a finer step, a larger full
  conductance or a longer reach leaves fewer parts and more media that
  emit as one, on every one of the five media within the range read,
  and no statement gives the number of parts. For a pair the fifth
  statement gives the state in which the exchange holds two units
  apart, and at a coarse step that state takes half the starts, the
  share that the quarter turn fixes.
- *What stands at every value read.* One rhythm for a medium that
  rests, at the geometric mean of its rates or above, which the sixth
  statement proves where no unit holds a relation; the product of the
  rates; and the seven statements, which hold for every value.

No number leaves the list. Every reading of the record was made at one
point of a family of four numbers, and the number of parts into which a
medium is cut, from one to more than twenty on a torus of 36 units,
moves along each of three of them. The readings of the record state
what the law does at that point. What they state of the cut, of its
parts, of the windings of its lags and of its answers to a push is
conditional on the registered rise and quarter turn and on a full
conductance of 0.1 or 0.3, and that premise is named from this step on.
The statements proved for every value are not conditional on it.

**Not adopted.** A share of one would remove a number, and the table
finds the same media as one with it. It is not adopted: it also removes
a memory of the relation, it changes the cut that a start reaches, and
the earlier readings ran both shares. It is the owner's to decide.

<a id="floor-rule-numbers-decided"></a>
**Decided on 2026-12-09.** The owner handed this decision over that
day, to be taken from the fundamentals of the paradigm. The share of a
step is kept, and a relation of the set keeps its memory. The founding
document holds memory to be structural and not a storage, measures the
maturity of a network by its capacity to be silent without
disconnecting, and gives Recursivity the memory of a network
([reading](FLOOR_BIBLIOGRAPHIC_METHODS.md#the-numbers-that-the-set-receives-by-hand)).
A share of one makes a relation forget everything at each emission of
its units: a unit that falls out of step once loses its relations at
that instant. The record shows what the memory does. It brings together
two related units that a share of one leaves apart (Proposition 32), and
it moves how often a medium is one. A number leaves the list by being
derived, and not by removing what it carries. What would derive this
one is a tie to the structure of a unit: a relation that forgets
between two of its writes as much as a form falls in one cycle, which
is `1 - 1/e` where the two units emit together. That tie is stated and
not run, and the question on the tolerances reads it with them.

<a id="floor-rule-numbers-rhythms"></a>
**Two counts of the rhythms of a run (2026-12-09).** This table counts
two rhythms as different from one part in a million, and by that count
27 of its runs hold several. The
[reading of the rates](FLOOR_RATES.md#floor-rule-rates-outcome) counts
one rhythm within one percent. Run again for that count, in a look that
is no declared reading, the rhythms of each of the 27 stand within
`3.5e-4` of each other, with a median of `1.5e-5`: by the criterion of
the rates every run of this table holds one rhythm. The 27 are runs
left moving, whose rates still step over the stretch read.

**Limits.** Twenty runs for each point, on five media of 12 to 36
units, from two starts and two kinds of rates, with one number moved at
a time from one base point: no two numbers were moved together in the
table, and the look that did so found that the rise and the full
conductance do not enter through their one obvious ratio. The pairs are
60 for each cell and power. The orders of N1 to N3 are read on means
over the five media, and a medium can depart from them at one value: on
the two media in which every pair can relate the rise moves the mean
number of parts by less than one. A run left moving is counted with the
parts that it shows over the stretch read. The candidates for the
source of a number are stated and none was run as a rule.
