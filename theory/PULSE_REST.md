# The coherence and the words of a medium at rest

<a id="pulse-rest-status"></a>
**Status.** A declared reading of the [pulse law](PULSE_FOUNDATIONS.md),
the reference law of the canon, on the set as it stands. It reads two
open points of the [record of the chain](CHAIN_PROGRESS.md#chain-board)
that the owner selected on 2026-12-10: whether the cut of a medium is
where its coherence falls, and what the registered grammar says of the
words of a run with its occurrences named. The first answers to
obligations E2 and E6 of the
[generative chain](EMERGENT_ONTOLOGY.md#generative-chain): it hands the
later steps a read-out of the relations that tells an organization from
its parts, or the statement that there is none. The second answers to the
first link and to E2: it hands them the language on which the grammar
bears, with what the grammar admits of it.

The runs use the [exact kernel](../src/tnfr/pulse/kernel.py) of the
engine and its readers. Nothing here is compared with data, and no rule
is added or adopted. The [declaration](#pulse-rest-declaration) below was
written before the reserved starts were run, and the
[outcome](#pulse-rest-outcome) after it. Statements are marked as proved,
as observed on the declared runs, or as open.

<a id="pulse-rest-question"></a>
## What is asked

**The coherence of a medium** is the share of its full relations that it
holds ([definition](PULSE_FOUNDATIONS.md#pulse-coherence)). By
[Proposition P4](PULSE_FOUNDATIONS.md#pulse-coherence), at a share of one
and in a settled medium, every pair inside a part holds its full
conductance, and a pair between two parts holds the weight of their lag,
`max(0, 1 - 4 d)` for a lag of `d` turns. A look on 40 pilot runs read
that as "one inside a part and almost nothing between parts". Those are
two statements, and the reading sets them apart:

- *the fall is deep*: a pair between two parts holds less than a half of
  its full conductance, so a cut read on the pairs above a half is the
  cut of the medium;
- *the fall is there*: a pair between two parts is not whole, however
  little it misses, so the cut is what the whole pairs join.

The second follows from Proposition P4 where two parts that share a pair
stand a lag apart that the tolerance of a whole pair can read. The first
is a regularity that nothing proves: two parts closer than an eighth of a
turn hold more than a half between them.

**The words of a run with its named occurrences** are defined in the
[foundations](PULSE_FOUNDATIONS.md#pulse-named-words), and
[Proposition P5](PULSE_FOUNDATIONS.md#pulse-named-words) says what the
grammar reads on them. It leaves to the runs how often a unit carries a
debt when it breaks or when the exchange raises it, and what part of the
writes falls on a unit that the grammar holds in dissonance.

<a id="pulse-rest-declaration"></a>
## The reading, declared before the reserved starts were run

**The instrument.** The module
[`tests/pulse/_pulse_rest_reading.py`](../tests/pulse/_pulse_rest_reading.py)
owns the runs and is kept as it ran. Its SHA-256, with line endings as
the repository stores them, is
`7bcead2e336e7b553e535a8ea83bea4488b7d9a4893b1b5856afba38385ee43a`.
Every run is made on the exact kernel, and its coherence, its parts and
its words are read with the readers of
[`tnfr.pulse.readers`](../src/tnfr/pulse/readers.py) and of
[`tnfr.pulse.language`](../src/tnfr/pulse/language.py).

**A run.** One medium, one kind of rates, one start, one full conductance
and one share of a step, at the registered rise and quarter turn.

- *Media.* Five: 12 and 24 units of which every pair can relate, a ring
  of 24, a torus of 6 by 6 and a random medium of 20 units with three
  pairs each.
- *Rates.* Two kinds: rates that step down by three tenths in all over
  the units, and rates drawn within fifteen hundredths of one.
- *Start.* Forms between 0.02 and 0.98 of a boost above the floor, drawn
  with the seed of the start. No pair holds a relation.
- *Numbers.* Full conductances of 0.1 and 0.3 and shares of 1 and 0.1.
- *Length.* The run flows for a time of 1,200, its *formation*, and is
  then read over a time of 300, its *stretch*. A unit emits about once in
  a time of one.

These are the media, the kinds of rates and the starts of the readings of
the [line](FLOOR_NUMBERS.md#floor-rule-numbers-reading), in the chart in
which the sink stands at zero and the boost is one.

**What is read of a run.**

- *The parts* of the stretch, the sets of units that share every emission
  of it, and its *kind*. It is *one* when every unit shares every
  emission. It is *settled* when its parts emit in turn: the emitters of
  its instants repeat with the number of the parts, each part once in a
  cycle, and every interval between two emissions of a unit is their mean
  within `1e-9`. It is *moving* otherwise. A medium *rests* in the first
  two kinds.
- *The relations* at the end: the share of its full conductance that
  every pair holds, the lowest one inside a part and the highest one
  between two parts, and the coherence of the medium, inside its parts
  and between them.
- *Two cuts read on the relations alone.* The first joins the two units
  of a pair that holds more than a half of its full conductance. The
  second joins those of a *whole* pair, one that holds its full
  conductance within `1e-6`. Each is set beside the parts.
- *The lag* of the two units of every pair between two parts of a medium
  at rest: the time between their last emissions over the period that
  they share, on a circle.
- *The words* of the run with its named occurrences, read by the grammar
  in one history for every unit from the start of the run, and counted
  apart for the formation and for the stretch.

**The grid.** The five media, the two kinds, the four starts 8, 9, 10
and 11, the two full conductances and the two shares: 160 runs. They are
run once. A run that fails is missing and is said so.

**The pilot starts.** The instrument was tried on the starts 0 and 1,
those of the earlier look: 80 runs, twice, before this declaration. They
are prior information and no part of the reading. They gave 25 runs at
rest as one, 42 settled and 13 moving. Every pair inside a part was whole
and every pair between two parts held the weight of its lag, within
`1e-12`. In 35 of the 42 settled runs no pair between two parts held a
half, and in 7, on the torus and on the random medium at a full
conductance of 0.1, 19 pairs did, up to 0.72 of their full conductance:
the closest two parts stood 0.07 of a turn apart. The whole pairs gave
the cut in the 67 runs at rest, and the pairs above a half in 60. The
coherence of a settled medium stood within 0.061 of the share of its full
conductance inside its parts. At rest the grammar refused nothing. In
one run of the 80 it refused one Expansion of the exchange, of 1,476,827.
It admitted the 12,400 breaks.

**The criteria.**

| Criterion | What has to hold | Kind |
| --- | --- | --- |
| K1 | In every run at rest every pair inside a part holds its full conductance within `1e-9` of it, and in every settled run every pair between two parts holds the weight of its lag within `1e-6`. | A control: Proposition P4 proves it at a share of one. A failure is a defect of the instrument or of the proof, and stops the reading. |
| K2 | In at least nine settled runs of ten no pair between two parts holds a half of its full conductance. | The first statement of the look. On the pilot starts it held in 35 runs of 42, which is under the bar. |
| K3 | In at least nine runs at rest of ten the whole pairs give the cut: the sets that they join are the parts. | The second statement. Proposition P4 gives it where every part is joined by its own pairs and two parts stand apart by more than the tolerance of a whole pair reads. |
| K4 | In at least nine settled runs of ten the coherence of the medium stands within 0.1 of the share of its full conductance that lies inside its parts. | A regularity. |
| L1 | In every run no rule refuses an Emission, a Silence, a taken period or the Coherence of the exchange. | A control: Proposition P5. |
| L2 | In every run at rest the grammar refuses nothing in the words of the stretch. | A control: Proposition P5. |
| L3 | In at least nine runs of ten the grammar refuses no stage that the law executes, in the formation or in the stretch. | A regularity. By Proposition P5 the only one that it can refuse is an Expansion of the exchange at a debt of two. |
| L4 | The grammar admits at least nine breaks of ten, over the grid. | A regularity: a break is admitted exactly at a debt of zero. |

**Counts, with no criterion.** The runs of each kind; the highest share
between two parts, the least lag of two parts that share a pair and the
number of pairs above a half; the largest distance between the coherence
of a settled medium and the share inside its parts; and, for every kind
of occurrence, how many the grammar was asked and how many each rule
refused, in the formation, in the stretches at rest and in those that
move.

**What an outcome says.** If K2 holds, the cut of a medium at rest can be
read on the pairs above a half. If it fails, the statement of the
foundations that the coherence falls to almost nothing between parts is
withdrawn for the one that Proposition P4 proves: it falls to the weight
of the lag. If K3 holds, the whole pairs are a read-out that tells an
organization from its parts on these media. If it fails, the runs say on
which media a part is not joined by its own pairs. K4 says how far the
coherence of a medium is a measure of how much of it lies inside its
parts. L3 and L4 say whether, with its occurrences named, the law runs
into what its grammar refuses. Whatever the outcome, no rule changes: the
canon does not take the grammar as a gate.

**The budget.** One run of the grid on eight processes. The 80 pilot runs
took 2 minutes and 12 seconds, so the 160 runs should take about five.

<!-- The declaration ends here. What follows was written after the runs. -->

<a id="pulse-rest-outcome"></a>
## The outcome of the reading

The 160 runs were made once, on 2026-12-10, in 4 minutes and 24 seconds on
eight processes, and none is missing. Together they hold 683,117 instants.
Of their stretches 45 are at rest as one, 89 are settled and 26 move. What
follows is observed on those runs, at the declared numbers and from the
declared starts, on exact arithmetic that carries no certificate of its
rounding. Nothing is compared with data.

| Criterion | Outcome | Count |
| --- | --- | --- |
| K1, the two controls of Proposition P4 | Holds | Every pair inside a part is whole in the 134 runs at rest, the lowest within `2e-15` of its full conductance. Every pair between two parts holds the weight of its lag in the 89 settled runs, the largest miss being `1.7e-12`. |
| K2, no pair between two parts holds a half | **Fails** | It holds in 69 settled runs of 89, under the bar of nine in ten. In the other 20, 46 pairs between two parts hold more than a half, up to 0.99 of their full conductance. |
| K3, the whole pairs give the cut | Holds | In the 134 runs at rest. |
| K4, the coherence is within 0.1 of the share inside the parts | Holds | In the 89 settled runs. The largest distance is 0.095, and it is under 0.05 in 81 of them. |
| L1, L2, the two controls of Proposition P5 | Hold | In the 160 runs, and in the 134 at rest. |
| L3, the grammar refuses no executed stage | Holds | In 157 runs of 160. It refuses 4 Expansions of the exchange of 3,106,590, by U2, in the formation of three runs at a full conductance of 0.3 and a share of one. |
| L4, a break is admitted | Holds | The grammar admits the 23,107 breaks of the grid. |

<a id="pulse-rest-cut"></a>
**The cut of a medium at rest is where a pair stops being whole
(observed, with Proposition P4).** Inside a part every pair holds its full
conductance. Between two parts a pair holds the weight of their lag, which
is less than one by however little: the two closest parts of the grid
stand 0.0024 of a turn apart, and the pair between them holds 0.9905 of
its full conductance. So the pairs that hold their full conductance, read
alone, give the parts of every one of the 134 media at rest: a read-out of
the relations that tells an organization from its parts, at these media
and numbers. At a share of a tenth it holds as at a share of one.

**The fall is not deep (the statement of the look, withdrawn).** That the
coherence of a medium at rest is almost nothing between its parts does not
hold as a regularity. Nothing lies between the parts in 29 settled runs of
89, and the highest pair between two parts stays under 0.12 of its full
conductance in 62. In 20 runs a pair holds more than a half: 11 on the
random medium, 8 on the torus and 1 on the ring, 18 of them at a full
conductance of 0.1. A cut read on the pairs above a half is the cut of the
medium in 114 runs at rest of 134. What stands in the place of the
statement is the third statement of Proposition P4: a pair between two
parts holds `max(0, 1 - 4 d)` of its full conductance at a lag of `d`
turns, nothing from a quarter turn and more than a half under an eighth.

**How much of a medium lies inside its parts (observed).** The coherence
of a settled medium exceeds the share of its full conductance that lies
inside its parts by what the pairs between parts hold: by 0.095 at most on
the grid, on a torus at a full conductance of 0.1. It runs from 0.34 to
0.97 over the 89 settled media and is one in the 45 that rest as one.

**Where each kind is found (observed).** The two media of few pairs for a
unit, the ring and the random medium, rest in every run: 55 settled and 9
as one, of 64. The medium of 24 units of which every pair can relate
rests as one in 16 runs and moves in the other 16, those of the rates that
step, as two parts in 12 of them and as three in 4: there the intervals
between two emissions of a unit differ by 0.025 to 0.20 of their mean. In
a stretch that moves a pair inside a
part can hold as little as 0.14 of its full conductance, and a pair
between two parts as much as 0.995: the read-out of the whole pairs is one
of media at rest.

<a id="pulse-rest-words"></a>
**What the grammar says of the words (observed, with Proposition P5).**

| Occurrence | In the formations: asked, admitted | Refused by |
| --- | --- | --- |
| Emission, a taken period, the Coherence of the exchange, Silence | 13,210,111, all | none |
| Expansion of the exchange | 2,514,902, all but 4 | U2 |
| An emission before the gate, `OZ` | 46,635, all but 7 | U2 |
| A break, `ZHIR` | 18,533, all | none |
| An emission that reaches a unit out of phase, `OZ` | 176,431, all but 294 | U4a 292, U2 2 |
| A write that raises, `THOL` | 573,941, 56,712 | U4b |
| A write that lowers, `THOL` | 585,308, 206,727 | U4b |
| A write that raises and lowers, `THOL` | 219,339, 21,137 | U4b |

In the stretches at rest the grammar is asked 3,279,552 occurrences and
admits them all: Emissions, taken periods and the stages of the exchange.
In the stretches that move it refuses writes alone, 140,536 of 172,793,
by U4b.

So, with its occurrences named, the law runs into its grammar in one
place: the write. The grammar admits one write in five of the formations,
one in ten of those that raise a relation and one in three of those that
lower one. By the third statement of Proposition P5 every admitted
emission out of phase has its write admitted, so those 176,137 account
for at least three in four of the 227,864 admitted writes that lower a
relation. The grammar
refuses the others because no Dissonance, Mutation or Expansion lies among
the last three operations of their unit: the write of the set moves a
relation wherever the resonance of two units moves, and the grammar
admits a Self-organization only after a destabilizer. Every break is
admitted, so on these runs a unit that returns from a taken period
carries no debt. And of three million Expansions the grammar refuses
four, each on a unit at a debt of two.
So on these runs the grammar says no to the law at its writes, and almost
nowhere else. What a law that took the grammar as a gate would then do is
another run, which this reading does not make: gated, the law of an
earlier step ended in another organization in 47 declared runs of 144
([the gate](FLOOR_MEMORY_AND_OPERATORS.md#floor-rule-grammar-gate)).

**What the reading hands on.** To the later steps of the chain, a
read-out of the relations that gives the parts of a medium at rest, and
the measure of how much of a medium lies inside them. To the
[foundations](PULSE_FOUNDATIONS.md#pulse-coherence), the statement that
replaces the one of the look. Three things stay open, and none is
selected. How close two parts of a medium can rest without emitting as
one, which decides how much they can hold between them: the cut, the
order and the rates of a settled medium fix the lag of two parts
([Proposition 50](FLOOR_TIME.md#floor-rule-time)), and nothing gives a
least one. A read-out of the parts of a medium that moves. And whether
the write and the grammar can be brought to agree, which is a question on
the rule of the write or on U4b and not one that a run answers. The
[record of the chain](CHAIN_PROGRESS.md#step-41) marks the step.

**The record of the runs.** The runs and their regularities are kept
outside the repository, with the two pilot grids. The instrument is the
module named in the declaration, at the working tree that follows commit
`687c3cdaf09018ce1525ca52fb84bc31faa5eeba`, with Python 3.13.6, NumPy
2.5.3, SciPy 1.18.1 and NetworkX 3.6.1 on Windows. The SHA-256 of the
sources that it ran, with line endings as the repository stores them:

| Source | SHA-256 |
| --- | --- |
| `src/tnfr/pulse/kernel.py` | `67ec3857af464e20720a5c4d8e520de0ae46e6df8cff561299859f331926ffdb` |
| `src/tnfr/pulse/record.py` | `8d9d74766ad9037b5dea753eee79e6d3562ca5c6e1021f264e05525ebf64c20e` |
| `src/tnfr/pulse/language.py` | `7763add5bb7bb20484b2d171e4a1e33bab81eb1f8deac388d48bc463ffae44db` |
| `src/tnfr/pulse/readers.py` | `dc8a7abddef926b3b49c25839d41e760ad810eee96762a1616d3482310b02297` |
| `src/tnfr/pulse/law.py` | `702685c948a00cbba41037494d5991cc74cb935de62f52e973b211167661c177` |

The declaration above, up to its last line, is 10,023 bytes and has the
SHA-256 `4b1ef5ad9624292be72ad761cdd2bc45860639a696642ba1d98aa48b26e7177d`.
[Tests](../tests/pulse/test_pulse_rest_reading.py) hold the parts of the
instrument on media small enough to say what they have to read, one run
of the pilot starts and the criteria on runs made by hand. They run no
reserved start.

**A correction made after the runs, and why they stand.** An independent
review of this work found that the two executions of the engine closed an
instant as soon as a unit that had emitted in it stood at its level
again, though another that had not emitted stood at its level too. The
exact models of the line take that other unit into the instant, as the
[definition](PULSE_FOUNDATIONS.md#pulse-units) of an instant says, and
both executions were corrected ([step 39](CHAIN_PROGRESS.md#step-39)).
The reserved starts were not run again. The difference shows only where a
unit emits twice at one time, and in none of the 160 runs does one:
counted on the kept rows, every emission of a run is the first of its
unit, one that takes its period or one that comes before its gate. The 80
runs of the pilot starts, made again on the corrected kernel, are the
earlier ones in every kept field. So the runs above are runs of the
corrected law. The digests of the table are those of the sources as they
ran: the kernel, the reader of words and the three modules of the staged
law changed afterwards, and copies of all of them as they ran, rebuilt
and held to those digests, are kept with the runs.
