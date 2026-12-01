# Relations, support and the zero-interaction boundary

This owner asks what a connection means in a declared TNFR model before
asking how one forms. It distinguishes implemented graph data, causal
properties of a complete law and additional support-evolution premises.
It does not install an edge law or identify a graph relation with a physical
bond. The [parameter ledger](../NODAL_PARAMETER_FOUNDATIONS.md#2-parameter-and-dependency-ledger)
owns the general variable definitions; the
[research plan](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/research/FIVE_STAGE_EXECUTION_PLAN.md#current-g3-gate)
owns the next task.

## 1. A relation state card

Write the nodal coordinates as `X=(x,theta,nu)`. The graph can carry distinct
relational data; only the selected model's consumed coordinates belong to
its dynamical state.

`U` is discrete and unit-free; `W` is a nonnegative matrix with a declared
conductance scale, while its normalized row ratios are dimensionless.
Directionality, reciprocity and allowed loops follow the selected model.
`ell` has an independently declared metric unit. A proposed continuous
amplitude `a>=0` also needs a scale: in `W=a*W_0`, dimensionless `W_0` gives
`[a_dot]=[W]/[t]`; with the conductance scale retained in `W_0`, `a` is instead
dimensionless and `[a_dot]=1/[t]`. The nodal, channel and storage units remain
with the [joint-law unit owner](RELATIONAL_EXCHANGE_ADMISSION.md#4-origin-units-and-exact-replication).
Numerically normalized coefficients do not erase those chart/unit premises.
Present support, weights and lengths are supplied or held inputs where consumed;
derived field geometry and effective interactions are outputs. A candidate
equation for `a` would add a dynamical law, not merely rename an existing input.

| Object | Operational meaning | What it does not establish |
| --- | --- | --- |
| Bare support `U` | Current directed or undirected neighborhood incidences consumed by the selected law | A nonzero current, an event time or an independently derived origin |
| Conductance `W` | Nonnegative coefficients of weighted form transport on that support | Absolute interaction strength in a row-normalized law; `W_ij=0` does not remove a bare neighbor |
| Structural length `ell` | The metric/path input consumed by specified field diagnostics | Physical distance or a law deriving support from geometry |
| Candidate relation | Which pairs a support-changing action is permitted to inspect | An existing transport edge or a justified occurrence rule |
| Direct dynamical dependence | Changing a donor coordinate can change a receiver's row in the complete vector field | A nonzero derivative at every state or a persistent material bond |
| Effective relation | A specified donor intervention changes a retained receiver through the full dynamics, possibly via hidden nodes and memory | A new primitive edge between the observed regions |

The current mixed pressure uses weighted EPI means, but unique bare neighbors
for phase, capacity and degree contrast. Directed rows read outgoing neighbors;
the relevant input/output convention must therefore accompany any causal claim.
Parallel conductances and diagnostic lengths also have different reductions.
These contracts remain centralized in the
[pressure owner](../NODAL_PARAMETER_FOUNDATIONS.md#21-the-implemented-pressure-is-a-specified-relational-map)
and [edge semantics](../../src/tnfr/physics/_edge_semantics.py). The fallback
from missing `length` to `weight` is a compatibility convention, not a physical
identification or an equation for emergent distance.

Three tests of absence must not be conflated. A row can depend on another
node although its instantaneous rate vanishes at equilibrium. An instantaneous
Jacobian block can vanish although a higher derivative or a mediated response
does not. A causal-null claim instead specifies the donor intervention,
receiver observation, hidden initial state and complete evolution. In the
held-capacity relational law, zero receiver capacity freezes both receiver
rows, but that node can still supply a fixed boundary to active neighbors.
The [effective-link theorem](RELATIONAL_EFFECTIVE_CONNECTIONS.md#effective-link-admission)
and [hidden-memory owner](RELATIONAL_MEDIATOR_DYNAMICS.md#9-a-nodal-intermediary-mediates-joint-formphase-interaction)
retain these distinctions.

<a id="operational-relational-geometry"></a>
### 1.1 Relational geometry and its observational identification

A state specified by nodal coordinates and relations does not require an
embedding in ambient Euclidean space. Such positions become additional model
data if a law, preparation or observation consumes them. Bare support `U`,
transport conductance `W` and supplied structural length `ell` retain the
different roles above. A geometry inferred from response is another object:
it depends on the complete law, preparation, inputs, clock and observation
map. A proposed response-based distance must establish its metric properties
and identifiable equivalence class; the name "distance" does not supply them.
Neither construction alone identifies physical space or spacetime.

For a precise nonidentifiability condition, fix a deterministic complete model
with unique evolution on its admitted domain, including its event rules, and
fix the preparation, inputs, clock and readout protocol. If `ell` enters none
of these, changing only `ell` leaves the state response and every protocol
observation unchanged. It therefore cannot be identified from that response.
Consuming `ell` in a path-based diagnostic removes this particular hypothesis;
computing that diagnostic from a supplied length still does not independently
calibrate a physical distance. Conversely, dependence on `ell` somewhere in
the protocol is necessary for this identification, not sufficient for it:
distinct lengths can still give identical observations.

A claimed relabeling symmetry of the complete model requires equivariance:
state, relations, parameters, prepared histories, event targets, input ports
and readout associations are transported together. The resulting observations
agree under their corresponding relabeling. Permuting the state while holding
an asymmetric contact or named measurement port fixed generally changes the
experiment. This criterion does not assert bitwise invariance of an arbitrary
numerical implementation.

A regular positive clock reparameterization likewise transforms every
evolution row and the corresponding input, event, preparation/history and
sampling schedules. Keeping a physical drive or observation schedule fixed
while changing only the nodal rate generally changes the protocol. The
[whole-law clock transformation](../NODAL_PARAMETER_FOUNDATIONS.md#pressure-clock-full-state-closure)
and [relational-clock obstruction](FORCED_SOURCE_AND_CLOCK.md#25-relational-time-and-synchronization-are-separate-claims)
own the precise conditions: synchronization need not advance monotonically,
and an admissible change of clock does not select a missing evolution law.

Hidden state also matters to geometric inference. Under a fixed fine law,
eliminating unobserved coordinates can leave memory and hidden-initial-state
forcing in the retained response; these terms must accompany any inferred
effective relation. The [exact elimination](../DERIVED_EPI_MEMORY.md#3-exact-elimination-including-the-initial-hidden-state)
and [joint nonlinear intermediary](RELATIONAL_MEDIATOR_DYNAMICS.md#derived-memory-with-two-indispensable-hidden-coordinates)
retain their own hypotheses. The
[inherited geometric-observation counterexample](../TNFR_SCALE_GEOMETRY_AND_BRIDGE.md#geometric-observation-can-require-an-additional-state-coordinate)
shows that closed coarse form dynamics can still omit a coordinate needed
for a geometric readout. The
[fixed-topology state metric](../TNFR_SCALE_GEOMETRY_AND_BRIDGE.md#fixed-topology-structural-state-metric)
is a separate declared construction. These results provide identification
conditions, not a derivation of a unique physical metric from nodal dynamics.

Removing a clock factor from two response rates does not by itself remove
hidden state. The [maintained-contact counterexample](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_WEIGHTED_STAR_CANONICAL_CONTACT.md#weighted-star-relational-observation-result)
preserves both observed forms and the weighted phase mean while changing
their projected orbit direction. This is stronger than unequal speeds on
one projected curve. A curve in observation space is not a spatial separation
between its underlying organizations. An operational interaction claim needs
declared interventions and readout/calibration premises; a conversion from
identified coupling to physical distance would be another hypothesis.

<a id="matched-finite-phase-probe"></a>
### 1.2 Matched finite-phase probes under a held weighted-sine law

Fix a finite simple connected undirected support with at least two nodes,
nonnegative conductances `W`, positive held capacities `nu`, degree `d_i` and weighted strength
`s_i=sum_j W_ij`. In the original structural clock, select the zero-loss,
unit-exchange, unit-beta law used by the
[retained contact](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_WEIGHTED_STAR_CANONICAL_CONTACT.md#weighted-star-canonical-contact-retention):

\[
\dot x_i=F_i(\theta)=\frac{\nu_i}{\pi d_i}
  \sum_{j\sim i}\sin(\theta_j-\theta_i),\qquad
\dot\theta=Kx,\qquad K=\operatorname{diag}(\nu_i/(\pi d_i))L_W.
\]

There are no inputs or events during the comparison interval. Retain continuous
phase lifts and all fine coordinates. Compare two solutions of this same law
whose initial phases coincide and whose initial form difference is `v`.
Writing `q=theta_plus-theta_minus` and `delta=||v||_infinity` gives exactly
`q(0)=0`, `q_dot(0)=Kv` and `q_ddot(0)=0`: the initial form velocities agree
because `F` consumes only phase. This is a derived cancellation, not a linear
approximation to the continuing nonlinear dynamics.

Global supremum-norm Lipschitz constants are
`A=2*max_i(nu_i)/pi` for `F` and
`B=2*max_i(nu_i*s_i/d_i)/pi` for `K`. Upper bounds on these constants work as
well. Their units are respectively form/(phase*time) and phase/(form*time),
so `A*B*h^2` is dimensionless. The existing
[same-law perturbation reader](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/src/tnfr/physics/relational_sine_support.py)
rebuilds these bounds from primitive state. For `h>0` and `D=1-A*B*h^2>0`,
its integral comparison gives a whole-window form difference
`X<=delta/D`. At each `0<=t<=h`, successively integrating the two rows yields

\[
\|q(t)\|_\infty\le BtX,\qquad
\|\Delta x(t)-v\|_\infty\le ABt^2X/2,\qquad
\|q(h)-hKv\|_\infty\le
 \frac{\delta AB^2h^3}{6(1-ABh^2)}.
\]

Thus a matched finite phase difference has cubic temporal remainder and its
rate estimate has quadratic bias. This conservative rational bound reuses the
existing coefficients; it requires no new integrator or reduced dynamical
state. If `D<=0`, this sufficient bound is unavailable, not a proof of failure.
Initial phase/source mismatch, unequal capacities within a pair, changed law,
clock uncertainty and readout/numerical error require their own terms.

For the retained contact, a candidate canonical preparation uses two positive
AL boosts `a0<a1` at each donor `j in {5,0}`, followed by the same SHA factor
`0<f<1`. The four branches must separately pass the complete word and live
preconditions, with actual unclipped form differences `Delta a` matched
between donor pairs. Neither zero AL boost nor unit SHA factor supplies a
canonical sham. Within each pair the post-SHA capacities coincide; they can
differ between the two donor pairs. Receiver `4` is untouched, so each
pair's initial difference is `g_j=-(13/(32*pi))*W_4j*Delta a` and
`g_5/g_0=w_A/2`. This conditional algebra does not authenticate the operator
preparations or select amplitudes, a horizon or an error budget.

A local donor action can break the old five-block family. Retain the full
fine state and each pair's own post-event law when bounding finite readings;
re-admit identity/storage independently of grammar. For a common duration,
let `q_j(h)=h*g_j+eta_j`, with `|eta_j|<=E_j` including all admitted errors in
common units. If `h*|g_0|>E_0`, then, for `r=g_5/g_0`,

\[
\left|\frac{q_5(h)}{q_0(h)}-r\right|
\le\frac{E_5+|r|E_0}{h|g_0|-E_0}.
\]

The shared duration cancels from the ideal ratio; it remains in its error
bound. Common gain and clock factors cancel only under their declared
association. These are conditional operational identities, not measured
responses or a coupling-to-distance identification.

## 2. What currently changes support

The continuous relational executor selects a simple connected unit support,
held capacities and an admitted phase domain. Its equations do not contain
a support derivative. This is a declared model boundary, not a proof that
support must be fundamental or immutable in every TNFR realization.

UM can create actual edges through the
[shared coupling proposal](../../src/tnfr/operators/_coupling_stage_kernel.py).
It first needs an existing compatible neighbor at its target, then searches
all nodes or a supplied sample for candidates. Its phase/form/Si score, threshold,
sampling and invocation are configured. Topological
[REMESH](../../src/tnfr/operators/remesh.py) similarly constructs support from
declared candidate access and settings; ordinary delayed REMESH mixes form on
existing support. Neither is an unrecorded autonomous connection theorem.
The [all-operator mechanism map](../OPERATOR_MECHANISMS.md#operator-mechanism-and-activation-audit)
owns their complete scope.

Candidate access is logically distinct from realized coupling. Supplying all
unordered pairs is a possible kinematic domain; it does not assert that every
pair already transmits. But a rule that reads across otherwise disconnected
components adds a cross-component dependency and must declare it. A strictly
component-local, fixed-support law cannot select and execute a cross-component
change using information it never consumes.

Joint nodal reorganization can pay a positive attachment cost in the same
declared action. The [actual UM reset witness](RELATIONAL_SUPPORT_EVENTS.md#nodal-reorganization-and-contact)
already proves this conditional possibility. Conversely,
[symmetry, clock covariance, passivity and recovery](RELATIONAL_SUPPORT_EVENTS.md#support-law-choice-and-clock)
do not select a unique event or its time. The question below is different:
whether a continuously varying relation coordinate has a consistent zero limit.

<a id="zero-relation-boundary"></a>
## 3. Native support and zero conductance have different limits

First retain the implemented distinction between bare phase support and
weighted form transport. Start with edges `(0,1)` and `(2,3)`, unit weights,
uniform form and phases `(0,0,delta,delta)`, `0<delta<pi/2`. Without the
bridge `(1,2)`, both components have zero phase pressure. With that bridge
present at any positive conductance `a`, the native phase sources at its ports
are

\[
g_1=\delta/(2\pi),\qquad g_2=-\delta/(2\pi),
\]

independently of `a`. They are the wrapped displacements to the unweighted
two-neighbor means. A supported zero-weight bridge has these same sources;
deleting it gives zero. Its unweighted phase-storage contribution
`beta*(1-cos(delta))` likewise does not shrink with `a`.

Even coincidence of endpoint phases and forms does not generally make a
support event dynamically invisible. With phases zero and forms `(0,1,1,1)`,
adding `(1,2)` costs zero storage. At port 1, its form gradient remains one,
but the phase metric changes from `pi` to `2*pi`. The unit-support relational
phase rate therefore changes from `w*nu_1/(beta*pi)` to half that value.
This compares the separate component field and the joined unit-support field,
not a weighted relational execution.
The [attachment owner](RELATIONAL_SUPPORT_EVENTS.md#8-one-supplied-bridge-sufficient-interface-and-endpoint-only-obstruction)
already retains the necessary degree and resultant information.

Thus making only transport conductance small does not regularize native
bare-support birth. A continuous relation model must either revise that
phase/support identification or keep the change as a hybrid event with its
actual reset and budget.

## 4. Weighting every channel does not resolve an empty row

To separate the second obstruction, consider an explicitly different,
**conditional mathematical extension**, not an installed engine model.
Its operator realization is unresolved: the
[causal audit](../OPERATOR_MECHANISMS.md#continuous-operator-realization-audit)
does not identify the equations below with UM, RA or THOL. All later weighted
contact results in this chapter retain this auxiliary scope, including the
elementary acquisition and source-to-response theorems.
Take symmetric nonnegative weights on a finite potential-pair domain and set

\[
\begin{gathered}
d_i=\sum_j W_{ij}>0,\quad D=\operatorname{diag}(d),\quad
B=D-W,\quad q=Bx,\\
Z_i=\sum_jW_{ij}e^{i(\theta_j-\theta_i)},\quad
g_i=\arg(Z_i)/\pi,\quad
H_i=\pi|Z_i|\operatorname{sinc}(\arg Z_i),\\
V_W=\sum_{i<j}W_{ij}[1-\cos(\theta_j-\theta_i)].
\end{gathered}
\]

Use an admitted regular phase chart with `H_i>0`; strict acute gaps suffice.
Then `H*g=-grad_theta(V_W)`. With held positive capacities `N`, fixed
`e,w,beta>0`, the rows

\[
\dot x=N(-eD^{-1}q+wg),\qquad
\dot\theta=(w/\beta)H^{-1}Nq
\]

recover the existing relational model at unit weights. This extension weights
phase storage and resultants too; it differs from the fixed-bare-phase
[reinforcement calculation](RELATIONAL_EFFECTIVE_CONNECTIONS.md#simultaneous-nodal-loss-can-admit-continuous-reinforcement).
Their common unit specialization does not select between their other premises.

Let `W=a*W_0`, `a>0`, for any fixed admitted positive-strength geometry. Then

\[
D=aD_0,\quad B=aB_0,\quad H=aH_0,\quad
g=g_0,\qquad F_{aW_0}(X)=F_{W_0}(X).
\]

Every factor `a` cancels from the complete nodal field at fixed capacity.
For generic state it therefore has no continuous extension to a zero-weight
configuration whose nodes have no cross-node interaction. Different directions
`W_0` can also give different limiting responses. Weighting phase consistently
removes the earlier bare-neighbor jump on a regular positive background, but
does not remove this empty-strength normalization obstruction.

The implemented EPI channel already gives a minimal exact witness. On two
nodes with one edge of weight `a>0`,

\[
\dot x_i=e\nu_i(a)(x_j-x_i),
\]

whereas its zero-strength convention makes that channel inactive. At fixed
nonzero contrast and `e>0`, continuity of this rate at zero requires
`nu_i(a)->0`. A locally Lipschitz extension, or a finite derivative there,
further requires `nu_i(a)=O(a)`. Mere continuity allows other vanishing rates;
none is selected by this argument. Pressure itself retains its nonzero
directional limit even when its product with capacity vanishes.

For the complete weighted field, vanishing capacities are sufficient along
a fixed regular geometry, or uniformly on a phase cone where `H_i/d_i` stays
bounded below and forms stay bounded. They are not sufficient without such
phase regularity: a vanishing resultant can make `q_i/H_i` unbounded. A relation
between capacity and strength, an absolute mobility factor or a revised
unnormalized pressure would each be an additional model premise. An evolving
capacity must also retain its actual law; it is not the held-capacity model.

## 5. Passive onset has different branches

For the fully weighted extension define

\[
S=\tfrac12x^TBx+\beta V_W,\qquad
\dot S=-e\sum_i\nu_iq_i^2/d_i
+\sum_{i<j}\dot W_{ij}
 \left[\tfrac12(x_i-x_j)^2+\beta(1-\cos(\theta_j-\theta_i))\right].
\]

This follows by differentiation and cancellation of the form/phase exchange
terms. Support work uses the same weights in both storage terms. Requiring
`S_dot<=0` is an additional passivity premise, not a consequence of the nodal
identity and not an occurrence law.

For uniform onset `W=a*W_0`, write `S=a*S_0(X)` and
`Diss_0=e*sum_i nu_i*q_0i^2/d_0i`. Wherever `S_0>0`, passivity requires

\[
\dot a\le a\,\mathrm{Diss}_0/S_0\le4e\nu_{\max}a.
\]

The last inequality is Cauchy's inequality applied to each weighted gradient:
`sum_i q_0i^2/d_0i <= 4*E_0`, where `E_0=x^T B_0 x/2 <= S_0`.
With locally bounded capacities, a nonnegative absolutely continuous `a`
starting at zero cannot become positive while `S_0` remains positive and
this passive regular description holds. Gronwall's inequality gives this
boundary invariance; a multiplicative rule `a_dot=a*f` with locally bounded
`f` is its familiar special case. At `S_0=0`, division is invalid and this
argument does not restrict zero-cost activation. Nor does it select activation
there. Additional stored variables, inputs or hybrid nodal resets change
the premises and require their own balance.

This is **not** a general obstruction to a new bridge between active regions.
With positive existing strengths and regular resultants at both ports, the
fully weighted candidate has a smooth `a=0` limit. Its storage has the form
`S_base+a*c`, where `c` is the new edge cost in brackets above. Existing nodal
loss can be positive at zero. The instantaneous passive budget permits
`a_dot(0)*c <= Diss(0)`, including positive onset when strict slack is available.
This proves feasibility of a budget, not an independently selected derivative,
candidate or time. It also does not transfer to native unweighted phase support.

<a id="autonomous-contact-completions"></a>
## 6. Autonomous contact is possible, but its constitutive completion is open

Retain the fully weighted extension in section 4. Consider two components
with positive existing strengths and regular phase resultants, one supplied
potential bridge `{u,v}` of variable dimensionless weight `a>=0`, and fixed
other weights, capacities, coefficients and clock. The potential pair is
part of the declared model before its transport weight becomes positive.
Use the same state-dependent edge cost and total loss as above, and define
a port-local loss allocation

\[
c=\tfrac12(x_u-x_v)^2+\beta[1-\cos(\theta_v-\theta_u)],\qquad
D_i=e\nu_iq_i^2/d_i,\qquad
\mathcal D=\sum_iD_i,\qquad \mathcal B=D_u+D_v\le\mathcal D.
\]

The port gradients consume their current weighted neighborhoods. Unlike a
global-loss allocation, `mathcal B` does not read an unrelated disconnected
component. It still supplies a chosen allocation and reads both endpoints
of the candidate pair; locality relative to this potential pair does not
derive candidate access or the allocation itself.

<a id="weighted-contact-operator-boundary"></a>
### Two complete local autonomous countermodels

Combine the same nodal rows with either of the two **postulated** support rows

\[
\dot a=f_1=\frac{\mathcal B}{\beta+c},\qquad\text{or}\qquad
\dot a=f_2=\frac{\beta\mathcal B}{(\beta+c)^2}.
\]

These are autonomous equations for `(X,a)`, not an external invocation or
thresholded diagnostic. Autonomy here means that the supplied state determines
the derivative; it does not mean that the law was derived from structural
operators. These rows execute no UM event and consume no U3 or ordered grammar
state. The [operator audit](../OPERATOR_MECHANISMS.md#continuous-operator-realization-audit)
gives an explicit regular source where they grow a candidate that UM excludes,
and the additional bridge required for a canonical structural claim.
On a regular positive-background chart they are
smooth, nonnegative at the boundary and nonsingular because `beta>0`.
Local existence here is the ordinary smooth-ODE result, stopped at any first
exit from that chart. The later [regularity](#passive-contact-regular-continuation)
and [small-source acquisition](#passive-contact-zero-source-trapping) results
add the premises needed for global continuation and recovery.
If `mathcal B(0)>0`, each produces `a(t)>0` for sufficiently small `t>0`.
An initially zero allocation alone does not prove permanent inactivity:
subsequent nodal evolution can change it.

More generally, a locally Lipschitz joint law
`X_dot=F(X,a), a_dot=mathcal H(X,a)` preserves `a=0` if
`mathcal H(X,0)=0` on the entire admitted boundary. The restricted solution
`(X(t),0)` then solves the full equations, so local uniqueness enforces
invariance. A zero derivative only at the initial state does not meet this
hypothesis. This statement concerns the proposed support row, not the phase
metric `H`.

Both retain the stated storage and obey its full balance:

\[
\begin{aligned}
\dot S_1&=-(\mathcal D-\mathcal B)
 -\frac{\beta\mathcal B}{\beta+c}\le0,\\
\dot S_2&=-(\mathcal D-\mathcal B)
 -\mathcal B\left[1-\frac{\beta c}{(\beta+c)^2}\right]
 \le-(\mathcal D-\mathcal B)-\tfrac34\mathcal B\le0.
\end{aligned}
\]

Here `beta*c/(beta+c)^2<=1/4`. More generally
`a_dot=(mathcal B/beta)*h(c/beta)` is passive for any smooth nonnegative `h`
with `r*h(r)<=1` for `r>=0`. The two displayed laws choose
`h(r)=1/(1+r)` and `h(r)=1/(1+r)^2`. Having no additional numerical parameter
does not remove this functional constitutive freedom.

Both laws respect relabeling of the entire declared candidate, exchange of
its endpoints, common form shifts and common phase rotations. Under the
complete form/clock conversion `x_new=lambda*x`, `t_new=b*t`,
`beta_new=lambda^2*beta`, the unit owner gives
`mathcal B_new=lambda^2*mathcal B/b` and `c_new=lambda^2*c`.
Consequently `f_new=f/b`, as required for dimensionless `a`.
These restrictions do not distinguish the two laws.

### An exact first-contact discriminator

Take base edges `(0,1)` and `(2,3)` with unit conductance, candidate `(1,2)`,
`a(0)=0`, forms `(0,1,0,0)`, phases zero, unit capacities and
`e=w=1/2`, `beta=1`. Both components have positive strengths and capacities;
the left component initially supplies loss and the right is at equilibrium.
The exact initial quantities and predictions are

\[
c=\tfrac12,\quad \mathcal D=1,\quad\mathcal B=\tfrac12,\qquad
\begin{array}{c|cc}
 &f_1&f_2\\\hline
\dot a(0)&1/3&2/9\\
\dot S(0)&-5/6&-8/9\\
\ddot x_2(0)&1/6&1/9\\
\ddot\theta_2(0)&-1/(6\pi)&-1/(9\pi)
\end{array}
\]

Both receiver rates initially vanish. On this preparation their derivatives
with respect to the new weight are `partial_a F_x2=e` and
`partial_a F_theta2=-w/(beta*pi)`. The old nodal-flow contribution to their
acceleration is zero, so multiplication by the respective `a_dot(0)` gives
the displayed values. Thus the two autonomous models predict

\[
x_2^{(1)}(t)-x_2^{(2)}(t)=t^2/36+O(t^3),\qquad
\theta_2^{(1)}(t)-\theta_2^{(2)}(t)=-t^2/(36\pi)+O(t^3).
\]

This is a local analytic prediction of the explicitly weighted completions,
not a trajectory of the unit-only executor or proof of their physical status.
It establishes constructive feasibility of contact and different nodal
consequences under the same symmetry, units and passive budget. The full
system already contains a latent dependency through its support row before
the realized transport is positive; it does not create interaction from an
unspecified empty substrate. In contrast, a complete locally unique system
whose full state remains factorized as `X_L_dot=F_L(X_L)` and
`X_R_dot=F_R(X_R)` cannot acquire cross-component causal dependence under
that unchanged law. Introducing the candidate row revises that premise.

### Fixed-support dynamics leaves support storage undetermined

There is a deeper freedom than choosing the allocation function. With the
selected storage and other coordinates held fixed, `partial_a S=c>=0`.
A pure scalar gradient descent `a_dot=-M*c`, `M>=0`, weakens an existing
edge; its projection onto `a>=0` cannot leave zero. This statement concerns
that additional gradient premise, not all passive contact laws: the preceding
countermodels already permit growth funded by simultaneous nodal loss.

The fixed-support nodal equations cannot distinguish

\[
\widetilde S(X,a)=S(X,a)+\Psi(a)
\]

from `S` by differentiating in `X`. For every held `a` the nodal gradients,
field and storage decay rate are identical. Once `a` varies, however,

\[
\dot{\widetilde S}=-\mathcal D+[c+\Psi'(a)]\dot a.
\]

For example, the independently chosen, bounded-below potential
`Psi(a)=beta*(a^2/2-a)` gives support gradient `c+beta*(a-1)`.
Writing `k=c+Psi'(a)`, a supplied smooth nonnegative scalar mobility `M` defines
the projected gradient rule

\[
\dot a=\begin{cases}
-M k,&a>0,\\
\max(0,-M k),&a=0.
\end{cases}
\]

In this dimensionless-conductance chart, `[M]=1/([x]^2[t])`.
Where the gradient row is active, the full balance is
`S_tilde_dot=-mathcal D-M*k^2`; on the projected boundary hold it is
`-mathcal D`. With `Psi=0`, the nonnegative cost forbids positive boundary
drive. The displayed quadratic instead grows from zero when `c<beta` and
`M>0`. The number one and the shape
of this potential encode a constitutive choice even though `beta` already
appears in the nodal model. The resulting threshold is not derived by the
fixed-support equations. This example revises the chosen storage and
kinetics; it does not invalidate the conditional bounds for `Psi=0`.
The positive-onset demonstration has an ordinary smooth field locally where
`c<beta`; no globally smooth projected boundary field is asserted.
Equivalently, adding the irrelevant constant `beta/2` gives
`Psi_plus=beta*(a-1)^2/2`: `a=0` has excess `beta/2` above this potential's
minimum. That available difference is an added relation-storage premise,
not energy obtained by changing the reference zero. This example remains
within the regular positive-background extension and does not repair the
first-neighbor normalization boundary.

**Equilibrium elimination does not supply the missing negative gradient.**
On an `a`-independent hidden domain, suppose the finite reduced storage is
`S_eff(y,a)=inf_h [S_base(y,h)+a*c(y,h)]`, with `c>=0`.
For `a_2>=a_1`, every hidden-state value is nondecreasing, so taking the
infimum preserves `S_eff(y,a_2)>=S_eff(y,a_1)`. If a differentiable interior
minimizing branch `h*(y,a)` exists, stationarity and the chain rule give
`partial_a S_eff=c(y,h*)>=0`. The same derivative holds for the value along
any differentiable interior stationary branch, without asserting that it
realizes the infimum. Thus eliminating equilibrium hidden coordinates alone
cannot produce a negative support-gradient drive from this storage.
Moving constraints, new `a`-dependent terms, nonequilibrium memory and
nodal-loss-funded contact lie outside this statement. The
[controlled hidden reduction](RELATIONAL_MEDIATOR_DYNAMICS.md#fast-mediator-reduction)
already distinguishes static elimination from exact finite-capacity dynamics;
no additional closure or evolution law follows from this monotonicity proof.

The freedom in `Psi` and its mobility is the support-dependent version of
the undetermined potential and mobility in the
[variational owner](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/TNFR_VARIATIONAL_PRINCIPLE.md#131-mixed-derivatives-require-reciprocal-coupling).
It exposes a concrete missing premise: whether a relation carries intrinsic
storage or work beyond nodal mismatch, and how that quantity couples to nodal
reorganization. Pure nodal evolution at fixed support cannot answer it.
Further progress requires an independently justified restriction on this
support sector, not tuning an allocation until links appear. Neither a unique
activation law nor a new weighted runtime is installed by these countermodels.
The [constitutive support controls](../../tests/physics/test_constitutive_support_scope.py)
separate native weighted-form observations, exact proposed support budgets
and the conditional receiver jets; they do not execute a weighted trajectory.

<a id="contact-and-internal-reorganization"></a>
## 7. Contact and internal reorganization belong to one joint state

The connection's effect on its endpoints is already part of the admitted
problem. In the continuous completion write, with held capacity,

\[
\dot X=F(X,a),\qquad \dot a=\mathcal H(X,a),\qquad X=(x,\theta).
\]

Changing `a` changes the weighted gradients, normalization and phase geometry
consumed by `F`; changing `X` changes the cost and local loss consumed by the
candidate support laws in section 6. These are two directions of dynamical
dependence. They do not establish a symmetric kinetic coefficient or select
`mathcal H`. Holding the *nodal law* fixed in that comparison did not freeze
the *nodal state* or its rates.

On a smooth admitted chart the chain rule gives

\[
\ddot X=D_XF\,F+(\partial_aF)\,\mathcal H.
\]

The first term retains internal nodal evolution; the second records the
instantaneous effect of contact growth on acceleration. The first-contact
witness above already has nonzero receiver acceleration from this second
term even though its initial receiver rates vanish. This is an alteration of
the subsequent nodal trajectory, not an instantaneous jump in `X`. The
result does not show that contact must alter every coordinate at every state.
For example, common form and phase give `q=g=0` on either compatible support;
the nodal field remains zero. Capacity is held by this model and cannot be
assigned a new evolution merely because a connection appears.

The storage also retains this joint dependence. With
`S_tilde=S_base(X)+a*c(X)+Psi(a)`, its exact balance is

\[
\dot{\widetilde S}
=\bigl[\nabla_X S_{\rm base}+a\nabla_Xc\bigr]\cdot\dot X
 +\bigl[c+\Psi'(a)\bigr]\dot a.
\]

In particular, `partial_a grad_X S_tilde=grad_X c`: the contact contribution
changes the nodal storage gradients too. The existing form/phase exchange
cancellation already uses these gradients at the current contact weight.
Reorganization and contact work must therefore be accounted for in one
balance. This identity supplies no extra reservoir and does not remove the
undetermined `Psi` or kinetics. If a further reciprocal transfer is proposed,
its change to the nodal rows must be specified and checked in this same
balance; counting the same work twice would not constitute a mechanism.

### Conditional kinetic-reciprocity audit

On the regular chart of the fully weighted extension, write
`S_tilde=S_base(X)+a*c(X)+Psi(a)` and
`k=partial_a S_tilde=c+Psi'(a)`. The mixed derivative identity is

\[
\partial_a\nabla_X\widetilde S=\nabla_X k=\nabla_Xc.
\]

This is reciprocity of the chosen state potential. It does **not** determine
the kinetic matrix. In particular, the existing nodal rows admit a conditional
block-diagonal completion: retain their form/phase exchange operator and add
only a nonnegative scalar support mobility `m`. The resulting support row is
`a_dot=-m*k` in the interior (with the declared projection at `a=0`). Its
contribution to the storage rate is $-m k^2$; the nodal rows remain unchanged
and contribute their existing $-\mathcal D$. Thus the joint rate is
$-\mathcal D-m k^2$ when the support row is active. This completion
demonstrates compatibility, not a selected law. With the current `Psi=0`,
`k=c>=0`, so this gradient row cannot give positive onset at the zero boundary.
A different boundary drive requires an additional support-storage or kinetic
premise, as in the conditional countermodel above.

By contrast, if one **additionally** requires an Onsager-symmetric cross
mobility between `X` and `a`, its support component contributes a term
proportional to `-nabla_X S_tilde` in `a_dot`, while the same cross block
contributes a term proportional to `-k` in `X_dot`. A nonzero reciprocal
kinetic block therefore changes the admitted nodal rows on a general open
state domain; preserving those rows requires its net nodal contribution to
vanish there, or requires explicitly revised nodal equations. An
antisymmetric reversible cross block has its own paired contributions and
the same row-preservation obligation. Neither type of cross block follows
from `partial_a grad_X S_tilde=grad_X k`, from passivity alone, or from the
two-way dependence of `F` and `H`. The storage choice, diagonal mobilities,
cross kinetics and any reversible exchange remain separate premises. This
conditional audit does not select an activation law or imply a regime
transition.

For hybrid contact the corresponding object is a complete reset
`(U,X)->(U_plus,X_plus)`. The
[full-reset owner](RELATIONAL_SUPPORT_EVENTS.md#nodal-reorganization-and-contact)
already separates nodal reorganization from support work in the same action.
A support-only event can have `X_plus=X` while changing subsequent rates,
as the [one-bridge interface](RELATIONAL_SUPPORT_EVENTS.md#one-bridge-interface-admission)
shows. Actual UM and RA-then-UM controls instead retain their changes to nodal
state. Neither event contract selects its own invocation.

Finally, a primitive scalar node and a composite NFR have different state
cards. The former contains only the declared coordinates of its model. The
latter can reorganize through its internal fine nodes, their form/phase
configuration and any admitted support evolution. A regional mean is not
generally sufficient: the [composition and memory results](RELATIONAL_PATTERN_MEMORY.md)
retain internal degrees of freedom or their justified memory. This is the
existing route for investigating internal deformation, not evidence of new
unmodeled coordinates inside every scalar node.

These results make joint node/contact evolution an explicit requirement for
the next admission. The audit below classifies what could supply the missing
nonzero boundary drive; it derives none. The
[research program](../RESEARCH_PROGRAM.md#research-current-question)
owns what remains.

### Zero-boundary audit: what can drive a first contact

Keep the regular weighted extension, one supplied candidate `{u,v}` and held
capacities. The storage rate is `S_tilde_dot=-mathcal D+k*a_dot` with
`k=c+Psi'(a)`, `c>=0` and `mathcal D>=0`: the nodal part supplies a cost and a
budget, neither of which is a drive. At an **uncoupled equilibrium** `(X*,0)`,
each component has `q=Bx=0` and `g=0`; hence `F=0` and `mathcal D=0`.

**Passive onset needs a nonpositive support force.** Passivity at that state
gives `k* a_dot(0)<=0`. Boundary admission also requires `a_dot(0)>=0`.
Thus `k*>0` forces `a_dot(0)=0`, and positive instantaneous onset requires
`k*<=0`, i.e. `Psi'(0)<=-c(X*)`. If `c(X*)>0`, this requires a negative
relation-storage slope within this unchanged balance. At `c=0`, however,
`Psi=0` already gives `k=0`: no negative storage is necessary for a zero-cost
rate, and the inequality selects none. A zero initial rate alone does not
exclude higher-order onset away from a full equilibrium.

On the regular `a=0` boundary near `X*`, with `k>=k_0>0`,
bounded capacities and positive background strengths, loss is quadratic in q.
A passive row therefore obeys `a_dot<=mathcal D/k=O(|X-X*|^2)`. The rows `f_1,f_2` of
section 6 are of this kind: `mathcal B<=mathcal D` vanishes at equilibrium, so
they preserve it and open contact only while the port nodes still carry a form
gradient. At `k*=0`, passivity neither forbids nor selects growth.

**A derived relation coordinate has no independent drive.** Let `a=A(X)>=0`
with closed evolution `X_dot=F(X,A(X))`. The chain rule gives exactly
`a_dot=grad A . F`, so no support row remains to choose; `A` reads both
endpoints across components, a declared cross-component dependence. If `A` is
differentiable at an interior zero, that zero minimizes `A`, so `grad A=0` and
`a_dot=0`. If A is twice differentiable there, then
`a_ddot=F^T(grad^2 A)F>=0`; this may also vanish and does not guarantee onset.
A positive first-order rate requires leaving this smooth-interior-minimum
hypothesis, for example a kink with `a_dot=A'(X;F)` a one-sided derivative.
If along an outward family `A'(X;F)>=b*epsilon`, `b>0`, while
`mathcal D=O(epsilon^2)` and `k>=k_0>0`, passivity fails for sufficiently
small epsilon. This is a directional scaling condition, not a universal
exclusion of every nonsmooth gate.

*Exact witness.* Take forms `(1+s,1,0,0)` with `s<0`, zero phases, unit
capacities, `e=w=1/2`, `beta=1` and `Psi=0`. The native `a=0` fields give
`c=1/2`, `mathcal D=s^2` and `c_dot=s/2`, so the cost falls. With threshold
`kappa=c(0)`, the linear gate
`A=(kappa-c)_+/kappa` has `a_dot(0+)=|s|` and support work `|s|/2`; the
quadratic gate `A=((kappa-c)_+/kappa)^2` has `a_dot(0)=0` and
right acceleration `a_ddot(0+)=2*s^2`; this gate is C1, not C2 at its threshold.
The linear budget `|s|/2<=s^2` holds exactly for
`|s|>=1/2`: the first-contact fixture (`s=-1`) passes and a smaller internal
gradient does not. These are first jets of the closed derived evolution; they
select neither gate.

**Boundary storage slope is not a bistability theorem.** Retain the projected
gradient row above and a C2 potential, with `kappa=-Psi'(0)`. At zero weight
and component consensus, `S_base=0`. If `c(X*)>kappa`, continuity gives a
local constrained storage minimum, neutral along the component offset family.
If `c(X*)<kappa`, increasing a at fixed X lowers storage. With `m(X*,0)>0`
the support rate is then positive: this point is not an equilibrium of the
joint system, rather than an equilibrium proved unstable. With `m=0` even
that rate conclusion fails. Equality requires higher-order information.

If Psi has an interior global minimizer `a_*>0` with the additional strict
inequality `Psi(a_*)<Psi(0)`, the completely uniform connected state attains
that lower storage. Merely having a positive minimizer does not imply the
strict inequality. Nonincrease of a semidefinite storage and two static minima
alone establish neither two attracting regimes nor a bifurcation: positivity
of the kinetics, invariant neighborhoods, neutral directions and asymptotic
behavior must be checked. The existing controls evaluate slopes, storage
values and a Hessian, not those dynamical obligations.

| Candidate source | It must still supply | At an uncoupled equilibrium |
| --- | --- | --- |
| Nodal rows: cost `c`, loss `mathcal D` | Nothing | Cost obstructs and loss only funds: no drive |
| Passive allocation of loss | The allocation rule | Rate bounded by zero when `k>0`; zero-cost case separate |
| Gradient row with relation storage | `Psi'(0)` and a mobility | Positive rate for `c(X*)<kappa` only with positive boundary mobility |
| Smooth derived coordinate | The function `A` | No first-order onset at an interior zero; higher orders need checking |
| Kinked derived coordinate (gate) | `A` and its threshold | Fails under the stated linear-drive/quadratic-loss scaling |
| Hybrid reset | Candidate, time, reset and budget | [Existing event contracts](RELATIONAL_SUPPORT_EVENTS.md#support-law-choice-and-clock) |

This audit derives no first contact. It reduces the missing information to a
relation-storage slope, an allocation, a gate threshold or an event rule; the
nodal rows supply none of them and none is installed. The
[constitutive support controls](../../tests/physics/test_constitutive_support_scope.py)
check symbolic jets and represented storage/Hessian controls, including a
numerical spectrum. They execute no weighted trajectory.

### Composite internal storage reduces to the elimination obstruction

A composite NFR carries internal fine nodes, and the
[sufficient interface card](RELATIONAL_SUPPORT_EVENTS.md#8-one-supplied-bridge-sufficient-interface-and-endpoint-only-obstruction)
retains their state behind each port. One might expect that large internal
storage, such as a protected winding, could supply the negative slope the
scalar node lacks. It does not, for a first contact at an uncoupled
equilibrium: that internal storage is exactly the hidden-coordinate domain of
the [elimination argument](#autonomous-contact-completions)
in section 6.

Write the composite internal coordinates as `h` and the external partner state
as `y`. A single supplied candidate adds `a*c(h,y)` with the nonnegative port
cost `c=\tfrac12(x_u-x_v)^2+\beta(1-\cos(\theta_v-\theta_u))>=0`; the internal
graph, and hence the domain of `h`, does not depend on `a`. The reduced storage
is `S_eff(y,a)=\inf_h[S_int(h)+a*c(h,y)]`. By the envelope identity at a
differentiable interior minimizer `h*(a)`,

\[
\left.\frac{\partial S_{\rm eff}}{\partial a}\right|_{a=0}=c\bigl(h^*(0),y\bigr)\ge 0,
\]

because the implicit variation `dh*/da` is annihilated by internal
stationarity. The slope reads only the ports, at the composite's own internal
equilibrium `h*(0)`. Internal reorganization can fund contact only while the
chosen allocation has loss available. For the port-local allocation this needs
nonzero endpoint form gradients. Those nodal gradients vanish at equilibrium;
they are not the support derivative c, which may remain positive.

For a protected winding, use that fixed sector as the hidden domain, or retain
only the stationary-branch identity. A local minimum is not automatically the
global infimum over an unrestricted phase domain.

At a stationary internal preparation its first-order internal storage variation
vanishes; this does not make its whole stored cost constant during deformation.
A winding is retained along continuous paths avoiding its branch boundary.
Changing it can involve a phase reset on unchanged support or a path leaving
that protected chamber, not necessarily deletion of an internal cycle.
The [complete-reset accounting](RELATIONAL_SUPPORT_EVENTS.md#nodal-reorganization-and-contact)
retains both state and support effects. Nonequilibrium dynamics leaves the
stationary-elimination premise, but need not change the hidden-state domain.

*Exact witness.* Take two disjoint acute winding-one rings as composites and
one supplied unit port bridge, read through the shared reset observer. On an
`n`-ring the equal-gap winding state has gap `2\pi/n<\pi/2`, local phase cost
`1-\cos(2\pi/n)` per edge with `\cos(2\pi/n)>0`, so it is a strict local
minimum of phase storage modulo common rotation in the fixed winding class.
Its value `n(1-\cos(2\pi/n))` differs with `n`
(`5(1-\cos 72^\circ)` against `7(1-\cos(360^\circ/7))`), yet with aligned ports
the first-contact storage change is exactly zero for both. Offsetting the port
phase by `\delta` gives change `1-\cos\delta`, and an EPI contrast `r` at the
ports gives `r^2/2`; both are nonnegative and read only the ports, never the
internal winding. These are detached storage snapshots of the port-cost jump,
not a weighted trajectory or an occurrence law.

This is the composite branch of the stationary, fixed-hidden-domain
obstruction, not an exclusion of every composite mechanism. Moving constraints,
nonequilibrium internal dynamics and new support-dependent storage terms must
be assessed with their own complete laws.

<a id="nonequilibrium-internal-memory-is-a-prepared-dissipating-excess"></a>

### Nonequilibrium memory retains preparation and evolving boundaries

Static elimination assumed the internal coordinate sits at its equilibrium.
A genuinely distinct branch keeps a slow internal coordinate `h` out of
equilibrium. Its exact evolution retains the initial state,

\[
h(t)=e^{A_ht}h_0+\int_0^t e^{A_h(t-s)}R_h(y(s),h(s))\,ds,
\]

through the [hidden-memory owner](RELATIONAL_PATTERN_MEMORY.md#3-exact-hidden-memory-retains-its-initial-condition).
The initial state must be retained, but a zero h0 need not stay zero: the
nonlinear source and moving boundary can generate hidden state. The existing
[zero-hidden-state counterexample](RELATIONAL_PATTERN_MEMORY.md#5-zero-initial-hidden-state-is-not-an-invariant-preparation)
already makes this distinction.

For the [fast-mediator chart](RELATIONAL_MEDIATOR_DYNAMICS.md#fast-mediator-reduction),
`E_exc=S_full-S_eff=u^2+2*beta*cos(delta/2)*(1-cos v)>=0` on its stated domain.
This is excess over the instantaneous frozen-boundary reconstruction, not
necessarily over a full joint equilibrium. Along the full law,
`E_exc_dot=-mathcal D-grad(S_eff) dot F(y,z)`, so total storage loss alone
does not fix the sign of the excess derivative.

A static P3 control makes this concrete without a new solver. Put the mediator
at node 1, forms `(1,1/2,0)`, phases zero, capacities `(1,3,2)` and
`e=w=1/2`, `beta=1`. The same two-edge midpoint decomposition has zero initial
excess. Native rates give `u_dot=-1/8`, `v_dot=1/(8*pi)` relative to the moving
endpoint means, while total storage rate is `-3/8`. Consequently
`E_exc_dot(0)=0` and `E_exc_ddot(0)=(1+1/pi^2)/32>0`.
Hidden excess can grow while total storage falls; its presence is not always
an independently supplied nonzero hidden preparation. The
[shared-field control](../../tests/physics/test_relational_coefficient_scope.py)
keeps represented rates distinct from this ideal derivative identity.

The prepared P2 storage/loss check remains a valid special case, not a theorem
of monotone hidden memory. None of these rewrites alone selects a support row,
but neither do they exclude a separately justified internal mechanism.

<a id="declared-forcing-or-gamma-is-an-external-input-not-a-derivation"></a>

### Declared forcing changes work, not the support gradient

The live Gamma registry supplies `dx/dt=nu_f*p+Gamma`. If only this form source
is added to the weighted comparison, the chain rule becomes
`S_tilde_dot=-mathcal D+q^T Gamma+k*a_dot`. Source work can have either sign;
moving form at zero capacity does not by itself fund contact. In particular
`q=0` gives zero instantaneous source work despite a possible nonzero form rate.
Gamma changes the work balance, not the storage derivative `k=c+Psi'(a)`.

The source law and provenance must be declared, whether it is prescribed
externally or depends on retained state. The unforced relational executor
rejects nonzero Gamma; this forced comparison is not installed. Neither a
source nor its budget alone selects support evolution or event occurrence.

### The origin of relation storage is a nonselection classification

The reviewed branches expose remaining premises; they are not an exhaustive
classification of all possible support laws. A negative support slope, work
available to pay positive support cost, and a rule selecting occurrence are
different quantities. At an uncoupled equilibrium the unchanged unforced
balance has vanishing nodal loss; its zero-cost case remains separate.

| Mechanism reviewed | Remaining obligation |
| --- | --- |
| Relation-storage potential | Storage slope and kinetics; negative slope is not required at zero cost |
| Loss allocation | An allocation of contemporaneous loss, not a negative support gradient |
| Derived relation coordinate | Chain-rule closure, domain and any gate premise |
| Stationary composite reduction | Nonnegative slope on the fixed hidden domain; moving constraints are outside this proof |
| Nonequilibrium memory | Initial state and boundary-driven dynamics; hidden excess need not decay monotonically |
| Declared forcing/Gamma | Signed source work and a support law; forcing alone does not determine a storage slope |
| Hybrid reset | Candidate, time, reset and budget via the [event contracts](RELATIONAL_SUPPORT_EVENTS.md#support-law-choice-and-clock) |

The distinct autonomous countermodels in section 6 prove nonselection by the
compared premises, not impossibility of autonomous continuous formation. The
event-law comparison retains different support and occurrence hypotheses;
placing both results in a table does not exclude every future completion.
Primitive formation and independent selection of its law remain open. The
[execution plan](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/research/FIVE_STAGE_EXECUTION_PLAN.md#current-g3-gate)
owns the next bounded admission, not a theorem that these premises are exhaustive.

### A possible regime transition is an open interpretation

The passage from separately evolving patterns to a maintained coupled
organization could be investigated as a transition of the joint dynamics.
This meaning of transition is distinct from changing the angular phase
`theta` of a node. The smooth positive-onset argument alone establishes
neither a critical threshold nor a change of stability or a maintained coupled
regime. The [small-source result](#passive-contact-acquired-response) separately
proves acquisition and recovery of an elementary response family. It does not
prove a bifurcation; a weight becoming positive alone remains insufficient.

Once a joint law is justified, identify its uncoupled and coupled invariant
states or persistent regimes and the declared preparation or model parameter
being varied. A stability change or coexistence of distinct regimes would
provide a concrete mechanism to examine; a threshold assigned to a diagnostic
would not derive it. The gradient row of the
[zero-boundary audit](#zero-boundary-audit-what-can-drive-a-first-contact)
locates a boundary-force sign change for a supplied potential, not by itself
a bifurcation or two attracting regimes. Its kappa is declared and the
projected joint dynamics needs the separate stability analysis above.
A finite-network dynamical bifurcation, if
established, would retain its own scope rather than establish a physical
thermodynamic transition. This is an interpretation criterion for the same
contact study, not a new campaign or an additional phase-transition law.

<a id="passive-contact-resource-budget"></a>
### Integrated growth and shared local loss

The following results retain the fully weighted rows, held positive capacities,
fixed positive background strengths, the admitted regular phase chart, and
`Psi=0`. They concern the existing passive completions, not native bare-neighbor
phase execution. For one candidate set `r=c/beta` and
`a_dot=(mathcal B/beta) h(r)`. Suppose, additionally, that a fixed `kappa>0`
satisfies

\[
 (r+\kappa)h(r)\le1
 \quad\hbox{on the entire visited cost domain}. \tag{J1}
\]

This is stronger than passivity `r h(r)<=1`. Both existing functions
`h_1=1/(1+r)` and `h_2=1/(1+r)^2` satisfy (J1) with `kappa=1`.
The auxiliary accounting functional, without any change to the storage or
equations, obeys

\[
 Q=S+\kappa\beta a,\qquad
 \dot Q=-\mathcal D+(r+\kappa)\mathcal B h(r)
 \le-(\mathcal D-\mathcal B)\le0. \tag{J2}
\]

Since `S>=0` and `a_dot>=0`, every admitted continuation satisfies

\[
 0\le a(t)-a(0)\le {S(0)\over\kappa\beta}. \tag{J3}
\]

This includes the original transient storage; it neither adds a reservoir
`Psi=beta*a` nor changes the support force. The bound holds up to any regular
existence time. If existence is global, monotonicity and boundedness give a
finite `a_infinity`, without determining its value or an arrival time.
Passivity alone does not imply (J1): a nonnegative smooth `h` can obey
`rh<=1` while saturating it at positive r, where every positive kappa fails.
Also, `h=0` satisfies (J1) but produces no onset.

For several supplied distinct candidate pairs, allocating `D_u+D_v` to every
pair can spend the same nodal loss repeatedly. Introduce explicitly supplied
nonnegative endpoint fractions `alpha_ie`, zero off the candidate endpoints,
with `sum_e alpha_ie<=1` for each node, and define

\[
 \mathcal B_e=\sum_i\alpha_{ie}D_i,\qquad
 \sum_e\mathcal B_e\le\mathcal D,\qquad
 \dot a_e={\mathcal B_e\over\beta}h_e(c_e/\beta). \tag{J4}
\]

These are additional allocation premises, not derived candidate or occurrence
laws. Use fixed fractions for the continuation results below. A state-dependent
allocation additionally needs smoothness and the symmetries consumed by any
quotient; the instantaneous inequality alone does not establish them.
Recompute each nodal loss from the same current weighted state once,
then allocate it. The full support-work balance gives

\[
 \dot S=-\mathcal D+\sum_ec_e\dot a_e,\qquad
 Q=S+\kappa\beta\sum_ea_e,\qquad
 \dot Q\le-\bigl(\mathcal D-\sum_e\mathcal B_e\bigr)\le0,\qquad
 \sum_e[a_e(t)-a_e(0)]\le {S(0)\over\kappa\beta}. \tag{J5}
\]

Each `h_e` must meet (J1) with the common kappa. A simple failure control is
one node with loss one assigned completely to two cost-nine contacts, with
`beta=1,h=h_1`. Each rate is `1/10`, but total work is `9/5`, exceeding
the total loss. Splitting that node's allocation equally restores the shared
balance. Even a currently zero loss does not waive allocation admission for
later states.

The exact [contact budget owner](../../src/tnfr/physics/passive_contact.py)
implements both existing completions and the `kappa=1` aggregate growth bound.
Its inputs are primitive declared costs, losses, candidate endpoints and
fractions; it does not authenticate them against a graph or prove a future
domain. A required aggregate increase above (J5) is excluded under the
continued premises. Equality or a smaller requirement establishes no acquisition.
Any such requirement must come from an independently defined joint identity.

<a id="passive-contact-stationary-limits"></a>
### What compact regular continuation can sustain

On a domain with `r_e<=R`, (J1) gives
`r_e h_e(r_e)<=R/(R+kappa)`. Hence the same complete balance implies

\[
 \dot S\le-{\kappa\over R+\kappa}\mathcal D. \tag{J6}
\]

Suppose the autonomous joint orbit has compact closure strictly inside an
admitted regular domain, possibly after quotienting exact common form and
phase symmetries. The bounds and laws must be well defined in that quotient.
LaSalle's invariant-set argument then places its omega-limit set in the
largest invariant subset of `mathcal D=0`. This is a conditional dynamical
statement; bounded coordinates approaching a singular phase resultant do
not supply its compact regular hypothesis.

Here that invariant subset is stationary. Positive e, capacities and strengths
give `q=0`, so every support rate and `theta_dot` vanishes. The weighted graph
is therefore fixed on an orbit staying in this subset. On each connected
component C, `q=0` makes x constant. Remaining there requires
`B N g=0`, so `nu_i g_i=k_C` on C. But the actual weighted phase geometry gives

\[
 \sum_{i\in C}H_i g_i
 =\sum_{i\in C}\operatorname{Im} Z_i=0,
 \qquad
 k_C\sum_{i\in C}{H_i\over\nu_i}=0. \tag{J7}
\]

The last sum is strictly positive; hence `k_C=0`, `g=0` and `x_dot=0` too.
The quotient introduces no concealed uniform drift: the same argument kills
it. Thus the compact regular omega-limit set consists of stationary joint
states. This does not identify a unique equilibrium or its basin. It excludes
a nonconstant periodic orbit within these premises, while allowing transient
activity and response to a supplied perturbation. Neither mathematical
storage nor this relaxation result establishes a physical thermodynamic law.

<a id="passive-contact-regular-continuation"></a>
### An explicit low-storage source domain removes the phase-boundary assumption

Let the fixed background strengths satisfy `d_i^bg>0`, and let S_0 be the
actual initial storage of the same fully weighted state. For the existing
completions, or fixed-fraction generalizations satisfying (J1), assume

\[
 \delta=\min_i d_i^{\rm bg}-S_0/\beta>0. \tag{J8}
\]

Every term of V_W is nonnegative, and a node's incident terms form a subset
of the undirected edge terms. Throughout a regular solution, passivity gives

\[
 \operatorname{Re}Z_i
 =d_i-\sum_jW_{ij}[1-\cos(\theta_j-\theta_i)]
 \ge d_i-V_W\ge d_i^{\rm bg}-S_0/\beta\ge\delta. \tag{J9}
\]

Thus `|arg Z_i|<pi/2`. For `|z|<pi/2`, `sinc(z)>=cos(z)`, since
`sin(z)-z cos(z)` has derivative `z sin(z)>=0` for nonnegative z and the
comparison is even. Consequently `H_i>=pi Re Z_i>=pi delta`. This supplies
a uniform regularity margin; it does not require every edge gap to be acute.
Failure of (J8) is inconclusive rather than proof of a singular trajectory.

The maximal solution is global under these premises. The growth budget bounds
all candidate weights; the fixed positive backgrounds bound d away from zero,
and (J9) bounds H away from zero. Also `|g_i|<1/2`. With held finite positive
coefficients and capacities, the nodal rows therefore obey finite bounds
`|x_dot|<=C_1|x|+C_2` and `|theta_dot|<=C_3|x|`. Gronwall bounds x on each
finite interval, and integration bounds any chosen real phase lift on that
interval. Contact weights remain bounded and nonnegative. Smooth local
continuation extends past any proposed finite endpoint, because that finite
state stays inside the regular chart with a uniform margin. This proves
neither bounded unwrapped phases nor a bounded absolute form mean for all time.

For a background consisting of exactly two connected components, let one
candidate bridge have `a(0)=0` and `mathcal B(0)>0`. Both existing h_1,h_2 are
positive, so there is a finite tau with `a(tau)>0`; monotonicity retains this
positive lower bound. The strict conditions (J8) and `mathcal B(0)>0` define
a nonempty relatively open source subclass on the zero-contact preparation
manifold. For example, the existing first-contact fixture has `S_0=1/2`,
`beta=1`, all background strengths one, and `mathcal B(0)=1/2`.
It therefore admits global regular continuation and `0<a_infinity<=1/2`
under either completion. These are analytic consequences of the already
declared source, not evaluated trajectories or an identified final organization.

For any such tau the connected graph has `gamma=lambda_2(B(tau))>0`.
Writing `P=I-11^T/n`, nondecreasing weights imply

\[
 2S_0\ge x(t)^T B(t)x(t)
 \ge x(t)^T B(\tau)x(t)
 \ge\gamma\,|Px(t)|^2,\qquad t\ge\tau. \tag{J10}
\]

Hence the orbit is precompact modulo one common form translation, with
circular phases on a finite torus and bounded relation coordinates. The
complete law and storage descend to this quotient for the existing laws and
fixed shares; arbitrary absolute-form-dependent allocations would not do so.
Its closure stays regular by (J9). The stationary-set result above now
applies without an assumed compact trapping domain. Distance to that set in
the quotient tends to zero, and every contact has a finite limit. This is not
convergence to a specified equilibrium, phase consensus, a common destination
or a uniformly timed acquired identity.

Non-consensus stationary states occur even inside this sufficient domain.
On the four-node chain with weights `(1,a,1)`, uniform form and phases
`(0,0,pi,pi)` give `Z=(1,1-a,1-a,1)`, `q=g=0` and `S=2 beta a`.
For `0<a<1/2`, (J8) holds and both support rates vanish. This prepared
counterexample establishes neither attraction nor access from the zero-contact
source; it prevents replacing stationary-set convergence by phase consensus.

The exact growth-bound consumer optionally returns the nodewise lower bounds
`d_i^bg-S_0/beta` from admitted scalar premises. It does not independently
verify a graph's initial storage/background or install this weighted dynamics.
Positive margins justify the stated conditional domain; nonpositive margins
leave that sufficient condition unavailable. The
[existing source controls](../../tests/physics/test_constitutive_support_scope.py)
connect these bounds to the native disconnected first-contact fixture.

<a id="joint-contact-scaling-and-memory"></a>
### Whole-model scaling, retained relations and the response criterion

The fixed-weight cancellation in section 4 extends to the complete family of
the two autonomous completions. Multiply every background weight and every
candidate weight by a constant `rho>0`, retaining x, theta, capacities, beta
and clock. Then q, d, H, S and every nodal loss scale by rho, whereas g and
each contact cost do not. With fixed allocation fractions, the full equations
therefore give

\[
 F_{\rho W}(X)=F_W(X),\qquad
 f_e(X,\rho W)=\rho f_e(X,W),\qquad
 X_\rho(t)=X(t),\quad a_{e,\rho}(t)=\rho a_e(t). \tag{J11}
\]

Local uniqueness gives the last correspondence over the matched regular
existence interval. Since background weights are parameters, this is a
conjugacy of the model family, not an additional orbit within one fixed
background experiment. It justifies one constant background reference scale
and avoids redundant comparisons. It does not authorize scaling a alone,
using a time-varying normalization, dropping candidate-zero coordinates or
identifying an absolute weight from scale-invariant nodal observations.
Weight/storage readouts and interventions that break this matching need their
own transformation. This adds no measured execution-speed claim.

Within a fixed background, uniform form and phase give `q=g=0` and zero
support rates for every admissible candidate weight. There is therefore a
continuum of joint equilibria. Since the allocation is quadratic in q,
its first derivative vanishes there, and `partial_a F=0` at uniform X.
The joint linearization retains neutral relation directions. An individual
equilibrium specified by an exact interior weight cannot be asymptotically
attracting in the full joint state: arbitrarily nearby distinct relation
equilibria remain distinct, even after common nodal symmetries are removed.

Those neutral coordinates remain predictively relevant. Take two unit P2
background components and a bridge `(1,2)` of weight a, uniform form/phase,
and positive fixed capacities. Apply the same supplied form perturbation
`x_1 += epsilon` to two preparations having different a. At receiver 2,

\[
 \dot x_2=e\nu_2\epsilon{a\over1+a},\qquad
 \dot\theta_2=-{w\nu_2\epsilon\over\beta\pi}{a\over1+a},\qquad
 \dot a=O(\epsilon^2). \tag{J12}
\]

The two nodal rates are exact initial formulas at phase consensus. Equal
unperturbed nodal observations do not determine the response: relative
relation weights must be retained or otherwise identified. This is a prepared
state counterexample, not proof that a particular actual source acquires both
weights. The matched perturbation has supplied work `(1+a)*epsilon^2/2`;
equal form amplitude does not mean equal work. No registered operator or
autonomous perturbation is inferred. The
[native EPI response control](../../tests/physics/test_passive_contact.py)
checks the form rate at phase consensus using the existing weighted pressure
owner, without executing the weighted nonlinear phase row.

A joint identity therefore needs a stated response family/tolerance or an
independent source-selection argument, rather than attraction to an exact
chosen contact weight. A positive edge, zero baseline nodal velocity or a
Laplacian gap alone establishes neither that identity nor a self-sustained
oscillator. Stability must retain the complete node/relation Jacobian,
including `partial_a F` and the state derivative of the support row.

<a id="joint-contact-moving-mean"></a>
### An instantaneous balance is not a conserved moving mean

For chosen continuous phase lifts let `m_i=H_i/nu_i`, `M=sum_i m_i` and
`mu=sum_i m_i theta_i/M`. The complete phase row gives the instantaneous
annihilation `sum_i m_i theta_dot_i=(w/beta) sum_i q_i=0`. Differentiating
the actual moving weights nevertheless gives

\[
 \dot\mu={1\over M}\sum_i\dot m_i(\theta_i-\mu). \tag{J13}
\]

Here H changes with both phase and contact weight. Thus this phase mean is
not a conserved charge in general. A centered chart must retain this term;
global phase compactness concerns circular phases, not arbitrary unbounded
real lifts. Similarly, a moving reference `X_*(a)` contributes
`-D_a X_*(a) a_dot` to its deviation row, and a quadratic deviation metric
contributes its actual time derivative. Frozen-weight stability estimates
do not remove these terms.

For two connected background blocks of sizes n_L and n_R joined by a single
weight a, the combinatorial Laplacian additionally satisfies

\[
 \lambda_2(B(a))\le a(1/n_L+1/n_R). \tag{J14}
\]

Use a trial vector constant `1/n_L` on the left and `-1/n_R` on the right;
its mean is zero and its Rayleigh quotient is the right side. A uniformly
positive inter-block gap cannot hold through zero contact. This statement
concerns the combinatorial Laplacian, not the complete form/phase/relation
Jacobian; it supplies no automatic time-scale separation. Keep the relative
block mode and relation coordinate until a justified later domain permits
their controlled elimination.

<a id="passive-contact-family-stability"></a>
### A predictive equilibrium family has full-state local attraction

Retain the complete fully weighted law and either existing passive support
row. An elementary identity can retain common form/phase, a relation profile,
and recovery/transmission under a declared probe. For the two unit P2
backgrounds with candidate `(1,2)`, define the equilibrium family by common
form and phase, `0<a<1/2`, and the retained susceptibility `chi=a/(1+a)`.
The supplied probe is `x_1 -> x_1+epsilon`; the output is the incremental
receiver form rate. This fixes a family and a response before selecting a
source or a final weight. It includes transverse recovery, not merely
connectivity. Exact equilibrium membership is asymptotic; finite acquisition
means eventual entry and retention within a stated positive nodal tolerance
and a local recovery neighborhood. There is no source-uniform minimum gain
or maximum arrival time in this definition.

At any common nodal equilibrium let `K=N D^-1 B` and `M=D N^-1`.
The argument derivative is `D_theta g=-D^-1 B/pi`, and `H=pi D`.
Derivatives of H or normalization multiply `q=0`; support rates are quadratic
in q, and `F(X,a)=0` at common X for every a. Thus the **full** Jacobian is

\[
 J=\begin{pmatrix}
 -eK&-wK/\pi&0\\
 wK/(\beta\pi)&0&0\\
 0&0&0
 \end{pmatrix},\qquad MK=B. \tag{J15}
\]

K is similar to `M^-1/2 B M^-1/2`. For connected W its spectrum is a simple
zero and positive values mu. In coordinates `u=x/sqrt(beta)`,
`omega=w/(pi sqrt(beta))`, each transverse block is `mu C`, where
`C=[[-e,-omega],[omega,0]]`. Its roots are
`mu*(-e +/- sqrt(e^2-4omega^2))/2`, with negative real parts. Critical damping
can give a defective negative block; its polynomial factor does not destroy
exponential stability, but forbids assuming the sharp exponential alone.
The zero eigenspace is semisimple and consists exactly of the two common
nodal shifts and the retained relation directions. It is tangent to the
equilibrium family, not an omitted instability or a contracting contact mode.

Here is a local proof that retains the moving metric. On a compact contact
interval strictly inside the positive domain, use a **fixed** orthonormal
chart perpendicular to the common nodal shifts. The exact quotient row is
`z_dot=L(a)z+R(z,a)`, `a_dot=f(z,a)`, with `R=O(|z|^2)` and
`f=O(|z|^2)`. Every L is Hurwitz. Its smooth positive Lyapunov solution
`P_a L+L^T P_a=-I` has uniform bounds on this interval. Therefore

`d(z^T P_a z)/dt=-|z|^2+2z^T P_a R+z^T(D_a P_a)[f]z`

is at most `-|z|^2/2` in a sufficiently small tube: the remainder terms
are respectively cubic and quartic. Integrating `|a_dot|<=C|z|^2`
bounds the total contact drift by `C'|z(0)|^2`; choose the tube inside an
interior contact margin to close the argument. Transverse coordinates decay
exponentially and a converges. The actual common-coordinate derivatives are
`O(|z|)` and hence integrable, so they converge too. This proves convergence
to a source-dependent family member, without assuming a conserved mean.
The tube and constants can degenerate at a=0. This local proof alone supplies
no zero-contact source entry. The selective
[Wiggins/Kuehn reading](../BIBLIOGRAPHIC_METHODS.md#bibliographic-contact-identity-reading)
supports this distinction; no fast-slow parameter or global Fenichel theorem
is presumed.

<a id="passive-contact-zero-source-trapping"></a>
### A common metric controls entry without an initial inter-block gap

A separate argument now covers a nonempty small-source domain. Keep positive
held e, w, beta and capacities, positive background strengths, one bridge
between two connected background components, and either existing support row.
Set `u_i=(x_i-x_*)/sqrt(beta)` and `phi_i=theta_i-theta_*` using one **fixed**
common reference and consistent real phase lifts. Put `z_i=(u_i,phi_i)` and

\[
 P=\begin{pmatrix}1/e&1/(2\omega)\\
 1/(2\omega)&1/e+e/(2\omega^2)\end{pmatrix},\quad
 C^TP+PC=-I,\quad
 \det P=1/e^2+1/(4\omega^2)>0,\quad
 V=\sum_i{d_i\over\nu_i}z_i^TPz_i. \tag{J16}
\]

P is a mathematical Lyapunov metric in the declared structural units, not new
storage or a constitutive law. The normalized nodal coordinates are
dimensionless; the fixed reference does not move, whereas the d-dependent
metric does. Its derivative is essential below.

Suppose `|z_i|<=R<=1/4`. For `delta_ij=phi_j-phi_i` put `rho=2R`,
`A_i=sum_j W_ij cos(delta_ij)/d_i`,
`b_i=sum_j W_ij sin(delta_ij)/d_i`,
`mu_i=sum_j W_ij delta_ij/d_i`, and
`t_i=sum_j W_ij delta_ij^2/d_i`.
Then `A_i>=1-rho^2/2>=7/8`, `1-A_i<=t_i/2`, `|b_i|<=rho`,
and `b_i^2<=t_i`. The argument lies in `[-rho,rho]`. Using the elementary
sine and arctangent cubic remainder bounds gives

\[
 |\arg Z_i-\mu_i|
 \le\rho t_i\left({1\over6}+{1\over2A_i}+{1\over3A_i^3}\right)
 \le4Rt_i,\qquad
 0\le\eta_i:={\pi d_i\over H_i}-1\le t_i. \tag{J17}
\]

For the first estimate split the error into `b_i-mu_i`, `b_i/A_i-b_i`,
and `atan(b_i/A_i)-b_i/A_i`; the bracket is less than two at `A_i>=7/8`.
For the second, `A_i<=H_i/(pi d_i)<=1` follows from
`sinc(alpha)>=cos(alpha)` and `|Z_i|<=d_i`, so
`eta_i<=(1-A_i)/A_i<=4t_i/7`.

Write `v=B u`, `s=B phi`, `m_i=d_i/nu_i`. The exact rows decompose as
`z_dot_i=(nu_i/d_i)C(Bz)_i+r_i`, where
`m_i r_i^u=omega d_i(arg Z_i-mu_i)` and
`m_i r_i^phi=omega v_i eta_i`. Let
`E_u=sum_edges W(Delta u)^2`, `E_phi=sum_edges W(Delta phi)^2`,
and `E=E_u+E_phi`. Incident sums `E_u,i,E_phi,i` count every edge twice.
Equation (J17) gives `|m_i r_i^u|<=4omega R E_phi,i`.
Cauchy's inequality and `sqrt(E_phi,i/d_i)<=2R` give
`|v_i|E_phi,i/d_i<=2R sqrt(E_u,i E_phi,i)<=R(E_u,i+E_phi,i)`.
Consequently `2sum_i m_i z_i^TP r_i<=20||P||omega R^2 E`.

The exact linear contribution is `-E`, without a spectral-gap denominator.
Also `a_dot<=2e nu_max E_u`, since both h choices are at most one.
At the two ports `d_dot_i=a_dot`; hence
`sum_i m_dot_i z_i^TPz_i<=4||P||e(nu_max/nu_min)R^2 E_u`.
The complete derivative therefore obeys

\[
 \dot V\le-[1-\|P\|(20\omega+4e\kappa_\nu)R^2]E,
 \qquad \kappa_\nu=\nu_{\max}/\nu_{\min}. \tag{J18}
\]

These bounds extend to several candidate edges with fixed admitted shares:
`sum_e a_dot_e<=2e nu_max E_u` by the nonduplicated allocation (J5),
and the metric-growth bound is at most
`2||P||R^2 sum_e a_dot_e/nu_min`. This extends trapping, not a guarantee
that those candidates activate or connect the graph.

Choose R so that the square-bracket coefficient in (J18) is at least one
half. With `m_min=min_i(d_i^bg/nu_i)`, require

\[
 V(0)<m_{\min}\lambda_{\min}(P)R^2. \tag{J19}
\]

No first exit through `max_i|z_i|=R` is possible: V is nonincreasing inside,
whereas an exit requires at least the right side of (J19). The strict initial
margin persists. All nodal coordinates stay bounded in this **fixed** chart,
and `Re Z_i>=d_i^bg cos(2R)>0`. The existing resource bound keeps all contact
weights bounded. Thus the full state remains in a compact regular domain and
the solution is global. This proves trapping even through a=0, where the
inter-block spectral gap vanishes; it does not assert a uniform positive gap.

If the initial bridge allocation is positive, either support row gives
positive onset. At some finite tau the connected support has `a(tau)>0`,
which is retained monotonically. Applying LaSalle to (J18) on the trapped
full state puts the omega set in `E=0`. Connectedness then forces common
form and common lifted phase, with zero support rate. The contact has a
positive finite limit. The local family theorem at an omega-limit point
upgrades approach to the family to convergence to one member, including the
actual common coordinates. There is no selected common destination across
the source family and no sustained autonomous oscillation in this regime.

<a id="passive-contact-acquired-response"></a>
### An explicit source domain acquires an elementary response organization

Specialize to the declared structural units `e=w=1/2`, `beta=nu_i=1`.
Then `P=[[2,pi],[pi,2+pi^2]]`, `P>I`, `||P||<14`, and
`omega<1/6`. Positivity of `P-I` follows from its positive first minor and
determinant one. Set `R=1/16`; the loss coefficient in (J18) is greater
than `1-14*(16/3)/256=17/24>1/2`. For zero initial candidate weights,
the following rational upper bound admits a source without a floating-point
replacement of pi:

\[
 V(0)\le U_0:=\sum_i d_i^{\rm bg}
 \left(2u_i^2+{44\over7}|u_i\phi_i|+12\phi_i^2\right)
 <{\min_i d_i^{\rm bg}\over256}. \tag{J20}
\]

The upper bound uses `pi<22/7` and `pi^2<10`. It is sufficient, not necessary.
The [exact source-bound reader](../../src/tnfr/physics/passive_contact.py)
computes it from admitted primitives, keeping real lifts and strict comparison
before rounding. It does not authenticate the graph, selected coefficients,
zero contacts or positive local onset. A failed or equal bound is inconclusive.

For the two unit P2 backgrounds and bridge `(1,2)`, the new seed
`x=(0,1/32,0,0)`, `theta=0`, `a=0` has
`V_0=U_0=1/512`, `S_0=1/2048`, and `B_local(0)=1/2048`.
It satisfies all strict conditions. Both controls have positive onset:
`a_dot_1(0)=1/2049`, `a_dot_2(0)=2048/2049^2`.
Continuity makes the strict domain relatively open on the a=0 preparation
manifold, including nearby nonuniform phases and forms. These are analytical
statements; the [native initial-field controls](../../tests/physics/test_constitutive_support_scope.py)
read only the disconnected initial state, without a weighted trajectory.

For every source in this unit-background domain,
`S_0<=sum_i d_i^bg |z_i|^2<=V_0<1/256`, using
`1-cos(delta)<=delta^2/2` and `y^T B y<=2sum_i d_i y_i^2`.
Thus `0<a_infinity<=S_0<1/256<1/2`; the limit lies inside the independently
defined identity family. The exact seed has the sharper `a_infinity<=1/2048`.
At a=0 it lacks the joint identity and direct cross-port response. At positive
contact its retained response is

\[
 F_{x,2}(x+\epsilon e_1,\theta,a)-F_{x,2}(x,\theta,a)
 =e\nu_2\epsilon\,{a\over1+a}. \tag{J21}
\]

This increment is exact at arbitrary admitted phases because g does not depend
on x. At phase consensus the phase increment is the second formula in (J12);
elsewhere its actual H_2 is required. The full finite-time tangent response
at equilibrium is `exp(tJ)` applied to the probe, with `O_T(epsilon^2)` error
on each fixed horizon. The local theorem proves return after a sufficiently
small supplied probe, with `a_after-a_before=O(epsilon^2)` and hence a
quadratic change in chi. Nonlinear support is not frozen by its zero tangent.
At equilibrium the supplied probe work is `(1+a)epsilon^2/2`; at a general
state it additionally contains `epsilon q_1`. Neither a registered operator
nor autonomous probe occurrence is inferred.

Every fixed positive nodal tolerance is eventually entered and retained.
At sufficiently late finite states, small probes stay in a local recovery
domain and return to the family. Exact consensus is generally only asymptotic.
There is no uniform acquisition deadline, lower gain or probe amplitude as
`a_infinity` approaches zero. Arbitrarily repeated probes need a cumulative
work/contact-drift budget. The family is a stationary response organization,
not an internally self-sustained oscillator.

This closes **conditional elementary acquisition from supplied constituents**,
maintenance and local response for both existing completions. It does not
derive the constituents' isolated formation, candidate access, the support
law, a source-selected response floor, a nonuniform pattern or a hierarchy.
The old amplitude-one source has `V_0=2` in this chart and is not certified
by (J20); no failed trajectory or non-acquisition result follows. Its prior
evidence is unchanged. The two-ring historical formation images belong to a
different complete law and have not been substituted into this theorem.

<a id="passive-contact-source-response"></a>
### All-time resource accounting determines a retained-response scale

Keep the same two unit P2 backgrounds, candidate `(1,2)`, full endpoint loss
allocation, `e=w=1/2`, `beta=nu_i=1` and structural clock. The source is
`x=(0,epsilon,0,0)`, zero phases/contact, with `0<|epsilon|<=1/32`.
Both existing support rows meet the preceding acquisition theorem. This
source restriction is supplied and precedes the calculation; the result does
not cover the older amplitude-one source or arbitrary source shapes.

Put `r=x_1-x_0`, `s=x_2-x_3`, `b=x_1-x_2`. At the actual evolving state,

\[
 q=(-r,r+ab,s-ab,-s),\quad d=(1,1+a,1+a,1),\quad
 \mathcal B-\tfrac12\mathcal D
 ={ -a(r^2+s^2)+2ab(r-s)+2a^2b^2\over4(1+a)}. \tag{J22}
\]

Here `D_i=q_i^2/(2d_i)`, `mathcal B=D_1+D_2` and
`mathcal D=sum_i D_i`. V still denotes the fixed-reference Lyapunov metric,
not storage S. The previous theorem gives, over the entire future,

\[
 V(t)\le2\epsilon^2,\quad
 \int_0^\infty E\,dt\le4\epsilon^2,\quad
 0\le a(t)\le\epsilon^2/2,\quad
 0\le c(t)\le V(t)\le2\epsilon^2. \tag{J23}
\]

For the cost bound, `P>I`, `d_i>=1` and
`c<=|z_1-z_2|^2/2<=|z_1|^2+|z_2|^2<=V`. Also
`E=r^2+s^2+ab^2+sum_edges W(Delta theta)^2`.
Convergence implies `S_infinity=0`, so the exact storage balance yields
`integral D=S_0+integral c a_dot<=epsilon^2/2+epsilon^4`.
Every integral here is justified first on finite intervals and then by the
nonnegative bounds. No short-time expansion is extrapolated to infinite time.

The three numerator terms in (J22), with `1+a>=1`, have integrated absolute
bounds `epsilon^4/2`, `2|epsilon|^3`, and `epsilon^4`. For the cross term,

`integral a|b||r-s|/2 <= sqrt[(integral a^2b^2)(integral(r-s)^2)]/2`

is at most `sqrt[(2epsilon^4)(8epsilon^2)]/2=2|epsilon|^3`.
The weighted dissipation controls even a long slow tail; small a alone would
not have justified this integral estimate. Combining storage work with the
support law gives the exact identity

\[
 a_\infty-S_0/2
 =\int(\mathcal B-\mathcal D/2)\,dt
 +\int\mathcal B[(1+c/2)h(c)-1]\,dt. \tag{J24}
\]

The last bracket is `-c/[2(1+c)]` for h_1 and
`-[(3/2)c+c^2]/(1+c)^2` for h_2. Their magnitudes are at most `c/2`
and `3c/2`. Since `integral B<=integral D`, both laws therefore satisfy

\[
 \left|a_\infty-\epsilon^2/4\right|
 \le R(\epsilon):=2|\epsilon|^3+3\epsilon^4+3\epsilon^6,
 \qquad {\epsilon^2\over6}<a_\infty<{\epsilon^2\over3}. \tag{J25}
\]

The second envelope follows because
`R/epsilon^2<=68611/1048576<1/12` for the admitted amplitudes. This is
a controlled leading law `a_infinity/epsilon^2 -> 1/4`, with the full
infinite-time remainder accounted for. The two support laws need not select
identical finite-amplitude contacts or have the same higher-order terms;
their trajectories differ. The sign of their destination difference remains
unproved. This coefficient is specific to this geometry and allocation,
not a universal one-half partition or a new constitutive law.

The [exact seed-response reader](../../src/tnfr/physics/passive_contact.py)
intersects (J25) with the independent storage envelope, then bounds the
retained susceptibility, actual form gain and tangent decay rate. It admits
the amplitude before arithmetic, rejects values outside the proved domain,
and retains zero as the stationary no-contact control. It authenticates no
graph or preparation history and evaluates no trajectory.

**Broader preparation dependence.** For any zero-contact source on the same
unit P4 admitted by the preceding trapping condition and converging as above,
let `A=S_0` and `v=V_0` be its actual storage and
fixed-reference metric. The same proof uses `a<=A`, `c<=v`,
`integral E<=2v` to give

\[
 |a_\infty-A/2|\le v\sqrt{2A}+3Av+\tfrac32Av^2. \tag{J26}
\]

In detail the allocation imbalance is at most `v sqrt(2A)+(3/2)Av`,
and the law/work correction is at most `(3/2)v A(1+v)`. For a fixed
shape `x=x_*+epsilon u`, `theta=theta_*+epsilon phi`, its initial storage is

`A=(epsilon^2/2)[(u_1-u_0)^2+(u_2-u_3)^2`
` +(phi_1-phi_0)^2+(phi_2-phi_3)^2]+O(epsilon^4)`.

When its onset/capture conditions hold, `a_infinity=A/2+O(|epsilon|^3)`.
Both internal form and internal phase contribute to the leading response.
Relative block offsets enter the correction, not that initial internal
storage. General-shape constants must be derived from its actual A and v;
the seed-reader constants cannot be reused silently. Uniform relative claims
need an admitted shape family with nonzero internal resource bounded away
from zero. This result does not derive those constituent preparations.

**Recovery and response use the same retained coordinate.** Put
`chi=a_infinity/(1+a_infinity)`; the actual receiver form-rate gain is
`chi/2`. Reflection splits `K=D^-1 B` on P4 into the even block
`[[1,-1],[-1/(1+a),1/(1+a)]]` and odd block
`[[1,-1],[-1/(1+a),(1+2a)/(1+a)]]`. Thus

\[
 \operatorname{spec}K=\{0,\chi,(2+a)/(1+a),2\},\quad
 \lambda_{\rm slow}=\kappa_0\chi,\quad
 \kappa_0={1-\sqrt{1-4/\pi^2}\over4},\quad
 \lambda_{\rm slow}={\kappa_0\over4}\epsilon^2+O(|\epsilon|^3).
 \tag{J27}
\]

This is the smallest positive decay magnitude among the transverse **linear**
nodal modes of the full joint Jacobian. Relation/common-shift modes remain
neutral. Its reciprocal scales as `4/(kappa_0 epsilon^2)` in the structural
clock. It is not a uniform source-to-tolerance deadline or a nonlinear
recovery bound with a supplied prefactor. The rational bounds
`1/20<kappa_0<1/15` follow from `9<pi^2<10`,
`(11/15)^2<5/9` and `3/5<(4/5)^2`. They give exact conservative
reader intervals without evaluating an irrational eigenvalue.
Monotonicity gives `epsilon^2/(6+epsilon^2)<chi<epsilon^2/(3+epsilon^2)`.
An independently fixed source annulus can therefore have a positive response
floor; a family approaching zero amplitude cannot have one absolute floor.

<a id="passive-contact-phase-onset"></a>
### Internal phase can fund delayed contact; relative offsets alone cannot

Positive initial allocated form loss is sufficient, not necessary. On the
same two P2 backgrounds take `x=0`, `theta=(0,eta,0,0)`, `a=0` and
`0<|eta|<=1/64`. The rational source bound is
`U_0=12eta^2<=3/1024<1/256`, so trapping holds even though `q(0)=0`.
The disconnected P2 phase pressure gives
`x_dot_0=eta/(2pi)`, `x_dot_1=-eta/(2pi)`, and
`q_dot_1=-eta/pi`, `q_dot_2=0`. For each fixed admitted eta, smoothness gives

\[
 \mathcal B(t)={\eta^2\over2\pi^2}t^2+O(t^3),\qquad
 a(t)={h(1-\cos\eta)\eta^2\over6\pi^2}t^3+O(t^4)>0
 \quad\hbox{for sufficiently small }t>0. \tag{J28}
\]

Both h choices are positive. Once contact becomes positive, the same trapped
LaSalle/local-family argument supplies acquisition and recovery. Here
`S_0=1-cos eta` and (J26) gives `a_infinity=eta^2/4+O(|eta|^3)`.
The local onset jet is not itself extrapolated to that limit. No externally
prescribed pulse or new operator occurrence was added: the existing phase
row first drives form differences, whose loss funds the existing contact law.

In contrast, if both form and phase are constant within each isolated
background component, q and g vanish there and all candidate rates remain
zero. Different small block offsets can give nonzero hypothetical port cost
but no internal loss. Such states remain disconnected under these unchanged
laws. Phase activity, internal preparation and an intercomponent mismatch
therefore have different causal roles.

<a id="passive-contact-many-components"></a>
### The same proof extends to finitely many components with funded connecting contacts

Let a finite symmetric loop-free background have k connected components,
each with positive node strengths. Keep finitely many distinct candidate
pairs, all initially zero; positive held capacities/e,w/beta; and fixed
endpoint shares with `sum_e alpha_ie<=1`. Each candidate may use either
existing h, with that assignment supplied in the complete model. Assume the
same strict source trapping condition (J19), or (J20) at its stated unit
parameters. Isolated singleton nodes are outside this positive-background
normalization theorem.

Define `E_0={e:B_e(0)>0}`. Suppose its cross-component pairs connect the
graph whose vertices are the background components: equivalently they contain
a spanning set of contacts between those components. Every such contact
has positive initial rate. Finiteness supplies one common finite tau when
all contacts in a chosen spanning subset have positive weights, retained
thereafter. Nonduplicated allocation gives the same estimate (J18) and

\[
 \sum_e\dot a_e\le2e\nu_{\max}E_u,\qquad
 \sum_e a_e(t)\le S_0/\beta. \tag{J29}
\]

Trapping gives global regular continuation and a compact full state.
Connected retained support and `V_dot<=-E/2` put the omega set at common
form/common lifted phase. Every relation has a finite limit. At any such
equilibrium the full Jacobian has the stable nodal blocks (J15) and `m+2`
neutral directions for m retained candidates and two common nodal shifts.
The local-family metric proof extends with `D_a P_a[a_dot]`, giving convergence
to one member and local recovery with all relation coordinates retained.
If some nonspanning contact limits are zero, extend the smooth field locally
across those coordinates for the proof: the positive spanning subgraph keeps
d,H regular and B positive on the transverse space under sufficiently small
signed changes. Restrict the resulting estimate back to the invariant
nonnegative orthant. Those auxiliary negative coordinates are not admitted
physical states or executed inputs.

There is also a useful source criterion. Call a candidate enabled when at
least one endpoint share is positive. If the enabled component graph is
connected, an open dense subset of every nonempty admitted open source ball
funds all enabled candidates initially. Indeed, at a=0, `q=B_bg x`, and
`B_e(0)=0` exactly when every funded endpoint row `(B_bg x)_i` vanishes.
Each such row is a nonzero linear functional because its loop-free background
strength is positive. Failure therefore lies in a finite union of proper
linear subspaces. Scaling a generic form towards a common state preserves
nonzero gradients while making the source bound small. This is topological
genericity under supplied preparation assumptions, not a probability or a
theorem of prior constituent formation. A constrained formation image may
lie in an exceptional subspace and requires its own source analysis.

If the enabled component graph is disconnected, every candidate across a
separating cut has zero allocation identically and can never activate from
zero. Cross-cut response is then excluded. Failure of the initially funded
spanning test alone is inconclusive: (J28) shows that later funding is possible.
The internally relaxed disconnected control remains an exception even with
a connected enabled candidate graph.

This extends the theorem to arbitrary **finite** component sizes and cycle
geometries under its premises. Bounds need not be uniform with size, source,
or contact profile. It provides more possible retained response networks;
it does not derive a nonuniform nodal pattern, persistent oscillation,
fractal hierarchy, scale closure or a preferred geometry. The
[three-component control](../../tests/physics/test_constitutive_support_scope.py)
checks native initial loss, shared allocation and the spanning premise; it
does not execute a coupled weighted trajectory.

<a id="passive-contact-response-identification"></a>
### Response identifies relative support under declared calibration, not the whole state

At any admitted fixed instantaneous phase/contact state, a supplied form
displacement has exact incremental response

\[
 \Delta F_x=G\,\Delta x,\qquad G=-eND^{-1}B. \tag{J30}
\]

For loop-free symmetric support and known e and positive capacities,
the off-diagonal values `T_ij=G_ij/(e nu_i)=W_ij/d_i` form the transition
matrix, with `T_ii=0`. Positive edges are identified. Symmetry requires
`d_j/d_i=T_ij/T_ji` on each edge. On a connected component these ratios
determine all strengths and weights up to one positive common scale; cycle
consistency and row sums must be checked before reconstructing an arbitrary
supplied response matrix. One known positive background weight fixes that
scale. With known e, the full calibrated diagonal also identifies capacities
as `nu_i=-G_ii/e`. Even without separating e and nu, ratios
`T_ij=-G_ij/G_ii` recover the row normalization in this loop-free positive
domain. Directed weights, loops, missing calibration or partial probes require
their own admission; they cannot silently inherit the stated symmetric inverse.

At consensus, full G and known e,w,beta determine K and the nodal tangent
part of (J15), hence its transverse spectrum. One port gain alone generally
does not. On P4 with weights `(b,a,c)`, the receiver-2 gain depends only on
`a/(a+c)`, while the nontrivial normalized eigenvalues are
`1 +/- sqrt[bc/((a+b)(a+c))]`. Holding a,c fixed and changing b preserves
that gain but changes recovery. Conversely, even the full G does not reveal
actual phases, support kinetics or nonlinear future; it is an instantaneous
form-response observation, not a closed joint state.

At zero contact the separate component scales are particularly important.
For P2 background weights b,c, `x=(0,epsilon,0,0)`, zero phases/contact,
and unit capacities, the entire initial G is independent of b and c.
Nevertheless `B_local(0)=e b epsilon^2`. At the receiver,
`chi=a/(c+a)` has `chi_dot(0)=a_dot(0)/c`, so h_1 gives
`chi_dot(0)=e(b/c)epsilon^2/[beta+epsilon^2/2]`, and h_2 gives
`chi_dot(0)=e(b/c)beta epsilon^2/[beta+epsilon^2/2]^2`.
The same complete instantaneous form response can therefore precede different
emerging responses. Common scaling of the whole model gives the matched-model
covariance (J11), not an extra orbit at fixed background; discarding independent
component scales before contact does not preserve the full dynamics. The
[native initial-response control](../../tests/physics/test_constitutive_support_scope.py)
retains this difference between normalized response and loss funding.

The [bibliographic transfer](../BIBLIOGRAPHIC_METHODS.md#bibliographic-response-extension-reading)
connects the all-time estimates, component geometry and retained-response
conditions to their selected sources. The books motivate methods and missing
premises; these results are deductions for the explicitly supplied TNFR models.

## 8. Reuse and the remaining foundation

The [normalized-neighbor owner](../../src/tnfr/mathematics/_neighbor_differences.py),
[support derivative](../../src/tnfr/physics/support_transport.py) and
[phase geometry](../../src/tnfr/physics/phase_response.py) supply the existing
calculations. Their fixed-active-edge derivative deliberately excludes birth.
The [shared pressure controls](../../tests/core_physics/test_stable_neighbor_pressure.py)
check the zero-strength and positive-background limits on five execution paths.
The [relational executor](../../src/tnfr/dynamics/relational.py) remains
unit-support execution; none of the weighted alternatives above is installed.
The [passive contact ledger](../../src/tnfr/physics/passive_contact.py) adds
exact allocation and resource-bound consumers, not a joint weighted executor.
Its [controls](../../tests/physics/test_passive_contact.py) include shared-port
overspending, units/scaling, conditional exclusion, retained-state response,
the sufficient common-metric source ball and all-time seed-response bounds.
Those detached readers install no weighted nonlinear executor; a scalar
source-ball check alone does not establish contact onset or authenticate a
complete law. Seed-response bounds have their separate fixed-source premises.
Existing [attachment controls](../../tests/test_relational_attachment.py) and
[actual operator reset controls](../../tests/physics/test_coupling_attachment_budget.py)
exercise distinct hybrid cases without selecting their occurrence.

The foundational obligation is to specify which relation is being formed,
its zero state, candidate access, normalization and work accounting before
deriving its evolution. Current nodal dynamics already derives effective
relations on supplied fine support. Continuous creation of primitive relations
requires a justified completion at the boundary, while hybrid creation requires
a justified event mechanism. These alternatives remain revisable; neither
negative result proves that TNFR can never supply such a completion.
