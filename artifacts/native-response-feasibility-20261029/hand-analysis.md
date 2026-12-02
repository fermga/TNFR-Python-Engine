# Independent hand analysis of the fixed native response certificate

Author: `/root/admission_foundation`.

This analysis was begun only after the parent confirmed the prospective PASS
and the source freeze. It checks the single admitted candidate by hand. I have
not executed/imported the evaluator, inspected `exact-bounds.json`, run a
trajectory, or changed a maintained source. Before admission I read the proposed
protocol/evaluator solely for their assumptions and scope. My earlier advisory
work identified the reusable RB6/RB7 bounds and the separate source-entry gap;
it did not derive this candidate or its constants.

The frozen protocol has SHA256
`350e6eaa56eb78aaa5376b28534ac3d46a870b57bcdda5f887043d51e016d24d`;
the frozen scalar evaluator has SHA256
`5bdc54073b8f71e03d10f5f875b9705299ae46777f44fdd65b02691de395e105`.
The prospective independent review and the thirteen-source freeze were read.
The numerical constants below are manual rational simplifications, not outputs
of a second calculation script.

## 1. State, norm and regular tube

Use exactly AR1 with both bridges, mean-one positive capacity, kappa=1,
e=w=1/2 and beta=1. For each critical reference choose one fixed common form
origin c and phase origin alpha. They are not readjusted along a trajectory.
The outer real tube is

    |x_i-c| < r, |theta_i-theta_*,i-alpha| < r, |nu_i-1| < r,
    r=1/64, N=1+r=65/64.

Vector norms are coordinate sup norms. First derivative norms are induced
sup norms; second derivative norms are bilinear induced sup norms, so that
the two direction vectors can independently have every component of size one.
The bounds below are valid in all thirty coordinates and hence on the
mean-one leaf. No capacity direction is silently treated as a fixed parameter.

Write d_i for degree, B for the actual ordinary Laplacian, q=Bx,
Z_i=C_i+i S_i=sum_(j~i) exp(i(theta_j-theta_i)), and k_i=H_i^-1.
Degrees are two or three. At the twist, the nonport real resultant is
(sqrt(5)-1)/2>3/5 and the port resultant is (1+sqrt(5))/2>8/5;
the consensus margins are larger. Along a real phase displacement,
|Z_i-Z_i^*|<=2 d_i r. Thus

    C_nonport > 3/5-4r = 43/80 > 1/2,
    C_port > 8/5-6r = 241/160 > 1/2.

All tube states therefore lie in the native regular chart. The same conclusion
holds on every straight segment in the coordinate tube. For any real phase
directions u,v,

    |DZ_i[u]| <= 2 d_i ||u||_inf,
    |D2Z_i[u,v]| <= 4 d_i ||u||_inf ||v||_inf.

These follow by differentiating the edge exponentials; each phase difference
contributes at most twice the corresponding direction norm. The complex
notation here only represents real phase geometry; it introduces no complex
state realization.

## 2. Pressure and inverse-metric derivatives

On C>0, g=Im(Log Z)/pi on the native branch. With m=1/2, d<=3 and pi>3,

    ||Dg|| <= (2d)/(pi m) < 4,
    ||D2g|| <= (4d/m + 4d^2/m^2)/pi < 56.

The second line retains both D2Z/Z and -(DZ)(DZ)/Z^2. Since g vanishes
at either critical reference and the connecting phase segment lies in the
tube, |g|<4r.

For 0<=t<=1 put W_t=C+i t S. Then

    W_t=((1+t)/2) Z + ((1-t)/2) conjugate(Z),
    k=(1/pi) integral_0^1 Re(W_t^-1) dt.

The first identity gives |DW_t|<=2d and |D2W_t|<=4d in the same induced
norms, while |W_t|>=C>m. Differentiation under the integral is legitimate
on this uniformly nonsingular tube, including S=0. Therefore

    0<k<1/(pi m)<2/3,
    ||Dk|| <= 2d/(pi m^2) < 8,
    ||D2k|| <= (8d^2/m^3 + 4d/m^2)/pi < 208.

The last expression retains both terms in
D2(W^-1)=2 W^-3 DW DW-W^-2 D2W. No derivative of the refreshed metric is
discarded. Denote the conservative displayed bounds by
g1=4, g2=56, k0=2/3, k1=8, k2=208.

## 3. Full Jacobian and full bilinear Hessian

Set a_i=-q_i/(2d_i). Because B annihilates the common form,
|q_i|<=2d_i r, |a_i|<=r and ||D_x a_i||=1. The three field rows are

    F_xi=nu_i(a_i+g_i/2),
    F_thetai=nu_i k_i q_i/2,
    F_nu=-B nu/2.

For F_x, the form, phase and capacity derivatives respectively give
N, N g1/2 and |a+g/2|<=3r. Thus

    J_x <= N+N g1/2+3r = 99/32 < 4.

For F_theta, the corresponding contributions are d N k0,
d N k1 r and d k0 r. Hence

    J_theta <= 3N k0+3N k1 r+3k0 r = 1251/512 < 4.

The complete capacity Jacobian has row norm d_i<=3. Consequently the full
field satisfies ||DF||<4 throughout the tube.

For the form Hessian, the phase-phase contribution is N g2/2. There are
two capacity-form terms with total bound 2, and two capacity-phase terms
with total bound g1. Other block pairs vanish. Hence

    H_x <= N g2/2+2+g1 = 551/16 < 64.

For the phase Hessian the nonzero block pairs are:

* phase-phase: at most d N k2 r;
* phase-form and form-phase together: at most 2d N k1;
* capacity-form and form-capacity together: at most 2d k0;
* capacity-phase and phase-capacity together: at most 2d k1 r.

The two directions in each mixed pair are independent; both orders must be
counted. The sum is

    H_theta <= 3N k2 r+6N k1+6k0+6k1 r
            = 16231/256 < 64.

The capacity Hessian is zero. This establishes the proposed full bilinear
bound ||D2F||<64. In particular, the phase bound would be incorrect if its
capacity cross terms or the inverse-metric second derivative were omitted.

## 4. First-exit bootstrap and reference third derivative

Fix epsilon=2^-12, h=2^-18 and delta=2^-64. Each reference is an equilibrium
of the complete field, including the capacity row. As long as a trajectory
stays in its tube, the complete Jacobian bound and Gronwall imply distance
at time t from this fixed reference at most exp(4t) times its initial
distance. Put G=1/(1-4h). The positive exponential series gives

    exp(4h)<=G<2.

All actual unprobed and probed initial states have distance less than
epsilon+delta. Since delta<epsilon and
G(epsilon+delta)<4epsilon=2^-10<r, a first exit from the tube before h
is impossible. The same argument covers the two kicked reference flows.
Smoothness, positivity and the strict interior bound supply continuation
through h. The common form/phase means need not be conserved for this
argument; the tube includes their actual motion.

Along either kicked reference flow, ||F||<4G epsilon<8epsilon=:f.
For a complete autonomous trajectory,

    s'''=D2F[F,F]+DF(DF F),
    ||s'''|| < 64 f^2+16 f
             = 129/4096 < 1/16.

This identity includes the capacity row and its derivatives. On these exact
reference trajectories uniform capacity is invariant, but that fact is not
used to remove terms from the full-field bounds.

The receiver observation O=x5-x7 has norm 2. The two unprobed reference
flows are stationary. For D(t)=R_tw(s_tw^*,epsilon,t)-R_con(s_con^*,epsilon,t),
the two kicked flows therefore give

    |D'''(t)| < 4*(129/4096) = 129/1024 < 1/4,
    0<=t<=h.

The factor four consists of two reference flows and the observation norm
two. It does not assume that any actual unprobed acquired state is stationary.

## 5. Taylor margin and all four actual-flow errors

AR7--AR9 establish D(0)=D'(0)=0 and D''(0)=epsilon a, where
a=(10-3sqrt(5))/(12pi^2). Using sqrt(5)<9/4 and pi<4 gives

    a>13/768>1/64.

Taylor's integral remainder with the preceding uniform third derivative
bound therefore gives

    D(h)>epsilon h^2/128-h^3/24
        =(11/12)*2^-55.

This is a bound on the complete nonlinear finite-time flow. The reference
jet is not substituted at a state with residual form, phase or capacity.

Now take independent actual states in the two open delta balls. Within each
class its control starts at exactly the same actual state as its probed
branch before the kick. Compare each of the four actual flows to its own
reference flow. The initial distance is less than delta, including every
allowed capacity component; Gronwall gives a distance less than G delta at h.
The observation changes by less than 2G delta per flow, so the full
probe/control, twist/consensus contrast differs from D(h) by less than
8G delta. No shared-error cancellation is presumed.

With one scalar reading error of magnitude at most eta=delta for each of
the four final observations, the additional contrast error is at most 4delta.
Since G<2, the total of these two error budgets is less than 20delta. Thus
the final observed contrast Q obeys the manual sufficient bound

    Q>(11/12)*2^-55-20*2^-64
      =(337/192)*2^-56
      >2^-56.

This proves the frozen threshold without consulting the scalar audit.
The elapsed structural time is exactly h by premise. No uncertain laboratory
clock is included. Eta bounds each already formed scalar O, not each node
reading individually. Equal per-node absolute errors would require their
own sufficient allocation, such as eta/2 per node. The 128-bit data statement
is a prospective representation/error contract, not a demonstrated solver
accuracy or successful preparation.

## 6. All-forward recovery and work at the actual states

Let P project orthogonally onto the complement of the common vector and
define Z_RB^2=||P x||_2^2+||P(theta-theta_*)||_2^2. Each channel before
the kick is bounded by ten times delta squared. After the kick,

    Z_RB^2 < 20delta^2+4epsilon delta+epsilon^2.

Indeed ||P e0||_1=9/5, so the form cross term is at most
(18/5)epsilon delta<4epsilon delta; the quadratic term is
(9/10)epsilon^2<epsilon^2. These retain the actual residual form.
Because delta<epsilon/16, the displayed bound is less than 2epsilon^2.
It follows immediately that Z_RB<1/16. On the actual graph
lambda_max(B)<=6, and Taylor's potential bound about the critical reference
gives E_rel<=3 Z_RB^2. Therefore

    E_rel < 3*2^-23 < 1/663552,

where the last comparison is 3*663552=1990656<2^23. The unprobed initial
states satisfy the same guards with a smaller bound. Initial capacities
lie in (1-delta,1+delta), and the native heat row preserves that positive
hull and their mean-one leaf.

RB6 thus supplies all-forward regularity, retention and convergence to each
original phase organization for all four branches. Its native energy guard
does not require adding capacity variance to its threshold. The small
readout tube itself has only been proved for [0,h], not for all future time.

Finally the exact intervention work remains

    Delta S=epsilon(Bx)_0+(3/2)epsilon^2,
    |epsilon(Bx)_0|<=6epsilon delta,

because the degree-three row of B has absolute sum six and annihilates the
common form. Same amplitude is not equal supplied work at different actual
states. No capacity reset, phase alignment or autonomous occurrence has been
introduced.

## 7. Decision and limits

The proposed fixed mathematical bounds pass this independent hand review.
They yield a conditional local full-state response-and-retention certificate
with the exact fixed candidate parameters and a strictly positive readout
margin above the declared threshold. Computational resource compliance and
the scalar execution record are separate obligations for the sole evaluator;
this hand analysis does not assert their outcome.

The proof does not supply an admitted finite DA/W entry time or a useful
original-source preparation radius. Nor does it replace actual acquired
states by critical references: it specifies a domain that actual states
would have to enter, transports every residual through the complete flow,
and leaves that entry obligation open. Nonuniform capacity is permitted and
is not set to one; by AR14 it continues evolving at finite times when its
initial contrast is nonzero. No lower bound on that contrast, necessity of
transport for the response, physical identification, or expanded one-bridge
foundation approval is claimed.
