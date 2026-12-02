## 7. An explicit local response-and-retention certificate

<a id="native-response-finite-budget"></a>

This is a conditional **postacquisition** certificate for (AR1)--(AR3), not
an executed source-to-response trajectory. Fix

\[
\epsilon=2^{-12},\qquad h=2^{-18},\qquad
\delta=\eta=2^{-64}. \tag{AR15}
\]

For each organization, choose its common form/phase origins and retain all
thirty coordinates with initial sup-distance less than `delta` from its
reference, on the positive mean-one capacity leaf. Each actual state has its
own unprobed control. Allow an independent absolute error at most `eta` in
each of the four final readings. The readout duration is the exact dyadic
structural time `h`; this certificate includes no clock uncertainty or
laboratory-time identification. These fixed conditions imply a recorded
twist-minus-consensus response contrast strictly greater than `2^-56`.
Both organizations retain their identity and recover after the probe.

The state allowance is about 64 binary fractional digits in local coordinates;
it is stringent but representable within a 128-bit local data budget. Common
origins must be handled exactly or with their effect included in the reading
budget. This is a finite mathematical prediction contract, not a demonstrated
preparation accuracy or a validated full-state integrator implementation.

### A regular full-state tube and derivative bounds

Put `r=1/64`. Consider the convex lifted sup-tube of radius `r` about either
reference, with `N_max=1+r`. Write `C_i+i S_i=sum_j exp(i(theta_j-theta_i))`.
At a twist nonport its real part is `(sqrt(5)-1)/2>3/5`, and at a port it is
`(sqrt(5)+1)/2>8/5`; consensus resultants are larger. Phase perturbations change
the real part by at most `2*d_i*r`. Thus throughout both tubes,

\[
C_i>\min(3/5-4r,8/5-6r)>1/2. \tag{AR16}
\]

Reuse the smooth positive-real representation in
[RB7](NATIVE_FOUNDATIONAL_ACCOUNT.md#native-selection-robustness):

\[
g_i=\pi^{-1}\operatorname{Im}\log(C_i+iS_i),\qquad
k_i=H_i^{-1}=\pi^{-1}\int_0^1\operatorname{Re}(C_i+i tS_i)^{-1}\,dt.
\tag{AR17}
\]

All derivative norms below are induced by the coordinate sup norm, with
independent unit directions for a bilinear derivative. For the resultant,
the first and second phase derivatives have magnitude at most `2*d_i<=6`
and `4*d_i<=12`. The real-linear map `z -> Re(z)+i*t*Im(z)` contracts complex
magnitude for `0<=t<=1`; its real part remains greater than `1/2`.
Differentiating the logarithm and inverse, using `pi>3`, gives

\[
\|Dg_i\|<4,\quad \|D^2g_i\|<56,\quad
0<k_i<2/3,\quad\|Dk_i\|<8,\quad\|D^2k_i\|<208. \tag{AR18}
\]

For example the second inverse bound is
`[2*6^2/(1/2)^3+12/(1/2)^2]/3=208`; the logarithm uses
`[12/(1/2)+6^2/(1/2)^2]/3=56`. These smooth formulas also cover `S_i=0`.
Because `g_i` vanishes at the reference, `|g_i|<4r`, while `|q_i|<=6r`
for `q=Bx`. The complete rows are
`F_x=nu*(-q/(2d)+g/2)`, `F_theta=nu*k*q/2`, `F_nu=-B*nu/2`.
Their Jacobian bounds are respectively

\[
J_x\le3N_{\max}+3r<4,\qquad
J_\theta\le2N_{\max}+24N_{\max}r+2r<4,\qquad J_\nu\le3.
\tag{AR19}
\]

The full second derivative bounds, including mixed capacity directions, are

\[
M_x\le28N_{\max}+6<64,\qquad
M_\theta\le624N_{\max}r+48N_{\max}+4+48r<64,
\qquad M_\nu=0. \tag{AR20}
\]

For `M_theta`, these four terms are respectively the phase/phase,
form/phase, form/capacity and phase/capacity contributions. The factor two
in each mixed term is retained. These are bounds on the actual full field,
not on a frozen-capacity tangent or a copied/reflected invariant slice.

### Finite readout, all residuals and four reading errors

Let `G=1/(1-4h)`. The positive exponential series gives `exp(4h)<=G<2`.
Up to any first exit from a tube, Gronwall bounds distance from its reference
by its initial distance times `G`. Since `(epsilon+delta)*G<r`, no exit
occurs before `h`. This applies to every probed and unprobed actual branch,
as well as the two reference probe branches. Capacity evolves throughout.

On either reference probe branch, `||F||_infinity<8*epsilon=1/512`.
For an autonomous complete field the third solution derivative is

\[
s'''=D^2F[F,F]+DF\,DF\,F.
\tag{AR21}
\]

Consequently each coordinate has third derivative magnitude less than
`64*(1/512)^2+16/512=129/4096<1/16`. Each receiver contrast has norm two.
The unprobed reference branches are stationary, so for the difference `D`
of the two reference responses, `|D'''|<1/4`. Equation (AR9), with
`sqrt(5)<9/4` and `pi<4`, gives `a>13/768>1/64`. Taylor's integral remainder
therefore yields

\[
D(h)>\epsilon h^2/128-h^3/24. \tag{AR22}
\]

For any actual initial state in its admitted target domain, compare both
of its flows with the corresponding reference flows. The same convex tube
and full Jacobian bound give a distance at most `G*delta` for each comparison.
There are four flows and each observation has norm two. Thus residual form,
phase and capacity together cost at most `8*G*delta`. Four independent
reading errors add at most `4*eta`. The recorded response contrast obeys

\[
\widehat R_{\rm tw}-\widehat R_{\rm con}
>\epsilon h^2/128-h^3/24-8G\delta-4\eta
>2^{-56}>0. \tag{AR23}
\]

No equality of initial transmitted drifts is assumed at the actual states.
Their capacity-dependent drift differences are covered by the full-flow
error bound. Nor are shared offsets or independently prepared residuals
silently cancelled. Error `eta` is required of each future computed/observed
reading; this scalar audit does not certify an evaluator of those readings.

### Recovery, work and the unclosed source-entry obligation

Use the exact two-bridge recovery guard
[RB6](NATIVE_FOUNDATIONAL_ACCOUNT.md#native-selection-robustness), not a
one-bridge coefficient or another Lyapunov solve. With its common-origin
projection `P_0`, initial `Z^2` is at most `20*delta^2`. After the probe,
`||P_0 e_0||_2^2=9/10` and `||P_0 e_0||_1=9/5`, so

\[
Z_{\rm after}^2<20\delta^2+4\epsilon\delta+\epsilon^2<1/16^2,
\qquad E_{\rm rel}\le3Z_{\rm after}^2<1/663552. \tag{AR24}
\]

The graph Hessian bound used by RB6 supplies the energy upper bound; no
capacity term is inserted into it. The mean-one heat row preserves the
strictly positive capacity hull. RB6 then retains identity and supplies
future recovery for both probed and unprobed states. The small readout tube
need only hold through `h`; the larger invariant recovery domain governs the
subsequent flow. Nonuniform capacity states are included without a reset.

The actual supplied work remains (AR4), now with the sup-coordinate bound

\[
|\Delta S-3\epsilon^2/2|\le6\epsilon\delta. \tag{AR25}
\]

All fixed rational inequalities passed one prospectively reviewed scalar
audit in `artifacts/native-response-feasibility-20261029/`, using the shared
exact-record/immutable-artifact owner. It checked 31 named rational values;
the largest stored integer was 127 bits. The allocation and execution
budgets passed. An independent hand analysis and proof review address the
derivative, bootstrap and recovery arguments beyond those arithmetic checks.
No numerical trajectory, parameter scan, historical producer or physical
response was evaluated, and no new runtime law was installed.

This unifies the existing native storage/recovery guard, the new regional
response discriminator and full-state perturbation transport under their
matching law. It quantifies a local target-domain implication. It does not
show when either actual DA/W source enters these small domains. The earlier
qualitative acquired-state theorem remains valid; its end-to-end time and
source tolerances remain unquantified. RB's enormous sufficient bounds are
neither useful source budgets nor necessary lower bounds. Further refinement
needs the programme's explicit priority decision, rather than an automatic
sequence of smaller radii or longer waits.
