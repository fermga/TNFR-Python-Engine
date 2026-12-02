# Independent hand derivation of the frozen acquired-response candidate

Reviewer: `/root/admission_foundation`. Scope: the single probe and observation
in the frozen protocol, through time derivative order two only. This derivation
was worked by hand without executing the evaluator, importing a scientific
package, reading `exact-jet.json`, changing the probe or scanning alternatives.
The exposed first-derivative expectation is not a reserved prediction.

Freeze association: `evaluation-freeze.json`, SHA256
`cf7331a95119161926b7c6aa210f5c672baafe74b85f80a2eec03b1dc521cedb`.
The protocol hash is
`cb95fbfae77772994043bf1d54f64fcefbe2909accb740f6cb5f685cf88bcd92`.

## 1. Actual graph and reference blocks

Retain the two labeled C5 cycles and bridges `(0,5)` and `(1,6)`. The four
ports `0,1,5,6` have degree three; the other nodes have degree two. All
conductances are one. Let `b=e_0` and let `ell=e_5^T-e_7^T`.

Write `gamma` for the common cosine on a ring edge, and `a=1+2*gamma` for
the real relative resultant at a port. At consensus `gamma=1,a=3`; at the
aligned twist `gamma=cos(2*pi/5),a=(1+sqrt(5))/2`. Every bridge has cosine
one at both reference geometries. Thus

```
H_port = pi*a,
H_nonport = 2*pi*gamma,
A = -D^-1*B/2,
C = -H^-1*K/2,
Q = H^-1*B/2.
```

Here `K` is the actual graph Laplacian with ring edge weights `gamma` and
bridge weights one. These are DA4/DA5 and the consensus specialization in
CS6. The identity `Dg=-H^-1*K` is used only at these critical geometries.

The probe column of the ordinary graph Laplacian is

```
B*b = 3*e_0-e_1-e_4-e_5.
```

Consequently `u=A*b` has only four nonzero entries:

```
u_0=-1/2,  u_1=1/6,  u_4=1/4,  u_5=1/6.
```

This immediately gives `ell*A*b=1/6` in both geometries. For the next
transport contribution, the actual neighbors of node 5 are `0,6,9`, while
those of node 7 are `6,8`. Therefore

```
(A*u)_5 = -u_5/2+(u_0+u_6+u_9)/6 = -1/6,
(A*u)_7 = -u_7/2+(u_6+u_8)/4 = 0,
ell*A*A*b = -1/6.
```

## 2. The phase-mediated second derivative

Put `v=Q*b`. Its nonzero entries are

```
v_0=3/(2*pi*a),
v_1=-1/(2*pi*a),
v_4=-1/(4*pi*gamma),
v_5=-1/(2*pi*a).
```

At node 5 the weighted Laplacian uses the port diagonal `a`, bridge
weight one and the two ring weights `gamma`. Thus

```
(K*v)_5 = a*v_5-v_0-gamma*v_6-gamma*v_9
        = -(a+3)/(2*pi*a).
```

At node 7, `v_7=v_6=v_8=0`, so `(K*v)_7=0`. It follows that

```
ell*C*Q*b = (a+3)/(4*pi^2*a^2),
ell*(A*A+C*Q)*b = -1/6+(a+3)/(4*pi^2*a^2).
```

For consensus this is

```
j2_consensus = -1/6+1/(6*pi^2).
```

For the twist, `a^2=a+1` and `(a+3)/a^2=4-sqrt(5)`, giving

```
j2_twist = -1/6+(4-sqrt(5))/(4*pi^2),
j2_twist-j2_consensus = (10-3*sqrt(5))/(12*pi^2) > 0.
```

The sign is exact: `sqrt(5)<3` implies `10-3*sqrt(5)>1`. No decimal
approximation, eigenvalue computation or fitted coefficient enters this
calculation.

## 3. Why these are exact finite-kick jets

At either reference orbit take a representative with uniform form,
critical phase and capacity one. Its unprobed flow is stationary. Immediately
after the probe, form is `c*1+epsilon*b`; phase and capacity are unchanged.
The capacity row is autonomous, and uniform capacity is invariant under
`nu_dot=-B*nu/2`. Hence `N=I` and `Ndot=0` throughout this reference
comparison, including after the form probe.

At intervention time the full nonlinear rows give exactly

```
xdot = epsilon*A*b,
thetadot = epsilon*Q*b,
nudot = 0.
```

Differentiating only the form row once gives

```
xddot = A*xdot + (Dg/2)*thetadot
       = epsilon*(A*A+C*Q)*b.
```

This is an identity for the initial time derivatives at a fixed finite
epsilon, not merely the derivative with respect to epsilon. The form row
is linear in form and depends on phase through `g`; its second time
derivative uses `Dg` at the unchanged critical phase. A derivative of
`H^-1` would occur in the second derivative of phase, which is not needed
for the second derivative of form here. This argument does not delete
metric derivatives or capacity crosscolumns at actual reached states.

The observation is unchanged at intervention time because the probe is at
node 0. Thus each reference response has `R(0)=0`, first derivative
`epsilon/6`, and second derivative `epsilon*j2_class` exactly. For the
twist-minus-consensus response `D(t)`,

```
D(0)=D'(0)=0,
D''(0)=epsilon*(10-3*sqrt(5))/(12*pi^2).
```

The exact storage endpoint identity also remains explicit. For a reached
state with `q=Bx`, the probe costs

```
Delta S = epsilon*q_0+3*epsilon^2/2.
```

At a uniform-form reference the first term vanishes; it must not be
discarded for an acquired state. This is the supplied structural storage
account, not physical energy or autonomous actuation.

## 4. Fixed finite-time reference separation

DA2 and CS6 supply open invariant full-state recovery neighborhoods for
both reference orbits on the mean-one capacity leaf. First fix a positive
epsilon small enough that both reference points and both probed reference
points lie in their respective recovery neighborhoods. Such a common
epsilon exists by openness. No numerical value is asserted.

For that fixed epsilon let

```
kappa_response=(10-3*sqrt(5))/(12*pi^2)>0.
```

Smoothness of the admitted native field implies continuity of `D''(t)`.
Choose a positive common duration bound `h0` on which
`D''(t)>epsilon*kappa_response/2`. Integrating twice, using the two zero
initial values, gives

```
D(h)>epsilon*kappa_response*h^2/4>0,  0<h<=h0.
```

Fix one such `h` and call the positive reference separation `m=D(h)`.
This step establishes an existential finite window, not a computed clock
duration or an error certificate for numerical integration.

## 5. Transfer to actual acquired full states

Use the response functional from the protocol,

```
R(s,epsilon,h)=O(Phi_h(P_epsilon(s)))-O(Phi_h(s)).
```

Both continuations start from the same actual state `s`, before its declared
probe. On the full regular neighborhoods this functional is continuous in
all state coordinates. Common form translation and common phase rotation
commute with the flow and the probe, and `O` removes common form translation.
The response can therefore be compared to either limiting orbit without
resetting or separately realigning either ring. Equivalent phase lifts only
serve to describe the already justified local quotient.

After fixing epsilon and h, choose a sufficiently small neighborhood `V_T`
of the twist orbit and `V_C` of the consensus orbit such that, for either
class `j`,

1. Both `s` and `P_epsilon(s)` lie in the corresponding full-state invariant
   recovery domain for every `s` in `V_j`.
2. `|R(s,epsilon,h)-R(s_j*,epsilon,h)|<m/4` there.
3. All capacity, form and phase residuals are retained; capacities remain
   strictly positive and on their mean-one leaf.

These neighborhoods exist by continuity and the strict interior admission
of the reference and probed reference states. For any reached pair from
`V_T` and `V_C`, the difference of their probe responses is greater than
`m/2`. Their unprobed relaxations have been subtracted separately, and the
combined influence of all remaining preparation residuals cannot erase the
reference contrast. This does not claim the response is constant on either
basin or that winding alone predicts it.

The DA reference converges to the twist orbit; the retained dynamic W
reference converges to consensus. The latter uses only the dynamic branch,
not the held comparison. Reference convergence gives a sufficiently late
finite common time T after both original capture times for which the two
reference states lie strictly within `V_T` and `V_C`. Choose eventual
neighborhood entrance before taking this maximum; merely taking the maximum
of two isolated visits would not suffice without that argument.

Each reference segment up to T is compact and regular. Finite-transit
continuous dependence of the same complete law supplies open neighborhoods
of the two original preparations whose time-T images lie in the respective
`V_j`. Intersect these pullbacks with their already admitted acquisition
families and the appropriate initial-absence domains. They are nonempty
open sets on the 29-dimensional mean-one leaf. A common T is obtained for
these newly restricted open sets, not asserted for every state in the
earlier, larger acquisition families.

The twist pullback contains an open nonempty nonuniform-capacity subset,
even though its central reference has uniform capacity. The consensus
witness already has nonuniform capacity, and its open source neighborhood
can retain that property. DA7's invertibility of finite-time heat evolution
then preserves genuinely nonzero capacity contrast at every finite time for
these selected initial states. No capacity reset or held-capacity substitute
has been introduced. After the probe, both organizations remain in their
own full-state recovery domains for all future time, with evolving capacity.

## 6. Scope of the positive result

The fixed candidate has a nonzero second-order reference contrast and an
existential extension to open families of actual acquired states with
identity retention. The mechanism in the reference calculation is the
different phase metric and stiffness entering the same law's phase-mediated
form response; the common transport contribution and first response agree.

There is no numerical amplitude, dwell time, observation horizon or usable
preparation radius supplied here. The acquisition sources and support are
still supplied, the probe remains an imposed intervention, and its work is
not zero. No autonomous occurrence, physical particle property, full-state
observability theorem or universal law selection follows. No trajectory,
other candidate or derivative order above two was evaluated by this reviewer.
