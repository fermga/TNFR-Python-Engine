"""One detached exact scalar audit; no evolution or empirical evaluation."""
from fractions import Fraction as Q
from pathlib import Path
import tracemalloc
from tnfr.research.artifact_io import encode_exact_tree, write_json_once

OUT = Path(__file__).resolve().parent
tracemalloc.start()
v = {}
checks = {}


def keep(name, value):
    value = Q(value)
    if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > 256:
        raise ValueError("audited rational exceeds 256-bit budget")
    if len(v) >= 128:
        raise ValueError("named scalar budget exceeded")
    v[name] = value
    return value


def check(name, condition):
    checks[name] = bool(condition)
    if not condition:
        raise ValueError(name)


r = keep("outer_radius", Q(1, 64))
eps = keep("epsilon", Q(1, 2**12))
h = keep("duration", Q(1, 2**18))
delta = keep("state_radius", Q(1, 2**64))
eta = keep("reading_error", delta)
N = keep("capacity_upper", 1+r)
# Minimum nonport resultant: (sqrt(5)-1)/2 > 3/5.
c_nonport = keep("nonport_real_lower", Q(3, 5)-4*r)
c_port = keep("port_real_lower", Q(8, 5)-6*r)
check("real_resultants_above_half", min(c_nonport, c_port) > Q(1, 2))
# Complex logarithm/inverse bounds use d<=3, m=1/2, pi>3.
g1 = keep("phase_g_first_upper", 6/Q(1, 2)/3)
g2 = keep("phase_g_second_upper", (12/Q(1, 2)+36/Q(1, 2)**2)/3)
k0 = keep("inverse_metric_upper", Q(2, 3))
k1 = keep("inverse_metric_first_upper", Q(6, 1)/Q(1, 2)**2/3)
k2 = keep("inverse_metric_second_upper", (2*36/Q(1, 2)**3+12/Q(1, 2)**2)/3)
jx = keep("form_jacobian_upper", N+N*g1/2+3*r)
jt = keep("phase_jacobian_upper", 3*N*k0+3*N*k1*r+3*k0*r)
check("full_jacobian_below_four", max(jx, jt, Q(3)) < 4)
dxx = keep("form_second_upper", N*g2/2+2+g1)
dtt = keep("phase_second_upper", 3*N*k2*r+6*N*k1+6*k0+6*k1*r)
check("full_second_derivative_below_64", max(dxx, dtt) < 64)
# exp(4h)<=1/(1-4h)<2, by its positive power series.
flow_gain = keep("flow_gain_upper", 1/(1-4*h))
check("flow_gain_below_two", flow_gain < 2)
check("all_four_flows_in_tube", keep("actual_tube_distance_upper", (eps+delta)*flow_gain) < r)
fmax = keep("reference_field_upper", 8*eps)
third = keep("reference_scalar_third_upper", 64*fmax**2+16*fmax)
check("reference_scalar_third_below_sixteenth", third < Q(1, 16))
check("contrast_third_below_quarter", 4*third < Q(1, 4))
a_lower = keep("jet_contrast_lower", (10-3*Q(9, 4))/(12*16))
check("jet_contrast_above_one_64", a_lower > Q(1, 64))
leading = keep("leading_gap_lower", eps*h*h/128)
remainder = keep("reference_remainder_upper", h**3/24)
state_error = keep("four_flow_state_error_upper", 8*flow_gain*delta)
read_error = keep("four_reading_error_upper", 4*eta)
gap = keep("final_gap_lower", leading-remainder-state_error-read_error)
check("final_gap_above_threshold", gap > Q(1, 2**56))
# Both channels use orthogonal projections, which contract the 2-norm.
# Cross term |(P e0)^T x| <= ||P e0||_1 delta = (9/5) delta.
# Use 4 epsilon delta and epsilon^2 for simple strict upper bounds.
z2 = keep("postkick_Z_squared_safe_upper", 20*delta**2+4*eps*delta+eps**2)
check("joint_recovery_radius", z2 < Q(1, 16)**2)
check("joint_recovery_energy", keep("postkick_energy_upper", 3*z2) < Q(1, 663552))
keep("work_residual_upper", 6*eps*delta)
keep("reference_work", Q(3, 2)*eps**2)
current, peak = tracemalloc.get_traced_memory()
check("python_allocation_budget", peak <= 32*1024**2)
write_json_once(OUT / "exact-bounds.json", {
    "passed": True, "method": "full-state analytic tube plus native RB6 guard",
    "values": encode_exact_tree(v), "checks": checks,
    "named_values": len(v), "peak_traced_python_bytes": peak,
    "maximum_record_integer_bits": max(max(abs(q.numerator).bit_length(), q.denominator.bit_length()) for q in v.values()),
    "scope": "conditional local postacquisition certificate; no trajectory, source entry or physical identification",
})
print({"passed": True, "checks": len(checks), "named_values": len(v), "peak_traced_python_bytes": peak})
