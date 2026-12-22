// Linear RC circuits with Kirchhoff current conservation and passive power dissipation.
import core::traits;

// Passive linear resistor-capacitor parameters.
trait HasLinearRC {
    R: Ohm;             // resistance
    C: F;               // capacitance
    V_cap: V;           // capacitor voltage
}

field LinearRCCircuit : HasLinearRC + Conserves {
    tau: s;             // RC time constant R * C
    P_diss: W;          // instantaneous power dissipated in R

    regime: R > 0;
    regime: C > 0;
    regime: tau > 0;
    regime: P_diss >= 0;
    assume: abs(V_cap) < 100 V;     // linear voltage rating idealization
}

// A 10 uF capacitor discharging from 5 V through a 1 kOhm resistor (tau = 10 ms).
system RCDischarge : LinearRCCircuit {
    params:
        R = 1 kOhm,
        C = 10 uF,
        V_cap = 5 V,
        tau = R * C;
    eq: ddt(V_cap) = -V_cap / (R * C);
    eq: I = V_cap / R;
    eq: P_diss = V_cap^2 / R;
}

// Current-conserving branch junction splitting supply current across two parallel loads (KCL).
diagram RCBranch {
    node supply (out i: Current, out v: Voltage);
    node junction : Conserves (in i: Current, in v: Voltage, out a: Current, out b: Current);
    node r_load (in i: Current);
    node c_load (in i: Current);
    wire supply.i -> junction.i;
    wire supply.v -> junction.v;
    wire junction.a -> r_load.i;
    wire junction.b -> c_load.i;
}

// Explicit Euler integration of RC capacitor discharge dV/dt = -V / (R * C).
fn rc_step(V0: V, R: Ohm, C: F, dt: s, steps: 1) -> V {
    let mut v = V0;
    let tau = R * C;
    for i in 0..steps {
        v = v - (v / tau) * dt;
    }
    v
}
