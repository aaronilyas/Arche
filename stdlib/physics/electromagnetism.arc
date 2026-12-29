// Classical electromagnetism, Lorentz dynamics, and AC/RLC circuit primitives.
import core::traits;

// Electromagnetic charge and field state.
trait HasCharge {
    q: C;               // electric charge
    E_field: V/m;       // electric field magnitude
    B_field: T;         // magnetic flux density magnitude
}

// Lumped linear RLC circuit elements.
trait HasCircuit {
    R_ohm: Ohm;         // resistance
    L_ind: H;           // inductance
    C_cap: F;           // capacitance
    V_src: V;           // applied voltage
}

field Electrostatics : HasCharge {
    r_sep: m;           // charge separation distance
    V_pot: V;           // electric potential
    F_elec: N;          // Coulomb force magnitude
    v_part: m/s;        // particle drift speed

    regime: r_sep > 0;
    regime: F_elec >= 0;
    assume: v_part < 0.01 * c;  // quasi-static non-relativistic regime
}

field Magnetostatics : HasCharge + Conserves {
    area: m^2;          // surface loop area
    Phi_B: Wb;          // magnetic flux
    r_wire: m;          // radial distance from wire

    regime: B_field >= 0;
    regime: area > 0;
    regime: r_wire > 0;
}

field RlcCircuit : HasCircuit + Conserves {
    omega: Hz;          // angular driving frequency
    P_diss: W;          // Joule heating power
    U_stored: J;        // stored electromagnetic energy

    regime: R_ohm >= 0;
    regime: L_ind > 0;
    regime: C_cap > 0;
    regime: omega > 0;
    regime: P_diss >= 0;
    regime: U_stored >= 0;
}

// Coulomb electrostatic force magnitude between two point charges in vacuum.
fn coulomb_force(q1: C, q2: C, r_sep: m) -> N {
    q1 * q2 / (4 * pi * eps_0 * r_sep^2)
}

// Full 3D Lorentz force vector F = q * (E + v x B).
fn lorentz_force(q: C, E_vec: vec3<V/m>, v_vec: vec3<m/s>, B_vec: vec3<T>) -> vec3<N> {
    q * (E_vec + cross(v_vec, B_vec))
}

// Magnetic flux through a planar loop tilted by angle theta from the field normal.
fn magnetic_flux(B_field: T, area: m^2, theta: rad) -> Wb {
    B_field * area * cos(theta)
}

// Complex series RLC impedance Z = R + i * (omega * L - 1 / (omega * C)).
fn rlc_impedance(R_ohm: Ohm, omega: Hz, L_ind: H, C_cap: F) -> complex<Ohm> {
    complex(R_ohm, omega * L_ind - 1 / (omega * C_cap))
}

// Natural resonant frequency f_0 = 1 / (2 * pi * sqrt(L * C)) of an LC/RLC circuit.
fn rlc_resonance_freq(L_ind: H, C_cap: F) -> Hz {
    1 / (2 * pi * sqrt(L_ind * C_cap))
}

// Electrostatic energy stored in a capacitor U = 0.5 * C * V^2.
fn capacitor_energy(C_cap: F, voltage: V) -> J {
    0.5 * C_cap * voltage^2
}

// Magnetic energy stored in an inductor U = 0.5 * L * I^2.
fn inductor_energy(L_ind: H, current: A) -> J {
    0.5 * L_ind * current^2
}

// Vacuum electromagnetic wave speed c_em = 1 / sqrt(eps_0 * mu_0).
fn em_wave_speed() -> m/s {
    1 / sqrt(eps_0 * mu_0)
}

// Ohmic power dissipated in a resistor P = I^2 * R.
fn ohmic_power(current: A, R_ohm: Ohm) -> W {
    current^2 * R_ohm
}
