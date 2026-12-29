// Linear-elastic statics, axial bar mechanics, Euler column buckling, and cantilever beam bending.
import core::traits;

// Linear-elastic solid material properties.
trait HasElasticMaterial {
    E_mod: Pa;          // Young's modulus
    sigma_y: Pa;        // yield strength
}

field AxialBar : HasElasticMaterial + HasContinuum {
    F_ax: N;            // axial force
    A_sec: m^2;         // cross-sectional area
    sigma: Pa;          // normal axial stress
    eps_ax: 1;          // engineering axial strain

    regime: E_mod > 0 Pa;
    regime: sigma_y > 0 Pa;
    regime: A_sec > 0 m^2;
    regime: L > 0 m;
    assume: abs(sigma) < sigma_y;
}

field EulerColumn : HasElasticMaterial + HasContinuum {
    I_area: m^4;        // second moment of area
    P_load: N;          // compressive axial load
    P_cr: N;            // Euler critical buckling load

    regime: E_mod > 0 Pa;
    regime: I_area > 0 m^4;
    regime: L > 0 m;
    regime: P_load > 0 N;
    assume: P_load < P_cr;
}

// Normal axial stress sigma = F / A.
fn axial_stress(F_ax: N, A_sec: m^2) -> Pa {
    F_ax / A_sec
}

// Linear-elastic axial elongation delta = F * L / (A * E).
fn axial_elongation(F_ax: N, L_bar: m, A_sec: m^2, E_mod: Pa) -> m {
    F_ax * L_bar / (A_sec * E_mod)
}

// Rectangular cross-section second moment of area I = b * h^3 / 12.
fn rect_second_moment(b_w: m, h_d: m) -> m^4 {
    b_w * h_d^3 / 12
}

// Cantilever beam tip deflection under end load F: delta = F * L^3 / (3 * E * I).
fn cantilever_tip_deflection(F_tip: N, L_beam: m, E_mod: Pa, I_area: m^4) -> m {
    F_tip * L_beam^3 / (3 * E_mod * I_area)
}

// Pinned-pinned Euler critical buckling load P_cr = pi^2 * E * I / L^2.
fn euler_buckling_load(E_mod: Pa, I_area: m^4, L_col: m) -> N {
    pi^2 * E_mod * I_area / L_col^2
}
