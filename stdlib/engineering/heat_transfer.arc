// Steady Fourier heat conduction, Newton convective cooling, lumped Biot regime, and damping ratios.
import core::traits;

// Isotropic thermal conduction properties.
trait HasThermalConduction {
    k_th: W/(m*K);      // thermal conductivity
    A_th: m^2;          // heat-transfer cross-sectional area
}

field PlaneWallConduction : HasThermalConduction + HasContinuum + HasTemperature {
    T_hot: K;           // hot-face temperature
    T_cold: K;          // cold-face temperature
    q_dot: W;           // steady heat-transfer rate
    R_th: K/W;          // conductive thermal resistance

    regime: k_th > 0 W/(m*K);
    regime: A_th > 0 m^2;
    regime: L > 0 m;
    regime: T_hot > T_cold;
    assume: T_cold > 0 K;
}

field ConvectiveSurface : HasTemperature {
    h_conv: W/(m^2*K);  // convective heat-transfer coefficient
    A_surf: m^2;        // wetted surface area
    T_inf: K;           // ambient fluid temperature
    q_conv: W;          // convective heat rate
    Bi: 1;              // Biot number

    regime: h_conv > 0 W/(m^2*K);
    regime: A_surf > 0 m^2;
    regime: T > 0 K;
    regime: T_inf > 0 K;
    assume: Bi < 0.1;
}

// Conductive thermal resistance R_th = L / (k * A).
fn conductive_resistance(L_wall: m, k_th: W/(m*K), A_th: m^2) -> K/W {
    L_wall / (k_th * A_th)
}

// Steady 1D Fourier conduction heat rate q = k * A * (T_hot - T_cold) / L.
fn fourier_heat_rate(k_th: W/(m*K), A_th: m^2, T_hot: K, T_cold: K, L_wall: m) -> W {
    k_th * A_th * (T_hot - T_cold) / L_wall
}

// Newton convective cooling rate q = h * A * (T_surf - T_inf).
fn newton_cooling_rate(h_conv: W/(m^2*K), A_surf: m^2, T_surf: K, T_inf: K) -> W {
    h_conv * A_surf * (T_surf - T_inf)
}

// Dimensionless Biot number Bi = h * L_char / k.
fn biot_number(h_conv: W/(m^2*K), L_char: m, k_th: W/(m*K)) -> 1 {
    h_conv * L_char / k_th
}

// Damping ratio zeta = c_damp / (2 * sqrt(k_spr * m_val)) for a second-order plant.
fn damping_ratio(c_damp: N*s/m, m_val: kg, k_spr: N/m) -> 1 {
    c_damp / (2 * sqrt(k_spr * m_val))
}
