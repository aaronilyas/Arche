// Incompressible laminar viscous pipe flow (Hagen-Poiseuille) with Reynolds and Mach idealizations.
import core::traits;

// Material properties of a Newtonian fluid.
trait HasNewtonianFluid {
    rho: kg/m^3;        // mass density
    mu_visc: Pa*s;      // dynamic viscosity
    c_sound: m/s;       // speed of sound in the fluid
}

field ViscousPipeFlow : HasContinuum + HasNewtonianFluid {
    D_pipe: m;          // inner pipe diameter
    v_mean: m/s;        // cross-sectional mean velocity
    Re: 1;              // Reynolds number
    Ma: 1;              // Mach number
    delta_P: Pa;        // Hagen-Poiseuille pressure drop over length L

    regime: rho > 0;
    regime: mu_visc > 0;
    regime: D_pipe > 0;
    regime: L > 0;
    regime: c_sound > 0;
    regime: v_mean >= 0;
    assume: Re < 2300;  // laminar pipe-flow idealization
    assume: Ma < 0.3;   // incompressible-flow idealization
}

// Room-temperature water flowing slowly through a 4 mm diameter, 1 m long smooth pipe.
system LaminarPipeFlow : ViscousPipeFlow {
    params:
        rho = 998 kg/m^3,
        mu_visc = 1.0e-3 Pa*s,
        c_sound = 1480 m/s,
        D_pipe = 4 mm,
        L = 1 m,
        v_mean = 0.25 m/s,
        Re = rho * v_mean * D_pipe / mu_visc,
        Ma = v_mean / c_sound,
        delta_P = 32 * mu_visc * L * v_mean / D_pipe^2;
    eq: Re * mu_visc = rho * v_mean * D_pipe;
    eq: Ma * c_sound = v_mean;
    eq: delta_P * D_pipe^2 = 32 * mu_visc * L * v_mean;
}

// Dimensionless Reynolds number Re = rho * v * D / mu.
fn reynolds_number(rho: kg/m^3, v: m/s, D_pipe: m, mu_visc: Pa*s) -> 1 {
    rho * v * D_pipe / mu_visc
}

// Checks whether a pipe flow lies inside the laminar regime (Re < 2300).
fn is_laminar(Re: 1) -> bool {
    Re < 2300
}

// Hagen-Poiseuille pressure drop along a circular pipe.
fn poiseuille_drop(mu_visc: Pa*s, L: m, v: m/s, D_pipe: m) -> Pa {
    32 * mu_visc * L * v / D_pipe^2
}

// Contract-guarded Hagen-Poiseuille drag force on the inner pipe wall in ViscousPipeFlow.
fn pipe_wall_drag(rho: kg/m^3, mu_visc: Pa*s, L: m, v_mean: m/s, D_pipe: m, Re: 1) -> N
    in ViscousPipeFlow
    requires: Re * mu_visc == rho * v_mean * D_pipe;
{
    let dp = 32 * mu_visc * L * v_mean / D_pipe^2;
    let area = 0.25 * pi * D_pipe^2;
    dp * area
}
