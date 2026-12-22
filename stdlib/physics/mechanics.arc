// Newtonian mechanics and damped harmonic oscillation with non-relativistic idealization.
import core::traits;

// Restoring and dissipative forces on a 1D mechanical oscillator.
trait HasOscillator {
    x: m;               // displacement from equilibrium
    v: m/s;             // velocity
    k_spring: N/m;      // linear spring stiffness
    c_damp: N*s/m;      // viscous damping coefficient
}

field DampedMechanics : HasMass + HasOscillator {
    speed: m/s;         // instantaneous speed |v|
    c_light: m/s;       // speed of light in vacuum
    E_mech: J;          // total mechanical energy

    regime: m > 0;
    regime: k_spring > 0;
    regime: c_damp >= 0;
    regime: c_light > 0;
    regime: E_mech >= 0;
    assume: speed < 0.01 * c_light;     // non-relativistic regime
}

// Underdamped 2 kg mass on an 18 N/m spring (omega_0 = 3 rad/s).
system DampedOscillator : DampedMechanics {
    params:
        m = 2 kg,
        k_spring = 18 N/m,
        c_damp = 0.4 N*s/m,
        c_light = 299792458 m/s,
        x = 0.2 m,
        v = 0 m/s,
        speed = abs(v),
        E_mech = 0.5 * m * v^2 + 0.5 * k_spring * x^2;
    eq: ddt(x) = v;
    eq: ddt(v) = -(k_spring * x + c_damp * v) / m;
}

// Kinetic energy of a particle with 3D velocity vector.
fn kinetic_energy(m: kg, v: vec3<m/s>) -> J {
    let speed = norm(v);
    0.5 * m * speed^2
}

// Linear momentum vector p = m * v.
fn momentum(m: kg, v: vec3<m/s>) -> vec3<kg*m/s> {
    m * v
}

// Symplectic Euler integrator for a 1D damped harmonic oscillator.
fn step_oscillator(
    x0: m,
    v0: m/s,
    m: kg,
    k_spring: N/m,
    c_damp: N*s/m,
    dt: s,
    steps: 1,
) -> m {
    let mut x = x0;
    let mut v = v0;
    for i in 0..steps {
        let a = -(k_spring * x + c_damp * v) / m;
        v = v + a * dt;
        x = x + v * dt;
    }
    x
}
