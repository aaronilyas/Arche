// Ideal-gas thermodynamics and Newtonian thermal relaxation with second-law entropy production.
import core::traits;

// Pressure-volume state of a compressible gas.
trait HasGasState {
    P: Pa;              // absolute pressure
    V: m^3;             // volume
    n_mol: mol;         // amount of substance
}

field ThermalRelaxation : HasTemperature + HasGasState {
    T_env: K;           // ambient reservoir temperature
    alpha: 1/s;         // thermal relaxation rate
    C_th: J/K;          // heat capacity at constant volume
    R_gas: J/(mol*K);   // molar gas constant
    sigma: W/K;         // total entropy production rate (system + reservoir)

    regime: T > 0;
    regime: T_env > 0;
    regime: P > 0;
    regime: V > 0;
    regime: n_mol > 0;
    regime: alpha > 0;
    regime: C_th > 0;
    regime: sigma >= 0;         // second law of thermodynamics
    assume: P < 1e7 Pa;         // ideal-gas low-pressure idealization
}

// One mole of an ideal gas relaxing toward room temperature in a rigid 0.05 m^3 vessel.
system NewtonCooling : ThermalRelaxation {
    params:
        T = 360 K,
        T_env = 300 K,
        alpha = 0.05 s^-1,
        C_th = 20.786 J/K,
        n_mol = 1 mol,
        V = 0.05 m^3,
        R_gas = 8.314462618 J/(mol*K),
        P = n_mol * R_gas * T / V;
    eq: ddt(T) = -alpha * (T - T_env);
    eq: P * V = n_mol * R_gas * T;
    eq: sigma = C_th * alpha * (T - T_env)^2 / (T * T_env);
}

// Ideal-gas pressure from amount of substance, temperature, and volume.
fn ideal_gas_pressure(n_mol: mol, T: K, V: m^3) -> Pa {
    let R_gas = 8.314462618 J/(mol*K);
    n_mol * R_gas * T / V
}

// Explicit Euler integration of Newton's law of cooling dT/dt = -alpha * (T - T_env).
fn cooling_step(T0: K, T_env: K, alpha: 1/s, dt: s, steps: 1) -> K {
    let mut temp = T0;
    for i in 0..steps {
        temp = temp - alpha * (temp - T_env) * dt;
    }
    temp
}
