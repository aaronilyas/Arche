// Enzyme kinetics, membrane biophysics, pharmacokinetics, and metabolic scaling.
// Use with `import biology::kinetics;`.
import core::traits;

// Steady-state Michaelis-Menten enzyme kinetics state.
trait HasEnzymeKinetics {
    Vmax: mol/(m^3*s);  // maximum reaction velocity
    Km: mol/m^3;        // Michaelis half-saturation constant
    S_conc: mol/m^3;    // substrate concentration
    v_rxn: mol/(m^3*s); // catalytic reaction velocity
}

// Transmembrane Nernst equilibrium potential state.
trait HasMembranePotential {
    V_mem: V;           // equilibrium membrane potential
    c_in: mol/m^3;      // intracellular ion concentration
    c_out: mol/m^3;     // extracellular ion concentration
    z_ion: 1;           // ionic valence
}

// Whole-organism metabolic power and body mass.
trait HasMetabolicScaling {
    m_body: kg;         // organism body mass
    P_met: W;           // basal metabolic power
}

field MichaelisMentenField : HasEnzymeKinetics {
    regime: Vmax > 0;
    regime: Km > 0;
    regime: S_conc >= 0;
    regime: v_rxn >= 0;
    assume: S_conc < 1e4 mol/m^3;
}

field NernstMembrane : HasTemperature + HasMembranePotential {
    F_faraday: C/mol;   // Faraday constant

    regime: T > 0;
    regime: c_in > 0;
    regime: c_out > 0;
    regime: F_faraday > 0;
    assume: T < 350 K;
}

field AllometricOrganism : HasMetabolicScaling {
    k_kleiber: W/kg^(3/4); // Kleiber allometric coefficient

    regime: m_body > 0;
    regime: P_met > 0;
    regime: k_kleiber > 0;
    assume: m_body < 2e5 kg;
}

// Michaelis-Menten catalytic velocity v = Vmax * S / (Km + S).
fn michaelis_menten(Vmax: mol/(m^3*s), Km: mol/m^3, S_conc: mol/m^3) -> mol/(m^3*s) {
    Vmax * S_conc / (Km + S_conc)
}

// Competitive inhibition velocity v = Vmax * S / (Km * (1 + I / Ki) + S).
fn competitive_mm(
    Vmax: mol/(m^3*s),
    Km: mol/m^3,
    S_conc: mol/m^3,
    I_conc: mol/m^3,
    Ki: mol/m^3,
) -> mol/(m^3*s) {
    Vmax * S_conc / (Km * (1 + I_conc / Ki) + S_conc)
}

// Cooperative Hill velocity v = Vmax * (S / K_half)^n / (1 + (S / K_half)^n).
fn hill_velocity(
    Vmax: mol/(m^3*s),
    K_half: mol/m^3,
    S_conc: mol/m^3,
    n_hill: 1,
) -> mol/(m^3*s) {
    let ratio = (S_conc / K_half)^n_hill;
    Vmax * ratio / (1 + ratio)
}

// Equilibrium Nernst potential V = (R * T / (z * F)) * ln(c_out / c_in).
fn nernst_potential(T: K, z_ion: 1, c_out: mol/m^3, c_in: mol/m^3) -> V {
    let F_faraday = 96485.33212 C/mol;
    (R * T / (z_ion * F_faraday)) * ln(c_out / c_in)
}

// Kleiber allometric basal metabolic rate P = k_kleiber * m^(3/4).
fn kleiber_metabolism(k_kleiber: W/kg^(3/4), m_body: kg) -> W {
    k_kleiber * m_body^(3/4)
}

// One-compartment intravenous bolus pharmacokinetic decay.
fn pk_bolus_conc(conc0: mol/m^3, cl_rate: m^3/s, v_dist: m^3, t: s) -> mol/m^3 {
    conc0 * exp(-(cl_rate / v_dist) * t)
}
