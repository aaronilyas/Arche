// Chemical kinetics, equilibria, and dilute solution thermodynamics.
// Use with `import chemistry::kinetics;`.
import core::traits;

// Arrhenius rate parameters for an elementary chemical reaction.
trait HasArrhenius {
    A_pre: s^-1;        // pre-exponential frequency factor
    Ea: J/mol;          // molar activation energy
    k_rate: s^-1;       // first-order rate constant
}

// Equilibrium constant, standard Gibbs free energy, and reaction quotient.
trait HasChemicalEquilibrium {
    K_eq: 1;            // dimensionless equilibrium constant
    dG0: J/mol;         // standard molar Gibbs free energy of reaction
    Q_rxn: 1;           // reaction quotient
}

// Bulk concentration and volume of a dilute liquid solution.
trait HasSolutionState {
    conc: mol/m^3;      // molar concentration
    vol: m^3;           // solution volume
}

field FirstOrderKinetics : HasTemperature + HasArrhenius {
    conc0: mol/m^3;     // initial reactant concentration
    conc: mol/m^3;      // current reactant concentration
    t_half: s;          // first-order half-life

    regime: T > 0;
    regime: A_pre > 0;
    regime: Ea > 0;
    regime: k_rate > 0;
    regime: conc0 > 0;
    regime: conc >= 0;
    regime: t_half > 0;
    assume: T < 5000 K;
}

field ChemicalEquilibrium : HasTemperature + HasChemicalEquilibrium {
    dG: J/mol;          // reaction Gibbs free energy

    regime: T > 0;
    regime: K_eq > 0;
    regime: Q_rxn > 0;
    assume: T < 3000 K;
}

field DiluteSolution : HasTemperature + HasSolutionState {
    Pi_osm: Pa;         // van 't Hoff osmotic pressure
    vant_hoff: 1;       // van 't Hoff dissociation factor

    regime: T > 0;
    regime: conc >= 0;
    regime: vol > 0;
    regime: vant_hoff > 0;
    regime: Pi_osm >= 0;
    assume: conc < 1000 mol/m^3;
}

// Arrhenius rate constant k = A * exp(-Ea / (R * T)).
fn arrhenius_rate(A_pre: s^-1, Ea: J/mol, T: K) -> s^-1 {
    A_pre * exp(-Ea / (R * T))
}

// First-order exponential decay c(t) = c0 * exp(-k * t).
fn first_order_decay(conc0: mol/m^3, k_rate: s^-1, t: s) -> mol/m^3 {
    conc0 * exp(-k_rate * t)
}

// First-order half-life t_1/2 = ln(2) / k.
fn first_order_half_life(k_rate: s^-1) -> s {
    ln(2) / k_rate
}

// Second-order integrated concentration c(t) = c0 / (1 + k2 * c0 * t).
fn second_order_decay(conc0: mol/m^3, k2: m^3/(mol*s), t: s) -> mol/m^3 {
    conc0 / (1 + k2 * conc0 * t)
}

// Reaction Gibbs free energy dG = dG0 + R * T * ln(Q).
fn gibbs_free_energy(dG0: J/mol, T: K, Q_rxn: 1) -> J/mol {
    dG0 + R * T * ln(Q_rxn)
}

// van 't Hoff osmotic pressure Pi = i * conc * R * T.
fn osmotic_pressure(vant_hoff: 1, conc: mol/m^3, T: K) -> Pa {
    vant_hoff * conc * R * T
}

// Beer-Lambert optical absorbance A = eps * path_len * conc.
fn beer_lambert(eps_mol: m^2/mol, path_len: m, conc: mol/m^3) -> 1 {
    eps_mol * path_len * conc
}
