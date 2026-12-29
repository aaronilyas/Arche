//! IUPAC standard atomic weights (g/mol converted to SI kg/mol) for all 118 elements.
//! Inputs: element symbol `&str` or formula `&BTreeMap<String, u32>`; outputs: `Option<f64>` molar mass in `kg/mol`.

use std::collections::BTreeMap;

/// Standard atomic weights in g/mol (IUPAC 2021; standard mass number for radioactive elements).
const ATOMIC_MASS_G_PER_MOL: &[(&str, f64)] = &[
    // Period 1
    ("H", 1.008), ("He", 4.002602),
    // Period 2
    ("Li", 6.94), ("Be", 9.0121831), ("B", 10.81), ("C", 12.011),
    ("N", 14.007), ("O", 15.999), ("F", 18.998403163), ("Ne", 20.1797),
    // Period 3
    ("Na", 22.98976928), ("Mg", 24.305), ("Al", 26.9815385), ("Si", 28.085),
    ("P", 30.973761998), ("S", 32.06), ("Cl", 35.45), ("Ar", 39.948),
    // Period 4
    ("K", 39.0983), ("Ca", 40.078), ("Sc", 44.955908), ("Ti", 47.867),
    ("V", 50.9415), ("Cr", 51.9961), ("Mn", 54.938044), ("Fe", 55.845),
    ("Co", 58.933194), ("Ni", 58.6934), ("Cu", 63.546), ("Zn", 65.38),
    ("Ga", 69.723), ("Ge", 72.630), ("As", 74.921595), ("Se", 78.971),
    ("Br", 79.904), ("Kr", 83.798),
    // Period 5
    ("Rb", 85.4678), ("Sr", 87.62), ("Y", 88.90584), ("Zr", 91.224),
    ("Nb", 92.90637), ("Mo", 95.95), ("Tc", 98.0), ("Ru", 101.07),
    ("Rh", 102.90550), ("Pd", 106.42), ("Ag", 107.8682), ("Cd", 112.414),
    ("In", 114.818), ("Sn", 118.710), ("Sb", 121.760), ("Te", 127.60),
    ("I", 126.90447), ("Xe", 131.293),
    // Period 6
    ("Cs", 132.90545196), ("Ba", 137.327),
    ("La", 138.90547), ("Ce", 140.116), ("Pr", 140.90766), ("Nd", 144.242),
    ("Pm", 145.0), ("Sm", 150.36), ("Eu", 151.964), ("Gd", 157.25),
    ("Tb", 158.92535), ("Dy", 162.500), ("Ho", 164.93033), ("Er", 167.259),
    ("Tm", 168.93422), ("Yb", 173.045), ("Lu", 174.9668),
    ("Hf", 178.49), ("Ta", 180.94788), ("W", 183.84), ("Re", 186.207),
    ("Os", 190.23), ("Ir", 192.217), ("Pt", 195.084), ("Au", 196.966569),
    ("Hg", 200.592), ("Tl", 204.38), ("Pb", 207.2), ("Bi", 208.98040),
    ("Po", 209.0), ("At", 210.0), ("Rn", 222.0),
    // Period 7
    ("Fr", 223.0), ("Ra", 226.0),
    ("Ac", 227.0), ("Th", 232.0377), ("Pa", 231.03588), ("U", 238.02891),
    ("Np", 237.0), ("Pu", 244.0), ("Am", 243.0), ("Cm", 247.0),
    ("Bk", 247.0), ("Cf", 251.0), ("Es", 252.0), ("Fm", 257.0),
    ("Md", 258.0), ("No", 259.0), ("Lr", 266.0),
    ("Rf", 267.0), ("Db", 268.0), ("Sg", 269.0), ("Bh", 270.0),
    ("Hs", 277.0), ("Mt", 278.0), ("Ds", 281.0), ("Rg", 282.0),
    ("Cn", 285.0), ("Nh", 286.0), ("Fl", 289.0), ("Mc", 290.0),
    ("Lv", 293.0), ("Ts", 294.0), ("Og", 294.0),
];

/// Returns the standard atomic mass of `symbol` in SI units (`kg/mol`).
pub fn atomic_mass_kg_per_mol(symbol: &str) -> Option<f64> {
    ATOMIC_MASS_G_PER_MOL
        .iter()
        .find(|row| row.0 == symbol)
        .map(|row| row.1 * 1e-3)
}

/// Computes the molar mass of a chemical formula in SI units (`kg/mol`).
pub fn formula_molar_mass(formula: &BTreeMap<String, u32>) -> Option<f64> {
    let mut total = 0.0;
    for (sym, &count) in formula {
        let mass = atomic_mass_kg_per_mol(sym)?;
        total += f64::from(count) * mass;
    }
    total.is_finite().then_some(total)
}
