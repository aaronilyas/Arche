//! Built-in mathematical and CODATA SI physical constants (shadowable by local variables, params, and field quantities).
//! Input: `&str` constant name; output: `Option<Constant>` with SI value and `Dimension`.

use crate::units::Dimension;

/// A built-in constant in SI base units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constant {
    pub name: &'static str,
    pub value: f64,
    pub dimension: Dimension,
}

const C_LIGHT: f64 = 299_792_458.0;
const H_PLANCK: f64 = 6.626_070_15e-34;
const K_BOLTZMANN: f64 = 1.380_649e-23;
const N_AVOGADRO: f64 = 6.022_140_76e23;
const MU_0: f64 = 1.256_637_062_12e-6;
const EPS_0: f64 = 1.0 / (MU_0 * C_LIGHT * C_LIGHT);

const CONSTANTS: &[Constant] = &[
    Constant {
        name: "pi",
        value: std::f64::consts::PI,
        dimension: Dimension::DIMENSIONLESS,
    },
    Constant {
        name: "e",
        value: std::f64::consts::E,
        dimension: Dimension::DIMENSIONLESS,
    },
    Constant {
        name: "c",
        value: C_LIGHT,
        dimension: Dimension::VELOCITY,
    },
    Constant {
        name: "G",
        value: 6.674_30e-11,
        dimension: Dimension::new([3, -1, -2, 0, 0, 0, 0]),
    },
    Constant {
        name: "h",
        value: H_PLANCK,
        dimension: Dimension::new([2, 1, -1, 0, 0, 0, 0]),
    },
    Constant {
        name: "hbar",
        value: H_PLANCK / (2.0 * std::f64::consts::PI),
        dimension: Dimension::new([2, 1, -1, 0, 0, 0, 0]),
    },
    Constant {
        name: "k_B",
        value: K_BOLTZMANN,
        dimension: Dimension::new([2, 1, -2, 0, -1, 0, 0]),
    },
    Constant {
        name: "N_A",
        value: N_AVOGADRO,
        dimension: Dimension::new([0, 0, 0, 0, 0, -1, 0]),
    },
    Constant {
        name: "R",
        value: K_BOLTZMANN * N_AVOGADRO,
        dimension: Dimension::new([2, 1, -2, 0, -1, -1, 0]),
    },
    Constant {
        name: "g_0",
        value: 9.806_65,
        dimension: Dimension::ACCELERATION,
    },
    Constant {
        name: "eps_0",
        value: EPS_0,
        dimension: Dimension::new([-3, -1, 4, 2, 0, 0, 0]),
    },
    Constant {
        name: "mu_0",
        value: MU_0,
        dimension: Dimension::new([1, 1, -2, -2, 0, 0, 0]),
    },
];

/// Looks up a built-in physical or mathematical constant by name.
pub fn lookup(name: &str) -> Option<Constant> {
    let idx = match name {
        "pi" => 0,
        "e" => 1,
        "c" => 2,
        "G" => 3,
        "h" => 4,
        "hbar" => 5,
        "k_B" => 6,
        "N_A" => 7,
        "R" => 8,
        "g_0" => 9,
        "eps_0" => 10,
        "mu_0" => 11,
        _ => return None,
    };
    Some(CONSTANTS[idx])
}
