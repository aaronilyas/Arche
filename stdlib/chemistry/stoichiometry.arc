// Reusable chemical species and kinetic traits. Use with `import chemistry::stoichiometry;`.

// Molar concentration of a chemical species.
trait HasConcentration {
    c: mol/m^3;         // molar concentration
}

// First-order forward and reverse reaction rate constants.
trait HasRateConstants {
    kf: s^-1;           // forward rate constant
    kr: s^-1;           // reverse rate constant
}

// Molar mass of a chemical species.
trait HasMolarMass {
    M: kg/mol;          // molar mass
}

molecule Water {
    formula: H2O;
    charge: 0;
    atom O1: O, H1: H, H2: H;
    bond O1 - H1 : 1, O1 - H2 : 1;
}

molecule CarbonDioxide {
    formula: CO2;
    charge: 0;
    atom C1: C, O1: O, O2: O;
    bond C1 - O1 : 2, C1 - O2 : 2;
}

molecule Dioxygen {
    formula: O2;
    charge: 0;
    atom O1: O, O2: O;
    bond O1 - O2 : 2;
}

molecule Dihydrogen {
    formula: H2;
    charge: 0;
    atom H1: H, H2: H;
    bond H1 - H2 : 1;
}

molecule Methane {
    formula: CH4;
    charge: 0;
    atom C1: C, H1: H, H2: H, H3: H, H4: H;
    bond C1 - H1 : 1, C1 - H2 : 1, C1 - H3 : 1, C1 - H4 : 1;
}

molecule Proton {
    formula: H;
    charge: +1;
}

molecule Hydroxide {
    formula: OH;
    charge: -1;
    atom O1: O [charge = -1], H1: H;
    bond O1 - H1 : 1;
}

molecule Ammonia {
    formula: NH3;
    charge: 0;
    atom N1: N, H1: H, H2: H, H3: H;
    bond N1 - H1 : 1, N1 - H2 : 1, N1 - H3 : 1;
}
