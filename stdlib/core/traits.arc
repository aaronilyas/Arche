// Capabilities shared by all domains. Use them with `import core::traits;`.

// Something is neither created nor destroyed. In diagrams, a node with this trait claims that its
// ports of each dimension declared here balance.
trait Conserves {
    J: mol/m^2/s;   // molar flux
    I: A;           // electric current
}

// A species spreads through a medium.
trait HasDiffusion {
    D: m^2/s;       // diffusivity
    c: mol/m^3;     // molar concentration
}

// Transport is driven by a free energy.
trait HasFreeEnergy {
    mu: J/mol;      // chemical potential, the molar free energy of the species
    T: K;           // absolute temperature
}

// Thermal state shared by thermodynamic and heat-transfer models.
trait HasTemperature {
    T: K;           // absolute temperature
}

// Inertial mass shared by mechanical systems.
trait HasMass {
    m: kg;          // inertial mass
}

// Characteristic macroscopic length scale.
trait HasContinuum {
    L: m;           // macroscopic length scale
}
