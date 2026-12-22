// Capabilities shared by all domains. Combine with other files by `arche.load`.

// Something is neither created nor destroyed. In diagrams, a node with this trait claims that its
// ports of each dimension declared here balance.
trait Conserves {
    J: mol/m^2/s;   // molar flux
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
