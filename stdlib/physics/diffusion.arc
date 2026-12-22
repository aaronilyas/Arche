// Fickian diffusion of a dilute species. Needs `core/traits.arc`.

field FickianDiffusion : HasDiffusion + Conserves + HasFreeEnergy {
    L: m;               // smallest length over which c varies
    k: 1/m;             // wavenumber of a Fourier mode c ~ exp(i*k*x - decay*t)
    decay: 1/s;         // decay rate of that mode
    sigma: W/m^3/K;     // entropy production per volume

    regime: L > 10 nm;  // continuum: far above molecular size and mean free path in liquids
    regime: D > 0;
    regime: T > 0;
    regime: c > 0;
    regime: decay >= 0; // stability: no mode grows
    regime: sigma >= 0; // second law
}

// Glucose at 5 mM in water at 25 °C, across a 100 µm layer.
system GlucoseInWater : FickianDiffusion {
    params:
        L = 100 µm,
        D = 6.7e-10 m^2/s,
        T = 298.15 K,
        c = 5 mol/m^3,                      // local value
        R = 8.314462618 J/mol/K,            // gas constant
        k: 1/m,                             // any wavenumber
        decay = D * k^2;
    eq: J = -D * grad(c);                   // Fick's first law
    eq: ddt(c) + div(J) = 0;                // conservation
    eq: ddt(c) = D * laplacian(c);          // Fick's second law, for uniform D
    eq: grad(mu) = R * T * grad(c) / c;     // ideal dilute solution
    eq: sigma = -J * grad(mu) / T;          // flux times thermodynamic force
}
