// Population dynamics, compartmental epidemiology, and population genetics.
// Use with `import biology::population;`.

// Single-species logistic population state.
trait HasPopulationGrowth {
    N_pop: 1;           // population size
    K_cap: 1;           // carrying capacity
    r_grow: s^-1;       // intrinsic growth rate
}

// Normalized SIR epidemic compartment fractions and transition rates.
trait HasEpidemicState {
    S_frac: 1;          // susceptible fraction
    I_frac: 1;          // infectious fraction
    R_frac: 1;          // recovered fraction
    beta_rate: s^-1;    // transmission rate
    gamma_rate: s^-1;   // recovery rate
}

// Diploid biallelic locus allele frequencies.
trait HasAlleleFrequencies {
    p_freq: 1;          // dominant allele frequency
    q_freq: 1;          // recessive allele frequency
}

field LogisticPopulation : HasPopulationGrowth {
    regime: N_pop >= 0;
    regime: K_cap > 0;
    regime: r_grow > 0;
    assume: N_pop <= K_cap;
}

field SIREpidemic : HasEpidemicState {
    R0: 1;              // basic reproduction number

    regime: S_frac >= 0;
    regime: I_frac >= 0;
    regime: R_frac >= 0;
    regime: beta_rate > 0;
    regime: gamma_rate > 0;
    regime: R0 > 0;
    assume: S_frac <= 1;
}

field HardyWeinbergPop : HasAlleleFrequencies {
    het_freq: 1;        // heterozygote frequency 2*p*q

    regime: p_freq >= 0;
    regime: p_freq <= 1;
    regime: q_freq >= 0;
    regime: q_freq <= 1;
    regime: het_freq >= 0;
}

// Instantaneous Verhulst logistic growth rate dN/dt = r * N * (1 - N / K).
fn logistic_growth_rate(r_grow: s^-1, N_pop: 1, K_cap: 1) -> s^-1 {
    r_grow * N_pop * (1 - N_pop / K_cap)
}

// Exponential doubling time t_d = ln(2) / r.
fn doubling_time(r_grow: s^-1) -> s {
    ln(2) / r_grow
}

// Basic reproduction number R0 = beta / gamma.
fn basic_reproduction_number(beta_rate: s^-1, gamma_rate: s^-1) -> 1 {
    beta_rate / gamma_rate
}

// Herd immunity threshold p_c = 1 - 1 / R0.
fn herd_immunity_threshold(R0: 1) -> 1 {
    1 - 1 / R0
}

// Hardy-Weinberg heterozygote frequency 2 * p * (1 - p).
fn hardy_weinberg_het(p_freq: 1) -> 1 {
    2 * p_freq * (1 - p_freq)
}

// Fourth-order Runge-Kutta integration of logistic growth dN/dt = r * N * (1 - N / K).
fn logistic_ode_step(N0: 1, r_grow: s^-1, K_cap: 1, dt: s, steps: int) -> 1 {
    ode_step(|t: s, n_val: 1| -> s^-1 { r_grow * n_val * (1 - n_val / K_cap) }, N0, 0 s, dt, steps)
}
