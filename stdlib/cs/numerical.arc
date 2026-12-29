// Numerical analysis, queueing performance, and Shannon information-theory primitives.

// Binary Shannon entropy H(p) in bits for 0 < p < 1.
fn binary_entropy(p: 1) -> bit {
    -(p * log2(p) + (1 - p) * log2(1 - p)) * 1 bit
}

// Binary Kullback-Leibler divergence D_KL(p || q) in bits for 0 < p, q < 1.
fn binary_kl_divergence(p: 1, q: 1) -> bit {
    (p * log2(p / q) + (1 - p) * log2((1 - p) / (1 - q))) * 1 bit
}

// Shannon-Hartley AWGN channel capacity C = B * log2(1 + SNR) in bit/s.
fn shannon_hartley_capacity(bw: Hz, snr: 1) -> bit/s {
    bw * log2(1 + snr) * 1 bit
}

// Amdahl's law speedup for parallel fraction p_par across n_cores processors.
fn amdahls_speedup(p_par: 1, n_cores: 1) -> 1 {
    1 / ((1 - p_par) + p_par / n_cores)
}

// Little's law mean items in system L = lambda * W.
fn littles_wip(lam: Hz, w_time: s) -> 1 {
    lam * w_time
}

// M/M/1 steady-state mean response time W = 1 / (mu - lambda).
fn mm1_mean_response(lam: Hz, mu_srv: Hz) -> s {
    1 / (mu_srv - lam)
}

// Single trapezoidal quadrature panel over step h_step.
fn trapezoid_panel(f0: 1, f1: 1, h_step: 1) -> 1 {
    0.5 * (f0 + f1) * h_step
}
