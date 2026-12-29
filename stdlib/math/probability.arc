// Reusable probability, statistics, and information-theory utilities. Use with `import math::probability;`.

// First two moments of a real-valued random variable.
trait HasMoments {
    mu_val: 1;      // expectation
    var_val: 1;     // variance
}

// Valid Gaussian distribution parameter regime.
field GaussianModel : HasMoments {
    sigma_val: 1;   // standard deviation

    regime: sigma_val > 0;
    regime: var_val > 0;
}

// Valid Bernoulli trial parameter regime.
field BernoulliModel : HasMoments {
    p_prob: 1;      // success probability

    regime: p_prob > 0;
    regime: p_prob < 1;
    regime: var_val > 0;
}

// Standardized z-score (x - mu_val) / sigma_val.
fn z_score(x: 1, mu_val: 1, sigma_val: 1) -> 1 {
    (x - mu_val) / sigma_val
}

// Normal probability density function evaluated at x.
fn normal_pdf(x: 1, mu_val: 1, sigma_val: 1) -> 1 {
    let z = (x - mu_val) / sigma_val;
    exp(-0.5 * z^2) / (sigma_val * sqrt(2 * pi))
}

// Variance p * (1 - p) of a Bernoulli(p) random variable.
fn bernoulli_variance(p_prob: 1) -> 1 {
    p_prob * (1 - p_prob)
}

// Bayes posterior P(H | E) given prior, sensitivity P(E | H), and false-positive rate P(E | ~H).
fn bayes_posterior(prior: 1, sens: 1, fpr: 1) -> 1 {
    let num = sens * prior;
    num / (num + fpr * (1 - prior))
}

// Binary Shannon entropy in nats: -p*ln(p) - (1-p)*ln(1-p).
fn binary_entropy_nats(p_prob: 1) -> 1 {
    -(p_prob * ln(p_prob) + (1 - p_prob) * ln(1 - p_prob))
}

// Sample arithmetic mean of a non-empty list of integers.
fn list_mean_int(xs: List<int>) -> 1 {
    float(sum(xs)) / float(len(xs))
}

// Exact rational power base^exp_n for non-negative integer exponent exp_n.
fn rat_pow_int(base: rat, exp_n: int) -> rat {
    let mut acc: rat = rat(1, 1);
    let mut k: int = 0;
    while k < exp_n {
        acc = acc * base;
        k += 1;
    }
    acc
}

// Variance of a two-point distribution supported on x1 (prob p0) and x2 (prob 1 - p0).
derive two_point_variance(x1: 1, x2: 1, p0: 1) -> 1
    ensures: result == p0 * (1 - p0) * (x1 - x2)^2
{
    step m  = p0 * x1 + (1 - p0) * x2                       by: definition;
    step v  = p0 * (x1 - m)^2 + (1 - p0) * (x2 - m)^2       by: algebra;
    step    = p0 * (1 - p0) * (x1 - x2)^2                   by: algebra;
    conclude v
}
