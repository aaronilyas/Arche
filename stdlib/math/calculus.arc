// Reusable calculus, numerical quadrature, root-finding, and ODE utilities. Use with `import math::calculus;`.

// First-order scalar growth or decay rate state.
trait HasGrowthRate {
    rate: 1/s;      // characteristic rate constant
    y_val: 1;       // dimensionless state value
}

// Second-order harmonic oscillation state.
trait HasOscillation {
    omega: 1/s;     // angular frequency
    amp: 1;         // oscillation amplitude
    pos: 1;         // instantaneous value
}

// Positive first-order exponential decay regime.
field ExponentialDecay : HasGrowthRate {
    regime: rate > 0;
    regime: y_val >= 0;
}

// Bounded logistic growth regime with carrying capacity cap.
field LogisticField : HasGrowthRate {
    cap: 1;         // carrying capacity

    regime: rate > 0;
    regime: cap > 0;
    regime: y_val > 0;
    regime: y_val < cap;
}

// Definite integral of a0*x^2 + b0*x + c0 on [lo, hi] via composite quadrature.
fn quad_integral(a0: 1, b0: 1, c0: 1, lo: 1, hi: 1, panels: int) -> 1 {
    integrate(|x: 1| -> 1 { a0 * x^2 + b0 * x + c0 }, lo, hi, panels)
}

// Positive real root of x^3 + p0*x - target = 0 on [lo, hi].
fn depressed_cubic_root(p0: 1, target: 1, lo: 1, hi: 1) -> 1 {
    solve_root(|x: 1| x^3 + p0 * x - target, lo, hi, 1e-10)
}

// RK4 time-stepping of dy/dt = -rate * y from y0 over steps of size dt.
fn exp_decay_step(y0: 1, rate: 1/s, dt: s, steps: int) -> 1 {
    ode_step(|t: s, y: 1| -> 1/s { -rate * y }, y0, 0 s, dt, steps)
}

// Second-order central difference derivative approximation of a0*x^2 + b0*x at x.
fn central_diff_quad(a0: 1, b0: 1, x: 1, dx: 1) -> 1 {
    let f_hi = a0 * (x + dx)^2 + b0 * (x + dx);
    let f_lo = a0 * (x - dx)^2 + b0 * (x - dx);
    (f_hi - f_lo) / (2 * dx)
}

// Exact antiderivative increment of a0*x^2 + b0*x on [lo, hi].
derive quad_antideriv_diff(a0: 1, b0: 1, lo: 1, hi: 1) -> 1
    ensures: result == (a0 / 3) * (hi^3 - lo^3) + (b0 / 2) * (hi^2 - lo^2)
{
    step f_hi = (a0 / 3) * hi^3 + (b0 / 2) * hi^2             by: definition;
    step f_lo = (a0 / 3) * lo^3 + (b0 / 2) * lo^2             by: definition;
    step diff = f_hi - f_lo                                   by: algebra;
    step      = (a0 / 3) * (hi^3 - lo^3) + (b0 / 2) * (hi^2 - lo^2) by: algebra;
    conclude diff
}
