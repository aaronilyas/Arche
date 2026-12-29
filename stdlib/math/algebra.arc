// Reusable algebra, number theory, rational, and complex utilities. Use with `import math::algebra;`.

// Scalar polynomial evaluation state.
trait HasPolynomial {
    x_val: 1;       // evaluation point
    p_val: 1;       // polynomial value
}

// Geometric or arithmetic progression state.
trait HasSequence {
    a0: 1;          // initial term
    step_r: 1;      // common ratio or step
    total: 1;       // accumulated sum
}

// Discriminant b^2 - 4*a*c of a quadratic polynomial a*x^2 + b*x + c.
fn quadratic_discriminant(a0: 1, b0: 1, c0: 1) -> 1 {
    b0^2 - 4 * a0 * c0
}

// Larger real root of a*x^2 + b*x + c = 0 for a > 0 and non-negative discriminant.
fn quadratic_larger_root(a0: 1, b0: 1, c0: 1) -> 1 {
    (-b0 + sqrt(b0^2 - 4 * a0 * c0)) / (2 * a0)
}

// Horner evaluation of a3*x^3 + a2*x^2 + a1*x + a0.
fn horner_cubic(x: 1, a3: 1, a2: 1, a1: 1, a0: 1) -> 1 {
    ((a3 * x + a2) * x + a1) * x + a0
}

// Partial sum of n terms of a geometric series starting at a0 with ratio r0.
fn geometric_partial_sum(a0: 1, r0: 1, n: int) -> 1 {
    let mut acc = 0;
    let mut term = a0;
    let mut idx: int = 0;
    while idx < n {
        acc = acc + term;
        term = term * r0;
        idx += 1;
    }
    acc
}

// Greatest common divisor of two integers via the Euclidean algorithm.
fn gcd_int(a: int, b: int) -> int {
    let mut x = abs(a);
    let mut y = abs(b);
    while y != 0 {
        let rem = x % y;
        x = y;
        y = rem;
    }
    x
}

// Modular exponentiation (base^exp_n) mod modulus for exp_n >= 0 and modulus > 0.
fn mod_pow(base: int, exp_n: int, modulus: int) -> int {
    let mut res: int = 1 % modulus;
    let mut b = ((base % modulus) + modulus) % modulus;
    let mut k = exp_n;
    while k > 0 {
        if k % 2 == 1 {
            res = (res * b) % modulus;
        }
        b = (b * b) % modulus;
        k = k / 2;
    }
    res
}

// Exact rational harmonic mean 2*a*b / (a + b) of two rationals.
fn rational_harmonic_mean(a: rat, b: rat) -> rat {
    (rat(2, 1) * a * b) / (a + b)
}

// Squared modulus |z|^2 = re(z * conj(z)) of a dimensionless complex number.
fn complex_modulus_sq(z: complex<1>) -> 1 {
    re(z * conj(z))
}

// Algebraic identity: (u + v) * (u - v) == u^2 - v^2.
derive difference_of_squares(u: 1, v: 1) -> 1
    ensures: result == u^2 - v^2
{
    step prod = (u + v) * (u - v) by: definition;
    step      = u^2 - v^2         by: algebra;
    conclude prod
}
