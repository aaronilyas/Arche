// Reusable 2D/3D vector and 2x2 matrix linear algebra utilities. Use with `import math::linear;`.

// Scalar invariants of a 2x2 linear operator.
trait HasMatrixInvariants {
    tr_val: 1;      // matrix trace
    det_val: 1;     // matrix determinant
}

// Positive-definite 2x2 symmetric matrix invariant regime.
field PosDefMatrix2 : HasMatrixInvariants {
    regime: tr_val > 0;
    regime: det_val > 0;
}

// Determinant of a 2x2 dimensionless matrix.
fn det2(M: mat2<1>) -> 1 {
    M[0][0] * M[1][1] - M[0][1] * M[1][0]
}

// Trace of a 2x2 dimensionless matrix.
fn trace2(M: mat2<1>) -> 1 {
    M[0][0] + M[1][1]
}

// Matrix-vector product M * v for a 2x2 matrix and 2D vector.
fn matvec2(M: mat2<1>, v: vec2<1>) -> vec2<1> {
    [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]
}

// Solves the 2x2 linear system A * x = b.
fn solve2x2(A: mat2<1>, b: vec2<1>) -> vec2<1> {
    linear_solve(A, b)
}

// Orthogonal projection of 2D vector u onto nonzero 2D vector v.
fn proj_vec2(u: vec2<1>, v: vec2<1>) -> vec2<1> {
    (dot(u, v) / dot(v, v)) * v
}

// Cosine similarity between two nonzero 3D vectors.
fn cosine_sim_vec3(u: vec3<1>, v: vec3<1>) -> 1 {
    dot(u, v) / (norm(u) * norm(v))
}

// Area of the parallelogram spanned by 3D vectors u and v.
fn cross_area_vec3(u: vec3<1>, v: vec3<1>) -> 1 {
    norm(cross(u, v))
}

// Squared Frobenius norm of a 2x2 matrix.
fn frobenius_sq2(M: mat2<1>) -> 1 {
    M[0][0]^2 + M[0][1]^2 + M[1][0]^2 + M[1][1]^2
}

// Scalar determinant scaling law det(s * A) == s^2 * det(A) for 2x2 matrices.
derive det2_scaling(s0: 1, a11: 1, a12: 1, a21: 1, a22: 1) -> 1
    ensures: result == s0^2 * (a11 * a22 - a12 * a21)
{
    step d = (s0 * a11) * (s0 * a22) - (s0 * a12) * (s0 * a21) by: definition;
    step   = s0^2 * (a11 * a22 - a12 * a21)                    by: algebra;
    conclude d
}
