// Pure integer and sequence algorithmic primitives for computer science verification tasks.

// Iterative Euclidean greatest common divisor for non-negative integers.
fn gcd_int(a: int, b: int) -> int {
    let mut x: int = abs(a);
    let mut y: int = abs(b);
    while y != 0 {
        let r: int = x % y;
        x = y;
        y = r;
    }
    x
}

// Iterative binary modular exponentiation (base^exp_n mod mod_m).
fn pow_mod(base: int, exp_n: int, mod_m: int) -> int {
    let mut res: int = 1 % mod_m;
    let mut b_cur: int = ((base % mod_m) + mod_m) % mod_m;
    let mut k: int = exp_n;
    while k > 0 {
        if k % 2 == 1 {
            res = (res * b_cur) % mod_m;
        }
        b_cur = (b_cur * b_cur) % mod_m;
        k = k / 2;
    }
    res
}

// Iterative n-th Fibonacci number (F(0) = 0, F(1) = 1).
fn fib_iter(n: int) -> int {
    if n <= 0 {
        0
    } else {
        let mut a: int = 0;
        let mut b: int = 1;
        for i in 1..n {
            let nxt: int = a + b;
            a = b;
            b = nxt;
        }
        b
    }
}

// Iterative factorial n! for n >= 0.
fn fact_iter(n: int) -> int {
    let mut acc: int = 1;
    let mut i: int = 2;
    while i <= n {
        acc = acc * i;
        i += 1;
    }
    acc
}

// Floor integer square root via binary search for n >= 0.
fn isqrt_int(n: int) -> int {
    if n <= 1 {
        n
    } else {
        let mut lo: int = 1;
        let mut hi: int = n;
        let mut ans: int = 1;
        while lo <= hi {
            let mid: int = lo + (hi - lo) / 2;
            if mid <= n / mid {
                ans = mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        ans
    }
}

// Running prefix sums of an integer list.
fn prefix_sums(xs: List<int>) -> List<int> {
    let mut out: List<int> = [];
    let mut acc: int = 0;
    for i in 0..len(xs) {
        acc += xs[i];
        out.push(acc);
    }
    out
}

// Horner evaluation of polynomial with highest-degree coefficient first.
fn horner_eval(coeffs: List<int>, x_val: int) -> int {
    let mut acc: int = 0;
    for i in 0..len(coeffs) {
        acc = acc * x_val + coeffs[i];
    }
    acc
}

// Kadane's maximum contiguous non-empty subarray sum.
fn max_subarray_sum(xs: List<int>) -> int {
    let mut best: int = xs[0];
    let mut cur: int = xs[0];
    for i in 1..len(xs) {
        let v: int = xs[i];
        cur = max(v, cur + v);
        best = max(best, cur);
    }
    best
}
