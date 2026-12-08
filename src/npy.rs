//! numpy routines reproduced exactly: pairwise summation, `linspace`, `geomspace`, percentile (linear).

#[link(name = "m")]
extern "C" {
    fn log10(x: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
}

/// libm `pow` called directly (Rust's `powf` may be folded into `x * x` for exponent 2).
pub fn libm_pow(x: f64, y: f64) -> f64 {
    unsafe { pow(x, y) }
}

/// numpy's pairwise summation (npy_sum): blocks of 8 with 8 accumulators up to 128 elements.
/// Python 3.12+ builtin `sum()` of floats: Neumaier compensated summation.
pub fn py_sum(v: &[f64]) -> f64 {
    let mut f = 0.0f64;
    let mut comp = 0.0f64;
    for &x in v {
        let t = f + x;
        if f.abs() >= x.abs() {
            comp += (f - t) + x;
        } else {
            comp += (x - t) + f;
        }
        f = t;
    }
    if comp != 0.0 && comp.is_finite() {
        f += comp;
    }
    f
}

pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0f64;
        for &x in a {
            res += x;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for (k, rk) in r.iter_mut().enumerate() {
                *rk += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// `np.trapezoid(y, x)` for 1-D arrays.
pub fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    let n = y.len();
    if n < 2 {
        return 0.0;
    }
    let terms: Vec<f64> = (0..n - 1)
        .map(|i| {
            let d = x[i + 1] - x[i];
            d * (y[i + 1] + y[i]) / 2.0
        })
        .collect();
    // `.sum()` is numpy's pairwise sum over all terms (checked against np.sum on random data)
    pairwise_sum(&terms)
}

/// `np.linspace(start, stop, num)` (endpoint True), float64.
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let div = num as f64 - 1.0;
    let delta = stop - start;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64).collect();
    if div > 0.0 {
        let step = delta / div;
        if step == 0.0 {
            for v in y.iter_mut() {
                *v /= div;
                *v *= delta;
            }
        } else {
            for v in y.iter_mut() {
                *v *= step;
            }
        }
    } else {
        for v in y.iter_mut() {
            *v *= delta;
        }
    }
    for v in y.iter_mut() {
        *v += start;
    }
    if num > 1 {
        y[num - 1] = stop;
    }
    y
}

/// `np.geomspace(start, stop, num)` for positive scalars: log10 (libc), linspace, 10 ** y, then the
/// endpoints are set to start and stop.
pub fn geomspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let (ls, le) = unsafe { (log10(start), log10(stop)) };
    let y = linspace(ls, le, num);
    let mut r: Vec<f64> = y.iter().map(|&v| unsafe { pow(10.0, v) }).collect();
    if num > 0 {
        r[0] = start;
        if num > 1 {
            r[num - 1] = stop;
        }
    }
    r
}

/// `np.percentile(v, [5, 50, 95])`, method "linear" (Hyndman-Fan 7).
pub fn percentile3(v: &[f64]) -> [f64; 3] {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = s.len() as f64;
    let mut out = [0.0; 3];
    for (k, q) in [0.05f64, 0.5, 0.95].iter().enumerate() {
        let vi = (n - 1.0) * q;
        let fl = vi.floor();
        let (mut prev, mut next) = (fl, fl + 1.0);
        if vi >= n - 1.0 {
            prev = n - 1.0;
            next = n - 1.0;
        }
        if vi < 0.0 {
            prev = 0.0;
            next = 0.0;
        }
        let t = vi - prev;
        let (a, b) = (s[prev as usize], s[next as usize]);
        let diff = b - a;
        out[k] = if t >= 0.5 {
            b - diff * (1.0 - t)
        } else {
            a + diff * t
        };
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn py_sum_is_compensated() {
        // Python 3.12+: sum([0.1] * 10) == 1.0 (a plain left-to-right sum gives 0.9999999999999999)
        assert_eq!(super::py_sum(&[0.1; 10]), 1.0);
        assert_eq!(super::py_sum(&[]), 0.0);
    }

    #[test]
    fn percentile_matches_numpy() {
        let text =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/percentile.txt"))
                .unwrap();
        let mut checked = 0;
        for line in text.lines().filter(|l| !l.is_empty()) {
            let f: Vec<&str> = line.split(' ').collect();
            let vals: Vec<f64> = f[1].split(',').map(f64::from_str_radix_hex).collect();
            let want: Vec<f64> = f[2].split(',').map(f64::from_str_radix_hex).collect();
            let got = super::percentile3(&vals);
            for k in 0..3 {
                assert_eq!(
                    got[k].to_bits(),
                    want[k].to_bits(),
                    "n={} k={}",
                    vals.len(),
                    k
                );
            }
            checked += 1;
        }
        assert!(checked >= 50);
    }
    trait H {
        fn from_str_radix_hex(s: &str) -> f64;
    }
    impl H for f64 {
        fn from_str_radix_hex(s: &str) -> f64 {
            let (neg, t) = match s.strip_prefix('-') {
                Some(r) => (true, r),
                None => (false, s),
            };
            let t = t.strip_prefix("0x").unwrap_or(t);
            let (mant, exp) = t.split_once('p').unwrap();
            let exp: i32 = exp.parse().unwrap();
            let (ip, fp) = mant.split_once('.').unwrap_or((mant, ""));
            let mut v = u64::from_str_radix(ip, 16).unwrap() as f64;
            let mut scale = 1.0 / 16.0;
            for c in fp.chars() {
                v += c.to_digit(16).unwrap() as f64 * scale;
                scale /= 16.0;
            }
            let r = ldexp(v, exp);
            if neg {
                -r
            } else {
                r
            }
        }
    }
    fn ldexp(v: f64, e: i32) -> f64 {
        v * 2f64.powi(e)
    }
}
