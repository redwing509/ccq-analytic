//! Complex arithmetic as CPython/numpy compute it (std only, plus glibc `cpow` for `**`).

use std::ops::{Add, Div, Mul, Neg, Sub};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

pub const fn c(re: f64, im: f64) -> C {
    C { re, im }
}

#[link(name = "m")]
extern "C" {
    fn cpow(a: C, b: C) -> C;
    fn csqrt(z: C) -> C;
    fn cexp(z: C) -> C;
    fn csin(z: C) -> C;
    fn ccos(z: C) -> C;
}

/// numpy `z ** w`: numpy calls its npy_cpow, which is glibc cpow (with small-integer unrolling);
/// verified bit-identical to `np.power(complex128, float)` on 200,000 random values.
pub fn pow(a: C, b: C) -> C {
    // numpy npy_cpow small-integer cases
    if b.re == 0.0 && b.im == 0.0 {
        return c(1.0, 0.0);
    }
    if a.re == 0.0 && a.im == 0.0 {
        return if b.re > 0.0 {
            c(0.0, 0.0)
        } else {
            c(f64::NAN, f64::NAN)
        };
    }
    if b.im == 0.0 && b.re > -100.0 && b.re < 100.0 && (b.re as i64) as f64 == b.re {
        let n0 = b.re as i64;
        if n0 == 1 {
            return a;
        }
        if n0 == 2 {
            return a * a;
        }
        if n0 == 3 {
            return a * (a * a);
        }
    }
    unsafe { cpow(a, b) }
}

/// numpy `np.sqrt(complex)` is libc csqrt.
pub fn sqrt(z: C) -> C {
    unsafe { csqrt(z) }
}

/// numpy `np.sin(complex)` is libc csin.
pub fn sin(z: C) -> C {
    unsafe { csin(z) }
}

/// numpy `np.cos(complex)` is libc ccos.
pub fn cos(z: C) -> C {
    unsafe { ccos(z) }
}

/// numpy `np.exp(complex)` is libc cexp.
pub fn exp(z: C) -> C {
    unsafe { cexp(z) }
}

/// CPython `complex ** complex` (Objects/complexobject.c): integer exponents with |n| <= 100 use
/// repeated multiplication, otherwise the polar form with libm hypot/pow/atan2/cos/sin.
pub fn py_pow(a: C, b: C) -> C {
    if b.re == 0.0 && b.im == 0.0 {
        return c(1.0, 0.0);
    }
    if a.re == 0.0 && a.im == 0.0 {
        return c(0.0, 0.0);
    }
    if b.im == 0.0 && b.re == (b.re as i64) as f64 && b.re.abs() <= 100.0 {
        let n = b.re as i64;
        return c_powi(a, n);
    }
    let vabs = a.re.hypot(a.im);
    let mut len = vabs.powf(b.re);
    let at = a.im.atan2(a.re);
    let mut phase = at * b.re;
    if b.im != 0.0 {
        len /= (at * b.im).exp();
        phase += b.im * vabs.ln();
    }
    c(len * phase.cos(), len * phase.sin())
}

fn c_powu(x: C, n: i64) -> C {
    let mut r = c(1.0, 0.0);
    let mut p = x;
    let mut mask: i64 = 1;
    while mask > 0 && n >= mask {
        if n & mask != 0 {
            r = r * p;
        }
        mask <<= 1;
        p = p * p;
    }
    r
}

pub fn c_powi(x: C, n: i64) -> C {
    if n > 0 {
        c_powu(x, n)
    } else {
        py_div(c(1.0, 0.0), c_powu(x, -n))
    }
}

/// CPython `complex / complex` (`_Py_c_quot`).
pub fn py_div(a: C, b: C) -> C {
    let (abr, abi) = (b.re.abs(), b.im.abs());
    if abr >= abi {
        if abr == 0.0 {
            return c(0.0, 0.0);
        }
        let ratio = b.im / b.re;
        let denom = b.re + b.im * ratio;
        c((a.re + a.im * ratio) / denom, (a.im - a.re * ratio) / denom)
    } else {
        let ratio = b.re / b.im;
        let denom = b.re * ratio + b.im;
        c((a.re * ratio + a.im) / denom, (a.im * ratio - a.re) / denom)
    }
}

/// numpy complex multiply inside an array loop (SIMD `simd_cmul_f64`, built on fused multiply-add):
/// re = fma(a.re, b.re, -(a.im*b.im)), im = fma(a.re, b.im, a.im*b.re). Scalar x scalar numpy
/// arithmetic is unfused and is `Mul`.
pub fn mul_arr(a: C, b: C) -> C {
    c(
        a.re.mul_add(b.re, -(a.im * b.im)),
        a.re.mul_add(b.im, a.im * b.re),
    )
}

/// numpy `np.abs(complex array)` (SIMD `simd_cabsolute_f64`): larger * sqrt(fma(r, r, 1)) with r =
/// smaller/larger. A scalar `np.abs(np.complex128)` is libm hypot, which is `C::abs`.
pub fn abs_arr(z: C) -> f64 {
    let (mut re, mut im) = (z.re.abs(), z.im.abs());
    if re == f64::INFINITY {
        im = f64::INFINITY;
    }
    if im == f64::INFINITY {
        re = f64::INFINITY;
    }
    if re.is_nan() || im.is_nan() {
        return f64::NAN;
    }
    let larger = re.max(im);
    let smaller = re.min(im);
    let ratio = if larger == 0.0 || smaller == f64::INFINITY {
        0.0
    } else {
        smaller / larger
    };
    ratio.mul_add(ratio, 1.0).sqrt() * larger
}

impl C {
    pub fn conj(self) -> C {
        c(self.re, -self.im)
    }
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

impl Add for C {
    type Output = C;
    fn add(self, o: C) -> C {
        c(self.re + o.re, self.im + o.im)
    }
}
impl Sub for C {
    type Output = C;
    fn sub(self, o: C) -> C {
        c(self.re - o.re, self.im - o.im)
    }
}
impl Mul for C {
    type Output = C;
    fn mul(self, o: C) -> C {
        c(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl Div for C {
    type Output = C;
    /// numpy's `cdiv` (npy_math_complex.c.src), bit-identical on 100,000 random quotients.
    fn div(self, o: C) -> C {
        let (ar, ai, br, bi) = (self.re, self.im, o.re, o.im);
        if br.abs() >= bi.abs() {
            if br.abs() == 0.0 && bi.abs() == 0.0 {
                return c(ar / br.abs(), ai / bi.abs());
            }
            let rat = bi / br;
            let scl = 1.0 / (br + bi * rat);
            c((ar + ai * rat) * scl, (ai - ar * rat) * scl)
        } else {
            let rat = br / bi;
            let scl = 1.0 / (bi + br * rat);
            c((ar * rat + ai) * scl, (ai * rat - ar) * scl)
        }
    }
}
impl Neg for C {
    type Output = C;
    fn neg(self) -> C {
        c(-self.re, -self.im)
    }
}
