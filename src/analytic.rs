//! `layered()` of ccq/analytic.py: air -> finite layers -> semi-infinite last medium, transfer matrix.

use crate::cx::{abs_arr, c, exp, mul_arr, sqrt, C};
use crate::npy::{linspace, trapezoid};
use crate::tissue::{EPSILON_0, MU_0, RHO_CONVENTIONAL_KG_M3, SPEED_OF_LIGHT};

pub fn eta0() -> f64 {
    (MU_0 / EPSILON_0).sqrt()
}

pub struct Layered {
    pub r: f64,
    pub absorbed_layers: Vec<f64>,
    pub into_last: f64,
    pub balance_err: f64,
    pub integral_err: f64,
    pub peak_sar_w_kg: f64,
    pub peak_sar_depth_m: f64,
    pub surface_sar_w_kg: f64,
}

pub fn sigma_eff(eps: C, f: f64) -> f64 {
    2.0 * std::f64::consts::PI * f * EPSILON_0 * eps.im
}

pub fn layered(
    f: f64,
    layers: &[(C, f64)],
    last: C,
    theta_deg: f64,
    pol: &str,
    s0: f64,
    rho: f64,
) -> Layered {
    let w = 2.0 * std::f64::consts::PI * f;
    let k0 = w / SPEED_OF_LIGHT;
    let th = theta_deg * (std::f64::consts::PI / 180.0);
    let kx = k0 * th.sin();
    let mut eps: Vec<C> = vec![c(1.0, 0.0)];
    eps.extend(layers.iter().map(|l| l.0));
    eps.push(last);
    let mut ds: Vec<f64> = vec![0.0];
    ds.extend(layers.iter().map(|l| l.1));
    ds.push(0.0);
    let mut kz = Vec::new();
    for &e in &eps {
        let mut k = sqrt(e * c(k0, 0.0) * c(k0, 0.0) - c(kx * kx, 0.0));
        if k.im < 0.0 {
            k = -k;
        }
        kz.push(k);
    }
    let p: Vec<C> = if pol == "TE" {
        vec![c(1.0, 0.0); eps.len()]
    } else {
        eps.clone()
    };
    let q: Vec<C> = (0..eps.len()).map(|j| kz[j] / p[j]).collect();
    let n = eps.len();
    let mut a = vec![c(0.0, 0.0); n];
    let mut b = vec![c(0.0, 0.0); n];
    a[n - 1] = c(1.0, 0.0);
    b[n - 1] = c(0.0, 0.0);
    for j in (0..n - 1).rev() {
        let r = q[j + 1] / q[j];
        let phi = kz[j] * c(ds[j], 0.0);
        let big_a = (c(1.0, 0.0) + r) * a[j + 1] + (c(1.0, 0.0) - r) * b[j + 1];
        let big_a = c(0.5, 0.0) * big_a;
        let big_b = (c(1.0, 0.0) - r) * a[j + 1] + (c(1.0, 0.0) + r) * b[j + 1];
        let big_b = c(0.5, 0.0) * big_b;
        a[j] = big_a * exp(-c(0.0, 1.0) * phi);
        b[j] = big_b * exp(c(0.0, 1.0) * phi);
        let m = a[j].abs().max(b[j].abs()).max(1e-300);
        if m > 1e100 {
            for k in j..n {
                a[k] = a[k] / c(m, 0.0);
                b[k] = b[k] / c(m, 0.0);
            }
        }
    }
    let e0 = eta0();
    let amp_inc = if pol == "TE" {
        (2.0 * e0 * s0).sqrt()
    } else {
        (2.0 * e0 * s0).sqrt() / e0
    };
    let sc = c(amp_inc, 0.0) / a[0];
    for j in 0..n {
        a[j] = a[j] * sc;
        b[j] = b[j] * sc;
    }
    let r_coef = b[0] / a[0];
    // `abs(b[0] / a[0]) ** 2`: np.float64 ** 2 goes through libm pow
    let refl = crate::npy::libm_pow(r_coef.abs(), 2.0);

    let flux = |j: usize, zl: f64| -> f64 {
        let e1 = exp(c(0.0, 1.0) * kz[j] * c(zl, 0.0));
        let e2 = exp(-c(0.0, 1.0) * kz[j] * c(zl, 0.0));
        let u = a[j] * e1 + b[j] * e2;
        let du = q[j] * (a[j] * e1 - b[j] * e2);
        let re = (u.conj() * du).re;
        if pol == "TE" {
            0.5 * re / (w * MU_0)
        } else {
            0.5 * re / (w * EPSILON_0)
        }
    };
    // `e2` of ccq/analytic.py is evaluated on numpy arrays: complex multiplies there are the fused
    // SIMD kind and `np.abs` is the SIMD cabsolute.
    let e2f = |j: usize, zl: f64| -> f64 {
        let e1 = exp(c(0.0, 1.0) * kz[j] * c(zl, 0.0));
        let em = exp(-c(0.0, 1.0) * kz[j] * c(zl, 0.0));
        let u = mul_arr(a[j], e1) + mul_arr(b[j], em);
        if pol == "TE" {
            let m = abs_arr(u);
            m * m
        } else {
            let ex = mul_arr(q[j], mul_arr(a[j], e1) - mul_arr(b[j], em)) / c(w * EPSILON_0, 0.0);
            let ez = mul_arr(c(kx, 0.0), u) / (c(w * EPSILON_0, 0.0) * eps[j]);
            let (mx, mz) = (abs_arr(ex), abs_arr(ez));
            mx * mx + mz * mz
        }
    };

    let s_inc_z = s0 * th.cos();
    let mut absorbed = Vec::new();
    let mut prof_z: Vec<f64> = Vec::new();
    let mut prof_sar: Vec<f64> = Vec::new();
    let mut zoff = 0.0;
    let mut resid = 0.0f64;
    for j in 1..n - 1 {
        let fa = flux(j, 0.0);
        let fb = flux(j, ds[j]);
        absorbed.push((fa - fb) / s_inc_z);
        let zz = linspace(0.0, ds[j], 60); // Python: max(20, npts * 0 + 60); npts never matters
        let sig = sigma_eff(eps[j], f);
        let loc: Vec<f64> = zz.iter().map(|&z| sig * e2f(j, z) / 2.0).collect();
        let integ = trapezoid(&loc, &zz);
        resid = resid.max((integ - (fa - fb)).abs() / s_inc_z.max(1e-30));
        prof_z.extend(zz.iter().map(|z| z + zoff));
        prof_sar.extend(loc.iter().map(|l| l / rho));
        zoff += ds[j];
    }
    let j = n - 1;
    let t_last = flux(j, 0.0) / s_inc_z;
    let tail_m = (5.0 / kz[j].im.max(1e-9)).min(0.5);
    let zz = linspace(0.0, tail_m, 200);
    let sig = sigma_eff(eps[j], f);
    let loc: Vec<f64> = zz.iter().map(|&z| sig * e2f(j, z) / 2.0).collect();
    prof_z.extend(zz.iter().map(|z| z + zoff));
    prof_sar.extend(loc.iter().map(|l| l / rho));
    // np.argmax: first maximum
    let mut k = 0;
    for i in 1..prof_sar.len() {
        if prof_sar[i] > prof_sar[k] {
            k = i;
        }
    }
    let sum_abs = crate::npy::py_sum(&absorbed);
    Layered {
        r: refl,
        absorbed_layers: absorbed,
        into_last: t_last,
        balance_err: (1.0 - refl - sum_abs - t_last).abs(),
        integral_err: resid,
        peak_sar_w_kg: prof_sar[k],
        peak_sar_depth_m: prof_z[k],
        surface_sar_w_kg: prof_sar[0],
    }
}

pub const RHO: f64 = RHO_CONVENTIONAL_KG_M3;
