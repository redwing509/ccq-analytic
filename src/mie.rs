//! `bhmie_qabs` and `sphere_sar` of ccq/analytic.py, and `ccq/layered_mie.py`.
//!
//! Operator types follow the Python source: a division is CPython's (`py_div`) when both operands
//! are Python scalars (complex or int/float) and numpy's (`/` on `C`) as soon as one operand is a
//! numpy scalar taken from an array. Sums, differences and products agree between the two.

use crate::cx::{c, c_powi, cos, mul_arr, py_div, sin, sqrt, C};
use crate::npy::libm_pow;
use crate::tissue::{RHO_CONVENTIONAL_KG_M3, SPEED_OF_LIGHT};

fn cr(x: f64) -> C {
    c(x, 0.0)
}

/// `(Qext, Qabs)` for a homogeneous sphere, Bohren & Huffman Appendix A.
pub fn bhmie_qabs(x: f64, m: C) -> (f64, f64) {
    let nstop = (x + 4.05 * libm_pow(x, 1.0 / 3.0) + 2.0) as i64;
    let y = m * cr(x);
    let nmx = ((nstop as f64).max(y.abs()) + 15.0) as usize;
    let mut d = vec![c(0.0, 0.0); nmx + 1];
    for n in (1..=nmx).rev() {
        // D[n-1] = n / y - 1.0 / (D[n] + n / y)
        let ny = py_div(cr(n as f64), y);
        d[n - 1] = ny - cr(1.0) / (d[n] + ny);
    }
    let (mut psi0, mut psi1) = (x.cos(), x.sin());
    let (mut chi0, mut chi1) = (-x.sin(), x.cos());
    let mut xi1 = c(psi1, -chi1);
    let (mut qext, mut qsca) = (0.0f64, 0.0f64);
    for n in 1..=nstop {
        let nf = n as f64;
        let psi = (2 * n - 1) as f64 * psi1 / x - psi0;
        let chi = (2 * n - 1) as f64 * chi1 / x - chi0;
        let xi = c(psi, -chi);
        let dn = d[n as usize];
        let nx = cr(nf / x);
        let ta = d_over(dn, m) + nx;
        let an = (ta * cr(psi) - cr(psi1)) / (ta * xi - xi1);
        let tb = m * dn + nx;
        let bn = (tb * cr(psi) - cr(psi1)) / (tb * xi - xi1);
        qext += (2 * n + 1) as f64 * (an.re + bn.re);
        qsca += (2 * n + 1) as f64 * (libm_pow(an.abs(), 2.0) + libm_pow(bn.abs(), 2.0));
        psi0 = psi1;
        psi1 = psi;
        chi0 = chi1;
        chi1 = chi;
        xi1 = xi;
    }
    let f = 2.0 / libm_pow(x, 2.0);
    qext *= f;
    qsca *= f;
    (qext, qext - qsca)
}

/// numpy scalar `np.complex128 / complex`.
fn d_over(a: C, b: C) -> C {
    a / b
}

pub struct SphereSar {
    pub x: f64,
    pub qabs: f64,
    pub cabs_m2: f64,
    pub avg_sar_w_kg: f64,
}

pub fn sphere_sar(f: f64, radius_m: f64, eps: C, s0: f64, rho: f64) -> SphereSar {
    let k0 = 2.0 * std::f64::consts::PI * f / SPEED_OF_LIGHT;
    let x = k0 * radius_m;
    let mut m = sqrt(eps);
    if m.im < 0.0 {
        m = -m;
    }
    let (_qext, qabs) = bhmie_qabs(x, m);
    let cabs = qabs * std::f64::consts::PI * libm_pow(radius_m, 2.0);
    let vol = 4.0 / 3.0 * std::f64::consts::PI * libm_pow(radius_m, 3.0);
    SphereSar {
        x,
        qabs,
        cabs_m2: cabs,
        avg_sar_w_kg: cabs * s0 / (rho * vol),
    }
}

pub const RHO: f64 = RHO_CONVENTIONAL_KG_M3;

pub struct Riccati {
    pub psi: Vec<C>,
    pub psip: Vec<C>,
    pub chi: Vec<C>,
    pub chip: Vec<C>,
}

/// `_riccati(z, nmax)` of ccq/layered_mie.py.
pub fn riccati(z: C, nmax: usize) -> Result<Riccati, String> {
    if z.re == 0.0 && z.im == 0.0 {
        return Err("ValueError: riccati argument must be nonzero".into());
    }
    let ndown = nmax + z.abs() as usize + 20;
    let mut chi = vec![c(0.0, 0.0); nmax + 1];
    let mut chip = vec![c(0.0, 0.0); nmax + 1];
    let (cz, sz) = (cos(z), sin(z));
    let c0 = cz;
    let c1 = cz / z + sz;
    chi[0] = c0;
    chip[0] = -sz;
    if nmax >= 1 {
        chi[1] = c1;
        // np.cos(z) - np.sin(z) / z - np.cos(z) / z**2
        chip[1] = cz - sz / z - cz / c_powi(z, 2);
    }
    let (mut cm2, mut cm1) = (c0, c1);
    for n in 1..nmax {
        let cc = py_div(cr((2 * n + 1) as f64), z) * cm1 - cm2;
        chi[n + 1] = cc;
        chip[n + 1] = cm1 - py_div(cr((n + 1) as f64), z) * cc;
        cm2 = cm1;
        cm1 = cc;
    }
    let mut p = vec![c(0.0, 0.0); ndown + 2];
    p[ndown + 1] = c(0.0, 0.0);
    p[ndown] = c(1.0, 0.0);
    for n in (1..=ndown).rev() {
        p[n - 1] = py_div(cr((2 * n + 1) as f64), z) * p[n] - p[n + 1];
    }
    let scale = sz / p[0];
    // `p *= scale`: numpy array loop (fused complex multiply), array operand first
    for v in p.iter_mut() {
        *v = mul_arr(*v, scale);
    }
    let psi = p[..=nmax].to_vec();
    let mut psip = vec![c(0.0, 0.0); nmax + 1];
    psip[0] = cz;
    for n in 1..=nmax {
        psip[n] = p[n - 1] - py_div(cr(n as f64), z) * p[n];
    }
    Ok(Riccati {
        psi,
        psip,
        chi,
        chip,
    })
}

pub fn nstop_of(x_outer: f64) -> usize {
    (x_outer + 4.05 * libm_pow(x_outer, 1.0 / 3.0) + 2.0) as usize
}

/// `(Qext, Qabs, Qsca)` for a concentric multilayer sphere.
pub fn layered_mie_qabs(x_radii: &[f64], m_layers: &[C]) -> Result<(f64, f64, f64), String> {
    if x_radii.is_empty() || x_radii.len() != m_layers.len() {
        return Err("ValueError: x_radii and m_layers must be nonempty and the same length".into());
    }
    if x_radii.iter().any(|&x| x <= 0.0) {
        return Err("ValueError: size parameters must be positive".into());
    }
    if x_radii.windows(2).any(|w| w[0] >= w[1]) {
        return Err("ValueError: x_radii must be strictly increasing".into());
    }
    if m_layers.iter().any(|m| m.im < -1e-15) {
        return Err("ValueError: Im(m) must be >= 0 in the exp(-i w t) convention".into());
    }
    let x_out = *x_radii.last().unwrap();
    let nstop = nstop_of(x_out);
    let mut cache: Vec<(C, Riccati)> = Vec::new();
    let nl = x_radii.len();
    let (mut qext, mut qsca) = (0.0f64, 0.0f64);
    for n in 1..=nstop {
        let mut an = c(0.0, 0.0);
        let mut bn = c(0.0, 0.0);
        for pol in [b'a', b'b'] {
            let mut t_ratio = c(0.0, 0.0);
            for j in 0..nl {
                let (x, m) = (x_radii[j], m_layers[j]);
                let i0 = ric(&mut cache, m * cr(x), nstop)?;
                let i1 = if j < nl - 1 {
                    ric(&mut cache, m_layers[j + 1] * cr(x), nstop)?
                } else {
                    ric(&mut cache, cr(x), nstop)?
                };
                let r0 = &cache[i0].1;
                let g = r0.psi[n] + t_ratio * r0.chi[n];
                let gp = r0.psip[n] + t_ratio * r0.chip[n];
                if j < nl - 1 {
                    let m_next = m_layers[j + 1];
                    let r1 = &cache[i1].1;
                    let f = if pol == b'a' {
                        gp * m_next / (m * g)
                    } else {
                        py_div(m, m_next) * (gp / g)
                    };
                    t_ratio = (r1.psip[n] - f * r1.psi[n]) / (f * r1.chi[n] - r1.chip[n]);
                } else {
                    let re = &cache[i1].1;
                    let j1 = c(0.0, 1.0);
                    let xi = re.psi[n] - j1 * re.chi[n];
                    let xip = re.psip[n] - j1 * re.chip[n];
                    let coeff = if pol == b'a' {
                        let num = gp * re.psi[n] - m * g * re.psip[n];
                        let den = gp * xi - m * g * xip;
                        num / den
                    } else {
                        let num = m * gp * re.psi[n] - g * re.psip[n];
                        let den = m * gp * xi - g * xip;
                        num / den
                    };
                    if pol == b'a' {
                        an = coeff;
                    } else {
                        bn = coeff;
                    }
                }
            }
        }
        qext += (2 * n + 1) as f64 * (an.re + bn.re);
        qsca += (2 * n + 1) as f64 * (libm_pow(an.abs(), 2.0) + libm_pow(bn.abs(), 2.0));
    }
    let f = 2.0 / libm_pow(x_out, 2.0);
    qext *= f;
    qsca *= f;
    Ok((qext, qext - qsca, qsca))
}

/// Index of `riccati(z, nstop)` in the cache (Python dict keyed by `complex(z)`, equal by value).
fn ric(cache: &mut Vec<(C, Riccati)>, z: C, nstop: usize) -> Result<usize, String> {
    if let Some(i) = cache.iter().position(|(k, _)| k.re == z.re && k.im == z.im) {
        return Ok(i);
    }
    cache.push((z, riccati(z, nstop)?));
    Ok(cache.len() - 1)
}

pub struct CrossSection {
    pub qext: f64,
    pub qabs: f64,
    pub qsca: f64,
    pub cabs_m2: f64,
    pub cext_m2: f64,
    pub absorbed_w: f64,
    pub x_radii: Vec<f64>,
}

pub fn layered_sphere_cross_section(
    k0: f64,
    radii_m: &[f64],
    m_layers: &[C],
    s0: f64,
) -> Result<CrossSection, String> {
    let x_radii: Vec<f64> = radii_m.iter().map(|r| k0 * r).collect();
    let (qext, qabs, qsca) = layered_mie_qabs(&x_radii, m_layers)?;
    let geom = std::f64::consts::PI * libm_pow(*radii_m.last().ok_or("empty radii")?, 2.0);
    Ok(CrossSection {
        qext,
        qabs,
        qsca,
        cabs_m2: qabs * geom,
        cext_m2: qext * geom,
        absorbed_w: qabs * geom * s0,
        x_radii,
    })
}
