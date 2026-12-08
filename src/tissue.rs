//! 4-Cole-Cole tissue dielectric model and physical constants, as in ccq/cole_cole.py and
//! ccq/constants.py (rows copied there from Gabriel, Lau & Gabriel, Phys. Med. Biol. 41 (1996) 2271,
//! Table 1; constants from NIST 2022 CODATA).

use crate::cx::{c, py_div, py_pow, C};

pub const EPSILON_0: f64 = 8.8541878188e-12;
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;
pub const MU_0: f64 = 1.0 / (EPSILON_0 * SPEED_OF_LIGHT * SPEED_OF_LIGHT);
pub const RHO_CONVENTIONAL_KG_M3: f64 = 1000.0;

const PS: f64 = 1e-12;
const NS: f64 = 1e-9;
const US: f64 = 1e-6;
const MS: f64 = 1e-3;

pub struct Tissue {
    pub name: &'static str,
    pub eps_inf: f64,
    pub delta_eps: [f64; 4],
    pub tau_s: [f64; 4],
    pub alpha: [f64; 4],
    pub sigma_ionic: f64,
}

pub const MUSCLE: Tissue = Tissue {
    name: "muscle",
    eps_inf: 4.0,
    delta_eps: [50.0, 7000.0, 1.2e6, 2.5e7],
    tau_s: [7.23 * PS, 353.68 * NS, 318.31 * US, 2.274 * MS],
    alpha: [0.10, 0.10, 0.10, 0.00],
    sigma_ionic: 0.2000,
};
pub const SKIN_DRY: Tissue = Tissue {
    name: "skin_dry",
    eps_inf: 4.0,
    delta_eps: [32.0, 1100.0, 0.0, 0.0],
    tau_s: [7.23 * PS, 32.48 * NS, 0.0, 0.0],
    alpha: [0.00, 0.20, 0.0, 0.0],
    sigma_ionic: 0.0002,
};
pub const SKIN_WET: Tissue = Tissue {
    name: "skin_wet",
    eps_inf: 4.0,
    delta_eps: [39.0, 280.0, 3.0e4, 3.0e4],
    tau_s: [7.96 * PS, 79.58 * NS, 1.59 * US, 1.592 * MS],
    alpha: [0.10, 0.00, 0.16, 0.20],
    sigma_ionic: 0.0004,
};
pub const FAT_NI: Tissue = Tissue {
    name: "fat_not_infiltrated",
    eps_inf: 2.5,
    delta_eps: [3.0, 15.0, 3.3e4, 1.0e7],
    tau_s: [7.96 * PS, 15.92 * NS, 159.15 * US, 7.958 * MS],
    alpha: [0.20, 0.10, 0.05, 0.01],
    sigma_ionic: 0.0100,
};
pub const FAT_I: Tissue = Tissue {
    name: "fat_infiltrated",
    eps_inf: 2.5,
    delta_eps: [9.0, 35.0, 3.3e4, 1.0e7],
    tau_s: [7.96 * PS, 15.92 * NS, 159.15 * US, 15.915 * MS],
    alpha: [0.20, 0.10, 0.05, 0.01],
    sigma_ionic: 0.0350,
};

pub fn by_name(n: &str) -> Result<&'static Tissue, String> {
    Ok(match n {
        "muscle" => &MUSCLE,
        "skin_dry" => &SKIN_DRY,
        "skin_wet" => &SKIN_WET,
        "fat_not_infiltrated" => &FAT_NI,
        "fat_infiltrated" => &FAT_I,
        _ => return Err(format!("KeyError: '{n}'")),
    })
}

/// `complex_relative_permittivity(tissue, freq_hz)`: equation (4), exp(+j w t) convention.
pub fn complex_relative_permittivity(t: &Tissue, freq_hz: f64) -> Result<C, String> {
    if freq_hz <= 0.0 {
        return Err("ValueError: frequency must be positive".into());
    }
    let omega = 2.0 * std::f64::consts::PI * freq_hz;
    let mut eps = c(t.eps_inf, 0.0);
    for k in 0..4 {
        let de = t.delta_eps[k];
        if de == 0.0 {
            continue;
        }
        // de / (1.0 + (j * omega * tau) ** (1.0 - alpha)); Python scalar complex arithmetic
        // `j * omega * tau`: CPython complex multiply, (-1 * omega * tau, 0 * omega * tau)
        let base = c(
            0.0 * (omega * t.tau_s[k]) - 1.0 * 0.0,
            0.0 * 0.0 + 1.0 * (omega * t.tau_s[k]),
        );
        let p = py_pow(base, c(1.0 - t.alpha[k], 0.0));
        eps = eps + py_div(c(de, 0.0), c(1.0 + p.re, 0.0 + p.im));
    }
    // `sigma / (j * omega * eps0)`: j*x = (-0*x, 1*x)
    let jx = c(
        0.0 * (omega * EPSILON_0) - 1.0 * 0.0,
        0.0 * 0.0 + 1.0 * (omega * EPSILON_0),
    );
    eps = eps + py_div(c(t.sigma_ionic, 0.0), jx);
    Ok(eps)
}

/// `eps_phys(tissue, f, scale_eps, scale_sigma)`: exp(-i w t) convention, optional MC scaling.
pub fn eps_phys(name: &str, f: f64, scale_eps: f64, scale_sigma: f64) -> Result<C, String> {
    let e = complex_relative_permittivity(by_name(name)?, f)?;
    Ok(c(e.re * scale_eps, -e.im * scale_sigma))
}
