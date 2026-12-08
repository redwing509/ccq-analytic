//! `ccq/analytic_jobs.py` (`tmm_sweep`, `mie_map`, `mc_uncertainty`) and `ccq/run.py` for the
//! analytic kinds.

use std::fs;

use crate::analytic::layered;
use crate::mie::{layered_sphere_cross_section, sphere_sar};
use crate::npy::{geomspace, percentile3};
use crate::py::{float_repr, parse_json, J};
use crate::rng::Pcg64;
use crate::tissue::{eps_phys, RHO_CONVENTIONAL_KG_M3};

pub fn as_f64(j: &J) -> f64 {
    match j {
        J::Float(f) => *f,
        J::Int(i) => *i as f64,
        _ => f64::NAN,
    }
}

fn s(x: &str) -> J {
    J::Str(x.to_string())
}

pub type Stack = Vec<(String, f64)>;

pub fn layers_from_json(j: &J) -> Result<Stack, String> {
    let mut v = Vec::new();
    for l in j.as_list().ok_or("layers must be a list")? {
        let l = l.as_list().ok_or("layer must be [tissue, thickness]")?;
        if l.len() != 2 {
            return Err("layer must be [tissue, thickness]".into());
        }
        v.push((
            l[0].as_str().ok_or("tissue name")?.to_string(),
            as_f64(&l[1]),
        ));
    }
    Ok(v)
}

fn need<'a>(spec: &'a J, k: &str) -> Result<&'a J, String> {
    spec.get(k).ok_or_else(|| format!("KeyError: '{k}'"))
}

/// Python csv module quoting (minimal quoting; comma, quote, CR or LF trigger quoting; `"` doubled).
fn csv_field(x: &str) -> String {
    if x.contains([',', '"', '\r', '\n']) {
        format!("\"{}\"", x.replace('"', "\"\""))
    } else {
        x.to_string()
    }
}

/// One csv row; the csv module's default lineterminator is `\r\n`.
fn csv_row(fields: &[String]) -> String {
    fields
        .iter()
        .map(|f| csv_field(f))
        .collect::<Vec<_>>()
        .join(",")
        + "\r\n"
}

/// Python `f"{x:g}"` (precision 6).
pub fn fmt_g(x: f64) -> String {
    let e = format!("{x:.5e}");
    let (m, ex) = e.split_once('e').unwrap();
    let ex: i32 = ex.parse().unwrap();
    let strip = |t: &str| -> String {
        if t.contains('.') {
            t.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            t.to_string()
        }
    };
    if !(-4..6).contains(&ex) {
        let sign = if ex < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip(m), sign, ex.abs())
    } else {
        strip(&format!("{:.*}", (5 - ex).max(0) as usize, x))
    }
}

fn basename(p: &str) -> String {
    p.split(['/', '\\']).next_back().unwrap_or(p).to_string()
}

pub fn freqs(spec: &J) -> Result<Vec<f64>, String> {
    Ok(geomspace(
        as_f64(need(spec, "fmin_hz")?),
        as_f64(need(spec, "fmax_hz")?),
        need(spec, "nfreq")?.as_i64().ok_or("nfreq")? as usize,
    ))
}

/// One csv cell: Python `str()` of a float, an int, or a string.
#[derive(Clone)]
pub enum Cell {
    F(f64),
    I(i64),
    S(String),
}
impl Cell {
    fn text(&self) -> String {
        match self {
            Cell::F(x) => float_repr(*x),
            Cell::I(i) => i.to_string(),
            Cell::S(t) => t.clone(),
        }
    }
    fn f(&self) -> f64 {
        match self {
            Cell::F(x) => *x,
            Cell::I(i) => *i as f64,
            Cell::S(_) => f64::NAN,
        }
    }
    fn json(&self) -> J {
        match self {
            Cell::F(x) => J::Float(*x),
            Cell::I(i) => J::Int(*i),
            Cell::S(t) => J::Str(t.clone()),
        }
    }
}

fn write_csv(path: &str, hdr: &[String], rows: &[Vec<Cell>]) -> Result<(), String> {
    let mut text = csv_row(hdr);
    for r in rows {
        text += &csv_row(&r.iter().map(Cell::text).collect::<Vec<_>>());
    }
    fs::write(path, text).map_err(|e| format!("{path}: {e}"))
}

pub fn tmm_sweep(spec: &J, out_path: &str) -> Result<J, String> {
    let lay = layers_from_json(need(spec, "layers")?)?;
    let last = need(spec, "last")?.as_str().ok_or("last")?.to_string();
    let angles: Vec<Cell> = need(spec, "angles_deg")?
        .as_list()
        .ok_or("angles_deg")?
        .iter()
        .map(|a| match a {
            J::Int(i) => Cell::I(*i),
            other => Cell::F(as_f64(other)),
        })
        .collect();
    let mut pols: Vec<String> = Vec::new();
    for p in need(spec, "pols")?.as_list().ok_or("pols")? {
        pols.push(p.as_str().ok_or("pol")?.to_string());
    }
    let mut rows: Vec<Vec<Cell>> = Vec::new();
    for f in freqs(spec)? {
        let mut l = Vec::new();
        for (t, d) in &lay {
            l.push((eps_phys(t, f, 1.0, 1.0)?, *d));
        }
        let lastv = eps_phys(&last, f, 1.0, 1.0)?;
        for th in &angles {
            for pol in &pols {
                let r = layered(f, &l, lastv, th.f(), pol, 1.0, RHO_CONVENTIONAL_KG_M3);
                let mut row = vec![Cell::F(f), th.clone(), Cell::S(pol.clone()), Cell::F(r.r)];
                row.extend(r.absorbed_layers.iter().map(|&x| Cell::F(x)));
                row.extend([
                    Cell::F(r.into_last),
                    Cell::F(r.peak_sar_w_kg),
                    Cell::F(r.peak_sar_depth_m),
                    Cell::F(r.surface_sar_w_kg),
                    Cell::F(r.balance_err),
                    Cell::F(r.integral_err),
                ]);
                rows.push(row);
            }
        }
    }
    let mut hdr: Vec<String> = ["freq_hz", "angle_deg", "pol", "R"]
        .iter()
        .map(|x| x.to_string())
        .collect();
    hdr.extend(
        lay.iter()
            .map(|(t, d)| format!("abs_{t}_{}mm", fmt_g(d * 1e3))),
    );
    hdr.extend([
        format!("into_{last}"),
        "peak_sar_w_kg_per_w_m2".into(),
        "peak_depth_m".into(),
        "surface_sar_w_kg_per_w_m2".into(),
        "balance_err".into(),
        "integral_err".into(),
    ]);
    let csv_path = out_path.replace(".json", ".csv");
    write_csv(&csv_path, &hdr, &rows)?;
    if rows.is_empty() {
        return Err("ValueError: empty sweep".into());
    }
    let arr: Vec<f64> = rows.iter().map(|r| r[r.len() - 5].f()).collect();
    let mut k = 0;
    for i in 1..arr.len() {
        if arr[i] > arr[k] {
            k = i;
        }
    }
    let max_bal = rows
        .iter()
        .map(|r| r[r.len() - 2].f())
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(J::Obj(vec![
        ("csv".into(), s(&basename(&csv_path))),
        ("rows".into(), J::Int(rows.len() as i64)),
        ("max_peak_sar".into(), J::Float(arr[k])),
        (
            "max_peak_sar_at".into(),
            J::List(rows[k][..3].iter().map(Cell::json).collect()),
        ),
        ("max_balance_err".into(), J::Float(max_bal)),
    ]))
}

pub fn mie_map(spec: &J, out_path: &str) -> Result<J, String> {
    let tissue = need(spec, "tissue")?.as_str().ok_or("tissue")?.to_string();
    let rads = geomspace(
        as_f64(need(spec, "rmin_m")?),
        as_f64(need(spec, "rmax_m")?),
        need(spec, "nrad")?.as_i64().ok_or("nrad")? as usize,
    );
    let fr = freqs(spec)?;
    let mut rows: Vec<[f64; 6]> = Vec::new();
    for &rad in &rads {
        for &f in &fr {
            let r = sphere_sar(
                f,
                rad,
                eps_phys(&tissue, f, 1.0, 1.0)?,
                1.0,
                RHO_CONVENTIONAL_KG_M3,
            );
            rows.push([rad, f, r.x, r.qabs, r.cabs_m2, r.avg_sar_w_kg]);
        }
    }
    let hdr: Vec<String> = [
        "radius_m",
        "freq_hz",
        "size_param",
        "Qabs",
        "Cabs_m2",
        "avg_sar_w_kg_per_w_m2",
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let cells: Vec<Vec<Cell>> = rows
        .iter()
        .map(|r| r.iter().map(|&x| Cell::F(x)).collect())
        .collect();
    let csv_path = out_path.replace(".json", ".csv");
    write_csv(&csv_path, &hdr, &cells)?;
    // per radius, frequency of max avg SAR; a Python dict keeps first-insertion order
    let mut peaks: Vec<(f64, f64, f64)> = Vec::new();
    for r in &rows {
        match peaks.iter_mut().find(|p| p.0 == r[0]) {
            None => peaks.push((r[0], r[1], r[5])),
            Some(p) => {
                if r[5] > p.2 {
                    p.1 = r[1];
                    p.2 = r[5];
                }
            }
        }
    }
    let step = (peaks.len() / 10).max(1);
    let mut out: Vec<(String, J)> = Vec::new();
    for p in peaks.iter().step_by(step) {
        let key = format!("{:.4}", p.0);
        let val = J::List(vec![J::Float(p.1), J::Float(p.2)]);
        match out.iter_mut().find(|(k, _)| *k == key) {
            Some(e) => e.1 = val,
            None => out.push((key, val)),
        }
    }
    Ok(J::Obj(vec![
        ("csv".into(), s(&basename(&csv_path))),
        ("rows".into(), J::Int(rows.len() as i64)),
        ("peak_freq_by_radius".into(), J::Obj(out)),
    ]))
}

pub fn mc_uncertainty(spec: &J, out_path: &str) -> Result<J, String> {
    let seed = need(spec, "seed")?.as_i64().ok_or("seed")? as u64;
    let mut rng = Pcg64::new(seed);
    let n = need(spec, "samples")?.as_i64().ok_or("samples")? as usize;
    let rel_sd = as_f64(need(spec, "rel_sd")?);
    let thick_sd = as_f64(need(spec, "thick_sd")?);
    let layers = layers_from_json(need(spec, "layers")?)?;
    let last = need(spec, "last")?.as_str().ok_or("last")?.to_string();
    let angle = spec.get("angle_deg").map(as_f64).unwrap_or(0.0);
    let pol = spec
        .get("pol")
        .and_then(|s| s.as_str())
        .unwrap_or("TE")
        .to_string();
    let mut out: Vec<[f64; 10]> = Vec::new();
    for f in freqs(spec)? {
        let mut peak = Vec::with_capacity(n);
        let mut rr = Vec::with_capacity(n);
        let mut depth = Vec::with_capacity(n);
        for _ in 0..n {
            let mut l = Vec::new();
            for (t, d) in &layers {
                // se, ss = np.exp(rng.normal(0, rel_sd, 2))
                let (z0, z1) = (rng.normal(0.0, rel_sd), rng.normal(0.0, rel_sd));
                let (se, ss) = (z0.exp(), z1.exp());
                let e = eps_phys(t, f, se, ss)?;
                let th = (d * (1.0 + rng.normal(0.0, thick_sd))).max(1e-5);
                l.push((e, th));
            }
            let (z0, z1) = (rng.normal(0.0, rel_sd), rng.normal(0.0, rel_sd));
            let (se, ss) = (z0.exp(), z1.exp());
            let lastv = eps_phys(&last, f, se, ss)?;
            let r = layered(f, &l, lastv, angle, &pol, 1.0, RHO_CONVENTIONAL_KG_M3);
            peak.push(r.peak_sar_w_kg);
            rr.push(r.r);
            depth.push(r.peak_sar_depth_m);
        }
        let (a, b, c) = (percentile3(&peak), percentile3(&rr), percentile3(&depth));
        out.push([f, a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]);
    }
    let hdr: Vec<String> = [
        "freq_hz",
        "peak_sar_p5",
        "peak_sar_p50",
        "peak_sar_p95",
        "R_p5",
        "R_p50",
        "R_p95",
        "depth_p5",
        "depth_p50",
        "depth_p95",
    ]
    .iter()
    .map(|x| x.to_string())
    .collect();
    let cells: Vec<Vec<Cell>> = out
        .iter()
        .map(|r| r.iter().map(|&x| Cell::F(x)).collect())
        .collect();
    let csv_path = out_path.replace(".json", ".csv");
    write_csv(&csv_path, &hdr, &cells)?;
    Ok(J::Obj(vec![
        ("csv".into(), s(&basename(&csv_path))),
        ("freqs".into(), J::Int(out.len() as i64)),
        ("samples_per_freq".into(), J::Int(n as i64)),
    ]))
}

fn round1(x: f64) -> f64 {
    // Python round(x, 1)
    format!("{x:.1}").parse().unwrap()
}

/// `json.dumps(v, indent=1)`.
pub fn dumps_indent1(v: &J) -> String {
    let mut out = String::new();
    indent(v, 0, &mut out);
    out
}

fn indent(v: &J, level: usize, out: &mut String) {
    let pad = " ".repeat(level + 1);
    let pad0 = " ".repeat(level);
    match v {
        J::Obj(o) if !o.is_empty() => {
            out.push_str("{\n");
            for (i, (k, x)) in o.iter().enumerate() {
                out.push_str(&pad);
                out.push_str(&crate::py::dumps(&J::Str(k.clone())));
                out.push_str(": ");
                indent(x, level + 1, out);
                out.push_str(if i + 1 < o.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad0);
            out.push('}');
        }
        J::List(l) if !l.is_empty() => {
            out.push_str("[\n");
            for (i, x) in l.iter().enumerate() {
                out.push_str(&pad);
                indent(x, level + 1, out);
                out.push_str(if i + 1 < l.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad0);
            out.push(']');
        }
        other => out.push_str(&crate::py::dumps(other)),
    }
}

fn hostname() -> String {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|h| h.trim_end().to_string())
        .unwrap_or_default()
}

const NOTE: &str =
    "MODEL-ONLY. Not a medical claim. Citation check required before any report use.";

/// `python -m ccq.run SPEC.json OUT.json`, analytic kinds only.
pub fn run_job(spec_path: &str, out_path: &str) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let text = fs::read_to_string(spec_path).map_err(|e| format!("{spec_path}: {e}"))?;
    let spec = parse_json(&text)?;
    let kind = need(&spec, "kind")?.as_str().ok_or("kind")?.to_string();
    let res = match kind.as_str() {
        "tmm_sweep" => tmm_sweep(&spec, out_path)?,
        "mie_map" => mie_map(&spec, out_path)?,
        "mc_uncertainty" => mc_uncertainty(&spec, out_path)?,
        other => {
            return Err(format!(
                "kind '{other}' is not an analytic job (Meep/openEMS kinds are not ported)"
            ))
        }
    };
    let rec = J::Obj(vec![
        ("spec".into(), spec),
        ("result".into(), res),
        (
            "elapsed_s".into(),
            J::Float(round1(t0.elapsed().as_secs_f64())),
        ),
        ("host".into(), J::Str(hostname())),
        ("note".into(), s(NOTE)),
    ]);
    let tmp = format!("{out_path}.tmp");
    fs::write(&tmp, dumps_indent1(&rec)).map_err(|e| format!("{tmp}: {e}"))?;
    fs::rename(&tmp, out_path).map_err(|e| format!("{out_path}: {e}"))
}

fn cplx(j: &J) -> Result<crate::cx::C, String> {
    match j {
        J::List(v) if v.len() == 2 => Ok(crate::cx::c(as_f64(&v[0]), as_f64(&v[1]))),
        J::Int(_) | J::Float(_) => Ok(crate::cx::c(as_f64(j), 0.0)),
        _ => Err("complex must be a number or [re, im]".into()),
    }
}

/// `layered-mie SPEC.json`: {"k0": .., "radii_m": [..], "m": [[re, im], ..], "s0": 1.0} or
/// {"x_radii": [..], "m": [..]}; prints the result object (`layered_sphere_cross_section` or the
/// bare `layered_mie_qabs` triple) as JSON.
pub fn layered_mie_cmd(spec_path: &str) -> Result<String, String> {
    let text = fs::read_to_string(spec_path).map_err(|e| format!("{spec_path}: {e}"))?;
    let spec = parse_json(&text)?;
    let ms: Result<Vec<_>, _> = need(&spec, "m")?
        .as_list()
        .ok_or("m")?
        .iter()
        .map(cplx)
        .collect();
    let ms = ms?;
    let nums = |k: &str| -> Result<Vec<f64>, String> {
        Ok(need(&spec, k)?
            .as_list()
            .ok_or_else(|| k.to_string())?
            .iter()
            .map(as_f64)
            .collect())
    };
    let out = if spec.get("radii_m").is_some() {
        let k0 = as_f64(need(&spec, "k0")?);
        let s0 = spec.get("s0").map(as_f64).unwrap_or(1.0);
        let r = layered_sphere_cross_section(k0, &nums("radii_m")?, &ms, s0)?;
        J::Obj(vec![
            ("Qext".into(), J::Float(r.qext)),
            ("Qabs".into(), J::Float(r.qabs)),
            ("Qsca".into(), J::Float(r.qsca)),
            ("Cabs_m2".into(), J::Float(r.cabs_m2)),
            ("Cext_m2".into(), J::Float(r.cext_m2)),
            ("absorbed_w".into(), J::Float(r.absorbed_w)),
            (
                "x_radii".into(),
                J::List(r.x_radii.iter().map(|&x| J::Float(x)).collect()),
            ),
        ])
    } else {
        let (qe, qa, qs) = crate::mie::layered_mie_qabs(&nums("x_radii")?, &ms)?;
        J::Obj(vec![
            ("Qext".into(), J::Float(qe)),
            ("Qabs".into(), J::Float(qa)),
            ("Qsca".into(), J::Float(qs)),
        ])
    };
    Ok(dumps_indent1(&out))
}
