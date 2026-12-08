//! Parity against the original Python (`ccq` package, numpy 2.4.4, glibc 2.39), golden files made
//! by tests/golden/gen.py. With CCQ_STRICT=1 every output must be byte-identical (true on a
//! machine of the same libm/CPU class as the one that made the goldens); by default floats must
//! agree to 1e-12 relative + 1e-15 absolute, because libm results differ in the last bit between
//! glibc versions and numpy's AVX512 paths.

use std::fs;
use std::path::PathBuf;

use ccq_analytic::jobs::{layered_mie_cmd, run_job};
use ccq_analytic::py::{parse_json, J};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

fn strict() -> bool {
    std::env::var("CCQ_STRICT").is_ok_and(|v| v == "1")
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-15 + 1e-12 * a.abs().max(b.abs()) || (a.is_nan() && b.is_nan())
}

fn same_json(a: &J, b: &J, path: &str) {
    match (a, b) {
        (J::Float(x), J::Float(y)) => assert!(close(*x, *y), "{path}: {x} vs {y}"),
        (J::List(x), J::List(y)) => {
            assert_eq!(x.len(), y.len(), "{path}: length");
            for (i, (p, q)) in x.iter().zip(y).enumerate() {
                same_json(p, q, &format!("{path}[{i}]"));
            }
        }
        (J::Obj(x), J::Obj(y)) => {
            let kx: Vec<_> = x.iter().map(|k| &k.0).collect();
            let ky: Vec<_> = y.iter().map(|k| &k.0).collect();
            assert_eq!(kx, ky, "{path}: keys");
            for ((k, p), (_, q)) in x.iter().zip(y) {
                same_json(p, q, &format!("{path}.{k}"));
            }
        }
        (x, y) => assert_eq!(format!("{x:?}"), format!("{y:?}"), "{path}"),
    }
}

fn same_csv(a: &str, b: &str, name: &str) {
    let (la, lb): (Vec<_>, Vec<_>) = (a.split("\r\n").collect(), b.split("\r\n").collect());
    assert_eq!(la.len(), lb.len(), "{name}: rows");
    for (i, (ra, rb)) in la.iter().zip(&lb).enumerate() {
        let (fa, fb): (Vec<_>, Vec<_>) = (ra.split(',').collect(), rb.split(',').collect());
        assert_eq!(fa.len(), fb.len(), "{name}:{i}: fields");
        for (x, y) in fa.iter().zip(&fb) {
            match (x.parse::<f64>(), y.parse::<f64>()) {
                (Ok(p), Ok(q)) if x.contains(['.', 'e']) => {
                    assert!(close(p, q), "{name}:{i}: {x} vs {y}")
                }
                _ => assert_eq!(x, y, "{name}:{i}"),
            }
        }
    }
}

fn job(name: &str) {
    let tmp = std::env::temp_dir().join(format!("ccqa-test-{}-{name}", std::process::id()));
    fs::create_dir_all(&tmp).unwrap();
    let out = tmp.join(format!("{name}.json"));
    run_job(
        root().join(format!("specs/{name}.json")).to_str().unwrap(),
        out.to_str().unwrap(),
    )
    .unwrap();
    let gold = root().join("gold");
    let (got_csv, want_csv) = (
        fs::read_to_string(tmp.join(format!("{name}.csv"))).unwrap(),
        fs::read_to_string(gold.join(format!("{name}.csv"))).unwrap(),
    );
    let (mut got, mut want) = (
        parse_json(&fs::read_to_string(&out).unwrap()).unwrap(),
        parse_json(&fs::read_to_string(gold.join(format!("{name}.json"))).unwrap()).unwrap(),
    );
    if strict() {
        assert_eq!(got_csv, want_csv, "{name}: csv bytes");
    } else {
        same_csv(&got_csv, &want_csv, name);
    }
    for j in [&mut got, &mut want] {
        if let J::Obj(kv) = j {
            kv.retain(|(k, _)| k != "elapsed_s" && k != "host");
        }
    }
    if strict() {
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "{name}: json");
    } else {
        same_json(&got, &want, name);
    }
    let _ = fs::remove_dir_all(&tmp);
}

fn lm(name: &str) {
    let got = layered_mie_cmd(
        root()
            .join(format!("specs/lm_{name}.json"))
            .to_str()
            .unwrap(),
    )
    .unwrap();
    let want = fs::read_to_string(root().join(format!("gold/lm_{name}.out.json"))).unwrap();
    if strict() {
        assert_eq!(got.trim_end(), want.trim_end(), "lm_{name}");
    } else {
        same_json(
            &parse_json(&got).unwrap(),
            &parse_json(&want).unwrap(),
            name,
        );
    }
}

#[test]
fn tmm_sweeps() {
    for n in ["tmm_ints", "tmm_three", "tmm_dry"] {
        job(n);
    }
}

#[test]
fn mie_maps() {
    for n in ["mie_muscle", "mie_fat", "mie_skin"] {
        job(n);
    }
}

#[test]
fn monte_carlo() {
    for n in ["mc_a", "mc_b"] {
        job(n);
    }
}

#[test]
fn layered_mie() {
    for n in [
        "one",
        "cases_a",
        "cases_b",
        "cases_c",
        "cases_d",
        "two",
        "three_same",
        "coated",
        "coated2",
        "xs",
    ] {
        lm(n);
    }
}

#[test]
fn one_layer_matches_homogeneous_mie() {
    // the consistency checks of ccq/tests/test_layered_mie.py
    use ccq_analytic::cx::c;
    use ccq_analytic::mie::{bhmie_qabs, layered_mie_qabs};
    for (x, m) in [
        (5.213, c(1.55, 0.0)),
        (0.1, c(1.5, 0.0)),
        (1.0, c(1.33, 0.1)),
        (2.0, c(2.0, 0.5)),
        (0.5, c(4.0, 2.0)),
        (10.0, c(1.5, 0.0)),
    ] {
        let (qext, qabs, qsca) = layered_mie_qabs(&[x], &[m]).unwrap();
        let (re, ra) = bhmie_qabs(x, m);
        assert!(
            (qext - re).abs() < 1e-12 && (qabs - ra).abs() < 1e-12,
            "x={x}"
        );
        assert!((qext - (qabs + qsca)).abs() < 1e-12);
        let three = layered_mie_qabs(&[0.3 * x, 0.6 * x, x], &[m, m, m]).unwrap();
        assert!(
            (three.0 - re).abs() < 1e-9 * re.abs().max(1.0),
            "three x={x}"
        );
    }
}

#[test]
fn rejects_bad_input() {
    use ccq_analytic::cx::c;
    use ccq_analytic::mie::layered_mie_qabs;
    assert!(layered_mie_qabs(&[2.0, 1.0], &[c(1.5, 0.0), c(1.3, 0.0)]).is_err());
    assert!(layered_mie_qabs(&[1.0], &[c(1.5, -0.1)]).is_err());
    assert!(layered_mie_qabs(&[], &[]).is_err());
}
