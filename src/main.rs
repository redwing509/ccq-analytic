use ccq_analytic::jobs::{layered_mie_cmd, run_job};

fn usage() -> ! {
    eprintln!(
        "usage: ccq-analytic run SPEC.json OUT.json   (tmm_sweep | mie_map | mc_uncertainty)\n       ccq-analytic layered-mie SPEC.json"
    );
    std::process::exit(2)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = match a.first().map(String::as_str) {
        Some("run") if a.len() == 3 => run_job(&a[1], &a[2]),
        Some("layered-mie") if a.len() == 2 => layered_mie_cmd(&a[1]).map(|t| println!("{t}")),
        _ => usage(),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
