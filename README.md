# ccq-analytic

Rust port of the analytic solvers of the `ccq` (cancer-compute) Python package: a layered
transfer-matrix SAR solver with a four-pole Cole-Cole tissue model, Mie and layered (coated-sphere)
Mie absorption, and a Monte Carlo uncertainty sweep. Std only, no dependencies, no network.
Model-only physics code; it does not make medical claims.

```
ccq-analytic run SPEC.json OUT.json     # kind: tmm_sweep | mie_map | mc_uncertainty
ccq-analytic layered-mie SPEC.json      # {"x_radii":[..],"m":[[re,im],..]} or {"k0":..,"radii_m":[..],"m":[..],"s0":1}
```

`run` is `python -m ccq.run SPEC.json OUT.json` for the analytic kinds: it writes `OUT.csv` next to
`OUT.json` (csv `\r\n` rows like Python's csv module) and `OUT.json` with the same record
(`spec`, `result`, `elapsed_s`, `host`, `note`, `json.dump(indent=1)` layout). Meep and openEMS
kinds are not part of this crate.

## Parity with the Python

`tests/golden/` holds 8 job specs and 10 layered-Mie cases, and the outputs of the original Python
(numpy 2.4.4, glibc 2.39, Python 3.12.3), made by `tests/golden/gen.py`.

* `CCQ_STRICT=1 cargo test` requires byte-identical csv/json. This passes on a machine of the same
  libm/CPU class as the one that made the goldens.
* Plain `cargo test` accepts 1e-12 relative + 1e-15 absolute per float, because glibc and numpy
  SIMD paths differ in the last bit between versions.

What had to be matched to get byte equality (all in the source, with comments):
CPython `complex ** float` and `complex / complex` (the Cole-Cole code is plain Python scalars)
versus numpy's scalar division and glibc `csqrt/cexp/csin/ccos`; numpy's fused SIMD complex
multiply and SIMD `np.abs` in the array expressions; `np.float64 ** 2` as libm `pow`; pairwise
`np.trapezoid().sum()`; `np.linspace/geomspace/percentile`; `default_rng` (SeedSequence, PCG64, ziggurat
normals); Python 3.12+ compensated `sum()`.

## Known differences

* Error text differs from Python tracebacks (exit code 1 and a one-line message).
* Spec numbers outside i64 are not supported.

MIT licensed.
