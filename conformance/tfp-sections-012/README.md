# tfp-runtime-0.12 conformance set (tool 0.11.9 linear base)

The shared test set for every reader of `tfp-serving/4` files under `tfp-runtime-0.12`: regression `tfp-model-v5`
files carrying the optional linear base of tool 0.11.9 (`linear_base`, `tfp-linear-base/1`); see
the `.tfpb` container format specification "The linear-base section" and the serving contract specification. The file's networks answer the
target minus a linear function of a few raw number columns, and the reader adds that function back. Everything is
synthetic: the table tool's linear-base parity fixture
(`tools/table_fast_path/runtimes/quant/fixtures/linear_base.json`).

- **Provenance:** Generated upstream from synthetic random-weight fixtures and verified by `SHA256SUMS`.
- **SHA256SUMS** lists every file but this README.
- **Readers:** the SDK runs it in Rust (`sdk/core/tests/sections_012.rs`), Python
  (`sdk/python/tests/test_sections_012.py`) and Node / browsers (`sdk/web/sections012_check.mjs`); compare with 1e-5
  relative to max(1, |value|).

## Cases

| case | task | rows | covers |
|---|---|---|---|
| `v5_linear_base_regression` | regression, 4 networks, 8-bit | 48 | the linear base on two raw number columns at a 5e4 scale: fill values for missing and unparseable cells, values far past the range, JSON numbers and booleans; mean and quantiles moved together, range80 |
| `v5_linear_base_fold` | regression, 2 networks, folded, 8-bit | 48 | the linear base on a folded file: one column, a negative weight, bias 0 |

Each case's `load_errors.json` adds, beside the tfp-serving/4 mutations: the file under `tfp-runtime-0.11` and under
`tfp-runtime-0.10` (the linear base needs 0.12), the file under 0.11 with the manifest entry dropped and only
`rate.base.columns` left, the array missing or of the wrong dtype, the array without the manifest entry under 0.12, the
base beside rate trees, another spec, section task or target transform, weights or fill values of the wrong length or
type, a bias that is a text, a boolean or missing, and a two-dimensional `rate.base.columns`. A reader that answered a
linear-base file without the section would return the target minus the base, so the label and the array checks matter
most. Every `../tfp-sections-011/` and `../tfp-serving-4/` case relabelled 0.12 answers exactly as under its own API.
