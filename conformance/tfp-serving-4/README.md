# tfp-serving/4 reader conformance set (tool 0.8.0 factored networks, tfp-model-v5; tool 0.10.0 projections)

The shared test set for every reader of `tfp-serving/4` model files, under `tfp-runtime-0.9` (tool 0.8.0) and
`tfp-runtime-0.10` (tool 0.10.0): SDK 0.9.0 / 0.10.0 here (Rust core, Python, JS/WASM), and hosted verifier's readers. An
SDK 0.9 reader runs the cases whose `runtime_api` (index.json, bundle.json) is `tfp-runtime-0.9`; a 0.10 reader runs
all of them. This folder is the source of truth; other repos keep byte copies (as for
`../tfp-serving-2/` and `../tfp-serving-3/`). Everything is synthetic: the table tool's v5 parity fixture
(`tools/table_fast_path/runtimes/quant/fixtures/v5.json`) and its builder, random weights on made-up columns, made-up rows.

- **Provenance:** Generated upstream from synthetic random-weight fixtures and verified by `SHA256SUMS`.
- **SHA256SUMS** lists every file but this README; a regeneration changes it, and every copy updates together.

## Cases

| case | task | rows | covers |
|---|---|---|---|
| `v5_binary_fact8` | binary, 8 networks, 8-bit | 50 | 8 networks, [dense, kron, kron] rank 1 (m 4), the encoding on every network, a temperature, a category and a date input (rebuilt: five date parts) |
| `v5_multiclass_r2` | multiclass, 2 networks, float | 50 | 4 classes, [dense, kron, kron] at rank 2, no encoding, missing indicators, float file |
| `v5_regression_mid4` | regression, 4 networks, 8-bit | 40 | 4 networks [dense, dense, kron, dense], the encoding on networks 0 and 2 only, log1p target, range80 |
| `v5_ordinal_fact2` | ordinal, 2 networks, 8-bit | 50 | ordinal grades 1/2/4/7, [dense, kron, kron], encoding on both |
| `v5_count_mid2` | count, 2 networks, 8-bit | 50 | count (mean from the quantiles), [dense, dense, kron, dense], encoding on network 1 only |
| `v5_multilabel_dense2` | multilabel, 2 networks, 8-bit | 48 | multi-label with temperatures, all dense, no encoding (rebuilt: no derived inputs) |
| `v5_ranking_dense2` | ranking, 2 networks, 8-bit | 58 | ranking with group and candidate columns, a date input, all dense (rebuilt: five date parts) |
| `v5_coded_only` | binary, 2 networks, 8-bit | 40 | categories only (no continuous input, no encoding), [dense, kron] |
| `v5_plain2` | binary, 2 networks, float | 50 | 2 dense layers, no encoding (plain dense layout), event output, float (rebuilt: five date parts) |
| `v5_multiclass_r2_fold` | multiclass, 2 networks, 8-bit | 50 | v5_multiclass_r2 folded (layer1, every input folded): later layers keep their Kronecker kind |
| `v5_plain2_fold` | binary, 2 networks, 8-bit | 50 | v5_plain2 folded (rebuilt: five date parts) |
| `v5_binary_vectors` | binary, 2 networks, 8-bit | 16 | two embedding columns (D 6, every carrier) and their pair beside a number, a category and a date; [dense, kron, kron], the encoding on network 0 only, 8-bit |

`tfp-runtime-0.10` files (every other case is `tfp-runtime-0.9`):

| case | task | rows | covers |
|---|---|---|---|
| `v5_multilabel_wide` | multilabel, 2 networks, 8-bit | 16 | many-tag multi-label (40 labels): two embedding columns (D 48) with stored whole-length projections (W 48) and their pair (D 97, W 97) beside two numbers and a category; [dense, kron, kron], the encoding on network 0 only, 8-bit |
| `v5_multilabel_noproj` | multilabel, 2 networks, 8-bit | 15 | tool 0.10.0 many-tag multi-label (40 labels): two embedding columns (D 48) and their pair (D 97) with no projection (projection_width 0: the standardised vectors enter the first layer, no vec<j>.weight / .bias) beside two numbers and a category; [dense, kron, kron], the encoding on network 0 only, 8-bit |
| `v5_regression_mid4_rt010` | regression, 4 networks, 8-bit | 40 | v5_regression_mid4 as a tool 0.10.0 file (tfp-runtime-0.10, no embedding columns) |

## Files per case

| file | what it is |
|---|---|
| `model.tfpb` | the public `tfp-serving/4` file (`tfp-model-v5`) |
| `bundle.json` | the receipt (`tfp-bundle-v1`, `runtime_api` `tfp-runtime-0.9`, or `tfp-runtime-0.10` for the tool 0.10.0 cases) |
| `rows.json` | typed request rows |
| `expected.json` | `task`, `constants` (`labels`, `values`, `levels`, `range80_scale`) and per row: `probabilities` + `label_index` (classes; ordinal adds `expected_grade`, `grade_index`), `probabilities` + `positive` (multi-label), `score`, `rank`, `group`, `candidate` (ranking), or `quantiles_available`, `mean`, `median`, `q9`, `range80`, `prediction_mean`, `prediction_median` (+ `p_zero` for count); `unseen` per category and `datetime_invalid` per date column |
| `errors.json` | requests that must fail, each sent alone; `error` is the code the message must contain (`DATETIME_TIMEZONE_UNSUPPORTED`, `RANKING_METADATA_MISSING`, `VECTOR_*`), or `absent` / `invalid` (any refusal) |
| `load_errors.json` | header edits every reader must refuse at load (`{op, path, value}`, applied as in `../tfp-serving-2/`): layouts, the encoding block, Kronecker arrays and int8 scales, folding, schema / format / runtime pairs, embedding fields; for the multi-label 0.10 cases, bad projection widths, arrays that disagree with W, W 0 with stored arrays, and the same file under `tfp-runtime-0.9` |

`index.json` gives each case's `runtime_api` and `projection_widths`. Answers must agree within 1e-5 relative to
max(1, |expected|) (the SDK's largest gap is 5.2e-7); labels, grades,
`positive`, ranks, groups, candidates, count `range80` and the diagnostics exactly.
